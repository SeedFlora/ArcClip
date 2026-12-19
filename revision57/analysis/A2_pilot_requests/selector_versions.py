"""TASK 3 - selector versions applied to the pilot sample (reviewer comment 2).

Reconstructs v1 (padded, top-k 1), v2/v3/v4 (arc prompts in outputs/meaningful)
and v5 (complete_arc_v5) from audit records, plan files, stage caches, configs,
the engineering review and VALIDATION.md. Checks setup == payoff (a = p).
Re-runs only the deterministic legacy padding/selection code on CPU.
Writes selector_versions.json. No transcript text is copied.
"""

from __future__ import annotations

import difflib
import json
from collections import Counter

from common import (
    FULL,
    MEANINGFUL,
    PILOT,
    ROOT,
    SRC,
    VALIDATION,
    generated_stamp,
    iso_to_dt,
    load_attempts,
    mtime_utc,
    ns_to_utc,
    p,
    read_json,
    requests_from_attempts,
    runtime_rows,
    sessions,
    sha256_text,
    try_import_vtubeclip,
    write_json,
)


def seg_short(sid):
    return sid.rsplit(":", 1)[-1] if sid else sid


def transcript_index(path):
    t = read_json(path)
    index = {s["segment_id"]: (i, s) for i, s in enumerate(t["segments"])}
    index[None] = t["segments"]  # positional list, used for span durations
    return t, index


def span(index, start_id, end_id):
    """Duration as in highlights._candidate_duration: max end over the span minus first start."""
    i, s = index[start_id]
    j, _ = index[end_id]
    segs = index[None][i : j + 1]
    end = max(x["end_s"] for x in segs)
    return round(end - s["start_s"], 2), s["start_s"], end, j - i + 1


def candidates_of(attempt):
    content = attempt["content"]
    if not content:
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    return data.get("candidates", []) if isinstance(data, dict) else data


def describe_candidates(attempts, index, bounds=(30.0, 90.0)):
    rows = []
    for a in attempts:
        cands = candidates_of(a)
        if cands is None:
            continue
        for c in cands:
            s, e = c.get("start_segment_id"), c.get("end_segment_id")
            a_id, p_id = c.get("setup_segment_id"), c.get("payoff_segment_id")
            if s in index and e in index:
                dur, st, en, n = span(index, s, e)
            else:
                dur = st = en = n = None
            rows.append(
                {
                    "request_id": a["request_id"],
                    "attempt": a["attempt"],
                    "attempt_status": a["status"],
                    "start": seg_short(s),
                    "setup": seg_short(a_id) if a_id else None,
                    "payoff": seg_short(p_id) if p_id else None,
                    "end": seg_short(e),
                    "evidence_count": len(c.get("evidence_segment_ids", [])),
                    "model_span_s": dur,
                    "model_span_source_s": [st, en],
                    "segments_in_span": n,
                    "within_duration_bounds": (bounds[0] <= dur <= bounds[1]) if dur is not None else None,
                    "rubric_score": c.get("rubric_score"),
                    "setup_equals_payoff": (a_id == p_id) if a_id else None,
                    "setup_equals_start_and_payoff_equals_end": (a_id == s and p_id == e) if a_id else None,
                }
            )
    return rows


def ap_summary(rows):
    with_anchor = [r for r in rows if r["setup"] is not None]
    distinct = {(r["start"], r["setup"], r["payoff"], r["end"]) for r in with_anchor}
    return {
        "candidate_instances_with_setup_payoff": len(with_anchor),
        "distinct_anchor_tuples": len(distinct),
        "setup_equals_payoff_count": sum(1 for r in with_anchor if r["setup_equals_payoff"]),
        "setup_equals_start_and_payoff_equals_end_count": sum(1 for r in with_anchor if r["setup_equals_start_and_payoff_equals_end"]),
    }


def attempt_summary(attempts):
    reqs = requests_from_attempts(attempts)
    return {
        "logical_requests": len(reqs),
        "http_attempts": len(attempts),
        "failed_attempts": sum(1 for a in attempts if a["status"] != "completed"),
        "failed_attempts_by_class": dict(Counter(a["error_class"] for a in attempts if a["error_class"])),
        "final_failures": [f"{r['request_id']} @ {ns_to_utc(r['folder_ns'])}" for r in reqs if not r["accepted"]],
        "requests": [
            {
                "request_id": r["request_id"],
                "start_utc": ns_to_utc(r["folder_ns"]),
                "attempts": r["n_attempts"],
                "final_status": r["final_status"],
                "segments_in_payload": len((r["attempts"][0]["user_payload"] or {}).get("segments", [])),
                "errors": [a["error"][:140] for a in r["attempts"] if a["error"]],
            }
            for r in reqs
        ],
    }


def prompt_info(attempts, kind):
    sel = [a for a in attempts if a["kind"] == kind and a["attempt"] == 1]
    if not sel:
        return None
    first = read_json(sel[0]["path"])
    system = first["request"]["messages"][0]["content"]
    fmt = first["request"]["format"]
    item = fmt.get("properties", {}).get("candidates", {}).get("items", {})
    ref = item.get("$ref") or ""
    defs = fmt.get("$defs", {})
    props = defs.get(ref.split("/")[-1], item).get("properties", {}) if ref else item.get("properties", {})
    payload = sel[0]["user_payload"] or {}
    seg_keys = sorted(payload.get("segments", [{}])[0].keys()) if payload.get("segments") else []
    return {
        "system_prompt_sha256": sha256_text(system),
        "system_prompt_chars": len(system),
        "distinct_system_prompts_on_attempt_1": len({a["system_prompt_sha256"] for a in sel}),
        "response_schema_sha256": sha256_text(json.dumps(fmt, sort_keys=True)),
        "candidate_schema_fields": sorted(props.keys()),
        "max_candidates_in_schema": fmt.get("properties", {}).get("candidates", {}).get("maxItems"),
        "payload_top_level_keys": sorted(payload.keys()),
        "payload_segment_fields": seg_keys,
        "source": p(sel[0]["path"]) + " :: request.messages[0].content, request.format, request.messages[1].content",
    }


def group_runs(attempts):
    """Split meaningful-folder attempts into pipeline runs by capability-probe sessions."""
    runs = []
    for session in sessions(attempts):
        kinds = {a["kind"] for a in session}
        if kinds & {"selection", "selection_repair", "editorial", "summary"}:
            runs.append(session)
    return runs


def main():
    have_code, import_error = try_import_vtubeclip()
    pilot = load_attempts(PILOT / "requests")
    mean = load_attempts(MEANINGFUL / "requests")
    full_sel = load_attempts(FULL / "requests" / "additional-stories")
    transcript, index = transcript_index(PILOT / "transcript.json")
    flagged = {s["segment_id"] for s in transcript["segments"] if "high_no_speech_indicator" in s["review_flags"]}
    cfg_pilot = read_json(PILOT / "config.json")
    cfg_mean = read_json(MEANINGFUL / "config.json")
    eng = read_json(MEANINGFUL / "engineering_review.json")
    first_story = read_json(VALIDATION / "story-first-attempt.json")

    # ---------------- v1 ----------------
    v1_att = [a for a in pilot if a["kind"] == "selection"]
    v1_plan_path = PILOT / "requests" / "highlights-plan-109ed95fd0c7a9c3.json"
    v1_plan = read_json(v1_plan_path)
    v1_clip = read_json(PILOT / "clips.json")[0]
    final_v1 = [a for a in v1_att if a["status"] == "completed"]
    v1_cands = describe_candidates(final_v1, index)
    selected_model = next(r for r in v1_cands if r["rubric_score"] == v1_clip["rubric_score"] and r["start"] == "s0000004")
    padding_check = {"status": "not_computed", "reason": import_error}
    if have_code:
        from vtubeclip.config import HighlightConfig
        from vtubeclip.highlights import build_clip, deduplicate_and_select
        from vtubeclip.schemas import HighlightCandidate, Transcript

        tr_obj = Transcript.model_validate(transcript)
        hc = HighlightConfig(**cfg_pilot["highlight"])
        rebuilt = []
        for a in final_v1:
            for c in candidates_of(a):
                cand = HighlightCandidate.model_validate({**c, "rubric_score": float(c["rubric_score"])})
                rebuilt.append(build_clip(cand, tr_obj, hc))
        stored = {(c["start_segment_id"], c["end_segment_id"], c["clip_id"]) for c in v1_plan["candidates_before_selection"]}
        again = {(c.start_segment_id, c.end_segment_id, c.clip_id) for c in rebuilt}
        chosen = deduplicate_and_select(rebuilt, hc.top_k)
        padding_check = {
            "method": "Re-run the deterministic legacy branch of vtubeclip.highlights.build_clip (padding_segments=1, then grow by the shorter neighbouring extension until >= min_seconds) and deduplicate_and_select(top_k=1) on the 8 accepted v1 model candidates, using the pilot config.highlight. CPU only, no inference.",
            "rebuilt_candidates": len(rebuilt),
            "identical_to_plan_candidates_before_selection": stored == again,
            "selected_by_rerun": [c.clip_id for c in chosen],
            "selected_in_clips_json": v1_clip["clip_id"],
            "selection_reproduced": [c.clip_id for c in chosen] == [v1_clip["clip_id"]],
            "padded_spans": [
                {
                    "model_span": f"{seg_short(c['start_segment_id'])}-{seg_short(c['end_segment_id'])}",
                    "clip_span": f"{seg_short(b.start_segment_id)}-{seg_short(b.end_segment_id)}",
                    "clip_s": [b.start_s, round(b.end_s, 2)],
                    "clip_duration_s": round(b.end_s - b.start_s, 2),
                    "rubric": b.rubric_score,
                }
                for c, b in zip([c for a in final_v1 for c in candidates_of(a)], rebuilt)
            ],
            "note": "The current build_clip keeps the legacy padding branch only for candidates without essence/setup/payoff (src/vtubeclip/highlights.py lines 187-203); fresh v5 inference never enters it.",
        }
    v1 = {
        "version": "v1",
        "identifier": "first selector of the pilot run; no selection_policy field in its plan file; padded top-k selection (config prompt_version 'v1')",
        "label_evidence": "engineering_review.json numbers the later arc attempts v2-v4; the pilot plan file has no selection_policy key",
        "date_time_utc": [v1_att[0]["request_start_utc"], max(a["created_at"] for a in v1_att)],
        "model": {"name": v1_att[0]["model"], "digest": v1_att[0]["model_digest"], "options": v1_att[0]["options"], "placement": "Ollama default (GPU)"},
        "prompt": prompt_info(pilot, "selection"),
        "config_highlight": cfg_pilot["highlight"],
        "inputs": {
            "transcript": f"{len(transcript['segments'])} ASR segments, source {transcript['segments'][0]['start_s']}-{transcript['segments'][-1]['end_s']} s",
            "chunks": len(v1_plan["chunks"]),
            "segments_per_chunk": [len(c) for c in v1_plan["chunks"]],
            "timing_given_to_model": False,
        },
        "requests": attempt_summary(v1_att),
        "candidates": {
            "returned_by_accepted_responses": len(v1_cands),
            "returned_in_rejected_attempts": sum(len(candidates_of(a) or []) for a in v1_att if a["status"] != "completed"),
            "model_spans_within_30_90_s_before_padding": sum(1 for r in v1_cands if r["within_duration_bounds"]),
            "model_span_durations_s": [r["model_span_s"] for r in v1_cands],
            "rejected_by_code": len(v1_plan["rejected_candidates"]),
            "candidates_before_selection_after_padding": len(v1_plan["candidates_before_selection"]),
            "detail": v1_cands,
        },
        "selected": {
            "clip_id": v1_clip["clip_id"],
            "model_span": f"{selected_model['start']}-{selected_model['end']}",
            "model_span_s": selected_model["model_span_source_s"],
            "model_span_duration_s": selected_model["model_span_s"],
            "clip_span": f"{seg_short(v1_clip['start_segment_id'])}-{seg_short(v1_clip['end_segment_id'])}",
            "clip_s": [v1_clip["start_s"], v1_clip["end_s"]],
            "clip_duration_s": round(v1_clip["end_s"] - v1_clip["start_s"], 2),
            "clip_segments": len(v1_clip["segment_ids"]),
            "rubric_score": v1_clip["rubric_score"],
            "tie": "two candidates had rubric 5.0; deduplicate_and_select orders by (-score, start_s, ...) so the earlier one won",
            "padding_reproduction": padding_check,
        },
        "setup_payoff_check": "not applicable: the v1 schema had no setup/payoff fields",
        "outcome": "Delivered: the 37.11 s clip was translated in M0/M1/M2 and exported; the model's own span was the 7.00 s exchange.",
        "evidence_files": [p(v1_plan_path), p(PILOT / "clips.json"), p(PILOT / "config.json"), p(PILOT / "runtime.jsonl") + " line 9"] + [p(a["path"]) for a in v1_att],
    }

    # ---------------- v2 / v3 / v4 (meaningful) ----------------
    mean_runs = group_runs(mean)
    selection_runs = [r for r in mean_runs if any(a["kind"] == "selection" for a in r)]
    editorial_runs = [r for r in mean_runs if all(a["kind"] in ("editorial", "capability_probe") for a in r)]
    rt = runtime_rows(MEANINGFUL)
    stage_cache = {
        "v2": MEANINGFUL / "stage_cache" / "highlights" / "5a6b4adce089e19ec22f69e5acb18f652129a7e74892fa64017e85e59cbcc7e4",
        "v3": MEANINGFUL / "stage_cache" / "highlights" / "d7249557d2425f0100f0a0c234ea3a6601431a5a121393dba832335be33c500b",
        "v4": MEANINGFUL / "stage_cache" / "highlights" / "d1a009820a5837d933415d0cf926ccfdee0b156bbc599c7d121c21829d2ef066",
    }
    v4_plan_path = MEANINGFUL / "requests" / "highlights-plan-109ed95fd0c7a9c3.json"
    v4_plan = read_json(v4_plan_path)
    outcomes = {
        "v2": "Excluded in assistant engineering review: lyrics/ambiguous high-no-speech passage framed as a personal statement",
        "v3": "Excluded in assistant engineering review: generic PC discussion plus song transition",
        "v4": "No clip: stage failed. Chunk-0 returned the same 7.00 s exchange as v1 (below 30 s, rejected; repair failed 3x with the same span); chunk-1 returned a 91.8 s span (above 90 s, rejected); chunk-2 returned []; chunk-3 failed strict validation 3x (14 evidence IDs) and the LLMError stopped the stage before chunk-4.",
    }
    meaning = []
    for label, run in zip(("v2", "v3", "v4"), selection_runs):
        sel = [a for a in run if a["kind"] in ("selection", "selection_repair")]
        cands = describe_candidates(sel, index)
        accepted = describe_candidates([a for a in sel if a["status"] == "completed"], index)
        cache_dir = stage_cache[label]
        result = read_json(cache_dir / "result.json") if (cache_dir / "result.json").exists() else None
        status = read_json(cache_dir / "status.json")
        row = next((r for n, r in rt if r["stage"] == "highlights" and abs((iso_to_dt(r["timestamp_utc"]) - iso_to_dt(max(a["created_at"] or a["request_start_utc"] for a in sel))).total_seconds()) < 60), None)
        line = next((n for n, r in rt if r is row), None)
        selected = None
        if result:
            c = result[0]
            selected = {
                "clip_id": c["clip_id"],
                "span": f"{seg_short(c['start_segment_id'])}-{seg_short(c['end_segment_id'])}",
                "setup": seg_short(c["setup_segment_id"]),
                "payoff": seg_short(c["payoff_segment_id"]),
                "clip_s": [c["start_s"], c["end_s"]],
                "clip_duration_s": round(c["end_s"] - c["start_s"], 2),
                "segments": len(c["segment_ids"]),
                "high_no_speech_flagged_segments": sum(1 for s in c["segment_ids"] if s in flagged),
                "rubric_score": c["rubric_score"],
                "passed_code_validation_eq1": True,
                "padding_applied": False,
            }
        ed = next((r for r in editorial_runs if r[0]["folder_ns"] > run[-1]["folder_ns"]), None) if label != "v4" else None
        entry = {
            "version": label,
            "identifier": "complete_arc_v4 (plan file selection_policy)" if label == "v4" else f"{label} per engineering_review.json (no plan file survives; the shared plan filename was overwritten by v4)",
            "date_time_utc": [sel[0]["request_start_utc"], max(a["created_at"] for a in sel if a["created_at"])],
            "model": {"name": sel[0]["model"], "digest": sel[0]["model_digest"], "options": sel[0]["options"], "placement": "Ollama default (GPU)"},
            "prompt": prompt_info(run, "selection"),
            "repair_prompt": prompt_info(run, "selection_repair"),
            "config_highlight": cfg_mean["highlight"],
            "inputs": {
                "transcript": "same 74-segment pilot transcript (meaningful folder copy; transcript model_digest " + read_json(MEANINGFUL / "transcript.json")["model_digest"][:12] + "...)",
                "chunks_requested": len({a["request_id"] for a in sel if a["kind"] == "selection"}),
                "segments_per_chunk": [len((a["user_payload"] or {}).get("segments", [])) for a in sel if a["kind"] == "selection" and a["attempt"] == 1],
                "timing_given_to_model": True,
                "planned_chunks_v4_plan": [len(c) for c in v4_plan["chunks"]] if label == "v4" else None,
            },
            "requests": attempt_summary(sel),
            "candidates": {
                "returned_incl_failed_attempts": len(cands),
                "returned_by_accepted_responses": len(accepted),
                "accepted_model_spans_within_30_90_s": sum(1 for r in accepted if r["within_duration_bounds"]),
                "accepted_model_span_durations_s": [r["model_span_s"] for r in accepted],
                "detail": cands,
            },
            "setup_payoff_check": ap_summary(cands),
            "selected": selected,
            "stage_cache": {"source": p(cache_dir), "status": status.get("status"), "mtime_utc": mtime_utc(cache_dir / "status.json"), "error": status.get("error")},
            "runtime_jsonl": {"source": f"{p(MEANINGFUL / 'runtime.jsonl')} line {line}", "status": row.get("status") if row else None, "duration_s": row.get("duration_s") if row else None, "requests_total_(attempts)": (row or {}).get("llm_metrics", {}).get("requests_total"), "failed_attempts": (row or {}).get("llm_metrics", {}).get("failed_attempts")},
            "editorial_after_selection": (
                {"request": ed[-1]["request_id"], "start_utc": ed[-1]["request_start_utc"], "status": ed[-1]["status"]} if ed else None
            ),
            "outcome": outcomes[label],
            "evidence_files": [p(MEANINGFUL / "engineering_review.json") + " :: reason", p(cache_dir)] + [p(a["path"]) for a in sel],
        }
        if label == "v2":
            entry["evidence_files"].append(p(VALIDATION / "story-first-attempt.json") + " :: status, reason")
            entry["first_story_record"] = {"status": first_story["status"], "reason": first_story["reason"], "clip_id": first_story["editorial"][0]["clip_id"]}
            within = [r for r in accepted if r["within_duration_bounds"]]
            entry["inferred_code_behaviour"] = {
                "duration_valid_model_spans": [f"{r['start']}-{r['end']} ({r['model_span_s']} s, rubric {r['rubric_score']})" for r in within],
                "selected_after_top_k_1": selected["span"] if selected else None,
                "no_speech_gate": (
                    f"inferred absent in v2: the selected span has {selected['high_no_speech_flagged_segments']} of {selected['segments']} segments flagged high_no_speech, "
                    "a strict majority that the v4/v5 dialogue gate ('exclude a strict majority of high_no_speech_indicator segments', v4 plan :: dialogue_gate) would reject"
                )
                if selected
                else None,
                "caveat": "v2's own plan file was overwritten by the later runs (same filename), so per-candidate rejection reasons for v2 are not on disk; the counts above are recomputed from the returned spans and the transcript.",
            }
        if label == "v4":
            entry["plan"] = {
                "source": p(v4_plan_path),
                "selection_policy": v4_plan.get("selection_policy"),
                "rejected_candidates": [
                    {"chunk": r["chunk_index"], "span": f"{seg_short(r['candidate']['start_segment_id'])}-{seg_short(r['candidate']['end_segment_id'])}", "reason": r["reason"]}
                    for r in v4_plan["rejected_candidates"]
                ],
                "repair_attempts": [{k: v for k, v in r.items() if k in ("chunk_index", "request_id", "status")} for r in v4_plan["repair_attempts"]],
                "has_failed_chunks_field": "failed_chunks" in v4_plan,
                "has_status_field": "status" in v4_plan,
            }
        meaning.append(entry)

    # prompt diffs between consecutive versions
    def sys_text(run, kind="selection"):
        a = next(a for a in run if a["kind"] == kind and a["attempt"] == 1)
        return read_json(a["path"])["request"]["messages"][0]["content"]

    src_h = (SRC / "vtubeclip" / "prompts" / "highlights.txt").read_text(encoding="utf-8")
    src_r = (SRC / "vtubeclip" / "prompts" / "highlights_repair.txt").read_text(encoding="utf-8")
    v4_sys = sys_text(selection_runs[2])
    v4_rep = sys_text(selection_runs[2], "selection_repair")
    diff_v4_v5 = [l for l in difflib.unified_diff(v4_sys.strip().splitlines(), src_h.strip().splitlines(), lineterm="", n=0) if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    diff_v4_v5_rep = [l for l in difflib.unified_diff(v4_rep.strip().splitlines(), src_r.strip().splitlines(), lineterm="", n=0) if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]

    # ---------------- v5 ----------------
    v5_sel = [a for a in full_sel if a["kind"] in ("selection", "selection_repair")]
    v5_plans = sorted((FULL / "requests" / "additional-stories").glob("highlights-plan-*.json"))
    plan_rows = []
    for path in v5_plans:
        d = read_json(path)
        plan_rows.append(
            {
                "source": p(path),
                "selection_policy": d.get("selection_policy"),
                "status": d.get("status"),
                "rejected_candidates": len(d.get("rejected_candidates", [])),
                "candidates_before_selection": len(d.get("candidates_before_selection", [])),
                "repair_attempts": len(d.get("repair_attempts", [])),
                "failed_chunks": len(d.get("failed_chunks", [])),
                "selected": len(d.get("selected_clip_ids", []) or []),
            }
        )
    v5_cands = describe_candidates(v5_sel, read_json_index(FULL / "transcript.json"))
    pilot_ids = set(index)
    v5_on_pilot = [
        a
        for a in pilot + mean
        if a["kind"] in ("selection", "selection_repair") and a["system_prompt_sha256"] in (sha256_text(src_h), sha256_text(src_r))
    ]
    v5 = {
        "version": "v5",
        "identifier": "complete_arc_v5",
        "label_evidence": [
            p(SRC / "vtubeclip" / "highlights.py") + " line 264 (plan['selection_policy'] = 'complete_arc_v5')",
            p(SRC / "vtubeclip" / "pipeline.py") + " line 417 ('selection_policy_version': 'complete_arc_v5')",
            p(ROOT / "tests" / "test_highlights.py") + " line 329 (fixture test asserts complete_arc_v5)",
        ],
        "prompt": {
            "system_prompt_file": p(SRC / "vtubeclip" / "prompts" / "highlights.txt"),
            "system_prompt_sha256": sha256_text(src_h),
            "repair_prompt_file": p(SRC / "vtubeclip" / "prompts" / "highlights_repair.txt"),
            "repair_prompt_sha256": sha256_text(src_r),
            "diff_vs_v4_system_prompt": diff_v4_v5,
            "diff_vs_v4_repair_prompt": diff_v4_v5_rep,
            "code_changes_vs_v4_observable_in_plans": "v5 plans add 'status' (completed / completed_partial / no_complete_story), 'failed_chunks', 'output_word_caps'; in application mode a failed chunk is recorded and the loop continues (src/vtubeclip/highlights.py lines 335-350), whereas the v4 run stopped at its first failed chunk",
        },
        "applied_to_pilot_sample": False,
        "applied_to_pilot_sample_evidence": {
            "audit_requests_on_pilot_transcript_with_v5_prompt": len(v5_on_pilot),
            "engineering_review": eng.get("reason"),
            "validation_md": p(ROOT / "VALIDATION.md") + " lines 221-230 (v5 tested with fixtures only, not proven by new inference)",
            "pilot_segment_ids": len(transcript["segments"]),
            "pilot_or_meaningful_selection_attempts_checked": sum(1 for a in pilot + mean if a["kind"] in ("selection", "selection_repair")),
        },
        "first_live_use": {
            "where": "full stream, 8 assistant-marked windows (outside the pilot sample)",
            "date_time_utc": [v5_sel[0]["request_start_utc"], max(a["created_at"] or a["request_start_utc"] for a in v5_sel)],
            "model": {"name": v5_sel[0]["model"], "digest": v5_sel[0]["model_digest"], "options": v5_sel[0]["options"]},
            "system_prompt_sha256_seen": sorted({a["system_prompt_sha256"] for a in v5_sel if a["kind"] == "selection"}),
            "repair_prompt_sha256_seen": sorted({a["system_prompt_sha256"] for a in v5_sel if a["kind"] == "selection_repair"}),
            "requests": {k: v for k, v in attempt_summary(v5_sel).items() if k != "requests"},
            "plan_files": plan_rows,
            "plan_status_counts": dict(Counter(r["status"] for r in plan_rows)),
            "setup_payoff_check": ap_summary(v5_cands),
            "note": "Window-level funnel details belong to the A1 analysis; these counts are only to place v5 in time.",
        },
    }

    all_with_anchors = [r for v in meaning for r in v["candidates"]["detail"]] + v5_cands
    out = {
        **generated_stamp("selector_versions.py"),
        "task": "TASK 3 - selector versions on the pilot sample (reviewer comment 2)",
        "vtubeclip_importable": have_code,
        "prompt_version_field": {
            "pilot_config": cfg_pilot.get("prompt_version"),
            "meaningful_config": cfg_mean.get("prompt_version"),
            "full_stream_config": read_json(FULL / "config.json").get("prompt_version"),
            "finding": "prompt_version stayed 'v1' in every config and plan although the selection prompt changed five times; versions are identified here by system-prompt SHA-256 and the plan's selection_policy field.",
        },
        "versions": [v1] + meaning + [v5],
        "setup_equals_payoff_overall": {
            "scope": "all candidates returned by the model in v2, v3, v4 (pilot sample) and v5 (full-stream windows), including candidates inside rejected attempts; v1 had no setup/payoff fields",
            **ap_summary(all_with_anchors),
            "reading": "No candidate ever had setup == payoff (a = p). Every candidate with anchors set setup == start and payoff == end, i.e. the anchors repeated the boundaries and located nothing inside the span.",
        },
        "engineering_review": {"source": p(MEANINGFUL / "engineering_review.json"), "mtime_utc": mtime_utc(MEANINGFUL / "engineering_review.json"), **eng},
        "summary_table_columns": {
            "requests/attempts": "logical selection (+repair) requests / HTTP attempts",
            "model_candidates": "candidates in accepted responses (excludes candidates inside rejected attempts)",
            "model_spans_30_90_s": "of those, model spans already within the 30-90 s bounds (before any padding)",
            "selected_clips": "clips kept after code validation, padding (v1 only) and top-k",
        },
        "summary_table": [
            {
                "version": "v1",
                "when_utc": v1["date_time_utc"],
                "model": "qwen3:8b, GPU",
                "requests/attempts": f"{v1['requests']['logical_requests']}/{v1['requests']['http_attempts']}",
                "model_candidates": v1["candidates"]["returned_by_accepted_responses"],
                "model_spans_30_90_s": v1["candidates"]["model_spans_within_30_90_s_before_padding"],
                "selected_clips": 1,
                "outcome": (
                    f"all {len(v1['candidates']['model_span_durations_s'])} model spans were "
                    f"{min(v1['candidates']['model_span_durations_s'])}-{max(v1['candidates']['model_span_durations_s'])} s and were padded by code to >= 30 s; "
                    f"top-1 = {v1['selected']['model_span_duration_s']} s exchange padded to {v1['selected']['clip_duration_s']} s "
                    f"({v1['selected']['clip_segments']} segments); delivered and translated"
                ),
            }
        ]
        + [
            {
                "version": m["version"],
                "when_utc": m["date_time_utc"],
                "model": "qwen3:8b, GPU",
                "requests/attempts": f"{m['requests']['logical_requests']}/{m['requests']['http_attempts']}",
                "model_candidates": m["candidates"]["returned_by_accepted_responses"],
                "model_spans_30_90_s": m["candidates"]["accepted_model_spans_within_30_90_s"],
                "selected_clips": 1 if m["selected"] else 0,
                "outcome": m["outcome"],
            }
            for m in meaning
        ]
        + [
            {
                "version": "v5",
                "when_utc": v5["first_live_use"]["date_time_utc"],
                "model": "qwen3:4b (full-stream windows only)",
                "requests/attempts": f"{v5['first_live_use']['requests']['logical_requests']}/{v5['first_live_use']['requests']['http_attempts']}",
                "model_candidates": None,
                "model_spans_30_90_s": None,
                "selected_clips": sum(r["selected"] for r in plan_rows),
                "outcome": "never run on the pilot sample; on the 8 full-stream windows: " + ", ".join(f"{k} x{v}" for k, v in Counter(r["status"] for r in plan_rows).items()),
            }
        ],
    }
    write_json("selector_versions.json", out)
    print("versions:", [v["version"] for v in out["versions"]], "| a=p:", out["setup_equals_payoff_overall"]["setup_equals_payoff_count"])


def read_json_index(path):
    return transcript_index(path)[1]


if __name__ == "__main__":
    main()

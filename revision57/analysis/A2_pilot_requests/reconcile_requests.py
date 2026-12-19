"""TASK 1 - reconcile the translation request count (reviewer comment 5).

Reads the per-request audit records (requests/<id>/attempt-N.json), runtime.jsonl,
stage-*.json, translation plans, translation_cache/ and translations/ of the
pilot project and the full-stream project, and writes reconciliation.json.
Read-only; no inference.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

from common import (
    FULL,
    GLOSSARY,
    MEANINGFUL,
    MODE_LABEL,
    PILOT,
    char_classes,
    describe,
    generated_stamp,
    has_japanese,
    iso_to_dt,
    load_attempts,
    mtime_utc,
    ns_to_utc,
    p,
    read_json,
    requests_from_attempts,
    runtime_rows,
    sessions,
    sha256_file,
    sha256_text,
    try_import_vtubeclip,
    write_json,
)


def glossary_info(payload: dict | None) -> dict | None:
    if not payload or "glossary" not in payload:
        return None
    entries = payload["glossary"]
    classes = [char_classes(e.get("source_term", "")) for e in entries]
    lost = all(set(c) == {"?"} for c in classes)
    return {
        "entries": len(entries),
        "entity_types": [e.get("entity_type") for e in entries],
        "source_term_character_classes": classes,
        "source_term_character_classes_legend": "J = Japanese character, ? = literal question mark (U+003F); the terms themselves are not reproduced",
        "japanese_characters_present": any("J" in c for c in classes),
        "all_source_terms_are_question_marks": lost,
        "glossary_payload_sha256": sha256_text(json.dumps(entries, ensure_ascii=False, sort_keys=True)),
        "glossary_payload_sha256_definition": "sha256 of json.dumps(payload['glossary'], ensure_ascii=False, sort_keys=True) as sent in the user message",
    }


def match_runtime(rows, stage: str, after_iso: str, window_s: float = 120.0):
    after = iso_to_dt(after_iso)
    for number, row in rows:
        if row.get("stage") != stage:
            continue
        delta = (iso_to_dt(row["timestamp_utc"]) - after).total_seconds()
        if 0 <= delta <= window_s:
            return number, row
    return None, None


def match_stage_file(requests_dir, stage: str, after_iso: str, window_s: float = 120.0):
    after = iso_to_dt(after_iso).timestamp()
    for path in sorted(requests_dir.glob("stage-*.json")):
        ns = int(path.stem.rsplit("-", 1)[1])
        data = read_json(path)
        if data.get("stage") == stage and 0 <= ns / 1e9 - after <= window_s:
            return path, data
    return None, None


def run_rows(project_key, project_dir, requests_dir, attempts, runtime):
    """Translation runs = (client session, mode)."""
    runs = []
    for session in sessions(attempts):
        by_mode = defaultdict(list)
        for row in session:
            if row["kind"] == "translation":
                by_mode[row["mode"]].append(row)
        for mode, rows in by_mode.items():
            reqs = requests_from_attempts(rows)
            created = [r["created_at"] for r in rows if r["created_at"]]
            last_created = max(created, key=iso_to_dt) if created else None
            gl = glossary_info(rows[0]["user_payload"])
            stage = f"translation_{mode}"
            line, rt = match_runtime(runtime, stage, last_created) if last_created else (None, None)
            sfile, sdata = match_stage_file(requests_dir, stage, last_created) if last_created else (None, None)
            lat = [r["latency_s"] for r in rows]
            tot = [r["total_duration_ns"] / 1e9 for r in rows if r["total_duration_ns"] is not None]
            load = [r["load_duration_ns"] / 1e9 for r in rows if r["load_duration_ns"] is not None]
            tps = [
                r["eval_count"] / (r["eval_duration_ns"] / 1e9)
                for r in rows
                if r["eval_count"] and r["eval_duration_ns"]
            ]
            pe = [r["prompt_eval_count"] for r in rows if r["prompt_eval_count"] is not None]
            ev = [r["eval_count"] for r in rows if r["eval_count"] is not None]
            opts = rows[0]["options"] or {}
            label = f"{MODE_LABEL[mode]} ({mode})" + (" full stream" if project_key.startswith("full") else " pilot")
            if mode == "context_glossary" and gl:
                label += " initial (glossary source terms reduced to '?')" if gl["all_source_terms_are_question_marks"] else " repeat after glossary encoding repair"
            runs.append(
                {
                    "project": project_key,
                    "run_label": label,
                    "mode": mode,
                    "model": rows[0]["model"],
                    "model_digest": rows[0]["model_digest"],
                    "options": opts,
                    "placement": "CPU (num_gpu=0)" if opts.get("num_gpu") == 0 else "Ollama default placement (GPU)",
                    "first_request_start_utc": ns_to_utc(min(r["folder_ns"] for r in rows)),
                    "last_response_created_at_utc": last_created,
                    "distinct_target_segment_ids": len({r["target"] for r in reqs}),
                    "target_id_range": [sorted(r["target"] for r in reqs)[0], sorted(r["target"] for r in reqs)[-1]],
                    "logical_requests": len(reqs),
                    "http_attempts": len(rows),
                    "retries_attempt_gt_1": sum(1 for r in rows if (r["attempt"] or 0) > 1),
                    "failed_attempts": sum(1 for r in rows if r["status"] != "completed"),
                    "failed_attempts_by_class": dict(Counter(r["error_class"] for r in rows if r["error_class"])),
                    "truncated_responses_done_reason_length": sum(1 for r in rows if r["done_reason"] == "length"),
                    "first_attempt_accepted": sum(1 for r in reqs if r["first_attempt_ok"]),
                    "final_failures": sum(1 for r in reqs if not r["accepted"]),
                    "accepted_outputs": sum(1 for r in reqs if r["accepted"]),
                    "latency_s_client": describe(lat),
                    "ollama_total_duration_s": describe(tot),
                    "ollama_load_duration_s": describe(load),
                    "decode_tokens_per_s": describe(tps, 1),
                    "mean_prompt_eval_count": round(sum(pe) / len(pe), 2) if pe else None,
                    "sum_prompt_eval_count": sum(pe),
                    "mean_eval_count": round(sum(ev) / len(ev), 2) if ev else None,
                    "sum_eval_count": sum(ev),
                    "glossary": gl,
                    "runtime_jsonl": (
                        {
                            "source": f"{p(project_dir / 'runtime.jsonl')} line {line}",
                            "timestamp_utc": rt["timestamp_utc"],
                            "stage": rt["stage"],
                            "duration_s": rt.get("duration_s"),
                            "processed_audio_s": rt.get("processed_audio_s"),
                            "rtf": rt.get("rtf"),
                            "cache_hit": rt.get("cache_hit"),
                            "vram_peak_mb": rt.get("vram_peak_mb"),
                            "ram_peak_mb_python_tree": rt.get("ram_peak_mb"),
                            "llm_metrics_requests_total_(=HTTP attempts)": (rt.get("llm_metrics") or {}).get("requests_total"),
                            "llm_metrics_failed_attempts": (rt.get("llm_metrics") or {}).get("failed_attempts"),
                            "llm_metrics_cache_hits": (rt.get("llm_metrics") or {}).get("cache_hits"),
                        }
                        if rt
                        else None
                    ),
                    "stage_file": {"source": p(sfile), **{k: sdata.get(k) for k in ("requests_total", "failed_attempts", "cache_hits", "duration_s", "status")}} if sfile else None,
                    "audit_folders": [p(requests_dir / r["folder"]) for r in reqs],
                    "_requests": reqs,
                }
            )
    return runs


def cache_only_runs(project_key, project_dir, runtime):
    out = []
    for number, row in runtime:
        stage = row.get("stage", "")
        lm = row.get("llm_metrics") or {}
        if stage.startswith("translation_") and lm.get("requests_total") == 0 and (lm.get("cache_hits") or 0) > 0:
            out.append(
                {
                    "project": project_key,
                    "source": f"{p(project_dir / 'runtime.jsonl')} line {number}",
                    "timestamp_utc": row["timestamp_utc"],
                    "stage": stage,
                    "mode_label": MODE_LABEL[stage.replace("translation_", "")],
                    "cache_hits": lm.get("cache_hits"),
                    "llm_requests_sent": lm.get("requests_total"),
                }
            )
    return out


def verify_cache(project_key, project_dir, attempts, have_code):
    cache_root = project_dir / "translation_cache"
    dirs = sorted(d for d in cache_root.iterdir() if d.is_dir())
    per_mode = Counter(d.name.rsplit("-", 1)[0] for d in dirs)
    keys_per_target_dir = Counter(len([k for k in d.iterdir() if k.is_dir()]) for d in dirs)
    total_keys = sum(len([k for k in d.iterdir() if k.is_dir()]) for d in dirs)
    result = {
        "source": p(cache_root),
        "target_directories_by_mode": dict(per_mode),
        "cache_keys_total": total_keys,
        "keys_per_target_directory_histogram": {str(k): v for k, v in keys_per_target_dir.items()},
    }
    if not have_code:
        result["key_recomputation"] = {"status": "not_computed", "reason": "vtubeclip not importable"}
        return result
    from vtubeclip.cache import stable_hash
    from vtubeclip.config import LLMConfig

    cfg = read_json(project_dir / "config.json")
    transcript = read_json(project_dir / "transcript.json")
    llm = LLMConfig(**cfg["llm"]).model_dump(mode="json")
    matched = 0
    revisits = []
    missing = []
    per_run_hits = Counter()
    for row in attempts:
        if row["kind"] != "translation" or row["attempt"] != 1:
            continue
        system = read_json(row["path"])["request"]["messages"][0]["content"]
        key = stable_hash(
            {
                "mode": row["mode"],
                "source_asr_digest": transcript["model_digest"],
                "payload": row["user_payload"],
                "model": cfg["llm"]["model"],
                "model_digest": row["model_digest"],
                "decoding": llm,
                "prompt": system,
                "prompt_version": cfg["prompt_version"],
                "synthetic": transcript["synthetic"],
            }
        )
        stage = f"translation-{row['mode']}-{stable_hash(row['target'])[:16]}"
        folder = cache_root / stage / key
        if not folder.is_dir():
            missing.append(row["folder"])
            continue
        matched += 1
        hist = folder / "attempt_history.jsonl"
        n_hist = len(hist.read_text(encoding="utf-8").splitlines()) if hist.exists() else 0
        if n_hist:
            revisits.append(
                {
                    "mode": row["mode"],
                    "request_start_utc": row["request_start_utc"],
                    "target": row["target"].rsplit(":", 1)[-1],
                    "revisits_recorded": n_hist,
                    "attempt_history_mtime_utc": mtime_utc(hist),
                }
            )
            per_run_hits[(row["mode"], row["request_start_utc"][:16])] += n_hist
    result["key_recomputation"] = {
        "method": "vtubeclip.cache.stable_hash over {mode, source_asr_digest, payload (decoded user message), model, model_digest, decoding=LLMConfig(config.json llm).model_dump, prompt (system message of attempt 1), prompt_version, synthetic}, exactly as in src/vtubeclip/translate.py (translate_segments, cache key)",
        "audit_requests_checked": matched + len(missing),
        "matched_existing_cache_key": matched,
        "unmatched_audit_folders": missing,
        "keys_with_recorded_revisits(cache hits)": len(revisits),
        "revisits_by_mode_and_request_minute": {f"{m} requests started {t}": n for (m, t), n in per_run_hits.items()},
        "revisit_detail": revisits,
        "note": "StageCache.run appends the previous status to attempt_history.jsonl on every revisit of a key (src/vtubeclip/cache.py lines 86-91); a revisit that finds a completed artifact is a cache hit.",
    }
    return result


def final_output_link(project_dir, runs):
    """Which run produced the translations/<mode>.json now on disk?"""
    out = []
    for mode in ("segment", "context", "context_glossary"):
        path = project_dir / "translations" / f"{mode}.json"
        if not path.exists():
            continue
        final = {t["segment_id"]: t["text_en"] for t in read_json(path)["translations"]}
        for run in runs:
            if run["mode"] != mode:
                continue
            texts = {
                r["target"]: r["attempts"][-1]["validated_response"]["text_en"]
                for r in run["_requests"]
                if r["accepted"]
            }
            same = sum(1 for k, v in texts.items() if final.get(k) == v)
            out.append(
                {
                    "translations_file": p(path),
                    "mode_label": MODE_LABEL[mode],
                    "run_label": run["run_label"],
                    "run_first_request_start_utc": run["first_request_start_utc"],
                    "segments_in_file": len(final),
                    "segments_with_identical_text_to_this_run": same,
                    "file_is_output_of_this_run": same == len(final) == len(texts),
                }
            )
    return out


def content_checks(runs):
    rows = []
    for run in runs:
        ja, same_as_source, notes, applied = [], [], 0, 0
        for req in run["_requests"]:
            if not req["accepted"]:
                continue
            final = req["attempts"][-1]
            vr = final["validated_response"]
            src = (final["user_payload"] or {}).get("target", {}).get("text_ja", "")
            if has_japanese(vr["text_en"]):
                ja.append(
                    {
                        "segment": req["target"].rsplit(":", 1)[-1],
                        "text_en_chars": len(vr["text_en"]),
                        "identical_to_source_text_ja": vr["text_en"].strip() == src.strip(),
                    }
                )
            if vr["text_en"].strip() == src.strip():
                same_as_source.append(req["target"].rsplit(":", 1)[-1])
            notes += bool((vr.get("uncertainty_note") or "").strip())
            applied += bool(vr.get("applied_glossary_terms"))
        rows.append(
            {
                "project": run["project"],
                "run_label": run["run_label"],
                "accepted_outputs": run["accepted_outputs"],
                "outputs_containing_japanese_characters": len(ja),
                "japanese_output_detail": ja,
                "outputs_identical_to_japanese_source": same_as_source,
                "outputs_with_uncertainty_note": notes,
                "outputs_reporting_applied_glossary_terms": applied,
            }
        )
    return rows


def revalidate_translations(runs, have_code):
    if not have_code:
        return {"status": "not_computed", "reason": "vtubeclip not importable"}
    from vtubeclip.schemas import GlossaryEntry, Translation, TranslationMode
    from vtubeclip.translate import validate_translation

    checked = passed = 0
    failures = []
    for run in runs:
        for req in run["_requests"]:
            for att in req["attempts"]:
                checked += 1
                try:
                    item = Translation.model_validate_json(att["content"])
                    glossary = [GlossaryEntry.model_validate(g) for g in (att["user_payload"] or {}).get("glossary", [])]
                    # The shipped validator also rejects copies of the Japanese source (needs source_ja).
                    source_ja = ((att["user_payload"] or {}).get("target") or {}).get("text_ja")
                    validate_translation(
                        item, att["target"], TranslationMode(att["mode"]), glossary, source_ja=source_ja
                    )
                    if att["done_reason"] != "stop" or att["done"] is not True:
                        raise ValueError("not a complete response")
                    passed += 1
                except Exception as exc:  # noqa: BLE001
                    failures.append({"folder": att["folder"], "attempt": att["attempt"], "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
    return {
        "method": "Re-parse every translation attempt's raw message content with the final code: vtubeclip.schemas.Translation.model_validate_json + vtubeclip.translate.validate_translation (target ID match, glossary-term subset of the glossary actually sent, no duplicates, no copy of the Japanese source, not mostly Japanese script) + done=true and done_reason=stop",
        "attempts_checked": checked,
        "attempts_passing": passed,
        "failures": failures,
    }


def non_translation(project_key, attempts):
    reqs = requests_from_attempts(attempts)
    table = {}
    for kind in sorted({r["kind"] for r in reqs}):
        sub = [r for r in reqs if r["kind"] == kind]
        atts = [a for r in sub for a in r["attempts"]]
        table[kind] = {
            "logical_requests": len(sub),
            "http_attempts": len(atts),
            "retries_attempt_gt_1": sum(1 for a in atts if (a["attempt"] or 0) > 1),
            "failed_attempts": sum(1 for a in atts if a["status"] != "completed"),
            "failed_attempts_by_class": dict(Counter(a["error_class"] for a in atts if a["error_class"])),
            "requests_first_attempt_accepted": sum(1 for r in sub if r["first_attempt_ok"]),
            "requests_accepted_after_retries": sum(1 for r in sub if r["accepted"]),
            "requests_final_failure": sum(1 for r in sub if not r["accepted"]),
            "final_failure_request_ids": [f"{r['request_id']} @ {ns_to_utc(r['folder_ns'])}" for r in sub if not r["accepted"]],
        }
    return table


def validity_definitions(all_reqs_by_scope):
    out = {}
    for scope, reqs in all_reqs_by_scope.items():
        atts = [a for r in reqs for a in r["attempts"]]
        out[scope] = {
            "D1_attempt_level_all_responses_incl_retries": f"{sum(a['status'] == 'completed' for a in atts)}/{len(atts)}",
            "D2_first_response_per_request": f"{sum(r['first_attempt_ok'] for r in reqs)}/{len(reqs)}",
            "D3_accepted_outputs_after_retries": f"{sum(r['accepted'] for r in reqs)}/{len(reqs)}",
        }
    return out


def main():
    have_code, import_error = try_import_vtubeclip()
    pilot_att = load_attempts(PILOT / "requests")
    full_att = load_attempts(FULL / "requests")
    full_sel_att = load_attempts(FULL / "requests" / "additional-stories")
    mean_att = load_attempts(MEANINGFUL / "requests")
    pilot_rt = runtime_rows(PILOT)
    full_rt = runtime_rows(FULL)

    runs = run_rows("pilot_5min_c4db33ee", PILOT, PILOT / "requests", pilot_att, pilot_rt)
    runs += run_rows("full_stream_850a0554", FULL, FULL / "requests", full_att, full_rt)
    runs.sort(key=lambda r: r["first_request_start_utc"])

    total_requests = sum(r["logical_requests"] for r in runs)
    final_pilot = [r for r in runs if r["project"].startswith("pilot") and "initial" not in r["run_label"]]
    superseded = [r for r in runs if "initial" in r["run_label"]]
    full_runs = [r for r in runs if r["project"].startswith("full")]

    decomposition = [
        {
            "component": r["run_label"] + (" [superseded; not used in any export]" if "initial" in r["run_label"] else ""),
            "project": r["project"],
            "requests": r["logical_requests"],
            "first_request_start_utc": r["first_request_start_utc"],
            "last_response_created_at_utc": r["last_response_created_at_utc"],
            "model": r["model"],
            "placement": r["placement"],
        }
        for r in runs
    ]
    headline = {
        "translation_requests_in_audit_records": total_requests,
        "decomposition": decomposition,
        "equation": f"{total_requests} = {sum(r['logical_requests'] for r in final_pilot)} (final pilot M0+M1+M2, 11 targets x 3 modes) + {sum(r['logical_requests'] for r in superseded)} (initial M2 run sent with the glossary whose Japanese source terms had become '?', superseded) + {sum(r['logical_requests'] for r in full_runs)} (full-stream M1, Qwen3 4B, CPU)",
        "reviewer_hypothesis_204_equals_193_plus_11_initial_M2": total_requests == 204
        and sum(r["logical_requests"] for r in superseded) == 11
        and sum(r["logical_requests"] for r in final_pilot) + sum(r["logical_requests"] for r in full_runs) == 193,
        "http_attempts_total": sum(r["http_attempts"] for r in runs),
        "retries_total": sum(r["retries_attempt_gt_1"] for r in runs),
        "failed_attempts_total": sum(r["failed_attempts"] for r in runs),
        "truncated_responses_total": sum(r["truncated_responses_done_reason_length"] for r in runs),
        "final_failures_total": sum(r["final_failures"] for r in runs),
        "accepted_outputs_total": sum(r["accepted_outputs"] for r in runs),
        "distinct_targets": {
            "pilot_5min": len({q["target"] for r in runs if r["project"].startswith("pilot") for q in r["_requests"]}),
            "full_stream": len({q["target"] for r in full_runs for q in r["_requests"]}),
        },
        "mode_outputs_in_final_artifacts": "pilot: 3 mode outputs x 11 targets = 33 (translations/segment.json, context.json, context_glossary.json); full stream: 1 mode output x 160 targets (translations/context.json). Accepted outputs in use = 193; 11 accepted initial-M2 outputs remain only in translation_cache/ and the audit records.",
        "translation_requests_in_meaningful_folder": sum(1 for a in mean_att if a["kind"] == "translation"),
        "sources": [
            p(PILOT / "requests") + "/*/attempt-*.json (request_id prefix 'translation-')",
            p(FULL / "requests") + "/*/attempt-*.json (request_id prefix 'translation-')",
            p(MEANINGFUL / "requests") + "/*/attempt-*.json (contains no translation requests)",
        ],
    }

    glossary_timeline = {
        "initial_M2_requests_utc": [superseded[0]["first_request_start_utc"], superseded[0]["last_response_created_at_utc"]] if superseded else None,
        "initial_M2_glossary_payload": superseded[0]["glossary"] if superseded else None,
        "cache_hit_resume_before_repair": "see cache_only_runs (runtime.jsonl line 22, 2026-10-01T17:30:57Z: 11 M2 cache hits on the initial keys)",
        "glossary_file": {
            "path": p(GLOSSARY),
            "mtime_utc": mtime_utc(GLOSSARY),
            "sha256": sha256_file(GLOSSARY),
            "matches_translation_settings_glossary_hash": sha256_file(GLOSSARY) == read_json(PILOT / "translation_settings.json").get("glossary_hash"),
            "translation_settings_source": p(PILOT / "translation_settings.json") + " :: glossary_hash",
            "pilot_modes_source": p(PILOT.parent / "validation" / "pilot_modes.json") + " :: glossary_sha256, glossary_utf8_validated",
        },
        "repeat_M2_requests_utc": [r for r in runs if "repeat" in r["run_label"]][0]["first_request_start_utc"],
        "repeat_M2_glossary_payload": [r for r in runs if "repeat" in r["run_label"]][0]["glossary"],
        "pre_repair_glossary_file_hash": "unknown: the pre-repair glossary.csv was overwritten in place (mtime above); only the payload actually sent is recoverable from the audit records",
        "narrative_source": p(PILOT.parents[1] / "VALIDATION.md") + " lines 92-99 (encoding loss, repair as UTF-8, only M2 re-translated and re-exported)",
    }

    initial = superseded[0] if superseded else None
    repeat = [r for r in runs if "repeat" in r["run_label"]]
    m2_diff = None
    if initial and repeat:
        a = {q["target"]: q["attempts"][-1]["validated_response"]["text_en"] for q in initial["_requests"]}
        b = {q["target"]: q["attempts"][-1]["validated_response"]["text_en"] for q in repeat[0]["_requests"]}
        m2_diff = {
            "targets_compared": len(a),
            "targets_with_different_text_en": sum(1 for k in a if a[k] != b.get(k)),
            "different_segments": sorted(k.rsplit(":", 1)[-1] for k in a if a[k] != b.get(k)),
            "note": "Both runs used identical prompt, model digest, options and context; only the glossary payload differed. Neither run reported an applied glossary term.",
        }

    all_scopes = {}
    pilot_reqs = requests_from_attempts(pilot_att)
    full_reqs = requests_from_attempts(full_att + full_sel_att)
    mean_reqs = requests_from_attempts(mean_att)
    tr = [q for r in runs for q in r["_requests"]]
    all_scopes["translation_all_204"] = tr
    all_scopes["translation_pilot"] = [q for q in pilot_reqs if q["kind"] == "translation"]
    all_scopes["translation_full_stream"] = [q for q in full_reqs if q["kind"] == "translation"]
    for name, reqs in (("pilot", pilot_reqs), ("full_stream", full_reqs), ("meaningful_selection_experiments", mean_reqs)):
        all_scopes[f"{name}_all_llm_requests_incl_probes"] = reqs
        all_scopes[f"{name}_non_translation_excl_probes"] = [q for q in reqs if q["kind"] not in ("translation", "capability_probe")]

    cache_pilot = verify_cache("pilot", PILOT, pilot_att, have_code)
    revisits = (cache_pilot.get("key_recomputation") or {}).get("revisit_detail") or []
    for label, run in (("initial", initial), ("repeat", repeat[0] if repeat else None)):
        if not run:
            continue
        times = sorted(r["attempt_history_mtime_utc"] for r in revisits if r["request_start_utc"][:16] == run["first_request_start_utc"][:16])
        glossary_timeline[f"cache_hits_on_{label}_keys"] = {
            "keys_revisited": len(times),
            "revisit_time_range_utc": [times[0], times[-1]] if times else None,
            "source": "translation_cache/translation-context_glossary-*/<key>/attempt_history.jsonl mtimes (keys recomputed from the audit payloads)",
        }
    glossary_timeline.pop("cache_hit_resume_before_repair", None)
    hl_line, hl_row = next(((n, r) for n, r in pilot_rt if r.get("stage") == "highlights" and not r.get("cache_hit")), (None, None))
    hl_reqs = [q for q in pilot_reqs if q["kind"] == "selection"]

    out = {
        **generated_stamp("reconcile_requests.py"),
        "task": "TASK 1 - reconcile the translation request count (reviewer comment 5)",
        "vtubeclip_importable": have_code,
        "vtubeclip_import_error": import_error,
        "headline": headline,
        "translation_runs": [{k: v for k, v in r.items() if k != "_requests"} for r in runs],
        "cache_only_translation_runs": cache_only_runs("pilot_5min_c4db33ee", PILOT, pilot_rt) + cache_only_runs("full_stream_850a0554", FULL, full_rt),
        "glossary_repair_timeline": glossary_timeline,
        "initial_vs_repeat_M2_outputs": m2_diff,
        "translation_cache": {
            "pilot": cache_pilot,
            "full_stream": verify_cache("full_stream", FULL, full_att, have_code),
        },
        "final_translation_files": final_output_link(PILOT, [r for r in runs if r["project"].startswith("pilot")])
        + final_output_link(FULL, full_runs),
        "schema_validity": {
            "what_counts_as_valid_in_code": "An attempt is 'completed' only if HTTP 2xx, done=true and done_reason!='length' (else 'incomplete/truncated response'), no tool calls, no thinking text, non-empty content, pydantic schema validation of the JSON (schema_class.model_validate_json) AND the application validator pass; otherwise status 'failed' with the error recorded (src/vtubeclip/llm.py). At the time of the pilot (October 2026, code not versioned) the translation validator checked only target-ID equality and that applied_glossary_terms is a duplicate-free subset of the supplied glossary (empty outside M2), not that text_en is English; the shipped validator (src/vtubeclip/translate.py, validate_translation) also rejects copies of the Japanese source and mostly-Japanese text, see translation_revalidation_with_final_code.",
            "definitions": {
                "D1": "attempt level: every HTTP response, including retries, counts (all initial responses and all retry responses)",
                "D2": "first response per logical request (initial responses only)",
                "D3": "accepted outputs: logical requests that ended with an accepted output after at most 'retries' retries",
            },
            "numbers": validity_definitions(all_scopes),
            "translation_revalidation_with_final_code": revalidate_translations(runs, have_code),
            "interpretation": "For the 204 translation requests D1 = D2 = D3 = 204/204 because no translation attempt failed and none was retried, so 'all 204 translation requests returned schema-valid output' holds under every definition. For non-translation stages the definitions differ (see numbers).",
        },
        "translation_content_checks_beyond_schema": content_checks(runs),
        "non_translation_llm_requests": {
            "pilot_5min_c4db33ee": non_translation("pilot", [a for a in pilot_att if a["kind"] != "translation"]),
            "full_stream_850a0554_requests": non_translation("full", [a for a in full_att if a["kind"] != "translation"]),
            "full_stream_850a0554_requests_additional_stories": non_translation("full_sel", full_sel_att),
            "meaningful_selection_experiments_on_pilot_sample": non_translation("meaningful", mean_att),
            "sources": [p(PILOT / "requests"), p(FULL / "requests"), p(FULL / "requests" / "additional-stories"), p(MEANINGFUL / "requests")],
            "note": "capability_probe = the structured-output probe sent before each LLM stage/client session; selection_repair = 'highlights-repair-chunk-N'. A request is one audit folder; attempts are attempt-N.json files inside it.",
        },
        "runtime_counter_semantics": {
            "finding": "runtime.jsonl llm_metrics.requests_total counts HTTP attempts, not logical requests (it is incremented once per attempt in src/vtubeclip/llm.py line 494).",
            "example": (
                f"pilot runtime.jsonl line {hl_line} (highlights, {hl_row['timestamp_utc']}): requests_total={hl_row['llm_metrics']['requests_total']}, "
                f"failed_attempts={hl_row['llm_metrics']['failed_attempts']} for {len(hl_reqs)} logical requests "
                f"({', '.join(q['request_id'] + ' x' + str(q['n_attempts']) for q in hl_reqs)})"
            )
            if hl_row
            else None,
            "source": p(PILOT / "runtime.jsonl") + f" line {hl_line}; " + p(PILOT / "requests") + "/*/attempt-*.json (request_id highlights-chunk-*)",
        },
    }
    write_json("reconciliation.json", out)
    print("translation requests:", total_requests, "| equation:", headline["equation"])


if __name__ == "__main__":
    main()

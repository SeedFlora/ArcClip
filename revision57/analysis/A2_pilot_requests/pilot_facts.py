"""TASK 4 - confirm or correct the pilot-sample numbers used in the paper.

Each fact lists the paper's claim, the value read or computed from files, a
status (confirmed / confirmed_with_nuance / corrected / not_verifiable) and the
exact source. The subtitle formatter of the project is re-run on CPU (no
inference) to cross-check stored quality reports and to score the superseded
initial-M2 outputs. Writes pilot_facts.json.
"""

from __future__ import annotations

import json
import statistics

from common import (
    GLOSSARY,
    MODE_LABEL,
    PILOT,
    VALIDATION,
    generated_stamp,
    has_japanese,
    load_attempts,
    p,
    read_json,
    requests_from_attempts,
    runtime_rows,
    try_import_vtubeclip,
    write_json,
)

CLIP = "clip-9c2ddfb59d97df48"


def fact(topic, claim, value, status, source, note=None):
    row = {"topic": topic, "paper_claim": claim, "value_from_files": value, "status": status, "source": source}
    if note:
        row["note"] = note
    return row


def main():
    have_code, import_error = try_import_vtubeclip()
    att = load_attempts(PILOT / "requests")
    rt = runtime_rows(PILOT)
    rt_by_line = dict(rt)
    transcript = read_json(PILOT / "transcript.json")
    segs = transcript["segments"]
    facts = []

    # ---- ASR ----
    asr_line, asr = next((n, r) for n, r in rt if r["stage"] == "asr" and r["status"] == "completed" and not r["cache_hit"])
    asr_fail = [(n, r) for n, r in rt if r["stage"] == "asr" and r["status"] == "failed"]
    meta = transcript["metadata"]
    facts.append(
        fact(
            "ASR wall time",
            "ASR took 24.2 s",
            {"duration_s": asr["duration_s"], "rounded": round(asr["duration_s"], 1), "worker_wall_duration_s": meta["wall_duration_s"], "worker_inference_s": meta["chunks"][0]["inference_s"]},
            "confirmed",
            f"{p(PILOT / 'runtime.jsonl')} line {asr_line} :: duration_s; {p(PILOT / 'transcript.json')} :: metadata.wall_duration_s, metadata.chunks[0].inference_s",
            f"A preceding ASR attempt failed (runtime.jsonl line {asr_fail[0][0]}, {round(asr_fail[0][1]['duration_s'], 2)} s, 'ASR worker failed with exit 1'); its stderr.log was overwritten by the successful retry in the same worker-job folder, so the cause is not recoverable." if asr_fail else None,
        )
    )
    facts.append(fact("ASR model load", "including 3.9 s of model loading", {"model_load_s": asr["model_load_s"], "rounded": round(asr["model_load_s"], 1)}, "confirmed", f"{p(PILOT / 'runtime.jsonl')} line {asr_line} :: model_load_s; transcript.json :: metadata.chunks[0].model_load_s = {meta['chunks'][0]['model_load_s']}"))
    facts.append(fact("ASR RTF", "RTF 0.081", {"rtf": asr["rtf"], "rounded": round(asr["rtf"], 3), "recomputed": round(asr["duration_s"] / asr["processed_audio_s"], 4), "processed_audio_s": asr["processed_audio_s"]}, "confirmed", f"{p(PILOT / 'runtime.jsonl')} line {asr_line} :: rtf = duration_s / processed_audio_s"))

    # ---- segments / flags ----
    flagged = [s for s in segs if "high_no_speech_indicator" in s["review_flags"]]
    all_flags = sorted({f for s in segs for f in s["review_flags"]})
    facts.append(
        fact(
            "ASR segments and no-speech flags",
            "74 segments, 22 of which carried the no-speech flag",
            {
                "segments": len(segs),
                "flagged_high_no_speech": len(flagged),
                "distinct_flag_types": all_flags,
                "min_no_speech_prob_flagged": min(s["no_speech_prob"] for s in flagged),
                "max_no_speech_prob_unflagged": max(s["no_speech_prob"] for s in segs if s not in flagged),
                "threshold_in_code": ">= 0.6 (src/vtubeclip/asr.py line 166)",
                "time_range_s": [segs[0]["start_s"], segs[-1]["end_s"]],
            },
            "confirmed",
            f"{p(PILOT / 'transcript.json')} :: segments[].review_flags, segments[].no_speech_prob",
        )
    )

    # ---- summary ----
    summ = [r for r in requests_from_attempts(att) if r["kind"] == "summary"]
    first = summ[0]
    first_attempts = [
        {
            "attempt": a["attempt"],
            "status": a["status"],
            "error": a["error"],
            "done_reason": a["done_reason"],
            "prompt_eval_count": a["prompt_eval_count"],
            "eval_count": a["eval_count"],
            "prompt_plus_output_tokens": (a["prompt_eval_count"] or 0) + (a["eval_count"] or 0),
            "num_ctx": a["options"]["num_ctx"],
            "num_predict": a["options"]["num_predict"],
            "record_has_token_estimator_field": a["has_token_estimator_field"],
        }
        for a in first["attempts"]
    ]
    sum_fail_line, sum_fail = next((n, r) for n, r in rt if r["stage"] == "summary" and r["status"] == "failed")
    sum_ok_line, sum_ok = next((n, r) for n, r in rt if r["stage"] == "summary" and r["status"] == "completed" and not r["cache_hit"])
    later = [r for r in summ[1:]]
    facts.append(
        fact(
            "summary first attempt",
            "a first attempt had failed on three truncated responses and was recorded as a failure",
            {
                "request": first["request_id"],
                "request_start_utc": first["attempts"][0]["request_start_utc"],
                "attempts": first_attempts,
                "runtime_row": {"status": sum_fail["status"], "error": sum_fail["error"], "llm_requests_total(attempts)": sum_fail["llm_metrics"]["requests_total"], "failed_attempts": sum_fail["llm_metrics"]["failed_attempts"]},
            },
            "confirmed_with_nuance",
            f"{p(first['attempts'][0]['path'].parent)}/attempt-1..3.json :: raw_response.done_reason, ollama_runtime; {p(PILOT / 'runtime.jsonl')} line {sum_fail_line}",
            (
                f"One logical request ({first['request_id']}) with {len(first_attempts)} attempts; every response stopped with done_reason 'length' because "
                f"prompt + output reached num_ctx ({sorted({a['prompt_plus_output_tokens'] for a in first_attempts})} of {first_attempts[0]['num_ctx']}) while num_predict ({first_attempts[0]['num_predict']}) was not reached. "
                f"These records lack the token_estimator field written by later code (has field: {[a['record_has_token_estimator_field'] for a in first_attempts]}); the successful run that followed used "
                f"{len([r for r in later if 'merge' not in r['request_id']])} chunk requests with prompts of {[r['attempts'][0]['prompt_eval_count'] for r in later if 'merge' not in r['request_id']]} tokens plus one merge request."
            ),
        )
    )
    summary = read_json(PILOT / "summary.json")
    ids = {s["segment_id"] for s in segs}
    ev = [e for pt in summary["points"] for e in pt["evidence_segment_ids"]]
    facts.append(
        fact(
            "summary content",
            "The summary contained three points whose five evidence identifiers all exist in the transcript",
            {
                "points": len(summary["points"]),
                "evidence_ids": len(ev),
                "distinct_evidence_ids": len(set(ev)),
                "all_exist_in_transcript": set(ev) <= ids,
                "successful_run_requests": [r["request_id"] for r in later],
                "successful_run_prompt_tokens": [r["attempts"][0]["prompt_eval_count"] for r in later],
                "runtime_row": f"line {sum_ok_line}: status {sum_ok['status']}, requests_total {sum_ok['llm_metrics']['requests_total']}, failed {sum_ok['llm_metrics']['failed_attempts']}",
            },
            "confirmed",
            f"{p(PILOT / 'summary.json')} :: points[].evidence_segment_ids; {p(PILOT / 'runtime.jsonl')} line {sum_ok_line}",
            "ID existence only; support of each point by its cited segments was not judged.",
        )
    )

    # ---- clip ----
    plan = read_json(PILOT / "requests" / "highlights-plan-109ed95fd0c7a9c3.json")
    clip = read_json(PILOT / "clips.json")[0]
    pos = {s["segment_id"]: s for s in segs}
    s4, s5 = pos["video_e5d8005471cdccc8_c4db33ee:s0000004"], pos["video_e5d8005471cdccc8_c4db33ee:s0000005"]
    target_dur = sum(pos[s]["end_s"] - pos[s]["start_s"] for s in clip["segment_ids"])
    facts.append(
        fact(
            "selected clip",
            "its top-ranked 7.0 s exchange became a 37.11 s clip of 11 target segments, which all three modes translated",
            {
                "model_span": "s0000004-s0000005",
                "model_span_s": [s4["start_s"], s5["end_s"]],
                "model_span_duration_s": round(s5["end_s"] - s4["start_s"], 2),
                "clip_s": [clip["start_s"], clip["end_s"]],
                "clip_duration_s": round(clip["end_s"] - clip["start_s"], 2),
                "clip_segments": len(clip["segment_ids"]),
                "summed_target_segment_duration_s": round(target_dur, 2),
                "top_k": read_json(PILOT / "config.json")["highlight"]["top_k"],
            },
            "confirmed",
            f"{p(PILOT / 'clips.json')}; {p(PILOT / 'requests' / '73ed8e1d459501b5-1790874620305751900-5' / 'attempt-1.json')} :: validated_response.candidates[1]; {p(PILOT / 'transcript.json')}",
            "See selector_versions.json for the padding reproduction.",
        )
    )

    # ---- per-mode tokens / latency ----
    tr = [a for a in att if a["kind"] == "translation"]
    runs = {}
    for a in tr:
        key = MODE_LABEL[a["mode"]]
        if a["mode"] == "context_glossary":
            g = a["user_payload"]["glossary"]
            key += "_initial" if all(set(e["source_term"]) == {"?"} for e in g) else "_final"
        runs.setdefault(key, []).append(a)
    mode_stats = {}
    for key, rows in sorted(runs.items()):
        pe = [a["prompt_eval_count"] for a in rows]
        ev_ = [a["eval_count"] for a in rows]
        lat = [a["latency_s"] for a in rows]
        mode_stats[key] = {
            "requests": len(rows),
            "mean_prompt_eval_count": round(statistics.fmean(pe), 2),
            "sum_prompt_eval_count": sum(pe),
            "mean_eval_count": round(statistics.fmean(ev_), 2),
            "sum_eval_count": sum(ev_),
            "median_latency_s": round(statistics.median(lat), 4),
            "median_ollama_total_s": round(statistics.median(a["total_duration_ns"] / 1e9 for a in rows), 4),
            "failed_requests": sum(1 for r in requests_from_attempts(rows) if not r["accepted"]),
        }
    src_att = f"{p(PILOT / 'requests')}/*/attempt-1.json :: ollama_runtime.prompt_eval_count, ollama_runtime.eval_count, latency_s (request_id 'translation-<mode>-...'; M2 = repeat run after the glossary repair)"

    def tps(a):
        return a["eval_count"] / (a["eval_duration_ns"] / 1e9)

    m0_slow = sum(1 for a in runs["M0"] if tps(a) < 40)
    m0_med_tps = round(statistics.median(tps(a) for a in runs["M0"]), 1)
    m2_med_tps = round(statistics.median(tps(a) for a in runs["M2_final"]), 1)
    facts.append(
        fact(
            "mean prompt tokens per mode",
            "291.5 / 593.3 / 709.3",
            {k: mode_stats[k]["mean_prompt_eval_count"] for k in ("M0", "M1", "M2_final", "M2_initial")},
            "confirmed",
            src_att,
            f"Ratios M1/M0 = {round(mode_stats['M1']['mean_prompt_eval_count'] / mode_stats['M0']['mean_prompt_eval_count'], 3)}, M2/M0 = {round(mode_stats['M2_final']['mean_prompt_eval_count'] / mode_stats['M0']['mean_prompt_eval_count'], 3)}, M2-M1 = {round(mode_stats['M2_final']['mean_prompt_eval_count'] - mode_stats['M1']['mean_prompt_eval_count'], 2)} tokens. These are Ollama's full prompt token counts (system prompt + payload), not only new tokens: llama-server reused a cached prefix (260 tokens for M1) but Ollama still reports the whole prompt.",
        )
    )
    facts.append(
        fact(
            "mean output tokens per mode",
            "51.9 / 52.2 / 51.9",
            {k: mode_stats[k]["mean_eval_count"] for k in ("M0", "M1", "M2_final", "M2_initial")},
            "confirmed",
            src_att,
            "Output tokens include the JSON wrapper and the repeated segment ID, so they are not an English length measure.",
        )
    )
    facts.append(
        fact(
            "median latency per mode",
            "1.90 / 1.22 / 1.14 s",
            {k: mode_stats[k]["median_latency_s"] for k in ("M0", "M1", "M2_final", "M2_initial")},
            "confirmed_with_nuance",
            src_att,
            (
                f"Values match (client latency_s; Ollama total_duration medians differ by at most "
                f"{round(max(abs(v['median_latency_s'] - v['median_ollama_total_s']) for v in mode_stats.values()) * 1000, 1)} ms). "
                f"M0 is slowest although its prompts are the shortest because {m0_slow} of its {len(runs['M0'])} requests decoded below 40 tok/s "
                f"(median M0 decode {m0_med_tps} tok/s vs {m2_med_tps} tok/s in final M2) under device contention (see outlier.json); the ordering is not a mode effect."
            ),
        )
    )
    facts.append(fact("failed requests per mode", "Failed requests 0 / 0 / 0", {k: v["failed_requests"] for k, v in mode_stats.items()}, "confirmed", src_att))
    out_lat = max(tr, key=lambda a: a["latency_s"])
    facts.append(fact("M1 outlier", "One M1 request took 134.4 s", {"segment": out_lat["target"].rsplit(":", 1)[-1], "latency_s": round(out_lat["latency_s"], 4)}, "confirmed", p(out_lat["path"]) + " :: latency_s", "See outlier.json."))

    # ---- reading speed / formatter warnings ----
    qr = {}
    for mode in ("segment", "context", "context_glossary"):
        path = PILOT / "exports" / mode / CLIP / "quality_report.json"
        d = read_json(path)["english"]
        final_texts = {t["segment_id"]: t["text_en"] for t in read_json(PILOT / "translations" / f"{mode}.json")["translations"]}
        cue_texts_match = all(c["text"].replace("\n", " ") == final_texts[c["segment_id"]].replace("\n", " ") or c["estimated_timing"] for c in d["cues"])
        edits = read_json(PILOT / "exports" / mode / CLIP / "edits.json")
        qr[MODE_LABEL[mode]] = {
            "cue_count": d["cue_count"],
            "reading_speed": d["warning_counts"]["reading_speed"],
            "reading_speed_pct": round(d["warning_percentages"]["reading_speed"], 2),
            "other_warnings": {k: v for k, v in d["warning_counts"].items() if k != "reading_speed"},
            "cues_flagged_reading_speed": [c["segment_id"].rsplit(":", 1)[-1] for c in d["cues"] if "reading_speed" in c["flags"]],
            "cue_text_equals_final_translation_file": cue_texts_match,
            "edits_present": bool(edits.get("translations")),
            "cues_containing_japanese": [c["segment_id"].rsplit(":", 1)[-1] for c in d["cues"] if has_japanese(c["text"])],
            "source": f"{p(path)} :: english.warning_counts, english.cues[].flags",
        }
    recompute = {"status": "not_computed", "reason": import_error}
    if have_code:
        from vtubeclip.config import SubtitleConfig
        from vtubeclip.schemas import Clip, Transcript, Translation, TranslationSet
        from vtubeclip.subtitles import build_subtitles

        tobj = Transcript.model_validate(transcript)
        cobj = Clip.model_validate(clip)
        scfg = SubtitleConfig(**read_json(PILOT / "config.json")["subtitle"])
        recompute = {"method": "vtubeclip.subtitles.build_subtitles(transcript, clip, TranslationSet, SubtitleConfig(config.json subtitle)) on CPU; english.warning_counts", "results": {}}
        for mode in ("segment", "context", "context_glossary"):
            ts = TranslationSet.model_validate(read_json(PILOT / "translations" / f"{mode}.json"))
            rep = build_subtitles(tobj, cobj, ts, scfg).quality_report["english"]
            recompute["results"][MODE_LABEL[mode] + ("_final" if mode == "context_glossary" else "")] = {"cue_count": rep["cue_count"], **rep["warning_counts"]}
        init = runs["M2_initial"]
        ts = TranslationSet(
            mode="context_glossary",
            translations=[Translation.model_validate(a["validated_response"]) for a in init],
            model=init[0]["model"],
            model_digest=init[0]["model_digest"],
            synthetic=False,
        )
        rep = build_subtitles(tobj, cobj, ts, scfg).quality_report["english"]
        recompute["results"]["M2_initial_superseded"] = {"cue_count": rep["cue_count"], **rep["warning_counts"], "note": "never exported; computed here from the audit records"}
        recompute["matches_stored_reports"] = all(
            recompute["results"][k + ("_final" if k == "M2" else "")]["reading_speed"] == v["reading_speed"] and recompute["results"][k + ("_final" if k == "M2" else "")]["cue_count"] == v["cue_count"]
            for k, v in qr.items()
        )
    facts.append(
        fact(
            "reading-speed warnings (pilot, automatic output)",
            "1 (9.1%) / 2 (18.2%) / 2 (18.2%); other formatter warnings 0; English cues 11 / 11 / 11",
            {"stored_quality_reports": qr, "formatter_recomputation": recompute},
            "confirmed_with_nuance",
            "; ".join(v["source"] for v in qr.values()),
            "Counts confirmed for the unedited automatic outputs (edits.json empty in all three exports) with the 42-char / 20 cps project settings. Two of the 11 M1 'English' cues are the untranslated Japanese source copied by the model (s0000006, s0000011); the formatter does not check language.",
        )
    )

    # ---- glossary ----
    rows = [l for l in GLOSSARY.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    m2 = runs["M2_final"] + runs["M2_initial"]
    facts.append(
        fact(
            "pilot glossary",
            "two entries, a technical term from the sample's own ASR and the streamer's name from the file name; the model reported applying no glossary term; only M2 was rerun after the repair",
            {
                "entries": len(rows) - 1,
                "entity_types": [r.split(",")[2] for r in rows[1:]],
                "provenance_fields_mention": ["ASR" in rows[1], "file" in rows[2].lower()],
                "M2_outputs_with_applied_terms": sum(1 for a in m2 if a["validated_response"]["applied_glossary_terms"]),
                "M2_outputs_checked": len(m2),
                "modes_rerun_after_repair": ["M2"],
            },
            "confirmed",
            f"{p(GLOSSARY)} (columns entity_type, provenance; names not reproduced); audit records :: validated_response.applied_glossary_terms; reconciliation.json :: glossary_repair_timeline",
        )
    )

    # ---- prompt growth claim in text ----
    facts.append(
        fact(
            "repaired glossary adds about 116 tokens",
            "the repaired glossary added about 116 tokens",
            {"M2_final_minus_M1_mean_prompt_tokens": round(mode_stats["M2_final"]["mean_prompt_eval_count"] - mode_stats["M1"]["mean_prompt_eval_count"], 2), "M2_initial_minus_M1": round(mode_stats["M2_initial"]["mean_prompt_eval_count"] - mode_stats["M1"]["mean_prompt_eval_count"], 2)},
            "confirmed",
            src_att,
        )
    )

    # ---- audio sync ----
    sync = read_json(VALIDATION / "real_audio_sync.json")
    facts.append(fact("audio sync check", "lag of 0.0 s and a correlation of 0.9998 over the first 8 s", {"lag_s": sync["lag_s"], "correlation_at_lag": sync["correlation_at_lag"], "method": sync["method"]}, "confirmed", f"{p(VALIDATION / 'real_audio_sync.json')} :: lag_s, correlation_at_lag"))

    # ---- environment ----
    env = read_json(PILOT / "environment.json")
    llm = read_json(PILOT / "llm_model.json")
    facts.append(
        fact(
            "pilot environment",
            "Python 3.11, RTX 3070 Ti Laptop GPU 8 GB, faster-whisper 1.2.1, Ollama 0.31.2, Qwen3 8B Q4_K_M",
            {"python": env["python"].split()[0], "gpu": env["gpu"], "faster_whisper": env["dependencies"]["faster-whisper"], "ollama": llm["version"], "model": llm["model"], "quantization": llm["model_details"]["quantization_level"], "digest": llm["digest"]},
            "confirmed",
            f"{p(PILOT / 'environment.json')}; {p(PILOT / 'llm_model.json')}",
        )
    )

    out = {
        **generated_stamp("pilot_facts.py"),
        "task": "TASK 4 - pilot sample facts used in the paper (main.tex Sections 2.7 and 3.1, Table 2)",
        "vtubeclip_importable": have_code,
        "mode_stats": mode_stats,
        "facts": facts,
        "status_counts": {s: sum(1 for f in facts if f["status"] == s) for s in sorted({f["status"] for f in facts})},
    }
    write_json("pilot_facts.json", out)
    print(out["status_counts"])


if __name__ == "__main__":
    main()

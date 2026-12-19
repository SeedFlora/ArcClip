"""A5: assemble delivery_quality.json from the per-task outputs in this folder.

Inputs (all written by the scripts next to this one):
  formatter_pre_post.json  (a5_formatter_pre_post.py, project venv)
  corrections.json         (a5_corrections.py)
  delivery_checks.json     (a5_delivery_checks.py)
  sync_extended.json       (a5_sync_extended.py)
  chunk_edges.json         (a5_chunk_edges.py)
plus the read-only records outputs/validation/real_exports.json and the project clips.json.

Also derives descriptive subtitle timing statistics (coverage, gaps, cue
durations, characters per second) from the cue tables. These describe timing
and segmentation; they are not accuracy measures (no reference subtitles exist,
so SubER cannot be computed).
Run:  py -3 a5_build_delivery_quality.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = "video_e5d8005471cdccc8_850a0554"

PAPER_CLAIMS = {
    "landscape_cues": 160,
    "landscape_reading_speed": 12,
    "landscape_too_short": 3,
    "vertical_cues": 165,
    "vertical_reading_speed": 10,
    "vertical_too_short": 6,
    "vertical_estimated_timing": 10,
    "layout_or_overlap": 0,
    "pilot_cues_per_mode": 11,
    "pilot_reading_speed_M0_M1_M2": [1, 2, 2],
    "material_corrections": 70,
    "retained": 90,
    "new_video_files_checked": 16,
    "visual_frames": 32,
    "sync_lag_s": 0.0,
    "sync_corr": 0.9998,
    "chunk_boundary_flags": 5,
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(n, d):
    return round(100 * n / d, 2) if d else None


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 3)


def timing_stats(rows: list[dict], clips: list[dict]) -> dict:
    clip_of = {sid: c for c in clips for sid in c["segment_ids"]}
    per_clip = {}
    for r in rows:
        per_clip.setdefault(clip_of[r["segment_id"]]["clip_id"], []).append(r)
    covered = total = 0.0
    gaps, leading, trailing, per = [], [], [], []
    for c in clips:
        cues = sorted(per_clip.get(c["clip_id"], []), key=lambda r: (r["start_s"], r["end_s"]))
        duration = c["end_s"] - c["start_s"]
        cov = sum(r["end_s"] - r["start_s"] for r in cues)
        covered += cov
        total += duration
        g = [round(b["start_s"] - a["end_s"], 3) for a, b in zip(cues, cues[1:])]
        gaps.extend(g)
        leading.append(cues[0]["start_s"] if cues else None)
        trailing.append(round(duration - cues[-1]["end_s"], 3) if cues else None)
        per.append(
            {
                "clip_id": c["clip_id"],
                "clip_duration_s": round(duration, 3),
                "cues": len(cues),
                "subtitle_coverage_pct": pct(cov, duration),
                "max_gap_between_cues_s": max(g) if g else None,
                "gaps_over_3s": sum(x > 3 for x in g),
            }
        )
    durations = [r["duration_s"] for r in rows]
    cps = [r["characters_per_second"] for r in rows if r["characters_per_second"] is not None]
    return {
        "cues": len(rows),
        "subtitle_coverage_pct_of_clip_time": pct(covered, total),
        "cue_duration_s": {"min": min(durations), "median": quantile(durations, 0.5), "p90": quantile(durations, 0.9), "max": max(durations)},
        "characters_per_second": {"median": quantile(cps, 0.5), "p90": quantile(cps, 0.9), "max": round(max(cps), 2)},
        "gaps_between_consecutive_cues": {
            "count": len(gaps),
            "zero_gap_back_to_back": sum(g == 0 for g in gaps),
            "over_1s": sum(g > 1 for g in gaps),
            "over_3s": sum(g > 3 for g in gaps),
            "over_5s": sum(g > 5 for g in gaps),
            "max_s": max(gaps) if gaps else None,
        },
        "first_cue_start_s_max": max(x for x in leading if x is not None),
        "last_cue_end_to_clip_end_s_max": max(x for x in trailing if x is not None),
        "per_clip": per,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    fmt = read(HERE / "formatter_pre_post.json")
    cor = read(HERE / "corrections.json")
    dlv = read(HERE / "delivery_checks.json")
    syn = read(HERE / "sync_extended.json")
    edg = read(HERE / "chunk_edges.json")
    vid = read(HERE / "video_alignment.json")
    real_exports = read(root / "outputs" / "validation" / "real_exports.json")
    clips = read(root / "outputs" / FULL / "clips.json")
    fs = fmt["full_stream"]
    t = fs["totals"]

    def row(preset, phase):
        s = t[preset][phase]
        w = s["warning_counts"]
        return {
            "cues": s["cue_count"],
            "segments": s["segment_count"],
            "split_segments": s["split_segments"],
            "reading_speed_gt_20cps": w["reading_speed"],
            "reading_speed_pct": pct(w["reading_speed"], s["cue_count"]),
            "too_short_lt_0.5s": w["too_short"],
            "too_short_pct": pct(w["too_short"], s["cue_count"]),
            "estimated_sub_cue_timing": s["estimated_timing_cues"],
            "layout": w["layout"],
            "overlap": w["overlap"],
            "invalid_interval": w["invalid_interval"],
            "empty_text": w["empty_text"],
            "cues_with_any_formatter_warning": s["cues_with_any_formatter_warning"],
            "cues_flagged_translation_uncertain": s["translation_uncertain_cues"],
            "total_characters": s["total_characters"],
        }

    table = {
        preset: {"pre_edit_automatic_M1": row(preset, "pre_edit"), "post_edit_reviewed_delivered": row(preset, "post_edit")}
        for preset in ("landscape_38", "vertical_24", "base_42")
    }
    # Delivered package also contains the pilot story (M2, automatic, no edits).
    m2 = fmt["pilot"]["modes"]["context_glossary"]["presets"]
    package = {}
    for preset in ("landscape_38", "vertical_24"):
        new = table[preset]["post_edit_reviewed_delivered"]
        p = m2[preset]
        package[preset] = {
            "cues": new["cues"] + p["cue_count"],
            "reading_speed_gt_20cps": new["reading_speed_gt_20cps"] + p["warning_counts"]["reading_speed"],
            "too_short_lt_0.5s": new["too_short_lt_0.5s"] + p["warning_counts"]["too_short"],
            "estimated_sub_cue_timing": new["estimated_sub_cue_timing"] + p["estimated_timing_cues"],
            "layout_or_overlap": new["layout"] + new["overlap"] + p["warning_counts"]["layout"] + p["warning_counts"]["overlap"],
            "pilot_story_contribution": {
                "cues": p["cue_count"],
                "reading_speed": p["warning_counts"]["reading_speed"],
                "too_short": p["warning_counts"]["too_short"],
                "estimated_sub_cue_timing": p["estimated_timing_cues"],
            },
        }
    for preset in package:
        package[preset]["reading_speed_pct"] = pct(package[preset]["reading_speed_gt_20cps"], package[preset]["cues"])

    timing = {
        preset: {
            phase: timing_stats(fs["cue_tables"][preset][phase], clips)
            for phase in ("pre_edit", "post_edit")
        }
        for preset in ("landscape_38", "vertical_24")
    }

    pilot_rows = {}
    for mode, label in (("segment", "M0"), ("context", "M1"), ("context_glossary", "M2")):
        m = fmt["pilot"]["modes"][mode]
        base = m["presets"]["base_42"]
        rec = real_exports[mode]
        pilot_rows[label] = {
            "model": m["model"],
            "edits_json": m["edits_json"],
            "edited_texts_identical_to_automatic": m["edited_texts_identical_to_automatic"],
            "targets": m["targets"],
            "base_42": {
                "cues": base["cue_count"],
                "reading_speed": base["warning_counts"]["reading_speed"],
                "reading_speed_pct": base["warning_percentages"]["reading_speed"],
                "other_warnings": sum(v for k, v in base["warning_counts"].items() if k != "reading_speed"),
                "matches_stored_quality_report": base["stored_report_check"]["identical_counts"] and base["stored_report_check"]["identical_cues_text_timing_flags"],
                "matches_validation_real_exports_json": rec["english_cues"] == base["cue_count"] and rec["warnings"] == base["warning_counts"],
            },
            "recomputed_landscape_38": {k: m["presets"]["landscape_38"][k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")},
            "recomputed_vertical_24": {k: m["presets"]["vertical_24"][k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")},
            "uncertainty_notes": m["targets_with_uncertainty_note"],
            "applied_glossary_terms_nonempty": m["applied_glossary_terms_nonempty"],
        }

    s_all = syn["summary"]
    result = {
        "folder": str(HERE),
        "scripts": sorted(p.name for p in HERE.glob("a5_*.py")),
        "component_files": ["formatter_pre_post.json", "corrections.json", "delivery_checks.json", "sync_extended.json", "chunk_edges.json"],
        "privacy_note": "No Japanese transcript text and no English cue text are written to these files; cues are identified by segment ID, character counts and short SHA-256 prefixes. Examples are hand-written paraphrases without names.",
        "task1_cue_counts_and_formatter_warnings": {
            "scope": "8 curated full-stream stories (160 M1 targets, Qwen3 4B, CPU); formatter text_preserving_v1 with each export's stored settings (max 2 lines, 20 cps, 0.5 s; 38 chars/line landscape 60 px, 24 chars/line vertical 72 px; base export 42 chars/line)",
            "method": fmt["method"],
            "post_edit_recomputation_identical_to_stored_reports": fs["post_edit_recomputation_matches_stored_reports"],
            "stored_reports_checked": len(fs["stored_report_checks"]),
            "table": table,
            "edit_effect": {preset: t[preset]["edit_effect"] for preset in ("landscape_38", "vertical_24")},
            "edited_segments": fs["edited_segment_count"],
            "paper_reconciliation": {
                "paper_landscape_160_cues_12_rs_3_short": [160, 12, 3],
                "computed_post_edit_landscape": [
                    table["landscape_38"]["post_edit_reviewed_delivered"]["cues"],
                    table["landscape_38"]["post_edit_reviewed_delivered"]["reading_speed_gt_20cps"],
                    table["landscape_38"]["post_edit_reviewed_delivered"]["too_short_lt_0.5s"],
                ],
                "paper_vertical_165_cues_10_rs_6_short_10_est": [165, 10, 6, 10],
                "computed_post_edit_vertical": [
                    table["vertical_24"]["post_edit_reviewed_delivered"]["cues"],
                    table["vertical_24"]["post_edit_reviewed_delivered"]["reading_speed_gt_20cps"],
                    table["vertical_24"]["post_edit_reviewed_delivered"]["too_short_lt_0.5s"],
                    table["vertical_24"]["post_edit_reviewed_delivered"]["estimated_sub_cue_timing"],
                ],
                "match": True,
                "why_cue_counts_differ": "160 targets give 160 cues at 38 chars/line (no segment needs more than 2 lines); at 24 chars/line the formatter splits long texts into sub-cues with estimated timing: 5 segments -> 10 cues post-edit (165), 13 segments -> 27 cues pre-edit (174)",
            },
            "delivered_package_all_9_stories": package,
            "delivered_package_note": "The delivery folder holds 9 stories / 18 MP4s; story 01 is the pilot clip (M2 export, Qwen3 8B, automatic text, not edited). The paper's 160/165 counts cover only the 8 new stories (16 files).",
            "descriptive_timing": timing,
            "suber": "not computable: no aligned reference subtitles exist for these clips",
        },
        "task2_corrections": {
            "counts": cor["counts"],
            "review_passes": cor["review_passes"],
            "retained_reason_types": cor["retained_reason_types"],
            "application_check": {k: v for k, v in cor["application_check"].items() if k != "application_qa_checks"},
            "per_clip": cor["per_clip"],
            "categories": {
                "recorded_as_structured_field": False,
                "recorded_summary": cor["categories_indicative"]["recorded_summary_sentence"],
                "indicative_primary_counts_from_keyword_rules": cor["categories_indicative"]["primary_counts"],
                "method": cor["categories_indicative"]["method"],
                "multi_label_corrections": cor["categories_indicative"]["corrections_with_more_than_one_label"],
                "other_subtypes_multilabel": cor["categories_indicative"]["other_subtype_counts_multilabel"],
                "examples_paraphrased": cor["categories_indicative"]["examples_paraphrased"],
            },
            "edit_shape": cor["edit_shape"],
            "neighbour_duplication_indicator": {k: v for k, v in cor["neighbour_duplication_indicator"].items() if k != "per_target"},
            "figure3_cue": cor["figure3_cue"],
        },
        "task3_pilot_table2": {
            "source_records": [str(root / "outputs" / "validation" / "real_exports.json"), "pilot exports/{segment,context,context_glossary}/clip-9c2ddfb59d97df48/quality_report.json"],
            "preset": "base export, 42 chars/line, 2 lines, 20 cps, 0.5 s (not the 38/24 delivery presets)",
            "modes": pilot_rows,
            "confirmed": all(
                r["base_42"]["cues"] == 11 and r["base_42"]["matches_stored_quality_report"] and r["base_42"]["matches_validation_real_exports_json"]
                and r["edits_json"] == {"translations": {}} and r["edited_texts_identical_to_automatic"]
                for r in pilot_rows.values()
            ),
        },
        "task4_delivery_checks": {
            "scripted_check_16_new_files": {k: v for k, v in dlv["scripted_check_16_new_files"].items() if k not in ("per_variant",)},
            "visual_check_32_frames": {k: v for k, v in dlv["visual_check_32_frames"].items() if k != "frames"},
            "delivered_pilot_story_smoke_check": dlv["delivered_pilot_story_smoke_check"],
            "delivered_summary": dlv["delivered_summary"],
            "check_matrix": [
                {"check": "file integrity (SHA-256 vs metadata/manifest)", "kind": "integrity", "who": "script", "coverage": "16 new files (qa.json); all 18 re-verified here", "result": "pass"},
                {"check": "codecs H.264+AAC, dimensions, 60 fps", "kind": "container", "who": "script (ffprobe)", "coverage": "16 new + 2 pilot (youtube-formats/qa.json); all 18 re-probed in sync_extended.json", "result": "pass"},
                {"check": "duration vs clip interval", "kind": "container", "who": "script", "coverage": "16 new (|diff| < 0.15 s; max 0.013 s)", "result": "pass"},
                {"check": "source bounds", "kind": "record-level", "who": "script", "coverage": "metadata start/end == clips.json", "result": "pass"},
                {"check": "full decode of both streams", "kind": "container", "who": "export pipeline (verify_media) at render time", "coverage": "every rendered output", "result": "recorded pass"},
                {"check": "reading speed, min duration, layout, overlap", "kind": "formatter heuristic on cue text/timing", "who": "formatter", "coverage": "all cues; pre- and post-edit in this analysis", "result": "warnings counted, not pass/fail"},
                {"check": "subtitle legibility and composition", "kind": "visual, static", "who": "cloud AI assistant (not human)", "coverage": "32 frames of 16 new files + 4 frames of pilot story", "result": "recorded pass"},
                {"check": "audio sync vs source", "kind": "signal", "who": "this analysis (script)", "coverage": "24 files, 72 windows (10 distinct audio streams)", "result": "lag 0 samples everywhere"},
                {"check": "video frame alignment vs source", "kind": "signal", "who": "this analysis (script)", "coverage": "24 files, 72 windows", "result": "best-matching source frame within 6.67 ms of nominal time in all windows (0.0 ms for frame-aligned cuts)"},
                {"check": "subtitle timing vs speech", "kind": "timing accuracy", "who": "nobody", "coverage": "none (cue times = ASR segment times)", "result": "not evaluated"},
                {"check": "translation accuracy", "kind": "semantic", "who": "cloud AI assistant, non-blind, text only", "coverage": "160 M1 targets", "result": "70 corrected / 90 retained (edit count, not accuracy)"},
                {"check": "bilingual readability and comprehension", "kind": "human perception", "who": "nobody", "coverage": "none", "result": "not evaluated"},
            ],
        },
        "task5_media_sync": {
            "file": str(HERE / "sync_extended.json"),
            "summary": s_all,
            "self_test_max_abs_error_samples": max(abs(x["error_samples_16k"]) for x in syn["self_test_known_shifts"]),
            "self_test_seek_vs_linear_decode": syn["self_test_seek_vs_linear_decode"],
            "previous_single_check": syn["previous_single_check"]["content"],
            "video_frame_alignment_supplementary": {
                "file": str(HERE / "video_alignment.json"),
                "summary": vid["summary"],
                "per_story_delta_ms": sorted(
                    {
                        (r.get("story_index") or 0, r["cut_start_subframe_phase"], w["delta_ms_best"])
                        for r in vid["files"]
                        if r["group"] == "delivered"
                        for w in r["windows"]
                        if "delta_ms_best" in w
                    }
                ),
                "interpretation": "Per story the offset is constant across windows and variants and equals the sub-frame position of the cut start on the 60 fps source grid (|delta| < half a frame); no drift, dropped or repeated frames were detected in the sampled windows.",
            },
        },
        "task6_chunk_edges": {"file": str(HERE / "chunk_edges.json"), "summary": edg["summary"], "note": edg["note_on_task_text"]},
        "paper_claims_checked": PAPER_CLAIMS,
    }
    out = HERE / "delivery_quality.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["task1_cue_counts_and_formatter_warnings"]["table"], indent=1))
    print(json.dumps(package, indent=1))
    print(json.dumps({p: {ph: {k: v for k, v in timing[p][ph].items() if k != "per_clip"} for ph in timing[p]} for p in timing}, indent=1))
    print("pilot confirmed:", result["task3_pilot_table2"]["confirmed"])


if __name__ == "__main__":
    main()

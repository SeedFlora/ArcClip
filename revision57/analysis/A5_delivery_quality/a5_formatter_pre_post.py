"""A5 / Task 1+3: pre-edit vs post-edit subtitle cue counts and formatter warnings.

Re-runs the project's own formatter (vtubeclip.subtitles.build_subtitles, the
function the exporter calls) on

  * the 160 automatic M1 (context) outputs of the full-stream run (pre-edit), and
  * the same outputs with the stored assistant review edits applied (post-edit),

for the three presets the exporter used (base 42 chars/line, YouTube landscape
38 chars/line, YouTube vertical/shorts 24 chars/line). Settings are read from
each export's metadata.json, exactly as export.py passes them.

The post-edit recomputation is compared cue by cue with the quality reports the
exporter wrote (exports_reviewed/.../quality_report*.json). If they are identical,
the pre-edit numbers come from the same code path with the edits removed.

The pilot (5-minute sample, Qwen3 8B, M0/M1/M2, no edits) is recomputed the same
way at 42/38/24 chars per line and compared with its stored reports.

Read-only. Run with the project venv:
    <PROJECT_ROOT>\\.venv\\Scripts\\python.exe a5_formatter_pre_post.py [--root <PROJECT_ROOT>]
Writes formatter_pre_post.json next to this script. Cue texts are not written
(only character counts and a short SHA-256 of each text) to avoid copying
derived transcript content; re-running the script regenerates everything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from vtubeclip.config import SubtitleConfig
from vtubeclip.schemas import Clip, Transcript, TranslationSet
from vtubeclip.subtitles import FORMATTER_VERSION, build_subtitles

HERE = Path(__file__).resolve().parent
CHECKS = ("reading_speed", "layout", "invalid_interval", "overlap", "empty_text", "too_short")
FULL = "video_e5d8005471cdccc8_850a0554"
PILOT = "video_e5d8005471cdccc8_c4db33ee"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(report: dict, edited_ids: set[str] | None = None) -> dict:
    eng = report["english"]
    cues = eng["cues"]
    segs = Counter(c["segment_id"] for c in cues)
    out = {
        "cue_count": eng["cue_count"],
        "segment_count": len(segs),
        "split_segments": sum(1 for n in segs.values() if n > 1),
        "warning_counts": dict(eng["warning_counts"]),
        "estimated_timing_cues": eng["estimated_timing_cues"],
        "translation_uncertain_cues": sum("translation_uncertain" in c["flags"] for c in cues),
        "cues_with_any_formatter_warning": sum(any(f in CHECKS for f in c["flags"]) for c in cues),
        "total_characters": sum(c["characters"] for c in cues),
        "max_characters_per_second": max((c["characters_per_second"] or 0) for c in cues) if cues else None,
    }
    if edited_ids is not None:
        out["cues_on_edited_segments"] = sum(c["segment_id"] in edited_ids for c in cues)
    return out


def cue_rows(report: dict, edited_ids: set[str]) -> list[dict]:
    rows = []
    for c in report["english"]["cues"]:
        rows.append(
            {
                "cue_id": c["cue_id"],
                "segment_id": c["segment_id"],
                "start_s": c["start_s"],
                "end_s": c["end_s"],
                "duration_s": round(c["end_s"] - c["start_s"], 3),
                "characters": c["characters"],
                "characters_per_second": None
                if c["characters_per_second"] is None
                else round(c["characters_per_second"], 3),
                "line_count": c["line_count"],
                "max_line_width": c["max_line_width"],
                "estimated_timing": c["estimated_timing"],
                "flags": c["flags"],
                "text_sha256_12": short_hash(c["text"]),
                "segment_edited_by_review": c["segment_id"] in edited_ids,
            }
        )
    return rows


def comparable(report: dict) -> list[tuple]:
    return [
        (c["cue_id"], c["segment_id"], c["start_s"], c["end_s"], c["text"], tuple(c["flags"]), c["estimated_timing"])
        for c in report["english"]["cues"]
    ]


def compare_with_stored(recomputed: dict, stored: dict) -> dict:
    a, b = recomputed["english"], stored["english"]
    same_counts = (
        a["cue_count"] == b["cue_count"]
        and a["warning_counts"] == b["warning_counts"]
        and a["estimated_timing_cues"] == b["estimated_timing_cues"]
    )
    same_cues = comparable(recomputed) == comparable(stored)
    return {
        "identical_counts": same_counts,
        "identical_cues_text_timing_flags": same_cues,
        "identical_thresholds": recomputed["thresholds"] == stored["thresholds"],
        "stored_formatter_version": stored.get("formatter_version"),
    }


def add(total: dict, part: dict) -> None:
    for key, value in part.items():
        if isinstance(value, dict):
            add(total.setdefault(key, {}), value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and key != "max_characters_per_second":
            total[key] = total.get(key, 0) + value
        elif key == "max_characters_per_second" and value is not None:
            total[key] = max(total.get(key) or 0, value)


def percentages(summary: dict) -> dict:
    n = summary["cue_count"]
    return {k: round(100 * v / n, 2) for k, v in summary["warning_counts"].items()} if n else {}


def warning_transitions(pre_rows: list[dict], post_rows: list[dict], flag: str) -> dict:
    """Per segment: did the warning exist before/after the edit? (segment-level, since splits can change)."""
    def by_segment(rows):
        result = {}
        for r in rows:
            result.setdefault(r["segment_id"], 0)
            result[r["segment_id"]] += flag in r["flags"]
        return result

    pre, post = by_segment(pre_rows), by_segment(post_rows)
    edited = {r["segment_id"] for r in post_rows if r["segment_edited_by_review"]}
    out = Counter()
    for sid in pre:
        tag = "edited" if sid in edited else "unedited"
        if pre[sid] and post[sid]:
            key = f"{tag}_segments_flagged_before_and_after"
        elif pre[sid] and not post[sid]:
            key = f"{tag}_segments_flag_removed_after_edit"
        elif post[sid] and not pre[sid]:
            key = f"{tag}_segments_flag_introduced_after_edit"
        else:
            continue
        out[key] += 1
        out[key.replace("_segments_", "_cues_before__") ] += pre[sid]
        out[key.replace("_segments_", "_cues_after__")] += post[sid]
    out["total_flagged_cues_before"] = sum(pre.values())
    out["total_flagged_cues_after"] = sum(post.values())
    out["total_flagged_segments_before"] = sum(1 for v in pre.values() if v)
    out["total_flagged_segments_after"] = sum(1 for v in post.values() if v)
    return dict(sorted(out.items()))


def full_stream(root: Path) -> dict:
    project = root / "outputs" / FULL
    transcript_path = project / "transcript.json"
    transcript = Transcript.model_validate(read(transcript_path))
    clips_json = read(project / "clips.json")
    auto_path = project / "translations" / "context.json"
    automatic = TranslationSet.model_validate(read(auto_path))
    auto_text = {t.segment_id: t.text_en for t in automatic.translations}
    presets = {"base_42": None, "landscape_38": "landscape", "vertical_24": "shorts"}
    per_clip, totals, cue_tables, checks, inputs = [], {}, {}, [], []
    for clip_entry in clips_json:
        folder = project / "exports_reviewed" / "context" / clip_entry["clip_id"]
        meta_path = folder / "metadata.json"
        meta = read(meta_path)
        clip = Clip.model_validate(meta["clip"])
        assert clip.model_dump(mode="json") == Clip.model_validate(clip_entry).model_dump(mode="json"), clip.clip_id
        translations_copy = folder / "translations.automatic.json"
        assert sha256_file(translations_copy) == sha256_file(auto_path)
        edits = dict(meta["edits"]["translations"])
        assert set(edits) <= set(clip.segment_ids)
        assert all(edits[s] != auto_text[s] for s in edits)
        edited_ids = set(edits)
        configs = {
            "base_42": SubtitleConfig.model_validate(meta["subtitle_config"]),
            "landscape_38": SubtitleConfig.model_validate(
                meta["youtube_variants"]["landscape"]["style"]["subtitle_config"]
            ),
            "vertical_24": SubtitleConfig.model_validate(
                meta["youtube_variants"]["shorts"]["style"]["subtitle_config"]
            ),
        }
        stored_names = {
            "base_42": "quality_report.json",
            "landscape_38": "quality_report.youtube_landscape.json",
            "vertical_24": "quality_report.youtube_shorts.json",
        }
        clip_row = {
            "clip_id": clip.clip_id,
            "source_interval_s": [clip.start_s, clip.end_s],
            "segments": len(clip.segment_ids),
            "edited_segments": len(edited_ids),
            "presets": {},
        }
        inputs.append(
            {
                "clip_id": clip.clip_id,
                "metadata_json": str(meta_path),
                "metadata_sha256": sha256_file(meta_path),
                "edits_segment_ids": sorted(edited_ids),
                "subtitle_configs": {k: v.model_dump(mode="json") for k, v in configs.items()},
            }
        )
        for preset, config in configs.items():
            pre = build_subtitles(transcript, clip, automatic, config, {}).quality_report
            post = build_subtitles(transcript, clip, automatic, config, edits).quality_report
            stored_path = folder / stored_names[preset]
            stored = read(stored_path)
            check = compare_with_stored(post, stored)
            check.update(clip_id=clip.clip_id, preset=preset, stored_report=str(stored_path))
            checks.append(check)
            pre_s, post_s = summarize(pre, edited_ids), summarize(post, edited_ids)
            clip_row["presets"][preset] = {"pre_edit": pre_s, "post_edit": post_s}
            add(totals.setdefault(preset, {}).setdefault("pre_edit", {}), pre_s)
            add(totals.setdefault(preset, {}).setdefault("post_edit", {}), post_s)
            pre_rows, post_rows = cue_rows(pre, edited_ids), cue_rows(post, edited_ids)
            table = cue_tables.setdefault(preset, {"pre_edit": [], "post_edit": []})
            table["pre_edit"].extend(pre_rows)
            table["post_edit"].extend(post_rows)
        per_clip.append(clip_row)
    for preset, phases in totals.items():
        for phase, summary in phases.items():
            summary["warning_percentages"] = percentages(summary)
        rows = cue_tables[preset]
        phases["edit_effect"] = {
            flag: warning_transitions(rows["pre_edit"], rows["post_edit"], flag)
            for flag in ("reading_speed", "too_short")
        }
        phases["edit_effect"]["cue_count_change"] = (
            phases["post_edit"]["cue_count"] - phases["pre_edit"]["cue_count"]
        )
    all_identical = all(c["identical_counts"] and c["identical_cues_text_timing_flags"] for c in checks)
    return {
        "project": str(project),
        "transcript_json": str(transcript_path),
        "transcript_sha256": sha256_file(transcript_path),
        "automatic_translations": str(auto_path),
        "automatic_translations_sha256": sha256_file(auto_path),
        "automatic_model": automatic.model,
        "automatic_mode": automatic.mode.value,
        "automatic_target_count": len(automatic.translations),
        "automatic_targets_with_uncertainty_note": sum(bool(t.uncertainty_note) for t in automatic.translations),
        "edited_segment_count": sum(r["edited_segments"] for r in per_clip),
        "formatter_version": FORMATTER_VERSION,
        "post_edit_recomputation_matches_stored_reports": all_identical,
        "stored_report_checks": checks,
        "inputs": inputs,
        "totals": totals,
        "per_clip": per_clip,
        "cue_tables": cue_tables,
    }


def pilot(root: Path) -> dict:
    project = root / "outputs" / PILOT
    transcript_path = project / "transcript.json"
    transcript = Transcript.model_validate(read(transcript_path))
    clip_entry = read(project / "clips.json")[0]
    out = {"project": str(project), "transcript_sha256": sha256_file(transcript_path), "modes": {}}
    labels = {"segment": "M0", "context": "M1", "context_glossary": "M2"}
    m2_meta = read(project / "exports" / "context_glossary" / clip_entry["clip_id"] / "metadata.json")
    youtube_configs = {
        "landscape_38": SubtitleConfig.model_validate(m2_meta["youtube_variants"]["landscape"]["style"]["subtitle_config"]),
        "vertical_24": SubtitleConfig.model_validate(m2_meta["youtube_variants"]["shorts"]["style"]["subtitle_config"]),
    }
    for mode, label in labels.items():
        folder = project / "exports" / mode / clip_entry["clip_id"]
        meta = read(folder / "metadata.json")
        clip = Clip.model_validate(meta["clip"])
        auto_path = folder / "translations.automatic.json"
        translations = TranslationSet.model_validate(read(auto_path))
        edits = read(folder / "edits.json")
        edited_doc = read(folder / "translations.edited.json")
        auto_by_id = {t.segment_id: t.text_en for t in translations.translations}
        unchanged = all(auto_by_id[t["segment_id"]] == t["text_en"] for t in edited_doc["translations"])
        row = {
            "label": label,
            "export_folder": str(folder),
            "model": translations.model,
            "translations_automatic_sha256": sha256_file(auto_path),
            "edits_json": edits,
            "edited_texts_identical_to_automatic": unchanged,
            "targets": len(translations.translations),
            "targets_with_uncertainty_note": sum(bool(t.uncertainty_note) for t in translations.translations),
            "applied_glossary_terms_nonempty": sum(bool(t.applied_glossary_terms) for t in translations.translations),
            "presets": {},
        }
        configs = {"base_42": SubtitleConfig.model_validate(meta["subtitle_config"]), **youtube_configs}
        stored_names = {
            "base_42": "quality_report.json",
            "landscape_38": "quality_report.youtube_landscape.json",
            "vertical_24": "quality_report.youtube_shorts.json",
        }
        for preset, config in configs.items():
            report = build_subtitles(transcript, clip, translations, config, edits.get("translations", {})).quality_report
            entry = summarize(report)
            entry["warning_percentages"] = percentages(entry)
            stored_path = folder / stored_names[preset]
            if stored_path.is_file():
                entry["stored_report_check"] = compare_with_stored(report, read(stored_path))
                entry["stored_report"] = str(stored_path)
            else:
                entry["stored_report"] = None
                entry["note"] = "No stored report for this preset/mode; recomputed with the export's settings."
            row["presets"][preset] = entry
        out["modes"][mode] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    result = {
        "script": str(Path(__file__).resolve()),
        "method": "vtubeclip.subtitles.build_subtitles with each export's stored SubtitleConfig; pre-edit = automatic M1 text (edits={}), post-edit = stored review edits from exports_reviewed metadata.json",
        "full_stream": full_stream(root),
        "pilot": pilot(root),
    }
    out = HERE / "formatter_pre_post.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fs = result["full_stream"]
    print("post-edit recomputation identical to stored:", fs["post_edit_recomputation_matches_stored_reports"])
    for preset, phases in fs["totals"].items():
        for phase in ("pre_edit", "post_edit"):
            s = phases[phase]
            print(preset, phase, s["cue_count"], s["warning_counts"], "est", s["estimated_timing_cues"], "split", s["split_segments"])
        print("   effect", phases["edit_effect"])
    for mode, row in result["pilot"]["modes"].items():
        for preset, s in row["presets"].items():
            print("pilot", mode, preset, s["cue_count"], s["warning_counts"], "est", s["estimated_timing_cues"], s.get("stored_report_check"))


if __name__ == "__main__":
    main()

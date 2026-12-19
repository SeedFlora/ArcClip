"""A5 / Task 4: what the recorded delivery checks verified, and what they did not.

Reads (read-only):
  outputs/validation/qa_more_creator_exports.py        scripted check of the 16 new files
  outputs/validation/more-creator-media/qa.json         its result
  outputs/validation/more-creator-visual-agent/*        32-frame visual check (scripts + visual-review.json)
  outputs/validation/youtube-formats/qa.{py,json}      smoke check of the delivered pilot story (2 files)
  outputs/deliveries/<delivery>/                        delivered MP4s + manifest.json (the only delivery folder)
  project export metadata / ASS / quality reports

and re-verifies cheaply: SHA-256 of all 18 delivered MP4s against the manifest and
the export metadata, and the number of Dialogue events in each delivered
variant's ASS file against the formatter quality report.
Writes delivery_checks.json next to this script.
Run:  py -3 a5_delivery_checks.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = "video_e5d8005471cdccc8_850a0554"
PILOT = "video_e5d8005471cdccc8_c4db33ee"

# Classification of each assert in qa_more_creator_exports.py (matched on its source text).
ASSERT_CLASSES = [
    ("len(clips) == 8", "scope", "exactly eight new stories are checked"),
    ("posting[k] == expected[k]", "posting_text_provenance", "posting title/caption/essence/evidence IDs equal the stored editorial review"),
    ("posting['needs_review'] is True", "review_state", "posting draft still marked needs_review"),
    ("not posting['stale_warnings']", "review_state", "no stale-evidence warnings on the posting draft"),
    ("metadata['clip']['start_s'] == clip['start_s']", "source_bounds_record", "export metadata start equals clips.json start (record-level, not a media comparison)"),
    ("metadata['clip']['end_s'] == clip['end_s']", "source_bounds_record", "export metadata end equals clips.json end (record-level)"),
    ("file_sha256(folder / name) == digest", "file_integrity_hash", "every file listed in metadata output_sha256 (MP4s, ASS/SRT, quality reports, translations, posting files) matches its recorded SHA-256"),
    ("variant['status'] == 'completed'", "render_status", "both YouTube variants recorded as completed"),
    ("(probe['width'],probe['height']) == dimensions", "container_dimensions", "1920x1080 landscape / 1080x1920 vertical"),
    ("probe['frame_rate'] == 60", "container_frame_rate", "60 fps"),
    ("abs(probe['duration_s']-(clip['end_s']-clip['start_s'])) < 0.15", "container_duration", "probed duration within 0.15 s of the clip interval length"),
    ("{stream['codec_name'] for stream in probe['streams']} == {'h264','aac'}", "codecs", "streams are exactly H.264 video + AAC audio"),
    ("variant['subtitle_font_size'] == font", "subtitle_style_record", "recorded subtitle font size 60 px / 72 px"),
]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ass_dialogues(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:"))


def extract_asserts(script: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped.startswith("assert "):
            continue
        match = next(((cls, desc) for key, cls, desc in ASSERT_CLASSES if key in stripped), ("unclassified", ""))
        rows.append({"line": number, "code": stripped, "class": match[0], "meaning": match[1]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    validation = root / "outputs" / "validation"
    project = root / "outputs" / FULL
    pilot = root / "outputs" / PILOT
    found = sorted((root / "outputs" / "deliveries").glob("*/manifest.json"))
    assert len(found) == 1, found
    delivery = found[0].parent

    qa_script = validation / "qa_more_creator_exports.py"
    qa = read(validation / "more-creator-media" / "qa.json")
    asserts = extract_asserts(qa_script)
    script_text = qa_script.read_text(encoding="utf-8")
    durations = []
    for clip in qa["clips"]:
        nominal = clip["source_interval_s"][1] - clip["source_interval_s"][0]
        for name, variant in clip["variants"].items():
            durations.append(
                {
                    "clip_id": clip["clip_id"],
                    "variant": name,
                    "probe": variant["probe"],
                    "nominal_s": round(nominal, 6),
                    "abs_duration_diff_s": round(abs(variant["probe"]["duration_s"] - nominal), 6),
                    "frames_extracted": len(variant["images"]),
                }
            )

    # Visual check (32 frames) and its frame-selection rule.
    visual = read(validation / "more-creator-visual-agent" / "visual-review.json")
    frames_manifest = read(validation / "more-creator-visual-agent" / "frames.json")
    visual_frames = []
    for clip_id, clip in visual["clips"].items():
        for name, variant in clip["variants"].items():
            for frame in variant["frames"]:
                visual_frames.append(
                    {
                        "clip_id": clip_id,
                        "variant": name,
                        "sample_time_s": frame["sample_time_s"],
                        "cue_interval_s": [frame["start_s"], frame["end_s"]],
                        "cue_lines": len(frame["lines"]),
                        "image_sha256_matches": sha256(Path(frame["image_path"])) == frame["image_sha256"],
                    }
                )
    pilot_smoke = read(validation / "youtube-formats" / "qa.json")

    # Delivered files: manifest vs export metadata vs actual bytes; ASS events vs quality reports.
    manifest = read(delivery / "manifest.json")
    delivered = []
    for index, story in enumerate(manifest["stories"], 1):
        if story["clip_id"] == "clip-9c2ddfb59d97df48":
            export = pilot / "exports" / "context_glossary" / story["clip_id"]
            origin = "pilot project, M2 (context_glossary) export, Qwen3 8B, automatic text (no edits)"
        else:
            export = project / "exports_reviewed" / "context" / story["clip_id"]
            origin = "full-stream project, M1 (context) export with assistant review edits, Qwen3 4B"
        meta = read(export / "metadata.json")
        edits = read(export / "edits.json")
        for variant in ("landscape", "shorts"):
            entry = story["files"][variant]
            file = delivery / entry["file"].replace("\\", "/")
            recorded = meta["youtube_variants"][variant]["output_sha256"][f"youtube_{variant}.mp4"]
            ass = export / f"subtitles.youtube_{variant}.ass"
            report = read(export / f"quality_report.youtube_{variant}.json")
            delivered.append(
                {
                    "story_index": index,
                    "clip_id": story["clip_id"],
                    "variant": variant,
                    "origin": origin,
                    "edited_segments": len(edits.get("translations", {})),
                    "file": f"outputs/deliveries/<delivery>/{'video-biasa' if variant == 'landscape' else 'shorts'}/<story {index:02d}>.mp4",
                    "sha256_actual_equals_manifest": sha256(file) == entry["sha256"],
                    "manifest_equals_export_metadata": entry["sha256"] == recorded,
                    "ass_sha256_equals_export_metadata": sha256(ass)
                    == meta["youtube_variants"][variant]["output_sha256"][f"subtitles.youtube_{variant}.ass"],
                    "ass_dialogue_events": ass_dialogues(ass),
                    "quality_report_cue_count": report["english"]["cue_count"],
                    "covered_by": "more-creator-media/qa.json + visual-review.json"
                    if story["clip_id"] != "clip-9c2ddfb59d97df48"
                    else "youtube-formats/qa.json (smoke check, 4 frames)",
                }
            )

    not_checked = [
        "whether burned-in subtitle pixels match the reviewed text (only the ASS file hash and sampled frames)",
        "audio/video synchronisation inside the file and against the source (no correlation or frame alignment in this script)",
        "subtitle timing relative to actual speech onsets/offsets (cue times are ASR segment times; no forced alignment or human timing review)",
        "reading speed, minimum duration, layout (recorded separately by the formatter quality reports, not asserted here)",
        "translation accuracy, bilingual readability, comprehension by viewers (no human bilingual reviewer or viewer study)",
        "whether the clip interval contains the story evidence (checked elsewhere at record level only: more-clips-review-application-qa.json)",
        "loudness, clipping or audio quality",
        "the delivered copies in outputs/deliveries (the script hashes the export folder; delivery copies were hashed by package_creator_youtube.py)",
    ]
    result = {
        "script": str(Path(__file__).resolve()),
        "scripted_check_16_new_files": {
            "script": str(qa_script),
            "script_sha256": sha256(qa_script),
            "result_file": str(validation / "more-creator-media" / "qa.json"),
            "status": qa["status"],
            "checked_at_utc": qa["checked_at_utc"],
            "recorded_scope": qa["scope"],
            "files_checked": qa["youtube_video_count"],
            "stories": qa["fresh_story_count"],
            "asserts": asserts,
            "uses_probe_media_only_for_media": "probe_media(" in script_text and "verify_media(" not in script_text,
            "full_decode_in_this_script": False,
            "full_decode_note": "a full decode of both streams ran at render time inside export (media.verify_media), not in this QA script",
            "frames_extracted_not_inspected_by_script": sum(d["frames_extracted"] for d in durations),
            "frame_rule": "per variant, midpoints of the cue closest to 4.0 s and the cue closest to 65% of the clip duration (PNG files in more-creator-media/)",
            "max_abs_probe_duration_minus_interval_s": max(d["abs_duration_diff_s"] for d in durations),
            "per_variant": durations,
            "not_checked": not_checked,
        },
        "visual_check_32_frames": {
            "file": str(validation / "more-creator-visual-agent" / "visual-review.json"),
            "performed_by": visual["review_origin"],
            "performed_by_plain": "the cloud AI assistant inspecting extracted PNG frames (observations passed as text to record_review.py); no human viewer",
            "model_calls_by_project_pipeline": visual["model_calls"],
            "status": visual["status"],
            "reviewed_clip_count": visual["reviewed_clip_count"],
            "reviewed_variant_count": visual["reviewed_variant_count"],
            "reviewed_frame_count": visual["reviewed_frame_count"],
            "frames_per_variant": 2,
            "frame_selection_rule": "extract_ready.py: per variant, the first cue lasting >= 0.7 s that is not the longest, and the cue with the longest line; sampled at the cue midpoint (cues < 0.35 s ignored)",
            "recorded_scope": visual["scope"],
            "recorded_limits": visual["limits"],
            "frames_manifest_scope": frames_manifest["review_scope"],
            "all_frame_image_hashes_still_match": all(f["image_sha256_matches"] for f in visual_frames),
            "frames": visual_frames,
            "covers": ["subtitle legibility (font size, outline, glyph clipping) on still frames", "safe margins", "composition: uncropped source frame, face/chat/set list retained, vertical blur background"],
            "does_not_cover": ["playback", "reading speed", "timing against speech", "audio", "translation meaning", "bilingual comprehension"],
        },
        "delivered_pilot_story_smoke_check": {
            "file": str(validation / "youtube-formats" / "qa.json"),
            "status": pilot_smoke["status"],
            "probes": pilot_smoke["probes"],
            "visual_qa": pilot_smoke["visual_qa"],
            "readability_warnings": pilot_smoke["readability_warnings"],
            "note": "covers delivered story 01 (pilot M2 export, 2 files): probe dims/fps/duration within 0.1 s/codecs and 4 assistant-reviewed frames",
        },
        "delivered_files": delivered,
        "delivered_summary": {
            "files": len(delivered),
            "all_bytes_match_manifest": all(d["sha256_actual_equals_manifest"] for d in delivered),
            "all_manifest_hashes_match_export_metadata": all(d["manifest_equals_export_metadata"] for d in delivered),
            "all_ass_hashes_match_export_metadata": all(d["ass_sha256_equals_export_metadata"] for d in delivered),
            "all_ass_event_counts_equal_quality_report_cue_counts": all(
                d["ass_dialogue_events"] == d["quality_report_cue_count"] for d in delivered
            ),
            "ass_events_new_16_landscape": sum(d["ass_dialogue_events"] for d in delivered if d["variant"] == "landscape" and d["story_index"] > 1),
            "ass_events_new_16_vertical": sum(d["ass_dialogue_events"] for d in delivered if d["variant"] == "shorts" and d["story_index"] > 1),
            "ass_events_all_18_landscape": sum(d["ass_dialogue_events"] for d in delivered if d["variant"] == "landscape"),
            "ass_events_all_18_vertical": sum(d["ass_dialogue_events"] for d in delivered if d["variant"] == "shorts"),
        },
    }
    out = HERE / "delivery_checks.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["delivered_summary"], indent=1))
    for a in asserts:
        print(a["line"], a["class"])
    print("max duration diff", result["scripted_check_16_new_files"]["max_abs_probe_duration_minus_interval_s"])
    print("visual frames", len(visual_frames), result["visual_check_32_frames"]["all_frame_image_hashes_still_match"])


if __name__ == "__main__":
    main()

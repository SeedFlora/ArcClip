"""Recompute English subtitle cues and warnings with the project's own formatter.

Purpose (reviewer comment 6): compare automatic (pre-edit) and reviewed
(post-edit) subtitle texts under the two creator presets used for delivery:

* landscape: 38 characters per line, 60 px font (``_youtube_subtitle_config(.., "landscape")``)
* vertical ("shorts"): 24 characters per line, 72 px font (``.."shorts"``)

Public helpers
--------------
``preset_config(preset, config=None) -> SubtitleConfig``
``recompute_cues(items, preset, *, clip_start_s=None, clip_end_s=None, uncertain=None, config=None) -> dict``
    ``items`` is a list of ``(start_s, end_s, english_text)`` on the source timeline.
``recompute_export_dir(project, export_dir, preset, *, text) -> dict``
    Re-runs the exact export inputs stored in an export folder; ``text`` is
    ``"reviewed"`` (stored edits) or ``"automatic"`` (no text edits; same bounds),
    or ``"automatic_bounds"`` (no edits at all, automatic clip interval).

Running this file verifies the helpers against the stored reviewed reports of
the full-stream run and writes ``subtitle_recompute_check.json`` next to this
script. It is read-only with respect to every project folder; no media,
GPU, or LLM work is performed. No transcript text is written to the output.

Usage:  <PROJECT_ROOT>\\.venv\\Scripts\\python.exe -B subtitle_recompute.py [PROJECT_DIR] [MODE]
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never create __pycache__ inside src/ or here

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from vtubeclip.cache import stable_hash  # noqa: E402
from vtubeclip.config import Config, SubtitleConfig  # noqa: E402
from vtubeclip.export import _edited_clip, _normalize_edits, _youtube_subtitle_config  # noqa: E402
from vtubeclip.schemas import (  # noqa: E402
    Clip,
    Segment,
    Transcript,
    Translation,
    TranslationSet,
)
from vtubeclip.subtitles import build_subtitles  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554")
PRESET_NAMES = {"landscape": "landscape", "vertical": "shorts", "shorts": "shorts"}


def _read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def preset_config(preset: str, config: Config | None = None) -> SubtitleConfig:
    """SubtitleConfig exactly as export uses it for the creator presets."""
    return _youtube_subtitle_config(config or Config(), PRESET_NAMES[preset])


def _summary(report: dict, preset: str, cfg: SubtitleConfig, keep_cues: bool) -> dict:
    english = report["english"]
    result = {
        "preset": preset,
        "thresholds": cfg.model_dump(mode="json"),
        "cue_count": english["cue_count"],
        "warning_counts": english["warning_counts"],
        "estimated_timing_cues": english["estimated_timing_cues"],
        "needs_review": report["needs_review"],
        "clamp_count": len(report["clamps"]),
    }
    if keep_cues:
        result["cues"] = [
            {
                key: cue[key]
                for key in ("segment_id", "start_s", "end_s", "characters", "characters_per_second", "flags")
            }
            for cue in english["cues"]
        ]
    return result


def recompute_cues(
    items: list[tuple[float, float, str]],
    preset: str = "landscape",
    *,
    clip_start_s: float | None = None,
    clip_end_s: float | None = None,
    uncertain: list[bool] | None = None,
    config: Config | None = None,
    keep_cues: bool = False,
) -> dict:
    """Format (start_s, end_s, english_text) items with the delivery formatter.

    Items are treated as source-timeline utterances (one subtitle source unit
    each). The clip interval defaults to [min start, max end]. ``uncertain``
    marks items whose automatic translation carried an uncertainty note; this
    only adds the ``translation_uncertain`` cue flag (needs_review), never a
    warning count. Japanese cues are built from empty text and ignored.
    """
    if not items:
        raise ValueError("at least one (start_s, end_s, english_text) item is required")
    order = sorted(range(len(items)), key=lambda i: (items[i][0], i))
    segments = [
        Segment(segment_id=f"u{rank:05d}", start_s=float(items[i][0]), end_s=float(items[i][1]), text_ja="")
        for rank, i in enumerate(order)
    ]
    start = min(s.start_s for s in segments) if clip_start_s is None else float(clip_start_s)
    end = max(s.end_s for s in segments) if clip_end_s is None else float(clip_end_s)
    transcript = Transcript(
        video_id="recompute",
        duration_s=max(end, max(s.end_s for s in segments)) + 1.0,
        segments=segments,
        model="recompute",
        synthetic=True,
    )
    selected = [s for s in segments if s.start_s < end and s.end_s > start]
    clip = Clip(
        clip_id="recompute",
        title_en="recompute",
        start_segment_id=selected[0].segment_id,
        end_segment_id=selected[-1].segment_id,
        evidence_segment_ids=[selected[0].segment_id],
        category="explanation",
        selection_reason="recompute",
        rubric_score=0,
        start_s=start,
        end_s=end,
        segment_ids=[s.segment_id for s in selected],
    )
    flags = uncertain or [False] * len(items)
    translations = TranslationSet(
        mode="context",
        model="recompute",
        model_digest="recompute",
        synthetic=True,
        translations=[
            Translation(
                segment_id=f"u{rank:05d}",
                text_en=str(items[i][2]),
                uncertainty_note="uncertain" if flags[i] else "",
            )
            for rank, i in enumerate(order)
        ],
    )
    cfg = preset_config(preset, config)
    bundle = build_subtitles(transcript, clip, translations, cfg)
    return _summary(bundle.quality_report, preset, cfg, keep_cues)


def _apply_transcript_edits(transcript: Transcript, review: dict) -> Transcript:
    edits = review.get("transcript", {}) if review else {}
    if not edits:
        return transcript
    return Transcript.model_validate(
        {
            **transcript.model_dump(),
            "segments": [
                s.model_copy(update={"text_ja": edits.get(s.segment_id, s.text_ja)}) for s in transcript.segments
            ],
        }
    )


def recompute_export_dir(project: Path, export_dir: Path, preset: str, *, text: str = "reviewed") -> dict:
    """Re-run build_subtitles on the exact inputs stored with one export.

    Inputs read: project transcript.json (+ review.json transcript edits when the
    export is under exports_reviewed), project config.json, and from the export
    folder: metadata.json (automatic_clip), translations.automatic.json, edits.json.
    """
    project, export_dir = Path(project), Path(export_dir)
    config = Config.model_validate(_read(project / "config.json"))
    transcript = Transcript.model_validate(_read(project / "transcript.json"))
    review = _read(project / "review.json") if (project / "review.json").exists() else {}
    if export_dir.parent.parent.name == "exports_reviewed":
        transcript = _apply_transcript_edits(transcript, review)
    metadata = _read(export_dir / "metadata.json")
    transcript_matches_export = (
        stable_hash(transcript) == metadata.get("transcript_provenance", {}).get("artifact_hash")
    )
    clip = Clip.model_validate(metadata["automatic_clip"])
    translations = TranslationSet.model_validate(_read(export_dir / "translations.automatic.json"))
    stored_edits = _normalize_edits(_read(export_dir / "edits.json"))
    if text == "reviewed":
        edit_data = stored_edits
    elif text == "automatic":
        edit_data = {**stored_edits, "translations": {}}
    elif text == "automatic_bounds":
        edit_data = {"translations": {}}
    else:
        raise ValueError("text must be reviewed, automatic or automatic_bounds")
    effective = _edited_clip(clip, transcript, edit_data)
    cfg = preset_config(preset, config)
    bundle = build_subtitles(transcript, effective, translations, cfg, edit_data["translations"])
    if effective.review_flags:
        bundle.quality_report["clip_review_flags"] = effective.review_flags
        bundle.quality_report["needs_review"] = True
    result = _summary(bundle.quality_report, preset, cfg, keep_cues=False)
    result.update(
        clip_id=clip.clip_id,
        text=text,
        effective_start_s=effective.start_s,
        effective_end_s=effective.end_s,
        effective_segment_count=len(effective.segment_ids),
        edited_text_segments=len(edit_data["translations"]),
        transcript_hash_matches_export=transcript_matches_export,
    )
    # Equivalence of the tuple API with the project-level call (same bounds/text).
    english = {t.segment_id: t for t in translations.translations}
    segment_map = {s.segment_id: s for s in transcript.segments}
    items = [
        (
            segment_map[sid].start_s,
            segment_map[sid].end_s,
            edit_data["translations"].get(sid, english[sid].text_en),
        )
        for sid in effective.segment_ids
    ]
    tuple_result = recompute_cues(
        items,
        preset,
        clip_start_s=effective.start_s,
        clip_end_s=effective.end_s,
        uncertain=[bool(english[sid].uncertainty_note) for sid in effective.segment_ids],
        config=config,
    )
    result["tuple_api_equivalent"] = all(
        tuple_result[key] == result[key] for key in ("cue_count", "warning_counts", "estimated_timing_cues")
    )
    return result


def verify(project: Path, mode: str = "context") -> dict:
    project = Path(project)
    out = {"project": str(project), "mode": mode, "export_kind": "exports_reviewed", "presets": {}}
    folders = sorted((project / "exports_reviewed" / mode).glob("clip-*"))
    for preset, stored_name in (("landscape", "landscape"), ("vertical", "shorts")):
        rows = []
        for folder in folders:
            stored = _read(folder / f"quality_report.youtube_{stored_name}.json")["english"]
            reviewed = recompute_export_dir(project, folder, preset, text="reviewed")
            automatic = recompute_export_dir(project, folder, preset, text="automatic")
            automatic_bounds = recompute_export_dir(project, folder, preset, text="automatic_bounds")
            rows.append(
                {
                    "clip_id": folder.name,
                    "stored_post_edit": {
                        "cue_count": stored["cue_count"],
                        "warning_counts": stored["warning_counts"],
                        "estimated_timing_cues": stored["estimated_timing_cues"],
                    },
                    "recomputed_post_edit_matches_stored": all(
                        reviewed[k] == stored[k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")
                    ),
                    "post_edit": {k: reviewed[k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")},
                    "pre_edit_same_bounds": {
                        k: automatic[k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")
                    },
                    "pre_edit_automatic_bounds": {
                        k: automatic_bounds[k] for k in ("cue_count", "warning_counts", "estimated_timing_cues")
                    },
                    "edited_text_segments": reviewed["edited_text_segments"],
                    "effective_segment_count": reviewed["effective_segment_count"],
                    "transcript_hash_matches_export": reviewed["transcript_hash_matches_export"],
                    "tuple_api_equivalent": reviewed["tuple_api_equivalent"]
                    and automatic["tuple_api_equivalent"],
                }
            )

        def total(key: str, field: str):
            if field == "cue_count" or field == "estimated_timing_cues":
                return sum(row[key][field] for row in rows)
            return sum(row[key]["warning_counts"][field] for row in rows)

        totals = {
            key: {
                "cue_count": total(key, "cue_count"),
                "estimated_timing_cues": total(key, "estimated_timing_cues"),
                **{f: total(key, f) for f in ("reading_speed", "too_short", "layout", "overlap", "invalid_interval", "empty_text")},
            }
            for key in ("stored_post_edit", "post_edit", "pre_edit_same_bounds", "pre_edit_automatic_bounds")
        }
        out["presets"][preset] = {
            "stored_report_name": f"quality_report.youtube_{stored_name}.json",
            "thresholds": preset_config(preset, Config.model_validate(_read(project / "config.json"))).model_dump(
                mode="json"
            ),
            "clips": rows,
            "totals": totals,
            "all_post_edit_recomputations_match_stored": all(
                row["recomputed_post_edit_matches_stored"] for row in rows
            ),
            "all_tuple_api_equivalent": all(row["tuple_api_equivalent"] for row in rows),
            "all_transcripts_match_export_hash": all(row["transcript_hash_matches_export"] for row in rows),
        }
    return out


def main() -> None:
    project = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PROJECT
    mode = sys.argv[2] if len(sys.argv) > 2 else "context"
    result = {
        "generated_by": str(Path(__file__).resolve()),
        "note": "Read-only recomputation with vtubeclip.subtitles.build_subtitles; counts are English cues only.",
        "verification": verify(project, mode),
        "api_examples": {
            "landscape_preset": preset_config("landscape").model_dump(mode="json"),
            "vertical_preset": preset_config("vertical").model_dump(mode="json"),
            "synthetic_tuple_example": recompute_cues(
                [(0.0, 1.2, "Synthetic short line."), (1.2, 2.0, "Another synthetic utterance that is long.")],
                "vertical",
                keep_cues=True,
            ),
        },
    }
    output = HERE / "subtitle_recompute_check.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for preset, data in result["verification"]["presets"].items():
        print(preset, json.dumps(data["totals"]), "match_stored=", data["all_post_edit_recomputations_match_stored"],
              "tuple_api=", data["all_tuple_api_equivalent"], "transcript_hash=", data["all_transcripts_match_export_hash"])
    print("wrote", output)


if __name__ == "__main__":
    main()

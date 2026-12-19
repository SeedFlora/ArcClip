"""Does adding a source URL after export re-render media? (synthetic, mocked media)

Uses the same mocking approach as tests/test_export.py::mocked_media: the
FFmpeg-facing functions are replaced in-process, so no media is encoded. All
files are written to a temporary folder inside this script's directory and
removed afterwards. Output: check_attribution_rerender.json next to this script.

Usage: <PROJECT_ROOT>\\.venv\\Scripts\\python.exe -B check_attribution_rerender.py
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import vtubeclip.export as export  # noqa: E402
from vtubeclip.cache import file_sha256  # noqa: E402
from vtubeclip.config import Config  # noqa: E402
from vtubeclip.schemas import Clip, Segment, Transcript, Translation, TranslationSet, Video  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = HERE / "_tmp_attribution_check"
calls: list[tuple] = []


def render(source, output, start_s, end_s, **kwargs):
    calls.append(("render", start_s, end_s))
    Path(output).write_bytes(b"synthetic rendered clip")
    return output


def burn(source, ass, output):
    calls.append(("burn",))
    Path(output).write_bytes(b"synthetic burned clip" + Path(ass).read_bytes())
    return output


def verify(path, expected_duration_s=None):
    name = Path(path).name
    width, height = (1920, 1080) if name == "youtube_landscape.mp4" else (1080, 1920) if name == "youtube_shorts.mp4" else (320, 180)
    return {"duration_s": expected_duration_s, "width": width, "height": height, "frame_rate": 25,
            "source_offset_s": 0, "video_start_s": 0, "audio_start_s": 0}


def youtube(source, ass, output, *, preset):
    calls.append(("youtube", preset))
    Path(output).write_bytes(b"synthetic YouTube variant " + Path(ass).read_bytes())
    return output


def main() -> None:
    export.render_clip, export.burn_subtitles, export.verify_media, export.render_youtube_variant = render, burn, verify, youtube
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir()
    try:
        source = WORK / "SYNTHETIC_source.mp4"
        source.write_bytes(b"synthetic source; mocked media adapter")
        video = Video(video_id="synthetic", source_sha256=file_sha256(source), source_path=str(source), duration_s=10,
                      permission_note="Synthetic fixture only", permission_confirmed=True, width=320, height=180,
                      frame_rate=25, synthetic=True)
        transcript = Transcript(video_id="synthetic", duration_s=10, model="mock", synthetic=True, segments=[
            Segment(segment_id="s1", start_s=1, end_s=3, text_ja="synthetic"),
            Segment(segment_id="s2", start_s=4, end_s=6, text_ja="synthetic")])
        clip = Clip(clip_id="c1", title_en="Synthetic", start_segment_id="s1", end_segment_id="s2",
                    evidence_segment_ids=["s1"], category="explanation", selection_reason="Synthetic", rubric_score=1,
                    start_s=1, end_s=6, segment_ids=["s1", "s2"])
        translations = TranslationSet(mode="context", model="mock", model_digest="synthetic", synthetic=True,
                                      translations=[Translation(segment_id="s1", text_en="One."),
                                                    Translation(segment_id="s2", text_en="Two.")])
        editorial = {"title_id": "SYNTHETIC judul", "caption_id": "SYNTHETIC caption.", "essence_id": "SYNTHETIC inti.",
                     "evidence_segment_ids": ["s1"], "clip_id": "c1", "needs_review": False, "review_note": "",
                     "stale_warnings": []}
        results = {}
        for youtube_enabled in (False, True):
            output = WORK / f"export_youtube_{youtube_enabled}"
            config = Config(youtube={"enabled": youtube_enabled})
            calls.clear()
            first = export.export_clip(video, clip, transcript, translations, output, config, editorial=editorial)
            first_calls = list(calls)
            calls.clear()
            same = export.export_clip(video, clip, transcript, translations, output, config, editorial=editorial)
            same_calls = list(calls)
            calls.clear()
            linked = video.model_copy(update={"source_url": "https://example.invalid/watch?v=synthetic"})
            after = export.export_clip(linked, clip, transcript, translations, output, config, editorial=editorial)
            after_calls = list(calls)
            results[f"youtube_variants_enabled={youtube_enabled}"] = {
                "first_export_media_calls": len(first_calls),
                "unchanged_rerun_media_calls": len(same_calls),
                "rerun_after_adding_source_url_media_calls": len(after_calls),
                "rerun_after_adding_source_url_cache_hit": after.get("cache_hit"),
                "export_key_changed": first["export_key"] != after["export_key"],
                "posting_review_reasons_before": first.get("posting_review_reasons"),
                "posting_review_reasons_after": after.get("posting_review_reasons"),
                "posting_md_has_url_after": "https://example.invalid" in (output / "posting.md").read_text(encoding="utf-8")
                if (output / "posting.md").exists() else None,
                "caption_txt_has_url_after": "https://example.invalid" in (output / "caption.txt").read_text(encoding="utf-8"),
            }
        report = {
            "generated_by": str(Path(__file__).resolve()),
            "export_module": export.__file__,
            "has_source_attribution_helper": hasattr(export, "_source_attribution"),
            "results": results,
            "interpretation": "media calls > 0 after only adding source_url means the media cache was invalidated by an attribution-only change",
        }
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    (HERE / "check_attribution_rerender.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

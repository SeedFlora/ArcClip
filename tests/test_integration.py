r"""Opt-in genuine model/media inference. No synthetic fallback or fixture inputs.

PowerShell example (after installing local assets):
  $env:VTUBECLIP_TEST_VIDEO='D:\permitted\japanese-dialogue.mp4'
  $env:VTUBECLIP_TEST_PERMISSION_NOTE='Owner authorization documented in ...'
  python -m pytest tests/test_integration.py --run-integration -m integration -v

The operator selects genuine authorized Japanese dialogue with enough evidence
for a complete 30-90s clip. Missing assets are skips with explicit NOT_RUN reasons;
once all prerequisites exist, actual pipeline failures fail the test.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vtubeclip.asr import ASRError, resolve_model_identity
from vtubeclip.cache import file_sha256, read_json
from vtubeclip.config import Config, load_config
from vtubeclip.llm import LLMError, OllamaClient
from vtubeclip.media import MediaError, executable, probe_media, verify_media
from vtubeclip.pipeline import process_video
from vtubeclip.schemas import Clip, Summary, Transcript, TranslationMode, TranslationSet, Video
from vtubeclip.summarize import validate_summary


@pytest.mark.integration
def test_real_permitted_video_complete_pipeline(tmp_path):
    raw_path = os.environ.get("VTUBECLIP_TEST_VIDEO", "")
    note = os.environ.get("VTUBECLIP_TEST_PERMISSION_NOTE", "").strip()
    if not raw_path or not note:
        pytest.skip(
            "NOT_RUN: provide a genuine Japanese video in VTUBECLIP_TEST_VIDEO and explicit authorization note in VTUBECLIP_TEST_PERMISSION_NOTE"
        )
    source = Path(raw_path).expanduser().resolve()
    if not source.is_file():
        pytest.skip(f"NOT_RUN: supplied permitted media does not exist: {source}")
    if "fixtures" in {p.lower() for p in source.parts} or source.name.lower().startswith("synthetic"):
        pytest.fail("Synthetic unit fixtures cannot be used as real-model E2E evidence")
    reuse_path = os.environ.get("VTUBECLIP_TEST_REUSE_PROJECT")
    preserved = {}
    previous_runtime_count = 0
    if reuse_path:
        existing = Path(reuse_path).expanduser().resolve()
        video = Video.model_validate(read_json(existing / "video.json"))
        config = Config.model_validate(read_json(existing / "config.json"))
        sampling = read_json(existing / "sampling.json")
        settings = read_json(existing / "translation_settings.json")
        old_transcript = Transcript.model_validate(read_json(existing / "transcript.json"))
        assert video.synthetic is False and old_transcript.synthetic is False
        assert video.video_id == old_transcript.video_id
        assert video.permission_confirmed and video.permission_note.strip()
        assert source == Path(video.source_path).resolve(), "Reuse must retain the saved source path"
        assert file_sha256(source) == video.source_sha256, (
            "Reuse source hash differs from the original import"
        )
        assert config.asr.local_files_only and not config.research, (
            "Reuse requires an offline application project"
        )
        assert old_transcript.metadata["sample_start_s"] == sampling["start_s"]
        assert old_transcript.metadata["sample_end_s"] == sampling["end_s"]
        assert sampling["duration_s"] == sampling["end_s"] - sampling["start_s"]
        assert config.highlight.top_k == 1, (
            "This reuse smoke test verifies the saved single-clip pilot configuration"
        )
        if (existing / "review.json").exists():
            review = read_json(existing / "review.json")
            assert not any(review.get(key) for key in ("clips", "transcript", "translation_edits")), (
                "Automatic resume verification requires an unedited pilot; saved human edits remain untouched"
            )
        selected_mode = TranslationMode(settings["mode"])
        glossary = Path(settings["glossary_path"]) if settings.get("glossary_path") else None
        if glossary:
            assert glossary.is_file() and file_sha256(glossary) == settings["glossary_hash"], (
                "Saved glossary changed since the pilot run"
            )
        if selected_mode == TranslationMode.context_glossary:
            assert glossary is not None, "Saved M2 pilot has no glossary"
        for variable, saved_value in (
            ("VTUBECLIP_TEST_START_S", sampling["start_s"]),
            ("VTUBECLIP_TEST_SECONDS", sampling["duration_s"]),
        ):
            if variable in os.environ:
                assert float(os.environ[variable]) == saved_value, (
                    "Reuse sampling must match the saved pilot exactly"
                )
        if os.environ.get("VTUBECLIP_TEST_GLOSSARY"):
            assert (
                glossary is not None
                and Path(os.environ["VTUBECLIP_TEST_GLOSSARY"]).resolve() == glossary.resolve()
            ), "Reuse must retain the saved glossary"
        old_clips = [Clip.model_validate(item) for item in read_json(existing / "clips.json")]
        artifact_paths = [
            existing / name
            for name in (
                "video.json",
                "config.json",
                "sampling.json",
                "transcript.json",
                "summary.json",
                "clips.json",
            )
        ]
        artifact_paths.append(existing / "translations" / f"{selected_mode.value}.json")
        for clip in old_clips:
            export_dir = existing / "exports" / selected_mode.value / clip.clip_id
            artifact_paths.extend(
                export_dir / name
                for name in (
                    "clip.mp4",
                    "clip_subbed.mp4",
                    "subtitles.en.srt",
                    "subtitles.en.ass",
                    "subtitles.ja.srt",
                    "metadata.json",
                    "quality_report.json",
                )
            )
        preserved = {path: file_sha256(path) for path in artifact_paths}
        previous_runtime_count = len((existing / "runtime.jsonl").read_text(encoding="utf-8").splitlines())
        process_options = dict(
            title=video.title,
            creator=video.creator,
            source_url=video.source_url,
            permission_note=video.permission_note,
            permission_confirmed=video.permission_confirmed,
            audio_track=video.audio_track,
            mode=selected_mode,
            glossary=glossary,
            resume=True,
            sample_start_s=sampling["start_s"],
            sample_end_s=sampling["end_s"],
        )
        output_root = existing.parent
    else:
        config = load_config(os.environ.get("VTUBECLIP_TEST_PROFILE", "laptop"))
        # Inference integration never downloads assets automatically.
        config.asr.local_files_only = True
        config.research = False
        glossary_path = os.environ.get("VTUBECLIP_TEST_GLOSSARY")
        glossary = Path(glossary_path) if glossary_path else None
        maximum = float(os.environ.get("VTUBECLIP_TEST_SECONDS", "180"))
        sample_start = float(os.environ.get("VTUBECLIP_TEST_START_S", "0"))
        process_options = dict(
            permission_note=note,
            permission_confirmed=True,
            creator="Integration operator supplied",
            glossary=glossary,
            resume=False,
            sample_start_s=sample_start,
            sample_end_s=sample_start + maximum,
        )
        output_root = tmp_path / "real-e2e"
    try:
        executable("ffmpeg")
        executable("ffprobe")
    except MediaError as exc:
        pytest.skip(f"NOT_RUN: FFmpeg/ffprobe is unavailable: {exc}")
    info = probe_media(source)
    if not reuse_path:
        process_options["sample_end_s"] = min(info["duration_s"], process_options["sample_end_s"])
    if config.asr.device == "cuda":
        import ctranslate2

        if ctranslate2.get_cuda_device_count() == 0:
            pytest.skip(
                "NOT_RUN: selected ASR profile requires CUDA but CTranslate2 detects no CUDA GPU; select an explicit CPU profile"
            )
    try:
        resolve_model_identity(config.asr)
    except ASRError as exc:
        pytest.skip(f"NOT_RUN: genuine local ASR weights are unavailable: {exc}")
    client = OllamaClient(config.llm, tmp_path / "preflight")
    try:
        client.preflight(probe=False)
    except LLMError as exc:
        pytest.skip(f"NOT_RUN: local Ollama/model metadata is unavailable: {exc}")
    finally:
        client.close()
    project = process_video(source, config, output_root, **process_options)
    if reuse_path:
        assert project == existing
        assert all(file_sha256(path) == digest for path, digest in preserved.items()), (
            "A cache resume changed a saved automatic artifact"
        )
        import json

        added_runtime = [
            json.loads(line)
            for line in (project / "runtime.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[previous_runtime_count:]
        ]
        checked_stages = {
            "asr",
            "summary",
            "highlights",
            f"translation_{selected_mode.value}",
            f"render_{selected_mode.value}",
        }
        stage_records = [row for row in added_runtime if row["stage"] in checked_stages]
        assert {row["stage"] for row in stage_records} == checked_stages
        assert all(row["status"] == "completed" and row["cache_hit"] for row in stage_records), (
            "Reuse should complete each automatic stage from matching cache"
        )
    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    summary = Summary.model_validate(read_json(project / "summary.json"))
    clips = [Clip.model_validate(item) for item in read_json(project / "clips.json")]
    assert transcript.segments and not transcript.synthetic
    assert transcript.model_digest != "unresolved"
    validate_summary(summary, {s.segment_id for s in transcript.segments})
    assert summary.points, "No evidence-backed summary was produced"
    assert clips, "No candidate clip was produced; choose permitted media with sufficient transcript evidence"
    mode = read_json(project / "translation_settings.json")["mode"]
    translations = TranslationSet.model_validate(read_json(project / "translations" / f"{mode}.json"))
    assert (
        translations.translations and not translations.synthetic and translations.model_digest != "unresolved"
    )
    assert {t.segment_id for t in translations.translations} == {
        sid for clip in clips for sid in clip.segment_ids
    }
    for clip in clips:
        destination = project / "exports" / mode / clip.clip_id
        expected = [
            "clip.mp4",
            "clip_subbed.mp4",
            "subtitles.en.srt",
            "subtitles.en.ass",
            "subtitles.ja.srt",
            "metadata.json",
            "quality_report.json",
        ]
        assert all((destination / filename).is_file() for filename in expected)
        verify_media(destination / "clip_subbed.mp4", clip.end_s - clip.start_s)
        metadata = read_json(destination / "metadata.json")
        assert metadata["status"] == "completed" and metadata["synthetic"] is False
        assert "-->" in (destination / "subtitles.en.srt").read_text(encoding="utf-8")

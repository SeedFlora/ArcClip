"""Shared CLI/UI pipeline. Source artifacts and human edits are kept separate."""

from __future__ import annotations

import json
import math
import re
import subprocess
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import psutil

from .cache import StageCache, atomic_json, file_sha256, project_lock, read_json, stable_hash
from .config import ROOT, Config, YouTubeExportConfig
from .doctor import environment_snapshot
from .media import extract_audio, probe_media
from .schemas import Clip, Summary, Transcript, TranslationMode, TranslationSet, Video


class ResourceSampler:
    """RAM includes the process tree; VRAM is device usage, not isolated app usage."""

    def __init__(self):
        self.ram_peak_mb = None
        self.vram_peak_mb = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.is_set():
            try:
                process = psutil.Process()
                memory = (
                    sum(
                        p.memory_info().rss
                        for p in [process, *process.children(recursive=True)]
                        if p.is_running()
                    )
                    / 1024**2
                )
                self.ram_peak_mb = max(self.ram_peak_mb or 0, memory)
            except (psutil.Error, OSError):
                memory = None
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    shell=False,
                )
                if result.returncode == 0:
                    used = max(float(x.strip()) for x in result.stdout.splitlines())
                    self.vram_peak_mb = max(self.vram_peak_mb or 0, used)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                used = None
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3)


def _record(project: Path, row: dict):
    row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **row}
    with (project / "runtime.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _llm_metrics_delta(before: dict, after: dict) -> dict:
    """Subtract cumulative counters only within the same outer LLM stage.

    A client also exposes its last finished stage. Starting another stage resets
    those counters, so its values are already the current stage's measurements.
    Legacy/custom providers without scope IDs are treated as reset when their
    stage changes or any cumulative counter falls; do not clamp lost work to 0.
    """
    if after == before and after.get("status") in {"completed", "failed"}:
        # No new scope or activity: this is an unchanged old finished snapshot,
        # e.g. a top-level stage cache hit that never enters the LLM stage.
        return {}
    before_scope, after_scope = before.get("metrics_scope_id"), after.get("metrics_scope_id")
    if before_scope != after_scope and (before_scope is not None or after_scope is not None):
        return dict(after)
    if before_scope is None and after_scope is None:
        counters = {
            "requests_total",
            "failed_attempts",
            "cache_hits",
            "ollama_load_s",
            "ollama_total_s",
            "request_latency_s",
            "processed_audio_duration_s",
            "requested_audio_duration_s",
            "duration_s",
        }
        stage_changed = before.get("stage") and after.get("stage") and before["stage"] != after["stage"]
        counters_reset = any(
            isinstance(before.get(key), (int, float))
            and not isinstance(before[key], bool)
            and isinstance(after.get(key), (int, float))
            and not isinstance(after[key], bool)
            and after[key] < before[key]
            for key in counters
        )
        if stage_changed or counters_reset:
            return dict(after)
    return {
        key: value - before.get(key, 0)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isinstance(before.get(key, 0), (int, float))
        and not isinstance(before.get(key, 0), bool)
        else value
        for key, value in after.items()
    }


def _timed(
    project: Path,
    stage: str,
    audio_s: float,
    fn: Callable,
    cache: StageCache | None = None,
    metrics: Callable | None = None,
):
    started = time.perf_counter()
    requested_audio_s = audio_s
    status, error = "completed", None
    result = None
    before_metrics = dict(metrics() or {}) if metrics else {}
    atomic_json(project / "status" / f"{stage}.json", {"stage": stage, "status": "running"})
    with ResourceSampler() as resources:
        try:
            result = fn()
            return result
        except BaseException as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.perf_counter() - started
            after_metrics = dict(metrics() or {}) if metrics else {}
            extra = _llm_metrics_delta(before_metrics, after_metrics)
            data = result.model_dump() if hasattr(result, "model_dump") else result
            is_hit = cache.last_cache_hit if cache else False
            model_load_s = extra.get("ollama_load_s")
            if is_hit:
                model_load_s = 0
                audio_s = 0
            if isinstance(data, dict):
                is_hit = data.get("cache_hit", is_hit)
                if stage == "asr":
                    meta = data.get("metadata", {})
                    is_hit = is_hit or meta.get("cache_hit", False)
                    model_load_s = (
                        0
                        if is_hit
                        else sum(
                            chunk.get("model_load_s", 0)
                            for chunk in meta.get("chunks", [])
                            if not chunk.get("cache_hit")
                        )
                    )
                    audio_s = 0 if is_hit else meta.get("processed_audio_duration_s", audio_s)
                if stage.startswith("render_"):
                    audio_s = (
                        0 if is_hit else data.get("runtime", {}).get("processed_audio_duration_s", audio_s)
                    )
            if extra.get("cache_hits") and not extra.get("requests_total"):
                is_hit = True
            if stage.startswith("translation_") or stage == "editorial":
                audio_s = extra.get("processed_audio_duration_s", None if status == "failed" else audio_s)
            if status == "failed" and not stage.startswith("translation_"):
                audio_s = None
            _record(
                project,
                {
                    "stage": stage,
                    "duration_s": elapsed,
                    "processed_audio_s": audio_s,
                    "requested_audio_s": requested_audio_s,
                    "rtf": elapsed / audio_s if audio_s is not None and audio_s > 0 else None,
                    "cache_hit": bool(is_hit),
                    "status": status,
                    "error": error,
                    "model_load_s": model_load_s,
                    "ram_peak_mb": resources.ram_peak_mb,
                    "vram_peak_mb": resources.vram_peak_mb,
                    "resource_note": "RAM Python process tree (excludes separate Ollama server); VRAM device-wide sampled; unavailable values are null",
                    "llm_metrics": extra,
                },
            )
            atomic_json(
                project / "status" / f"{stage}.json",
                {
                    "stage": stage,
                    "status": status,
                    "error": error,
                    "duration_s": elapsed,
                    "cache_hit": bool(is_hit),
                },
            )


def _config(project: Path, config: Config | None) -> Config:
    return config or Config.model_validate(read_json(project / "config.json"))


def _summary_markdown(summary: Summary, transcript: Transcript) -> str:
    lookup = {s.segment_id: s for s in transcript.segments}
    lines = [f"# {summary.title_en}", "", "Automatic draft; review against the source dialogue.", ""]
    for point in summary.points:
        evidence = ", ".join(
            f"{sid} ({lookup[sid].start_s:.2f}–{lookup[sid].end_s:.2f}s)"
            for sid in point.evidence_segment_ids
        )
        lines.append(f"- {point.text_en} [{evidence}]")
    return "\n".join(lines) + "\n"


def process_video(
    input: Path,
    config: Config,
    output_root: Path = ROOT / "outputs",
    *,
    title: str = "",
    creator: str = "",
    creator_display_name: str | None = None,
    source_url: str | None = None,
    permission_note: str = "",
    permission_confirmed: bool = False,
    audio_track: int = 0,
    mode: TranslationMode | str | None = None,
    glossary: Path | None = None,
    resume: bool = True,
    translate: bool = True,
    render: bool = True,
    sample_start_s: float = 0,
    sample_end_s: float | None = None,
    progress: Callable | None = None,
    analyze: bool = True,
) -> Path:
    """Import and transcribe; with analyze=True also summarize and select clips.

    analyze=False (research runner with a frozen external clip list) stops after
    ASR: no summary, no selection and no LLM preflight run, and no clips are written.
    """
    from .asr import resolve_model_identity, run_asr
    from .highlights import select_highlights
    from .llm import OllamaClient
    from .summarize import summarize

    if not analyze and translate:
        raise ValueError("analyze=False prepares ASR only; translation needs selected clips")
    input = Path(input).resolve()
    if input.suffix.lower() not in {".mp4", ".mkv", ".mov", ".webm"}:
        raise ValueError("Gunakan file MP4, MKV, WebM, atau MOV lokal")
    if not permission_confirmed or not permission_note.strip():
        raise ValueError("Pernyataan izin dan catatan izin wajib diisi; ini bukan verifikasi hukum")
    # Checked before any probing, hashing or project folder is created.
    source_url = (source_url or "").strip() or None
    if source_url and not re.fullmatch(r"https?://\S+", source_url, flags=re.IGNORECASE):
        raise ValueError("source_url must be an http(s) URL without spaces")
    info = probe_media(input, audio_track)
    end = sample_end_s if sample_end_s is not None else info["duration_s"]
    if (
        not all(math.isfinite(x) for x in [sample_start_s, end])
        or sample_start_s < 0
        or end > info["duration_s"] + 0.01
        or end <= sample_start_s
    ):
        raise ValueError("Sampling interval di luar durasi video")
    source_hash = file_sha256(input)
    project_id = (
        "video_"
        + source_hash[:16]
        + "_"
        + stable_hash({"sample_start": sample_start_s, "sample_end": end, "audio_track": audio_track})[:8]
    )
    video_id = project_id
    project = Path(output_root).resolve() / project_id
    started = time.perf_counter()
    with project_lock(project):
        runtime_path = project / "runtime.jsonl"
        previous_runtime_count = (
            len(runtime_path.read_text(encoding="utf-8").splitlines()) if runtime_path.exists() else 0
        )
        if source_url is None and (project / "video.json").is_file():
            # Keep the original URL recorded by an earlier run of the same source, so a resume or
            # re-analysis without --source-url does not silently drop posting attribution.
            try:
                stored = read_json(project / "video.json")
            except (OSError, ValueError):
                stored = None
            if isinstance(stored, dict) and stored.get("source_sha256") == source_hash:
                kept = stored.get("source_url")
                source_url = (kept.strip() or None) if isinstance(kept, str) else None
        video = Video(
            video_id=video_id,
            source_sha256=source_hash,
            source_path=str(input),
            title=title or input.stem,
            creator=creator,
            source_url=source_url,
            duration_s=info["duration_s"],
            source_offset_s=info["source_offset_s"],
            permission_note=permission_note,
            permission_confirmed=True,
            audio_track=audio_track,
            width=info["width"],
            height=info["height"],
            frame_rate=info["frame_rate"],
        )
        atomic_json(project / "video.json", video)
        atomic_json(project / "media_probe.json", info)
        if not config.research and (project / "config.json").is_file():
            # Export settings saved from the dashboard belong to the project: a re-import keeps them
            # instead of re-rendering the YouTube variants at the profile defaults.
            try:
                saved = read_json(project / "config.json")
                if isinstance(saved, dict) and isinstance(saved.get("youtube"), dict):
                    config = config.model_copy(
                        update={"youtube": YouTubeExportConfig.model_validate(saved["youtube"])}
                    )
            except (OSError, ValueError):
                pass
        atomic_json(project / "config.json", config)
        atomic_json(project / "environment.json", environment_snapshot())
        atomic_json(
            project / "sampling.json",
            {"start_s": sample_start_s, "end_s": end, "duration_s": end - sample_start_s},
        )
        cache = StageCache(project / "stage_cache", progress=progress)
        audio = project / "audio_16k.wav"
        audio_key = stable_hash(
            {
                "source": source_hash,
                "track": audio_track,
                "origin": info["source_offset_s"],
                "start": sample_start_s,
                "end": end,
                "extract_version": 1,
            }
        )

        def audio_stage():
            extract_audio(input, audio, audio_track, info["source_offset_s"], sample_start_s, end)
            return {"path": str(audio), "sha256": file_sha256(audio)}

        audio_result = _timed(
            project,
            "audio",
            end - sample_start_s,
            lambda: cache.run("audio", audio_key, audio_stage, resume=resume),
            cache,
        )
        if not audio.is_file() or file_sha256(audio) != audio_result["sha256"]:
            audio_result = cache.run("audio", audio_key, audio_stage, resume=False)
        identity = resolve_model_identity(config.asr)
        asr_key = stable_hash(
            {
                "audio": audio_result["sha256"],
                "config": config.asr,
                "identity": identity,
                "engine": environment_snapshot()["dependencies"],
                "pipeline_version": 1,
            }
        )

        def asr_stage():
            return run_asr(
                audio, config.asr, project / "asr_work", end - sample_start_s, video_id, resume=resume
            )

        raw = _timed(
            project,
            "asr",
            end - sample_start_s,
            lambda: cache.run("asr", asr_key, asr_stage, resume=resume),
            cache,
        )
        transcript = Transcript.model_validate(raw)
        if sample_start_s:
            segments = [
                s.model_copy(
                    update={
                        "start_s": s.start_s + sample_start_s,
                        "end_s": s.end_s + sample_start_s,
                        "words": [
                            w.model_copy(
                                update={
                                    "start_s": w.start_s + sample_start_s,
                                    "end_s": w.end_s + sample_start_s,
                                }
                            )
                            for w in s.words
                        ],
                    }
                )
                for s in transcript.segments
            ]
            transcript = Transcript.model_validate(
                {
                    **transcript.model_dump(),
                    "segments": segments,
                    "duration_s": video.duration_s,
                    "metadata": {
                        **transcript.metadata,
                        "sample_start_s": sample_start_s,
                        "sample_end_s": end,
                    },
                }
            )
        else:
            transcript = Transcript.model_validate(
                {
                    **transcript.model_dump(),
                    "duration_s": video.duration_s,
                    "metadata": {**transcript.metadata, "sample_start_s": 0, "sample_end_s": end},
                }
            )
        atomic_json(project / "transcript.json", transcript)
        if not transcript.segments:
            raise ValueError("ASR tidak menghasilkan dialog; project disimpan untuk review")
        if analyze:
            client = OllamaClient(config.llm, project / "requests", research=config.research)
            try:
                model_info = client.preflight()
                atomic_json(project / "llm_model.json", model_info)
                llm_key = {
                    "transcript": stable_hash(transcript),
                    "llm": config.llm,
                    "model": model_info,
                    "prompt_version": config.prompt_version,
                }
                prompt_root = Path(__file__).parent / "prompts"
                summary_key = {
                    **llm_key,
                    "prompt_files": {"summarize.txt": file_sha256(prompt_root / "summarize.txt")},
                }
                highlight_key = {
                    **llm_key,
                    "prompt_files": {p.name: file_sha256(p) for p in prompt_root.glob("highlights*.txt")},
                    "selection_policy_version": "complete_arc_v6",
                    "highlight": config.highlight,
                }
                with client.stage("analysis"):
                    summary_raw = _timed(
                        project,
                        "summary",
                        end - sample_start_s,
                        lambda: cache.run(
                            "summary",
                            stable_hash(summary_key),
                            lambda: summarize(transcript, client, config),
                            resume,
                        ),
                        cache,
                        metrics=client.metrics_snapshot,
                    )
                    summary = Summary.model_validate(summary_raw)
                    atomic_json(project / "summary.json", summary)
                    (project / "summary.md").write_text(
                        _summary_markdown(summary, transcript), encoding="utf-8"
                    )
                    clips_raw = _timed(
                        project,
                        "highlights",
                        end - sample_start_s,
                        lambda: cache.run(
                            "highlights",
                            stable_hash(highlight_key),
                            lambda: select_highlights(transcript, client, config),
                            resume,
                        ),
                        cache,
                        metrics=client.metrics_snapshot,
                    )
                    clips = [Clip.model_validate(x) for x in clips_raw]
                    atomic_json(project / "clips.json", clips)
            finally:
                client.close()
            if not config.research and clips:
                _editorialize_project(
                    project, config, creator_display_name=creator_display_name, resume=resume
                )
        if translate:
            _translate_project(project, config, mode, glossary, resume=resume)
        if render and translate:
            _export_project(project, config, mode, resume=resume)
        stage_rows = [
            json.loads(line)
            for line in runtime_path.read_text(encoding="utf-8").splitlines()[previous_runtime_count:]
        ]
        full_resume = bool(stage_rows) and all(row["cache_hit"] for row in stage_rows)
        any_cached = any(
            row["cache_hit"]
            or row.get("llm_metrics", {}).get("cache_hits", 0)
            or (row["stage"] == "asr" and row["processed_audio_s"] != row["requested_audio_s"])
            for row in stage_rows
        )
        total_audio_s = 0 if full_resume else None if any_cached else end - sample_start_s
        total_elapsed_s = time.perf_counter() - started
        _record(
            project,
            {
                "stage": "total",
                "duration_s": total_elapsed_s,
                "requested_audio_s": end - sample_start_s,
                "processed_audio_s": total_audio_s,
                "rtf": total_elapsed_s / total_audio_s if total_audio_s else None,
                "cache_hit": full_resume,
                "run_cache_state": "full_resume"
                if full_resume
                else "partial_resume"
                if any_cached
                else "uncached",
                "resource_note": "Total RTF uses the sampled source duration only for an uncached pipeline; resumed runs have no combined audio denominator. Model capability probes may still run on resume.",
                "status": "completed",
            },
        )
        atomic_json(Path(output_root).resolve() / "last_project.json", {"project": str(project)})
    return project


def _target_ids(project: Path, transcript: Transcript, *, all_segments=False, use_edits=True) -> list[str]:
    if all_segments:
        return [s.segment_id for s in transcript.segments]
    clips = [Clip.model_validate(x) for x in read_json(project / "clips.json")]
    ids = {sid for clip in clips for sid in clip.segment_ids}
    if use_edits and (project / "review.json").exists():
        edits = read_json(project / "review.json").get("clips", {})
        for clip in clips:
            edit = edits.get(clip.clip_id, {})
            start, end = edit.get("start_s", clip.start_s), edit.get("end_s", clip.end_s)
            ids.update(s.segment_id for s in transcript.segments if s.start_s < end and s.end_s > start)
    return [s.segment_id for s in transcript.segments if s.segment_id in ids]


def _explicit_target_ids(transcript: Transcript, target_ids: list[str]) -> list[str]:
    """Caller-chosen targets (no selector, no clips), returned in transcript order."""
    requested = list(target_ids)
    if not requested:
        raise ValueError("Explicit target list is empty")
    duplicates = sorted(sid for sid, count in Counter(requested).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate explicit target IDs: {duplicates[:5]}")
    known = {s.segment_id for s in transcript.segments}
    unknown = [sid for sid in requested if sid not in known]
    if unknown:
        raise ValueError(f"Unknown target segment IDs: {unknown[:5]}")
    wanted = set(requested)
    return [s.segment_id for s in transcript.segments if s.segment_id in wanted]


def explicit_targets_dir(project: Path, target_ids: list[str]) -> Path:
    """Output folder of an explicit-target run (IDs in transcript order); never the clip files."""
    return Path(project) / "translations" / f"targets-{stable_hash(list(target_ids))[:12]}"


def _translate_project(
    project: Path,
    config: Config,
    mode,
    glossary: Path | None,
    *,
    resume=True,
    all_segments=False,
    target_ids: list[str] | None = None,
) -> TranslationSet:
    from .llm import OllamaClient
    from .translate import load_glossary, translate_segments

    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    entries = load_glossary(glossary) if glossary else []
    mode = TranslationMode(mode or ("context_glossary" if entries else "context"))
    if mode == TranslationMode.context_glossary and not entries:
        raise ValueError("context_glossary memerlukan CSV glossary yang valid")
    if target_ids is not None:
        if all_segments:
            raise ValueError("Explicit target IDs cannot be combined with all_segments")
        targets = _explicit_target_ids(transcript, target_ids)
    else:
        targets = _target_ids(project, transcript, all_segments=all_segments, use_edits=not config.research)
    if not targets:
        raise ValueError("Tidak ada target klip; periksa kandidat highlight")
    selected = {sid for sid in targets}
    audio_s = sum(s.end_s - s.start_s for s in transcript.segments if s.segment_id in selected)
    client = OllamaClient(config.llm, project / "requests", research=config.research)
    try:
        info = client.preflight()
        if config.research and (project / "llm_model.json").exists():
            frozen = read_json(project / "llm_model.json")
            if frozen.get("digest") != info.get("digest"):
                from .experiment import ExperimentIntegrityError

                raise ExperimentIntegrityError("Research model digest changed since highlight selection")

        def translation_stage():
            with client.stage(f"translation_{mode.value}"):
                return translate_segments(
                    transcript,
                    targets,
                    mode,
                    entries,
                    client,
                    config,
                    project / "translation_cache",
                    resume=resume,
                )

        result = _timed(
            project,
            f"translation_{mode.value}",
            audio_s,
            translation_stage,
            metrics=lambda: client.last_stage_metrics,
        )
        result = TranslationSet.model_validate(result)
        if {t.segment_id for t in result.translations} != selected:
            raise ValueError("Translation missing or invented target IDs")
        if target_ids is not None:
            # Benchmark outputs never replace the clip translations or translation_settings.json.
            folder = explicit_targets_dir(project, targets)
            atomic_json(folder / f"{mode.value}.json", result)
            record_path = folder / "targets.json"
            record = read_json(record_path) if record_path.exists() else {}
            record["segment_ids"] = targets
            record.setdefault("modes", {})[mode.value] = {
                "glossary_path": str(glossary.resolve()) if glossary else None,
                "glossary_hash": file_sha256(glossary) if glossary else None,
            }
            atomic_json(record_path, record)
            return result
        atomic_json(project / "translations" / f"{mode.value}.json", result)
        atomic_json(
            project / "translation_settings.json",
            {
                "mode": mode.value,
                "glossary_path": str(glossary.resolve()) if glossary else None,
                "glossary_hash": file_sha256(glossary) if glossary else None,
            },
        )
        if all_segments:
            from .subtitles import build_subtitles, write_subtitles

            first, last = transcript.segments[0], transcript.segments[-1]
            full = Clip(
                clip_id="full_video",
                title_en="Full video subtitles",
                start_segment_id=first.segment_id,
                end_segment_id=last.segment_id,
                evidence_segment_ids=[first.segment_id],
                category="explanation",
                selection_reason="Explicit full-video subtitle request",
                rubric_score=0,
                start_s=0,
                end_s=transcript.duration_s,
                segment_ids=targets,
            )
            bundle = build_subtitles(transcript, full, result, config.subtitle)
            write_subtitles(bundle, project / "full_video" / mode.value, config.subtitle)
            atomic_json(project / "full_video" / mode.value / "quality_report.json", bundle.quality_report)
        return result
    finally:
        client.close()


def translate_project(
    project: Path,
    config: Config | None = None,
    mode=None,
    glossary: Path | None = None,
    *,
    resume=True,
    all_segments=False,
    target_ids: list[str] | None = None,
) -> TranslationSet:
    """Translate the clip targets, all segments, or an explicit list of segment IDs.

    Explicit target IDs bypass the clips entirely and are written to
    translations/targets-<hash>/<mode>.json; clip translations are left untouched.
    """
    project = Path(project).resolve()
    with project_lock(project):
        return _translate_project(
            project,
            _config(project, config),
            mode,
            glossary,
            resume=resume,
            all_segments=all_segments,
            target_ids=target_ids,
        )


def _editorialize_project(
    project: Path, config: Config, *, creator_display_name: str | None = None, resume: bool = True
) -> list:
    from .editorial import generate_editorial
    from .export import _edited_clip
    from .llm import OllamaClient

    video = Video.model_validate(read_json(project / "video.json"))
    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    clips = [Clip.model_validate(item) for item in read_json(project / "clips.json")]
    review = read_json(project / "review.json") if (project / "review.json").exists() else {}
    ja_edits = review.get("transcript", {})
    if ja_edits:
        transcript = transcript.model_copy(
            update={
                "segments": [
                    s.model_copy(update={"text_ja": ja_edits.get(s.segment_id, s.text_ja)})
                    for s in transcript.segments
                ]
            }
        )
    effective_clips = []
    for clip in clips:
        edited = _edited_clip(clip, transcript, review.get("clips", {}).get(clip.clip_id, {}))
        if not {clip.setup_segment_id, clip.payoff_segment_id} <= set(edited.segment_ids):
            edited = edited.model_copy(
                update={
                    "essence_en": "",
                    "setup_segment_id": "",
                    "payoff_segment_id": "",
                    "completeness_note": "",
                }
            )
        effective_clips.append(edited)
    settings_path = project / "editorial_settings.json"
    settings = read_json(settings_path) if settings_path.exists() else {}
    display_name = (
        creator_display_name.strip()
        if creator_display_name is not None
        else settings.get("creator_display_name", video.creator)
    )
    client = OllamaClient(config.llm, project / "requests", research=config.research)
    try:
        client.preflight()
        records = _timed(
            project,
            "editorial",
            sum(c.end_s - c.start_s for c in effective_clips),
            lambda: generate_editorial(
                transcript,
                effective_clips,
                video.creator,
                client,
                config,
                project / "editorial_cache",
                resume=resume,
                creator_display_name=display_name,
            ),
            metrics=lambda: client.last_stage_metrics,
        )
        atomic_json(project / "editorial.json", records)
        atomic_json(settings_path, {"creator_display_name": display_name, "language": "id", "draft": True})
        lines = []
        for record in records:
            lines.extend([f"## {record.title_id}", "", record.essence_id, "", record.caption_id, ""])
        (project / "editorial.md").write_text("\n".join(lines), encoding="utf-8")
        return records
    finally:
        client.close()


def editorialize_project(
    project: Path, *, creator_display_name: str | None = None, resume: bool = True
) -> list:
    project = Path(project).resolve()
    with project_lock(project):
        return _editorialize_project(
            project, _config(project, None), creator_display_name=creator_display_name, resume=resume
        )


def save_editorial_review(
    project: Path,
    clip_id: str,
    title_id: str,
    caption_id: str,
    essence_id: str,
    *,
    evidence_segment_ids: list[str] | None = None,
    review_origin: str = "user",
) -> None:
    project = Path(project).resolve()
    values = {
        "title_id": title_id.strip(),
        "caption_id": caption_id.strip(),
        "essence_id": essence_id.strip(),
    }
    if any(not text for text in values.values()):
        raise ValueError("Judul, caption, dan inti cerita harus terisi")
    if any(
        len(values[field]) > limit
        for field, limit in (("title_id", 180), ("caption_id", 1000), ("essence_id", 600))
    ):
        raise ValueError("Teks editorial terlalu panjang")
    if review_origin not in {"user", "assistant_review"}:
        raise ValueError("Unknown editorial review origin")
    with project_lock(project):
        clip_data = next(
            (item for item in read_json(project / "clips.json") if item["clip_id"] == clip_id), None
        )
        if clip_data is None:
            raise ValueError("Unknown clip ID")
        review_path = project / "review.json"
        review = read_json(review_path) if review_path.exists() else {"clips": {}, "transcript": {}}
        records = read_json(project / "editorial.json") if (project / "editorial.json").exists() else []
        original = next((r for r in records if r["clip_id"] == clip_id), None)
        if original is None:
            raise ValueError("Generate judul/caption otomatis sebelum menyimpan koreksi")
        previous = review.get("editorial_edits", {}).get(clip_id, {})
        if evidence_segment_ids is None and "evidence_segment_ids" in previous:
            values["evidence_segment_ids"] = list(previous["evidence_segment_ids"])
        if evidence_segment_ids is not None:
            from .export import _edited_clip

            transcript = Transcript.model_validate(read_json(project / "transcript.json"))
            effective_clip = _edited_clip(
                Clip.model_validate(clip_data), transcript, review.get("clips", {}).get(clip_id, {})
            )
            if (
                not 1 <= len(evidence_segment_ids) <= 3
                or len(set(evidence_segment_ids)) != len(evidence_segment_ids)
                or not set(evidence_segment_ids) <= set(effective_clip.segment_ids)
            ):
                raise ValueError("Editorial evidence must contain 1–3 unique IDs inside the clip")
            values["evidence_segment_ids"] = list(evidence_segment_ids)
        updated = {
            **values,
            "review_origin": review_origin,
            "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
            "automatic_editorial_hash": stable_hash(original),
        }
        history = list(previous.get("previous_reviews", []))
        if previous and any(previous.get(k) != v for k, v in updated.items() if k != "reviewed_at_utc"):
            history.append({k: v for k, v in previous.items() if k != "previous_reviews"})
        if history:
            updated["previous_reviews"] = history
        review.setdefault("editorial_edits", {})[clip_id] = updated
        atomic_json(review_path, review)


def _export_project(project: Path, config: Config, mode=None, *, resume=True, use_edits=True) -> list[dict]:
    from .export import export_clip

    settings = read_json(project / "translation_settings.json")
    mode = TranslationMode(mode or settings["mode"])
    video = Video.model_validate(read_json(project / "video.json"))
    if file_sha256(video.source_path) != video.source_sha256:
        raise ValueError("Source changed since import; re-import before export")
    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    raw_transcript = transcript
    translations = TranslationSet.model_validate(read_json(project / "translations" / f"{mode.value}.json"))
    if translations.mode != mode:
        raise ValueError("Translation artifact mode does not match requested export mode")
    clips = [Clip.model_validate(x) for x in read_json(project / "clips.json")]
    editorial_records = (
        {item["clip_id"]: item for item in read_json(project / "editorial.json")}
        if (project / "editorial.json").exists()
        else {}
    )
    review = (
        read_json(project / "review.json")
        if use_edits and not config.research and (project / "review.json").exists()
        else {}
    )
    ja_edits = review.get("transcript", {})
    if ja_edits:
        transcript = Transcript.model_validate(
            {
                **transcript.model_dump(),
                "segments": [
                    s.model_copy(update={"text_ja": ja_edits.get(s.segment_id, s.text_ja)})
                    for s in transcript.segments
                ],
            }
        )
    result = []
    for clip in clips:
        saved_edits = review.get("clips", {}).get(clip.clip_id)
        edits = (
            {k: v for k, v in saved_edits.items() if k in {"start_s", "end_s", "translations"}}
            if saved_edits
            else None
        )
        mode_edits = review.get("translation_edits", {}).get(mode.value, {}).get(clip.clip_id)
        if mode_edits is not None:
            edits = {**(edits or {}), "translations": mode_edits}
        editorial = None
        original_editorial = editorial_records.get(clip.clip_id)
        if original_editorial and not config.research:
            from .export import _edited_clip

            effective_clip = _edited_clip(clip, transcript, edits or {})
            human_editorial = review.get("editorial_edits", {}).get(clip.clip_id, {})
            editorial = {
                **original_editorial,
                **{
                    field: human_editorial[field]
                    for field in ("title_id", "caption_id", "essence_id", "evidence_segment_ids")
                    if field in human_editorial
                },
                "automatic_editorial": original_editorial,
                "human_edits": human_editorial,
                "stale_warnings": [],
            }
            if (
                "needs_review" in clip.review_flags
                or clip.selection_mode == "assistant_curated_from_asr"
                or human_editorial.get("review_origin") == "assistant_review"
            ):
                editorial["needs_review"] = True
            if (
                original_editorial["source_segment_ids"] != effective_clip.segment_ids
                or abs(original_editorial["source_start_s"] - effective_clip.start_s) > 0.001
                or abs(original_editorial["source_end_s"] - effective_clip.end_s) > 0.001
            ):
                editorial["stale_warnings"].append("clip_bounds_changed_since_editorial_generation")
            source_ids = set(original_editorial["source_segment_ids"])
            source_text_digest = stable_hash(
                [
                    {"segment_id": s.segment_id, "text_ja": s.text_ja}
                    for s in transcript.segments
                    if s.segment_id in source_ids
                ]
            )
            previous_digest = original_editorial.get("source_text_digest") or stable_hash(
                [
                    {"segment_id": s.segment_id, "text_ja": s.text_ja}
                    for s in raw_transcript.segments
                    if s.segment_id in source_ids
                ]
            )
            if source_text_digest != previous_digest:
                editorial["stale_warnings"].append("source_dialogue_corrected_since_editorial_generation")
            if human_editorial and human_editorial.get("automatic_editorial_hash") != stable_hash(
                original_editorial
            ):
                editorial["stale_warnings"].append("human_review_based_on_previous_draft")
            if editorial["stale_warnings"]:
                editorial["needs_review"] = True
        destination = (
            project / ("exports_reviewed" if edits or ja_edits else "exports") / mode.value / clip.clip_id
        )
        metadata = _timed(
            project,
            f"render_{mode.value}",
            clip.end_s - clip.start_s,
            lambda: export_clip(
                video,
                clip,
                transcript,
                translations,
                destination,
                config,
                edits=edits,
                resume=resume,
                editorial=editorial,
            ),
        )
        result.append(metadata)
    return result


def export_project(
    project: Path, config: Config | None = None, mode=None, *, resume=True, use_edits=True
) -> list[dict]:
    project = Path(project).resolve()
    with project_lock(project):
        return _export_project(project, _config(project, config), mode, resume=resume, use_edits=use_edits)


def save_review(
    project: Path,
    clip_id: str,
    start_segment_id: str,
    end_segment_id: str,
    translations: dict[str, str],
    transcript_edits: dict[str, str] | None = None,
    *,
    mode: str | None = None,
):
    project = Path(project).resolve()
    with project_lock(project):
        transcript = Transcript.model_validate(read_json(project / "transcript.json"))
        lookup = {s.segment_id: i for i, s in enumerate(transcript.segments)}
        clips = [Clip.model_validate(x) for x in read_json(project / "clips.json")]
        if clip_id not in {x.clip_id for x in clips}:
            raise ValueError("Unknown clip ID")
        if (
            start_segment_id not in lookup
            or end_segment_id not in lookup
            or lookup[start_segment_id] > lookup[end_segment_id]
        ):
            raise ValueError("Invalid chronological segment boundaries")
        if any(sid not in lookup or not text.strip() for sid, text in translations.items()):
            raise ValueError("Unknown target or empty review text")
        if any(sid not in lookup or not text.strip() for sid, text in (transcript_edits or {}).items()):
            raise ValueError("Unknown transcript target or empty text")
        review = (
            read_json(project / "review.json")
            if (project / "review.json").exists()
            else {"clips": {}, "transcript": {}}
        )
        review["clips"][clip_id] = {
            "start_s": transcript.segments[lookup[start_segment_id]].start_s,
            "end_s": transcript.segments[lookup[end_segment_id]].end_s,
            "translations": {} if mode else translations,
            "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if mode:
            mode = TranslationMode(mode).value
            review.setdefault("translation_edits", {}).setdefault(mode, {})[clip_id] = translations
        review["transcript"].update(transcript_edits or {})
        atomic_json(project / "review.json", review)


def preview_clip(
    project: Path, clip_id: str, start_s: float | None = None, end_s: float | None = None
) -> Path:
    """Create a bounded preview so Streamlit never reads the multi-GB source into memory."""
    from .media import render_clip

    project = Path(project).resolve()
    with project_lock(project):
        video = Video.model_validate(read_json(project / "video.json"))
        clip = next(
            (Clip.model_validate(x) for x in read_json(project / "clips.json") if x["clip_id"] == clip_id),
            None,
        )
        if clip is None:
            raise ValueError("Unknown clip ID")
        start, end = (
            start_s if start_s is not None else clip.start_s,
            end_s if end_s is not None else clip.end_s,
        )
        if (
            not all(math.isfinite(x) for x in [start, end])
            or start < 0
            or end > video.duration_s
            or end <= start
        ):
            raise ValueError("Invalid preview bounds")
        if end - start > 120:
            raise ValueError("Preview dibatasi 120 detik; pilih batas klip lebih pendek untuk review")
        if file_sha256(video.source_path) != video.source_sha256:
            raise ValueError("Source changed since import")
        key = stable_hash(
            {
                "source": video.source_sha256,
                "start": start,
                "end": end,
                "audio_track": video.audio_track,
                "renderer": 2,
            }
        )
        output = project / "previews" / f"{key[:20]}.mp4"
        cache = StageCache(project / "preview_cache")

        def render():
            render_clip(
                Path(video.source_path),
                output,
                start,
                end,
                audio_track=video.audio_track,
                source_offset_s=video.source_offset_s,
                preview=True,
            )
            return {"path": str(output), "sha256": file_sha256(output)}

        cached = cache.run("preview", key, render, resume=True)
        if not output.is_file() or file_sha256(output) != cached["sha256"]:
            cache.run("preview", key, render, resume=False)
        return output

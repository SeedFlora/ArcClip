"""Real faster-whisper subprocess adapter with offline, resumable WAV chunks.

Each cache miss loads a model in an isolated worker that exits before any LLM
stage. Chunk load and inference costs are recorded separately. VAD's restored
timestamps are offset into the normalized source timeline; silence is not removed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

from .cache import StageCache, atomic_json, file_sha256, read_json, stable_hash
from .config import ASRConfig
from .schemas import Segment, Transcript, Word


class ASRError(RuntimeError):
    """ASR failed with an explicit device/model and retained diagnostics."""


def resolve_model_identity(config: ASRConfig) -> dict:
    model_path = Path(config.model)
    if not model_path.is_dir():
        try:
            from faster_whisper.utils import download_model

            model_path = Path(
                download_model(
                    config.model, cache_dir=config.download_root, local_files_only=config.local_files_only
                )
            )
        except Exception as exc:
            mode = "offline cache" if config.local_files_only else "explicit model download"
            raise ASRError(
                f"ASR model {config.model} is unavailable in {mode}: {exc}. Prepare weights once online, then keep local_files_only=true."
            ) from exc
    # Require a local tokenizer to avoid the library's from_pretrained fallback.
    for name in ("model.bin", "config.json", "tokenizer.json"):
        if not (model_path / name).is_file():
            raise ASRError(f"Incomplete local ASR model: missing {name} in {model_path}")
    files = {
        str(p.relative_to(model_path)).replace("\\", "/"): file_sha256(p)
        for p in sorted(model_path.rglob("*"))
        if p.is_file() and not p.name.endswith(".lock") and ".cache" not in p.relative_to(model_path).parts
    }
    return {
        "model": config.model,
        "path": str(model_path.resolve()),
        "digest": stable_hash(files),
        "files": files,
        "snapshot_revision": model_path.name if model_path.parent.name == "snapshots" else None,
    }


def chunk_wav(audio: Path, output_dir: Path, chunk_seconds: int) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = []
    with wave.open(str(audio), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getframerate() != 16000
            or source.getsampwidth() != 2
            or source.getcomptype() != "NONE"
        ):
            raise ASRError(
                "ASR input must be uncompressed mono 16 kHz PCM16 WAV; extract audio through the media adapter first"
            )
        params = source.getparams()
        total_frames = source.getnframes()
        chunk_frames = chunk_seconds * params.framerate
        for index, first in enumerate(range(0, total_frames, chunk_frames)):
            frames = min(chunk_frames, total_frames - first)
            target = output_dir / f"chunk-{index:05d}.wav"
            valid = False
            if target.exists():
                try:
                    with wave.open(str(target), "rb") as existing:
                        valid = (
                            existing.getnframes() == frames
                            and existing.getframerate() == 16000
                            and existing.getnchannels() == 1
                            and existing.getsampwidth() == 2
                        )
                except (wave.Error, EOFError):
                    valid = False
            if not valid:
                source.setpos(first)
                data = source.readframes(frames)
                temporary = target.with_suffix(".tmp.wav")
                with wave.open(str(temporary), "wb") as chunk:
                    chunk.setparams(params._replace(nframes=frames))
                    chunk.writeframes(data)
                temporary.replace(target)
            result.append(
                {
                    "index": index,
                    "path": str(target.resolve()),
                    "start_s": first / 16000,
                    "duration_s": frames / 16000,
                    "sha256": file_sha256(target),
                }
            )
    if not result:
        raise ASRError("ASR audio contains no samples")
    return result


def _finite(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def normalize_segments(
    raw: list[dict],
    offset_s: float,
    chunk_duration_s: float,
    source_duration_s: float,
    video_id: str,
    first_index: int = 0,
) -> list[Segment]:
    result: list[Segment] = []
    previous_text = None
    for index, item in enumerate(raw):
        flags = []
        start, end = _finite(item.get("start")), _finite(item.get("end"))
        if (
            start is None
            or end is None
            or start < -0.05
            or end > chunk_duration_s + 0.05
            or end <= start
            or start >= chunk_duration_s
        ):
            raise ASRError(
                f"Invalid ASR timestamp at chunk segment {index}; raw output retained and needs_review"
            )
        actual_start = max(0.0, start) + offset_s
        actual_end = min(chunk_duration_s, end) + offset_s
        actual_end = min(source_duration_s, actual_end)
        if actual_end <= actual_start:
            raise ASRError(f"ASR segment {index} has no valid source duration; needs_review")
        if start < 0 or end > chunk_duration_s or actual_end < end + offset_s:
            flags.append("timestamp_clamped_within_50ms")
        if index and actual_start < result[-1].start_s:
            raise ASRError("ASR emitted nonchronological timestamps; raw output retained and needs_review")
        text = str(item.get("text", ""))
        stripped = text.strip()
        if not stripped:
            flags.append("empty_text")
        if stripped and (stripped == previous_text or re.search(r"(.{2,20})\1\1", stripped)):
            flags.append("suspicious_repetition")
        no_speech = _finite(item.get("no_speech_prob"))
        if no_speech is not None and not 0 <= no_speech <= 1:
            flags.append("invalid_no_speech_indicator")
            no_speech = None
        if no_speech is not None and no_speech >= 0.6:
            flags.append("high_no_speech_indicator")
        logprob = _finite(item.get("avg_logprob"))
        if logprob is not None and logprob < -1:
            flags.append("low_avg_logprob_indicator")
        if item.get("compression_ratio", 0) and item["compression_ratio"] > 2.4:
            flags.append("high_compression_ratio")
        if (offset_s > 0 and start < 0.25) or (
            offset_s + chunk_duration_s < source_duration_s - 0.05 and end > chunk_duration_s - 0.25
        ):
            flags.append("chunk_boundary_review")
        words: list[Word] = []
        for raw_word in item.get("words") or []:
            word_start, word_end = _finite(raw_word.get("start")), _finite(raw_word.get("end"))
            probability = _finite(raw_word.get("probability"))
            if probability is not None and not 0 <= probability <= 1:
                probability = None
                flags.append("invalid_word_probability")
            if (
                word_start is None
                or word_end is None
                or word_end < word_start
                or word_start + offset_s < actual_start - 0.05
                or word_end + offset_s > actual_end + 0.05
            ):
                flags.append("invalid_word_timestamp_raw_retained")
                continue
            ws, we = max(actual_start, word_start + offset_s), min(actual_end, word_end + offset_s)
            if we < ws:
                flags.append("invalid_word_timestamp_raw_retained")
                continue
            if ws != word_start + offset_s or we != word_end + offset_s:
                flags.append("word_timestamp_clamped_within_50ms")
            words.append(
                Word(text=str(raw_word.get("word", "")), start_s=ws, end_s=we, probability=probability)
            )
        result.append(
            Segment(
                segment_id=f"{video_id}:s{first_index + index + 1:07d}",
                start_s=actual_start,
                end_s=actual_end,
                text_ja=text,
                avg_logprob=logprob,
                no_speech_prob=no_speech,
                words=words,
                review_flags=sorted(set(flags)),
            )
        )
        previous_text = stripped
    return result


def _worker(request_path: Path, result_path: Path) -> None:
    # This process alone constructs WhisperModel. Exit releases CTranslate2/CUDA
    # resources regardless of Python garbage collection or Torch cache behavior.
    from .runtime import register_windows_dlls

    runtime_dirs = register_windows_dlls()
    from faster_whisper import WhisperModel

    job = read_json(request_path)
    config = ASRConfig.model_validate(job["config"])
    started = time.perf_counter()
    model = WhisperModel(
        job["model_path"], device=config.device, compute_type=config.compute_type, local_files_only=True
    )
    if str(model.model.device) != config.device:
        raise ASRError(
            f"Requested ASR device {config.device} resolved to {model.model.device}; no automatic device fallback is allowed"
        )
    actual_type = str(model.model.compute_type)
    compatible = {config.compute_type}
    if config.compute_type == "int8" and config.device == "cpu":
        compatible.add("int8_float32")
    if config.compute_type != "default" and actual_type not in compatible:
        raise ASRError(
            f"Requested ASR compute_type {config.compute_type} resolved to {actual_type}; select an explicit compatible profile"
        )
    loaded = time.perf_counter() - started
    started = time.perf_counter()
    iterator, info = model.transcribe(
        job["audio_path"],
        language=config.language,
        task=config.task,
        beam_size=config.beam_size,
        vad_filter=config.vad_filter,
        word_timestamps=config.word_timestamps,
    )
    raw = []
    for segment in iterator:  # faster-whisper inference is lazy until consumed.
        raw.append(
            {
                "start": _finite(segment.start),
                "end": _finite(segment.end),
                "text": segment.text,
                "avg_logprob": _finite(segment.avg_logprob),
                "no_speech_prob": _finite(segment.no_speech_prob),
                "compression_ratio": _finite(segment.compression_ratio),
                "words": [
                    {
                        "word": w.word,
                        "start": _finite(w.start),
                        "end": _finite(w.end),
                        "probability": _finite(w.probability),
                    }
                    for w in segment.words or []
                ],
            }
        )
    atomic_json(
        result_path,
        {
            "segments": raw,
            "language": info.language,
            "model_load_s": loaded,
            "inference_s": time.perf_counter() - started,
            "audio_duration_s": info.duration,
            "duration_after_vad_s": info.duration_after_vad,
            "actual_device": str(model.model.device),
            "actual_compute_type": str(model.model.compute_type),
            "windows_runtime_directories": runtime_dirs,
        },
    )


def run_asr(
    audio: Path, config: ASRConfig, output_dir: Path, duration_s: float, video_id: str, resume: bool = True
) -> Transcript:
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Source duration must be finite and positive")
    if config.language != "ja" or config.task != "transcribe":
        raise ASRError("This pipeline requires Japanese transcribe ASR, not Whisper's translate task")
    if config.device not in {"cpu", "cuda"}:
        raise ASRError("Select cpu or cuda explicitly; automatic backend changes are not allowed")
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = resolve_model_identity(config)
    atomic_json(output_dir / "model_manifest.json", identity)
    audio_hash = file_sha256(audio)
    chunks = chunk_wav(Path(audio), output_dir / "audio_chunks" / audio_hash, config.chunk_seconds)
    audio_duration = sum(c["duration_s"] for c in chunks)
    if abs(audio_duration - duration_s) > 0.1:
        raise ASRError(
            f"ASR audio duration {audio_duration:.3f}s differs from normalized source {duration_s:.3f}s; verify media timeline"
        )
    cache = StageCache(output_dir / "cache")
    segments: list[Segment] = []
    records = []
    for chunk in chunks:
        key = stable_hash(
            {
                "audio_sha256": audio_hash,
                "chunk": chunk,
                "config": config.model_dump(mode="json"),
                "model_digest": identity["digest"],
                "faster_whisper_version": importlib.metadata.version("faster-whisper"),
                "normalization": "v1",
            }
        )
        job_dir = output_dir / "worker_jobs" / key
        job_dir.mkdir(parents=True, exist_ok=True)

        def invoke(data=chunk, folder=job_dir):
            request_path, result_path = folder / "request.json", folder / "raw.json"
            atomic_json(
                request_path,
                {
                    "config": config.model_dump(mode="json"),
                    "model_path": identity["path"],
                    "audio_path": data["path"],
                },
            )
            try:
                completed = subprocess.run(
                    [sys.executable, "-m", "vtubeclip.asr", "--worker", str(request_path), str(result_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=config.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                atomic_json(
                    folder / "failure.json",
                    {"status": "failed", "error": "ASR worker timeout", "timeout_s": config.timeout_s},
                )
                raise ASRError(f"ASR worker exceeded timeout of {config.timeout_s}s") from exc
            (folder / "stdout.log").write_text(completed.stdout, encoding="utf-8")
            (folder / "stderr.log").write_text(completed.stderr, encoding="utf-8")
            attempt_stamp = time.time_ns()
            (folder / f"stdout-{attempt_stamp}.log").write_text(completed.stdout, encoding="utf-8")
            (folder / f"stderr-{attempt_stamp}.log").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0 or not result_path.exists():
                detail = (
                    completed.stderr.strip().splitlines()[-1]
                    if completed.stderr.strip()
                    else "No worker output"
                )
                raise ASRError(
                    f"ASR worker failed with exit {completed.returncode}: {detail}. Inspect {folder / f'stderr-{attempt_stamp}.log'}. No model/backend fallback was applied."
                )
            value = read_json(result_path)
            # Validate before caching; invalid raw times must not become a hit.
            normalize_segments(value["segments"], data["start_s"], data["duration_s"], duration_s, video_id)
            if value["language"] != "ja":
                raise ASRError("ASR returned a non-Japanese language; select a multilingual model")
            return value

        value = cache.run(f"chunk-{chunk['index']:05d}", key, invoke, resume=resume)
        hit = cache.last_cache_hit
        normalized = normalize_segments(
            value["segments"], chunk["start_s"], chunk["duration_s"], duration_s, video_id, len(segments)
        )
        if (
            segments
            and normalized
            and normalized[0].text_ja.strip()
            and normalized[0].text_ja.strip() == segments[-1].text_ja.strip()
        ):
            normalized[0].review_flags = sorted(set(normalized[0].review_flags + ["suspicious_repetition"]))
        segments.extend(normalized)
        records.append(
            {
                **chunk,
                "cache_hit": hit,
                "model_load_s": 0 if hit else value["model_load_s"],
                "inference_s": 0 if hit else value["inference_s"],
                "actual_device": value["actual_device"],
                "actual_compute_type": value["actual_compute_type"],
            }
        )
    transcript = Transcript(
        video_id=video_id,
        duration_s=duration_s,
        segments=segments,
        model=config.model,
        model_digest=identity["digest"],
        metadata={
            "config": config.model_dump(mode="json"),
            "faster_whisper_version": importlib.metadata.version("faster-whisper"),
            "model_snapshot_revision": identity["snapshot_revision"],
            "audio_sha256": audio_hash,
            "chunks": records,
            "cache_hit": all(c["cache_hit"] for c in records),
            "total_audio_duration_s": audio_duration,
            "processed_audio_duration_s": sum(c["duration_s"] for c in records if not c["cache_hit"]),
            "wall_duration_s": time.perf_counter() - started,
            "time_basis": "normalized_source_seconds",
            "asr_indicators": "uncalibrated heuristics; not probabilities of transcript accuracy",
        },
    )
    atomic_json(output_dir / "transcript.raw.json", transcript)
    return transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal isolated ASR worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    _worker(args.request, args.result)


if __name__ == "__main__":
    main()

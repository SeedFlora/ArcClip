"""Validated, resumable clip exports. Human edits never replace automatic text."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

from .cache import StageCache, atomic_json, file_sha256, project_lock, stable_hash
from .config import Config, SubtitleConfig
from .media import burn_subtitles, render_clip, render_youtube_variant, verify_media
from .schemas import Clip, Transcript, TranslationSet, Video
from .subtitles import FORMATTER_VERSION, build_subtitles, write_creator_ass, write_subtitles

EXPORT_VERSION = "local_export_v1"
CORE_OUTPUTS = {
    "clip.mp4",
    "clip_subbed.mp4",
    "subtitles.en.srt",
    "subtitles.en.ass",
    "subtitles.ja.srt",
    "quality_report.json",
    "translations.automatic.json",
    "translations.edited.json",
    "edits.json",
}
POSTING_OUTPUTS = {"title.txt", "caption.txt", "editorial.json", "posting.md"}
YOUTUBE_VERSION = "youtube_fit_creator_v1"
YOUTUBE_PRESETS = {"landscape": (1920, 1080, "16:9"), "shorts": (1080, 1920, "9:16")}
YOUTUBE_OUTPUTS = {
    filename
    for name in YOUTUBE_PRESETS
    for filename in (
        f"youtube_{name}.mp4",
        f"subtitles.youtube_{name}.ass",
        f"quality_report.youtube_{name}.json",
    )
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_text_if_changed(path: Path, content: str) -> None:
    """Repair a sidecar without changing unchanged artifacts' modification time."""
    data = content.encode("utf-8")
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".atomic-posting-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _json_text(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _validate_editorial(value: dict, clip: Clip) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Editorial posting must be a dictionary")
    for field in ("title_id", "caption_id", "essence_id"):
        text = value.get(field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Editorial {field} must contain nonempty text")
    evidence = value.get("evidence_segment_ids")
    if (
        not isinstance(evidence, list)
        or not evidence
        or any(not isinstance(sid, str) or not sid for sid in evidence)
        or len(evidence) != len(set(evidence))
    ):
        raise ValueError("Editorial evidence must contain unique, nonempty segment IDs")
    if not isinstance(value.get("needs_review"), bool):
        raise ValueError("Editorial needs_review must be explicit true or false")
    warnings = value.get("stale_warnings", [])
    if not isinstance(warnings, list) or any(
        not isinstance(note, str) or not note.strip() for note in warnings
    ):
        raise ValueError("Editorial stale_warnings must contain nonempty strings")
    if not set(evidence) <= set(clip.segment_ids) and not (value["needs_review"] and warnings):
        raise ValueError(
            "Editorial evidence lies outside the exported clip; explicitly mark stale for review"
        )
    if value.get("clip_id", clip.clip_id) != clip.clip_id:
        raise ValueError("Editorial clip ID differs from the exported clip")
    # Copy nested provenance and fail explicitly on invalid JSON, including NaN.
    return json.loads(_json_text(value))


def _source_attribution(video: Video | None) -> tuple[list[str], list[str]]:
    """Original-source lines that open the posting description, with review reasons.

    Clip guidelines of rights holders (e.g. COVER Corp., revision of 31 Aug 2026)
    ask clips to put the original video's URL and title at the start of the
    description. The title is taken from the source file name and must be checked
    against the original; a missing URL holds the posting draft for review.
    Attribution is not permission to use or share the material.
    """
    if video is None:
        return [], []
    url = (video.source_url or "").strip()
    lines = [
        f"Sumber asli: {Path(video.source_path).stem} (judul dari nama file sumber; cocokkan sebelum posting)",
        f"URL video asli: {url}"
        if url
        else "URL video asli: BELUM TERCATAT — wajib ditambahkan sebelum posting.",
        "",
    ]
    return lines, ([] if url else ["source_url_missing"])


def _caption_text(editorial: dict, video: Video | None = None) -> str:
    """Caption sidecar: a platform description, so it opens with the source title and URL too."""
    source_lines, _ = _source_attribution(video)
    return "\n".join([*source_lines, editorial["caption_id"].strip()]) + "\n"


def _posting_text(editorial: dict, clip: Clip, video: Video | None = None) -> str:
    source_lines, reasons = _source_attribution(video)
    hold = bool(editorial["needs_review"] or reasons)  # a missing source URL also holds the draft
    lines = [
        "# Judul",
        "",
        editorial["title_id"].strip(),
        "",
        # The description starts with the original title and URL when the source is known.
        "## Deskripsi" if source_lines else "## Caption",
        "",
        *source_lines,
        editorial["caption_id"].strip(),
        "",
        "## Inti klip",
        "",
        editorial["essence_id"].strip(),
        "",
        "## Review",
        "",
        "Status: draft, perlu review manusia." if hold else "Status: draft.",
        f"Rentang sumber: {clip.start_s:.3f}–{clip.end_s:.3f} detik.",
        "Evidence: " + ", ".join(editorial["evidence_segment_ids"]),
    ]
    if editorial.get("review_note"):
        lines.extend(["", str(editorial["review_note"])])
    if editorial.get("stale_warnings"):
        lines.extend(["", *[f"- {note}" for note in editorial["stale_warnings"]]])
    if source_lines:
        lines.extend(["", "Ketentuan konten pihak ketiga (musik, gim, kolaborasi) belum diperiksa otomatis."])
    return "\n".join(lines) + "\n"


def _write_posting(
    metadata: dict,
    output_dir: Path,
    clip: Clip,
    editorial: dict | None,
    *,
    fresh_core: bool = False,
    video: Video | None = None,
) -> dict:
    """Reconcile core-cache metadata with current posting; never render media."""
    metadata_path = output_dir / "metadata.json"
    existing = _read(metadata_path) if _valid_artifacts(metadata_path, metadata["export_key"]) else {}
    result = {**existing, **metadata}
    result["output_sha256"] = {**existing.get("output_sha256", {}), **metadata["output_sha256"]}
    if editorial is None:
        editorial = existing.get("editorial")
    result["cache_hit"] = False
    if editorial is not None:
        editorial = _validate_editorial(editorial, clip)
        content = {
            "title.txt": editorial["title_id"].strip() + "\n",
            "caption.txt": _caption_text(editorial, video),
            "editorial.json": _json_text(editorial),
            "posting.md": _posting_text(editorial, clip, video),
        }
        for filename, text in content.items():
            _atomic_text_if_changed(output_dir / filename, text)
        result["editorial"] = editorial
        if video is not None:
            # A cache hit keeps the first render's record; the posting text follows the current video
            # record (e.g. a URL added later), so the metadata must show that record too.
            result["video"] = video.model_dump(mode="json")
        reasons = _source_attribution(video)[1]
        result["posting_review_reasons"] = reasons
        result["needs_review"] = bool(metadata["needs_review"] or editorial["needs_review"] or reasons)
        result["output_sha256"] = {
            name: digest
            for name, digest in result["output_sha256"].items()
            if name in CORE_OUTPUTS | YOUTUBE_OUTPUTS
        }
        result["output_sha256"].update(
            {name: file_sha256(output_dir / name) for name in sorted(POSTING_OUTPUTS)}
        )
    elif fresh_core:
        # A new core export has no current posting provenance. Keep stale titles
        # out of downloads; remove only these reserved files after core success.
        root = output_dir.resolve()
        for filename in sorted(POSTING_OUTPUTS):
            path = output_dir / filename
            if path.parent.resolve() != root or not path.resolve().is_relative_to(root):
                raise ValueError("Refusing to remove a posting artifact outside the export directory")
            if path.is_file():
                path.unlink()
    # Metadata has no content hash in its own output table. Preserve harmless
    # existing JSON formatting when the entire reconciled record is unchanged.
    if not metadata_path.exists() or _read(metadata_path) != result:
        _atomic_text_if_changed(metadata_path, _json_text(result))
    return result


def _normalize_edits(edits: dict | None) -> dict:
    if not edits:
        return {"translations": {}}
    if "translations" in edits or "start_s" in edits or "end_s" in edits:
        unknown = set(edits) - {"translations", "start_s", "end_s"}
        if unknown:
            raise ValueError(f"Unknown edit fields: {sorted(unknown)}")
        result = {**edits, "translations": dict(edits.get("translations", {}))}
    else:
        result = {"translations": dict(edits)}
    if any(not isinstance(text, str) or not text.strip() for text in result["translations"].values()):
        raise ValueError("Edited translations must contain nonempty text")
    return result


def _edited_clip(clip: Clip, transcript: Transcript, edits: dict) -> Clip:
    start, end = float(edits.get("start_s", clip.start_s)), float(edits.get("end_s", clip.end_s))
    if (
        not all(math.isfinite(v) for v in (start, end))
        or start < 0
        or end > transcript.duration_s
        or end <= start
    ):
        raise ValueError("Edited clip interval must be finite, positive and within source duration")
    if start == clip.start_s and end == clip.end_s:
        return clip.model_copy(deep=True)
    selected = [s for s in transcript.segments if s.start_s < end and s.end_s > start]
    if not selected:
        raise ValueError("Edited clip interval contains no dialogue")
    flags = list(clip.review_flags)
    if any(s.start_s < start < s.end_s or s.start_s < end < s.end_s for s in selected):
        flags.append("edited_boundary_cuts_utterance")
    if any(i not in {s.segment_id for s in selected} for i in clip.evidence_segment_ids):
        flags.append("edited_boundary_excludes_selection_evidence")
    value = clip.model_dump(mode="json")
    value.update(
        start_s=start,
        end_s=end,
        segment_ids=[s.segment_id for s in selected],
        start_segment_id=selected[0].segment_id,
        end_segment_id=selected[-1].segment_id,
        review_flags=list(dict.fromkeys(flags)),
    )
    return Clip.model_validate(value)


def _valid_artifacts(metadata_path: Path, key: str) -> bool:
    try:
        metadata = _read(metadata_path)
        if metadata.get("export_key") != key or metadata.get("status") != "completed":
            return False
        hashes = metadata.get("output_sha256", {})
        if not isinstance(hashes, dict) or not CORE_OUTPUTS <= hashes.keys():
            return False
        if not set(hashes) <= CORE_OUTPUTS | POSTING_OUTPUTS | YOUTUBE_OUTPUTS:
            return False
        # Posting text changes and damaged sidecars are repaired independently;
        # only the nine media/subtitle artifacts determine a media cache hit.
        return all(
            (metadata_path.parent / filename).is_file()
            and file_sha256(metadata_path.parent / filename) == hashes[filename]
            for filename in CORE_OUTPUTS
        )
    except (OSError, ValueError, TypeError):
        return False


def _valid_variant(output_dir: Path, value: dict, key: str, name: str) -> bool:
    try:
        filenames = {
            f"youtube_{name}.mp4",
            f"subtitles.youtube_{name}.ass",
            f"quality_report.youtube_{name}.json",
        }
        hashes = value.get("output_sha256", {})
        return (
            value.get("status") == "completed"
            and value.get("cache_key") == key
            and isinstance(hashes, dict)
            and set(hashes) == filenames
            and all(
                (output_dir / file).is_file() and file_sha256(output_dir / file) == hashes[file]
                for file in filenames
            )
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _youtube_subtitle_config(config: Config, name: str) -> SubtitleConfig:
    """Tighten large-font wrapping while leaving the established presets unchanged."""
    baseline_font, baseline_width = {"landscape": (60, 38), "shorts": (72, 24)}[name]
    font_size = getattr(config.youtube, f"{name}_font_size")
    line_width = getattr(config.youtube, f"{name}_line_width")
    if font_size > baseline_font:
        # Native ASS pixels grow with the slider. Keep approximately the same
        # safe-zone width instead of retaining a 24-character line at 120px.
        line_width = max(10, min(line_width, baseline_width * baseline_font // font_size))
    return config.subtitle.model_copy(
        update={
            "font_name": config.youtube.font_name,
            "font_size": font_size,
            "line_width": line_width,
            "margin_v": getattr(config.youtube, f"{name}_margin_v"),
            "max_lines": 2,
        }
    )


def _write_youtube_variants(
    metadata: dict,
    output_dir: Path,
    clip: Clip,
    transcript: Transcript,
    translations: TranslationSet,
    config: Config,
    edit_data: dict,
    *,
    resume: bool,
) -> tuple[dict, dict[str, bool]]:
    """Repair or re-render only changed presets; legacy media and posting remain untouched."""
    previous = metadata.get("youtube_variants", {})
    if not isinstance(previous, dict):
        previous = {}
    variants, cache_hits = {}, {}
    for name in config.youtube.formats:
        width, height, ratio = YOUTUBE_PRESETS[name]
        subtitle = _youtube_subtitle_config(config, name)
        style = {
            "subtitle_config": subtitle.model_dump(mode="json"),
            "font_bold": config.youtube.font_bold,
            "outline_size": config.youtube.outline_size,
            "horizontal_safe_margin": config.youtube.horizontal_safe_margin,
            "width": width,
            "height": height,
        }
        key = stable_hash(
            {
                "version": YOUTUBE_VERSION,
                "preset": name,
                "style": style,
                "plain_clip_sha256": metadata["output_sha256"]["clip.mp4"],
                "clip": clip,
                "transcript": transcript,
                "translations": translations,
                "edits": edit_data,
                "formatter": FORMATTER_VERSION,
            }
        )
        cache = StageCache(output_dir / "_cache")

        def render_variant() -> dict:
            begun = time.perf_counter()
            bundle = build_subtitles(transcript, clip, translations, subtitle, edit_data["translations"])
            if clip.review_flags:
                bundle.quality_report["clip_review_flags"] = clip.review_flags
                bundle.quality_report["needs_review"] = True
            bundle.quality_report["youtube_preset"] = name
            ass = write_creator_ass(
                bundle,
                output_dir / f"subtitles.youtube_{name}.ass",
                subtitle,
                width=width,
                height=height,
                bold=config.youtube.font_bold,
                outline=config.youtube.outline_size,
                margin_h=config.youtube.horizontal_safe_margin,
            )
            report = output_dir / f"quality_report.youtube_{name}.json"
            atomic_json(report, bundle.quality_report)
            final = render_youtube_variant(
                output_dir / "clip.mp4", ass, output_dir / f"youtube_{name}.mp4", preset=name
            )
            duration = clip.end_s - clip.start_s
            info = verify_media(final, duration)
            if (info["width"], info["height"]) != (width, height):
                raise ValueError("YouTube export does not match its preset canvas")
            return {
                "id": name,
                "status": "completed",
                "version": YOUTUBE_VERSION,
                "cache_key": key,
                "filename": Path(final).name,
                "subtitle_filename": ass.name,
                "quality_report_filename": report.name,
                "width": width,
                "height": height,
                "aspect_ratio": ratio,
                "frame_rate": info["frame_rate"],
                "duration_s": info["duration_s"],
                "subtitle_font_size": subtitle.font_size,
                "style": style,
                "composition": "full_frame_fit_blurred_background" if name == "shorts" else "full_frame_fit",
                "shorts_duration_eligible": duration <= 180 if name == "shorts" else None,
                "needs_review": bundle.quality_report["needs_review"],
                "source_clip_sha256": metadata["output_sha256"]["clip.mp4"],
                "output_sha256": {p.name: file_sha256(p) for p in (Path(final), ass, report)},
                "runtime_s": time.perf_counter() - begun,
            }

        variants[name] = cache.run(
            f"youtube_{name}",
            key,
            render_variant,
            resume=resume and _valid_variant(output_dir, previous.get(name, {}), key, name),
        )
        cache_hits[name] = cache.last_cache_hit
        # Persist each completed preset immediately: interruption in the next
        # encoder must not discard or repeat an already verified first preset.
        checkpoint = {**metadata, "youtube_variants": dict(variants), "formats": list(variants.values())}
        checkpoint["output_sha256"] = {
            file: digest
            for file, digest in metadata["output_sha256"].items()
            if file in CORE_OUTPUTS | POSTING_OUTPUTS
        }
        for variant in variants.values():
            checkpoint["output_sha256"].update(variant["output_sha256"])
        if not cache.last_cache_hit and _read(output_dir / "metadata.json") != checkpoint:
            _atomic_text_if_changed(output_dir / "metadata.json", _json_text(checkpoint))
    result = {**metadata, "youtube_variants": variants, "formats": list(variants.values())}
    result["output_sha256"] = {
        name: digest
        for name, digest in metadata["output_sha256"].items()
        if name in CORE_OUTPUTS | POSTING_OUTPUTS
    }
    for variant in variants.values():
        result["output_sha256"].update(variant["output_sha256"])
    metadata_path = output_dir / "metadata.json"
    if _read(metadata_path) != result:
        _atomic_text_if_changed(metadata_path, _json_text(result))
    return result, cache_hits


def export_clip(
    video: Video,
    clip: Clip,
    transcript: Transcript,
    translations: TranslationSet,
    output_dir: Path,
    config: Config,
    edits: dict | None = None,
    resume: bool = True,
    *,
    editorial: dict | None = None,
    youtube: bool | None = None,
) -> dict:
    """Export one clip; cache includes raw text, human edits and formatter settings.

    ``edits=None`` reuses saved edits. An explicit ``{}`` clears edits. Boundary
    changes select all intersecting segments and require their translations;
    a cut through an utterance is preserved and visibly flagged for review.
    Posting titles/captions are independent sidecars, outside the media cache.
    ``editorial=None`` preserves an existing valid export's posting draft.
    """
    output_dir = Path(output_dir).resolve()
    source = Path(video.source_path).resolve()
    if source in {output_dir / name for name in CORE_OUTPUTS | YOUTUBE_OUTPUTS}:
        raise ValueError("Export destination would overwrite the original source; choose another directory")
    if video.video_id != transcript.video_id:
        raise ValueError("video and transcript IDs differ")
    if abs(video.duration_s - transcript.duration_s) > 0.05:
        raise ValueError("video and transcript source durations differ")
    if clip.end_s > video.duration_s:
        raise ValueError("clip extends beyond source duration")
    actual_source_hash = file_sha256(source)
    if actual_source_hash != video.source_sha256:
        raise ValueError("Source file changed since import; import it again before export")
    with project_lock(output_dir):
        if edits is None and (output_dir / "edits.json").exists():
            edits = _read(output_dir / "edits.json")
        edit_data = _normalize_edits(edits)
        effective_clip = _edited_clip(clip, transcript, edit_data)
        if editorial is not None:
            editorial = _validate_editorial(editorial, effective_clip)
        # Construct and validate before starting an expensive render.
        bundle = build_subtitles(
            transcript, effective_clip, translations, config.subtitle, edit_data["translations"]
        )
        if effective_clip.review_flags:
            bundle.quality_report["clip_review_flags"] = effective_clip.review_flags
            bundle.quality_report["needs_review"] = True
        key = stable_hash(
            {
                "export_version": EXPORT_VERSION,
                "formatter": FORMATTER_VERSION,
                # Attribution metadata does not change media: adding the source URL later
                # must not re-render (keys of exports without a URL are unchanged).
                "video": video.model_copy(update={"source_url": None}),
                "clip": clip,
                "effective_clip": effective_clip,
                "transcript": transcript,
                "translations": translations,
                "subtitle_config": config.subtitle,
                "edits": edit_data,
            }
        )
        cache = StageCache(output_dir / "_cache")

        def render() -> dict:
            begun = time.perf_counter()
            atomic_json(output_dir / "export_status.json", {"status": "running", "export_key": key})
            try:
                # Original validated output and human changes are distinct files.
                atomic_json(output_dir / "translations.automatic.json", translations)
                atomic_json(output_dir / "edits.json", edit_data)
                selected_ids = set(effective_clip.segment_ids)
                edited_text = [
                    t.model_dump(mode="json")
                    for t in translations.translations
                    if t.segment_id in selected_ids
                ]
                for item in edited_text:
                    item["text_en"] = edit_data["translations"].get(item["segment_id"], item["text_en"])
                atomic_json(
                    output_dir / "translations.edited.json",
                    {
                        "kind": "human_edits_applied",
                        "automatic_mode": translations.mode.value,
                        "edits": edit_data,
                        "translations": edited_text,
                    },
                )
                paths = write_subtitles(bundle, output_dir, config.subtitle, video)
                atomic_json(output_dir / "quality_report.json", bundle.quality_report)
                started = time.perf_counter()
                plain = render_clip(
                    source,
                    output_dir / "clip.mp4",
                    effective_clip.start_s,
                    effective_clip.end_s,
                    audio_track=video.audio_track,
                    source_offset_s=video.source_offset_s,
                )
                clip_render_s = time.perf_counter() - started
                started = time.perf_counter()
                subbed = burn_subtitles(plain, paths["en_ass"], output_dir / "clip_subbed.mp4")
                burn_in_s = time.perf_counter() - started
                duration = effective_clip.end_s - effective_clip.start_s
                # Media functions verify the freshly encoded files by decoding
                # both streams. Retain that measured final-media information.
                verification = verify_media(subbed, duration)
                outputs = [
                    Path(plain),
                    Path(subbed),
                    *paths.values(),
                    output_dir / "quality_report.json",
                    output_dir / "translations.automatic.json",
                    output_dir / "translations.edited.json",
                    output_dir / "edits.json",
                ]
                hashes = {path.name: file_sha256(path) for path in outputs}
                metadata = {
                    "status": "completed",
                    "export_version": EXPORT_VERSION,
                    "export_key": key,
                    "synthetic": video.synthetic or transcript.synthetic or translations.synthetic,
                    "video": video.model_dump(mode="json"),
                    "automatic_clip": clip.model_dump(mode="json"),
                    "clip": effective_clip.model_dump(mode="json"),
                    "edits": edit_data,
                    "translation_mode": translations.mode.value,
                    "model": translations.model,
                    "model_digest": translations.model_digest,
                    "formatter_version": FORMATTER_VERSION,
                    "transcript_provenance": {
                        "model": transcript.model,
                        "model_digest": transcript.model_digest,
                        "language": transcript.language,
                        "artifact_hash": stable_hash(transcript),
                    },
                    "subtitle_config": config.subtitle.model_dump(mode="json"),
                    "timeline": {
                        "source_offset_s": video.source_offset_s,
                        "normalized_source_start_s": effective_clip.start_s,
                        "normalized_source_end_s": effective_clip.end_s,
                        "clip_cue_rule": "normalized_source_time - clip.start_s",
                        "source_segment_times_unchanged": True,
                    },
                    "needs_review": bundle.quality_report["needs_review"],
                    "quality_report": "quality_report.json",
                    "output_sha256": hashes,
                    "media_verification": {
                        name: verification.get(name)
                        for name in (
                            "duration_s",
                            "width",
                            "height",
                            "frame_rate",
                            "source_offset_s",
                            "video_start_s",
                            "audio_start_s",
                        )
                    },
                    "runtime": {
                        "clip_render_s": clip_render_s,
                        "burn_in_s": burn_in_s,
                        "export_total_s": time.perf_counter() - begun,
                        "processed_audio_duration_s": duration,
                        "render_real_time_factor": (clip_render_s + burn_in_s) / duration,
                    },
                    "cache_hit": False,
                }
                atomic_json(output_dir / "metadata.json", metadata)
                atomic_json(output_dir / "export_status.json", {"status": "completed", "export_key": key})
                return metadata
            except BaseException as error:
                atomic_json(
                    output_dir / "export_status.json",
                    {"status": "failed", "export_key": key, "error": f"{type(error).__name__}: {error}"},
                )
                raise

        result = cache.run(
            "render", key, render, resume=resume and _valid_artifacts(output_dir / "metadata.json", key)
        )
        reconciled = _write_posting(
            result, output_dir, effective_clip, editorial, fresh_core=not cache.last_cache_hit, video=video
        )
        variant_hits = {}
        if not config.research and (config.youtube.enabled if youtube is None else youtube):
            reconciled, variant_hits = _write_youtube_variants(
                reconciled,
                output_dir,
                effective_clip,
                transcript,
                translations,
                config,
                edit_data,
                resume=resume,
            )
        # On-disk metadata remains stable; only this call's return reports reuse.
        returned = {**reconciled, "cache_hit": cache.last_cache_hit}
        if variant_hits:
            returned["youtube_variants"] = {
                name: {**variant, "cache_hit": variant_hits[name]}
                for name, variant in reconciled["youtube_variants"].items()
            }
        return returned

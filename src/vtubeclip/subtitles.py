"""Text-preserving subtitle formatting on the normalized source timeline.

English word alignment is deliberately not inferred from Japanese word times.
Long utterances use an explicitly estimated distribution of segment duration.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import pysubs2

from .config import SubtitleConfig
from .schemas import Clip, Transcript, TranslationSet, Video

FORMATTER_VERSION = "text_preserving_v1"
_CLAUSE = re.compile(r"[.!?;:,。！？；：、](?:\s+|(?=[\u3040-\u30ff\u3400-\u9fff])|$)")


@dataclass
class SubtitleCue:
    cue_id: str
    segment_id: str
    start_s: float
    end_s: float
    text: str
    source_start_s: float
    source_end_s: float
    estimated_timing: bool = False
    flags: list[str] = field(default_factory=list)


@dataclass
class SubtitleBundle:
    english: list[SubtitleCue]
    japanese: list[SubtitleCue]
    quality_report: dict


def _cjk(character: str) -> bool:
    return "\u3040" <= character <= "\u30ff" or "\u3400" <= character <= "\u9fff"


def _clean(text: str) -> str:
    # Only whitespace is normalized. Raw validated translations remain upstream.
    return " ".join(text.split())


def _line_spans(text: str, width: int) -> list[tuple[int, int]]:
    """Return slices; never add spaces to Japanese or split an ASCII word."""
    spans = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break
        limit = min(start + width, len(text))
        if limit == len(text):
            end = limit
        else:
            # A whitespace boundary is preferred; adjacent CJK characters may
            # wrap without introducing a space in the underlying text.
            spaces = [i for i in range(start + 1, limit + 1) if text[i].isspace()]
            if spaces:
                end = spaces[-1]
            else:
                breaks = [i for i in range(start + 1, limit + 1) if _cjk(text[i - 1]) or _cjk(text[i])]
                if breaks:
                    end = breaks[-1]
                else:
                    end = limit
                    while end < len(text) and not text[end].isspace() and not _cjk(text[end]):
                        end += 1
        spans.append((start, end))
        start = end
    return spans


def wrap_text(text: str, line_width: int = 42) -> str:
    """Wrap without hyphenation or truncation; unbreakable words stay intact."""
    if line_width <= 0:
        raise ValueError("line_width must be positive")
    cleaned = _clean(text)
    return "\n".join(cleaned[a:b] for a, b in _line_spans(cleaned, line_width))


def split_text(text: str, config: SubtitleConfig) -> list[str]:
    """Prefer clause boundaries, then existing word/CJK layout boundaries."""
    remaining = _clean(text)
    pieces = []
    while remaining:
        spans = _line_spans(remaining, config.line_width)
        if len(spans) <= config.max_lines:
            pieces.append(wrap_text(remaining, config.line_width))
            break
        limit = spans[config.max_lines - 1][1]
        clauses = [m.end() for m in _CLAUSE.finditer(remaining) if m.end() <= limit]
        end = clauses[-1] if clauses else limit
        pieces.append(wrap_text(remaining[:end], config.line_width))
        remaining = remaining[end:].lstrip()
    return pieces or [""]


def source_to_clip(
    start_s: float, end_s: float, clip_start_s: float, clip_end_s: float
) -> tuple[float, float, list[dict]]:
    """Clamp only against valid clip bounds and retain an auditable change log."""
    values = (start_s, end_s, clip_start_s, clip_end_s)
    if not all(math.isfinite(v) for v in values) or end_s <= start_s or clip_end_s <= clip_start_s:
        raise ValueError("finite positive source and clip intervals are required")
    duration = clip_end_s - clip_start_s
    shifted = [start_s - clip_start_s, end_s - clip_start_s]
    clamped = [max(0.0, min(duration, value)) for value in shifted]
    changes = [
        {"boundary": name, "before_s": before, "after_s": after, "reason": "valid_clip_boundary"}
        for name, before, after in zip(("start", "end"), shifted, clamped)
        if before != after
    ]
    return clamped[0], clamped[1], changes


def _cues_for_segment(
    segment,
    text: str,
    clip: Clip,
    config: SubtitleConfig,
    language: str,
    extra_flags: list[str] | None = None,
):
    start, end, clamps = source_to_clip(segment.start_s, segment.end_s, clip.start_s, clip.end_s)
    for change in clamps:
        change.update(segment_id=segment.segment_id, language=language)
    if end <= start:
        raise ValueError(f"Selected segment {segment.segment_id} does not overlap clip")
    # ASS has centisecond resolution; quantize both subtitle formats identically.
    # The last bound is rounded down so no final cue extends beyond the clip.
    start_ms = max(0, math.floor(start * 100 + 1e-8) * 10)
    end_ms = math.floor(end * 100 + 1e-8) * 10
    if end_ms <= start_ms:
        raise ValueError(f"Segment {segment.segment_id} is shorter than subtitle time precision")
    pieces = split_text(text, config)
    weights = [max(1, len(piece.replace("\n", ""))) for piece in pieces]
    total = sum(weights)
    # When quantization would create zero-length cues, retain all text in one
    # cue and report the layout warning instead of discarding any dialogue.
    if len(pieces) > (end_ms - start_ms) // 10:
        pieces = [wrap_text(text, config.line_width)]
        weights = [1]
        total = 1
    result = []
    current = start_ms
    cumulative = 0
    for index, (piece, weight) in enumerate(zip(pieces, weights)):
        cumulative += weight
        next_ms = (
            end_ms
            if index == len(pieces) - 1
            else round((start_ms + (end_ms - start_ms) * cumulative / total) / 10) * 10
        )
        # Reserve at least one representable interval for each remaining cue.
        next_ms = min(end_ms - (len(pieces) - index - 1) * 10, max(current + 10, next_ms))
        result.append(
            SubtitleCue(
                cue_id=f"{segment.segment_id}.{language}.{index + 1}",
                segment_id=segment.segment_id,
                start_s=current / 1000,
                end_s=next_ms / 1000,
                text=piece,
                source_start_s=segment.start_s,
                source_end_s=segment.end_s,
                estimated_timing=len(pieces) > 1,
                flags=list(extra_flags or []),
            )
        )
        current = next_ms
    return result, clamps


def check_quality(cues: list[SubtitleCue], duration_s: float, config: SubtitleConfig) -> dict:
    """Heuristic readability checks on final cues, unrelated to semantic quality."""
    checks = ("reading_speed", "layout", "invalid_interval", "overlap", "empty_text", "too_short")
    reports = []
    counts = dict.fromkeys(checks, 0)
    previous_end = 0.0
    for cue in sorted(cues, key=lambda c: (c.start_s, c.end_s, c.cue_id)):
        flags = list(cue.flags)
        interval = cue.end_s - cue.start_s
        lines = cue.text.splitlines() or [""]
        # Spaces count; line-break formatting alone does not inflate CPS.
        characters = len(cue.text.replace("\n", ""))
        cps = characters / interval if interval > 0 else None
        if (
            not (math.isfinite(cue.start_s) and math.isfinite(cue.end_s))
            or cue.start_s < 0
            or cue.end_s > duration_s + 1e-6
            or interval <= 0
        ):
            flags.append("invalid_interval")
        if cue.start_s < previous_end - 1e-6:
            flags.append("overlap")
        previous_end = max(previous_end, cue.end_s)
        if not cue.text.strip():
            flags.append("empty_text")
        if interval < config.min_duration_s:
            flags.append("too_short")
        if cps is not None and cps > config.max_cps:
            flags.append("reading_speed")
        if len(lines) > config.max_lines or any(len(line) > config.line_width for line in lines):
            flags.append("layout")
        flags = list(dict.fromkeys(flags))
        cue.flags = flags
        for flag in checks:
            counts[flag] += flag in flags
        report = asdict(cue)
        report.update(
            characters=characters,
            characters_per_second=cps,
            line_count=len(lines),
            max_line_width=max(map(len, lines)),
        )
        reports.append(report)
    count = len(cues)
    return {
        "cue_count": count,
        "warning_counts": counts,
        "warning_percentages": {
            name: value / count * 100 if count else None for name, value in counts.items()
        },
        "estimated_timing_cues": sum(c.estimated_timing for c in cues),
        "needs_review": any(c.flags for c in cues),
        "cues": reports,
    }


def build_subtitles(
    transcript: Transcript,
    clip: Clip,
    translations: TranslationSet,
    config: SubtitleConfig | None = None,
    edits: dict | None = None,
) -> SubtitleBundle:
    config = config or SubtitleConfig()
    if clip.end_s > transcript.duration_s + 1e-6:
        raise ValueError("clip extends beyond source duration")
    segment_map = {s.segment_id: s for s in transcript.segments}
    if len(clip.segment_ids) != len(set(clip.segment_ids)) or any(
        i not in segment_map for i in clip.segment_ids
    ):
        raise ValueError("clip contains duplicate or unknown segment IDs")
    english_map = {t.segment_id: t for t in translations.translations}
    missing = set(clip.segment_ids) - english_map.keys()
    if missing:
        raise ValueError(f"Missing translations for target IDs: {sorted(missing)}")
    text_edits = dict((edits or {}).get("translations", edits or {}))
    unknown = set(text_edits) - segment_map.keys()
    if unknown:
        raise ValueError(f"Unknown edited segment IDs: {sorted(unknown)}")
    en, ja, clamps = [], [], []
    for segment_id in sorted(clip.segment_ids, key=lambda i: (segment_map[i].start_s, i)):
        segment = segment_map[segment_id]
        translated = english_map[segment_id]
        text = text_edits.get(segment_id, translated.text_en)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Edited translation {segment_id} must contain nonempty text")
        flags = ["translation_uncertain"] if translated.uncertainty_note else []
        en_cues, en_clamps = _cues_for_segment(segment, text, clip, config, "en", flags)
        ja_cues, ja_clamps = _cues_for_segment(
            segment, segment.text_ja, clip, config, "ja", segment.review_flags
        )
        en.extend(en_cues)
        ja.extend(ja_cues)
        clamps.extend(en_clamps + ja_clamps)
    duration = clip.end_s - clip.start_s
    en_quality, ja_quality = check_quality(en, duration, config), check_quality(ja, duration, config)
    report = {
        "formatter_version": FORMATTER_VERSION,
        "method": "heuristic_project_targets",
        "thresholds": config.model_dump(mode="json"),
        "timing_method": "Japanese_source_segments; clause_splits_are_duration_estimates",
        "timing_note": "Japanese word timestamps are not English forced alignment. Source times are unchanged.",
        "time_precision_s": 0.01,
        "clip_duration_s": duration,
        "english": en_quality,
        "japanese": ja_quality,
        "clamps": clamps,
        "needs_review": en_quality["needs_review"] or ja_quality["needs_review"] or bool(clamps),
    }
    return SubtitleBundle(en, ja, report)


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="subtitle_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _srt_timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def _srt(cues: list[SubtitleCue]) -> str:
    # pysubs2's SRT writer interprets literal {braces} and \\N as ASS markup.
    # A narrow serializer preserves those literal contents. HTML entities keep
    # text like '<i>' visible rather than accidentally enabling SRT styling.
    return "".join(
        f"{i}\n{_srt_timestamp(c.start_s)} --> {_srt_timestamp(c.end_s)}\n{escape(c.text, quote=False)}\n\n"
        for i, c in enumerate(cues, 1)
    )


def _ass_literal(text: str) -> str:
    # libass accepts escaped braces. A word joiner after a literal backslash
    # prevents \\N/\\n/\\h being interpreted as line/space escapes; it is invisible.
    return text.replace("\\", "\\\u2060").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def write_creator_ass(
    bundle: SubtitleBundle,
    output: Path,
    config: SubtitleConfig,
    *,
    width: int,
    height: int,
    bold: bool = True,
    outline: int = 4,
    margin_h: int = 100,
) -> Path:
    """Write large creator captions in final-pixel coordinates without changing source text.

    Each preset builds its own text-preserving bundle before this call. Native
    canvas coordinates keep 60px landscape and 72px portrait captions consistent
    even when the input clip has a different resolution or aspect ratio.
    """
    if width <= 0 or height <= 0 or margin_h * 2 >= width or config.margin_v >= height:
        raise ValueError("Creator subtitle canvas and safe margins must be valid")
    subs = pysubs2.SSAFile()
    subs.info.update(PlayResX=str(width), PlayResY=str(height), WrapStyle="2", ScaledBorderAndShadow="yes")
    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname=config.font_name,
        fontsize=config.font_size,
        bold=bold,
        primarycolor=pysubs2.Color(255, 235, 241),
        outlinecolor=pysubs2.Color(20, 18, 27),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        outline=outline,
        shadow=1,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=margin_h,
        marginr=margin_h,
        marginv=config.margin_v,
    )
    for cue in bundle.english:
        subs.append(
            pysubs2.SSAEvent(
                start=round(cue.start_s * 1000), end=round(cue.end_s * 1000), text=_ass_literal(cue.text)
            )
        )
    _atomic_text(Path(output), subs.to_string("ass"))
    return Path(output)


def write_subtitles(
    bundle: SubtitleBundle, output_dir: Path, config: SubtitleConfig | None = None, video: Video | None = None
) -> dict[str, Path]:
    config = config or SubtitleConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "en_srt": output_dir / "subtitles.en.srt",
        "en_ass": output_dir / "subtitles.en.ass",
        "ja_srt": output_dir / "subtitles.ja.srt",
    }
    _atomic_text(paths["en_srt"], _srt(bundle.english))
    _atomic_text(paths["ja_srt"], _srt(bundle.japanese))
    subs = pysubs2.SSAFile()
    # Keep 720p style coordinates while respecting the actual video aspect ratio.
    height = 720
    width = max(1, round(height * video.width / video.height)) if video else 1280
    subs.info.update(PlayResX=str(width), PlayResY=str(height), WrapStyle="2", ScaledBorderAndShadow="yes")
    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname=config.font_name,
        fontsize=config.font_size,
        primarycolor=pysubs2.Color(255, 255, 255),
        outlinecolor=pysubs2.Color(0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        outline=2,
        shadow=1,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=40,
        marginr=40,
        marginv=config.margin_v,
    )
    for cue in bundle.english:
        subs.append(
            pysubs2.SSAEvent(
                start=round(cue.start_s * 1000), end=round(cue.end_s * 1000), text=_ass_literal(cue.text)
            )
        )
    _atomic_text(paths["en_ass"], subs.to_string("ass"))
    return paths

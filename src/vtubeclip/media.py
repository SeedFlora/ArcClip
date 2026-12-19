"""FFmpeg integration using argument lists and one normalized media timeline."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from .config import ROOT


class MediaError(RuntimeError):
    """Readable media validation or processing failure."""


def executable(name: str) -> str:
    explicit = os.getenv(f"VTUBECLIP_{name.upper()}")
    found = explicit or shutil.which(name)
    if found and Path(found).is_file():
        return str(Path(found).resolve())
    suffix = ".exe" if os.name == "nt" else ""
    local = sorted((ROOT / ".tools" / "ffmpeg").glob(f"**/{name}{suffix}"))
    if local:
        return str(local[0].resolve())
    raise MediaError(f"{name} tidak ditemukan. Tambahkan bin FFmpeg ke PATH atau VTUBECLIP_{name.upper()}.")


def run_command(
    args: list[str], *, cwd: Path | None = None, timeout: float = 7200
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MediaError(f"Media command failed: {error}") from error
    if result.returncode:
        raise MediaError(f"{Path(args[0]).name}: {result.stderr[-6000:]}")
    return result


def _finite(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def probe_media(path: str | Path, audio_track: int = 0) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise MediaError(f"File tidak ditemukan: {path}")
    if audio_track < 0:
        raise MediaError("Audio track must be nonnegative")
    raw = run_command(
        [executable("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        timeout=60,
    )
    try:
        info = json.loads(raw.stdout)
    except json.JSONDecodeError as error:
        raise MediaError("ffprobe returned invalid JSON") from error
    streams = info.get("streams", [])
    videos = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if not videos:
        raise MediaError("File tidak memiliki video stream")
    if not audios:
        raise MediaError("Video tidak memiliki audio; ASR memerlukan audio")
    if audio_track >= len(audios):
        raise MediaError(f"Audio track {audio_track} tidak tersedia; tersedia {len(audios)}")
    video, audio = videos[0], audios[audio_track]
    fmt = info.get("format", {})
    starts = [_finite(s.get("start_time")) for s in [video, audio]]
    origin = _finite(fmt.get("start_time"), min((x for x in starts if x is not None), default=0))
    ends = []
    for stream in [video, audio]:
        start = _finite(stream.get("start_time"), origin)
        duration = _finite(stream.get("duration"))
        if duration is None and stream.get("duration_ts") is not None:
            try:
                duration = float(Fraction(stream["time_base"]) * int(stream["duration_ts"]))
            except (ValueError, KeyError, ZeroDivisionError):
                duration = None
        if duration and duration > 0:
            ends.append(start + duration)
    if ends:
        duration = max(ends) - origin
        decision = "max selected stream end minus format origin"
    else:
        container_duration = _finite(fmt.get("duration"))
        if container_duration is None:
            raise MediaError("Durasi tidak tersedia/finite")
        # Matroska stores the final presentation timestamp as Duration.
        is_matroska = "matroska" in fmt.get("format_name", "")
        duration = container_duration - max(0, origin) if is_matroska else container_duration
        decision = "container duration (Matroska offset removed)"
    if not math.isfinite(duration) or duration <= 0:
        raise MediaError("Durasi media harus finite dan positif")
    try:
        fps = float(Fraction(video.get("avg_frame_rate") or video.get("r_frame_rate", "0/1")))
    except (ValueError, ZeroDivisionError):
        fps = 0
    if fps <= 0:
        try:
            fps = float(Fraction(video.get("r_frame_rate", "0/1")))
        except (ValueError, ZeroDivisionError):
            fps = 0
    width, height = int(video.get("width", 0)), int(video.get("height", 0))
    if width <= 0 or height <= 0 or fps <= 0 or not math.isfinite(fps):
        raise MediaError("Resolusi/frame rate tidak valid")
    return {
        "duration_s": duration,
        "source_offset_s": origin,
        "width": width,
        "height": height,
        "frame_rate": fps,
        "audio_track": audio_track,
        "audio_tracks": len(audios),
        "video_start_s": starts[0],
        "audio_start_s": starts[1],
        "timeline_decision": decision,
        "streams": streams,
        "format": fmt,
    }


def _bounds(start_s: float, end_s: float | None):
    if (
        not math.isfinite(start_s)
        or start_s < 0
        or (end_s is not None and (not math.isfinite(end_s) or end_s <= start_s))
    ):
        raise MediaError("Invalid normalized source interval")


def extract_audio(
    source: Path,
    output: Path,
    audio_track: int = 0,
    source_offset_s: float = 0,
    start_s: float = 0,
    end_s: float | None = None,
) -> Path:
    """Normalize using FFmpeg start_at_zero; retain relative A/V offsets and silence."""
    _bounds(start_s, end_s)
    output = Path(output).resolve()
    if Path(source).resolve() == output:
        raise MediaError("Source must remain unchanged; choose a different output path")
    if end_s is None:
        end_s = probe_media(source, audio_track)["duration_s"]
    output.parent.mkdir(parents=True, exist_ok=True)
    trim = f"atrim=start={start_s:.9f}" + (f":end={end_s:.9f}" if end_s is not None else "")
    filters = f"{trim},asetpts=PTS-{start_s:.9f}/TB,aresample=16000:async=1:first_pts=0,apad"
    temp = output.with_name(output.stem + ".partial.wav")
    try:
        run_command(
            [
                executable("ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-copyts",
                "-start_at_zero",
                "-i",
                str(Path(source).resolve()),
                "-map",
                f"0:a:{audio_track}",
                "-vn",
                "-af",
                filters,
                "-t",
                f"{end_s - start_s:.9f}",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(temp),
            ]
        )
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def render_clip(
    source: Path,
    output: Path,
    start_s: float,
    end_s: float,
    audio_track: int = 0,
    source_offset_s: float = 0,
    *,
    preview: bool = False,
) -> Path:
    """Seek near the cut, then trim exactly on the normalized source timeline.

    Input ``-ss`` uses accurate decoding from the preceding seek point.
    ``-copyts -start_at_zero`` retains source-normalized timestamps after
    seeking, so trim and PTS subtraction still use the original start/end.
    Two seconds of preroll lets the audio decoder and timestamp handling
    settle before the exact trim, including delayed audio tracks.
    https://ffmpeg.org/ffmpeg.html (``-ss``, ``-copyts``, ``-start_at_zero``).
    """
    _bounds(start_s, end_s)
    output = Path(output).resolve()
    if Path(source).resolve() == output:
        raise MediaError("Source must remain unchanged; choose a different output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".partial.mp4")
    video_filter = (
        f"trim=start={start_s:.9f}:end={end_s:.9f},setpts=PTS-{start_s:.9f}/TB,pad=ceil(iw/2)*2:ceil(ih/2)*2"
    )
    if preview:
        video_filter += ",scale=w='min(iw,1280)':h=-2,fps=30"
    audio_filter = f"atrim=start={start_s:.9f}:end={end_s:.9f},asetpts=PTS-{start_s:.9f}/TB,aresample=async=1:first_pts=0,apad"
    seek_s = max(0.0, start_s - 2.0)
    input_seek = ["-ss", f"{seek_s:.9f}"] if seek_s > 0 else []
    try:
        run_command(
            [
                executable("ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-copyts",
                "-start_at_zero",
                *input_seek,
                "-i",
                str(Path(source).resolve()),
                "-map",
                "0:v:0",
                "-map",
                f"0:a:{audio_track}",
                "-vf",
                video_filter,
                "-af",
                audio_filter,
                "-t",
                f"{end_s - start_s:.9f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(temp),
            ]
        )
        verify_media(temp, end_s - start_s)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def subtitle_filter_available() -> bool:
    result = run_command([executable("ffmpeg"), "-hide_banner", "-filters"], timeout=60)
    return any(" subtitles " in line for line in result.stdout.splitlines())


def burn_subtitles(input: Path, ass: Path, output: Path) -> Path:
    if not subtitle_filter_available():
        raise MediaError("FFmpeg tidak memiliki subtitle filter/libass")
    output = Path(output).resolve()
    if Path(input).resolve() == output:
        raise MediaError("Source must remain unchanged; choose a different output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".partial.mp4")
    try:
        # Filter sees only an ASCII relative name; paths with quotes/colon never enter filter syntax.
        with tempfile.TemporaryDirectory(prefix="vtubeclip-ass-") as folder:
            safe_dir = Path(folder)
            shutil.copyfile(ass, safe_dir / "subtitles.ass")
            run_command(
                [
                    executable("ffmpeg"),
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(Path(input).resolve()),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-vf",
                    "subtitles=filename=subtitles.ass",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(temp),
                ],
                cwd=safe_dir,
            )
        verify_media(temp, probe_media(input)["duration_s"])
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def render_youtube_variant(input: Path, ass: Path, output: Path, *, preset: str) -> Path:
    """Fit the complete frame onto a YouTube canvas and burn its native-size ASS.

    Portrait uses a blurred duplicate behind the unchanged-aspect foreground.
    Neither preset removes the creator, game UI or chat by cropping the foreground.
    Frame rate follows the input; the output is H.264/AAC with faststart.
    """
    if preset not in {"landscape", "shorts"}:
        raise MediaError("Unknown YouTube preset")
    output = Path(output).resolve()
    if output in {Path(input).resolve(), Path(ass).resolve()}:
        raise MediaError("Source must remain unchanged; choose a different output path")
    if not subtitle_filter_available():
        raise MediaError("FFmpeg tidak memiliki subtitle filter/libass")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".partial.mp4")
    if preset == "landscape":
        filters = (
            "[0:v:0]scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
            "subtitles=filename=subtitles.ass[outv]"
        )
    else:
        filters = (
            "[0:v:0]split=2[bg][fg];"
            "[bg]scale=270:480:force_original_aspect_ratio=increase:force_divisible_by=2,"
            "crop=270:480,boxblur=10:2,scale=1080:1920[background];"
            "[fg]scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2[foreground];"
            "[background][foreground]overlay=(W-w)/2:(H-h)/2,setsar=1,"
            "subtitles=filename=subtitles.ass[outv]"
        )
    try:
        with tempfile.TemporaryDirectory(prefix="vtubeclip-youtube-") as folder:
            safe_dir = Path(folder)
            shutil.copyfile(ass, safe_dir / "subtitles.ass")
            run_command(
                [
                    executable("ffmpeg"),
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(Path(input).resolve()),
                    "-filter_complex",
                    filters,
                    "-map",
                    "[outv]",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(temp),
                ],
                cwd=safe_dir,
            )
        verify_media(temp, probe_media(input)["duration_s"])
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def verify_media(path: Path, expected_duration_s: float | None = None, tolerance_s: float = 0.25) -> dict:
    info = probe_media(path)
    if expected_duration_s is not None and abs(info["duration_s"] - expected_duration_s) > max(
        tolerance_s, 2 / info["frame_rate"]
    ):
        raise MediaError(
            f"Durasi hasil {info['duration_s']:.3f}s berbeda dari target {expected_duration_s:.3f}s"
        )
    for key in ("video_start_s", "audio_start_s"):
        if info[key] is not None and abs(info[key] - info["source_offset_s"]) > tolerance_s:
            raise MediaError(f"Output {key} tidak sinkron dengan origin")
    # Decode both streams, catching corrupt output that merely has a readable header.
    run_command(
        [
            executable("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(Path(path).resolve()),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        timeout=7200,
    )
    return info

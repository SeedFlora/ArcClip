"""A5 / Task 5: extended audio sync check of every delivered MP4 and the pilot exports.

For each rendered file, mono 16 kHz audio is decoded with FFmpeg (whole file,
then windowed in numpy) and compared with the same interval of the original
source recording (decoded with an input seek to the window start minus the lag
search margin). For up to three 8 s windows per file (start, middle, end) the
normalised cross-correlation coefficient

    rho(tau) = sum (r - mean r)(s_tau - mean s_tau) / (||r - mean r|| * ||s_tau - mean s_tau||)

is evaluated for every sample lag tau in [-0.5 s, +0.5 s], where r(t) is the
rendered window starting at clip time t0 and s_tau(t) = source(S + t0 + t + tau).
Reported lag = argmax rho. tau > 0 means the clip audio contains source content
from tau seconds later than nominal (audio early); tau < 0 means audio late.

A self-test feeds source audio shifted by known offsets through the same code to
verify the sign convention and the decoder seek accuracy.

Read-only; writes sync_extended.json next to this script. CPU only.
Run:  <PROJECT_ROOT>\\.venv\\Scripts\\python.exe a5_sync_extended.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000
WINDOW_S = 8.0
MAX_LAG_S = 0.5
END_GUARD_S = 0.05
FULL = "video_e5d8005471cdccc8_850a0554"
PILOT = "video_e5d8005471cdccc8_c4db33ee"
ROOT = Path(".")
# Pairs rendered before the input-seek change (render-seek-recovery.json "before").
PRESERVED_PRE_SEEK = {
    "clip-20fea4ac5fc44118",
    "clip-392e42bdf024f65d",
    "clip-578c9bebed35613e",
    "clip-dba963507d5396cc",
}


def tools(root: Path) -> tuple[Path, Path]:
    base = root / ".tools" / "ffmpeg" / "ffmpeg-9.0.2-essentials_build" / "bin"
    return base / "ffmpeg.exe", base / "ffprobe.exe"


def decode(ffmpeg: Path, path: Path, start: float | None = None, duration: float | None = None) -> np.ndarray:
    cmd = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).astype(np.float64)


def probe(ffprobe: Path, path: Path) -> dict:
    raw = subprocess.run(
        [str(ffprobe), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        check=True,
    ).stdout
    info = json.loads(raw)
    streams = {s["codec_type"]: s for s in info["streams"] if s["codec_type"] in ("video", "audio")}
    v, a = streams["video"], streams["audio"]
    return {
        "container_duration_s": float(info["format"]["duration"]),
        "video_codec": v["codec_name"],
        "audio_codec": a["codec_name"],
        "width": v["width"],
        "height": v["height"],
        "avg_frame_rate": v["avg_frame_rate"],
        "video_start_s": float(v.get("start_time", "nan")),
        "audio_start_s": float(a.get("start_time", "nan")),
        "video_duration_s": float(v.get("duration", "nan")),
        "audio_duration_s": float(a.get("duration", "nan")),
        "audio_sample_rate": int(a["sample_rate"]),
        "audio_channels": a["channels"],
    }


def ncc(rendered: np.ndarray, source: np.ndarray, margin: int) -> np.ndarray:
    """rho[j] for lag k = j - margin, j = 0..2*margin (source has len(rendered) + 2*margin)."""
    n = len(rendered)
    r = rendered - rendered.mean()
    r_norm = math.sqrt(float(np.dot(r, r)))
    size = 1 << int(math.ceil(math.log2(len(source) + n)))
    corr = np.fft.irfft(np.fft.rfft(source, size) * np.conj(np.fft.rfft(r, size)), size)[: 2 * margin + 1]
    c1 = np.concatenate(([0.0], np.cumsum(source)))
    c2 = np.concatenate(([0.0], np.cumsum(source * source)))
    j = np.arange(2 * margin + 1)
    s1 = c1[j + n] - c1[j]
    s2 = c2[j + n] - c2[j]
    var = np.maximum(s2 - s1 * s1 / n, 1e-20)
    return corr / (r_norm * np.sqrt(var) + 1e-20)


def dbfs(x: np.ndarray) -> float:
    rms = math.sqrt(float(np.mean(x * x))) if len(x) else 0.0
    return round(20 * math.log10(rms), 2) if rms > 0 else float("-inf")


def measure(rendered_window: np.ndarray, source_window: np.ndarray, margin: int) -> dict:
    rho = ncc(rendered_window, source_window, margin)
    j = int(np.argmax(rho))
    peak = float(rho[j])
    exclude = int(0.05 * SR)
    side = rho.copy()
    side[max(0, j - exclude) : j + exclude + 1] = -np.inf
    aligned_source = source_window[j : j + len(rendered_window)]
    return {
        "lag_s": round((j - margin) / SR, 6),
        "lag_samples_16k": j - margin,
        "peak_correlation": round(peak, 6),
        "correlation_at_zero_lag": round(float(rho[margin]), 6),
        "max_abs_correlation": round(float(np.max(np.abs(rho))), 6),
        "best_correlation_outside_50ms_of_peak": round(float(np.max(side)), 6),
        "rendered_rms_dbfs": dbfs(rendered_window),
        "source_rms_dbfs": dbfs(aligned_source),
    }


def windows_for(duration: float) -> list[tuple[str, float]]:
    if duration >= 3 * WINDOW_S:
        return [
            ("start", 0.0),
            ("middle", round(duration / 2 - WINDOW_S / 2, 6)),
            ("end", round(duration - WINDOW_S - END_GUARD_S, 6)),
        ]
    if duration >= 2 * WINDOW_S:
        return [("start", 0.0), ("end", round(duration - WINDOW_S - END_GUARD_S, 6))]
    return [("start", 0.0)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_file(ffmpeg, ffprobe, source_path, item) -> dict:
    path = Path(item["path"])
    start, end = item["source_start_s"], item["source_end_s"]
    duration = end - start
    info = probe(ffprobe, path)
    audio = decode(ffmpeg, path)
    margin = int(MAX_LAG_S * SR)
    n = int(WINDOW_S * SR)
    rows = []
    for name, t0 in windows_for(duration):
        i0 = int(round(t0 * SR))
        rendered = audio[i0 : i0 + n]
        src = decode(ffmpeg, source_path, start + t0 - MAX_LAG_S, WINDOW_S + 2 * MAX_LAG_S)
        if len(rendered) < n or len(src) < n + 2 * margin:
            rows.append({"window": name, "clip_time_s": [t0, t0 + WINDOW_S], "error": "short decode", "rendered_samples": len(rendered), "source_samples": len(src)})
            continue
        src = src[: n + 2 * margin]
        row = {"window": name, "clip_time_s": [round(t0, 3), round(t0 + WINDOW_S, 3)], "source_time_s": [round(start + t0, 3), round(start + t0 + WINDOW_S, 3)]}
        row.update(measure(rendered, src, margin))
        rows.append(row)
    ok = [r for r in rows if "lag_s" in r]
    return {
        **{k: v for k, v in item.items() if k != "path"},
        "file": label(ROOT, path, item.get("story_index"), item["variant"]),
        "sha256": sha256(path),
        "nominal_duration_s": round(duration, 6),
        "probe": info,
        "video_start_minus_audio_start_s": round(info["video_start_s"] - info["audio_start_s"], 6),
        "decoded_audio_duration_s": round(len(audio) / SR, 6),
        "decoded_audio_pcm_sha256_12": hashlib.sha256(audio.astype(np.float32).tobytes()).hexdigest()[:12],
        "windows": rows,
        "max_abs_lag_s": max(abs(r["lag_s"]) for r in ok) if ok else None,
        "min_peak_correlation": min(r["peak_correlation"] for r in ok) if ok else None,
    }


def seek_vs_linear(ffmpeg, source_path) -> dict:
    """Input-seek decoding of the source versus decoding linearly from 0 s (no seek)."""
    margin = int(MAX_LAG_S * SR)
    n = int(WINDOW_S * SR)
    s0 = 305.0
    linear = decode(ffmpeg, source_path, None, s0 + WINDOW_S + 2 * MAX_LAG_S)
    first = int(round((s0 - MAX_LAG_S) * SR))
    reference = linear[first : first + n + 2 * margin]
    seeked = decode(ffmpeg, source_path, s0, WINDOW_S)[:n]
    m = measure(seeked, reference, margin)
    identical = bool(np.array_equal(seeked, linear[int(round(s0 * SR)) : int(round(s0 * SR)) + n]))
    return {
        "window_s": [s0, s0 + WINDOW_S],
        "lag_s_seek_vs_linear": m["lag_s"],
        "peak_correlation": m["peak_correlation"],
        "samples_bit_identical": identical,
    }


def self_test(ffmpeg, source_path) -> list[dict]:
    """Known shifts on the real source: 'rendered' = source decoded at S + shift."""
    margin = int(MAX_LAG_S * SR)
    n = int(WINDOW_S * SR)
    out = []
    for s0 in (305.0, 3900.0):
        reference = decode(ffmpeg, source_path, s0 - MAX_LAG_S, WINDOW_S + 2 * MAX_LAG_S)[: n + 2 * margin]
        for shift in (0.0, 0.25, -0.125, 0.0105):
            fake = decode(ffmpeg, source_path, s0 + shift, WINDOW_S)[:n]
            m = measure(fake, reference, margin)
            out.append(
                {
                    "source_window_start_s": s0,
                    "known_shift_s": shift,
                    "measured_lag_s": m["lag_s"],
                    "error_samples_16k": int(round((m["lag_s"] - shift) * SR)),
                    "peak_correlation": m["peak_correlation"],
                }
            )
    return out


def delivery_dir(root: Path) -> Path:
    found = sorted((root / "outputs" / "deliveries").glob("*/manifest.json"))
    assert len(found) == 1, found
    return found[0].parent


def source_path_of(root: Path) -> Path:
    """Original recording, as recorded in the project's video.json (name not written to outputs)."""
    video = json.loads((root / "outputs" / FULL / "video.json").read_text(encoding="utf-8"))
    path = Path(video["source_path"])
    probe = json.loads((root / "outputs" / FULL / "media_probe.json").read_text(encoding="utf-8"))
    assert path.is_file() and path.stat().st_size == int(probe["format"]["size"]), "source recording missing or changed size"
    return path


def label(root: Path, path: Path, story_index: int | None, variant: str) -> str:
    """De-identified file label: delivered file names contain titles, so use the story index."""
    if story_index is None:
        return str(path.relative_to(root)).replace("\\", "/")
    sub = "video-biasa" if variant == "landscape" else "shorts"
    return f"outputs/deliveries/<delivery>/{sub}/<story {story_index:02d}>.mp4"


def items(root: Path) -> list[dict]:
    delivery = delivery_dir(root)
    manifest = json.loads((delivery / "manifest.json").read_text(encoding="utf-8"))
    result = []
    for index, story in enumerate(manifest["stories"], 1):
        for variant in ("landscape", "shorts"):
            entry = story["files"][variant]
            result.append(
                {
                    "group": "delivered",
                    "story_index": index,
                    "clip_id": story["clip_id"],
                    "variant": variant,
                    "path": str(delivery / entry["file"].replace("\\", "/")),
                    "manifest_sha256": entry["sha256"],
                    "source_start_s": story["source_start_s"],
                    "source_end_s": story["source_end_s"],
                    "interval_from": "deliveries manifest.json source_start_s/source_end_s",
                    "render_method": "pilot_export_pre_input_seek_change"
                    if story["clip_id"] == "clip-9c2ddfb59d97df48"
                    else (
                        "rendered_before_input_seek_change (preserved pair)"
                        if story["clip_id"] in PRESERVED_PRE_SEEK
                        else "rendered_after_input_seek_change (2 s preroll)"
                    ),
                }
            )
    pilot = root / "outputs" / PILOT / "exports"
    for mode, label in (("segment", "M0"), ("context", "M1"), ("context_glossary", "M2")):
        for folder in sorted((pilot / mode).iterdir()):
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            for name in ("clip.mp4", "clip_subbed.mp4"):
                result.append(
                    {
                        "group": "pilot_export",
                        "mode": label,
                        "clip_id": meta["clip"]["clip_id"],
                        "variant": name,
                        "path": str(folder / name),
                        "metadata_sha256": meta["output_sha256"].get(name),
                        "source_start_s": meta["clip"]["start_s"],
                        "source_end_s": meta["clip"]["end_s"],
                        "interval_from": "pilot export metadata.json clip.start_s/end_s",
                        "render_method": "pilot_export_pre_input_seek_change",
                    }
                )
    return result


def summarize(rows: list[dict]) -> dict:
    windows = [w for r in rows for w in r["windows"] if "lag_s" in w]
    lags = np.array([w["lag_s"] for w in windows])
    peaks = np.array([w["peak_correlation"] for w in windows])
    distinct_audio = {r["decoded_audio_pcm_sha256_12"] for r in rows}
    av = [r["video_start_minus_audio_start_s"] for r in rows]
    return {
        "files": len(rows),
        "distinct_decoded_audio_streams": len(distinct_audio),
        "max_abs_video_start_minus_audio_start_s": max(abs(x) for x in av) if av else None,
        "files_with_nonzero_video_start_offset": sum(abs(x) > 0 for x in av),
        "windows": len(windows),
        "max_abs_lag_s": float(np.max(np.abs(lags))) if len(lags) else None,
        "mean_lag_s": float(np.mean(lags)) if len(lags) else None,
        "windows_with_nonzero_lag": int(np.sum(lags != 0)),
        "windows_abs_lag_gt_1ms": int(np.sum(np.abs(lags) > 0.001)),
        "windows_abs_lag_gt_one_video_frame_16.7ms": int(np.sum(np.abs(lags) > 1 / 60)),
        "min_peak_correlation": float(np.min(peaks)) if len(peaks) else None,
        "median_peak_correlation": float(np.median(peaks)) if len(peaks) else None,
        "windows_peak_below_0.9": int(np.sum(peaks < 0.9)),
        "windows_peak_below_0.99": int(np.sum(peaks < 0.99)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    global ROOT
    ROOT = root
    ffmpeg, ffprobe = tools(root)
    source_path = source_path_of(root)
    video = json.loads((root / "outputs" / FULL / "video.json").read_text(encoding="utf-8"))
    rows = []
    for item in items(root):
        row = check_file(ffmpeg, ffprobe, source_path, item)
        expected = item.get("manifest_sha256") or item.get("metadata_sha256")
        row["sha256_matches_record"] = row["sha256"] == expected
        rows.append(row)
        w = row["windows"]
        print(
            row["group"], row.get("story_index", row.get("mode")), row["variant"],
            [(x["window"], x.get("lag_s"), x.get("peak_correlation")) for x in w], flush=True,
        )
    tests = self_test(ffmpeg, source_path)
    groups = {
        "all": rows,
        "delivered_18": [r for r in rows if r["group"] == "delivered"],
        "delivered_new_16": [r for r in rows if r["group"] == "delivered" and r["clip_id"] != "clip-9c2ddfb59d97df48"],
        "pilot_exports_6": [r for r in rows if r["group"] == "pilot_export"],
        "landscape_delivered": [r for r in rows if r["group"] == "delivered" and r["variant"] == "landscape"],
        "shorts_delivered": [r for r in rows if r["group"] == "delivered" and r["variant"] == "shorts"],
        "rendered_before_input_seek_change": [r for r in rows if "before" in r["render_method"] or "pilot" in r["render_method"]],
        "rendered_after_input_seek_change": [r for r in rows if "after" in r["render_method"]],
    }
    result = {
        "script": str(Path(__file__).resolve()),
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "source_file_name_sha256_record": video["source_sha256"],
        "source_path_note": "original recording = video.json source_path of the full-stream project (path not written here; size checked against media_probe.json)",
        "delivery_folder_note": "<delivery> = the single folder under outputs/deliveries that holds manifest.json; delivered file names are replaced by story indices (manifest order)",
        "method": {
            "audio": "FFmpeg decode to mono 16 kHz float32 (-ac 1 -ar 16000), same decoder/resampler for both sides",
            "window_s": WINDOW_S,
            "lag_search_s": [-MAX_LAG_S, MAX_LAG_S],
            "lag_resolution_s": 1 / SR,
            "windows": "start [0,8], middle [D/2-4, D/2+4], end [D-8.05, D-0.05] in clip time, D = source_end - source_start",
            "rendered_decode": "whole rendered audio stream decoded once, windows sliced by sample index",
            "source_decode": "input seek to S + t0 - 0.5 s, 9 s decoded",
            "statistic": "zero-mean normalised cross-correlation per lag (FFT numerator, cumulative-sum denominators)",
            "sign": "lag > 0: clip audio carries source content from later than nominal (audio early); lag < 0: audio late",
            "not_measured": "video-frame alignment, lip sync, subtitle timing relative to speech",
        },
        "self_test_known_shifts": tests,
        "self_test_seek_vs_linear_decode": seek_vs_linear(ffmpeg, source_path),
        "summary": {name: summarize(group) for name, group in groups.items()},
        "files": rows,
        "previous_single_check": {
            "file": str(root / "outputs" / "validation" / "real_audio_sync.json"),
            "content": json.loads((root / "outputs" / "validation" / "real_audio_sync.json").read_text(encoding="utf-8")),
        },
    }
    out = HERE / "sync_extended.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()

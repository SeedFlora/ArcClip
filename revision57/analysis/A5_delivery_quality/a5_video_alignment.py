"""A5 / supplementary to Task 5: frame-level video alignment of rendered files against the source.

The audio check (a5_sync_extended.py) measures the audio cut. This script checks
that the rendered VIDEO shows the source frames expected at the same clip times,
so that audio and video are both aligned with the source.

For each file and three window centres t_c (4 s, D/2, D-4.05 s; the centres of
the audio windows) it decodes 30 rendered frames from t_c-0.25 s and 90 source
frames from S+t_c-0.75 s with FFmpeg (-copyts + showinfo, so every frame's
presentation timestamp is known), crops the top 70 % of the picture (burned-in
subtitles excluded; for the vertical preset the sharp foreground band that holds
the full source frame), downscales to 96x38 grayscale, standardises each frame
(zero mean, unit variance; removes global luma offsets of the filter chains) and
finds the source frame shift k in [-30, +30] that minimises the mean absolute
difference. The result is expressed as a time offset

    delta = PTS(best-matching source frame) - (S + PTS(rendered frame))

in milliseconds (median over the 30 frames). Because the cut start S is not
always on the 60 fps source grid, a perfectly cut file has |delta| < 1 frame
(16.7 ms). delta > 0: the picture shows source content later than nominal
(video early); delta < 0: video late.

CPU only, read-only; writes video_alignment.json next to this script.
Run:  <PROJECT_ROOT>\\.venv\\Scripts\\python.exe a5_video_alignment.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 96, 38
FPS = 60
N_RENDER = 30
N_SOURCE = 90
MAX_K = 30
CROPS = {
    "source": "crop=1920:756:0:0",
    "landscape": "crop=1920:756:0:0",
    # Vertical preset: the full 1920x1080 frame is fitted to 1080x608 at rows 656-1263.
    "shorts": "crop=1080:425:0:656",
}


def frames(ffmpeg: Path, path: Path, start: float, count: int, crop: str) -> tuple[np.ndarray, list[float]]:
    cmd = [
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "info", "-copyts",
        "-ss", f"{start:.6f}", "-i", str(path), "-frames:v", str(count),
        "-vf", f"{crop},scale={W}:{H}:flags=area,format=gray,showinfo",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    done = subprocess.run(cmd, capture_output=True, check=True)
    stack = np.frombuffer(done.stdout, dtype=np.uint8).reshape(-1, H, W).astype(np.float64)
    pts = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", done.stderr.decode("utf-8", "replace"))]
    return stack, pts[: len(stack)]


def standardize(stack: np.ndarray) -> np.ndarray:
    mean = stack.mean(axis=(1, 2), keepdims=True)
    std = stack.std(axis=(1, 2), keepdims=True) + 1e-6
    return (stack - mean) / std


def align(rendered, r_pts, source, s_pts, clip_start) -> dict:
    raw_steps = np.abs(np.diff(source, axis=0)).mean(axis=(1, 2))
    rz, sz = standardize(rendered), standardize(source)
    n = len(rz)
    base = (len(sz) - n) // 2
    costs = {}
    for k in range(-MAX_K, MAX_K + 1):
        lo = base + k
        if 0 <= lo and lo + n <= len(sz):
            costs[k] = float(np.mean(np.abs(rz - sz[lo : lo + n])))
    best = min(costs, key=costs.get)

    def delta_ms(k):
        lo = base + k
        return 1000 * statistics.median(s_pts[lo + i] - (clip_start + r_pts[i]) for i in range(n))

    outside = [v for k, v in costs.items() if abs(k - best) > 2]
    adjacent = {k: costs[k] for k in (best - 1, best + 1) if k in costs}
    neighbour = min(adjacent, key=adjacent.get) if adjacent else None
    return {
        "best_shift_frames": best,
        "delta_ms_best": round(delta_ms(best), 2),
        "delta_ms_runner_up_adjacent": round(delta_ms(neighbour), 2) if neighbour is not None else None,
        "mad_best": round(costs[best], 5),
        "mad_runner_up_adjacent": round(adjacent[neighbour], 5) if neighbour is not None else None,
        "adjacent_margin_pct_of_best": round(100 * (adjacent[neighbour] - costs[best]) / costs[best], 1)
        if neighbour is not None
        else None,
        "mad_best_outside_2_frames": round(min(outside), 5) if outside else None,
        "distinct_match": bool(outside) and min(outside) > 1.5 * costs[best],
        "source_near_duplicate_frame_pairs_pct": round(100 * float(np.mean(raw_steps < 0.05)), 1),
        "first_rendered_pts_s": round(r_pts[0], 6),
        "first_source_pts_s": round(s_pts[0], 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    ffmpeg = root / ".tools" / "ffmpeg" / "ffmpeg-9.0.2-essentials_build" / "bin" / "ffmpeg.exe"
    video = json.loads((root / "outputs" / "video_e5d8005471cdccc8_850a0554" / "video.json").read_text(encoding="utf-8"))
    source = Path(video["source_path"])
    audio = json.loads((HERE / "sync_extended.json").read_text(encoding="utf-8"))
    delivery = next((root / "outputs" / "deliveries").glob("*/manifest.json")).parent
    manifest = json.loads((delivery / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for item in audio["files"]:
        if item["group"] == "delivered":
            entry = manifest["stories"][item["story_index"] - 1]["files"][item["variant"]]
            path = delivery / entry["file"].replace("\\", "/")
            assert entry["sha256"] == item["sha256"]
        else:
            path = root / item["file"]
        variant = item["variant"]
        crop = CROPS["shorts"] if variant == "shorts" else CROPS["landscape"]
        start, end = item["source_start_s"], item["source_end_s"]
        duration = end - start
        phase = 0.0 if abs(start * FPS - round(start * FPS)) < 1e-6 else round((start * FPS) % 1, 3)
        windows = []
        for name, centre in (("start", 4.0), ("middle", duration / 2), ("end", duration - 4.05)):
            r, r_pts = frames(ffmpeg, path, centre - N_RENDER / (2 * FPS), N_RENDER, crop)
            s, s_pts = frames(ffmpeg, source, start + centre - N_SOURCE / (2 * FPS), N_SOURCE, CROPS["source"])
            if len(r) < N_RENDER or len(s) < N_SOURCE or len(r_pts) < len(r) or len(s_pts) < len(s):
                windows.append({"window": name, "error": "short decode", "rendered_frames": len(r), "source_frames": len(s)})
                continue
            windows.append({"window": name, "centre_clip_time_s": round(centre, 3), **align(r, r_pts, s, s_pts, start)})
        ok = [w for w in windows if "delta_ms_best" in w]
        rows.append(
            {
                "group": item["group"],
                "story_index": item.get("story_index"),
                "mode": item.get("mode"),
                "clip_id": item["clip_id"],
                "variant": variant,
                "file": item["file"],
                "render_method": item["render_method"],
                "video_start_s_probe": item["probe"]["video_start_s"],
                "cut_start_subframe_phase": phase,
                "windows": windows,
                "max_abs_delta_ms": max(abs(w["delta_ms_best"]) for w in ok) if ok else None,
            }
        )
        print(item["group"], item.get("story_index", item.get("mode")), variant, "phase", phase,
              [(w["window"], w.get("delta_ms_best"), w.get("delta_ms_runner_up_adjacent"), w.get("adjacent_margin_pct_of_best"), w.get("distinct_match")) for w in windows], flush=True)
    all_w = [w for r in rows for w in r["windows"] if "delta_ms_best" in w]
    deltas = [w["delta_ms_best"] for w in all_w]
    aligned_cut = [w for r in rows if r["cut_start_subframe_phase"] == 0 for w in r["windows"] if "delta_ms_best" in w]
    result = {
        "script": str(Path(__file__).resolve()),
        "method": {
            "frames": f"{N_RENDER} rendered vs {N_SOURCE} source frames per window, top-70% crop, {W}x{H} grayscale, per-frame standardised, mean absolute difference",
            "timestamps": "FFmpeg -copyts with showinfo; delta = PTS(best source frame) - (source_start + PTS(rendered frame)), median over frames",
            "shift_search_frames": [-MAX_K, MAX_K],
            "crops": CROPS,
            "distinct_match_rule": "best MAD more than 2 frames away > 1.5 x best MAD",
            "cut_start_subframe_phase": "frac(source_start_s * 60); 0 = cut on a source frame boundary",
            "limit": "picture-content alignment to the source; not a perceptual lip-sync test",
        },
        "summary": {
            "files": len(rows),
            "windows": len(all_w),
            "windows_distinct_match": sum(w["distinct_match"] for w in all_w),
            "max_abs_delta_ms": max(abs(d) for d in deltas),
            "windows_abs_delta_le_8.4ms": sum(abs(d) <= 8.4 for d in deltas),
            "windows_abs_delta_le_16.7ms": sum(abs(d) <= 16.7 for d in deltas),
            "windows_abs_delta_gt_16.7ms": sum(abs(d) > 16.7 for d in deltas),
            "frame_aligned_cut_windows": len(aligned_cut),
            "frame_aligned_cut_max_abs_delta_ms": max((abs(w["delta_ms_best"]) for w in aligned_cut), default=None),
            "delta_ms_values": sorted(set(round(d, 1) for d in deltas)),
        },
        "files": rows,
    }
    (HERE / "video_alignment.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()

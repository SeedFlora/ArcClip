#!/usr/bin/env python
"""Re-render the paper's delivery-variant figure without third-party imagery.

The delivered ASS files of one curated full-stream story (cue: the unedited automatic
M1 line shown in the original figure) are burned by the pipeline's own
render_youtube_variant() onto a synthetic 1920x1080, 60 fps test clip (gradient, grid
and a "synthetic test frame" label, silent audio). Frames at t = 0.6 s are written as
JPEGs for the paper. Layout, font sizes, outline, line breaks and the vertical
blurred-background composition are therefore those of the delivery code; only the
picture is replaced.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from vtubeclip.media import executable, render_youtube_variant

HERE = Path(__file__).resolve().parent
CLIP = Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554\exports_reviewed\context\clip-20fea4ac5fc44118")
OUT = Path(r"<PROJECT_ROOT>\paper\figures")
FONT = "C\\:/Windows/Fonts/arialbd.ttf"


def main() -> int:
    work = HERE / "work"
    work.mkdir(parents=True, exist_ok=True)
    src = work / "synthetic_source.mp4"
    vf = (
        "gradients=s=1920x1080:c0=0x1f2a44:c1=0x52648f:c2=0x9aa4c4:x0=0:y0=0:x1=1920:y1=1080:"
        "nb_colors=3:duration=3:rate=60:speed=0,"
        "drawgrid=w=160:h=160:t=2:c=white@0.25,"
        "drawbox=x=660:y=240:w=600:h=520:c=white@0.35:t=fill,"
        f"drawtext=fontfile='{FONT}':text='SYNTHETIC TEST FRAME':fontsize=64:fontcolor=white@0.9:"
        "x=(w-text_w)/2:y=470"
    )
    subprocess.run([executable("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", vf, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(src)], check=True)
    record = {"source": str(src), "ass": {}, "frames": {}}
    for preset, ass_name, jpg in (("landscape", "subtitles.youtube_landscape.ass", "synthetic_landscape.jpg"),
                                  ("shorts", "subtitles.youtube_shorts.ass", "synthetic_shorts.jpg")):
        ass = work / ass_name
        shutil.copyfile(CLIP / ass_name, ass)
        record["ass"][preset] = hashlib.sha256(ass.read_bytes()).hexdigest()
        video = render_youtube_variant(src, ass, work / f"{preset}.mp4", preset=preset)
        frame = OUT / jpg
        subprocess.run([executable("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", "0.6", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(frame)], check=True)
        record["frames"][preset] = {"path": str(frame), "sha256": hashlib.sha256(frame.read_bytes()).hexdigest()}
    (HERE / "synthetic_frames.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

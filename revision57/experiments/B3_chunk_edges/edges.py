#!/usr/bin/env python
"""Chunk-edge check for the full-stream ASR (revision 57, reviewer comment 7).

The stream was transcribed in deterministic 900 s chunks. Around each of the eight
internal edges (900 k s, k = 1..8) this script re-transcribes a 60 s window in one
pass with the identical faster-whisper configuration and compares it with the
chunked transcript over the same window. Eight control windows centred on chunk
midpoints (900 k - 450 s) receive the same treatment, so the edge-minus-control
difference separates the effect of a chunk boundary from the effect of
re-transcribing a short window.

Agreement is measured as a character-level disagreement rate, CER(chunked, single
pass), after Unicode NFKC normalisation and removal of whitespace and punctuation
(the protocol's CER normalisation). Neither side is a reference transcript: the
number measures consistency between two automatic transcripts, not accuracy.
The +-5 s neighbourhood of each window centre is reported separately.

Run with the project venv on the GPU:  python edges.py
"""
from __future__ import annotations

import json
import time
import unicodedata
import wave
from pathlib import Path

import jiwer
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554")
AUDIO = PROJECT / "audio_16k.wav"
TRANSCRIPT = PROJECT / "transcript.json"
HALF = 30.0
NEAR = 5.0


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def read_window(path: Path, start_s: float, end_s: float) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        assert sr == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        wf.setpos(int(start_s * sr))
        frames = wf.readframes(int((end_s - start_s) * sr))
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def text_in(segments: list[dict], lo: float, hi: float) -> str:
    """Concatenate segments whose midpoint lies in [lo, hi)."""
    return "".join(s["text"] for s in segments if lo <= (s["start"] + s["end"]) / 2 < hi)


def disagreement(a: str, b: str) -> dict:
    na, nb = normalise(a), normalise(b)
    if not na and not nb:
        return {"cer": 0.0, "chars_chunked": 0, "chars_single": 0}
    if not nb:
        return {"cer": None, "chars_chunked": len(na), "chars_single": 0}
    return {"cer": jiwer.cer(nb, na), "chars_chunked": len(na), "chars_single": len(nb)}


def main() -> int:
    from vtubeclip.runtime import register_windows_dlls

    register_windows_dlls()
    from faster_whisper import WhisperModel

    tr = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    cfg = tr["metadata"]["config"]
    model_path = Path(r"<PROJECT_ROOT>\models\asr\models--Systran--faster-whisper-medium\snapshots") / \
        tr["metadata"]["model_snapshot_revision"]
    chunked = [{"start": s["start_s"], "end": s["end_s"], "text": s["text_ja"],
                "flags": s.get("review_flags") or [], "id": s["segment_id"]} for s in tr["segments"]]
    duration = tr["duration_s"]
    chunk = float(cfg["chunk_seconds"])
    edges = [chunk * k for k in range(1, int(duration // chunk) + 1) if chunk * k < duration - HALF]
    controls = [e - chunk / 2 for e in edges]

    t0 = time.perf_counter()
    model = WhisperModel(str(model_path), device=cfg["device"], compute_type=cfg["compute_type"],
                         local_files_only=True)
    load_s = time.perf_counter() - t0
    rows = []
    for kind, centres in (("edge", edges), ("control", controls)):
        for c in centres:
            lo, hi = c - HALF, c + HALF
            audio = read_window(AUDIO, lo, hi)
            t1 = time.perf_counter()
            segs, _info = model.transcribe(audio, language=cfg["language"], task=cfg["task"],
                                           beam_size=cfg["beam_size"], vad_filter=cfg["vad_filter"],
                                           word_timestamps=cfg["word_timestamps"])
            single = [{"start": s.start + lo, "end": s.end + lo, "text": s.text} for s in segs]
            asr_s = time.perf_counter() - t1
            near_lo, near_hi = c - NEAR, c + NEAR
            row = {
                "kind": kind, "centre_s": c, "window": [lo, hi], "asr_wall_s": asr_s,
                "window_full": disagreement(text_in(chunked, lo, hi), text_in(single, lo, hi)),
                "near_centre": disagreement(text_in(chunked, near_lo, near_hi), text_in(single, near_lo, near_hi)),
                "chunked_segments": sum(lo <= (s["start"] + s["end"]) / 2 < hi for s in chunked),
                "single_segments": len(single),
                "chunked_flags_near": sorted({f for s in chunked if near_lo <= (s["start"] + s["end"]) / 2 < near_hi
                                              for f in s["flags"]}),
                "chunked_segments_touching_centre": [
                    {"id": s["id"], "start": s["start"], "end": s["end"], "flags": s["flags"]}
                    for s in chunked if abs(s["start"] - c) <= 0.25 or abs(s["end"] - c) <= 0.25
                    or (s["start"] < c < s["end"])],
                "single_segment_spans_centre": any(s["start"] < c < s["end"] for s in single),
            }
            rows.append(row)
            print(kind, c, row["window_full"], row["near_centre"], flush=True)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    summary = {
        "model_load_s": load_s,
        "config": cfg,
        "edges_s": edges,
        "controls_s": controls,
        "mean_cer_window": {k: mean([r["window_full"]["cer"] for r in rows if r["kind"] == k]) for k in ("edge", "control")},
        "mean_cer_near": {k: mean([r["near_centre"]["cer"] for r in rows if r["kind"] == k]) for k in ("edge", "control")},
        "note": "CER between two automatic transcripts (chunked vs single-pass 60 s window); not an accuracy metric.",
    }
    (HERE / "chunk_edges_result.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False,
                                                             indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A5 / Task 6: ASR behaviour at the internal 900 s chunk edges of the full-stream run.

No new ASR. Reads the stored transcript (transcript.json), the per-chunk raw
faster-whisper outputs (asr_work/worker_jobs/*/raw.json, mapped to chunks via
request.json), and the 16 kHz ASR input (audio_16k.wav) for a signal-energy
context measure. For every internal edge E (chunk starts after 0 s) it lists all
segments overlapping [E-5 s, E+5 s] with their flags and timing, the gap across
the edge, overlaps, and text duplication across the edge (exact match and
difflib ratio of the stripped Japanese texts; texts themselves are not written,
only lengths and short SHA-256 prefixes).

Also reports which delivered clips lie near an edge.
Read-only; writes chunk_edges.json next to this script.
Run:  py -3 a5_chunk_edges.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = "video_e5d8005471cdccc8_850a0554"
RADIUS_S = 5.0
FLAG_EDGE_S = 0.25  # asr.py: chunk_boundary_review when within 0.25 s of an internal chunk edge
COMPARE_N = 3


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def h12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def longest_common_substring(a: str, b: str) -> int:
    m = SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return m.size


def rms_dbfs(wav_path: Path, start: float, end: float) -> float | None:
    with wave.open(str(wav_path), "rb") as w:
        rate, width = w.getframerate(), w.getsampwidth()
        assert width == 2 and w.getnchannels() == 1
        first = max(0, int(round(start * rate)))
        last = min(w.getnframes(), int(round(end * rate)))
        if last <= first:
            return None
        w.setpos(first)
        data = w.readframes(last - first)
    import array

    samples = array.array("h", data)
    if not samples:
        return None
    mean_sq = sum(x * x for x in samples) / len(samples)
    return round(20 * math.log10(math.sqrt(mean_sq) / 32768), 2) if mean_sq > 0 else float("-inf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    project = root / "outputs" / FULL
    transcript_path = project / "transcript.json"
    transcript = read(transcript_path)
    segments = transcript["segments"]
    chunks = transcript["metadata"]["chunks"]
    duration = transcript["duration_s"]

    # Raw worker outputs, mapped to chunk index through the request's audio file name.
    raw_by_chunk = {}
    for job in (project / "asr_work" / "worker_jobs").iterdir():
        request = read(job / "request.json")
        index = int(Path(request["audio_path"]).stem.split("-")[1])
        raw_by_chunk[index] = {"job": job.name, "raw": read(job / "raw.json")}
    assert sorted(raw_by_chunk) == [c["index"] for c in chunks]

    # Assign transcript segments to chunks in emission order (asr.py appends chunk by chunk).
    owner, cursor = {}, 0
    for c in chunks:
        raw_segments = raw_by_chunk[c["index"]]["raw"]["segments"]
        for k, raw in enumerate(raw_segments):
            seg = segments[cursor]
            assert c["start_s"] - 1e-6 <= seg["start_s"] and seg["end_s"] <= c["start_s"] + c["duration_s"] + 1e-6
            owner[seg["segment_id"]] = (c["index"], k, raw)
            cursor += 1
    assert cursor == len(segments)

    wav = project / "audio_16k.wav"
    edges = [c["start_s"] for c in chunks if c["start_s"] > 0]
    by_chunk = {}
    for seg in segments:
        by_chunk.setdefault(owner[seg["segment_id"]][0], []).append(seg)

    def seg_row(seg, edge):
        index, k, raw = owner[seg["segment_id"]]
        words = seg.get("words") or []
        return {
            "segment_id": seg["segment_id"],
            "chunk_index": index,
            "index_in_chunk": k,
            "start_s": seg["start_s"],
            "end_s": seg["end_s"],
            "duration_s": round(seg["end_s"] - seg["start_s"], 3),
            "start_minus_edge_s": round(seg["start_s"] - edge, 3),
            "end_minus_edge_s": round(seg["end_s"] - edge, 3),
            "review_flags": seg["review_flags"],
            "no_speech_prob": seg.get("no_speech_prob"),
            "avg_logprob": seg.get("avg_logprob"),
            "compression_ratio_raw": raw.get("compression_ratio"),
            "raw_start_in_chunk_s": raw.get("start"),
            "raw_end_in_chunk_s": raw.get("end"),
            "word_count": len(words),
            "first_word_start_minus_edge_s": round(words[0]["start_s"] - edge, 3) if words else None,
            "last_word_end_minus_edge_s": round(words[-1]["end_s"] - edge, 3) if words else None,
            "text_chars": len(seg["text_ja"].strip()),
            "text_sha256_12": h12(seg["text_ja"].strip()),
        }

    results = []
    for edge in edges:
        before_chunk = next(c["index"] for c in chunks if abs(c["start_s"] + c["duration_s"] - edge) < 1e-6)
        after_chunk = next(c["index"] for c in chunks if abs(c["start_s"] - edge) < 1e-6)
        before = by_chunk.get(before_chunk, [])
        after = by_chunk.get(after_chunk, [])
        window = [s for s in segments if s["start_s"] < edge + RADIUS_S and s["end_s"] > edge - RADIUS_S]
        last_before, first_after = before[-1], after[0]
        crossing = [s for s in segments if s["start_s"] < edge < s["end_s"]]
        overlap_s = max(0.0, last_before["end_s"] - first_after["start_s"])
        # Duplication across the edge.
        tail = before[-COMPARE_N:]
        head = after[:COMPARE_N]
        comparisons = []
        for a in tail:
            for b in head:
                ta, tb = a["text_ja"].strip(), b["text_ja"].strip()
                comparisons.append(
                    {
                        "before_segment_id": a["segment_id"],
                        "after_segment_id": b["segment_id"],
                        "exact_match": bool(ta) and ta == tb,
                        "similarity_ratio": round(SequenceMatcher(None, ta, tb).ratio(), 3),
                        "longest_common_substring_chars": longest_common_substring(ta, tb),
                        "chars_before": len(ta),
                        "chars_after": len(tb),
                    }
                )
        best = max(comparisons, key=lambda c: c["similarity_ratio"]) if comparisons else None
        results.append(
            {
                "edge_s": edge,
                "chunk_before": before_chunk,
                "chunk_after": after_chunk,
                "segments_within_5s": [seg_row(s, edge) for s in window],
                "segments_within_5s_count": len(window),
                "segments_crossing_edge": len(crossing),
                "last_segment_before_edge": seg_row(last_before, edge),
                "first_segment_after_edge": seg_row(first_after, edge),
                "gap_across_edge_s": round(first_after["start_s"] - last_before["end_s"], 3),
                "silence_before_edge_s": round(edge - last_before["end_s"], 3),
                "silence_after_edge_s": round(first_after["start_s"] - edge, 3),
                "overlap_across_edge_s": round(overlap_s, 3),
                "chunk_boundary_review_flags_in_window": sum("chunk_boundary_review" in s["review_flags"] for s in window),
                "segments_touching_edge_within_0.25s": sum(
                    (abs(s["end_s"] - edge) <= FLAG_EDGE_S) or (abs(s["start_s"] - edge) <= FLAG_EDGE_S) for s in window
                ),
                "duplication": {
                    "compared": f"last {COMPARE_N} segments before vs first {COMPARE_N} after the edge",
                    "any_exact_duplicate": any(c["exact_match"] for c in comparisons),
                    "max_similarity_ratio": best["similarity_ratio"] if best else None,
                    "max_similarity_pair": [best["before_segment_id"], best["after_segment_id"]] if best else None,
                    "max_longest_common_substring_chars": max((c["longest_common_substring_chars"] for c in comparisons), default=None),
                    "pairs": comparisons,
                },
                "audio_energy_context_dbfs": {
                    "note": "RMS of the 16 kHz ASR input; music and speech are not distinguished",
                    "edge_minus_1s_to_edge": rms_dbfs(wav, edge - 1.0, edge),
                    "edge_to_edge_plus_1s": rms_dbfs(wav, edge, edge + 1.0),
                    "edge_minus_0.25s_to_plus_0.25s": rms_dbfs(wav, edge - 0.25, edge + 0.25),
                },
            }
        )

    flagged = [
        {
            "segment_id": s["segment_id"],
            "start_s": s["start_s"],
            "end_s": s["end_s"],
            "nearest_edge_s": min(edges, key=lambda e: min(abs(s["start_s"] - e), abs(s["end_s"] - e))),
            "flags": s["review_flags"],
        }
        for s in segments
        if "chunk_boundary_review" in s["review_flags"]
    ]
    manifest = read(next((root / "outputs" / "deliveries").glob("*/manifest.json")))
    clip_distance = []
    for story in manifest["stories"]:
        a, b = story["source_start_s"], story["source_end_s"]
        nearest = min(edges, key=lambda e: 0 if a <= e <= b else min(abs(a - e), abs(b - e)))
        dist = 0 if a <= nearest <= b else round(min(abs(a - nearest), abs(b - nearest)), 3)
        clip_distance.append({"clip_id": story["clip_id"], "source_interval_s": [a, b], "nearest_edge_s": nearest, "distance_s": dist, "contains_edge": dist == 0})

    summary = {
        "internal_edges": len(edges),
        "edges_s": edges,
        "segments_total": len(segments),
        "segments_crossing_any_edge": sum(r["segments_crossing_edge"] for r in results),
        "max_overlap_across_edge_s": max(r["overlap_across_edge_s"] for r in results),
        "edges_with_exact_duplicate_text": sum(r["duplication"]["any_exact_duplicate"] for r in results),
        "max_cross_edge_similarity_ratio": max(r["duplication"]["max_similarity_ratio"] for r in results),
        "gap_across_edge_s_by_edge": {str(r["edge_s"]): r["gap_across_edge_s"] for r in results},
        "min_gap_across_edge_s": min(r["gap_across_edge_s"] for r in results),
        "max_gap_across_edge_s": max(r["gap_across_edge_s"] for r in results),
        "edges_with_segment_within_0.25s": sum(r["segments_touching_edge_within_0.25s"] > 0 for r in results),
        "chunk_boundary_review_flags_total": len(flagged),
        "chunk_boundary_review_flags_by_edge": {
            str(e): sum(f["nearest_edge_s"] == e for f in flagged) for e in edges
        },
        "delivered_clips_containing_an_edge": sum(c["contains_edge"] for c in clip_distance),
        "delivered_clips_within_5s_of_an_edge": sum(c["distance_s"] <= RADIUS_S for c in clip_distance),
    }
    result = {
        "script": str(Path(__file__).resolve()),
        "transcript_json": str(transcript_path),
        "transcript_sha256": hashlib.sha256(transcript_path.read_bytes()).hexdigest(),
        "asr_rules_from_code": {
            "chunking": "asr.chunk_wav: contiguous, non-overlapping 900 s chunks; no audio overlap or cross-chunk merging",
            "chunk_boundary_review": "flag if (chunk offset > 0 and raw start < 0.25 s) or (not the last chunk and raw end > chunk duration - 0.25 s)",
            "cross_chunk_duplicate": "if the first segment of a chunk has the same stripped text as the last segment of the previous chunk, it gets suspicious_repetition",
            "timestamps": "segment times clamped to [chunk start, chunk end]; a segment can never cross an edge",
        },
        "note_on_task_text": "The task text lists edges 900..6300 s; chunk 8 starts at 7200 s (duration 226.07 s), so 7200 s is also an internal edge and is included.",
        "chunks": [{k: c[k] for k in ("index", "start_s", "duration_s", "sha256")} | {"raw_segments": len(raw_by_chunk[c["index"]]["raw"]["segments"]), "worker_job": raw_by_chunk[c["index"]]["job"], "duration_after_vad_s": raw_by_chunk[c["index"]]["raw"].get("duration_after_vad_s")} for c in chunks],
        "summary": summary,
        "edges": results,
        "chunk_boundary_review_segments": flagged,
        "delivered_clip_distance_to_edges": clip_distance,
        "source_duration_s": duration,
    }
    out = HERE / "chunk_edges.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for r in results:
        print(r["edge_s"], "n", r["segments_within_5s_count"], "gap", r["gap_across_edge_s"], "before", r["silence_before_edge_s"], "after", r["silence_after_edge_s"],
              "dup", r["duplication"]["any_exact_duplicate"], r["duplication"]["max_similarity_ratio"], r["duplication"]["max_longest_common_substring_chars"],
              "flags", [(x["segment_id"][-8:], x["review_flags"], x["start_minus_edge_s"], x["end_minus_edge_s"]) for x in r["segments_within_5s"]],
              "energy", r["audio_energy_context_dbfs"]["edge_minus_1s_to_edge"], r["audio_energy_context_dbfs"]["edge_to_edge_plus_1s"])
    print(flagged)
    print(clip_distance)


if __name__ == "__main__":
    main()

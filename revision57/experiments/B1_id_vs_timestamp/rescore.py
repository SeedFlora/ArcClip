#!/usr/bin/env python
"""Re-score B1 results with an unambiguous rule set for timestamp references (no model calls).

A time that falls on the junction of two touching utterances (68% of adjacent pairs touch exactly)
can name either of them. ablation.py resolved such times by the nearest utterance midpoint, which
can map a setup time on a junction to the preceding utterance and penalise the TS condition. This
script reports two scores for TS:

  canonical : a start time names the utterance starting there, an end time the utterance ending there,
              an anchor or evidence time the utterance starting there, else the utterance containing it,
              else the utterance ending there (each within TAU);
  lenient   : every admissible reading is tried (start: an utterance starting, or following one ending,
              within TAU; end: an utterance ending, or preceding one starting, within TAU; anchors and
              evidence: any utterance whose span +- TAU contains the time), and the candidate counts as
              valid if any reading satisfies the rules. This is an upper bound for TS.

ID candidates are re-scored with the same rules (identifiers are unambiguous). The rules are those of
Eq. (1) with a < p, evidence {a,p} subset of E subset of [s,e] without duplicates, and 30-90 s.

Usage (project venv): python rescore.py run_qwen3_4b [run_qwen3_8b ...]
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

from vtubeclip.config import load_config
from vtubeclip.highlights import HighlightResponse, chunk_highlight_segments
from vtubeclip.llm import payload_budget, read_prompt
from vtubeclip.schemas import Transcript

HERE = Path(__file__).resolve().parent
TRANSCRIPT = Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554\transcript.json")
TAU = 0.5
EPS = 1e-6



def recorded_budget() -> int:
    """Chunk budget recorded by the ablation run (the selection prompt has since changed to v6,
    so recomputing the budget from the current prompt would build different chunks)."""
    import json as _json
    from pathlib import Path as _Path
    here = _Path(__file__).resolve().parent
    budgets = {_json.loads((here / r / "meta.json").read_text(encoding="utf-8"))["budget_tokens"]
               for r in ("run_qwen3_4b", "run_qwen3_8b")}
    assert len(budgets) == 1, budgets
    return budgets.pop()

def valid(s, a, p, e, ev, starts, ends):
    if None in (s, a, p, e) or None in ev or e < s:
        return False, {"order": False, "evidence": False, "duration": None}
    order = s <= a < p <= e
    evidence = {a, p} <= set(ev) and len(set(ev)) == len(ev) and all(s <= x <= e for x in ev)
    duration = max(ends[s : e + 1]) - starts[s]
    ok_d = 30.0 <= duration <= 90.0
    return order and evidence and ok_d, {"order": order, "evidence": evidence, "duration": duration}


def ts_sets(chunk, cand):
    o = chunk[0].start_s
    st = [x.start_s - o for x in chunk]
    en = [x.end_s - o for x in chunk]
    n = len(chunk)

    def starts_at(t):
        return [k for k in range(n) if abs(st[k] - t) <= TAU]

    def ends_at(t):
        return [k for k in range(n) if abs(en[k] - t) <= TAU]

    def containing(t):
        return [k for k in range(n) if st[k] - TAU <= t <= en[k] + TAU]

    def canonical_anchor(t):
        exact_start = [k for k in range(n) if abs(st[k] - t) <= EPS]
        if exact_start:
            return exact_start[0]
        inside = [k for k in range(n) if st[k] < t < en[k]]
        if inside:
            return inside[0]
        exact_end = [k for k in range(n) if abs(en[k] - t) <= EPS]
        if exact_end:
            return exact_end[0]
        near = containing(t)
        return min(near, key=lambda k: min(abs(st[k] - t), abs(en[k] - t))) if near else None

    def nearest(values, t):
        k = min(range(n), key=lambda i: abs(values[i] - t))
        return k if abs(values[k] - t) <= TAU else None

    canonical = (nearest(st, cand["start_s"]), canonical_anchor(cand["setup_s"]),
                 canonical_anchor(cand["payoff_s"]), nearest(en, cand["end_s"]),
                 [canonical_anchor(t) for t in cand["evidence_times_s"]])
    lenient_s = sorted(set(starts_at(cand["start_s"])) | {k + 1 for k in ends_at(cand["start_s"]) if k + 1 < n})
    lenient_e = sorted(set(ends_at(cand["end_s"])) | {k - 1 for k in starts_at(cand["end_s"]) if k >= 1})
    lenient = (lenient_s, containing(cand["setup_s"]), containing(cand["payoff_s"]), lenient_e,
               [containing(t) for t in cand["evidence_times_s"]])
    return canonical, lenient, st, en


def main(runs: list[str]) -> int:
    cfg = load_config("research")
    transcript = Transcript.model_validate_json(TRANSCRIPT.read_text(encoding="utf-8"))
    chunks = chunk_highlight_segments(
        transcript.segments, recorded_budget(), cfg.highlight, overlap=3
    )
    out = {}
    for run in runs:
        rows = [json.loads(line) for line in (HERE / run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        res = {}
        for cond in ("ID", "TS"):
            stats = {"requests": 0, "schema_ok": 0, "candidates": 0, "refs_ok": 0, "order_ok": 0, "evidence_ok": 0,
                     "duration_ok": 0, "valid": 0, "chunks_with_valid": 0, "evidence_refs": 0,
                     "evidence_refs_in_span": 0}
            if cond == "TS":
                stats.update(lenient_valid=0, lenient_chunks_with_valid=0, lenient_order_ok=0, lenient_evidence_ok=0)
            for r in (x for x in rows if x["condition"] == cond):
                stats["requests"] += 1
                stats["schema_ok"] += bool(r["schema_ok"])
                chunk = chunks[r["chunk"]]
                any_valid = any_lenient = False
                for c in r["candidates"]:
                    cand = c["candidate"]
                    stats["candidates"] += 1
                    if cond == "ID":
                        idx = {seg.segment_id: k for k, seg in enumerate(chunk)}
                        st = [x.start_s for x in chunk]
                        en = [x.end_s for x in chunk]
                        s, a, p, e = (idx.get(cand[k]) for k in ("start_segment_id", "setup_segment_id",
                                                                  "payoff_segment_id", "end_segment_id"))
                        ev = [idx.get(x) for x in cand["evidence_segment_ids"]]
                    else:
                        (s, a, p, e, ev), lenient, st, en = ts_sets(chunk, cand)
                    refs = None not in (s, a, p, e) and None not in ev
                    ok, parts = valid(s, a, p, e, ev, st, en)
                    stats["refs_ok"] += refs
                    stats["order_ok"] += bool(parts["order"])
                    stats["evidence_ok"] += bool(parts["evidence"])
                    stats["duration_ok"] += parts["duration"] is not None and 30.0 <= parts["duration"] <= 90.0
                    stats["valid"] += ok
                    stats["evidence_refs"] += len(ev)
                    stats["evidence_refs_in_span"] += sum(
                        x is not None and s is not None and e is not None and s <= x <= e for x in ev)
                    any_valid |= ok
                    if cond == "TS":
                        ls, la, lp, le, lev = lenient
                        best = {"valid": False, "order": False, "evidence": False}
                        for combo in itertools.product(ls or [None], la or [None], lp or [None], le or [None],
                                                       *[x or [None] for x in lev]):
                            okl, pl = valid(combo[0], combo[1], combo[2], combo[3], list(combo[4:]), st, en)
                            best["valid"] |= okl
                            best["order"] |= bool(pl["order"])
                            best["evidence"] |= bool(pl["order"] and pl["evidence"])
                            if best["valid"]:
                                break
                        stats["lenient_valid"] += best["valid"]
                        stats["lenient_order_ok"] += best["order"]
                        stats["lenient_evidence_ok"] += best["evidence"]
                        any_lenient |= best["valid"]
                stats["chunks_with_valid"] += any_valid
                if cond == "TS":
                    stats["lenient_chunks_with_valid"] += any_lenient
            res[cond] = stats
        out[run] = res
    (HERE / "rescored.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

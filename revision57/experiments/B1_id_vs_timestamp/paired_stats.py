#!/usr/bin/env python
"""Chunk-level paired comparison and anchor diagnostics for the B1 ablation (no model calls).

Writes paired_stats.json with, per model:
  * chunks with a valid arc under ID, TS canonical and TS lenient, the discordant pairs (b, c)
    and the exact two-sided McNemar p-value (binomial test on b + c discordant chunks);
  * how many candidates place the setup on the start and the payoff on the end (anchors = boundaries);
  * TS candidates whose raw times are ordered (start <= setup <= payoff <= end) and cite evidence times
    inside [start, end], and how many canonical ordering failures arise from a payoff (or setup) time
    lying on a junction of touching utterances.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rescore  # noqa: E402  (reuses the exact scoring rules)

from vtubeclip.config import load_config  # noqa: E402
from vtubeclip.highlights import HighlightResponse, chunk_highlight_segments  # noqa: E402
from vtubeclip.llm import payload_budget, read_prompt  # noqa: E402
from vtubeclip.schemas import Transcript  # noqa: E402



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

def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> int:
    cfg = load_config("research")
    transcript = Transcript.model_validate_json(rescore.TRANSCRIPT.read_text(encoding="utf-8"))
    chunks = chunk_highlight_segments(
        transcript.segments, recorded_budget(), cfg.highlight, overlap=3
    )
    out = {}
    for run in ("run_qwen3_4b", "run_qwen3_8b"):
        rows = [json.loads(x) for x in (HERE / run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        per_chunk = {"ID": {}, "TS": {}, "TSL": {}}
        anchors = {"ID": [0, 0], "TS": [0, 0]}
        valid_id_anchor_boundary = [0, 0]
        ts_raw_ordered = ts_raw_ev_inside = ts_n = 0
        junction_failures = canonical_order_failures = 0
        for r in rows:
            chunk = chunks[r["chunk"]]
            cond = r["condition"]
            ok_any = ok_len = False
            for c in r["candidates"]:
                cand = c["candidate"]
                if cond == "ID":
                    idx = {seg.segment_id: k for k, seg in enumerate(chunk)}
                    st = [x.start_s for x in chunk]
                    en = [x.end_s for x in chunk]
                    s, a, p, e = (idx.get(cand[k]) for k in ("start_segment_id", "setup_segment_id",
                                                              "payoff_segment_id", "end_segment_id"))
                    ev = [idx.get(x) for x in cand["evidence_segment_ids"]]
                    same = cand["setup_segment_id"] == cand["start_segment_id"] and \
                        cand["payoff_segment_id"] == cand["end_segment_id"]
                    anchors["ID"][0] += same
                    anchors["ID"][1] += 1
                    ok, _ = rescore.valid(s, a, p, e, ev, st, en)
                    if ok:
                        valid_id_anchor_boundary[0] += same
                        valid_id_anchor_boundary[1] += 1
                    ok_any |= ok
                else:
                    (s, a, p, e, ev), lenient, st, en = rescore.ts_sets(chunk, cand)
                    ts_n += 1
                    same = abs(cand["setup_s"] - cand["start_s"]) < 1e-6 and abs(cand["payoff_s"] - cand["end_s"]) < 1e-6
                    anchors["TS"][0] += same
                    anchors["TS"][1] += 1
                    raw = (cand["start_s"], cand["setup_s"], cand["payoff_s"], cand["end_s"])
                    ts_raw_ordered += raw[0] <= raw[1] <= raw[2] <= raw[3]
                    ts_raw_ev_inside += all(raw[0] - 1e-6 <= t <= raw[3] + 1e-6 for t in cand["evidence_times_s"])
                    ok, parts = rescore.valid(s, a, p, e, ev, st, en)
                    ok_any |= ok
                    if None not in (s, a, p, e) and not parts["order"]:
                        canonical_order_failures += 1
                        o = chunk[0].start_s
                        starts = [x.start_s - o for x in chunk]
                        ends = [x.end_s - o for x in chunk]
                        on_junction = any(abs(cand["payoff_s"] - ends[k]) < 1e-6 and k + 1 < len(chunk)
                                          and abs(starts[k + 1] - ends[k]) < 1e-6 for k in range(len(chunk))) or \
                            any(abs(cand["setup_s"] - ends[k]) < 1e-6 and k + 1 < len(chunk)
                                and abs(starts[k + 1] - ends[k]) < 1e-6 for k in range(len(chunk)))
                        junction_failures += on_junction
                    import itertools
                    ls, la, lp, le, lev = lenient
                    for combo in itertools.product(ls or [None], la or [None], lp or [None], le or [None],
                                                   *[x or [None] for x in lev]):
                        if rescore.valid(combo[0], combo[1], combo[2], combo[3], list(combo[4:]), st, en)[0]:
                            ok_len = True
                            break
            if cond == "ID":
                per_chunk["ID"][r["chunk"]] = ok_any
            else:
                per_chunk["TS"][r["chunk"]] = ok_any
                per_chunk["TSL"][r["chunk"]] = ok_len
        res = {}
        for ts_key in ("TS", "TSL"):
            b = sum(per_chunk["ID"][k] and not per_chunk[ts_key][k] for k in per_chunk["ID"])
            c = sum(per_chunk[ts_key][k] and not per_chunk["ID"][k] for k in per_chunk["ID"])
            res[ts_key] = {"chunks_id": sum(per_chunk["ID"].values()), "chunks_ts": sum(per_chunk[ts_key].values()),
                           "b_id_only": b, "c_ts_only": c, "mcnemar_exact_p": mcnemar_exact(b, c)}
        out[run] = {
            "paired_chunks": res,
            "anchors_equal_boundaries": {k: {"n": v[0], "of": v[1]} for k, v in anchors.items()},
            "valid_id_arcs_with_anchor_boundaries": {"n": valid_id_anchor_boundary[0], "of": valid_id_anchor_boundary[1]},
            "ts_raw_ordered": {"n": ts_raw_ordered, "of": ts_n},
            "ts_raw_evidence_inside": {"n": ts_raw_ev_inside, "of": ts_n},
            "ts_canonical_order_failures": canonical_order_failures,
            "of_which_anchor_on_junction": junction_failures,
        }
    (HERE / "paired_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

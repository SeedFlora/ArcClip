#!/usr/bin/env python
"""Identifier-constrained versus timestamp-generating story selection (revision 57).

Reviewer comment 1: "Test one claimed design benefit, such as whether identifier
constraints improve valid boundary and evidence rates over a timestamp-generating
prompt on the same inputs."

Inputs: the full-stream ASR transcript (1458 segments), split into the production
selection chunks (chunk_highlight_segments with the research LLM budget, overlap 3).
Both conditions receive the same chunks, the same dialogue text and the same timing
information; only the reference format differs.

  ID : production selection request (complete_arc_v5): prompts/highlights.txt,
       highlight_payload() with segment_id, text_ja, elapsed_s, duration_s, and the
       HighlightResponse schema. The model returns segment identifiers.
  TS : identical system prompt except the one sentence about references; segments
       carry start_s/end_s (seconds from the chunk start) instead of identifiers and
       the schema asks for start_s, end_s, setup_s, payoff_s and evidence_times_s.

Each chunk is sent once per condition (no retries, no repair request), so the first
response is measured without validation feedback. One deterministic checker scores
both conditions:
  references resolve inside the chunk (ID: identifier exists in the chunk;
      TS: start/end within TAU of an utterance start/end, setup/payoff/evidence
      times inside an utterance +- TAU);
  ordered:  s <= a < p <= e (distinct setup and payoff; s <= a <= p <= e also kept);
  evidence: {a, p} subset of E subset of [s, e], no duplicate evidence;
  duration: 30 <= max end(s..e) - start(s) <= 90 s, as in production.

Usage (project venv):  python ablation.py --model qwen3:8b
                       python ablation.py --model qwen3:4b        (alt server, <ALT_STORE> store)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field, ValidationError

from vtubeclip.config import load_config
from vtubeclip.highlights import HighlightResponse, chunk_highlight_segments, highlight_payload
from vtubeclip.llm import estimated_tokens, payload_budget, read_prompt
from vtubeclip.schemas import FiniteFloat, Schema, Transcript

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B2_config_benchmark"))
import bench  # noqa: E402  (server helpers: alt server start/stop, digests, quiet gate)

TRANSCRIPT = Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554\transcript.json")
TAU = 0.5
ID_SENTENCE = (
    "Use exact supplied IDs and whole utterances; output no timestamps. elapsed_s and\n"
    "duration_s are input-only. Setup/payoff IDs must be ordered within start/end and\n"
    "both included in the 1-2 evidence_segment_ids."
)
TS_SENTENCE = (
    "Use the supplied start_s/end_s times and whole utterances; output times in\n"
    "seconds, not IDs. Setup/payoff times must be ordered within start/end and\n"
    "both included in the 1-2 evidence_times_s."
)
Category = Literal["anecdote", "humorous_dialogue", "gameplay_commentary", "explanation", "reaction_dialogue"]


class TimedCandidate(Schema):
    title_en: str = Field(min_length=1, max_length=180)
    essence_en: str = Field(min_length=1, max_length=512)
    setup_s: FiniteFloat
    payoff_s: FiniteFloat
    completeness_note: str = Field(min_length=1, max_length=384)
    start_s: FiniteFloat
    end_s: FiniteFloat
    evidence_times_s: list[FiniteFloat] = Field(min_length=1, max_length=2)
    category: Category
    selection_reason: str = Field(min_length=1, max_length=512)
    rubric_score: FiniteFloat = Field(ge=0, le=5)


class TimedResponse(Schema):
    candidates: list[TimedCandidate] = Field(max_length=2)


def ts_payload(chunk, bounds) -> dict:
    origin = chunk[0].start_s
    return {
        "duration_bounds_s": list(bounds),
        "segments": [
            {"start_s": round(s.start_s - origin, 3), "end_s": round(s.end_s - origin, 3), "text_ja": s.text_ja}
            for s in chunk
        ],
    }


def body_for(cfg, system: str, payload: dict, schema: dict, model: str) -> dict:
    """Mirror OllamaClient._structured (first attempt, no correction suffix)."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ],
        "format": schema,
        "stream": False,
        "think": cfg.llm.think,
        "keep_alive": cfg.llm.keep_alive,
        "truncate": False,
        "shift": False,
        "options": {
            "num_ctx": cfg.llm.num_ctx,
            "temperature": cfg.llm.temperature,
            "seed": cfg.llm.seed,
            "num_predict": max(512, cfg.llm.num_ctx // 4),
        },
    }


# ----------------------------------------------------------------------------- scoring
def score(chunk, cand: dict, cond: str, transcript_ids: set[str]) -> dict:
    origin = chunk[0].start_s
    starts = [s.start_s for s in chunk]
    ends = [s.end_s for s in chunk]
    reasons: list[str] = []
    detail: dict = {}
    if cond == "ID":
        index = {s.segment_id: i for i, s in enumerate(chunk)}

        def ref(x: str):
            if x in index:
                return index[x]
            reasons.append("id_outside_chunk" if x in transcript_ids else "id_unknown")
            return None

        s_i, e_i = ref(cand["start_segment_id"]), ref(cand["end_segment_id"])
        a_i, p_i = ref(cand["setup_segment_id"]), ref(cand["payoff_segment_id"])
        ev = [ref(x) for x in cand["evidence_segment_ids"]]
        boundaries_aligned = s_i is not None and e_i is not None
    else:
        rel_starts = [x - origin for x in starts]
        rel_ends = [x - origin for x in ends]

        def nearest(values, t):
            i = min(range(len(values)), key=lambda k: abs(values[k] - t))
            return i, abs(values[i] - t)

        def inside(t, label):
            hits = [i for i in range(len(chunk)) if rel_starts[i] - TAU <= t <= rel_ends[i] + TAU]
            if not hits:
                reasons.append(f"{label}_time_outside_utterances")
                return None
            return min(hits, key=lambda i: abs((rel_starts[i] + rel_ends[i]) / 2 - t))

        s_i, ds = nearest(rel_starts, cand["start_s"])
        e_i, de = nearest(rel_ends, cand["end_s"])
        detail.update(start_offset_s=ds, end_offset_s=de, raw_span_s=cand["end_s"] - cand["start_s"])
        if ds > TAU:
            reasons.append("start_not_at_utterance_start")
        if de > TAU:
            reasons.append("end_not_at_utterance_end")
        boundaries_aligned = ds <= TAU and de <= TAU
        if not boundaries_aligned:
            s_i = s_i if ds <= TAU else None
            e_i = e_i if de <= TAU else None
        a_i, p_i = inside(cand["setup_s"], "setup"), inside(cand["payoff_s"], "payoff")
        ev = [inside(t, "evidence") for t in cand["evidence_times_s"]]
    refs_ok = all(x is not None for x in (s_i, e_i, a_i, p_i, *ev))
    ordered_strict = refs_ok and s_i <= a_i < p_i <= e_i
    ordered_weak = refs_ok and s_i <= a_i <= p_i <= e_i
    setup_equals_payoff = refs_ok and a_i == p_i
    evidence_ok = refs_ok and {a_i, p_i} <= set(ev) and len(set(ev)) == len(ev) and all(s_i <= x <= e_i for x in ev)
    evidence_in_span = [x is not None and s_i is not None and e_i is not None and s_i <= x <= e_i for x in ev]
    duration = (max(ends[s_i : e_i + 1]) - starts[s_i]) if (s_i is not None and e_i is not None and e_i >= s_i) else None
    duration_ok = duration is not None and 30.0 <= duration <= 90.0
    if refs_ok and not ordered_weak:
        reasons.append("order")
    elif refs_ok and not ordered_strict:
        reasons.append("setup_equals_payoff")
    if refs_ok and not evidence_ok:
        reasons.append("evidence_rule")
    if duration is not None and not duration_ok:
        reasons.append("duration_below_30" if duration < 30 else "duration_above_90")
    return {
        "refs_ok": refs_ok, "boundaries_aligned": boundaries_aligned, "ordered_strict": ordered_strict,
        "ordered_weak": ordered_weak, "setup_equals_payoff": setup_equals_payoff, "evidence_ok": evidence_ok,
        "evidence_refs": len(ev), "evidence_refs_in_span": sum(evidence_in_span),
        "duration_s": duration, "duration_ok": duration_ok,
        "valid_strict": refs_ok and ordered_strict and evidence_ok and duration_ok,
        "valid_production_rule": refs_ok and ordered_weak and evidence_ok and duration_ok,
        "reasons": sorted(set(reasons)), **detail,
    }


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["qwen3:8b", "qwen3:4b"], default="qwen3:8b")
    ap.add_argument("--profile", default="research")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    cfg = load_config(args.profile)
    server = "alt_h" if args.model == "qwen3:8b" else "alt_e"  # private low-memory instances
    url = bench.SERVERS[server]["url"]
    transcript = Transcript.model_validate_json(TRANSCRIPT.read_text(encoding="utf-8"))
    ids_all = {s.segment_id for s in transcript.segments}
    system_id = read_prompt("highlights")
    if ID_SENTENCE not in system_id:
        raise SystemExit("Production prompt changed; the TS sentence substitution no longer applies")
    system_ts = system_id.replace(ID_SENTENCE, TS_SENTENCE)
    budget = payload_budget(cfg.llm, system_id, HighlightResponse)
    chunks = chunk_highlight_segments(transcript.segments, budget, cfg.highlight, overlap=3)
    if args.limit:
        chunks = chunks[: args.limit]
    bounds = (cfg.highlight.min_seconds, cfg.highlight.max_seconds)
    schema_id = HighlightResponse.model_json_schema()
    schema_ts = TimedResponse.model_json_schema()

    run_dir = HERE / f"run_{args.model.replace(':', '_')}{'_limit' + str(args.limit) if args.limit else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model, "server": url, "profile": args.profile, "num_ctx": cfg.llm.num_ctx,
        "temperature": cfg.llm.temperature, "seed": cfg.llm.seed, "think": cfg.llm.think,
        "budget_tokens": budget, "chunks": len(chunks), "overlap": 3, "tau_s": TAU, "bounds_s": bounds,
        "prompt_id_sha256": hashlib.sha256(system_id.encode()).hexdigest(),
        "prompt_ts_sha256": hashlib.sha256(system_ts.encode()).hexdigest(),
        "schema_id_sha256": hashlib.sha256(json.dumps(schema_id, sort_keys=True).encode()).hexdigest(),
        "schema_ts_sha256": hashlib.sha256(json.dumps(schema_ts, sort_keys=True).encode()).hexdigest(),
        "chunk_segment_counts": [len(c) for c in chunks],
        "chunk_payload_tokens_id": [estimated_tokens(highlight_payload(c, cfg.highlight)) for c in chunks],
        "chunk_payload_tokens_ts": [estimated_tokens(ts_payload(c, bounds)) for c in chunks],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (run_dir / "prompt_ts.txt").write_bytes(system_ts.encode("utf-8"))  # LF, as hashed in meta.json
    print(f"{len(chunks)} chunks, budget {budget}", flush=True)

    bench.start_server(server)
    try:
        digest = bench.model_digest(url, args.model)
        if digest != bench.EXPECTED_DIGEST[args.model]:
            raise SystemExit(f"digest mismatch {digest}")
        meta["model_digest"] = digest
        meta["load_at_start"] = bench.other_gpu_load()
        meta.setdefault("server_env_by_resume", []).append(bench.LOWMEM_ENV)
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        done = set()
        out_path = run_dir / "results.jsonl"
        if out_path.exists():  # resume: skip chunk/condition pairs already recorded
            for line in out_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                done.add((r["chunk"], r["condition"]))
        for ci, chunk in enumerate(chunks):
            for cond in ("ID", "TS"):
                if (ci, cond) in done:
                    continue
                if cond == "ID":
                    body = body_for(cfg, system_id, highlight_payload(chunk, cfg.highlight), schema_id, args.model)
                    model_cls = HighlightResponse
                else:
                    body = body_for(cfg, system_ts, ts_payload(chunk, bounds), schema_ts, args.model)
                    model_cls = TimedResponse
                t0 = time.perf_counter()
                rec = {"chunk": ci, "condition": cond, "segments": len(chunk),
                       "chunk_span": [chunk[0].segment_id, chunk[-1].segment_id]}
                try:
                    r = httpx.post(url + "/api/chat", json=body, timeout=args.timeout)
                    env = r.json()
                    rec.update(http_status=r.status_code, done_reason=env.get("done_reason"),
                               **{k: env.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count",
                                                          "eval_count", "eval_duration")})
                    content = (env.get("message") or {}).get("content") or ""
                    rec["content"] = content
                except Exception as exc:
                    rec.update(error=f"{type(exc).__name__}: {exc}")
                    content = None
                rec["latency_s"] = time.perf_counter() - t0
                rec["schema_ok"] = False
                rec["candidates"] = []
                if content is not None:
                    try:
                        parsed = model_cls.model_validate_json(content)
                        rec["schema_ok"] = True
                        for cand in parsed.candidates:
                            c = cand.model_dump(mode="json")
                            rec["candidates"].append({"candidate": c, "score": score(chunk, c, cond, ids_all)})
                    except ValidationError as exc:
                        rec["schema_error"] = str(exc).split("input_value=")[0][:400]
                        try:  # score raw candidates when only text-field limits failed
                            raw = json.loads(content).get("candidates") or []
                            rec["raw_candidates_n"] = len(raw)
                        except Exception:
                            rec["raw_candidates_n"] = None
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_valid = sum(c["score"]["valid_strict"] for c in rec["candidates"])
                print(f"chunk {ci+1}/{len(chunks)} {cond} {rec['latency_s']:.1f}s schema={rec['schema_ok']} "
                      f"cands={len(rec['candidates'])} valid={n_valid}", flush=True)
    finally:
        bench.stop_all()
    summarise(run_dir)
    return 0


def summarise(run_dir: Path) -> dict:
    rows = [json.loads(l) for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {}
    for cond in ("ID", "TS"):
        rs = [r for r in rows if r["condition"] == cond]
        cands = [c["score"] for r in rs for c in r["candidates"]]
        reasons: dict[str, int] = {}
        for c in cands:
            for k in c["reasons"]:
                reasons[k] = reasons.get(k, 0) + 1
        ev_refs = sum(c["evidence_refs"] for c in cands)
        lat = [r["latency_s"] for r in rs if "error" not in r]
        out[cond] = {
            "requests": len(rs),
            "http_errors": sum("error" in r for r in rs),
            "truncated": sum(r.get("done_reason") == "length" for r in rs),
            "schema_ok": sum(r["schema_ok"] for r in rs),
            "empty_responses": sum(r["schema_ok"] and not r["candidates"] for r in rs),
            "candidates": len(cands),
            "refs_ok": sum(c["refs_ok"] for c in cands),
            "boundaries_aligned": sum(c["boundaries_aligned"] for c in cands),
            "ordered_strict": sum(c["ordered_strict"] for c in cands),
            "setup_equals_payoff": sum(c["setup_equals_payoff"] for c in cands),
            "evidence_ok": sum(c["evidence_ok"] for c in cands),
            "evidence_refs": ev_refs,
            "evidence_refs_in_span": sum(c["evidence_refs_in_span"] for c in cands),
            "duration_ok": sum(c["duration_ok"] for c in cands),
            "valid_strict": sum(c["valid_strict"] for c in cands),
            "valid_production_rule": sum(c["valid_production_rule"] for c in cands),
            "chunks_with_valid_strict": sum(any(c["score"]["valid_strict"] for c in r["candidates"]) for r in rs),
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
            "median_latency_s": statistics.median(lat) if lat else None,
            "boundary_offsets_s": ([c.get("start_offset_s") for c in cands] + [c.get("end_offset_s") for c in cands])
            if cond == "TS" else None,
        }
        if cond == "TS":
            offs = [x for x in out[cond]["boundary_offsets_s"] if x is not None]
            out[cond]["boundary_offset_median_s"] = statistics.median(offs) if offs else None
            out[cond]["boundary_offset_max_s"] = max(offs) if offs else None
            del out[cond]["boundary_offsets_s"]
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    raise SystemExit(main())

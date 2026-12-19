#!/usr/bin/env python
"""Prompt-cache accounting for the fixed-workload replays (B2), from the private servers' logs.

Ollama 0.31.2 serves each model through llama.cpp's llama-server, which reuses the prompt prefix held
in its slot and keeps a host-memory prompt cache (default limit 8192 MiB, logged as "cache state").
Ollama's prompt_eval_count reports the full prompt length; the server log reports the tokens it
actually evaluated. Each result row is aligned to its "prompt eval time" log line through the
identical duration (Ollama reports it in ns, the log in ms with two decimals), searching forward.

Writes prompt_cache.json (counts and durations only; no prompt or output text).
Usage: py -3 prompt_cache.py
"""
from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = ["run_pilot33", "run_stream160"]
EVAL = re.compile(r"prompt eval time =\s+([0-9.]+) ms /\s+(\d+) tokens")
CACHE = re.compile(r"cache state: (\d+) prompts, ([0-9.]+) MiB \(limits: ([0-9.]+) MiB")


def parse_log(path: Path) -> list[tuple]:
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = EVAL.search(line)
        if m:
            events.append(("eval", float(m.group(1)), int(m.group(2))))
            continue
        m = CACHE.search(line)
        if m:
            events.append(("cache", int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return events


def align(rows: list[dict], events: list[tuple]) -> list[dict]:
    """Greedy forward alignment; the first row of each run must be followed by 4 in-order matches."""
    evals = [(i, e[1], e[2]) for i, e in enumerate(events) if e[0] == "eval"]
    out, pos = [], 0

    def ms(row):
        return round(row["prompt_eval_duration"] / 1e6, 2)

    def find(target, start, limit=None):
        stop = len(evals) if limit is None else min(len(evals), start + limit)
        for k in range(start, stop):
            if abs(evals[k][1] - target) < 0.006:
                return k
        return None

    prev_run = None
    for j, row in enumerate(rows):
        if row["_run"] != prev_run:  # validate the anchor of a new run
            k = pos
            while True:
                k = find(ms(row), k)
                if k is None:
                    raise SystemExit(f"no anchor for {row['_run']} {row['config']}")
                ok, q = True, k + 1
                for nxt in rows[j + 1:j + 5]:
                    q2 = find(ms(nxt), q, limit=25)
                    if q2 is None:
                        ok = False
                        break
                    q = q2 + 1
                if ok:
                    break
                k += 1
            prev_run = row["_run"]
        else:
            k = find(ms(row), pos, limit=50)
            if k is None:
                raise SystemExit(f"alignment lost at {row['_run']} {row['config']} {row['pass']} {row['index']}")
        ev_index = evals[k][0]
        cache = next((events[i] for i in range(ev_index, -1, -1) if events[i][0] == "cache"), None)
        out.append({**row, "_evaluated_tokens": evals[k][2], "_event": ev_index,
                    "_cache_prompts": cache[1] if cache else 0, "_cache_mib": cache[2] if cache else 0.0,
                    "_cache_limit_mib": cache[3] if cache else None})
        pos = k + 1
    return out


def describe(values):
    return {"min": min(values), "median": st.median(values), "max": max(values)} if values else None


def main() -> int:
    import sys

    runs = sys.argv[1:] or RUNS
    by_server: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        summary = json.loads((HERE / run / "summary.json").read_text(encoding="utf-8"))
        server_of = {cfg: v["config"]["server"] for cfg, v in summary.items()}
        for line in (HERE / run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            keep = {k: r[k] for k in ("config", "pass", "index", "mode", "prompt_eval_count",
                                       "prompt_eval_duration", "eval_count", "eval_duration", "wall_s")}
            keep["_run"] = f"{run}:{r['config']}"
            by_server[server_of[r["config"]]].append(keep)
    result: dict = {"note": __doc__.strip().splitlines()[0], "runs": {}}
    for server, rows in by_server.items():
        events = parse_log(HERE / f"{server}_server.log")
        for row in align(rows, events):
            run = row["_run"].split(":")[0]
            key = f"{row['config']}:{row['pass']}"
            g = result["runs"].setdefault(run, {}).setdefault(key, {"rows": []})
            g["rows"].append(row)
    for run, groups in result["runs"].items():
        for key, g in groups.items():
            rows = g.pop("rows")
            g["n"] = len(rows)
            g["cache_peak"] = {"prompts": max(r["_cache_prompts"] for r in rows),
                               "mib": round(max(r["_cache_mib"] for r in rows), 1),
                               "limit_mib": rows[-1]["_cache_limit_mib"]}
            g["by_mode"] = {}
            for mode in sorted({r["mode"] for r in rows}):
                rs = [r for r in rows if r["mode"] == mode]
                g["by_mode"][mode] = {
                    "n": len(rs),
                    "prompt_tokens_reported": describe([r["prompt_eval_count"] for r in rs]),
                    "prompt_tokens_evaluated": describe([r["_evaluated_tokens"] for r in rs]),
                    "evaluated_tokens_by_index": [r["_evaluated_tokens"] for r in rs],
                    "prompt_eval_s": round(sum(r["prompt_eval_duration"] for r in rs) / 1e9, 2),
                    "generation_s": round(sum(r["eval_duration"] for r in rs) / 1e9, 2),
                    "wall_s": round(sum(r["wall_s"] for r in rs), 2),
                }
            g["prompt_eval_s"] = round(sum(r["prompt_eval_duration"] for r in rows) / 1e9, 2)
            g["generation_s"] = round(sum(r["eval_duration"] for r in rows) / 1e9, 2)
    out = HERE / ("prompt_cache.json" if runs == RUNS else "prompt_cache_partial.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for run, groups in result["runs"].items():
        for key, g in groups.items():
            m1 = g["by_mode"].get("M1", {})
            print(run, key, g["n"], "cache", g["cache_peak"], "M1 evaluated", m1.get("prompt_tokens_evaluated"),
                  "prompt_s", g["prompt_eval_s"], "gen_s", g["generation_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Post-hoc checks of B2 replay outputs (no model calls).

For every replayed response: apply the production validator of the current code
(vtubeclip.translate.validate_translation, including the rule that rejects text copying the
Japanese source or written mostly in Japanese script), and compare outputs between the cold and
warm passes (identical payload, temperature 0, seed 42, same private server instance).
Writes posthoc.json next to each run's results.jsonl.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from vtubeclip.schemas import Translation, TranslationMode
from vtubeclip.translate import validate_translation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

MODES = {"M0": TranslationMode.segment, "M1": TranslationMode.context, "M2": TranslationMode.context_glossary}


def main(run: str, workload: str) -> int:
    items = {it["request_id"]: it for it in bench.load_workload(workload)}
    rows = [json.loads(x) for x in (HERE / run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    stats: dict = defaultdict(Counter)
    outputs: dict = defaultdict(dict)
    for r in rows:
        key = f"{r['config']}:{r['pass']}"
        item = items[r["request_id"]]
        user = json.loads(item["payload"]["messages"][-1]["content"])
        target = user["target"]["segment_id"]
        glossary = []
        if r["mode"] == "M2":
            from vtubeclip.schemas import GlossaryEntry
            glossary = [GlossaryEntry.model_validate(g) for g in user.get("glossary") or []]
        stats[key]["n"] += 1
        outputs[r["config"]][(r["pass"], r["request_id"])] = r.get("content_sha256")
        text = r.get("returned_text_en")
        if text is None:
            stats[key]["unparsed"] += 1
            continue
        try:
            item_t = Translation(segment_id=r.get("returned_segment_id") or "", text_en=text,
                                 applied_glossary_terms=[])
            validate_translation(item_t, target, MODES[r["mode"]], glossary, user["target"]["text_ja"])
            stats[key]["production_valid"] += 1
        except Exception as exc:  # noqa: BLE001 - classify the rejection
            msg = str(exc)
            reason = ("wrong_target_id" if "wrong target" in msg else "copies_source" if "copies" in msg
                      else "mostly_japanese" if "mostly Japanese" in msg else "other")
            stats[key][reason] += 1
            stats[key][f"{reason}:{r['mode']}"] += 1
    determinism = {}
    for config, outs in outputs.items():
        ids = {rid for (_, rid) in outs}
        same = sum(outs.get(("cold", rid)) == outs.get(("warm", rid)) for rid in ids
                   if ("cold", rid) in outs and ("warm", rid) in outs)
        pairs = sum(("cold", rid) in outs and ("warm", rid) in outs for rid in ids)
        determinism[config] = {"identical_cold_warm": same, "pairs": pairs}
    result = {"per_pass": {k: dict(v) for k, v in stats.items()}, "cold_vs_warm_identical_outputs": determinism}
    (HERE / run / "posthoc.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))

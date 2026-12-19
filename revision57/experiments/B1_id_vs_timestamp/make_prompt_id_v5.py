#!/usr/bin/env python
"""Rebuild the v5 selection prompt used by the ID condition of the B1 ablation.

The shipped src/vtubeclip/prompts/highlights.txt is the later v6 prompt, so ablation.py would stop
("Production prompt changed"). The v5 prompt is the recorded timestamp prompt (run_qwen3_8b/prompt_ts.txt)
with ablation.TS_SENTENCE replaced by ablation.ID_SENTENCE; its SHA-256 must equal prompt_id_sha256
in run_qwen3_8b/meta.json. To re-run the ablation, copy the written prompt_id_v5.txt over
src/vtubeclip/prompts/highlights.txt (the transcript is not distributed).

Usage: python make_prompt_id_v5.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ablation  # noqa: E402  (constants only; nothing is sent to a model)

ts = (HERE / "run_qwen3_8b" / "prompt_ts.txt").read_text(encoding="utf-8")
if ts.count(ablation.TS_SENTENCE) != 1:
    raise SystemExit("prompt_ts.txt does not contain the timestamp sentence exactly once")
prompt = ts.replace(ablation.TS_SENTENCE, ablation.ID_SENTENCE)
digest = hashlib.sha256(prompt.encode()).hexdigest()
expected = json.loads((HERE / "run_qwen3_8b" / "meta.json").read_text(encoding="utf-8"))["prompt_id_sha256"]
if digest != expected:
    raise SystemExit(f"rebuilt prompt sha256 {digest} != recorded {expected}")
(HERE / "prompt_id_v5.txt").write_bytes(prompt.encode())
print("prompt_id_v5.txt written; sha256 matches meta.json:", digest)

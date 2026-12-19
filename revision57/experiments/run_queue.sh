#!/usr/bin/env bash
# Serialised GPU experiment queue for revision 57 (one GPU job at a time).
set -u
PY=/e/project/.venv/Scripts/python.exe
EXP=/e/project/outputs/revision57/experiments
export PYTHONIOENCODING=utf-8
log() { echo "[$(date '+%F %T')] $*" | tee -a "$EXP/queue.log"; }
log "gate: waiting for quiet GPU/CPU, VRAM <=1.5 GiB and >=10 GiB free commit before B1 4B (resume)"
$PY "$EXP/gate.py" >> "$EXP/queue.log" 2>&1
log "B1 ablation qwen3:4b (alt server, ~3.2 GB VRAM) start/resume"
( cd "$EXP/B1_id_vs_timestamp" && $PY ablation.py --model qwen3:4b >> run_4b.log 2>&1 ); log "B1 4B exit $?"
log "gate: waiting for quiet GPU/CPU before 8B and benchmarks"
$PY "$EXP/gate.py" >> "$EXP/queue.log" 2>&1
log "B1 ablation qwen3:8b start"
( cd "$EXP/B1_id_vs_timestamp" && $PY ablation.py --model qwen3:8b >> run_8b.log 2>&1 ); log "B1 8B exit $?"
log "B2 pilot33 C1 C2 C3 C4 start"
( cd "$EXP/B2_config_benchmark" && $PY bench.py --workload pilot33 --configs C1 C3 C2 C4 > run_pilot33.log 2>&1 ); log "B2 pilot33 exit $?"
log "B2 stream160 C3 C4 (cold only) start"
( cd "$EXP/B2_config_benchmark" && $PY bench.py --workload stream160 --configs C3 C4 --passes cold > run_stream160.log 2>&1 ); log "B2 stream160 exit $?"
log "queue done"

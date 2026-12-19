"""Measure the commit (private bytes) of an Ollama runner under given env settings, with a watchdog.

Starts a private Ollama server on port 11436 (never the user's server), loads one model with a tiny
request, samples the runner tree's private bytes and the system's available commit every 0.2 s, and
kills the runner at once if available commit drops below WATCHDOG_GIB. Everything is stopped at the end.
"""
import json
import os
import subprocess
import sys
import threading
import time

import httpx
import psutil

sys.path.insert(0, r"<PROJECT_ROOT>\outputs\revision57\experiments\B2_config_benchmark")
import bench  # noqa: E402

WATCHDOG_GIB = 3.0
URL = "http://127.0.0.1:11436"


def main(models_dir: str, model: str, lowmem: bool) -> dict:
    env = dict(os.environ, OLLAMA_MODELS=models_dir, OLLAMA_HOST="127.0.0.1:11436")
    if lowmem:
        env.update(GGML_CUDA_NO_PINNED="1", CUDA_MODULE_LOADING="LAZY")
    server = subprocess.Popen([str(bench.OLLAMA_EXE), "serve"], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    root = psutil.Process(server.pid)
    for _ in range(120):
        try:
            httpx.get(URL + "/api/version", timeout=1); break
        except Exception:
            time.sleep(0.5)
    before = bench.avail_commit_gib()
    peak = {"private_gib": 0.0, "min_avail_gib": before, "aborted": False}
    done = threading.Event()

    def request():
        try:
            httpx.post(URL + "/api/generate", json={"model": model, "prompt": "hi", "stream": False,
                                                   "options": {"num_predict": 4, "num_ctx": 4096}}, timeout=300)
        finally:
            done.set()

    threading.Thread(target=request, daemon=True).start()
    t0 = time.time()
    while not done.is_set() or time.time() - t0 < 3:
        procs = [root] + root.children(recursive=True)
        private = sum(p.memory_info().private for p in procs if p.is_running()) / 2**30
        avail = bench.avail_commit_gib()
        peak["private_gib"] = max(peak["private_gib"], private)
        peak["min_avail_gib"] = min(peak["min_avail_gib"], avail)
        if avail < WATCHDOG_GIB:
            peak["aborted"] = True
            break
        if time.time() - t0 > 240:
            break
        time.sleep(0.2)
    for child in root.children(recursive=True):
        child.kill()
    root.kill()
    time.sleep(2)
    peak.update(avail_before_gib=before, avail_after_gib=bench.avail_commit_gib(), lowmem=lowmem, model=model)
    return peak


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2], sys.argv[3] == "lowmem"), indent=1))

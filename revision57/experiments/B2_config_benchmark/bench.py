#!/usr/bin/env python
"""Fixed-workload configuration benchmark (revision 57, reviewer comment 7).

Replays recorded translation request payloads (messages, JSON schema, num_ctx,
temperature, seed, num_predict, think) against local Ollama servers. Between
configurations only the model tag and the device placement change.

Workloads
  pilot33  : the pilot's final M0, M1 and M2 runs (11 targets each), read from the
             pilot project's request audit records; the 11 initial M2 requests that
             carried the encoding-damaged glossary are excluded.
  stream160: the 160 M1 requests of the full-stream run (recorded with num_ctx 8192).

For each configuration: unload every model on both servers, then a cold pass (the
first request includes model loading) and an immediate warm pass over the same
payloads (model resident). No pipeline cache and no retries: every request is sent once and
its outcome recorded; the runner's own host-memory prompt cache stays at its default and
serves the repeated prompts of the warm pass (see prompt_cache.py). Resources are sampled
with 0.5 s pauses (about every 0.6 to 0.7 s in practice): the working set (RSS) of the
serving Ollama process tree via psutil, and device-wide GPU memory in use via
nvidia-smi. Both are samples, not continuous peaks.

Usage (project venv):
  python bench.py --workload pilot33 --configs C1 C2 C3 C4
  python bench.py --workload stream160 --configs C3 C4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from glob import glob
from pathlib import Path

import httpx
import jsonschema
import psutil

HERE = Path(__file__).resolve().parent
ROOT = Path(r"<PROJECT_ROOT>")
PILOT = ROOT / "outputs" / "video_e5d8005471cdccc8_c4db33ee"
STREAM = ROOT / "outputs" / "video_e5d8005471cdccc8_850a0554"
OLLAMA_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"

# Private server instances only: the user's own Ollama server (port 11434) is never touched.
# Low-memory CUDA settings keep the runner's commit charge at ~4-6 GiB instead of ~12 GiB on
# this Windows machine (pinned host buffers and eager CUDA module loading disabled). They change
# how memory is allocated, not the arithmetic of inference, but may change load and transfer
# times, so comparisons with the original runs are indicative; every configuration uses the same env.
LOWMEM_ENV = {"GGML_CUDA_NO_PINNED": "1", "CUDA_MODULE_LOADING": "LAZY"}
SERVERS = {
    "alt_e": {"url": "http://127.0.0.1:11435", "models_dir": r"<ALT_OLLAMA_MODELS>"},
    "alt_h": {"url": "http://127.0.0.1:11436", "models_dir": r"<OLLAMA_MODELS>"},
}
EXPECTED_DIGEST = {
    "qwen3:8b": "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
    "qwen3:4b": "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
}
CONFIGS = {
    "C1": {"model": "qwen3:8b", "device": "gpu", "server": "alt_h"},
    "C2": {"model": "qwen3:8b", "device": "cpu", "server": "alt_h"},
    "C3": {"model": "qwen3:4b", "device": "gpu", "server": "alt_e"},
    "C4": {"model": "qwen3:4b", "device": "cpu", "server": "alt_e"},
}
STARTED: dict[str, subprocess.Popen] = {}


# ----------------------------------------------------------------------------- workloads
def _attempts(project: Path):
    for f in sorted(glob(str(project / "requests" / "*" / "attempt-*.json"))):
        rec = json.loads(Path(f).read_text(encoding="utf-8"))
        yield f, rec


def _mode_of(request_id: str) -> str | None:
    for key, mode in (("translation-context_glossary-", "M2"), ("translation-context-", "M1"),
                      ("translation-segment-", "M0")):
        if request_id.startswith(key):
            return mode
    return None


def _glossary_damaged(payload: dict) -> bool:
    user = json.loads(payload["messages"][-1]["content"])
    return any("?" in (g.get("source_term") or "") for g in user.get("glossary") or [])


def load_workload(name: str) -> list[dict]:
    items = []
    if name == "pilot33":
        for f, rec in _attempts(PILOT):
            mode = _mode_of(rec["request_id"])
            if mode is None or rec.get("status") != "completed":
                continue
            if mode == "M2" and _glossary_damaged(rec["request"]):
                continue  # initial M2 run before the glossary encoding repair
            items.append({"mode": mode, "request_id": rec["request_id"], "source": f,
                          "recorded_latency_s": rec.get("latency_s"), "payload": rec["request"]})
        order = {"M0": 0, "M1": 1, "M2": 2}
        items.sort(key=lambda it: (order[it["mode"]], it["request_id"]))
        counts = {m: sum(it["mode"] == m for it in items) for m in order}
        if counts != {"M0": 11, "M1": 11, "M2": 11}:
            raise SystemExit(f"Unexpected pilot workload composition: {counts}")
    elif name == "stream160":
        for f, rec in _attempts(STREAM):
            if _mode_of(rec["request_id"]) != "M1" or rec.get("status") != "completed":
                continue
            items.append({"mode": "M1", "request_id": rec["request_id"], "source": f,
                          "recorded_latency_s": rec.get("latency_s"), "payload": rec["request"]})
        items.sort(key=lambda it: it["request_id"])
        if len(items) != 160:
            raise SystemExit(f"Unexpected full-stream M1 workload size: {len(items)}")
    else:
        raise SystemExit(f"Unknown workload {name}")
    return items


# ----------------------------------------------------------------------------- servers
def _get(url: str, path: str, timeout: float = 10.0):
    return httpx.get(url + path, timeout=timeout).json()


def server_alive(url: str) -> bool:
    try:
        httpx.get(url + "/api/version", timeout=2.0)
        return True
    except Exception:
        return False


def start_server(name: str) -> subprocess.Popen:
    """Start a private Ollama instance for one model store (fails if its port is already in use)."""
    spec = SERVERS[name]
    if server_alive(spec["url"]):
        raise SystemExit(f"Port of {name} already serves something; refusing to use a foreign server")
    env = dict(os.environ, OLLAMA_MODELS=spec["models_dir"], OLLAMA_HOST=spec["url"].replace("http://", ""),
               **LOWMEM_ENV)
    log = open(HERE / f"{name}_server.log", "ab")
    proc = subprocess.Popen([str(OLLAMA_EXE), "serve"], env=env, stdout=log, stderr=log,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(120):
        if server_alive(spec["url"]):
            STARTED[name] = proc
            return proc
        time.sleep(0.5)
    raise SystemExit(f"Ollama instance {name} did not start")


def server_pid(url: str) -> int | None:
    for name, proc in STARTED.items():
        if SERVERS[name]["url"] == url:
            return proc.pid
    return None


def _unload(url: str) -> None:
    for m in _get(url, "/api/ps").get("models", []):
        httpx.post(url + "/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)


def stop_server(name: str) -> None:
    """Unload models first, then kill the whole tree (runners survive terminate() on Windows)."""
    proc = STARTED.pop(name, None)
    if proc is None:
        return
    try:
        if server_alive(SERVERS[name]["url"]):
            _unload(SERVERS[name]["url"])
            time.sleep(2)
    except Exception:
        pass
    try:
        root = psutil.Process(proc.pid)
        for child in root.children(recursive=True):
            child.kill()
        root.kill()
    except psutil.Error:
        pass


def stop_all() -> None:
    for name in list(STARTED):
        stop_server(name)


def other_gpu_load() -> dict:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().split(",")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=5,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()
    return {"gpu_util_pct": float(out[0]), "vram_used_mib": float(out[1]), "compute_apps": apps}


def avail_commit_gib() -> float:
    """Available commit (GlobalMemoryStatusEx.ullAvailPageFile) in GiB, Windows only."""
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    stat = MEMORYSTATUSEX(); stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPageFile / 2**30


def wait_for_quiet(max_gpu_util: float, max_cpu_pct: float, quiet_s: int, max_wait_s: float,
                   min_commit_gib: float = 10.0, max_vram_mib: float = 1500.0) -> dict:
    """Block until GPU utilisation and CPU stay low and enough commit is free for quiet_s seconds."""
    t0 = time.time(); streak = 0; last = {}
    while True:
        load = other_gpu_load(); cpu = psutil.cpu_percent(interval=1.0); commit = avail_commit_gib()
        last = {**load, "cpu_pct": cpu, "avail_commit_gib": commit}
        streak = streak + 1 if (load["gpu_util_pct"] <= max_gpu_util and cpu <= max_cpu_pct
                                and commit >= min_commit_gib and load["vram_used_mib"] <= max_vram_mib) else 0
        if streak >= quiet_s:
            return {"quiet": True, "waited_s": time.time() - t0, "last": last}
        if time.time() - t0 > max_wait_s:
            return {"quiet": False, "waited_s": time.time() - t0, "last": last}


def unload_all() -> None:
    """Unload models on the private instances only, then let device memory settle."""
    for name in STARTED:
        _unload(SERVERS[name]["url"])
    loaded = []
    for _ in range(120):
        loaded = [m for name in STARTED for m in _get(SERVERS[name]["url"], "/api/ps").get("models", [])]
        if not loaded:
            time.sleep(3.0)
            return
        time.sleep(0.5)
    raise SystemExit(f"Models still loaded: {loaded}")


def model_digest(url: str, model: str) -> str | None:
    for m in _get(url, "/api/tags").get("models", []):
        if m["name"] == model:
            return m["digest"]
    return None


# ----------------------------------------------------------------------------- sampling
def vram_used_mib() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def tree_rss_mib(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
        return sum(p.memory_info().rss for p in procs if p.is_running()) / 2**20
    except psutil.Error:
        return None


class Sampler(threading.Thread):
    def __init__(self, pid: int | None, out: Path, label: str):
        super().__init__(daemon=True)
        self.pid, self.out, self.label = pid, out, label
        self.stop_evt = threading.Event()
        self.samples: list[dict] = []

    def run(self) -> None:
        with self.out.open("a", encoding="utf-8") as fh:
            while not self.stop_evt.is_set():
                s = {"t": time.time(), "label": self.label, "rss_mib": tree_rss_mib(self.pid),
                     "vram_used_mib": vram_used_mib(), "cpu_pct": psutil.cpu_percent(interval=None),
                     "avail_commit_gib": avail_commit_gib()}
                self.samples.append(s)
                fh.write(json.dumps(s) + "\n")
                self.stop_evt.wait(0.5)

    def stop(self) -> dict:
        self.stop_evt.set()
        self.join(timeout=5)
        rss = [s["rss_mib"] for s in self.samples if s["rss_mib"] is not None]
        vram = [s["vram_used_mib"] for s in self.samples if s["vram_used_mib"] is not None]
        cpu = [x["cpu_pct"] for x in self.samples if x.get("cpu_pct") is not None]
        return {"n_samples": len(self.samples), "rss_peak_mib": max(rss) if rss else None,
                "vram_peak_mib": max(vram) if vram else None,
                "cpu_pct_mean": statistics.mean(cpu) if cpu else None,
                "min_avail_commit_gib": min(x["avail_commit_gib"] for x in self.samples) if self.samples else None}


# ----------------------------------------------------------------------------- requests
def check_response(payload: dict, content: str, done_reason: str | None) -> dict:
    result = {"json_ok": False, "schema_ok": False, "target_ok": False, "text_ok": False,
              "glossary_ok": False, "done_reason_ok": done_reason == "stop"}
    try:
        data = json.loads(content)
        result["json_ok"] = True
    except Exception:
        return result
    try:
        jsonschema.validate(data, payload["format"])
        result["schema_ok"] = True
    except jsonschema.ValidationError:
        pass
    user = json.loads(payload["messages"][-1]["content"])
    target = user.get("target", {}).get("segment_id")
    result["target_ok"] = data.get("segment_id") == target
    result["text_ok"] = bool((data.get("text_en") or "").strip())
    allowed = {g.get("source_term") for g in user.get("glossary") or []} | \
              {g.get("preferred_english") for g in user.get("glossary") or []}
    applied = data.get("applied_glossary_terms") or []
    result["glossary_ok"] = set(applied) <= allowed
    result["applied_glossary_terms_n"] = len(applied)
    return result


def run_one(url: str, payload: dict, timeout: float) -> dict:
    t0 = time.perf_counter()
    try:
        r = httpx.post(url + "/api/chat", json=payload, timeout=timeout)
        wall = time.perf_counter() - t0
        body = r.json()
    except Exception as exc:  # recorded, never retried
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": time.perf_counter() - t0}
    msg = (body.get("message") or {}).get("content", "")
    out = {"ok": r.status_code == 200, "http_status": r.status_code, "wall_s": wall,
           "done_reason": body.get("done_reason")}
    for k in ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
              "eval_count", "eval_duration"):
        out[k] = body.get(k)
    out["check"] = check_response(payload, msg, body.get("done_reason"))
    out["valid"] = out["ok"] and all(out["check"][k] for k in
                                     ("json_ok", "schema_ok", "target_ok", "text_ok", "glossary_ok",
                                      "done_reason_ok"))
    out["content_sha256"] = hashlib.sha256(msg.encode("utf-8")).hexdigest()
    try:
        returned = json.loads(msg)
        out["returned_segment_id"] = returned.get("segment_id")
        out["returned_text_en"] = returned.get("text_en")
    except Exception:
        out["returned_raw_head"] = msg[:200]
    return out


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarise(rows: list[dict]) -> dict:
    walls = [r["wall_s"] for r in rows if r.get("ok")]
    loads = [r["load_duration"] / 1e9 for r in rows if r.get("load_duration")]
    return {
        "n": len(rows), "valid": sum(bool(r.get("valid")) for r in rows),
        "failed": sum(not r.get("ok") for r in rows),
        "total_wall_s": sum(r["wall_s"] for r in rows),
        "p50_s": pct(walls, 0.5), "p90_s": pct(walls, 0.9), "max_s": max(walls) if walls else None,
        "min_s": min(walls) if walls else None,
        "first_request_wall_s": rows[0]["wall_s"] if rows else None,
        "first_request_load_s": (rows[0].get("load_duration") or 0) / 1e9 if rows else None,
        "max_load_s": max(loads) if loads else None,
        "mean_prompt_tokens": statistics.mean([r["prompt_eval_count"] for r in rows if r.get("prompt_eval_count")] or [0]),
        "mean_output_tokens": statistics.mean([r["eval_count"] for r in rows if r.get("eval_count")] or [0]),
        "output_tokens_per_s": (sum(r.get("eval_count") or 0 for r in rows) /
                                max(1e-9, sum((r.get("eval_duration") or 0) / 1e9 for r in rows))),
        "prompt_tokens_per_s": (sum(r.get("prompt_eval_count") or 0 for r in rows) /
                                max(1e-9, sum((r.get("prompt_eval_duration") or 0) / 1e9 for r in rows))),
    }


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=["pilot33", "stream160"], required=True)
    ap.add_argument("--configs", nargs="+", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--passes", nargs="+", default=["cold", "warm"], choices=["cold", "warm"])
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N payloads only")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-gpu-util", type=float, default=5.0)
    ap.add_argument("--max-cpu", type=float, default=40.0)
    ap.add_argument("--quiet-s", type=int, default=30)
    ap.add_argument("--max-wait-s", type=float, default=6 * 3600)
    args = ap.parse_args()

    items = load_workload(args.workload)
    if args.limit:
        items = items[: args.limit]
    run_dir = HERE / f"run_{args.workload}{('_' + args.tag) if args.tag else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "workload.json").write_text(json.dumps(
        [{"mode": it["mode"], "request_id": it["request_id"], "source": it["source"],
          "payload_sha256": hashlib.sha256(json.dumps(it["payload"], sort_keys=True).encode()).hexdigest(),
          "recorded_latency_s": it["recorded_latency_s"]} for it in items], indent=1), encoding="utf-8")

    env = {"python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
           "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
           "ram_gib": psutil.virtual_memory().total / 2**30,
           "server_env": LOWMEM_ENV, "servers": SERVERS,
           "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
           "started_unix": time.time()}
    (run_dir / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")

    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    try:
        for cname in args.configs:
            cfg = CONFIGS[cname]
            url = SERVERS[cfg["server"]]["url"]
            stop_all()
            quiet = wait_for_quiet(args.max_gpu_util, args.max_cpu, args.quiet_s, args.max_wait_s)
            print(f"{cname}: quiet gate {quiet}", flush=True)
            start_server(cfg["server"])
            env["ollama_version"] = _get(url, "/api/version")
            digest = model_digest(url, cfg["model"])
            if digest != EXPECTED_DIGEST[cfg["model"]]:
                raise SystemExit(f"{cname}: digest {digest} != expected {EXPECTED_DIGEST[cfg['model']]}")
            unload_all()
            baseline = vram_used_mib()
            pid = server_pid(url)
            csum = {"config": cfg, "model_digest": digest, "server_pid": pid, "quiet_gate": quiet,
                    "vram_baseline_mib": baseline, "passes": {}}
            for pname in args.passes:
                sampler = Sampler(pid, run_dir / "resources.jsonl", f"{cname}:{pname}")
                sampler.start()
                rows = []
                t_pass = time.perf_counter()
                for i, it in enumerate(items):
                    payload = json.loads(json.dumps(it["payload"]))
                    payload["model"] = cfg["model"]
                    payload["stream"] = False
                    opts = dict(payload.get("options") or {})
                    if cfg["device"] == "cpu":
                        opts["num_gpu"] = 0
                    else:
                        opts.pop("num_gpu", None)
                    payload["options"] = opts
                    res = run_one(url, payload, args.timeout)
                    res.update({"config": cname, "pass": pname, "index": i, "mode": it["mode"],
                                "request_id": it["request_id"], "recorded_latency_s": it["recorded_latency_s"]})
                    rows.append(res)
                    with (run_dir / "results.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res) + "\n")
                    print(f"{cname} {pname} {i+1}/{len(items)} {it['mode']} {res['wall_s']:.2f}s "
                          f"valid={res.get('valid')}", flush=True)
                pass_wall = time.perf_counter() - t_pass
                res_stats = sampler.stop()
                res_stats["load_after_pass"] = {**other_gpu_load(), "cpu_pct": psutil.cpu_percent(interval=1.0)}
                ps = _get(url, "/api/ps").get("models", [])
                stats = summarise(rows)
                stats.update(res_stats)
                stats["pass_wall_s"] = pass_wall
                stats["by_mode"] = {m: summarise([r for r in rows if r["mode"] == m])
                                    for m in sorted({r["mode"] for r in rows})}
                stats["ollama_ps_after"] = [{"name": m.get("name"), "size": m.get("size"),
                                             "size_vram": m.get("size_vram"),
                                             "context_length": m.get("context_length")} for m in ps]
                csum["passes"][pname] = stats
            summary[cname] = csum
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            (run_dir / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    finally:
        stop_all()
    print(json.dumps({k: {p: {kk: v[kk] for kk in ("n", "valid", "p50_s", "p90_s", "max_s",
                                                       "first_request_load_s", "rss_peak_mib",
                                                       "vram_peak_mib", "pass_wall_s")}
                           for p, v in s["passes"].items()} for k, s in summary.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

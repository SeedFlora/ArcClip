"""One-off patch: move bench.py to private low-memory Ollama instances (see LOWMEM_ENV)."""
import ast
from pathlib import Path

p = Path(r"<PROJECT_ROOT>\outputs\revision57\experiments\B2_config_benchmark\bench.py")
s = p.read_text(encoding="utf-8")


def must_replace(old: str, new: str) -> None:
    global s
    if old not in s:
        raise SystemExit("pattern not found:\n" + old[:200])
    s = s.replace(old, new)


a, b = s.index("SERVERS = {"), s.index("EXPECTED_DIGEST = {")
s = s[:a] + '''# Private server instances only: the user's own Ollama server (port 11434) is never touched.
# Low-memory CUDA settings keep the runner's commit charge at ~4-6 GiB instead of ~12 GiB on
# this Windows machine (pinned host buffers and eager CUDA module loading disabled). They change
# how memory is allocated, not the arithmetic of inference, but may change load and transfer
# times, so comparisons with the original runs are indicative; every configuration uses the same env.
LOWMEM_ENV = {"GGML_CUDA_NO_PINNED": "1", "CUDA_MODULE_LOADING": "LAZY"}
SERVERS = {
    "alt_e": {"url": "http://127.0.0.1:11435", "models_dir": r"<ALT_OLLAMA_MODELS>"},
    "alt_h": {"url": "http://127.0.0.1:11436", "models_dir": r"<OLLAMA_MODELS>"},
}
''' + s[b:]

must_replace('''CONFIGS = {
    "C1": {"model": "qwen3:8b", "device": "gpu", "server": "main"},
    "C2": {"model": "qwen3:8b", "device": "cpu", "server": "main"},
    "C3": {"model": "qwen3:4b", "device": "gpu", "server": "alt"},
    "C4": {"model": "qwen3:4b", "device": "cpu", "server": "alt"},
}''', '''CONFIGS = {
    "C1": {"model": "qwen3:8b", "device": "gpu", "server": "alt_h"},
    "C2": {"model": "qwen3:8b", "device": "cpu", "server": "alt_h"},
    "C3": {"model": "qwen3:4b", "device": "gpu", "server": "alt_e"},
    "C4": {"model": "qwen3:4b", "device": "cpu", "server": "alt_e"},
}
STARTED: dict[str, subprocess.Popen] = {}''')

a, b = s.index("def start_alt_server()"), s.index("def other_gpu_load()")
s = s[:a] + '''def start_server(name: str) -> subprocess.Popen:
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


''' + s[b:]

a, b = s.index("def unload_all()"), s.index("def model_digest(")
s = s[:a] + '''def unload_all() -> None:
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


''' + s[b:]

must_replace('''def wait_for_quiet(max_gpu_util: float, max_cpu_pct: float, quiet_s: int, max_wait_s: float,
                   min_commit_gib: float = 20.0) -> dict:''', '''def wait_for_quiet(max_gpu_util: float, max_cpu_pct: float, quiet_s: int, max_wait_s: float,
                   min_commit_gib: float = 10.0, max_vram_mib: float = 1500.0) -> dict:''')
must_replace('''        streak = streak + 1 if (load["gpu_util_pct"] <= max_gpu_util and cpu <= max_cpu_pct
                                and commit >= min_commit_gib) else 0''', '''        streak = streak + 1 if (load["gpu_util_pct"] <= max_gpu_util and cpu <= max_cpu_pct
                                and commit >= min_commit_gib and load["vram_used_mib"] <= max_vram_mib) else 0''')
must_replace('''                s = {"t": time.time(), "label": self.label, "rss_mib": tree_rss_mib(self.pid),
                     "vram_used_mib": vram_used_mib()}''', '''                s = {"t": time.time(), "label": self.label, "rss_mib": tree_rss_mib(self.pid),
                     "vram_used_mib": vram_used_mib(), "cpu_pct": psutil.cpu_percent(interval=None),
                     "avail_commit_gib": avail_commit_gib()}''')
must_replace('''        return {"n_samples": len(self.samples), "rss_peak_mib": max(rss) if rss else None,
                "vram_peak_mib": max(vram) if vram else None}''', '''        cpu = [x["cpu_pct"] for x in self.samples if x.get("cpu_pct") is not None]
        return {"n_samples": len(self.samples), "rss_peak_mib": max(rss) if rss else None,
                "vram_peak_mib": max(vram) if vram else None,
                "cpu_pct_mean": statistics.mean(cpu) if cpu else None,
                "min_avail_commit_gib": min(x["avail_commit_gib"] for x in self.samples) if self.samples else None}''')
must_replace('''    ap.add_argument("--max-cpu", type=float, default=25.0)''', '''    ap.add_argument("--max-cpu", type=float, default=40.0)''')
must_replace('''    global ALT_PID
    alt_proc = None
    if any(CONFIGS[c]["server"] == "alt" for c in args.configs):
        alt_proc = start_alt_server()
        ALT_PID = alt_proc.pid if alt_proc is not None else None
''', '')
must_replace('''           "ollama_version": {k: _get(v["url"], "/api/version") for k, v in SERVERS.items() if server_alive(v["url"])},''',
             '''           "server_env": LOWMEM_ENV, "servers": SERVERS,''')
must_replace('''            cfg = CONFIGS[cname]
            url = SERVERS[cfg["server"]]["url"]
            digest = model_digest(url, cfg["model"])''', '''            cfg = CONFIGS[cname]
            url = SERVERS[cfg["server"]]["url"]
            stop_all()
            quiet = wait_for_quiet(args.max_gpu_util, args.max_cpu, args.quiet_s, args.max_wait_s)
            print(f"{cname}: quiet gate {quiet}", flush=True)
            start_server(cfg["server"])
            env["ollama_version"] = _get(url, "/api/version")
            digest = model_digest(url, cfg["model"])''')
must_replace('''            unload_all()
            quiet = wait_for_quiet(args.max_gpu_util, args.max_cpu, args.quiet_s, args.max_wait_s)
            print(f"{cname}: quiet gate {quiet}", flush=True)
            baseline = vram_used_mib()''', '''            unload_all()
            baseline = vram_used_mib()''')
must_replace('''            summary[cname] = csum
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        unload_all()
    finally:
        if alt_proc is not None:
            stop_alt_server(alt_proc)''', '''            summary[cname] = csum
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            (run_dir / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    finally:
        stop_all()''')
ast.parse(s)
p.write_text(s, encoding="utf-8")
print("patched; stale refs:", [k for k in ("ALT_PID", "start_alt_server", "stop_alt_server", '"main"') if k in s])

"""Installation diagnostics do not claim that real inference has passed."""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ROOT, Config
from .media import executable, run_command, subtitle_filter_available
from .runtime import register_windows_dlls

DEPENDENCIES = {
    "faster-whisper": "faster_whisper",
    "ctranslate2": "ctranslate2",
    "httpx": "httpx",
    "pydantic": "pydantic",
    "PyYAML": "yaml",
    "pysubs2": "pysubs2",
    "typer": "typer",
    "streamlit": "streamlit",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sacrebleu": "sacrebleu",
    "jiwer": "jiwer",
    "filelock": "filelock",
    "psutil": "psutil",
}


def environment_snapshot() -> dict:
    versions = {}
    for package in DEPENDENCIES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    binaries = {}
    for name in ("ffmpeg", "ffprobe"):
        try:
            path = executable(name)
            result = run_command([path, "-version"], timeout=30)
            binaries[name] = {"path": path, "version": result.stdout.splitlines()[0]}
        except Exception as error:
            binaries[name] = {"status": "unavailable", "error": str(error)}
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        hardware = gpu.stdout.strip() if gpu.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        hardware = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "dependencies": versions,
        "windows_runtime_directories": register_windows_dlls(),
        "media_binaries": binaries,
        "gpu": hardware,
    }


def doctor(config: Config, *, infer: bool = False, storage_path: Path = ROOT) -> dict:
    register_windows_dlls()
    checks = []

    def add(name, ok, detail, kind="installation"):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "kind": kind, "detail": detail})

    add("python", sys.version_info[:2] == (3, 11), sys.version)
    for package, module in DEPENDENCIES.items():
        try:
            importlib.import_module(module)
            add(package, True, importlib.metadata.version(package))
        except Exception as error:
            add(package, False, str(error))
    for binary in ("ffmpeg", "ffprobe"):
        try:
            result = run_command([executable(binary), "-version"], timeout=30)
            add(binary, True, result.stdout.splitlines()[0])
        except Exception as error:
            add(binary, False, str(error))
    try:
        add("subtitle_filter", subtitle_filter_available(), "FFmpeg subtitles/libass")
    except Exception as error:
        add("subtitle_filter", False, str(error))
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            shell=False,
        )
        add("gpu", result.returncode == 0, result.stdout.strip() or result.stderr.strip(), "hardware")
    except Exception as error:
        add("gpu", False, f"N/A: {error}", "hardware")
    try:
        ct2 = importlib.import_module("ctranslate2")
        count = ct2.get_cuda_device_count()
        types = sorted(ct2.get_supported_compute_types(config.asr.device))
        add(
            "ctranslate2_device",
            config.asr.device == "cpu" or count > 0,
            {"cuda_count": count, "compute_types": types},
            "hardware",
        )
        add("compute_type", config.asr.compute_type in types, config.asr.compute_type, "hardware")
        if config.asr.device == "cuda" and sys.platform == "win32":
            for dll in ("cublas64_12.dll", "cudnn64_9.dll"):
                try:
                    ctypes.WinDLL(dll)
                    add(dll, True, "Loadable runtime library", "hardware")
                except OSError as error:
                    add(dll, False, str(error), "hardware")
    except Exception as error:
        add("ctranslate2_device", False, str(error), "hardware")
    try:
        import httpx

        with httpx.Client(
            base_url=config.llm.base_url, timeout=10, trust_env=False, follow_redirects=False
        ) as http:
            response = http.get("/api/version")
            response.raise_for_status()
            add("ollama_server", True, response.json(), "installation")
    except Exception as error:
        add("ollama_server", False, str(error), "installation")
    try:
        from .llm import OllamaClient

        client = OllamaClient(config.llm, ROOT / "outputs" / "doctor", research=config.research)
        try:
            info = client.preflight(probe=infer)
            add("ollama_model", True, info, "inference" if infer else "assets")
        finally:
            if hasattr(client, "close"):
                client.close()
            elif infer:
                client.unload()
    except Exception as error:
        add("ollama_model", False, str(error), "inference" if infer else "assets")
    try:
        from .asr import resolve_model_identity

        offline_asr = config.asr.model_copy(update={"local_files_only": True})
        identity = resolve_model_identity(offline_asr)
        add(
            "asr_assets",
            True,
            {
                "model": identity["model"],
                "path": identity["path"],
                "digest": identity["digest"],
                "note": "Offline asset validation; real ASR inference NOT_RUN",
            },
            "assets",
        )
    except Exception as error:
        add("asr_assets", False, str(error), "assets")
    disk = shutil.disk_usage(storage_path)
    add("storage", disk.free > 2 * 1024**3, {"free_gib": round(disk.free / 1024**3, 2)})
    return {
        "environment": environment_snapshot(),
        "checks": checks,
        "installation_ok": all(x["status"] == "PASS" for x in checks if x["kind"] == "installation"),
        "ready": all(
            x["status"] == "PASS" for x in checks if x["name"] != "gpu" or config.asr.device == "cuda"
        ),
        "inference": "LLM_PROBED" if infer else "NOT_RUN",
        "asr_inference": "NOT_RUN",
    }

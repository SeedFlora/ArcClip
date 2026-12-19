"""Persistent local job queue and isolated pipeline worker for the web application.

The server owns the queue; expensive work runs in a child process, so cancelling
a render or an ASR run can terminate its complete process tree. Progress comes
from pipeline callbacks and stage artifacts, never from an invented percentage.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import psutil
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .cache import atomic_json, read_json, stable_hash
from .config import ROOT
from .schemas import TranslationMode

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_ownership(path: Path) -> dict:
    try:
        value = read_json(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def project_id(project: Path) -> str:
    """Stable opaque identifier independent of the source's human-readable name."""
    return stable_hash({"project_folder": project.name})[:24]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume: bool = True


class ProcessOptions(Options):
    source_path: str = Field(min_length=1, max_length=32768)
    title: str = Field(default="", max_length=500)
    # Original video URL for posting attribution; blank means "not recorded" (kept from an earlier run).
    source_url: str | None = Field(default=None, max_length=2048)
    creator: str = Field(default="", max_length=180)
    creator_display_name: str | None = Field(default=None, max_length=180)
    permission_confirmed: bool = False
    permission_note: str = Field(default="", max_length=2000)
    top_k: int = Field(default=6, ge=1, le=12)
    sample_start_s: FiniteFloat = Field(default=0, ge=0)
    sample_end_s: FiniteFloat | None = Field(default=None, gt=0)
    mode: TranslationMode = TranslationMode.context
    glossary_path: str | None = Field(default=None, max_length=32768)
    analysis_only: bool = False
    skip_render: bool = False
    profile: Literal["laptop", "cpu"] = "laptop"
    audio_track: int = Field(default=0, ge=0, le=32)
    llm_model: str | None = Field(default=None, min_length=1, max_length=128)
    llm_device: Literal["auto", "cpu"] = "auto"

    @field_validator("llm_model")
    @classmethod
    def local_model_name(cls, value):
        if value is not None and (
            not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?",
                value,
            )
            or value.casefold().endswith(":cloud")
        ):
            raise ValueError("Gunakan nama model lokal Ollama yang valid, tanpa URL atau tag cloud")
        return value

    @field_validator("source_url")
    @classmethod
    def original_url(cls, value):
        value = (value or "").strip()
        if not value:
            return None
        if not re.fullmatch(r"https?://\S+", value, flags=re.IGNORECASE):
            raise ValueError("URL video asli harus diawali http:// atau https:// tanpa spasi")
        return value

    @model_validator(mode="after")
    def valid_interval(self):
        if self.sample_end_s is not None and self.sample_end_s <= self.sample_start_s:
            raise ValueError("Batas akhir sampel harus lebih besar dari batas awal")
        if not self.permission_confirmed:
            raise ValueError("Konfirmasi izin pemrosesan video wajib dicentang")
        return self


def process_config(options: ProcessOptions):
    """Apply explicit new-import choices; existing and research configs stay intact."""
    from .config import Config, load_config

    config = load_config(options.profile)
    if config.research and (options.llm_model is not None or options.llm_device != "auto"):
        raise ValueError("Model penelitian dibekukan; pilihan model/perangkat hanya untuk proyek aplikasi.")
    config.highlight.top_k = options.top_k
    if options.llm_model is not None:
        config.llm.model = options.llm_model
    if options.llm_device == "cpu":
        config.llm.num_gpu = 0
    return Config.model_validate(config.model_dump(mode="json"))


class EditorialOptions(Options):
    creator_display_name: str | None = Field(default=None, max_length=180)


class TranslationOptions(Options):
    mode: TranslationMode = TranslationMode.context
    glossary_path: str | None = Field(default=None, max_length=32768)
    all_segments: bool = False


class ExportOptions(Options):
    mode: TranslationMode = TranslationMode.context_glossary
    subtitle_font_size: int | None = Field(default=None, ge=36, le=100)
    render_formats: Literal["both", "landscape", "shorts"] | None = None


def export_with_options(project: Path, options: ExportOptions) -> list[dict]:
    """Save explicit display settings and render under the same project lock."""
    from .cache import project_lock
    from .config import Config
    from .pipeline import _export_project

    with project_lock(project):
        config = Config.model_validate(read_json(project / "config.json"))
        changed = options.subtitle_font_size is not None or options.render_formats is not None
        if config.research and changed:
            raise ValueError("Pengaturan render eksperimen penelitian dibekukan; gunakan proyek aplikasi.")
        if options.subtitle_font_size is not None:
            config.youtube.landscape_font_size = options.subtitle_font_size
            config.youtube.shorts_font_size = round(options.subtitle_font_size * 1.2)
        if options.render_formats is not None:
            config.youtube.enabled = True
            config.youtube.formats = (
                ["landscape", "shorts"] if options.render_formats == "both" else [options.render_formats]
            )
        if changed:
            atomic_json(project / "config.json", config)
        return _export_project(project, config, mode=options.mode, resume=options.resume)


class PreviewOptions(Options):
    clip_id: str = Field(min_length=1, max_length=100)
    start_s: FiniteFloat | None = Field(default=None, ge=0)
    end_s: FiniteFloat | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def valid_interval(self):
        if self.start_s is not None and self.end_s is not None:
            if self.end_s <= self.start_s or self.end_s - self.start_s > 120:
                raise ValueError("Preview harus berdurasi positif dan maksimal 120 detik")
        return self


OPTION_TYPES = {
    "process": ProcessOptions,
    "editorial": EditorialOptions,
    "translate": TranslationOptions,
    "export": ExportOptions,
    "preview": PreviewOptions,
}


def stop_process_tree(process: subprocess.Popen) -> None:
    """Terminate only the server-created job and its descendants."""
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.Error:
                pass
        try:
            parent.terminate()
        except psutil.Error:
            pass
        _, alive = psutil.wait_procs([*children, parent], timeout=2)
        for item in alive:
            try:
                item.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass


class JobManager:
    def __init__(self, output_root: Path):
        self.output_root = output_root.resolve()
        self.root = self.output_root / ".web" / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active: dict[str, subprocess.Popen] = {}
        self._worker_lock = FileLock(str(self.root.parent / "worker.lock"), timeout=0)

    def _path(self, ident: str, suffix: str = ".json") -> Path:
        if len(ident) != 32 or any(c not in "0123456789abcdef" for c in ident):
            raise KeyError("Job tidak ditemukan")
        return self.root / (ident + suffix)

    def _read(self, ident: str) -> dict:
        try:
            return read_json(self._path(ident))
        except FileNotFoundError as exc:
            raise KeyError("Job tidak ditemukan") from exc

    def _save(self, record: dict) -> None:
        atomic_json(self._path(record["id"]), record)

    def start(self) -> None:
        if self._thread:
            return
        try:
            self._worker_lock.acquire()
        except Timeout as exc:
            raise RuntimeError("Worker dashboard lain sedang aktif pada direktori output ini") from exc
        with self._lock:
            for path in self.root.glob("*.json"):
                if len(path.stem) != 32:
                    continue
                try:
                    record = read_json(path)
                    if record.get("status") == "running":
                        record.update(
                            status="interrupted",
                            finished_at=utc_now(),
                            message="Proses terputus saat server berhenti; coba ulang untuk memakai cache.",
                            error="Server sebelumnya berhenti sebelum job selesai",
                        )
                        self._save(record)
                except (OSError, ValueError, KeyError):
                    continue
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vtubeclip-web-worker")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            active = list(self._active.items())
        for ident, process in active:
            stop_process_tree(process)
            with self._lock:
                record = self._read(ident)
                if record["status"] == "running":
                    record.update(status="interrupted", finished_at=utc_now(), message="Server dihentikan")
                    self._save(record)
        if self._thread:
            self._thread.join(timeout=15)
        if self._worker_lock.is_locked:
            self._worker_lock.release()

    def submit(self, action: str, options: dict, project: Path | None = None) -> dict:
        ident = uuid.uuid4().hex
        record = {
            "id": ident,
            "action": action,
            "options": options,
            "project_path": str(project) if project else None,
            "output_root": str(self.output_root),
            "project_id": project_id(project) if project else None,
            "status": "queued",
            "created_at": utc_now(),
            "started_at": None,
            "finished_at": None,
            "message": "Menunggu giliran worker lokal",
            "error": None,
            "result": None,
        }
        with self._lock:
            self._save(record)
        self._wake.set()
        return self.get(ident)

    def get(self, ident: str) -> dict:
        with self._lock:
            record = self._read(ident)
        result = {k: v for k, v in record.items() if k not in {"project_path", "output_root"}}
        result["stages"] = []
        progress_path = self._path(ident, ".progress.json")
        progress = {}
        if progress_path.is_file():
            try:
                progress = read_json(progress_path)
                result["stages"] = progress.get("stages", [])
                if result["status"] == "running":
                    result["message"] = progress.get("message", result["message"])
                result["progress_updated_at"] = progress.get("updated_at")
            except (OSError, ValueError):
                pass
        project_path = record.get("project_path") or progress.get("project_path")
        project = Path(project_path) if project_path else None
        if project and project.resolve().parent != self.output_root:
            project = None
        if project:
            result["project_id"] = project_id(project)
        if project and record.get("started_at"):
            since = datetime.fromisoformat(record["started_at"]).timestamp()
            rows = {item.get("stage"): item for item in result["stages"]}
            for path in (project / "status").glob("*.json"):
                try:
                    if path.stat().st_mtime >= since:
                        item = read_json(path)
                        rows[item["stage"]] = item
                except (OSError, ValueError, KeyError):
                    continue
            result["stages"] = list(rows.values())
        log_path = self._path(ident, ".log")
        result["log_tail"] = ""
        if log_path.is_file():
            try:
                with log_path.open("rb") as handle:
                    handle.seek(max(0, log_path.stat().st_size - 5000))
                    result["log_tail"] = handle.read().decode("utf-8", errors="replace")
            except OSError:
                pass
        cleanup = self._path(ident, ".ownership.json")
        if cleanup.is_file():
            owned = _read_ownership(cleanup)
            if owned:
                result["model_cleanup"] = {
                    key: owned.get(key) for key in ("cleanup_status", "cleanup_error", "owned")
                }
        return result

    def _cleanup_owned_model(self, ident: str) -> None:
        """A killed worker cannot run OllamaClient.close; honor its durable ownership.

        A marker is emitted immediately before an owned request, after the
        existing client's pre-existing-model check. Unrelated/preloaded models
        have no marker and are never unloaded by cancellation.
        """
        marker = self._path(ident, ".ownership.json")
        if not marker.is_file():
            return
        ownership = _read_ownership(marker)
        if not ownership.get("owned") or not ownership.get("digest"):
            return
        from .config import LLMConfig

        try:
            config = LLMConfig.model_validate(ownership["config"])
            with httpx.Client(timeout=3, trust_env=False) as client:
                running = client.get(config.base_url + "/api/ps")
                running.raise_for_status()
                if any(
                    item.get("digest") == ownership["digest"] for item in running.json().get("models", [])
                ):
                    response = client.post(
                        config.base_url + "/api/generate",
                        json={"model": config.model, "keep_alive": 0, "stream": False},
                    )
                    response.raise_for_status()
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        current = client.get(config.base_url + "/api/ps")
                        current.raise_for_status()
                        if not any(
                            item.get("digest") == ownership["digest"]
                            for item in current.json().get("models", [])
                        ):
                            break
                        time.sleep(0.1)
                    else:
                        raise RuntimeError("Model milik job belum dilepas oleh Ollama")
            ownership.update(owned=False, cleanup_status="released", cleaned_at=utc_now())
        except (httpx.HTTPError, ValueError, RuntimeError, KeyError) as exc:
            ownership.update(cleanup_status="failed", cleanup_error=str(exc), cleaned_at=utc_now())
        atomic_json(marker, ownership)

    def list(self) -> list[dict]:
        rows = []
        for path in self.root.glob("*.json"):
            if len(path.stem) != 32:
                continue
            try:
                rows.append(self.get(path.stem))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    def cancel(self, ident: str) -> dict:
        with self._lock:
            record = self._read(ident)
            if record["status"] in TERMINAL:
                return self.get(ident)
            process = self._active.get(ident)
            record.update(status="cancelled", finished_at=utc_now(), message="Dibatalkan pengguna")
            self._save(record)
        if process:
            stop_process_tree(process)
        return self.get(ident)

    def retry(self, ident: str) -> dict:
        with self._lock:
            record = self._read(ident)
        if record["status"] not in {"failed", "cancelled", "interrupted"}:
            raise ValueError("Hanya job gagal, terputus, atau dibatalkan yang dapat dicoba ulang")
        project = Path(record["project_path"]) if record.get("project_path") else None
        return self.submit(record["action"], {**record["options"], "resume": True}, project)

    def _loop(self) -> None:
        while not self._stop.is_set():
            pending = [row for row in self.list() if row["status"] == "queued"]
            if not pending:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            ident = min(pending, key=lambda row: row["created_at"])["id"]
            try:
                self._run(ident)
            except Exception as exc:
                with self._lock:
                    record = self._read(ident)
                    if record["status"] == "running":
                        record.update(
                            status="failed", error=str(exc), message="Job gagal", finished_at=utc_now()
                        )
                        self._save(record)

    def _run(self, ident: str) -> None:
        with self._lock:
            record = self._read(ident)
            if record["status"] != "queued":
                return
            record.update(status="running", started_at=utc_now(), message="Memulai proses lokal")
            self._save(record)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            # Windows hides the subprocess without opening another console.
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            handle = self._path(ident, ".log").open("wb")
            try:
                process = subprocess.Popen(
                    [sys.executable, "-m", "vtubeclip.web_jobs", "--run-job", str(self._path(ident))],
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    env=env,
                    shell=False,
                    creationflags=creationflags,
                )
            except BaseException:
                handle.close()
                raise
            self._active[ident] = process
        try:
            while process.poll() is None:
                if self._stop.wait(0.2):
                    stop_process_tree(process)
                    break
            process.wait(timeout=5)
            result_path = self._path(ident, ".result.json")
            outcome = read_json(result_path) if result_path.is_file() else {}
            with self._lock:
                record = self._read(ident)
                if record["status"] != "running":
                    return
                if process.returncode == 0 and outcome.get("ok"):
                    record.update(
                        status="completed",
                        message="Selesai",
                        result=outcome.get("result"),
                        error=None,
                    )
                    result_project = outcome.get("project_path")
                    if result_project:
                        project = Path(result_project)
                        if (
                            project.resolve().parent == self.output_root
                            and (project / "video.json").is_file()
                        ):
                            record["project_path"] = str(project.resolve())
                            record["project_id"] = project_id(project)
                else:
                    record.update(
                        status="failed",
                        message="Proses gagal; periksa detail lalu coba ulang",
                        error=outcome.get("error") or f"Worker berhenti dengan kode {process.returncode}",
                    )
                record["finished_at"] = utc_now()
                self._save(record)
        finally:
            handle.close()
            self._cleanup_owned_model(ident)
            with self._lock:
                self._active.pop(ident, None)


def run_job(path: Path) -> int:
    """Entry point in a child process. Raw inference is never run on server startup."""
    from . import llm

    ownership_path = path.with_name(path.stem + ".ownership.json")
    original_client = llm.OllamaClient

    class OwnedWorkerClient(original_client):
        def _post(self, route, payload):
            if route == "/api/generate" and payload.get("keep_alive") != 0 and self._owned:
                atomic_json(
                    ownership_path,
                    {
                        "owned": True,
                        "digest": self.digest,
                        "config": self.config.model_dump(mode="json"),
                        "worker_pid": os.getpid(),
                        "claimed_at": utc_now(),
                    },
                )
            return super()._post(route, payload)

        def unload(self):
            super().unload()
            if not self._owned and ownership_path.is_file():
                ownership = read_json(ownership_path)
                ownership.update(owned=False, cleanup_status="released_by_worker", cleaned_at=utc_now())
                atomic_json(ownership_path, ownership)

    # This substitution is isolated to this dedicated subprocess. The actual
    # client retains all of its metadata checks and ownership semantics.
    llm.OllamaClient = OwnedWorkerClient
    from .pipeline import (
        editorialize_project,
        preview_clip,
        process_video,
        translate_project,
    )

    record = read_json(path)
    progress_path = path.with_name(path.stem + ".progress.json")
    result_path = path.with_name(path.stem + ".result.json")
    stages = []

    def progress(stage: str, state: str, detail: str = ""):
        existing = next((item for item in stages if item["stage"] == stage), None)
        item = {"stage": stage, "status": state, "detail": detail}
        if existing:
            stages[stages.index(existing)] = item
        else:
            stages.append(item)
        discovered = project
        if discovered is None and record["action"] == "process":
            for candidate in Path(record["output_root"]).glob("video_*"):
                try:
                    video = read_json(candidate / "video.json")
                    sample = read_json(candidate / "sampling.json")
                    if video.get("source_path") == record["options"]["source_path"] and sample.get(
                        "start_s"
                    ) == record["options"].get("sample_start_s", 0):
                        requested_end = record["options"].get("sample_end_s")
                        if requested_end is None or sample.get("end_s") == requested_end:
                            discovered = candidate
                            break
                except (OSError, ValueError):
                    continue
        atomic_json(
            progress_path,
            {
                "stages": stages,
                "message": f"{stage}: {state} {detail}".strip(),
                "updated_at": utc_now(),
                "project_path": str(discovered) if discovered else None,
            },
        )

    project = Path(record["project_path"]) if record.get("project_path") else None
    try:
        action = record["action"]
        options = OPTION_TYPES[action].model_validate(record["options"])
        if action == "process":
            progress("import", "running", "Memeriksa sumber dan menghitung hash file")
            config = process_config(options)
            project = process_video(
                Path(options.source_path),
                config,
                Path(record["output_root"]),
                title=options.title,
                creator=options.creator,
                creator_display_name=options.creator_display_name,
                source_url=options.source_url,
                permission_note=options.permission_note
                or "Pengguna mengizinkan pemrosesan file lokal melalui dashboard.",
                permission_confirmed=options.permission_confirmed,
                audio_track=options.audio_track,
                mode=options.mode,
                glossary=Path(options.glossary_path) if options.glossary_path else None,
                resume=options.resume,
                translate=not options.analysis_only,
                render=not options.analysis_only and not options.skip_render,
                sample_start_s=options.sample_start_s,
                sample_end_s=options.sample_end_s,
                progress=progress,
            )
            progress("import", "completed", "Video tersimpan dalam library")
            result = {"project_id": project_id(project)}
        elif action == "editorial":
            progress("editorial", "running", "Menyusun judul, caption, dan inti cerita")
            rows = editorialize_project(
                project, creator_display_name=options.creator_display_name, resume=options.resume
            )
            result = {"editorial_count": len(rows), "project_id": project_id(project)}
            progress("editorial", "completed")
        elif action == "translate":
            progress(f"translation_{options.mode.value}", "running")
            rows = translate_project(
                project,
                mode=options.mode,
                glossary=Path(options.glossary_path) if options.glossary_path else None,
                resume=options.resume,
                all_segments=options.all_segments,
            )
            result = {"translation_count": len(rows.translations), "project_id": project_id(project)}
            progress(f"translation_{options.mode.value}", "completed")
        elif action == "export":
            progress(f"render_{options.mode.value}", "running", "Menyusun subtitle dan video")
            rows = export_with_options(project, options)
            result = {
                "export_count": len(rows),
                "video_variant_count": sum(len(row.get("youtube_variants", {})) for row in rows),
                "project_id": project_id(project),
            }
            progress(f"render_{options.mode.value}", "completed")
        elif action == "preview":
            progress("preview", "running", "Menyiapkan preview maksimal 120 detik")
            output = preview_clip(project, options.clip_id, options.start_s, options.end_s)
            relative = output.resolve().relative_to(project.resolve()).as_posix()
            result = {"project_id": project_id(project), "preview_path": relative, "clip_id": options.clip_id}
            atomic_json(
                project / ".web" / "previews" / f"{stable_hash(options.clip_id)[:24]}.json",
                {
                    "clip_id": options.clip_id,
                    "path": relative,
                    "start_s": options.start_s,
                    "end_s": options.end_s,
                },
            )
            progress("preview", "completed")
        else:
            raise ValueError("Unknown action")
        atomic_json(result_path, {"ok": True, "result": result, "project_path": str(project)})
        return 0
    except Exception as exc:
        traceback.print_exc()
        atomic_json(result_path, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-job", type=Path, required=True)
    sys.exit(run_job(parser.parse_args().run_job))

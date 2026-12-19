"""Content addressed stage cache, atomic artifacts and cross-process project locks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock, Timeout
from pydantic import BaseModel


def _json_default(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=_json_default)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default) + "\n"
    fd, name = tempfile.mkstemp(prefix=".atomic-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


@contextmanager
def project_lock(project: str | Path):
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(project / ".project.lock"), timeout=0)
    try:
        with lock:
            yield
    except Timeout as error:
        raise RuntimeError(f"Project sedang digunakan proses lain: {project}") from error


class StageCache:
    def __init__(self, root: str | Path, progress: Callable | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.progress = progress
        self.last_cache_hit = False

    def run(self, stage: str, key: str, fn: Callable[[], Any], resume: bool = True) -> Any:
        if not stage.replace("_", "").replace("-", "").isalnum() or not key.isalnum():
            raise ValueError("Unsafe stage cache name")
        folder = self.root / stage / key
        folder.mkdir(parents=True, exist_ok=True)
        status_path = folder / "status.json"
        artifact = folder / "result.json"
        with FileLock(str(folder / ".stage.lock"), timeout=0):
            previous = read_json(status_path) if status_path.exists() else {}
            if previous:
                # Retain the preceding attempt, including failures, before replacing current status.
                with (folder / "attempt_history.jsonl").open("a", encoding="utf-8") as history:
                    history.write(json.dumps(previous, ensure_ascii=False, allow_nan=False) + "\n")
            self.last_cache_hit = False
            if resume and previous.get("status") == "completed" and artifact.exists():
                if previous.get("artifact_hash") == file_sha256(artifact):
                    self.last_cache_hit = True
                    if self.progress:
                        self.progress(stage, "completed", "cache hit")
                    return read_json(artifact)
            if previous.get("status") == "running":
                atomic_json(
                    folder / "interrupted.json",
                    {**previous, "status": "failed", "error": "Previous process interrupted"},
                )
            atomic_json(status_path, {"stage": stage, "key": key, "status": "pending"})
            started = time.perf_counter()
            atomic_json(
                status_path, {"stage": stage, "key": key, "status": "running", "started_unix": time.time()}
            )
            if self.progress:
                self.progress(stage, "running", "")
            try:
                value = fn()
                atomic_json(artifact, value)
                atomic_json(
                    status_path,
                    {
                        "stage": stage,
                        "key": key,
                        "status": "completed",
                        "duration_s": time.perf_counter() - started,
                        "artifact_hash": file_sha256(artifact),
                    },
                )
                if self.progress:
                    self.progress(stage, "completed", "")
                return read_json(artifact)
            except BaseException as error:
                atomic_json(
                    status_path,
                    {
                        "stage": stage,
                        "key": key,
                        "status": "failed",
                        "duration_s": time.perf_counter() - started,
                        "error": f"{type(error).__name__}: {error}",
                    },
                )
                if self.progress:
                    self.progress(stage, "failed", str(error))
                raise

"""Keep Windows runtime DLL directories registered for the process lifetime."""

from __future__ import annotations

import ctypes
import os
import shutil
from pathlib import Path

_HANDLES = []
_REGISTERED: list[str] = []
_LIBRARIES = []


def register_windows_dlls() -> list[str]:
    if os.name != "nt":
        return []
    candidates = [Path(p) for p in os.getenv("VTUBECLIP_DLL_DIRS", "").split(os.pathsep) if p]
    # Ollama's installed CUDA 12 runtime can already supply cuBLAS. No DLLs are copied or redistributed.
    ollama = shutil.which("ollama")
    if ollama:
        candidates.append(Path(ollama).parent / "lib" / "ollama" / "cuda_v12")
    cuda = os.getenv("CUDA_PATH")
    if cuda:
        candidates.append(Path(cuda) / "bin")
    for candidate in candidates:
        path = str(candidate.resolve())
        if candidate.is_dir() and path not in _REGISTERED:
            _HANDLES.append(os.add_dll_directory(path))
            # CTranslate2 uses LoadLibrary for some optional CUDA libraries,
            # which may ignore Python's AddDllDirectory search flags.
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
                library = candidate / name
                if library.is_file():
                    _LIBRARIES.append(ctypes.WinDLL(str(library)))
            _REGISTERED.append(path)
    return list(_REGISTERED)

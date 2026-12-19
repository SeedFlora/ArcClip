"""Re-run all A2 analyses (read-only inputs; outputs only in this folder).

Usage (from any directory):
    set PYTHONIOENCODING=utf-8
    <PROJECT_ROOT>\\.venv\\Scripts\\python.exe <PROJECT_ROOT>\\outputs\\revision57\\analysis\\A2_pilot_requests\\run_all.py
Optional environment variables: PROJECT_ROOT (project root), OLLAMA_LOG_DIR
(folder holding Ollama server*.log; default %USERPROFILE%\\AppData\\Local\\Ollama).
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for script in ("reconcile_requests.py", "outlier_analysis.py", "selector_versions.py", "pilot_facts.py"):
    print(f"== {script}")
    runpy.run_path(str(HERE / script), run_name="__main__")

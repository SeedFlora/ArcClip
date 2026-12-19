#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
printf '%s\n' 'Install ffmpeg (with libass) and Ollama separately. Models: .venv/bin/python -m vtubeclip.cli prepare-models --profile cpu'
printf '%s\n' 'UI: .venv/bin/python -m streamlit run app.py'

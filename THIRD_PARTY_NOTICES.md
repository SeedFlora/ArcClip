# Third-party notices

VTubeClip Local integrates existing libraries and pretrained models. Their
authors retain their copyrights. Application integration, synthetic test
fixtures, and generated research templates do not establish ownership of a
creator's source recording. Source recordings and model weights are not
committed to this repository.

This record was checked on **2026-10-01** using the installed Python 3.11
environment, distribution metadata and the upstream sources linked below.
Versions in this table are installed versions, not a claim that real ASR or
LLM inference succeeded. `requirements-lock.txt` records the full dependency
set. [third_party/installed_packages.json](third_party/installed_packages.json)
records transitive packages and the hashes/locations of copied wheel notices.
Verbatim notices are preserved in [third_party/licenses](third_party/licenses).
For five wheels without a standalone license file, verified upstream texts
were copied separately; their URLs, dates and hashes are recorded in
[third_party/upstream_notices.json](third_party/upstream_notices.json).

The local dashboard additions were inventoried on **2026-10-02**. The Python
inventory now includes FastAPI 0.142.2, Uvicorn 0.54.0 and Playwright 1.63.0
(browser testing). Their actual distribution notices are copied with the
other wheels. The React, React DOM, Lucide and Vite frontend dependency tree
is separately locked in `frontend/package-lock.json`. Installed npm metadata,
versions and copied notice hashes are in
[third_party/frontend_inventory.json](third_party/frontend_inventory.json),
with verbatim texts in [third_party/frontend_licenses](third_party/frontend_licenses).
Optional platform packages absent on Windows are recorded as not installed.
The frontend uses system fonts; no external font service is required.

| Component and upstream attribution | Installed version | Declared license and source |
| --- | --- | --- |
| faster-whisper — SYSTRAN | 1.2.1 | [MIT](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE) |
| CTranslate2 — OpenNMT contributors | 4.8.2 | [MIT](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE) |
| HTTPX — Encode contributors | 0.28.1 | [BSD-3-Clause](https://github.com/encode/httpx/blob/master/LICENSE.md) |
| Pydantic — Pydantic contributors | 2.13.5 | [MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| PyYAML — Kirill Simonov and contributors | 6.0.3 | [MIT](https://github.com/yaml/pyyaml/blob/main/LICENSE) |
| pysubs2 — pysubs2 contributors | 1.8.1 | [MIT](https://github.com/tkarabela/pysubs2/blob/master/LICENSE.txt) |
| Typer — Sebastián Ramírez and contributors | 0.27.2 | [MIT](https://github.com/fastapi/typer/blob/master/LICENSE) |
| Streamlit — Streamlit contributors | 1.64.0 | [Apache-2.0](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| pandas — pandas contributors | 3.0.6 | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) |
| Matplotlib — Matplotlib Development Team | 3.11.2 | [Matplotlib license based on PSF terms, plus vendored notices](https://matplotlib.org/stable/project/license.html) |
| SacreBLEU — Matt Post and contributors | 2.6.0 | [Apache-2.0](https://github.com/mjpost/sacrebleu/blob/master/LICENSE.txt) |
| jiwer — jiwer contributors | 4.0.0 | [Apache-2.0](https://github.com/jitsi/jiwer/blob/master/LICENSE) |
| filelock — filelock contributors | 3.32.7 | [MIT](https://github.com/tox-dev/filelock/blob/main/LICENSE) |
| psutil — Giampaolo Rodolà and contributors | 7.2.2 | [BSD-3-Clause](https://github.com/giampaolo/psutil/blob/master/LICENSE) |
| NumPy — NumPy contributors | 2.4.6 | Core BSD-3-Clause; installed wheel expression is `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`; [upstream notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| ONNX Runtime — Microsoft and contributors | 1.30.0 | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| PyAV — PyAV contributors | 18.1.0 | Python binding [BSD-3-Clause](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt); bundled FFmpeg libraries have their own terms |
| Hugging Face Hub — Hugging Face contributors | 1.33.0 | [Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |
| Hugging Face Tokenizers — Hugging Face contributors | 0.23.2 | [Apache-2.0](https://github.com/huggingface/tokenizers/blob/main/LICENSE); installed wheel declares classifier but lacks a separate license file |
| pytest — pytest contributors | 9.1.1 | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| Ruff — Astral and contributors | 0.16.9 | [MIT](https://github.com/astral-sh/ruff/blob/main/LICENSE) |

Transitive wheels also include licenses such as MPL-2.0 (Certifi),
MPL-2.0/MIT (tqdm), Apache-2.0/CNRI-Python (regex), and font-specific terms.
The inventory preserves their declared expressions and available notices;
it does not silently relicense them as MIT. Matplotlib's bundled fonts and
PyAV's native dependencies deserve separate attention when bundling a binary
distribution. Fonts selected by Windows/libass are system assets and are not
copied into this repository.

## External executable and model assets

| Asset | Verification and attribution |
| --- | --- |
| FFmpeg and ffprobe | FFmpeg developers; the tested executable identifies itself as `9.0.2-essentials_build-www.gyan.dev`. Its own `ffmpeg -L` reports **GPL version 3 or later**. The original build license is copied under `third_party/licenses/ffmpeg/`. [Exact build release](https://github.com/GyanD/codexffmpeg/releases/tag/9.0.2), [FFmpeg license/build explanation](https://ffmpeg.org/legal.html). The repository invokes this separate executable and excludes its binary from Git. |
| libass | libass contributors; [ISC license](https://github.com/libass/libass/blob/master/COPYING). It is provided by the selected FFmpeg build rather than compiled into this application's Python code. |
| Ollama | Ollama contributors; [MIT](https://github.com/ollama/ollama/blob/main/LICENSE). Installed separately; model licenses are independent of the runtime license. |
| Whisper medium / optional large-v3 | OpenAI Whisper authors; [MIT](https://github.com/openai/whisper/blob/main/LICENSE). The default converted model's [SYSTRAN model card](https://huggingface.co/Systran/faster-whisper-medium) identifies its license as MIT. Conversion does not represent new model training by this project. |
| qwen3:8b / manual alternative qwen3:4b | Qwen team; official [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) and [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B) identify **Apache-2.0**. [Model license text](https://huggingface.co/Qwen/Qwen3-4B/raw/main/LICENSE). Ollama model tags are mutable; the pipeline records the actual digest and does not invent a fixed digest here. |

CUDA, cuDNN, NVIDIA drivers, Windows and third-party system fonts are
separately installed assets. Their binaries are not redistributed here.
No cloud account or proprietary translation API is required by the application.

## Updating or redistributing this integration

After changing the installed environment, refresh the local evidence with:

```powershell
.\.venv\Scripts\python.exe scripts\license_inventory.py
```

The script runs offline and copies license/notice files from the environment
verbatim. It does not download model weights or software. Entries marked
`missing_wheel_license_file` require consulting the linked upstream project
before assembling a redistributed bundle. Check the selected model revision
and FFmpeg build again if either asset changes. Preserve copyright, license,
NOTICE and corresponding-source obligations of any third-party components
actually included in a distribution; this attribution inventory does not
replace their full terms. Permission to process source recordings is recorded
separately in each project and is not supplied by these software licenses.

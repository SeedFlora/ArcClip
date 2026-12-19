# ArcClip — anonymised artifact package (revision of submission #57)

The package name in the code is `vtubeclip`; the paper calls the system **ArcClip**.
This archive contains code and aggregate evidence only. It contains **no** source video, audio,
transcript, translation, posting text or rendered clip: the pilot recording has no documented
permission from its creator or rights holder, so none of its content is redistributed.

## Contents

| Path | What it is |
|---|---|
| `src/vtubeclip/` | pipeline, research runner, evaluator, dashboard API |
| `src/vtubeclip/prompts/*.txt` | all LLM system prompts (SHA-256 in `PROMPTS_AND_SCHEMAS.json`) |
| `PROMPTS_AND_SCHEMAS.json` | SHA-256 of every prompt and of every JSON schema sent to Ollama as a structured-output `format` (with its call site), the schemas themselves, the three configuration profiles, model digests and tool versions |
| `configs/` | `laptop`, `cpu` and `research` profiles; a synthetic example glossary |
| `tests/` | unit and integration tests on synthetic fixtures with expected outputs |
| `frontend/` | React dashboard sources (no build output, no `node_modules`) |
| `research/evaluation_protocol.md` | evaluation protocol with research questions RQ1–RQ4, acceptance criteria and rubrics (supersedes the October 2026 protocol) |
| `revision57/analysis/` | scripts that rebuilt the paper's request accounting, selection funnel, delivery checks and literature checks from the audit records |
| `revision57/experiments/` | identifier-versus-timestamp ablation (B1; Table 4 = `rescored.json`, paired tests = `paired_stats.json`), fixed-workload benchmark (B2; `summary.json`, `posthoc.json`), chunk-edge re-transcription (B3), machine description, quiet-gate and queue scripts |
| `revision57/analysis/` outputs | de-identified request accounting, selection funnel (with one example per transition), selector versions, outlier analysis and delivery/sync checks behind Sections 3.1–3.3 (see "Analysis outputs and code state") |
| `revision57/tests/` | JUnit reports and logs of the final test runs |
| `revision57/figures/` | script that renders the delivery layout on a synthetic frame |
| `MANIFEST.sha256` | SHA-256 and size of every file in this archive |

Absolute paths of the authors' machine were replaced by `<PROJECT_ROOT>`, `<USER_HOME>`,
`<OLLAMA_MODELS>`, `<ALT_OLLAMA_MODELS>` and `<ALT_STORE>` (in XML test reports as `[PROJECT_ROOT]`
etc., and the host name as `[HOST]`). The creator's name in synthetic test strings and UI placeholders
was replaced by a neutral label.

`THIRD_PARTY_NOTICES.md` and `requirements-lock.txt` refer to the project's licence inventory
(`third_party/`) and validation notes (`VALIDATION.md`). Neither is included: the package
redistributes no third-party code, binaries or models, and the validation notes name the source.

## Environment used in the paper

Windows 11, Intel Core i7-12700H, 32 GB RAM, NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB),
Python 3.11 with `requirements-lock.txt`, FFmpeg 9.0.2 (essentials build, libass, libx264),
Ollama 0.31.2, faster-whisper 1.2.1 with the Whisper medium snapshot
`08e178d48790749d25932bbc082711ddcfdfbc4f`, Qwen3 8B (`qwen3:8b`, Q4_K_M, Ollama digest
`500a1f06…`) and `qwen3:4b` (Thinking-2507 weights, reasoning disabled, digest `359d7dd4…`).
Full digests are in `PROMPTS_AND_SCHEMAS.json`.

## Tests

```
python -m pytest -q                      # default suite (synthetic fixtures, mocked models)
python -m pytest -q --run-media          # adds real FFmpeg rendering tests
python -m pytest -q --run-browser        # adds Chromium dashboard tests (needs the frontend build)
python -m pytest -q --run-integration    # opt-in real-model test: needs a permitted video,
                                         # the local models and environment variables named in
                                         # tests/test_integration.py; skipped otherwise
```

FFmpeg is not bundled: put `ffmpeg` and `ffprobe` on `PATH`, under `.tools/ffmpeg/`, or name them in
`VTUBECLIP_FFMPEG` and `VTUBECLIP_FFPROBE`. The browser tests need `npm ci && npm run build` in
`frontend/` and `python -m playwright install chromium`. Run from this directory with `src/` on
`PYTHONPATH` (or `pip install -e .`). Checked from this archive on the authors' machine, with their
Python environment and `PYTHONPATH` set to the archive's `src/` (each log's first line shows the
imported `vtubeclip` path): the default suite gives 285 passed and 22 skipped; with `--run-media` and
FFmpeg supplied, 298 passed and 9 skipped (8 browser tests and the real-model test); logs and JUnit
reports are `revision57/tests/archive_default.*` and `archive_media.*`. In the project tree, with media
and browser tests enabled, 306 passed and the real-model test was skipped
(`revision57/tests/pytest_media_browser.*`).

Synthetic fixtures are never used as research observations.

## Replaying cached artefacts versus fresh inference

*Replay (no model inference).* Exports are pure cache hits when the source file (SHA-256 checked),
the transcript, the translations and the export settings are unchanged: `vtubeclip export --project P
--mode M` needs FFmpeg and the original source but no model. Every Ollama client session (analysis,
translation, editorial) first runs one capability probe, so `vtubeclip run` issues up to three. The
translation and editorial caches hit with the same model name, digest, prompts and complete LLM
configuration (decoding options, time-out, retries, keep-alive, device placement and server URL);
the summary and selection caches additionally need the same Ollama version and model metadata,
because their keys hold the whole preflight identity. `process_video` also needs the local ASR model files.
The revision-57 analysis scripts only read audit records and recompute counts, keys and formatter
warnings; they do not call a model.

*Fresh inference.* Use a new `--output-root` (or `--no-resume`). ASR keeps faster-whisper's
temperature fallback, so a fresh transcript can differ, and then every downstream cache key changes.
Temperature 0 and seed 42 do not guarantee identical LLM output across Ollama versions or devices.

## Restart, cache invalidation and concurrency

* *Restart.* Every stage writes atomically and records pending, running, completed or failed status.
  A killed run is detected on restart: completed 900 s ASR chunks, translated targets, editorial drafts,
  rendered clips and video variants are kept; the interrupted ASR chunk, the summary and selection
  stages and the item in flight are recomputed. Each Ollama client session issues one capability probe:
  one per `translate` or `editorial` command, up to three per `vtubeclip run` or dashboard processing job.
* *Cache invalidation.* Keys hash the upstream artefacts, model names and digests, the complete LLM
  configuration (including time-out, retries, keep-alive and device placement), prompts and version
  labels; the summary and selection keys hold the whole model preflight identity (including the Ollama
  version), and only the editorial key hashes its JSON schema (other cached responses are re-validated
  against their schema when read). Changing a prompt, model, glossary entry (M2 only), time-out or
  CPU/GPU placement invalidates the dependent LLM caches; editing a translation, a Japanese correction or clip bounds invalidates
  renders. The selection policy version (`complete_arc_v6`) is part of the selection key. Render keys
  do not include the renderer version: after changing `media.py`, re-render explicitly. The original
  source URL is excluded from render keys, so adding it later updates posting text without re-rendering.
  The URL is recorded at import (`vtubeclip run --source-url` or the dashboard's import dialog; blank
  values count as not given, and only http(s) URLs are accepted) and is kept when a later run of the
  same project omits it; a re-import also keeps the project's saved export settings. To add the URL
  later, repeat the original import with identical options plus the URL, then export again: the import
  runs the LLM capability probe but otherwise hits the caches, and the export rewrites the posting files
  and `metadata.json` but no media. The file path, title, creator and permission note are part of the
  export key (a different path or title re-renders); a different mode or glossary translates again; a
  different sample interval or audio track selects another project folder; and a different profile,
  top-k, model or device re-runs the LLM stages. The posting draft (`posting.md`) opens its
  description, and the caption sidecar (`caption.txt`) opens, with the source title and URL; the
  dashboard's copy action adds the same lines; a missing URL holds the draft for review; and the
  dashboard marks an export as outdated when the recorded URL changes.
* *Concurrency.* One process holds a project (non-blocking lock; a second process fails immediately).
  The dashboard runs one job at a time; cancelled or interrupted jobs are retried as new jobs with
  resume. Separate projects may run concurrently from the CLI and share one Ollama server.
  Known issue: a cancelled dashboard job does not unload a model that the job loaded; it stays
  resident for the keep-alive period (10 min).

## Analysis outputs and code state

The `revision57/analysis/` outputs were generated from the audit records on 7 and 8 Nov 2026.
`reconciliation.json` re-validates all 204 translation attempts with the shipped validator: 202 pass and
the two copies of the Japanese source fail (Sect. 3.1). `selector_versions.json` was generated before
selector v6: its v5 label evidence (code line numbers) and prompt-file references describe the code of
that day, and the v5 prompt is `revision57/experiments/B1_id_vs_timestamp/prompt_id_v5.txt` (its SHA-256
equals the v5 `system_prompt_sha256` recorded there). Do not re-run `selector_versions.py` on the shipped
code: it reads the current prompt files and would label the v6 prompt as v5. `pilot_facts.json`, the
funnel's `paper_reconciliation` references the manuscript as first submitted (manuscript-revision
notes in `discrepancies_with_first_submission`, `recommendations_before_revision`, `funnel.md`
sections 10 and 12, and the `A4_literature/` bibliography scripts are omitted from this public
code repository). Section numbers map as follows: 2.1-2.3 (overview, ASR, identifier-constrained stages) are now
2.1-2.2; 2.4-2.6 (modes, formatting, provenance) are now 2.3; 2.7 (protocol) is now 2.5; 2.8 (pilot
data and setup) is now 2.6; and its Table 3 (stage runtimes) is now text in Sect. 3.2, while Table 3 is
now the selection funnel. The "Sections 2.7" in `pilot_facts.json` means the pilot setup (2.8 in the
first submission, now 2.6).

## Research runner

`vtubeclip experiment --manifest M --config configs/research.yaml --glossary G` runs the protocol of
`research/evaluation_protocol.md` (three development and nine test sources; M0, M1 and M2 on
identical targets). Separately, `vtubeclip translate --targets FILE` translates an explicit list of
target segment IDs (one per line). With `--frozen-clips CSV` (columns `source_id, clip_id, start_s, end_s,
annotator_id, selection_origin`), the runner skips summary and selection and translates an
independently selected clip list, so translation scores do not depend on selector success.
`vtubeclip evaluate --experiment E --references R --ratings T` computes CER, chrF++ and the human
rating summaries; without references and ratings it reports `NOT_EVALUATED`.

## Revision-57 experiments

* **B1, identifier versus timestamp references** (`experiments/B1_id_vs_timestamp/ablation.py`): the 108
  production selection chunks of the full-stream transcript, one request per chunk and condition, no
  retries; one checker scores both conditions (references resolve inside the chunk, a boundary within
  0.5 s of an utterance boundary, Eq. (1) with a < p, 30–90 s). `rescore.py` reads times on utterance
  junctions canonically and, as an upper bound, in the most favourable way; `paired_stats.py` gives the
  chunk-level exact McNemar tests. The per-run `summary.json` written by `ablation.py` used an earlier
  junction rule and is not included; Table 4 comes from `rescored.json`. Re-running needs the transcript,
  which is not included, and the v5 selection prompt, since the shipped prompt is v6 and `ablation.py`
  stops on it: `make_prompt_id_v5.py` rebuilds `prompt_id_v5.txt` (included; its SHA-256 equals
  `prompt_id_sha256` in `meta.json`), which is copied over `src/vtubeclip/prompts/highlights.txt`.
  `rescore.py` and `paired_stats.py` read the chunk budget (1280 tokens) from `meta.json`.
* **B2, fixed-workload benchmark** (`experiments/B2_config_benchmark/bench.py`): replays recorded request
  payloads with only the model and device changed, on private Ollama instances started with
  `GGML_CUDA_NO_PINNED=1` and `CUDA_MODULE_LOADING=LAZY` (to fit the machine's memory commitment; they
  do not change the arithmetic but may change load and transfer times, so comparisons with the original
  runs are indicative), after a quiet gate
  (GPU utilisation ≤ 5 %, CPU ≤ 40 %, device memory ≤ 1.5 GB, available commit ≥ 10 GiB for 30 s).
  The 8B model (C1, C2) was read from a USB hard disk and the 4B model (C3, C4) from a USB SSD, which
  affects load times. Resources are sampled with 0.5 s pauses (about every 0.6 to 0.7 s in practice).
  Ollama 0.31.2 serves the model through llama.cpp's `llama-server`, which reuses the prompt prefix held
  in its slot and keeps a host-memory prompt cache (default limit 8192 MiB, logged as `cache state`).
  The warm pass repeats the cold requests and is partly served from that cache, so cold-pass latencies
  represent new requests; the cache also counts towards the working set. Ollama's `prompt_eval_count`
  is the full prompt length; `prompt_cache.py` aligns each request with the server log and writes the
  tokens actually evaluated and the cache size per pass to `prompt_cache.json` (no text). Over the
  160 full-stream requests the cache reaches its limit; on a 32 GB machine this left little free commit.
* **B3, chunk edges** (`experiments/B3_chunk_edges/edges.py`): re-transcribes 60 s around each internal
  900 s edge and at eight mid-chunk controls; reports character disagreement between two automatic
  transcripts, not accuracy.

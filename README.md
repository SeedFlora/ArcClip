# ArcClip (`vtubeclip`)

Anonymised code, configurations, prompts, JSON schemas, synthetic test fixtures, analysis scripts, and text-free aggregate results for **ArcClip** (*An Offline, Provenance-Tracked Pipeline for VTuber Highlight Clipping and Context-Aware Japanese-to-English Subtitling*).

No source media, transcripts, translations, posting drafts, model weights, or manuscript files are distributed in this repository.

## Quick Start

```bash
pip install -e .
python -m pytest -q
```

For full documentation of contents, tests, replay versus fresh inference, cache invalidation, and experiment scripts, see [README_ARTIFACT.md](README_ARTIFACT.md).

- Prompt/schema SHA-256 hashes, config profiles, and model digests: `PROMPTS_AND_SCHEMAS.json`
- File integrity manifest: `MANIFEST.sha256`
- Evaluation protocol: `research/evaluation_protocol.md`
- License: `LICENSE`

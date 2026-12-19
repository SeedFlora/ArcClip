"""Build code_map.json: computed facts that back code_map.md and proposals.md.

Everything here is read-only with respect to the project. The script
* resolves file:line anchors in src/ and tests/ by regex (so line numbers are
  recomputed if the code changes),
* fingerprints prompts (SHA-256 of file bytes) and JSON schemas,
* inventories tests (AST definitions, pytest collection, markers, junit files),
* probes the current Eq. 1 validator on synthetic candidates (a == p),
* recomputes translation cache keys from saved artifacts to confirm the key
  composition, and checks attribution fields of saved projects/deliveries,
* summarizes audited LLM request records (statuses, options, error classes).

No GPU/LLM work. pytest is only invoked with --collect-only, without cache or
bytecode writes. No transcript text and no personal names are written.

Usage: <PROJECT_ROOT>\\.venv\\Scripts\\python.exe -B build_code_map.py
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import collections  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(r"<PROJECT_ROOT>")
SRC = ROOT / "src" / "vtubeclip"
TESTS = ROOT / "tests"
OUT = ROOT / "outputs"
HERE = Path(__file__).resolve().parent
PILOT = OUT / "video_e5d8005471cdccc8_c4db33ee"
ARC = OUT / "meaningful" / "video_e5d8005471cdccc8_c4db33ee"
FULL = OUT / "video_e5d8005471cdccc8_850a0554"

from vtubeclip.cache import file_sha256, stable_hash  # noqa: E402
from vtubeclip.config import Config  # noqa: E402
from vtubeclip.editorial import EditorialDraft  # noqa: E402
from vtubeclip.highlights import HighlightRepairResponse, HighlightResponse, validate_candidate  # noqa: E402
from vtubeclip.llm import _Probe, read_prompt  # noqa: E402
from vtubeclip.schemas import HighlightCandidate, Segment, Summary, Transcript, Translation, TranslationSet  # noqa: E402
from vtubeclip.translate import load_glossary, translation_payload  # noqa: E402


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- anchors
ANCHORS = [
    # (id, file, regex, description)
    ("hl.narrative_candidate", "src/vtubeclip/highlights.py", r"^class NarrativeCandidate", "fresh-candidate schema (setup/payoff required)"),
    ("hl.evidence_max2", "src/vtubeclip/highlights.py", r"evidence_segment_ids: list\[str\] = Field\(min_length=1, max_length=2\)", "JSON-schema bound: 1-2 evidence IDs"),
    ("hl.setup_field", "src/vtubeclip/highlights.py", r"setup_segment_id: str = Field\(min_length=1\)", "setup ID required (non-empty)"),
    ("hl.payoff_field", "src/vtubeclip/highlights.py", r"payoff_segment_id: str = Field\(min_length=1\)", "payoff ID required (non-empty)"),
    ("hl.response_max2", "src/vtubeclip/highlights.py", r"candidates: list\[NarrativeCandidate\] = Field\(max_length=2\)", "<=2 candidates per chunk"),
    ("hl.repair_max1", "src/vtubeclip/highlights.py", r"candidates: list\[NarrativeCandidate\] = Field\(max_length=1\)", "<=1 repaired candidate"),
    ("hl.payload", "src/vtubeclip/highlights.py", r"^def highlight_payload", "selection payload builder"),
    ("hl.payload_elapsed", "src/vtubeclip/highlights.py", r'"elapsed_s": round\(segment.start_s - origin, 3\)', "elapsed time (chunk-relative)"),
    ("hl.payload_duration", "src/vtubeclip/highlights.py", r'"duration_s": round\(segment.end_s - segment.start_s, 3\)', "segment duration"),
    ("hl.chunker", "src/vtubeclip/highlights.py", r"^def chunk_highlight_segments", "timing-enriched whole-segment chunker"),
    ("hl.chunk_overlap_step", "src/vtubeclip/highlights.py", r"start = max\(start \+ 1, end - overlap\)", "3-segment chunk overlap"),
    ("hl.validate_candidate", "src/vtubeclip/highlights.py", r"^def validate_candidate", "Eq. 1 structural validator"),
    ("hl.ids_known_allowed", "src/vtubeclip/highlights.py", r"if not ids <= index.keys\(\) or \(allowed_ids is not None and not ids <= allowed_ids\)", "start/end/evidence must exist and be in chunk"),
    ("hl.end_before_start", "src/vtubeclip/highlights.py", r"if end < start:", "s <= e"),
    ("hl.dup_evidence", "src/vtubeclip/highlights.py", r"if len\(candidate.evidence_segment_ids\) != len\(set\(candidate.evidence_segment_ids\)\)", "unique evidence"),
    ("hl.evidence_inside", "src/vtubeclip/highlights.py", r"if any\(not start <= index\[sid\] <= end", "E within [s,e]"),
    ("hl.anchor_known", "src/vtubeclip/highlights.py", r"if not anchors <= index.keys\(\) or \(allowed_ids", "setup/payoff exist and in chunk"),
    ("hl.anchor_order", "src/vtubeclip/highlights.py", r"if not start <= setup <=? payoff <= end:", "anchor order rule: v5 'setup <= payoff' (a == p allowed) or v6 'setup < payoff'"),
    ("hl.anchor_in_evidence", "src/vtubeclip/highlights.py", r"if not anchors <= set\(candidate.evidence_segment_ids\):", "{a,p} subset of E"),
    ("hl.brief_narratives", "src/vtubeclip/highlights.py", r"^def _validate_brief_narratives", "application validator used inside the request retry loop"),
    ("hl.word_caps", "src/vtubeclip/highlights.py", r"^NARRATIVE_WORD_CAPS", "16/40/40/30 word caps"),
    ("hl.candidate_duration", "src/vtubeclip/highlights.py", r"^def _candidate_duration", "duration = max end - start of s"),
    ("hl.dialogue_gate", "src/vtubeclip/highlights.py", r"^def _dialogue_gate", "no-speech majority gate"),
    ("hl.gate_rule", "src/vtubeclip/highlights.py", r'"passed": len\(flagged\) \* 2 <= len\(selected\)', "reject strict majority of high_no_speech_indicator"),
    ("hl.build_clip", "src/vtubeclip/highlights.py", r"^def build_clip", "clip construction from IDs"),
    ("hl.max_duration", "src/vtubeclip/highlights.py", r"if duration\(start, end\) > config.max_seconds:", "> 90 s rejected"),
    ("hl.min_duration_narrative", "src/vtubeclip/highlights.py", r"if duration\(start, end\) < config.min_seconds:", "< 30 s narrative rejected (no padding)"),
    ("hl.legacy_padding", "src/vtubeclip/highlights.py", r"for _ in range\(config.padding_segments\):", "legacy padded selector branch"),
    ("hl.legacy_extend", "src/vtubeclip/highlights.py", r"while duration\(start, end\) < config.min_seconds:", "legacy extension to min duration"),
    ("hl.clip_id", "src/vtubeclip/highlights.py", r'"clip-"', "deterministic clip ID"),
    ("hl.dedup", "src/vtubeclip/highlights.py", r"^def deduplicate_and_select", "rank, dedup by evidence tuple / time overlap, top-k"),
    ("hl.select", "src/vtubeclip/highlights.py", r"^def select_highlights", "selection driver"),
    ("hl.research_topk", "src/vtubeclip/highlights.py", r"if config.research and config.highlight.top_k > 3:", "research top-k <= 3"),
    ("hl.policy_label", "src/vtubeclip/highlights.py", r'"selection_policy": "complete_arc_v\d+"', "policy label in plan file"),
    ("hl.plan_path", "src/vtubeclip/highlights.py", r'f"highlights-plan-\{stable_hash', "plan file name = transcript hash (overwritten on rerun)"),
    ("hl.chunk_failure", "src/vtubeclip/highlights.py", r'"phase": "initial",', "failed initial chunk recorded"),
    ("hl.repair_short", "src/vtubeclip/highlights.py", r"if _candidate_duration\(candidate, transcript\) < config.highlight.min_seconds", "short candidates trigger repair"),
    ("hl.repair_hint", "src/vtubeclip/highlights.py", r'"unverified_short_hint": \{', "one repair hint per chunk"),
    ("hl.repair_contains", "src/vtubeclip/highlights.py", r'raise ValueError\("Repaired story must contain the rejected short interval"\)', "repair must contain hint"),
    ("hl.repair_budget_skip", "src/vtubeclip/highlights.py", r'status="skipped_context_budget"', "repair skipped when over budget"),
    ("hl.final_select", "src/vtubeclip/highlights.py", r"result = deduplicate_and_select\(clips, config.highlight.top_k\)", "top-k after dedup"),
    ("hl.partial_mode", "src/vtubeclip/highlights.py", r'clip.selection_mode = "llm_partial"', "partial selection label"),
    ("llm.token_estimator", "src/vtubeclip/llm.py", r'^TOKEN_ESTIMATOR_VERSION = ', "token estimator version"),
    ("llm.read_prompt", "src/vtubeclip/llm.py", r"^def read_prompt", "prompt loader (package prompts/*.txt)"),
    ("llm.estimated_tokens", "src/vtubeclip/llm.py", r"^def estimated_tokens", "token estimate"),
    ("llm.payload_budget", "src/vtubeclip/llm.py", r"^def payload_budget", "payload budget"),
    ("llm.segment_data", "src/vtubeclip/llm.py", r"^def segment_data", "ID + text only"),
    ("llm.client", "src/vtubeclip/llm.py", r"^class OllamaClient", "audited client"),
    ("llm.httpx_timeout", "src/vtubeclip/llm.py", r"timeout=config.timeout_s,", "per-request HTTP timeout"),
    ("llm.preflight", "src/vtubeclip/llm.py", r"    def preflight\(self, probe: bool = True\)", "model metadata + capability probe"),
    ("llm.stage", "src/vtubeclip/llm.py", r"    def stage\(self, name: str = \"llm\"\)", "stage scope: metrics + unload"),
    ("llm.scope_id", "src/vtubeclip/llm.py", r'"metrics_scope_id": uuid.uuid4\(\).hex', "per-stage counter scope"),
    ("llm.unload", "src/vtubeclip/llm.py", r"    def unload\(self\)", "keep_alive=0 unload of owned model"),
    ("llm.structured", "src/vtubeclip/llm.py", r"    def structured\(", "public schema-constrained request"),
    ("llm._structured", "src/vtubeclip/llm.py", r"    def _structured\(", "request/retry implementation"),
    ("llm.budget_error", "src/vtubeclip/llm.py", r"if estimate > budget:\n\s*raise PromptBudgetError\(", "payload over budget: no request, no retry"),
    ("llm.request_dir", "src/vtubeclip/llm.py", r'request_dir = self.audit_dir / f"\{stable_hash\(request_id\)', "requests/<hash16>-<ns>-<seq>/"),
    ("llm.retry_loop", "src/vtubeclip/llm.py", r"for attempt in range\(self.config.retries \+ 1\):", "retries + 1 attempts"),
    ("llm.correction", "src/vtubeclip/llm.py", r'f"\\nPrevious validation failed: \{last_error\}', "error appended to system message"),
    ("llm.body", "src/vtubeclip/llm.py", r'"format": schema_class.model_json_schema\(\),', "JSON schema format"),
    ("llm.think", "src/vtubeclip/llm.py", r'"think": self.config.think,', "think sent"),
    ("llm.keep_alive", "src/vtubeclip/llm.py", r'"keep_alive": self.config.keep_alive,', "keep_alive sent"),
    ("llm.truncate", "src/vtubeclip/llm.py", r'"truncate": False,', "no silent truncation"),
    ("llm.temperature", "src/vtubeclip/llm.py", r'"temperature": self.config.temperature,', "temperature sent"),
    ("llm.seed", "src/vtubeclip/llm.py", r'"seed": self.config.seed,', "seed sent"),
    ("llm.num_predict", "src/vtubeclip/llm.py", r'"num_predict": max\(512, self.config.num_ctx // 4\),', "output reserve"),
    ("llm.num_gpu", "src/vtubeclip/llm.py", r'\*\*\(\{"num_gpu": self.config.num_gpu\}', "num_gpu only when configured"),
    ("llm.attempt_running", "src/vtubeclip/llm.py", r'atomic_json\(request_dir / f"attempt-\{attempt \+ 1\}.json", record\)', "attempt record write (running, then final)"),
    ("llm.http_post", "src/vtubeclip/llm.py", r'response = self.http.post\("/api/chat", json=body\)', "chat call (not via _post)"),
    ("llm.http_status", "src/vtubeclip/llm.py", r'record\["http_status"\] = response.status_code', "HTTP status recorded"),
    ("llm.raise_for_status", "src/vtubeclip/llm.py", r"response.raise_for_status\(\)\n\s*envelope = response.json\(\)", "HTTP errors -> retry"),
    ("llm.runtime_fields", "src/vtubeclip/llm.py", r'record\["ollama_runtime"\] = \{', "Ollama timing fields"),
    ("llm.budget_check", "src/vtubeclip/llm.py", r'record\["prompt_budget_check"\] = \{', "actual prompt_eval_count vs estimate"),
    ("llm.remote", "src/vtubeclip/llm.py", r'if envelope.get\("remote_host"\) or envelope.get\("remote_model"\):', "remote inference rejected"),
    ("llm.truncation", "src/vtubeclip/llm.py", r'if envelope.get\("done"\) is not True or envelope.get\("done_reason"\) == "length":', "truncation detection"),
    ("llm.tool_calls", "src/vtubeclip/llm.py", r'if message.get\("tool_calls"\):', "tool calls rejected"),
    ("llm.thinking", "src/vtubeclip/llm.py", r"if self.config.think is False and thinking.strip\(\):", "thinking despite think=false rejected"),
    ("llm.empty", "src/vtubeclip/llm.py", r'raise ValueError\("empty model response"\)', "empty content rejected"),
    ("llm.schema_validate", "src/vtubeclip/llm.py", r"validated = schema_class.model_validate_json\(content\)", "schema validation"),
    ("llm.app_validator", "src/vtubeclip/llm.py", r"if validator\(validated\) is False:", "application validator"),
    ("llm.except", "src/vtubeclip/llm.py", r"except \(httpx.HTTPError, ValueError, TypeError, KeyError\) as exc:", "retryable failure classes"),
    ("llm.error_text", "src/vtubeclip/llm.py", r'last_error = type\(exc\).__name__ \+ ": " \+ str\(exc\).split\("input_value="\)', "bounded error text"),
    ("llm.metrics_finally", "src/vtubeclip/llm.py", r'self._stage_metrics\["requests_total"\] \+= 1', "attempt counters"),
    ("llm.final_error", "src/vtubeclip/llm.py", r'f"Request \{request_id\} failed after', "explicit failure, no substitute"),
    ("cfg.llm", "src/vtubeclip/config.py", r"^class LLMConfig", "LLM settings"),
    ("cfg.retries", "src/vtubeclip/config.py", r"retries: int = Field\(default=2, ge=0, le=2\)", "0-2 retries"),
    ("cfg.keep_alive", "src/vtubeclip/config.py", r'keep_alive: str = "10m"', "keep_alive default"),
    ("cfg.num_gpu", "src/vtubeclip/config.py", r"num_gpu: int \| None = Field\(default=None, ge=0, exclude_if", "CPU switch (excluded from dumps when None)"),
    ("cfg.highlight", "src/vtubeclip/config.py", r"^class HighlightConfig", "top_k / bounds / padding"),
    ("cfg.padding", "src/vtubeclip/config.py", r"padding_segments: int = Field\(default=1, ge=0, le=3\)", "legacy padding"),
    ("cfg.prompt_version", "src/vtubeclip/config.py", r'prompt_version: str = "v1"', "free-text prompt version"),
    ("cfg.youtube", "src/vtubeclip/config.py", r"^class YouTubeExportConfig", "creator presets"),
    ("cfg.research_limit", "src/vtubeclip/config.py", r"def research_clip_limit", "research top-k <= 3"),
    ("sch.video_title", "src/vtubeclip/schemas.py", r'    title: str = ""', "Video.title"),
    ("sch.video_url", "src/vtubeclip/schemas.py", r"    source_url: str \| None = None", "Video.source_url"),
    ("sch.translation", "src/vtubeclip/schemas.py", r"^class Translation\(Schema\)", "translation output schema"),
    ("sch.highlight_candidate", "src/vtubeclip/schemas.py", r"^class HighlightCandidate", "legacy candidate (narrative optional)"),
    ("tr.load_glossary", "src/vtubeclip/translate.py", r"^def load_glossary", "glossary CSV loader"),
    ("tr.payload", "src/vtubeclip/translate.py", r"^def translation_payload", "M0/M1/M2 payload"),
    ("tr.context_before", "src/vtubeclip/translate.py", r'payload\["context_before"\] = \[', "<=3 preceding segments"),
    ("tr.context_after", "src/vtubeclip/translate.py", r'payload\["context_after"\] = \[', "<=3 following segments"),
    ("tr.glossary", "src/vtubeclip/translate.py", r'payload\["glossary"\] = \[g.model_dump', "glossary injection (all entries)"),
    ("tr.validate", "src/vtubeclip/translate.py", r"^def validate_translation", "target ID + glossary subset"),
    ("tr.segments", "src/vtubeclip/translate.py", r"^def translate_segments", "per-target loop"),
    ("tr.budget", "src/vtubeclip/translate.py", r"if any\(estimated_tokens\(p\) > budget for p in payloads\):", "no silent context removal"),
    ("tr.cache_key", "src/vtubeclip/translate.py", r"            key = stable_hash\(", "per-target cache key"),
    ("tr.cache_run", "src/vtubeclip/translate.py", r'f"translation-\{mode.value\}-\{stable_hash\(sid\)\[:16\]\}"', "per-target cache folder"),
    ("tr.request_id", "src/vtubeclip/translate.py", r'f"translation-\{mode.value\}-\{target\}"', "request ID"),
    ("pl.sampler", "src/vtubeclip/pipeline.py", r"^class ResourceSampler", "RAM/VRAM sampler"),
    ("pl.ram", "src/vtubeclip/pipeline.py", r"p.memory_info\(\).rss", "RSS of Python process tree"),
    ("pl.vram", "src/vtubeclip/pipeline.py", r'"--query-gpu=memory.used"', "nvidia-smi device-wide"),
    ("pl.sample_wait", "src/vtubeclip/pipeline.py", r"self.stop.wait\(1\)", "1 s sampling period"),
    ("pl.record", "src/vtubeclip/pipeline.py", r"^def _record", "runtime.jsonl append"),
    ("pl.delta", "src/vtubeclip/pipeline.py", r"^def _llm_metrics_delta", "LLM metric deltas"),
    ("pl.timed", "src/vtubeclip/pipeline.py", r"^def _timed", "stage timing wrapper"),
    ("pl.status_running", "src/vtubeclip/pipeline.py", r'atomic_json\(project / "status" / f"\{stage\}.json", \{"stage": stage, "status": "running"\}\)', "status/<stage>.json running"),
    ("pl.process_video", "src/vtubeclip/pipeline.py", r"^def process_video", "full pipeline"),
    ("pl.project_id", "src/vtubeclip/pipeline.py", r'"video_"\n?', "project ID from source hash + interval"),
    ("pl.lock", "src/vtubeclip/pipeline.py", r"    with project_lock\(project\):", "project lock in process_video"),
    ("pl.title_default", "src/vtubeclip/pipeline.py", r"title=title or input.stem,", "title defaults to file stem"),
    ("pl.audio_key", "src/vtubeclip/pipeline.py", r'"extract_version": 1,', "audio cache key"),
    ("pl.asr_key", "src/vtubeclip/pipeline.py", r'"engine": environment_snapshot\(\)\["dependencies"\],', "ASR stage key includes dependency versions"),
    ("pl.llm_key", "src/vtubeclip/pipeline.py", r"            llm_key = \{", "summary/highlight key base"),
    ("pl.highlight_policy_key", "src/vtubeclip/pipeline.py", r'"selection_policy_version": "complete_arc_v\d+",', "policy label in cache key (duplicate literal)"),
    ("pl.preflight_always", "src/vtubeclip/pipeline.py", r"            model_info = client.preflight\(\)", "capability probe even on resume"),
    ("pl.target_ids", "src/vtubeclip/pipeline.py", r"^def _target_ids", "translation targets from clips.json"),
    ("pl.translate_project", "src/vtubeclip/pipeline.py", r"^def _translate_project", "translation driver"),
    ("pl.research_digest", "src/vtubeclip/pipeline.py", r'raise ExperimentIntegrityError\("Research model digest changed since highlight selection"\)', "research digest freeze"),
    ("pl.export_project", "src/vtubeclip/pipeline.py", r"^def _export_project", "export driver"),
    ("pl.total_row", "src/vtubeclip/pipeline.py", r'"run_cache_state": "full_resume"', "total row"),
    ("cache.stable_hash", "src/vtubeclip/cache.py", r"^def stable_hash", "SHA-256 of sorted JSON"),
    ("cache.atomic_json", "src/vtubeclip/cache.py", r"^def atomic_json", "temp file + fsync + os.replace"),
    ("cache.project_lock", "src/vtubeclip/cache.py", r"^def project_lock", "non-blocking project lock"),
    ("cache.stage_run", "src/vtubeclip/cache.py", r"    def run\(self, stage: str, key: str", "StageCache.run"),
    ("cache.stage_lock", "src/vtubeclip/cache.py", r'with FileLock\(str\(folder / ".stage.lock"\), timeout=0\):', "per-key lock, fail fast"),
    ("cache.history", "src/vtubeclip/cache.py", r'"attempt_history.jsonl"', "previous status appended"),
    ("cache.hit", "src/vtubeclip/cache.py", r'if previous.get\("artifact_hash"\) == file_sha256\(artifact\):', "hit only if artifact hash matches"),
    ("cache.interrupted", "src/vtubeclip/cache.py", r'"interrupted.json"', "stale running -> interrupted.json"),
    ("ed.payload", "src/vtubeclip/editorial.py", r"^def editorial_payload", "editorial payload"),
    ("ed.generate", "src/vtubeclip/editorial.py", r"^def generate_editorial", "editorial stage"),
    ("ed.cache_key", "src/vtubeclip/editorial.py", r'"schema": EditorialDraft.model_json_schema\(\),', "editorial key includes schema"),
    ("ex.posting_outputs", "src/vtubeclip/export.py", r"^POSTING_OUTPUTS = ", "posting sidecars"),
    ("ex.posting_text", "src/vtubeclip/export.py", r"^def _posting_text", "posting.md body (no source title/URL)"),
    ("ex.write_posting", "src/vtubeclip/export.py", r"^def _write_posting", "posting reconciliation outside media cache"),
    ("ex.edited_clip", "src/vtubeclip/export.py", r"^def _edited_clip", "reviewed bounds -> whole segments"),
    ("ex.valid_artifacts", "src/vtubeclip/export.py", r"^def _valid_artifacts", "9 core hashes"),
    ("ex.youtube_cfg", "src/vtubeclip/export.py", r"^def _youtube_subtitle_config", "landscape/shorts SubtitleConfig"),
    ("ex.export_clip", "src/vtubeclip/export.py", r"^def export_clip", "per-clip export"),
    ("ex.export_key", "src/vtubeclip/export.py", r'"export_version": EXPORT_VERSION,', "render cache key (no renderer version)"),
    ("ex.metadata_video", "src/vtubeclip/export.py", r'"video": video.model_dump\(mode="json"\),', "metadata.json keeps Video incl. title/source_url"),
    ("ex.youtube_key", "src/vtubeclip/export.py", r'"version": YOUTUBE_VERSION,', "variant cache key"),
    ("sub.formatter_version", "src/vtubeclip/subtitles.py", r'^FORMATTER_VERSION = ', "formatter version"),
    ("sub.cues", "src/vtubeclip/subtitles.py", r"^def _cues_for_segment", "split + timing distribution"),
    ("sub.check_quality", "src/vtubeclip/subtitles.py", r"^def check_quality", "warnings"),
    ("sub.build", "src/vtubeclip/subtitles.py", r"^def build_subtitles", "public formatter"),
    ("ex.run_experiment", "src/vtubeclip/experiment.py", r"^def run_experiment", "research runner"),
    ("ex.selection_mode_llm", "src/vtubeclip/experiment.py", r'if clip.selection_mode != "llm":', "frozen clips must come from the LLM selector"),
    ("ex.phase1_process", "src/vtubeclip/experiment.py", r"project = process_video\(", "phase 1 runs ASR+summary+selection"),
    ("ex.eligibility", "src/vtubeclip/experiment.py", r'"error": "Candidate excluded before translation', "eligible subset"),
    ("ex.freeze_manifest", "src/vtubeclip/experiment.py", r'state\["frozen_clip_manifest_sha256"\] = clip_manifest_hash', "clip manifest frozen"),
    ("ex.phase2_translate", "src/vtubeclip/experiment.py", r"result = translate_project\(", "phase 2 per mode"),
    ("ex.identity", "src/vtubeclip/experiment.py", r'"prompt_sha256": \{path.name: file_sha256\(path\)', "experiment identity hashes prompts"),
    ("cli.run", "src/vtubeclip/cli.py", r"^def run\(", "vtubeclip run"),
    ("cli.source_url", "src/vtubeclip/cli.py", r"source_url: str \| None = None,", "--source-url option"),
    ("cli.translate", "src/vtubeclip/cli.py", r"^def translate_command", "vtubeclip translate"),
    ("cli.export", "src/vtubeclip/cli.py", r"^def export_command", "vtubeclip export"),
    ("cli.experiment", "src/vtubeclip/cli.py", r"^def experiment\(", "vtubeclip experiment"),
    ("wj.process_options", "src/vtubeclip/web_jobs.py", r"^class ProcessOptions", "web import options (no source_url)"),
    ("wj.cpu", "src/vtubeclip/web_jobs.py", r"config.llm.num_gpu = 0", "dashboard CPU choice"),
    ("wj.manager", "src/vtubeclip/web_jobs.py", r"^class JobManager", "persistent queue"),
    ("wj.worker_lock", "src/vtubeclip/web_jobs.py", r'self._worker_lock = FileLock\(str\(self.root.parent / "worker.lock"\), timeout=0\)', "one worker per output root"),
    ("wj.start_interrupted", "src/vtubeclip/web_jobs.py", r'status="interrupted",', "running -> interrupted at start"),
    ("wj.cancel", "src/vtubeclip/web_jobs.py", r"    def cancel\(self, ident: str\)", "cancel kills process tree"),
    ("wj.retry", "src/vtubeclip/web_jobs.py", r"    def retry\(self, ident: str\)", "retry = new job with resume"),
    ("wj.loop", "src/vtubeclip/web_jobs.py", r"    def _loop\(self\)", "FIFO single worker"),
    ("wj.fifo", "src/vtubeclip/web_jobs.py", r'ident = min\(pending, key=lambda row: row\["created_at"\]\)\["id"\]', "oldest queued first"),
    ("wj.subprocess", "src/vtubeclip/web_jobs.py", r'\[sys.executable, "-m", "vtubeclip.web_jobs", "--run-job"', "job in child process"),
    ("wj.cleanup", "src/vtubeclip/web_jobs.py", r"    def _cleanup_owned_model", "ownership-based unload after cancel"),
    ("wj.owned_post", "src/vtubeclip/web_jobs.py", r'if route == "/api/generate" and payload.get\("keep_alive"\) != 0 and self._owned:', "marker condition (never met by chat requests)"),
    ("wj.process_call", "src/vtubeclip/web_jobs.py", r"            project = process_video\(", "dashboard import call (source_url not passed)"),
    ("asr.chunk_key", "src/vtubeclip/asr.py", r'"normalization": "v1",', "ASR chunk cache key"),
    ("asr.chunk_run", "src/vtubeclip/asr.py", r'value = cache.run\(f"chunk-\{chunk\[.index.\]:05d\}", key, invoke, resume=resume\)', "per-chunk cache"),
    ("asr.no_speech_flag", "src/vtubeclip/asr.py", r'flags.append\("high_no_speech_indicator"\)', "no_speech_prob >= 0.6"),
    ("asr.segment_id", "src/vtubeclip/asr.py", r'segment_id=f"\{video_id\}:s\{first_index \+ index \+ 1:07d\}"', "segment ID format"),
    ("test.conftest_options", "tests/conftest.py", r'"--run-browser"', "opt-in flags"),
    ("test.distinct_anchors", "tests/test_highlights.py", r"^def test_setup_and_payoff_must_be_distinct_segments", "v6 test (added by the concurrent change)"),
    ("test.policy_assert", "tests/test_highlights.py", r'assert plan\["selection_policy"\] == "complete_arc_v\d+"', "policy label asserted in tests"),
    ("test.short_fixture", "tests/test_highlights.py", r'build_clip\(narrative_candidate\("s\d", "s4"\), transcript\(\), HighlightConfig\(padding_segments=3\)\)', "short-narrative fixture"),
    ("test.repair_param", "tests/test_highlights.py", r'@pytest.mark.parametrize\("repair", \[narrative_candidate\("s1", "s1"\)', "repair param a == p (now rejected by the order rule, not by duration)"),
    ("test.research_repair", "tests/test_highlights.py", r'tmp_path, \[narrative_candidate\("s1", "s2"\)\], \[narrative_candidate\("s1", "s1"\)\]', "research repair fixture a == p"),
    ("test.integration", "tests/test_integration.py", r"^def test_real_permitted_video_complete_pipeline", "opt-in real-model test"),
    ("test.browser_mark", "tests/test_web_ui.py", r"^pytestmark = pytest.mark.browser", "browser marker"),
]


def resolve_anchors() -> dict:
    out = {}
    for ident, file, pattern, description in ANCHORS:
        path = ROOT / file
        text = path.read_text(encoding="utf-8")
        match = re.search(pattern, text, flags=re.MULTILINE)
        line = text.count("\n", 0, match.start()) + 1 if match else None
        out[ident] = {
            "file": file,
            "line": line,
            "description": description,
            "found": bool(match),
            "matched_line_text": text.splitlines()[line - 1].strip()[:140] if match else None,
        }
    return out


def symbol_spans() -> dict:
    spans = {}
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                spans[f"{path.stem}.{node.name}"] = {"file": rel(path), "start": node.lineno, "end": node.end_lineno}
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            spans[f"{path.stem}.{node.name}.{child.name}"] = {
                                "file": rel(path),
                                "start": child.lineno,
                                "end": child.end_lineno,
                            }
    return spans


# ----------------------------------------------------------------------------- prompts / schemas
def schema_hash(schema: dict) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def prompts_and_schemas() -> dict:
    prompts = []
    for path in sorted((SRC / "prompts").glob("*")):
        text = path.read_text(encoding="utf-8")
        prompts.append(
            {
                "file": rel(path),
                "sha256_file_bytes": file_sha256(path),
                "stable_hash_of_text": stable_hash(text),
                "lines": text.count("\n") + (0 if text.endswith("\n") else 1),
                "bytes": path.stat().st_size,
                "mtime_utc": datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.timezone.utc).isoformat(),
            }
        )
    schemas = {
        "HighlightResponse": HighlightResponse.model_json_schema(),
        "HighlightRepairResponse": HighlightRepairResponse.model_json_schema(),
        "Summary": Summary.model_json_schema(),
        "Translation": Translation.model_json_schema(),
        "EditorialDraft": EditorialDraft.model_json_schema(),
        "_Probe": _Probe.model_json_schema(),
    }
    return {
        "prompts": prompts,
        "schema_sha256_current": {name: schema_hash(value) for name, value in schemas.items()},
        "hash_convention": "sha256_file_bytes = SHA-256 of the prompt file bytes (used in cache keys and experiment identity); stable_hash_of_text = SHA-256 of json.dumps(text) (used as repair_prompt_hash in plans); schema SHA-256 = json.dumps(schema, sort_keys=True).",
    }


def audited_requests(schema_hashes: dict) -> dict:
    inverse = {v: k for k, v in schema_hashes.items()}
    prompt_hashes = {file_sha256(p): p.name for p in (SRC / "prompts").glob("*.txt")}
    roots = {
        "pilot_8b_gpu": PILOT / "requests",
        "arc_runs_on_pilot_sample": ARC / "requests",
        "fullstream_windows_selection": FULL / "requests" / "additional-stories",
        "fullstream_editorial_translation": FULL / "requests",
    }
    result = {}
    for name, root in roots.items():
        groups = collections.defaultdict(lambda: collections.Counter())
        options = collections.Counter()
        errors = collections.Counter()
        runtime_fields = collections.Counter()
        dirs = 0
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            parts = folder.name.split("-")
            if len(parts) != 3 or not parts[1].isdigit():
                continue
            dirs += 1
            for path in sorted(folder.glob("attempt-*.json")):
                record = read_json(path)
                request_id = record["request_id"]
                if request_id.startswith("highlights-repair"):
                    kind = "highlights-repair"
                elif request_id.startswith("translation-"):
                    kind = "translation-" + request_id.split("-")[1]
                else:
                    kind = request_id.split("-")[0]
                system = record["request"]["messages"][0]["content"].split("\nPrevious validation failed:")[0]
                prompt_name = prompt_hashes.get(hashlib.sha256(system.encode("utf-8")).hexdigest())
                if prompt_name is None:
                    prompt_name = "OTHER:" + hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]
                schema_name = inverse.get(schema_hash(record["request"]["format"]))
                if schema_name is None:
                    schema_name = "OTHER:" + schema_hash(record["request"]["format"])[:16]
                groups[(kind, prompt_name, schema_name)][record.get("status")] += 1
                opts = record["request"]["options"]
                options[
                    json.dumps(
                        {
                            "num_ctx": opts.get("num_ctx"),
                            "num_gpu": opts.get("num_gpu", "default"),
                            "temperature": opts.get("temperature"),
                            "seed": opts.get("seed"),
                            "num_predict": opts.get("num_predict"),
                            "think": record["request"].get("think"),
                            "keep_alive": record["request"].get("keep_alive"),
                            "truncate": record["request"].get("truncate"),
                            "shift": record["request"].get("shift"),
                            "stream": record["request"].get("stream"),
                        },
                        sort_keys=True,
                    )
                ] += 1
                if record.get("error"):
                    errors[record["error"].split(":")[0]] += 1
                for field, value in (record.get("ollama_runtime") or {}).items():
                    runtime_fields[(field, value is not None)] += 1
        result[name] = {
            "root": rel(root),
            "request_dirs": dirs,
            "by_kind_prompt_schema_status": [
                {"kind": k[0], "system_prompt": k[1], "format_schema": k[2], "status_counts": dict(v)}
                for k, v in sorted(groups.items())
            ],
            "request_options_seen": [{"options": json.loads(k), "attempts": v} for k, v in options.items()],
            "error_classes": dict(errors),
            "ollama_runtime_field_presence": {f"{k[0]}:{'present' if k[1] else 'null'}": v for k, v in sorted(runtime_fields.items())},
        }
    return result


# ----------------------------------------------------------------------------- versions
VERSION_PATTERNS = [
    ("TOKEN_ESTIMATOR_VERSION", "src/vtubeclip/llm.py", r'TOKEN_ESTIMATOR_VERSION = "([^"]+)"'),
    ("FORMATTER_VERSION", "src/vtubeclip/subtitles.py", r'FORMATTER_VERSION = "([^"]+)"'),
    ("EXPORT_VERSION", "src/vtubeclip/export.py", r'EXPORT_VERSION = "([^"]+)"'),
    ("YOUTUBE_VERSION", "src/vtubeclip/export.py", r'YOUTUBE_VERSION = "([^"]+)"'),
    ("selection_policy (plan)", "src/vtubeclip/highlights.py", r'"selection_policy": "([^"]+)"'),
    ("selection_policy_version (cache key)", "src/vtubeclip/pipeline.py", r'"selection_policy_version": "([^"]+)"'),
    ("prompt_version default", "src/vtubeclip/config.py", r'prompt_version: str = "([^"]+)"'),
    ("prompt_version research.yaml", "configs/research.yaml", r"prompt_version: (\S+)"),
    ("audio extract_version", "src/vtubeclip/pipeline.py", r'"extract_version": (\d+)'),
    ("asr stage pipeline_version", "src/vtubeclip/pipeline.py", r'"pipeline_version": (\d+)'),
    ("asr chunk normalization", "src/vtubeclip/asr.py", r'"normalization": "([^"]+)"'),
    ("preview renderer", "src/vtubeclip/pipeline.py", r'"renderer": (\d+)'),
    ("experiment schema_version", "src/vtubeclip/experiment.py", r'"schema_version": (\d+)'),
    ("package version", "pyproject.toml", r'^version = "([^"]+)"'),
]


def version_strings() -> list[dict]:
    rows = []
    for name, file, pattern in VERSION_PATTERNS:
        text = (ROOT / file).read_text(encoding="utf-8")
        match = re.search(pattern, text, flags=re.MULTILINE)
        rows.append(
            {
                "name": name,
                "value": match.group(1) if match else None,
                "file": file,
                "line": text.count("\n", 0, match.start()) + 1 if match else None,
            }
        )
    return rows


# ----------------------------------------------------------------------------- tests
def test_inventory() -> dict:
    per_file = {}
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]
        per_file[path.name] = {"test_functions": len(names)}
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    python = str(ROOT / ".venv" / "Scripts" / "python.exe")

    def collect(extra: list[str]) -> list[str]:
        completed = subprocess.run(
            [python, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *extra],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        return [line.strip() for line in completed.stdout.splitlines() if "::" in line and line.startswith("tests/")]

    collected = collect([])
    for item in collected:
        per_file[item.split("::")[0].split("/")[-1]].setdefault("collected_items", 0)
        per_file[item.split("::")[0].split("/")[-1]]["collected_items"] += 1
    markers = {}
    for marker in ("media", "browser", "integration"):
        items = collect(["-m", marker])
        markers[marker] = {"collected": len(items), "items": items}
    return {
        "per_file": per_file,
        "total_test_functions": sum(v["test_functions"] for v in per_file.values()),
        "total_collected_items": len(collected),
        "markers": markers,
        "default_run_skips": "browser/media/integration items are collected but skipped unless --run-browser/--run-media/--run-integration (tests/conftest.py)",
        "pyproject_markers_and_addopts": re.findall(r"^(markers = .*|addopts = .*)$", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), flags=re.MULTILINE),
    }


def junit_summaries() -> list[dict]:
    rows = []
    for path in sorted((OUT / "validation").glob("*.junit.xml")):
        raw = path.read_bytes()
        # Local pytest output; still refuse DTD/entity declarations (XXE / entity
        # expansion) and oversized files instead of trusting the stdlib parser.
        if len(raw) > 5_000_000 or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            rows.append({"file": rel(path), "error": "refused: DTD/entity declaration or oversized"})
            continue
        root = ET.fromstring(raw)
        suite = root.find("testsuite") if root.tag == "testsuites" else root
        skipped, failed = [], []
        files = collections.Counter()
        for case in suite.iter("testcase"):
            files[case.get("classname", "").split(".")[-1]] += 1
            if case.find("skipped") is not None:
                skipped.append({"test": f"{case.get('classname')}::{case.get('name')}", "message": (case.find("skipped").get("message") or "")[:200]})
            for tag in ("failure", "error"):
                if case.find(tag) is not None:
                    failed.append({"test": f"{case.get('classname')}::{case.get('name')}", "kind": tag, "message": (case.find(tag).get("message") or "")[:200]})
        rows.append(
            {
                "file": rel(path),
                "timestamp": suite.get("timestamp"),
                "tests": int(suite.get("tests")),
                "skipped": int(suite.get("skipped")),
                "failures": int(suite.get("failures")),
                "errors": int(suite.get("errors")),
                "time_s": float(suite.get("time")),
                "skipped_cases": skipped,
                "failed_cases": failed,
                "browser_cases": files.get("test_web_ui", 0),
                "testcases_per_module": dict(files),
            }
        )
    return rows


# ----------------------------------------------------------------------------- Eq. 1 probe
def eq1_probe() -> dict:
    transcript = Transcript(
        video_id="probe",
        duration_s=120,
        model="probe",
        synthetic=True,
        segments=[Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja="probe") for i in range(12)],
    )

    def candidate(**kw):
        base = dict(
            title_en="Probe",
            essence_en="Probe essence.",
            completeness_note="Probe completeness.",
            selection_reason="Probe reason.",
            start_segment_id="s1",
            end_segment_id="s4",
            setup_segment_id="s2",
            payoff_segment_id="s3",
            evidence_segment_ids=["s2", "s3"],
            category="explanation",
            rubric_score=3,
        )
        base.update(kw)
        return HighlightCandidate.model_validate(base)

    def proposed(c, t):
        index = {s.segment_id: i for i, s in enumerate(t.segments)}
        start, end = validate_candidate(c, t, require_narrative=True)
        if not index[c.setup_segment_id] < index[c.payoff_segment_id]:
            raise ValueError("setup must precede a distinct payoff")
        return start, end

    cases = {
        "a_lt_p_two_evidence": candidate(),
        "a_eq_p_single_evidence": candidate(setup_segment_id="s3", payoff_segment_id="s3", evidence_segment_ids=["s3"]),
        "a_eq_p_plus_other_evidence": candidate(setup_segment_id="s3", payoff_segment_id="s3", evidence_segment_ids=["s1", "s3"]),
        "a_gt_p": candidate(setup_segment_id="s3", payoff_segment_id="s2"),
    }
    out = {}
    for name, c in cases.items():
        row = {}
        for label, fn in (("current_code", lambda c: validate_candidate(c, transcript, require_narrative=True)), ("proposed_strict", lambda c: proposed(c, transcript))):
            try:
                fn(c)
                row[label] = "accepted"
            except ValueError as exc:
                row[label] = "rejected: " + str(exc)
        out[name] = row
    return out


def saved_clip_anchor_relations() -> dict:
    out = {}
    for name, project in (("pilot_padded", PILOT), ("arc_v4_on_pilot_sample", ARC), ("fullstream_curated", FULL)):
        transcript = read_json(project / "transcript.json")
        index = {s["segment_id"]: i for i, s in enumerate(transcript["segments"])}
        rows = []
        for clip in read_json(project / "clips.json"):
            a, p = clip.get("setup_segment_id"), clip.get("payoff_segment_id")
            relation = "no_anchors" if not a or not p else ("a<p" if index[a] < index[p] else "a==p" if a == p else "a>p")
            rows.append({"clip_id": clip["clip_id"], "selection_mode": clip["selection_mode"], "relation": relation,
                         "duration_s": round(clip["end_s"] - clip["start_s"], 3), "segments": len(clip["segment_ids"])})
        out[name] = {"clips": rows, "relation_counts": dict(collections.Counter(r["relation"] for r in rows))}
    return out


# ----------------------------------------------------------------------------- cache keys
def translation_key(transcript, sid, mode, glossary, config, digest, system):
    payload = translation_payload(transcript, sid, mode, glossary, config)
    return stable_hash(
        {
            "mode": mode,
            "source_asr_digest": transcript.model_digest,
            "payload": payload,
            "model": config.llm.model,
            "model_digest": digest,
            "decoding": config.llm.model_dump(mode="json"),
            "prompt": system,
            "prompt_version": config.prompt_version,
            "synthetic": transcript.synthetic,
        }
    )


def translation_cache_check() -> dict:
    system = read_prompt("translate")
    out = {}
    for name, project in (("pilot_8b_gpu", PILOT), ("fullstream_4b_cpu", FULL)):
        transcript = Transcript.model_validate(read_json(project / "transcript.json"))
        config = Config.model_validate(read_json(project / "config.json"))
        settings = read_json(project / "translation_settings.json")
        glossary = load_glossary(settings["glossary_path"]) if settings.get("glossary_path") else []
        glossary_ok = bool(settings.get("glossary_path")) and file_sha256(settings["glossary_path"]) == settings.get("glossary_hash")
        modes = {}
        for artifact in sorted((project / "translations").glob("*.json")):
            result = TranslationSet.model_validate(read_json(artifact))
            mode = result.mode.value
            found, missing = 0, 0
            for item in result.translations:
                folder = project / "translation_cache" / f"translation-{mode}-{stable_hash(item.segment_id)[:16]}"
                key = translation_key(transcript, item.segment_id, mode, glossary, config, result.model_digest, system)
                if (folder / key / "result.json").is_file():
                    found += 1
                else:
                    missing += 1
            key_dirs = sum(1 for _ in (project / "translation_cache").glob(f"translation-{mode}-*/*/status.json"))
            modes[mode] = {
                "targets": len(result.translations),
                "recomputed_keys_found": found,
                "recomputed_keys_missing": missing,
                "cache_key_dirs_for_mode": key_dirs,
                "model_digest": result.model_digest,
            }
        out[name] = {
            "config_decoding_used": config.llm.model_dump(mode="json"),
            "glossary_file_matches_settings_hash": glossary_ok if settings.get("glossary_path") else None,
            "modes": modes,
        }
    out["key_fields"] = ["mode", "source_asr_digest", "payload (target+context+glossary)", "model", "model_digest", "decoding = full LLMConfig dump (incl. timeout_s, retries, keep_alive, num_gpu)", "prompt text", "prompt_version", "synthetic"]
    return out


# ----------------------------------------------------------------------------- attribution
def attribution_check() -> dict:
    from vtubeclip.web_jobs import ProcessOptions

    projects = {}
    for name, project in (("pilot", PILOT), ("arc_v4_on_pilot_sample", ARC), ("fullstream", FULL)):
        video = read_json(project / "video.json")
        stem = Path(video["source_path"]).stem
        postings = list(project.glob("exports*/*/*/posting.md"))
        projects[name] = {
            "video_json_source_url_is_null": video.get("source_url") is None,
            "video_json_title_equals_source_file_stem": video.get("title") == stem,
            "video_json_title_is_ascii_only": all(ord(c) < 128 for c in video.get("title", "")),
            "posting_md_files": len(postings),
            "posting_md_with_url": sum(1 for p in postings if re.search(r"https?://", p.read_text(encoding="utf-8"))),
        }
    deliveries = []
    for manifest in sorted((OUT / "deliveries").glob("*/manifest.json")):
        folder = manifest.parent
        texts = [manifest, *folder.glob("*.md"), *folder.glob("judul-caption/*.txt")]
        data = read_json(manifest)
        deliveries.append(
            {
                "folder": "outputs/deliveries/<delivery folder>",
                "text_files_checked": len(texts),
                "files_with_url": sum(1 for p in texts if re.search(r"https?://|youtu", p.read_text(encoding="utf-8"))),
                "manifest_top_level_keys": sorted(data),
                "manifest_story_keys": sorted(data["stories"][0]) if data.get("stories") else [],
            }
        )
    return {
        "projects": projects,
        "deliveries": deliveries,
        "web_ProcessOptions_fields": sorted(ProcessOptions.model_fields),
        "web_ProcessOptions_has_source_url": "source_url" in ProcessOptions.model_fields,
    }


# ----------------------------------------------------------------------------- transcript / runtime
def transcript_structure() -> dict:
    data = read_json(FULL / "transcript.json")
    segments = data["segments"]
    durations = sorted(s["end_s"] - s["start_s"] for s in segments)
    flags = collections.Counter(f for s in segments for f in s["review_flags"])
    return {
        "file": rel(FULL / "transcript.json"),
        "top_level_keys": sorted(data),
        "segment_keys": sorted(segments[0]),
        "word_keys": sorted(segments[0]["words"][0]) if segments[0]["words"] else [],
        "video_id": data["video_id"],
        "duration_s": data["duration_s"],
        "model": data["model"],
        "model_digest": data["model_digest"],
        "segments": len(segments),
        "segment_id_format": "<video_id>:sNNNNNNN (1-based, 7 digits, transcript order)",
        "first_last_id_suffix": [segments[0]["segment_id"].rsplit(":", 1)[-1], segments[-1]["segment_id"].rsplit(":", 1)[-1]],
        "segment_duration_s": {"min": round(durations[0], 3), "median": round(durations[len(durations) // 2], 3), "max": round(durations[-1], 3)},
        "segments_with_any_flag": sum(1 for s in segments if s["review_flags"]),
        "flag_counts": dict(flags),
        "overlapping_consecutive_pairs": sum(1 for a, b in zip(segments, segments[1:]) if b["start_s"] < a["end_s"]),
        "gaps_over_30s": sum(1 for a, b in zip(segments, segments[1:]) if b["start_s"] - a["end_s"] > 30),
        "metadata_keys": sorted(data["metadata"]),
        "asr_chunks": [[c["index"], c["start_s"], round(c["duration_s"], 3)] for c in data["metadata"]["chunks"]],
    }


def runtime_overview() -> dict:
    out = {}
    for name, project in (("pilot", PILOT), ("fullstream", FULL)):
        rows = [json.loads(line) for line in (project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()]
        keys = collections.Counter(k for r in rows for k in r)
        llm_keys = collections.Counter(k for r in rows for k in (r.get("llm_metrics") or {}))
        out[name] = {
            "rows": len(rows),
            "row_keys": dict(keys),
            "llm_metrics_keys": dict(llm_keys),
            "rows_with_metrics_scope_id": sum(1 for r in rows if "metrics_scope_id" in (r.get("llm_metrics") or {})),
        }
    return out


def mtimes() -> dict:
    files = sorted(SRC.glob("*.py")) + sorted((SRC / "prompts").glob("*.txt"))
    return {
        rel(p): datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc).isoformat()[:19] + "Z"
        for p in files
    }


def git_state() -> dict:
    try:
        log = subprocess.run(["git", "log", "--oneline", "-n", "3"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        return {"git_log_returncode": log.returncode, "git_log_stdout": log.stdout.strip(), "git_log_stderr": log.stderr.strip()[:200]}
    except OSError as exc:
        return {"error": str(exc)}


def main() -> None:
    schema_info = prompts_and_schemas()
    data = {
        "meta": {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "script": str(Path(__file__).resolve()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "note": "Line numbers are resolved from regex anchors at run time; see code_map.md for prose.",
            "path_placeholders": {"<streamer>": "the streamer's given name as it appears in some original file names (redacted here)"},
        },
        "anchors": resolve_anchors(),
        "symbols": symbol_spans(),
        "prompts_and_schemas": schema_info,
        "audited_requests": audited_requests(schema_info["schema_sha256_current"]),
        "version_strings": version_strings(),
        "tests": test_inventory(),
        "junit": junit_summaries(),
        "eq1_probe": eq1_probe(),
        "saved_clip_anchor_relations": saved_clip_anchor_relations(),
        "translation_cache_key_check": translation_cache_check(),
        "attribution": attribution_check(),
        "fullstream_transcript_structure": transcript_structure(),
        "runtime_jsonl_overview": runtime_overview(),
        "source_mtimes_utc": mtimes(),
        "git": git_state(),
    }
    for name in ("subtitle_recompute_check.json", "ablation_checker_selftest.json"):
        path = HERE / name
        data[name.replace(".json", "")] = {"file": rel(path), "present": path.is_file()}
    missing = [k for k, v in data["anchors"].items() if not v["found"]]
    data["meta"]["unresolved_anchors"] = missing
    (HERE / "code_map.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("anchors unresolved:", missing)
    print("tests:", data["tests"]["total_test_functions"], "functions;", data["tests"]["total_collected_items"], "collected;",
          {k: v["collected"] for k, v in data["tests"]["markers"].items()})
    print("eq1 probe:", json.dumps(data["eq1_probe"], indent=1))
    print("translation keys:", json.dumps({k: v.get("modes") for k, v in data["translation_cache_key_check"].items() if k != "key_fields"}))
    print("wrote", HERE / "code_map.json")


if __name__ == "__main__":
    main()

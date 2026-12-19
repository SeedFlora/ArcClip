"""Audited, stateless Ollama requests. Model output is always data, never code."""

from __future__ import annotations

import json
import math
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, TypeVar

import httpx
from pydantic import BaseModel

from .cache import atomic_json, stable_hash
from .config import LLMConfig
from .schemas import Schema, Segment

T = TypeVar("T", bound=BaseModel)
PROMPT_DIR = Path(__file__).with_name("prompts")
TOKEN_ESTIMATOR_VERSION = "unicode2_ascii2_v2"


class LLMError(RuntimeError):
    """A bounded request failed; callers must show failed/needs_review."""


class PromptBudgetError(LLMError):
    """The conservative prompt budget cannot contain an intact source unit."""


class _Probe(Schema):
    ok: bool


def read_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def estimated_tokens(value: object) -> int:
    """Conservative planning estimate, not a tokenizer or measured token count.

    Non-ASCII characters cost two tokens and ASCII costs one token per two
    characters. Hexadecimal source IDs tokenize less compactly than English;
    the former three-character estimate undercounted real Qwen3 input. This is
    still an estimate. Actual Ollama prompt_eval_count is retained in audits.
    """
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    ascii_count = sum(ord(c) < 128 for c in raw)
    return 2 * (len(raw) - ascii_count) + (ascii_count + 1) // 2


def payload_budget(config: LLMConfig, system: str, schema: type[BaseModel]) -> int:
    reserve = max(512, config.num_ctx // 4)
    return (
        config.num_ctx
        - reserve
        - estimated_tokens(system)
        - estimated_tokens(schema.model_json_schema())
        - 128
    )


def segment_data(segment: Segment) -> dict:
    # Timestamps, paths, metadata, summaries, and reviewer corrections are not
    # translation inputs; identifiers and raw ASR dialogue alone enter prompts.
    return {"segment_id": segment.segment_id, "text_ja": segment.text_ja}


def chunk_segments(segments: list[Segment], budget: int, overlap: int = 3) -> list[list[Segment]]:
    """Greedy, deterministic, whole-segment chunks with bounded overlap."""
    if not segments:
        return []
    if budget <= 0:
        raise PromptBudgetError("Context configuration leaves no payload budget")
    chunks: list[list[Segment]] = []
    start = 0
    while start < len(segments):
        end = start
        while (
            end < len(segments)
            and estimated_tokens({"segments": [segment_data(s) for s in segments[start : end + 1]]}) <= budget
        ):
            end += 1
        if end == start:
            raise PromptBudgetError(
                f"Segment {segments[start].segment_id} exceeds the prompt budget; review or split its utterance explicitly"
            )
        chunks.append(segments[start:end])
        if end == len(segments):
            break
        # Progress by at least one new segment even if only one unit fits.
        start = max(start + 1, end - overlap)
    return chunks


class OllamaClient:
    def __init__(self, config: LLMConfig, audit_dir: Path, research: bool = False):
        self.config = config
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.research = research
        # Never let proxy environment variables redirect a local model request.
        self.http = httpx.Client(
            base_url=config.base_url.rstrip("/"),
            timeout=config.timeout_s,
            trust_env=False,
            follow_redirects=False,
        )
        self.identity: dict | None = None
        self.digest: str = "unresolved"
        self._owned = False
        self._stage_depth = 0
        self._probed = False
        self._sequence = 0
        self.last_stage_metrics: dict = {}
        self._stage_metrics: dict | None = None
        self.last_unload: dict = {}

    def close(self) -> None:
        try:
            if self._stage_depth == 0:
                self.unload()
        finally:
            self.http.close()

    def metrics_snapshot(self) -> dict:
        """Copy per-stage counters; metrics_scope_id identifies a valid delta scope."""
        return dict(self._stage_metrics if self._stage_metrics is not None else self.last_stage_metrics)

    def _get(self, route: str) -> dict:
        response = self.http.get(route)
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError("Ollama API envelope must be an object")
        return value

    def _post(self, route: str, payload: dict) -> dict:
        response = self.http.post(route, json=payload)
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError("Ollama API envelope must be an object")
        return value

    def _models(self, route: str) -> list[dict]:
        models = self._get(route).get("models", [])
        if not isinstance(models, list) or any(not isinstance(model, dict) for model in models):
            raise ValueError("Ollama model listing must contain an array of objects")
        return models

    def preflight(self, probe: bool = True) -> dict:
        """Verify installation metadata; optionally run an actual schema probe.

        doctor can use probe=False and must report inference as NOT_RUN. The
        normal pipeline uses the probe, which also checks think=false behavior.
        """
        try:
            version = self._get("/api/version")
            models = self._models("/api/tags")
            wanted = self.config.model if ":" in self.config.model else self.config.model + ":latest"
            found = next(
                (
                    m
                    for m in models
                    if m.get("name") in {self.config.model, wanted}
                    or m.get("model") in {self.config.model, wanted}
                ),
                None,
            )
            if found is None:
                raise LLMError(
                    f"Ollama model {self.config.model} is unavailable; install it explicitly with ollama pull"
                )
            if (
                found.get("remote_host")
                or found.get("remote_model")
                or "cloud" in self.config.model.rsplit(":", 1)[-1].lower()
            ):
                raise LLMError(
                    "Cloud-backed Ollama models are forbidden; select downloaded local model weights"
                )
            digest = found.get("digest")
            if not isinstance(digest, str) or not digest.strip():
                raise LLMError("Ollama did not report the selected model digest")
            details = self._post("/api/show", {"model": self.config.model})
            if details.get("remote_host") or details.get("remote_model"):
                raise LLMError("Selected model forwards to a remote backend; local inference is required")
            if details.get("messages"):
                raise LLMError(
                    "Selected model contains embedded chat history; stateless mode comparisons require a base model without stored messages"
                )
            capabilities = details.get("capabilities", [])
            if capabilities and "completion" not in capabilities:
                raise LLMError("Selected Ollama model does not advertise text completion")
            thinking = details.get("thinking", {})
            values = thinking.get("values") if isinstance(thinking, dict) else None
            if values is not None and self.config.think not in values:
                raise LLMError(f"Selected model does not support configured think={self.config.think}")
            if self.digest != "unresolved" and self.digest != digest:
                raise LLMError("Ollama model digest changed during this run; start a new run")
            self.digest = digest
            self.identity = {
                "model": self.config.model,
                "digest": digest,
                "version": version.get("version"),
                "capabilities": capabilities,
                "thinking_metadata": thinking,
                "structured_outputs": "NOT_RUN",
                "think_false": "NOT_RUN",
                "config": self.config.model_dump(mode="json"),
                "model_details": details.get("details", {}),
                "model_info": details.get("model_info", {}),
                "template_hash": stable_hash(details.get("template", "")),
                "system_hash": stable_hash(details.get("system", "")),
                "parameters": details.get("parameters", ""),
            }
            if probe and not self._probed:
                running = self._models("/api/ps")
                self._owned = self._owned or not any(m.get("digest") == self.digest for m in running)
                try:
                    result = self._structured(
                        "Return JSON with ok=true. No other content.",
                        {"probe": True},
                        _Probe,
                        "capability-probe",
                        lambda item: item.ok or (_ for _ in ()).throw(ValueError("probe ok must be true")),
                    )
                    if not result.ok:
                        raise LLMError("Structured output probe failed")
                    self._probed = True
                    self.identity["structured_outputs"] = "verified_by_inference"
                    self.identity["think_false"] = (
                        "verified_by_inference" if self.config.think is False else "not_requested"
                    )
                finally:
                    # Keep a successful probe warm until stage/close. Unload is
                    # asynchronous in Ollama: unloading here and immediately
                    # reading ps could misclassify our own model as pre-existing.
                    if self._stage_depth == 0 and not self._probed:
                        self.unload()
            elif self._probed:
                self.identity["structured_outputs"] = "verified_by_inference"
                self.identity["think_false"] = (
                    "verified_by_inference" if self.config.think is False else "not_requested"
                )
            atomic_json(self.audit_dir / "preflight.json", self.identity)
            return self.identity
        except LLMError:
            atomic_json(
                self.audit_dir / "preflight-failure.json",
                {
                    "status": "failed",
                    "model": self.config.model,
                    "error": "Ollama metadata or capability validation failed; see capability request audits",
                },
            )
            raise
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            atomic_json(
                self.audit_dir / "preflight-failure.json",
                {"status": "failed", "model": self.config.model, "error": str(exc)},
            )
            raise LLMError(f"Ollama preflight failed: {exc}") from exc

    @contextmanager
    def stage(self, name: str = "llm"):
        outer = self._stage_depth == 0
        if outer:
            self.preflight()
            running = self._models("/api/ps")
            self._owned = self._owned or not any(m.get("digest") == self.digest for m in running)
            self._stage_metrics = {
                "stage": name,
                # Counters reset at every outer stage, including repeated
                # names. Runtime consumers must never subtract two scopes.
                "metrics_scope_id": uuid.uuid4().hex,
                "requests_total": 0,
                "failed_attempts": 0,
                "cache_hits": 0,
                "ollama_load_s": 0.0,
                "ollama_total_s": 0.0,
                "request_latency_s": 0.0,
            }
        self._stage_depth += 1
        started = time.perf_counter()
        status = "completed"
        try:
            yield self
        except Exception:
            status = "failed"
            raise
        finally:
            self._stage_depth -= 1
            if outer:
                unload_error = None
                try:
                    self.unload()
                except LLMError as exc:
                    unload_error = str(exc)
                self.last_stage_metrics = {
                    **(self._stage_metrics or {}),
                    "status": status,
                    "duration_s": time.perf_counter() - started,
                    "unload_error": unload_error,
                    "unload": dict(self.last_unload),
                }
                atomic_json(
                    self.audit_dir / f"stage-{stable_hash(name)[:16]}-{time.time_ns()}.json",
                    self.last_stage_metrics,
                )
                self._stage_metrics = None
                if unload_error and status == "completed":
                    raise LLMError(unload_error)

    def unload(self) -> None:
        # Respect a model already loaded by a different application before entry.
        self.last_unload = {"attempted": False, "released": None, "reason": "pre-existing or unused model"}
        if self._owned:
            started = time.perf_counter()
            self.last_unload = {"attempted": True, "released": False, "model_digest": self.digest}
            try:
                self._post("/api/generate", {"model": self.config.model, "keep_alive": 0, "stream": False})
                deadline = time.monotonic() + min(10.0, self.config.timeout_s)
                while any(model.get("digest") == self.digest for model in self._models("/api/ps")):
                    if time.monotonic() >= deadline:
                        raise LLMError(
                            "Application-owned model remains resident after unload; check other active requests"
                        )
                    time.sleep(0.05)
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMError(f"Could not unload application-owned Ollama model: {exc}") from exc
            else:
                self._owned = False
                self.last_unload["released"] = True
            finally:
                self.last_unload["duration_s"] = time.perf_counter() - started

    def structured(
        self,
        system: str,
        payload: object,
        schema_class: type[T],
        request_id: str,
        validator: Callable[[T], object] | None = None,
    ) -> T:
        if self.identity is None or not self._probed:
            self.preflight()
        if self._stage_depth == 0 and not self._owned:
            running = self._models("/api/ps")
            self._owned = not any(m.get("digest") == self.digest for m in running)
        return self._structured(system, payload, schema_class, request_id, validator)

    def _structured(
        self,
        system: str,
        payload: object,
        schema_class: type[T],
        request_id: str,
        validator: Callable[[T], object] | None = None,
    ) -> T:
        budget = payload_budget(self.config, system, schema_class)
        estimate = estimated_tokens(payload)
        if estimate > budget:
            raise PromptBudgetError(
                f"Payload estimate {estimate} exceeds budget {budget}; intact deterministic chunks are required"
            )
        self._sequence += 1
        request_dir = self.audit_dir / f"{stable_hash(request_id)[:16]}-{time.time_ns()}-{self._sequence}"
        request_dir.mkdir(parents=True, exist_ok=False)
        last_error = "unknown"
        for attempt in range(self.config.retries + 1):
            # Each retry is another independent two-message request. Neither an
            # assistant reply nor another mode's output is ever sent back.
            correction = (
                f"\nPrevious validation failed: {last_error}. Return a corrected schema-conforming answer from the supplied data."
                if attempt
                else ""
            )
            body = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system + correction},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
                ],
                "format": schema_class.model_json_schema(),
                "stream": False,
                "think": self.config.think,
                "keep_alive": self.config.keep_alive,
                "truncate": False,
                "shift": False,
                "options": {
                    "num_ctx": self.config.num_ctx,
                    "temperature": self.config.temperature,
                    "seed": self.config.seed,
                    "num_predict": max(512, self.config.num_ctx // 4),
                    **({"num_gpu": self.config.num_gpu} if self.config.num_gpu is not None else {}),
                },
            }
            record = {
                "request_id": request_id,
                "attempt": attempt + 1,
                "model_digest": self.digest,
                "request": body,
                "estimated_payload_tokens": estimate,
                "token_estimator": TOKEN_ESTIMATOR_VERSION,
                "estimated_input_tokens": estimated_tokens(system + correction)
                + estimate
                + estimated_tokens(schema_class.model_json_schema())
                + 128,
                "payload_budget": budget,
                "status": "running",
                "raw_response": None,
            }
            atomic_json(request_dir / f"attempt-{attempt + 1}.json", record)
            started = time.perf_counter()
            try:
                response = self.http.post("/api/chat", json=body)
                record["http_status"] = response.status_code
                record["raw_response"] = response.text
                response.raise_for_status()
                envelope = response.json()
                if not isinstance(envelope, dict):
                    raise ValueError("chat response envelope must be an object")
                record["ollama_runtime"] = {
                    k: envelope.get(k)
                    for k in (
                        "total_duration",
                        "load_duration",
                        "prompt_eval_count",
                        "prompt_eval_duration",
                        "eval_count",
                        "eval_duration",
                    )
                }
                invalid_runtime = []
                for field, value in record["ollama_runtime"].items():
                    if value is not None and (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0
                    ):
                        invalid_runtime.append(field)
                        record["ollama_runtime"][field] = None
                if invalid_runtime:
                    raise ValueError(f"invalid Ollama runtime fields {','.join(invalid_runtime)}")
                actual_prompt = envelope.get("prompt_eval_count")
                record["prompt_budget_check"] = {
                    "actual_prompt_eval_count": actual_prompt,
                    "within_estimate": actual_prompt <= record["estimated_input_tokens"]
                    if actual_prompt is not None
                    else None,
                    "output_reserve_available": actual_prompt
                    <= self.config.num_ctx - body["options"]["num_predict"]
                    if actual_prompt is not None
                    else None,
                }
                if envelope.get("remote_host") or envelope.get("remote_model"):
                    raise ValueError("remote inference response is forbidden")
                if envelope.get("done") is not True or envelope.get("done_reason") == "length":
                    raise ValueError("incomplete/truncated response")
                message = envelope.get("message", {})
                if not isinstance(message, dict):
                    raise ValueError("chat message must be an object")
                if message.get("tool_calls"):
                    raise ValueError("tool calls are forbidden")
                thinking = message.get("thinking") or ""
                if not isinstance(thinking, str):
                    raise ValueError("thinking output must be a string")
                if self.config.think is False and thinking.strip():
                    raise ValueError("server returned thinking despite think=false")
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty model response")
                validated = schema_class.model_validate_json(content)
                if validator:
                    if validator(validated) is False:
                        raise ValueError("application validator rejected the response")
                record["validated_response"] = validated.model_dump(mode="json")
                record["status"] = "completed"
                return validated
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                # Error text is bounded and does not repeat source dialogue in
                # system messages; Pydantic errors can otherwise echo inputs.
                last_error = type(exc).__name__ + ": " + str(exc).split("input_value=")[0][:400]
                record["error"] = last_error
                record["status"] = "failed"
            finally:
                record["latency_s"] = time.perf_counter() - started
                if self._stage_metrics is not None:
                    self._stage_metrics["requests_total"] += 1
                    self._stage_metrics["failed_attempts"] += record["status"] == "failed"
                    self._stage_metrics["request_latency_s"] += record["latency_s"]
                    runtime = record.get("ollama_runtime", {})
                    for field, metric in (
                        ("load_duration", "ollama_load_s"),
                        ("total_duration", "ollama_total_s"),
                    ):
                        value = runtime.get(field)
                        if (
                            isinstance(value, (int, float))
                            and not isinstance(value, bool)
                            and math.isfinite(value)
                            and value >= 0
                        ):
                            self._stage_metrics[metric] += value / 1e9
                atomic_json(request_dir / f"attempt-{attempt + 1}.json", record)
        raise LLMError(
            f"Request {request_id} failed after {self.config.retries + 1} attempts: {last_error}. Needs review; no substitute output created."
        )

"""Controlled M0/M1/M2 translation with independent per-target caches."""

from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

from .cache import StageCache, atomic_json, stable_hash
from .config import Config
from .llm import (
    TOKEN_ESTIMATOR_VERSION,
    OllamaClient,
    PromptBudgetError,
    estimated_tokens,
    payload_budget,
    read_prompt,
    segment_data,
)
from .schemas import GlossaryEntry, Transcript, Translation, TranslationMode, TranslationSet


def load_glossary(path: str | Path) -> list[GlossaryEntry]:
    required = {"source_term", "preferred_english", "entity_type", "note", "provenance"}
    entries: list[GlossaryEntry] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != required:
            raise ValueError(
                "Glossary CSV must have exactly source_term,preferred_english,entity_type,note,provenance columns"
            )
        for line, row in enumerate(reader, 2):
            if not any(row.values()):
                continue
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed glossary row {line}")
            entry = GlossaryEntry.model_validate({k: v.strip() for k, v in row.items()})
            if any(old.source_term == entry.source_term for old in entries):
                raise ValueError(f"Duplicate glossary source term at row {line}")
            entries.append(entry)
    return entries


def translation_payload(
    transcript: Transcript,
    segment_id: str,
    mode: TranslationMode | str,
    glossary: list[GlossaryEntry],
    config: Config,
) -> dict:
    mode = TranslationMode(mode)
    index = next((i for i, s in enumerate(transcript.segments) if s.segment_id == segment_id), None)
    if index is None:
        raise ValueError("Unknown translation target ID")
    payload = {"target": segment_data(transcript.segments[index])}
    if mode != TranslationMode.segment:
        payload["context_before"] = [
            segment_data(s) for s in transcript.segments[max(0, index - config.context_before) : index]
        ]
        payload["context_after"] = [
            segment_data(s) for s in transcript.segments[index + 1 : index + 1 + config.context_after]
        ]
    if mode == TranslationMode.context_glossary:
        payload["glossary"] = [g.model_dump(mode="json") for g in glossary]
    return payload


def _japanese_share(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    japanese = [ch for ch in letters if "぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" or "ｦ" <= ch <= "ﾟ"]
    return len(japanese) / len(letters) if letters else 0.0


def _comparable(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def validate_translation(
    item: Translation,
    target_id: str,
    mode: TranslationMode,
    glossary: list[GlossaryEntry],
    source_ja: str | None = None,
) -> None:
    if item.segment_id != target_id:
        raise ValueError("translation returned the wrong target ID")
    # A schema-valid answer can still be untranslated: the pilot accepted two M1
    # outputs that copied the Japanese source into text_en. Reject such copies.
    if (
        source_ja is not None
        and _comparable(item.text_en)
        and _comparable(item.text_en) == _comparable(source_ja)
    ):
        raise ValueError("translation copies the Japanese source; return an English translation")
    if _japanese_share(item.text_en) > 0.5:
        raise ValueError("translation is mostly Japanese script; return an English translation")
    allowed = {g.source_term for g in glossary} if mode == TranslationMode.context_glossary else set()
    if not set(item.applied_glossary_terms) <= allowed:
        raise ValueError("translation reports an unavailable glossary term")
    if len(item.applied_glossary_terms) != len(set(item.applied_glossary_terms)):
        raise ValueError("translation contains duplicate glossary terms")


def translate_segments(
    transcript: Transcript,
    target_ids: list[str],
    mode: TranslationMode | str,
    glossary: list[GlossaryEntry],
    client: OllamaClient,
    config: Config,
    cache_dir: Path,
    resume: bool = True,
) -> TranslationSet:
    mode = TranslationMode(mode)
    if len(target_ids) != len(set(target_ids)):
        raise ValueError("Duplicate translation target ID")
    index = {s.segment_id: i for i, s in enumerate(transcript.segments)}
    if not set(target_ids) <= index.keys():
        raise ValueError("Unknown translation target ID")
    # Order is source order for all three modes, regardless of caller selection.
    ordered = sorted(target_ids, key=index.__getitem__)
    system = read_prompt("translate")
    budget = payload_budget(config.llm, system, Translation)
    payloads = [translation_payload(transcript, sid, mode, glossary, config) for sid in ordered]
    decisions = {
        "mode": mode.value,
        "prompt_version": config.prompt_version,
        "budget_estimate": budget,
        "estimator": TOKEN_ESTIMATOR_VERSION,
        "targets": [
            {"segment_id": sid, "estimated_tokens": estimated_tokens(payload)}
            for sid, payload in zip(ordered, payloads)
        ],
    }
    atomic_json(
        client.audit_dir / f"translation-plan-{mode.value}-{stable_hash(ordered)[:16]}.json", decisions
    )
    if any(estimated_tokens(p) > budget for p in payloads):
        raise PromptBudgetError(
            "A target plus its prescribed context/glossary exceeds the context budget. Increase num_ctx or explicitly revise development configuration; no context was silently removed."
        )
    cache = StageCache(Path(cache_dir))
    translations: list[Translation] = []
    with client.stage(f"translation-{mode.value}"):
        if client.digest == "unresolved":
            raise ValueError("Translation requires an actual model digest")
        metrics = getattr(client, "_stage_metrics", None)
        if metrics is not None:
            metrics.setdefault("processed_audio_duration_s", 0.0)
            metrics["requested_audio_duration_s"] = metrics.get("requested_audio_duration_s", 0.0) + sum(
                transcript.segments[index[sid]].end_s - transcript.segments[index[sid]].start_s
                for sid in ordered
            )
        for sid, payload in zip(ordered, payloads):
            key = stable_hash(
                {
                    "mode": mode.value,
                    "source_asr_digest": transcript.model_digest,
                    "payload": payload,
                    "model": config.llm.model,
                    "model_digest": client.digest,
                    "decoding": config.llm.model_dump(mode="json"),
                    "prompt": system,
                    "prompt_version": config.prompt_version,
                    "synthetic": transcript.synthetic,
                }
            )

            def run_one(target=sid, data=payload):
                active = getattr(client, "_stage_metrics", None)
                if active is not None:
                    segment = transcript.segments[index[target]]
                    active["processed_audio_duration_s"] = (
                        active.get("processed_audio_duration_s", 0.0) + segment.end_s - segment.start_s
                    )
                result = client.structured(
                    system,
                    data,
                    Translation,
                    f"translation-{mode.value}-{target}",
                    lambda item: validate_translation(
                        item, target, mode, glossary, transcript.segments[index[target]].text_ja
                    ),
                )
                return result.model_dump(mode="json")

            cached = cache.run(
                f"translation-{mode.value}-{stable_hash(sid)[:16]}", key, run_one, resume=resume
            )
            metrics = getattr(client, "_stage_metrics", None)
            if metrics is not None:
                metrics["cache_hits"] += cache.last_cache_hit
            decisions["targets"][len(translations)]["cache_hit"] = cache.last_cache_hit
            atomic_json(
                client.audit_dir / f"translation-plan-{mode.value}-{stable_hash(ordered)[:16]}.json",
                decisions,
            )
            item = Translation.model_validate(cached)
            validate_translation(item, sid, mode, glossary)
            translations.append(item)
    result = TranslationSet(
        mode=mode,
        translations=translations,
        model=config.llm.model,
        model_digest=client.digest,
        synthetic=transcript.synthetic,
    )
    if {t.segment_id for t in result.translations} != set(target_ids):
        raise ValueError("Translation output lost or added target IDs")
    return result

"""Evidence-grounded Indonesian publishing drafts, separate from translations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat, model_validator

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
from .schemas import Clip, Schema, Transcript


class EditorialDraft(Schema):
    """Generated text; evidence is validated against this clip by the caller."""

    title_id: str = Field(min_length=1, max_length=180)
    caption_id: str = Field(min_length=1, max_length=650)
    essence_id: str = Field(min_length=1, max_length=400)
    evidence_segment_ids: list[str] = Field(min_length=1, max_length=3)
    needs_review: bool
    review_note: str = Field(max_length=240)

    @model_validator(mode="after")
    def concise_text(self):
        for name, limit in (("title_id", 16), ("caption_id", 55), ("essence_id", 35)):
            value = getattr(self, name)
            if not value.strip() or len(value.split()) > limit:
                raise ValueError(f"{name} must be nonempty and <= {limit} words")
            if any(ord(char) < 32 and char not in "\n\t" for char in value):
                raise ValueError(f"{name} contains a control character")
        if len(self.evidence_segment_ids) != len(set(self.evidence_segment_ids)):
            raise ValueError("editorial contains duplicate evidence IDs")
        if self.needs_review and not self.review_note.strip():
            raise ValueError("needs_review editorial requires a review note")
        return self


class EditorialRecord(EditorialDraft):
    """Attribution and reproducibility metadata never enter subtitle prompts."""

    clip_id: str
    creator: str
    creator_display_name: str
    model: str
    model_digest: str
    source_asr_digest: str
    source_text_digest: str = Field(default="", pattern=r"^(?:[a-f0-9]{64})?$")
    source_segment_ids: list[str] = Field(min_length=1)
    source_start_s: FiniteFloat = Field(ge=0)
    source_end_s: FiniteFloat = Field(gt=0)
    asr_review_flags: dict[str, list[str]] = Field(default_factory=dict)
    review_note: str = Field(max_length=480)
    synthetic: bool
    draft: Literal[True] = True

    @model_validator(mode="after")
    def source_provenance(self):
        if self.source_end_s <= self.source_start_s:
            raise ValueError("Editorial source interval must be positive")
        if len(self.source_segment_ids) != len(set(self.source_segment_ids)):
            raise ValueError("Duplicate editorial source segment ID")
        if not set(self.evidence_segment_ids) <= set(self.source_segment_ids):
            raise ValueError("Editorial evidence lies outside its recorded source")
        if not set(self.asr_review_flags) <= set(self.source_segment_ids):
            raise ValueError("Editorial ASR review flags lie outside its recorded source")
        return self


def editorial_source_text_digest(transcript: Transcript, segment_ids: list[str]) -> str:
    """Hash actual selected dialogue in source order, including human edits.

    This content hash is separate from the original ASR model provenance. It
    excludes timestamps, unrelated dialogue, and quality indicators.
    """
    ids = set(segment_ids)
    known = {segment.segment_id for segment in transcript.segments}
    if len(ids) != len(segment_ids) or not ids <= known:
        raise ValueError("Editorial source text digest needs unique known segment IDs")
    return stable_hash(
        [segment_data(segment) for segment in transcript.segments if segment.segment_id in ids]
    )


def editorial_payload(
    transcript: Transcript,
    clip: Clip,
    creator: str,
    *,
    creator_display_name: str | None = None,
) -> dict:
    """Only raw clip dialogue supports claims; the creator is attribution."""
    label = creator.strip() if creator_display_name is None else creator_display_name.strip()
    if len(creator) > 120 or len(label) > 120:
        raise ValueError("Creator attribution is limited to 120 characters")
    index = {segment.segment_id: i for i, segment in enumerate(transcript.segments)}
    if len(clip.segment_ids) != len(set(clip.segment_ids)):
        raise ValueError("Duplicate editorial clip segment ID")
    if not set(clip.segment_ids) <= index.keys():
        raise ValueError("Unknown editorial clip segment ID")
    positions = [index[sid] for sid in clip.segment_ids]
    if not positions or positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError("Editorial clip segments must be a contiguous source interval")
    segments = [transcript.segments[position] for position in positions]
    if (
        clip.start_segment_id != segments[0].segment_id
        or clip.end_segment_id != segments[-1].segment_id
        or any(s.start_s < clip.start_s - 0.05 or s.end_s > clip.end_s + 0.05 for s in segments)
    ):
        raise ValueError("Editorial segment IDs do not match the clip interval")
    values = clip.model_dump(mode="json")
    narrative = {
        name: values[name]
        for name in ("essence_en", "setup_segment_id", "payoff_segment_id", "completeness_note")
        if values.get(name)
    }
    for name in ("setup_segment_id", "payoff_segment_id"):
        if narrative.get(name) and narrative[name] not in clip.segment_ids:
            raise ValueError("Editorial narrative anchor lies outside the clip")
    payload = {
        "creator_attribution": label,
        "segments": [
            {
                **segment_data(segment),
                **({"review_flags": sorted(set(segment.review_flags))} if segment.review_flags else {}),
            }
            for segment in segments
        ],
    }
    if narrative:
        payload["unverified_story_plan"] = narrative
    return payload


def validate_editorial(item: EditorialDraft, clip: Clip, attribution: str) -> None:
    if not set(item.evidence_segment_ids) <= set(clip.segment_ids):
        raise ValueError("Editorial evidence lies outside the clip")
    if attribution and attribution.casefold() not in item.title_id.casefold():
        raise ValueError("Editorial title must name the supplied creator attribution")


def generate_editorial(
    transcript: Transcript,
    clips: list[Clip],
    creator: str,
    client: OllamaClient,
    config: Config,
    cache_dir: Path,
    resume: bool = True,
    *,
    creator_display_name: str | None = None,
) -> list[EditorialRecord]:
    """Generate one audited draft per clip; partial successes survive a retry.

    Failure is explicit. No summary, generic caption, or fabricated fallback is
    substituted when evidence, token budget, or model output is insufficient.
    """
    if len({clip.clip_id for clip in clips}) != len(clips):
        raise ValueError("Duplicate editorial clip ID")
    attribution = creator.strip() if creator_display_name is None else creator_display_name.strip()
    system = read_prompt("editorial")
    budget = payload_budget(config.llm, system, EditorialDraft)
    payloads = [
        editorial_payload(transcript, clip, creator, creator_display_name=creator_display_name)
        for clip in clips
    ]
    decisions = {
        "prompt_version": config.prompt_version,
        "budget_estimate": budget,
        "estimator": TOKEN_ESTIMATOR_VERSION,
        "clips": [
            {"clip_id": clip.clip_id, "estimated_tokens": estimated_tokens(payload)}
            for clip, payload in zip(clips, payloads)
        ],
    }
    plan_path = client.audit_dir / f"editorial-plan-{stable_hash([c.clip_id for c in clips])[:16]}.json"
    atomic_json(plan_path, decisions)
    if any(estimated_tokens(payload) > budget for payload in payloads):
        raise PromptBudgetError(
            "A complete clip exceeds the editorial context budget. Increase num_ctx or review its boundaries; no dialogue was silently removed."
        )
    if not clips:
        return []
    cache = StageCache(cache_dir)
    records: list[EditorialRecord] = []
    with client.stage("editorial"):
        if client.digest == "unresolved":
            raise ValueError("Editorial generation requires an actual model digest")
        metrics = getattr(client, "_stage_metrics", None)
        if metrics is not None:
            metrics.setdefault("processed_audio_duration_s", 0.0)
            metrics["requested_audio_duration_s"] = metrics.get("requested_audio_duration_s", 0.0) + sum(
                clip.end_s - clip.start_s for clip in clips
            )
        for clip, payload in zip(clips, payloads):
            key = stable_hash(
                {
                    "clip": clip.model_dump(mode="json"),
                    "source_asr_digest": transcript.model_digest,
                    "payload": payload,
                    "creator": creator,
                    "creator_display_name": attribution,
                    "model": config.llm.model,
                    "model_digest": client.digest,
                    "decoding": config.llm.model_dump(mode="json"),
                    "prompt": system,
                    "schema": EditorialDraft.model_json_schema(),
                    "prompt_version": config.prompt_version,
                    "synthetic": transcript.synthetic,
                }
            )

            def run_one(target=clip, data=payload):
                active = getattr(client, "_stage_metrics", None)
                if active is not None:
                    active["processed_audio_duration_s"] = (
                        active.get("processed_audio_duration_s", 0.0) + target.end_s - target.start_s
                    )
                result = client.structured(
                    system,
                    data,
                    EditorialDraft,
                    f"editorial-{target.clip_id}",
                    lambda item: validate_editorial(item, target, attribution),
                )
                return result.model_dump(mode="json")

            cached = cache.run(f"editorial-{stable_hash(clip.clip_id)[:16]}", key, run_one, resume=resume)
            metrics = getattr(client, "_stage_metrics", None)
            if metrics is not None:
                metrics["cache_hits"] = metrics.get("cache_hits", 0) + cache.last_cache_hit
            decisions["clips"][len(records)]["cache_hit"] = cache.last_cache_hit
            atomic_json(plan_path, decisions)
            item = EditorialDraft.model_validate(cached)
            validate_editorial(item, clip, attribution)
            # Keep the model response/cache untouched. These noncalibrated input
            # indicators independently require human review of the final draft.
            flags = {
                segment.segment_id: sorted(set(segment.review_flags))
                for segment in transcript.segments
                if segment.segment_id in clip.segment_ids and segment.review_flags
            }
            values = item.model_dump(mode="json")
            if flags:
                values["needs_review"] = True
                qc_note = (
                    f"Indikator ASR pada {len(flags)} segmen memerlukan review sumber; "
                    "flag ini tidak mengukur akurasi."
                )
                values["review_note"] = "\n".join(
                    text for text in (item.review_note.strip(), qc_note) if text
                )
            records.append(
                EditorialRecord(
                    **values,
                    clip_id=clip.clip_id,
                    creator=creator,
                    creator_display_name=attribution,
                    model=config.llm.model,
                    model_digest=client.digest,
                    source_asr_digest=transcript.model_digest,
                    source_text_digest=editorial_source_text_digest(transcript, clip.segment_ids),
                    source_segment_ids=clip.segment_ids,
                    source_start_s=clip.start_s,
                    source_end_s=clip.end_s,
                    asr_review_flags=flags,
                    synthetic=transcript.synthetic,
                )
            )
    return records

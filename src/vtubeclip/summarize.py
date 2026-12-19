"""Whole-segment chunk summaries followed by evidence-preserving reduction."""

from __future__ import annotations

from .cache import atomic_json, stable_hash
from .config import Config
from .llm import (
    TOKEN_ESTIMATOR_VERSION,
    OllamaClient,
    PromptBudgetError,
    chunk_segments,
    estimated_tokens,
    payload_budget,
    read_prompt,
    segment_data,
)
from .schemas import Summary, Transcript


def validate_summary(summary: Summary, allowed_ids: set[str]) -> None:
    if not summary.title_en.strip():
        raise ValueError("summary title is empty")
    for point in summary.points:
        if not point.text_en.strip():
            raise ValueError("summary point is empty")
        if len(point.evidence_segment_ids) != len(set(point.evidence_segment_ids)):
            raise ValueError("duplicate summary evidence IDs")
        if not set(point.evidence_segment_ids) <= allowed_ids:
            raise ValueError("summary contains unknown evidence ID")


def _validate_brief_summary(summary: Summary, allowed_ids: set[str]) -> None:
    validate_summary(summary, allowed_ids)
    if len(summary.points) > 3 or len(summary.title_en.split()) > 12:
        raise ValueError("summary must have at most 3 points and a title of at most 12 words")
    for point in summary.points:
        if len(point.text_en.split()) > 25 or len(point.evidence_segment_ids) > 2:
            raise ValueError("each summary point must have at most 25 words and 1-2 evidence IDs")


def summarize(transcript: Transcript, client: OllamaClient, config: Config) -> Summary:
    if not transcript.segments:
        raise ValueError("No ASR dialogue is available to summarize")
    system = read_prompt("summarize")
    budget = payload_budget(config.llm, system, Summary)
    chunks = chunk_segments(transcript.segments, budget, overlap=3)
    plan = {
        "prompt_version": config.prompt_version,
        "budget_estimate": budget,
        "estimator": TOKEN_ESTIMATOR_VERSION,
        "chunks": [[s.segment_id for s in chunk] for chunk in chunks],
        "merge_rounds": [],
    }
    plan_path = client.audit_dir / f"summary-plan-{stable_hash(transcript.model_dump(mode='json'))[:16]}.json"
    atomic_json(plan_path, plan)
    with client.stage("summary"):
        summaries: list[Summary] = []
        for index, chunk in enumerate(chunks):
            allowed = {s.segment_id for s in chunk}
            result = client.structured(
                system,
                {"segments": [segment_data(s) for s in chunk]},
                Summary,
                f"summary-chunk-{index}",
                lambda item, ids=allowed: _validate_brief_summary(item, ids),
            )
            summaries.append(result)
        round_index = 0
        while len(summaries) > 1:
            groups: list[list[Summary]] = []
            current: list[Summary] = []
            for summary in summaries:
                prospective = {"chunk_summaries": [s.model_dump(mode="json") for s in current + [summary]]}
                if estimated_tokens(prospective) > budget:
                    if not current:
                        raise PromptBudgetError(
                            "A chunk summary exceeds merge context; reduce source chunk budget or configure a larger context"
                        )
                    groups.append(current)
                    current = [summary]
                else:
                    current.append(summary)
            if current:
                groups.append(current)
            if len(groups) == len(summaries):
                raise PromptBudgetError(
                    "Summaries cannot be combined in this context budget; increase num_ctx explicitly"
                )
            plan["merge_rounds"].append([len(g) for g in groups])
            atomic_json(plan_path, plan)
            merged: list[Summary] = []
            for index, group in enumerate(groups):
                if len(group) == 1:
                    merged.append(group[0])
                    continue
                allowed = {sid for s in group for p in s.points for sid in p.evidence_segment_ids}
                result = client.structured(
                    system,
                    {"chunk_summaries": [s.model_dump(mode="json") for s in group]},
                    Summary,
                    f"summary-merge-{round_index}-{index}",
                    lambda item, ids=allowed: _validate_brief_summary(item, ids),
                )
                merged.append(result)
            summaries = merged
            round_index += 1
    return summaries[0]

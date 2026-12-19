"""Evidence-validated ID selection and deterministic whole-utterance clips."""

from __future__ import annotations

import unicodedata

from pydantic import Field

from .cache import atomic_json, stable_hash
from .config import Config, HighlightConfig
from .llm import (
    TOKEN_ESTIMATOR_VERSION,
    LLMError,
    OllamaClient,
    PromptBudgetError,
    estimated_tokens,
    payload_budget,
    read_prompt,
    segment_data,
)
from .schemas import Clip, HighlightCandidate, Schema, Segment, Transcript

NARRATIVE_WORD_CAPS = {"title_en": 16, "selection_reason": 40, "essence_en": 40, "completeness_note": 30}


class NarrativeCandidate(HighlightCandidate):
    """New selections require an explicit arc; old saved clips remain readable."""

    title_en: str = Field(min_length=1, max_length=180)
    selection_reason: str = Field(min_length=1, max_length=512)
    evidence_segment_ids: list[str] = Field(min_length=1, max_length=2)
    essence_en: str = Field(min_length=1, max_length=512)
    setup_segment_id: str = Field(min_length=1)
    payoff_segment_id: str = Field(min_length=1)
    completeness_note: str = Field(min_length=1, max_length=384)


class HighlightResponse(Schema):
    # Bound JSON output as well as input for the 4096-token laptop profile.
    candidates: list[NarrativeCandidate] = Field(max_length=2)


class HighlightRepairResponse(Schema):
    candidates: list[NarrativeCandidate] = Field(max_length=1)


def highlight_payload(chunk: list[Segment], config: HighlightConfig) -> dict:
    """Input timing helps selection; only source IDs may define output cuts."""
    origin = chunk[0].start_s
    return {
        "duration_bounds_s": [config.min_seconds, config.max_seconds],
        "segments": [
            {
                **segment_data(segment),
                "elapsed_s": round(segment.start_s - origin, 3),
                "duration_s": round(segment.end_s - segment.start_s, 3),
            }
            for segment in chunk
        ],
    }


def chunk_highlight_segments(
    segments: list[Segment], budget: int, config: HighlightConfig, overlap: int = 3
) -> list[list[Segment]]:
    """Count the actual timing-enriched payload without splitting utterances."""
    if budget <= 0:
        raise PromptBudgetError("Context configuration leaves no highlight payload budget")
    chunks: list[list[Segment]] = []
    start = 0
    while start < len(segments):
        end = start
        while (
            end < len(segments)
            and estimated_tokens(highlight_payload(segments[start : end + 1], config)) <= budget
        ):
            end += 1
        if end == start:
            raise PromptBudgetError(
                f"Segment {segments[start].segment_id} exceeds the highlight prompt budget; review its utterance explicitly"
            )
        chunks.append(segments[start:end])
        if end == len(segments):
            break
        start = max(start + 1, end - overlap)
    return chunks


def validate_candidate(
    candidate: HighlightCandidate,
    transcript: Transcript,
    allowed_ids: set[str] | None = None,
    require_narrative: bool = False,
) -> tuple[int, int]:
    index = {s.segment_id: i for i, s in enumerate(transcript.segments)}
    ids = {candidate.start_segment_id, candidate.end_segment_id, *candidate.evidence_segment_ids}
    if not ids <= index.keys() or (allowed_ids is not None and not ids <= allowed_ids):
        raise ValueError("highlight contains unknown or unavailable segment ID")
    start, end = index[candidate.start_segment_id], index[candidate.end_segment_id]
    if end < start:
        raise ValueError("highlight end ID precedes start ID")
    if len(candidate.evidence_segment_ids) != len(set(candidate.evidence_segment_ids)):
        raise ValueError("highlight contains duplicate evidence IDs")
    if any(not start <= index[sid] <= end for sid in candidate.evidence_segment_ids):
        raise ValueError("highlight evidence is outside its contiguous interval")
    if not candidate.title_en.strip() or not candidate.selection_reason.strip():
        raise ValueError("highlight title/reason is empty")
    narrative = (
        candidate.essence_en,
        candidate.setup_segment_id,
        candidate.payoff_segment_id,
        candidate.completeness_note,
    )
    if require_narrative or any(narrative):
        if not all(value.strip() for value in narrative):
            raise ValueError("highlight requires essence, setup, payoff, and completeness note")
        anchors = {candidate.setup_segment_id, candidate.payoff_segment_id}
        if not anchors <= index.keys() or (allowed_ids is not None and not anchors <= allowed_ids):
            raise ValueError("highlight narrative contains unknown or unavailable segment ID")
        setup, payoff = index[candidate.setup_segment_id], index[candidate.payoff_segment_id]
        # Policy v6: setup and payoff are distinct utterances, so a reviewer can
        # locate each event in its own segment (v5 accepted setup == payoff).
        if not start <= setup < payoff <= end:
            raise ValueError(
                "highlight setup and payoff must be distinct segments, setup before payoff, within its contiguous interval"
            )
        if not anchors <= set(candidate.evidence_segment_ids):
            raise ValueError("highlight evidence must include its setup and payoff IDs")
    return start, end


def _validate_brief_narratives(
    candidates: list[NarrativeCandidate], transcript: Transcript, allowed_ids: set[str]
) -> None:
    for candidate in candidates:
        validate_candidate(candidate, transcript, allowed_ids, require_narrative=True)
        descriptions = {
            "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())
            for text in (candidate.essence_en, candidate.selection_reason, candidate.completeness_note)
        }
        if len(descriptions) == 1:
            raise ValueError(
                "Highlight essence, reason, and completeness all repeat one label; describe a concrete event/outcome, its interest, and its complete arc distinctly"
            )
        if (
            any(len(getattr(candidate, field).split()) > cap for field, cap in NARRATIVE_WORD_CAPS.items())
            or len(candidate.evidence_segment_ids) > 2
        ):
            raise ValueError(
                "highlight title <=16 words, reason <=40, essence <=40, completeness <=30; evidence 1-2 IDs"
            )


def _candidate_duration(candidate: HighlightCandidate, transcript: Transcript) -> float:
    start, end = validate_candidate(candidate, transcript)
    return max(s.end_s for s in transcript.segments[start : end + 1]) - transcript.segments[start].start_s


def _dialogue_gate(clip: Clip, transcript: Transcript) -> dict:
    selected = set(clip.segment_ids)
    flagged = [
        segment.segment_id
        for segment in transcript.segments
        if segment.segment_id in selected and "high_no_speech_indicator" in segment.review_flags
    ]
    return {
        "passed": len(flagged) * 2 <= len(selected),
        "flagged_segment_ids": flagged,
        "flagged_count": len(flagged),
        "segment_count": len(selected),
        "note": "ASR indicators are uncalibrated; this gate flags unreliable dialogue, not semantic accuracy or song detection.",
    }


def build_clip(candidate: HighlightCandidate, transcript: Transcript, config: HighlightConfig) -> Clip:
    start, end = validate_candidate(candidate, transcript)
    segments = transcript.segments

    def duration(left: int, right: int) -> float:
        return max(s.end_s for s in segments[left : right + 1]) - segments[left].start_s

    if duration(start, end) > config.max_seconds:
        raise ValueError("indivisible candidate exceeds maximum duration; needs_review")
    if candidate.essence_en:
        # The model must identify the entire justified arc. Adjacent dialogue
        # is not automatically relevant just because the duration is short.
        if duration(start, end) < config.min_seconds:
            raise ValueError(
                "complete narrative is below minimum duration; needs_review without unrelated padding"
            )
    else:
        # Preserve deterministic interval behavior for legacy saved candidates.
        # Fresh inference uses NarrativeCandidate and never enters this branch.
        for _ in range(config.padding_segments):
            if start > 0 and duration(start - 1, end) <= config.max_seconds:
                start -= 1
            if end + 1 < len(segments) and duration(start, end + 1) <= config.max_seconds:
                end += 1
        while duration(start, end) < config.min_seconds:
            possible = []
            if start > 0 and duration(start - 1, end) <= config.max_seconds:
                possible.append((duration(start - 1, end), 0, start - 1, end))
            if end + 1 < len(segments) and duration(start, end + 1) <= config.max_seconds:
                possible.append((duration(start, end + 1), 1, start, end + 1))
            if not possible:
                break
            _, _, start, end = min(possible)
    chosen = segments[start : end + 1]
    flags = []
    if duration(start, end) < config.min_seconds:
        flags.extend(["duration_below_min", "needs_review"])
    # ASR overlaps are retained, not repaired speculatively; reviewers can inspect.
    if any(b.start_s < a.end_s for a, b in zip(chosen, chosen[1:])):
        flags.extend(["overlapping_asr_segments", "needs_review"])
    values = candidate.model_dump(mode="json")
    # Start/end IDs represent the exact final interval, including legacy padding.
    values.update(start_segment_id=chosen[0].segment_id, end_segment_id=chosen[-1].segment_id)
    clip_id = (
        "clip-"
        + stable_hash(
            {
                "video_id": transcript.video_id,
                "segments": [s.segment_id for s in chosen],
                "evidence": sorted(candidate.evidence_segment_ids),
            }
        )[:16]
    )
    return Clip(
        **values,
        clip_id=clip_id,
        start_s=chosen[0].start_s,
        end_s=max(s.end_s for s in chosen),
        segment_ids=[s.segment_id for s in chosen],
        review_flags=sorted(set(flags)),
    )


def deduplicate_and_select(clips: list[Clip], top_k: int) -> list[Clip]:
    # Stable ranking: heuristic score first, then earliest interval and stable IDs.
    ordered = sorted(clips, key=lambda c: (-c.rubric_score, c.start_s, c.end_s, c.clip_id, c.title_en))
    selected: list[Clip] = []
    seen_evidence: set[tuple[str, ...]] = set()
    for clip in ordered:
        evidence = tuple(sorted(clip.evidence_segment_ids))
        if evidence in seen_evidence:
            continue
        if any(clip.start_s < old.end_s and old.start_s < clip.end_s for old in selected):
            continue
        selected.append(clip)
        seen_evidence.add(evidence)
        if len(selected) == top_k:
            break
    return sorted(selected, key=lambda c: (c.start_s, c.clip_id))


def select_highlights(transcript: Transcript, client: OllamaClient, config: Config) -> list[Clip]:
    if config.research and config.highlight.top_k > 3:
        raise ValueError("Research permits at most 3 highlights per source")
    if not transcript.segments:
        raise ValueError("No ASR dialogue is available for highlight selection")
    system = read_prompt("highlights")
    repair_system = read_prompt("highlights_repair")
    budget = payload_budget(config.llm, system, HighlightResponse)
    repair_budget = payload_budget(config.llm, repair_system, HighlightRepairResponse)
    chunks = chunk_highlight_segments(transcript.segments, budget, config.highlight, overlap=3)
    plan = {
        "prompt_version": config.prompt_version,
        "selection_policy": "complete_arc_v6",
        "status": "running",
        "output_word_caps": NARRATIVE_WORD_CAPS,
        "fresh_candidate_padding": "none; retain only the explicitly selected complete arc",
        "candidate_limit_per_chunk": 2,
        "repair_limit_per_chunk": 1,
        "repair_budget_estimate": repair_budget,
        "repair_prompt_hash": stable_hash(repair_system),
        "dialogue_gate": "exclude a strict majority of high_no_speech_indicator segments; uncalibrated ASR indicators",
        "duration_bounds_s": [config.highlight.min_seconds, config.highlight.max_seconds],
        "budget_estimate": budget,
        "estimator": TOKEN_ESTIMATOR_VERSION,
        "chunks": [[s.segment_id for s in chunk] for chunk in chunks],
        "rejected_candidates": [],
        "candidates_before_selection": [],
        "repair_attempts": [],
        "dialogue_gate_results": [],
        "failed_chunks": [],
    }
    plan_path = (
        client.audit_dir / f"highlights-plan-{stable_hash(transcript.model_dump(mode='json'))[:16]}.json"
    )
    atomic_json(plan_path, plan)
    clips: list[Clip] = []

    def consider(candidate: NarrativeCandidate, chunk_index: int, origin: str) -> None:
        record = {
            "candidate": candidate.model_dump(mode="json"),
            "chunk_index": chunk_index,
            "origin": origin,
        }
        try:
            clip = build_clip(candidate, transcript, config.highlight)
        except ValueError as exc:
            plan["rejected_candidates"].append({**record, "status": "needs_review", "reason": str(exc)})
            return
        gate = _dialogue_gate(clip, transcript)
        plan["dialogue_gate_results"].append({"clip_id": clip.clip_id, **gate})
        if not gate["passed"]:
            clip.review_flags = sorted(
                set(clip.review_flags + ["unreliable_dialogue_candidate", "needs_review"])
            )
            plan["rejected_candidates"].append(
                {
                    **record,
                    "clip": clip.model_dump(mode="json"),
                    "status": "needs_review",
                    "reason": "unreliable_dialogue_candidate: a strict majority of segments carry uncalibrated ASR no-speech indicators",
                    "dialogue_gate": gate,
                }
            )
            return
        clips.append(clip)
        plan["candidates_before_selection"].append(clip.model_dump(mode="json"))

    with client.stage("highlights"):
        for index, chunk in enumerate(chunks):
            allowed = {s.segment_id for s in chunk}

            def validate(response: HighlightResponse) -> None:
                _validate_brief_narratives(response.candidates, transcript, allowed)

            request_id = f"highlights-chunk-{index}"
            try:
                response = client.structured(
                    system,
                    highlight_payload(chunk, config.highlight),
                    HighlightResponse,
                    request_id,
                    validate,
                )
            except LLMError as exc:
                plan["failed_chunks"].append(
                    {
                        "chunk_index": index,
                        "phase": "initial",
                        "request_id": request_id,
                        "segment_ids": [segment.segment_id for segment in chunk],
                        "error": str(exc),
                    }
                )
                if config.research:
                    plan["status"] = "failed"
                    atomic_json(plan_path, plan)
                    raise
                atomic_json(plan_path, plan)
                continue
            for candidate in response.candidates:
                consider(candidate, index, "initial")
            short = [
                candidate
                for candidate in response.candidates
                if _candidate_duration(candidate, transcript) < config.highlight.min_seconds
            ]
            if short:
                positions = {s.segment_id: i for i, s in enumerate(transcript.segments)}
                hint = min(
                    short,
                    key=lambda candidate: (
                        -candidate.rubric_score,
                        positions[candidate.start_segment_id],
                        positions[candidate.end_segment_id],
                        candidate.essence_en,
                    ),
                )
                data = {
                    **highlight_payload(chunk, config.highlight),
                    "unverified_short_hint": {
                        "start_segment_id": hint.start_segment_id,
                        "end_segment_id": hint.end_segment_id,
                        "essence_en": hint.essence_en,
                    },
                }
                attempt = {
                    "chunk_index": index,
                    "request_id": f"highlights-repair-chunk-{index}",
                    "source_candidate": hint.model_dump(mode="json"),
                    "estimated_payload_tokens": estimated_tokens(data),
                    "status": "pending",
                }
                plan["repair_attempts"].append(attempt)
                atomic_json(plan_path, plan)

                def validate_repair(response: HighlightRepairResponse) -> None:
                    _validate_brief_narratives(response.candidates, transcript, allowed)
                    for candidate in response.candidates:
                        start, end = validate_candidate(
                            candidate, transcript, allowed, require_narrative=True
                        )
                        if (
                            not start
                            <= positions[hint.start_segment_id]
                            <= positions[hint.end_segment_id]
                            <= end
                        ):
                            raise ValueError("Repaired story must contain the rejected short interval")
                        build_clip(candidate, transcript, config.highlight)

                if attempt["estimated_payload_tokens"] > repair_budget:
                    attempt.update(
                        status="skipped_context_budget", reason="Complete repair chunk exceeds its budget"
                    )
                else:
                    attempt["status"] = "running"
                    atomic_json(plan_path, plan)
                    try:
                        repaired = client.structured(
                            repair_system,
                            data,
                            HighlightRepairResponse,
                            attempt["request_id"],
                            validate_repair,
                        )
                    except LLMError as exc:
                        attempt.update(status="failed", error=str(exc))
                        plan["failed_chunks"].append(
                            {
                                "chunk_index": index,
                                "phase": "repair",
                                "request_id": attempt["request_id"],
                                "segment_ids": [segment.segment_id for segment in chunk],
                                "error": str(exc),
                            }
                        )
                        if config.research:
                            plan["status"] = "failed"
                            atomic_json(plan_path, plan)
                            raise
                    else:
                        attempt.update(
                            status="completed" if repaired.candidates else "refused_no_complete_story",
                            candidates=[
                                candidate.model_dump(mode="json") for candidate in repaired.candidates
                            ],
                        )
                        for candidate in repaired.candidates:
                            consider(candidate, index, "repair")
            atomic_json(plan_path, plan)
    result = deduplicate_and_select(clips, config.highlight.top_k)
    if result and plan["failed_chunks"]:
        for clip in result:
            clip.selection_mode = "llm_partial"
    plan["status"] = (
        "completed_partial"
        if result and plan["failed_chunks"]
        else "completed"
        if result
        else "no_complete_story"
    )
    plan["selected_clip_ids"] = [c.clip_id for c in result]
    plan["selected_clips"] = [c.model_dump(mode="json") for c in result]
    if not result:
        plan["completion_note"] = (
            "No validated complete story selected; inspect rejected_candidates and failed_chunks."
        )
    atomic_json(plan_path, plan)
    return result

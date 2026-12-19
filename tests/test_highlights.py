"""Synthetic transcript fixtures; never include in a research dataset."""

import json
from contextlib import contextmanager

import pytest

from vtubeclip.cache import stable_hash
from vtubeclip.config import Config, HighlightConfig
from vtubeclip.highlights import (
    HighlightRepairResponse,
    HighlightResponse,
    NarrativeCandidate,
    build_clip,
    chunk_highlight_segments,
    deduplicate_and_select,
    highlight_payload,
    select_highlights,
    validate_candidate,
)
from vtubeclip.llm import LLMError, PromptBudgetError, estimated_tokens
from vtubeclip.schemas import HighlightCandidate, Segment, Summary, Transcript
from vtubeclip.summarize import _validate_brief_summary, summarize, validate_summary


def test_application_clip_count_does_not_expand_research_limit():
    from pydantic import ValidationError

    assert Config(highlight=HighlightConfig(top_k=12)).highlight.top_k == 12
    assert Config(research=True, highlight=HighlightConfig(top_k=3)).highlight.top_k == 3
    with pytest.raises(ValidationError, match="at most 3 highlights"):
        Config(research=True, highlight=HighlightConfig(top_k=4))
    with pytest.raises(ValidationError):
        HighlightConfig(top_k=13)


def test_fresh_narrative_json_schema_bounds_output_before_generation():
    schema = NarrativeCandidate.model_json_schema()["properties"]
    assert schema["evidence_segment_ids"]["maxItems"] == 2
    assert schema["title_en"]["maxLength"] == 180
    assert schema["essence_en"]["maxLength"] == 512
    # Legacy saved evidence remains readable; this constraint is for new inference.
    assert len(candidate(evidence=["s2", "s3", "s4"]).evidence_segment_ids) == 3


def transcript():
    return Transcript(
        video_id="synthetic",
        duration_s=120,
        model="mock",
        model_digest="synthetic",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja="これは合成テストです。")
            for i in range(12)
        ],
    )


def candidate(start="s2", end="s4", evidence=None, score=3):
    return HighlightCandidate(
        title_en="Synthetic test",
        start_segment_id=start,
        end_segment_id=end,
        evidence_segment_ids=evidence or [start],
        category="explanation",
        selection_reason="Synthetic unit-test evidence",
        rubric_score=score,
    )


def narrative_candidate(start="s2", end="s4", **updates):
    values = candidate(start, end).model_dump(mode="json")
    values.update(
        essence_en="The synthetic speaker asks a question and explains its answer.",
        setup_segment_id=start,
        payoff_segment_id=end,
        evidence_segment_ids=list(dict.fromkeys([start, end])),
        completeness_note="The question and its answer are both included.",
    )
    values.update(updates)
    return HighlightCandidate.model_validate(values)


@pytest.mark.parametrize(
    "start,end,evidence",
    [("fiction", "s4", ["s2"]), ("s4", "s2", ["s3"]), ("s2", "s4", ["s0"]), ("s2", "s4", ["s2", "s2"])],
)
def test_fictitious_reversed_or_invalid_evidence_rejected(start, end, evidence):
    with pytest.raises(ValueError):
        validate_candidate(candidate(start, end, evidence), transcript())


def test_whole_segment_padding_and_duration_cap():
    clip = build_clip(
        candidate(), transcript(), HighlightConfig(min_seconds=30, max_seconds=40, padding_segments=1)
    )
    assert clip.start_s == 10 and clip.end_s == 50
    assert clip.segment_ids == ["s1", "s2", "s3", "s4"]
    assert clip.end_s - clip.start_s <= 40
    assert clip.start_segment_id == "s1"


def test_minimum_duration_extended_deterministically():
    clip = build_clip(candidate("s4", "s4"), transcript(), HighlightConfig(padding_segments=0))
    assert clip.end_s - clip.start_s == 30
    assert clip.segment_ids == ["s2", "s3", "s4"]


def test_fresh_response_requires_essence_and_arc_anchors():
    with pytest.raises(ValueError):
        HighlightResponse.model_validate({"candidates": [candidate().model_dump(mode="json")]})
    assert HighlightResponse.model_validate({"candidates": []}).candidates == []
    with pytest.raises(ValueError):
        HighlightResponse.model_validate({"candidates": [narrative_candidate().model_dump(mode="json")] * 3})


@pytest.mark.parametrize(
    "updates",
    [
        {"essence_en": " "},
        {"setup_segment_id": "fiction"},
        {"setup_segment_id": "s1"},
        {"payoff_segment_id": "s5"},
        {"setup_segment_id": "s4", "payoff_segment_id": "s2"},
        {"evidence_segment_ids": ["s3"]},
    ],
)
def test_narrative_requires_ordered_grounded_setup_and_payoff(updates):
    with pytest.raises(ValueError):
        validate_candidate(narrative_candidate(**updates), transcript(), require_narrative=True)


def test_setup_and_payoff_must_be_distinct_segments():
    same = narrative_candidate(
        "s2", "s4", setup_segment_id="s3", payoff_segment_id="s3", evidence_segment_ids=["s3"]
    )
    with pytest.raises(ValueError, match="distinct segments"):
        validate_candidate(same, transcript(), require_narrative=True)
    distinct = narrative_candidate(
        "s2", "s4", setup_segment_id="s2", payoff_segment_id="s3", evidence_segment_ids=["s2", "s3"]
    )
    assert validate_candidate(distinct, transcript(), require_narrative=True) == (2, 4)


def test_narrative_anchor_cannot_reach_outside_current_chunk():
    with pytest.raises(ValueError, match="unavailable"):
        validate_candidate(narrative_candidate(), transcript(), {"s2", "s3"}, require_narrative=True)


def test_narrative_clip_preserves_semantic_interval_without_padding():
    clip = build_clip(narrative_candidate(), transcript(), HighlightConfig(padding_segments=3))
    assert clip.segment_ids == ["s2", "s3", "s4"]
    assert (clip.start_s, clip.end_s) == (20, 50)
    assert (clip.setup_segment_id, clip.payoff_segment_id) == ("s2", "s4")


def test_short_narrative_is_rejected_without_unrelated_extension():
    with pytest.raises(ValueError, match="below minimum.*without unrelated padding"):
        build_clip(narrative_candidate("s3", "s4"), transcript(), HighlightConfig(padding_segments=3))


def test_partial_new_narrative_cannot_silently_use_legacy_padding():
    item = candidate("s4", "s4")
    item.essence_en = "Synthetic incomplete metadata."
    with pytest.raises(ValueError, match="requires essence"):
        build_clip(item, transcript(), HighlightConfig())


def test_timing_enriched_chunks_fit_actual_payload_budget():
    source = transcript()
    budget = 400
    chunks = chunk_highlight_segments(source.segments, budget, HighlightConfig())
    assert len(chunks) > 1
    assert all(estimated_tokens(highlight_payload(chunk, HighlightConfig())) <= budget for chunk in chunks)
    assert {s.segment_id for chunk in chunks for s in chunk} == {s.segment_id for s in source.segments}
    payload = highlight_payload(chunks[0], HighlightConfig())
    assert payload["duration_bounds_s"] == [30, 90]
    assert payload["segments"][0]["elapsed_s"] == 0
    assert payload["segments"][0]["duration_s"] == 10
    assert "start_s" not in payload["segments"][0]
    with pytest.raises(PromptBudgetError, match="exceeds"):
        chunk_highlight_segments(source.segments, 1, HighlightConfig())


def test_indivisible_overlong_interval_rejected():
    with pytest.raises(ValueError, match="needs_review"):
        build_clip(candidate("s0", "s10"), transcript(), HighlightConfig())


def test_no_partial_utterance_to_reach_minimum():
    source = Transcript(
        video_id="synthetic",
        duration_s=100,
        model="mock",
        synthetic=True,
        segments=[
            Segment(segment_id="s0", start_s=0, end_s=10, text_ja="合成。"),
            Segment(segment_id="s1", start_s=10, end_s=100, text_ja="合成。"),
        ],
    )
    clip = build_clip(candidate("s0", "s0"), source, HighlightConfig(min_seconds=30, max_seconds=90))
    assert clip.start_s == 0 and clip.end_s == 10
    assert "needs_review" in clip.review_flags


def test_top_k_nonoverlap_duplicates_and_stable_tie_break():
    config = HighlightConfig(padding_segments=0)
    a = build_clip(candidate("s0", "s2", score=4), transcript(), config)
    b = build_clip(candidate("s1", "s3", score=5), transcript(), config)
    c = build_clip(candidate("s4", "s6", score=4), transcript(), config)
    d = build_clip(candidate("s8", "s10", score=4), transcript(), config)
    chosen = deduplicate_and_select([d, a, c, b, b], 3)
    assert [x.clip_id for x in chosen] == [x.clip_id for x in deduplicate_and_select([b, c, d, a], 3)]
    assert len(chosen) == 3
    assert b in chosen and a not in chosen
    assert all(right.start_s >= left.end_s for left, right in zip(chosen, chosen[1:]))


def test_summary_evidence_must_be_known():
    summary = Summary(
        title_en="Synthetic", points=[{"text_en": "Synthetic test.", "evidence_segment_ids": ["invented"]}]
    )
    with pytest.raises(ValueError, match="unknown evidence"):
        validate_summary(summary, {"s0"})


@pytest.mark.parametrize(
    "points",
    [
        [{"text_en": "Synthetic brief point.", "evidence_segment_ids": ["s0"]}] * 4,
        [{"text_en": "Synthetic " * 26, "evidence_segment_ids": ["s0"]}],
        [{"text_en": "Synthetic brief point.", "evidence_segment_ids": ["s0", "s1", "s2"]}],
    ],
)
def test_summary_output_budget_limits_are_validated(points):
    with pytest.raises(ValueError, match="at most"):
        _validate_brief_summary(Summary(title_en="Synthetic", points=points), {"s0", "s1", "s2"})


class SyntheticLongInputClient:
    def __init__(self, path):
        self.audit_dir = path
        self.calls = []

    @contextmanager
    def stage(self, name):
        yield self

    def structured(self, system, payload, schema, request_id, validator=None):
        self.calls.append((payload, request_id))
        if schema is Summary:
            if "segments" in payload:
                evidence = [payload["segments"][0]["segment_id"]]
            else:
                evidence = list(
                    dict.fromkeys(
                        sid
                        for item in payload["chunk_summaries"]
                        for point in item["points"]
                        for sid in point["evidence_segment_ids"]
                    )
                )[:2]
            data = {
                "title_en": "SYNTHETIC UNIT TEST",
                "points": [{"text_en": "Synthetic summary.", "evidence_segment_ids": evidence}],
            }
        else:
            ids = [s["segment_id"] for s in payload["segments"]]
            data = {
                "candidates": [narrative_candidate(ids[0], ids[min(2, len(ids) - 1)]).model_dump(mode="json")]
            }
        item = schema.model_validate(data)
        validator(item)
        return item


def test_long_summary_chunks_merge_preserving_original_evidence(tmp_path):
    source = Transcript(
        video_id="synthetic-long",
        duration_s=400,
        model="mock",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i}", start_s=i, end_s=i + 1, text_ja="合成の完全な文。" * 10)
            for i in range(400)
        ],
    )
    client = SyntheticLongInputClient(tmp_path)
    result = summarize(source, client, Config())
    assert any("chunk_summaries" in payload for payload, _ in client.calls)
    all_input_ids = {
        s["segment_id"] for payload, _ in client.calls if "segments" in payload for s in payload["segments"]
    }
    assert all_input_ids == {s.segment_id for s in source.segments}
    assert all(set(point.evidence_segment_ids) <= all_input_ids for point in result.points)
    assert all(
        s["text_ja"].endswith("。")
        for payload, _ in client.calls
        if "segments" in payload
        for s in payload["segments"]
    )


def test_long_highlight_chunks_deduplicated_and_capped(tmp_path):
    source = Transcript(
        video_id="synthetic-long",
        duration_s=4000,
        model="mock",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja="合成の完全な文。" * 10)
            for i in range(400)
        ],
    )
    client = SyntheticLongInputClient(tmp_path)
    result = select_highlights(source, client, Config())
    assert len(client.calls) > 1
    assert len(result) == 3
    assert all(30 <= c.end_s - c.start_s <= 90 for c in result)
    assert all(b.start_s >= a.end_s for a, b in zip(result, result[1:]))


def test_short_narrative_retained_in_audit_instead_of_selected(tmp_path):
    class ShortClient(SyntheticLongInputClient):
        def structured(self, system, payload, schema, request_id, validator=None):
            self.calls.append((payload, request_id))
            if schema is HighlightRepairResponse:
                response = schema.model_validate({"candidates": []})
                validator(response)
                return response
            # Two distinct 10 s utterances: a complete but too short (20 s) arc.
            first, second = (s["segment_id"] for s in payload["segments"][:2])
            response = schema.model_validate(
                {"candidates": [narrative_candidate(first, second).model_dump(mode="json")]}
            )
            validator(response)
            return response

    assert select_highlights(transcript(), ShortClient(tmp_path), Config()) == []
    plan = json.loads(next(tmp_path.glob("highlights-plan-*.json")).read_text(encoding="utf-8"))
    assert plan["selection_policy"] == "complete_arc_v6"
    assert plan["selected_clip_ids"] == []
    assert plan["candidates_before_selection"] == []
    assert plan["rejected_candidates"]
    assert all("without unrelated padding" in item["reason"] for item in plan["rejected_candidates"])


class SyntheticRepairClient(SyntheticLongInputClient):
    def __init__(self, path, initial, repair):
        super().__init__(path)
        self.initial = initial
        self.repair = repair

    def structured(self, system, payload, schema, request_id, validator=None):
        self.calls.append((payload, request_id))
        candidates = self.repair if schema is HighlightRepairResponse else self.initial
        response = schema.model_validate(
            {"candidates": [item.model_dump(mode="json") for item in candidates]}
        )
        try:
            validator(response)
        except ValueError as exc:
            raise LLMError(f"Synthetic validation failure: {exc}") from exc
        return response


def story_transcript():
    return Transcript(
        video_id="synthetic-story",
        duration_s=60,
        model="synthetic",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja=text)
            for i, text in enumerate(
                [
                    "買ったマグカップの話をするね。",
                    "届いたら取っ手が折れていたの。",
                    "どうしようと思ってお店に連絡した。",
                    "写真を送ったら交換してくれた。",
                    "新しいのが届いてちゃんと使えてる。",
                    "次は歌を歌います。",
                ]
            )
        ],
    )


def load_plan(path):
    return json.loads(next(path.glob("highlights-plan-*.json")).read_text(encoding="utf-8"))


def test_short_story_repair_includes_related_setup_and_closing_not_next_topic(tmp_path):
    source = story_transcript()
    original = stable_hash(source)
    hint = narrative_candidate("s1", "s2", rubric_score=5)
    repaired = narrative_candidate(
        "s0", "s4", essence_en="A damaged mug is replaced after the speaker contacts the store."
    )
    client = SyntheticRepairClient(tmp_path, [hint], [repaired])
    result = select_highlights(source, client, Config())
    assert len(result) == 1
    assert result[0].segment_ids == ["s0", "s1", "s2", "s3", "s4"]
    assert stable_hash(source) == original
    assert len(client.calls) == 2
    repair_data = client.calls[-1][0]
    assert repair_data["unverified_short_hint"]["start_segment_id"] == "s1"
    assert [item["text_ja"] for item in repair_data["segments"]] == [item.text_ja for item in source.segments]
    plan = load_plan(tmp_path)
    assert plan["repair_attempts"][0]["status"] == "completed"
    assert plan["repair_attempts"][0]["candidates"][0]["end_segment_id"] == "s4"
    assert plan["rejected_candidates"][0]["candidate"]["end_segment_id"] == "s2"


def test_one_repair_per_chunk_uses_highest_score_then_earliest_fragment(tmp_path):
    low = narrative_candidate("s3", "s4", rubric_score=2)
    high = narrative_candidate("s1", "s2", rubric_score=5)
    client = SyntheticRepairClient(tmp_path, [low, high], [])
    assert select_highlights(story_transcript(), client, Config()) == []
    assert len(client.calls) == 2
    assert client.calls[-1][0]["unverified_short_hint"]["start_segment_id"] == "s1"
    assert load_plan(tmp_path)["repair_attempts"][0]["status"] == "refused_no_complete_story"

    second_path = tmp_path / "tied"
    second_path.mkdir()
    tied = SyntheticRepairClient(second_path, [low.model_copy(update={"rubric_score": 5}), high], [])
    select_highlights(story_transcript(), tied, Config())
    assert tied.calls[-1][0]["unverified_short_hint"]["start_segment_id"] == "s1"


@pytest.mark.parametrize("flagged_count,selected_count", [(2, 1), (3, 0)])
def test_majority_no_speech_gate_preserves_raw_asr_and_excludes_unreliable_dialogue(
    tmp_path, flagged_count, selected_count
):
    source = story_transcript()
    for segment in source.segments[:flagged_count]:
        segment.review_flags.append("high_no_speech_indicator")
    original = stable_hash(source)
    client = SyntheticRepairClient(tmp_path, [narrative_candidate("s0", "s3")], [])
    result = select_highlights(source, client, Config())
    assert len(result) == selected_count
    assert stable_hash(source) == original
    plan = load_plan(tmp_path)
    assert plan["dialogue_gate_results"][0]["flagged_count"] == flagged_count
    assert "uncalibrated" in plan["dialogue_gate_results"][0]["note"]
    if selected_count == 0:
        rejected = plan["rejected_candidates"][0]
        assert rejected["status"] == "needs_review"
        assert "unreliable_dialogue_candidate" in rejected["clip"]["review_flags"]
    assert plan["repair_attempts"] == []


@pytest.mark.parametrize(
    "repair",
    [narrative_candidate("s1", "s2"), narrative_candidate("s1", "s1"), narrative_candidate("s3", "s5")],
)
def test_invalid_repair_duration_or_detached_story_is_audited_without_fallback(tmp_path, repair):
    client = SyntheticRepairClient(tmp_path, [narrative_candidate("s1", "s2")], [repair])
    assert select_highlights(story_transcript(), client, Config()) == []
    assert len(client.calls) == 2
    attempt = load_plan(tmp_path)["repair_attempts"][0]
    assert attempt["status"] == "failed"
    assert "Synthetic validation failure" in attempt["error"]


def test_repair_budget_exhaustion_keeps_full_source_and_skips_request(tmp_path, monkeypatch):
    import vtubeclip.highlights as highlights

    original_budget = highlights.payload_budget
    monkeypatch.setattr(
        highlights,
        "payload_budget",
        lambda config, system, schema: (
            1 if schema is HighlightRepairResponse else original_budget(config, system, schema)
        ),
    )
    client = SyntheticRepairClient(tmp_path, [narrative_candidate("s1", "s2")], [])
    assert select_highlights(story_transcript(), client, Config()) == []
    assert len(client.calls) == 1
    assert load_plan(tmp_path)["repair_attempts"][0]["status"] == "skipped_context_budget"


@pytest.mark.parametrize(
    "phrases",
    [
        ["Speaker discusses PC specs and gaming"] * 3,
        [
            "Speaker discusses a broad topic.",
            " speaker discusses a BROAD topic ",
            "Ｓｐｅａｋｅｒ discusses a broad topic!",
        ],
    ],
)
def test_three_repeated_topic_labels_rejected_before_response_acceptance(tmp_path, phrases):
    item = narrative_candidate(
        "s0",
        "s4",
        essence_en=phrases[0],
        selection_reason=phrases[1],
        completeness_note=phrases[2],
    )
    client = SyntheticRepairClient(tmp_path, [item], [])
    with pytest.raises(LLMError, match="all repeat one label"):
        select_highlights(story_transcript(), client, Config(research=True))
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "field,limit",
    [("title_en", 16), ("selection_reason", 40), ("essence_en", 40), ("completeness_note", 30)],
)
def test_narrative_word_caps_accept_concise_detail_and_reject_unbounded_output(tmp_path, field, limit):
    accepted = narrative_candidate("s0", "s4", **{field: " ".join(["Synthetic"] * limit)})
    client = SyntheticRepairClient(tmp_path, [accepted], [])
    assert len(select_highlights(story_transcript(), client, Config(research=True))) == 1
    too_long_path = tmp_path / "too-long"
    too_long_path.mkdir()
    rejected = accepted.model_copy(update={field: " ".join(["Synthetic"] * (limit + 1))})
    with pytest.raises(LLMError, match="highlight title <=16 words"):
        select_highlights(
            story_transcript(), SyntheticRepairClient(too_long_path, [rejected], []), Config(research=True)
        )


class SyntheticChunkFailureClient(SyntheticLongInputClient):
    def __init__(self, path, failed_indices):
        super().__init__(path)
        self.failed_indices = set(failed_indices)

    def structured(self, system, payload, schema, request_id, validator=None):
        self.calls.append((payload, request_id))
        chunk_index = int(request_id.rsplit("-", 1)[-1])
        if chunk_index in self.failed_indices:
            raise LLMError(f"Synthetic chunk {chunk_index} exhausted its actual request attempts")
        ids = [item["segment_id"] for item in payload["segments"]]
        response = schema.model_validate(
            {"candidates": [narrative_candidate(ids[0], ids[-1]).model_dump(mode="json")]}
        )
        validator(response)
        return response


def three_synthetic_chunks(monkeypatch):
    import vtubeclip.highlights as highlights

    monkeypatch.setattr(
        highlights,
        "chunk_highlight_segments",
        lambda segments, budget, config, overlap: [segments[:4], segments[4:8], segments[8:]],
    )


def test_app_chunk_failure_keeps_only_validated_other_chunks_and_marks_partial(tmp_path, monkeypatch):
    three_synthetic_chunks(monkeypatch)
    source = transcript()
    original = stable_hash(source)
    client = SyntheticChunkFailureClient(tmp_path, {1})
    clips = select_highlights(source, client, Config())
    assert len(clips) == 2
    assert [clip.segment_ids for clip in clips] == [["s0", "s1", "s2", "s3"], ["s8", "s9", "s10", "s11"]]
    assert all(clip.selection_mode == "llm_partial" for clip in clips)
    assert stable_hash(source) == original
    assert len(client.calls) == 3
    plan = load_plan(tmp_path)
    assert plan["status"] == "completed_partial"
    assert plan["failed_chunks"][0]["chunk_index"] == 1
    assert plan["failed_chunks"][0]["phase"] == "initial"
    assert "exhausted" in plan["failed_chunks"][0]["error"]
    assert plan["selected_clip_ids"] == [clip.clip_id for clip in clips]
    assert all(clip["selection_mode"] == "llm_partial" for clip in plan["selected_clips"])


def test_research_chunk_failure_raises_and_audits_without_returning_partial_selection(tmp_path, monkeypatch):
    three_synthetic_chunks(monkeypatch)
    client = SyntheticChunkFailureClient(tmp_path, {1})
    with pytest.raises(LLMError, match="Synthetic chunk 1"):
        select_highlights(transcript(), client, Config(research=True))
    assert len(client.calls) == 2
    plan = load_plan(tmp_path)
    assert plan["status"] == "failed"
    assert len(plan["failed_chunks"]) == 1
    assert "selected_clip_ids" not in plan


def test_all_app_chunks_failed_return_no_fabricated_story(tmp_path, monkeypatch):
    three_synthetic_chunks(monkeypatch)
    client = SyntheticChunkFailureClient(tmp_path, {0, 1, 2})
    assert select_highlights(transcript(), client, Config()) == []
    plan = load_plan(tmp_path)
    assert plan["status"] == "no_complete_story"
    assert len(plan["failed_chunks"]) == 3
    assert plan["selected_clips"] == []
    assert plan["candidates_before_selection"] == []


def test_research_repair_failure_also_raises_with_failed_chunk_audit(tmp_path):
    client = SyntheticRepairClient(
        tmp_path, [narrative_candidate("s1", "s2")], [narrative_candidate("s1", "s2")]
    )
    with pytest.raises(LLMError):
        select_highlights(story_transcript(), client, Config(research=True))
    plan = load_plan(tmp_path)
    assert plan["status"] == "failed"
    assert plan["repair_attempts"][0]["status"] == "failed"
    assert plan["failed_chunks"][0]["phase"] == "repair"


def test_prompts_state_distinct_setup_and_payoff():
    from vtubeclip.llm import read_prompt

    assert "precede a different" in read_prompt("highlights")
    assert "precedes a different payoff" in read_prompt("highlights_repair")

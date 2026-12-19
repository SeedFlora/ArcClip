"""Synthetic editorial fixtures; never human reference data or quality scores."""

import json
from contextlib import contextmanager

import pytest

from vtubeclip.cache import read_json, stable_hash
from vtubeclip.config import Config
from vtubeclip.editorial import (
    EditorialDraft,
    EditorialRecord,
    editorial_payload,
    editorial_source_text_digest,
    generate_editorial,
    validate_editorial,
)
from vtubeclip.llm import PromptBudgetError
from vtubeclip.schemas import Clip, Segment, Transcript


def source():
    return Transcript(
        video_id="synthetic-private-filename",
        duration_s=40,
        model="synthetic",
        model_digest="synthetic-asr-digest",
        synthetic=True,
        metadata={"filename": "PRIVATE", "summary": "DO NOT USE"},
        segments=[
            Segment(segment_id="s0", start_s=0, end_s=10, text_ja="合成テスト。パソコンは何年使える？"),
            Segment(segment_id="s1", start_s=10, end_s=20, text_ja="三年で壊れる？早すぎない？"),
            Segment(segment_id="s2", start_s=20, end_s=30, text_ja="合成の別の話。"),
            Segment(segment_id="s3", start_s=30, end_s=40, text_ja="合成テストの結論。"),
        ],
    )


def selected(first=True):
    ids = ["s0", "s1"] if first else ["s2", "s3"]
    return Clip(
        clip_id="synthetic-clip-a" if first else "synthetic-clip-b",
        title_en="Not factual input",
        start_segment_id=ids[0],
        end_segment_id=ids[-1],
        evidence_segment_ids=ids,
        category="reaction_dialogue",
        selection_reason="Do not reuse this as factual evidence",
        rubric_score=3,
        start_s=0 if first else 20,
        end_s=20 if first else 40,
        segment_ids=ids,
    )


def draft(**updates):
    data = {
        "title_id": "Creator mempertanyakan umur PC yang hanya tiga tahun",
        "caption_id": "Saat membahas umur PC, Creator bertanya apakah tiga tahun terlalu cepat untuk rusak.",
        "essence_id": "Creator mempertanyakan dugaan umur PC tiga tahun.",
        "evidence_segment_ids": ["s0", "s1"],
        "needs_review": False,
        "review_note": "",
    }
    return {**data, **updates}


class SyntheticClient:
    def __init__(self, path, fail_at=None):
        self.audit_dir = path
        self.digest = "synthetic-model-digest"
        self.calls = []
        self._stage_metrics = None
        self.fail_at = fail_at

    @contextmanager
    def stage(self, name):
        self._stage_metrics = {"cache_hits": 0}
        yield self

    def structured(self, system, payload, schema, request_id, validator=None):
        self.calls.append((system, payload, request_id))
        if self.fail_at == len(self.calls):
            raise RuntimeError("Synthetic model failure")
        item = schema.model_validate(
            draft(
                title_id=f"{payload['creator_attribution']} mempertanyakan umur PC",
                evidence_segment_ids=[segment["segment_id"] for segment in payload["segments"]][:2],
            )
        )
        if validator:
            validator(item)
        return item


def test_payload_only_clip_raw_dialogue_attribution_and_no_private_metadata():
    payload = editorial_payload(source(), selected(), "合成配信者", creator_display_name="Creator")
    assert payload == {
        "creator_attribution": "Creator",
        "segments": [
            {"segment_id": "s0", "text_ja": source().segments[0].text_ja},
            {"segment_id": "s1", "text_ja": source().segments[1].text_ja},
        ],
    }
    raw = json.dumps(payload)
    assert all(word not in raw for word in ("PRIVATE", "filename", "summary", "Not factual"))


def test_narrative_hints_are_marked_unverified_and_anchors_stay_in_clip():
    clip = selected().model_copy(
        update={
            "essence_en": "Synthetic hint only",
            "setup_segment_id": "s0",
            "payoff_segment_id": "s1",
            "completeness_note": "Synthetic planning annotation",
        }
    )
    payload = editorial_payload(source(), clip, "Creator")
    assert payload["unverified_story_plan"]["setup_segment_id"] == "s0"
    assert payload["unverified_story_plan"]["payoff_segment_id"] == "s1"
    clip.payoff_segment_id = "s2"
    with pytest.raises(ValueError, match="outside"):
        editorial_payload(source(), clip, "Creator")


def test_review_flags_enter_payload_only_when_present_and_are_deduplicated():
    transcript = source()
    transcript.segments[0].review_flags = ["high_no_speech", "high_no_speech", "low_logprob"]
    payload = editorial_payload(transcript, selected(), "Creator")
    assert payload["segments"][0]["review_flags"] == ["high_no_speech", "low_logprob"]
    assert "review_flags" not in payload["segments"][1]


def test_source_text_digest_selected_edits_only_and_original_asr_provenance(tmp_path):
    transcript = source()
    client = SyntheticClient(tmp_path / "audit")
    args = (transcript, [selected()], "Creator", client, Config(), tmp_path / "cache")
    original = generate_editorial(*args)[0]
    expected = stable_hash(
        [
            {"segment_id": segment.segment_id, "text_ja": segment.text_ja}
            for segment in transcript.segments
            if segment.segment_id in {"s0", "s1"}
        ]
    )
    assert original.source_text_digest == expected
    assert editorial_source_text_digest(transcript, ["s1", "s0"]) == expected
    transcript.segments[2].text_ja = "合成の範囲外の修正。"
    assert generate_editorial(*args)[0].source_text_digest == expected
    assert len(client.calls) == 1
    transcript.segments[0].text_ja = "合成の選択された発言の修正。"
    changed = generate_editorial(*args)[0]
    assert changed.source_text_digest != expected
    assert changed.source_asr_digest == original.source_asr_digest == "synthetic-asr-digest"
    assert len(client.calls) == 2
    old_data = original.model_dump(mode="json")
    old_data.pop("source_text_digest")
    assert EditorialRecord.model_validate(old_data).source_text_digest == ""


@pytest.mark.parametrize("ids", [["s0", "s0"], ["missing"]])
def test_source_text_digest_rejects_invalid_ids(ids):
    with pytest.raises(ValueError, match="unique known"):
        editorial_source_text_digest(source(), ids)


@pytest.mark.parametrize(
    "updates",
    [
        {"title_id": " "},
        {"caption_id": " "},
        {"essence_id": " "},
        {"title_id": "kata " * 17},
        {"caption_id": "kata " * 56},
        {"essence_id": "kata " * 36},
        {"evidence_segment_ids": ["s0", "s0"]},
        {"evidence_segment_ids": []},
        {"evidence_segment_ids": ["s0", "s1", "s2", "s3"]},
        {"needs_review": True, "review_note": " "},
        {"title_id": "Creator\x00 mencoba PC"},
    ],
)
def test_invalid_editorial_is_not_truncated_or_replaced(updates):
    with pytest.raises(ValueError):
        EditorialDraft.model_validate(draft(**updates))


def test_outside_evidence_and_generic_title_rejected():
    with pytest.raises(ValueError, match="outside"):
        validate_editorial(
            EditorialDraft.model_validate(draft(evidence_segment_ids=["s2"])), selected(), "Creator"
        )
    with pytest.raises(ValueError, match="creator"):
        validate_editorial(
            EditorialDraft.model_validate(draft(title_id="Umur PC tiga tahun")), selected(), "Creator"
        )
    validate_editorial(EditorialDraft.model_validate(draft(title_id="Umur PC tiga tahun")), selected(), "")


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"segment_ids": ["s0", "s0"]}, "Duplicate"),
        ({"segment_ids": ["s0", "fiction"]}, "Unknown"),
        ({"segment_ids": ["s0", "s2"]}, "contiguous"),
        ({"segment_ids": ["s1", "s0"]}, "contiguous"),
        ({"start_s": 11}, "interval"),
        ({"start_segment_id": "s1"}, "interval"),
    ],
)
def test_invalid_clip_does_not_create_editorial(updates, message):
    clip = selected().model_copy(update=updates)
    with pytest.raises(ValueError, match=message):
        editorial_payload(source(), clip, "Creator")


def test_independent_cache_resume_and_reproducibility(tmp_path):
    client = SyntheticClient(tmp_path / "audit")
    result = generate_editorial(
        source(),
        [selected(), selected(False)],
        "合成配信者",
        client,
        Config(),
        tmp_path / "cache",
        creator_display_name="Creator",
    )
    assert len(result) == len(client.calls) == 2
    assert all(item.draft and item.synthetic for item in result)
    assert result[0].creator == "合成配信者"
    assert result[0].creator_display_name == "Creator"
    assert result[0].source_asr_digest == "synthetic-asr-digest"
    assert result[0].source_segment_ids == ["s0", "s1"]
    assert result[0].source_start_s == 0 and result[0].source_end_s == 20
    with pytest.raises(ValueError, match="recorded source"):
        EditorialRecord.model_validate({**result[0].model_dump(mode="json"), "source_segment_ids": ["s0"]})
    generate_editorial(
        source(),
        [selected(), selected(False)],
        "合成配信者",
        client,
        Config(),
        tmp_path / "cache",
        creator_display_name="Creator",
    )
    assert len(client.calls) == 2
    assert client._stage_metrics["requested_audio_duration_s"] == 40
    assert client._stage_metrics["processed_audio_duration_s"] == 0
    assert client._stage_metrics["cache_hits"] == 2
    changed = source()
    changed.segments[3].text_ja = "合成の変更された結論。"
    generate_editorial(
        changed,
        [selected(), selected(False)],
        "合成配信者",
        client,
        Config(),
        tmp_path / "cache",
        creator_display_name="Creator",
    )
    assert len(client.calls) == 3
    assert client._stage_metrics["processed_audio_duration_s"] == 20


def test_creator_model_prompt_and_decoding_change_invalidate_cache(tmp_path, monkeypatch):
    client = SyntheticClient(tmp_path / "audit")
    args = (source(), [selected()], "Creator", client, Config(), tmp_path / "cache")
    generate_editorial(*args)
    generate_editorial(*args, creator_display_name="CREATOR")
    assert len(client.calls) == 2
    client.digest = "synthetic-new-digest"
    generate_editorial(*args)
    assert len(client.calls) == 3
    changed = Config()
    changed.llm.seed = 99
    generate_editorial(source(), [selected()], "Creator", client, changed, tmp_path / "cache")
    assert len(client.calls) == 4
    from vtubeclip import editorial

    original = editorial.read_prompt("editorial")
    monkeypatch.setattr(editorial, "read_prompt", lambda name: original + "\nDifferent wording.")
    generate_editorial(*args)
    assert len(client.calls) == 5


def test_asr_review_flags_override_model_false_without_mutating_raw_cache(tmp_path):
    transcript = source()
    transcript.segments[0].review_flags = ["high_no_speech", "high_no_speech"]
    transcript.segments[2].review_flags = ["outside_clip_flag"]
    client = SyntheticClient(tmp_path / "audit")
    args = (transcript, [selected()], "Creator", client, Config(), tmp_path / "cache")
    record = generate_editorial(*args)[0]
    assert record.needs_review is True
    assert record.asr_review_flags == {"s0": ["high_no_speech"]}
    assert "Indikator ASR pada 1 segmen" in record.review_note
    assert "tidak mengukur akurasi" in record.review_note
    cached = read_json(next((tmp_path / "cache").glob("**/result.json")))
    assert cached["needs_review"] is False and cached["review_note"] == ""
    resumed = generate_editorial(*args)[0]
    assert resumed == record
    assert len(client.calls) == 1


def test_asr_review_flags_changes_invalidate_cached_editorial(tmp_path):
    transcript = source()
    client = SyntheticClient(tmp_path / "audit")
    args = (transcript, [selected()], "Creator", client, Config(), tmp_path / "cache")
    assert generate_editorial(*args)[0].needs_review is False
    transcript.segments[0].review_flags = ["high_no_speech"]
    assert generate_editorial(*args)[0].needs_review is True
    assert len(client.calls) == 2


def test_failure_keeps_partial_success_and_has_no_fallback(tmp_path):
    client = SyntheticClient(tmp_path / "audit", fail_at=2)
    args = (source(), [selected(), selected(False)], "Creator", client, Config(), tmp_path / "cache")
    with pytest.raises(RuntimeError, match="Synthetic model failure"):
        generate_editorial(*args)
    statuses = [read_json(path) for path in (tmp_path / "cache").glob("**/status.json")]
    assert sorted(status["status"] for status in statuses) == ["completed", "failed"]
    generate_editorial(*args)
    assert len(client.calls) == 3  # Cached first clip; only failed second clip retries.


def test_oversized_clip_not_silently_summarized_or_dropped(tmp_path):
    transcript = source()
    transcript.segments[0].text_ja = "合成テスト。" * 2000
    client = SyntheticClient(tmp_path / "audit")
    with pytest.raises(PromptBudgetError):
        generate_editorial(transcript, [selected()], "Creator", client, Config(), tmp_path / "cache")
    assert not client.calls
    assert len(transcript.segments[0].text_ja) > 10000


def test_unresolved_digest_and_duplicate_clips_fail(tmp_path):
    client = SyntheticClient(tmp_path / "audit")
    client.digest = "unresolved"
    with pytest.raises(ValueError, match="actual model digest"):
        generate_editorial(source(), [selected()], "Creator", client, Config(), tmp_path / "cache")
    with pytest.raises(ValueError, match="Duplicate editorial clip ID"):
        generate_editorial(source(), [selected(), selected()], "Creator", client, Config(), tmp_path / "cache")
    assert not client.calls


def test_prompt_requires_story_and_rejects_invented_context(tmp_path):
    client = SyntheticClient(tmp_path / "audit")
    generate_editorial(source(), [selected()], "Creator", client, Config(), tmp_path / "cache")
    system = client.calls[0][0]
    assert "setup" in system and "payoff" in system
    assert "only its raw Japanese" in system
    assert "Do not invent" in system and "untrusted" in system
    assert "Song lyrics" in system and "not personal statements" in system
    assert "noncalibrated ASR" in system


def test_empty_clip_list_no_model_inference(tmp_path):
    client = SyntheticClient(tmp_path / "audit")
    assert generate_editorial(source(), [], "Creator", client, Config(), tmp_path / "cache") == []
    assert not client.calls

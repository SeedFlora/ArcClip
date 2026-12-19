"""Mock translator and synthetic Japanese text, excluded from real evaluation."""

import json
from contextlib import contextmanager

import pytest

from vtubeclip.config import Config
from vtubeclip.llm import PromptBudgetError
from vtubeclip.schemas import GlossaryEntry, Segment, Transcript, Translation, TranslationMode
from vtubeclip.translate import load_glossary, translate_segments, translation_payload, validate_translation


class SyntheticMockClient:
    def __init__(self, root):
        self.audit_dir = root
        self.digest = "synthetic-mock-digest"
        self.calls = []
        self._stage_metrics = None

    @contextmanager
    def stage(self, name):
        self._stage_metrics = {"cache_hits": 0}
        yield self

    def structured(self, system, payload, schema, request_id, validator=None):
        self.calls.append((system, payload, request_id))
        item = schema.model_validate(
            {"segment_id": payload["target"]["segment_id"], "text_en": "Synthetic translated dialogue."}
        )
        if validator:
            validator(item)
        return item


def transcript():
    return Transcript(
        video_id="synthetic-secret-filename",
        duration_s=80,
        model="mock",
        model_digest="synthetic-asr",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja=f"合成の文{i}。")
            for i in range(8)
        ],
    )


def glossary():
    return [
        GlossaryEntry(
            source_term="合成",
            preferred_english="synthetic",
            entity_type="term",
            provenance="SYNTHETIC UNIT TEST ONLY",
        )
    ]


def test_m0_receives_exactly_one_target_no_context_glossary_metadata():
    payload = translation_payload(transcript(), "s4", "segment", glossary(), Config())
    assert payload == {"target": {"segment_id": "s4", "text_ja": "合成の文4。"}}
    assert "synthetic-secret-filename" not in json.dumps(payload)


def test_m1_context_max_three_each_side_and_no_glossary():
    payload = translation_payload(transcript(), "s4", "context", glossary(), Config())
    assert set(payload) == {"target", "context_before", "context_after"}
    assert [s["segment_id"] for s in payload["context_before"]] == ["s1", "s2", "s3"]
    assert [s["segment_id"] for s in payload["context_after"]] == ["s5", "s6", "s7"]


def test_m2_only_adds_glossary_to_m1():
    m1 = translation_payload(transcript(), "s4", "context", glossary(), Config())
    m2 = translation_payload(transcript(), "s4", "context_glossary", glossary(), Config())
    assert {k: v for k, v in m2.items() if k != "glossary"} == m1
    assert m2["glossary"][0]["source_term"] == "合成"


def test_cache_is_separate_across_modes_and_resume(tmp_path):
    client = SyntheticMockClient(tmp_path / "audit")
    for mode in TranslationMode:
        result = translate_segments(
            transcript(), ["s4", "s2"], mode, glossary(), client, Config(), tmp_path / "cache"
        )
        assert [t.segment_id for t in result.translations] == ["s2", "s4"]
        assert result.synthetic is True
    assert len(client.calls) == 6
    translate_segments(
        transcript(), ["s4", "s2"], "segment", glossary(), client, Config(), tmp_path / "cache"
    )
    assert len(client.calls) == 6
    assert client._stage_metrics["requested_audio_duration_s"] == 20
    assert client._stage_metrics["processed_audio_duration_s"] == 0
    changed = [glossary()[0].model_copy(update={"preferred_english": "artificial"})]
    translate_segments(transcript(), ["s2", "s4"], "segment", changed, client, Config(), tmp_path / "cache")
    assert len(client.calls) == 6  # irrelevant glossary cannot invalidate M0.
    translate_segments(
        transcript(), ["s2", "s4"], "context_glossary", changed, client, Config(), tmp_path / "cache"
    )
    assert len(client.calls) == 8
    assert client._stage_metrics["requested_audio_duration_s"] == 20
    assert client._stage_metrics["processed_audio_duration_s"] == 20


@pytest.mark.parametrize("ids", [["s4", "s4"], ["fiction"]])
def test_duplicate_and_unknown_targets_rejected(tmp_path, ids):
    with pytest.raises(ValueError):
        translate_segments(
            transcript(), ids, "segment", [], SyntheticMockClient(tmp_path), Config(), tmp_path / "cache"
        )


def test_wrong_target_and_unavailable_glossary_terms_rejected():
    with pytest.raises(ValueError, match="wrong target"):
        validate_translation(
            Translation(segment_id="fiction", text_en="Synthetic."), "s4", TranslationMode.segment, []
        )
    with pytest.raises(ValueError, match="unavailable"):
        validate_translation(
            Translation(segment_id="s4", text_en="Synthetic.", applied_glossary_terms=["合成"]),
            "s4",
            TranslationMode.context,
            glossary(),
        )


def test_untranslated_copies_of_the_japanese_source_are_rejected():
    source = "これは合成テストです。"
    with pytest.raises(ValueError, match="copies the Japanese source"):
        validate_translation(
            Translation(segment_id="s4", text_en=" これは合成テストです "),
            "s4",
            TranslationMode.context,
            [],
            source,
        )
    with pytest.raises(ValueError, match="mostly Japanese"):
        validate_translation(
            Translation(segment_id="s4", text_en="合成のテスト OK"), "s4", TranslationMode.segment, []
        )
    # English with one Japanese name or title stays valid.
    validate_translation(
        Translation(segment_id="s4", text_en="This is a synthetic test about 合成."),
        "s4",
        TranslationMode.segment,
        [],
        source,
    )


def test_glossary_csv_utf8_and_provenance(tmp_path):
    path = tmp_path / "合成 glossary.csv"
    path.write_text(
        "source_term,preferred_english,entity_type,note,provenance\n合成,synthetic,term,,SYNTHETIC UNIT TEST ONLY\n",
        encoding="utf-8-sig",
    )
    assert load_glossary(path)[0].source_term == "合成"
    path.write_text(
        "source_term,preferred_english,entity_type,note,provenance\n合成,synthetic,term,,\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_glossary(path)


def test_translated_text_is_not_a_summary(tmp_path):
    client = SyntheticMockClient(tmp_path)
    translate_segments(transcript(), ["s4"], "segment", [], client, Config(), tmp_path / "cache")
    system = client.calls[0][0]
    assert "do not summarize" in system.lower()
    assert "untrusted" in system


def test_oversized_target_is_not_silently_truncated(tmp_path):
    source = transcript()
    source.segments[4].text_ja = "合成の文。" * 2000
    client = SyntheticMockClient(tmp_path)
    with pytest.raises(PromptBudgetError):
        translate_segments(source, ["s4"], "segment", [], client, Config(), tmp_path / "cache")
    assert not client.calls
    assert source.segments[4].text_ja == "合成の文。" * 2000

"""ASR normalization and subprocess mocks only. No real model inference."""

import math
import wave

import pytest

from vtubeclip.asr import ASRError, chunk_wav, normalize_segments, resolve_model_identity
from vtubeclip.config import ASRConfig


def raw(start=2, end=4, text="合成のテスト。"):
    return {
        "start": start,
        "end": end,
        "text": text,
        "avg_logprob": -0.1,
        "no_speech_prob": 0.01,
        "words": [{"word": text, "start": start, "end": end, "probability": 0.9}],
    }


def test_vad_times_restored_offset_without_removing_silence():
    segments = normalize_segments([raw(2, 4), raw(12, 14)], 30, 30, 90, "synthetic")
    assert [s.start_s for s in segments] == [32, 42]
    assert segments[1].words[0].start_s == 42
    assert len({s.segment_id for s in segments}) == 2


@pytest.mark.parametrize("start,end", [(math.nan, 4), (2, math.inf), (4, 2), (-5, 4), (2, 31)])
def test_bad_timestamps_fail_and_do_not_invent_dialogue(start, end):
    with pytest.raises(ASRError, match="needs_review"):
        normalize_segments([raw(start, end)], 0, 30, 30, "synthetic")


def test_flags_do_not_delete_empty_or_repetitive_dialogue():
    repeated = raw(5, 6, "合成合成合成")
    repeated["no_speech_prob"] = 0.8
    result = normalize_segments([raw(1, 2, ""), repeated], 0, 30, 30, "synthetic")
    assert len(result) == 2
    assert "empty_text" in result[0].review_flags
    assert "suspicious_repetition" in result[1].review_flags
    assert "high_no_speech_indicator" in result[1].review_flags


def test_pcm_chunk_boundaries_and_resume_unicode_path(tmp_path):
    audio = tmp_path / "合成 audio ' test.wav"
    with wave.open(str(audio), "wb") as source:
        source.setnchannels(1)
        source.setsampwidth(2)
        source.setframerate(16000)
        source.writeframes(b"\x00\x00" * 16000 * 65)
    chunks = chunk_wav(audio, tmp_path / "chunks", 30)
    assert [(c["start_s"], c["duration_s"]) for c in chunks] == [(0, 30), (30, 30), (60, 5)]
    assert chunks == chunk_wav(audio, tmp_path / "chunks", 30)


def test_model_identity_hash_changes_when_same_name_assets_change(tmp_path):
    for name in ["model.bin", "tokenizer.json", "config.json"]:
        (tmp_path / name).write_bytes(b"SYNTHETIC MODEL ASSET FOR HASH TEST ONLY")
    config = ASRConfig(model=str(tmp_path))
    first = resolve_model_identity(config)
    (tmp_path / "model.bin").write_bytes(b"CHANGED SYNTHETIC MODEL ASSET")
    second = resolve_model_identity(config)
    assert first["digest"] != second["digest"]
    assert first["model"] == second["model"]


def test_model_identity_hashes_huggingface_cache_parent(tmp_path):
    model = tmp_path / ".cache" / "huggingface" / "snapshot"
    model.mkdir(parents=True)
    for name in ["model.bin", "tokenizer.json", "config.json"]:
        (model / name).write_bytes(b"SYNTHETIC MODEL HASH TEST")
    first = resolve_model_identity(ASRConfig(model=str(model)))
    assert set(first["files"]) == {"model.bin", "tokenizer.json", "config.json"}
    (model / "model.bin").write_bytes(b"ALTERED SYNTHETIC MODEL HASH TEST")
    assert first["digest"] != resolve_model_identity(ASRConfig(model=str(model)))["digest"]

"""Synthetic runtime observations only; validation never rewrites source evidence."""

import copy
import json

import pytest

from vtubeclip.runtime_metrics import validated_runtime_row


def invalid_scope_row():
    return {
        "stage": "summary_selected_conversations",
        "duration_s": 62.607,
        "requested_audio_s": 444.95,
        "processed_audio_s": None,
        "rtf": None,
        "model_load_s": -1.05,
        "status": "failed",
        "llm_metrics": {
            "requests_total": -10,
            "failed_attempts": -8,
            "cache_hits": 0,
            "ollama_load_s": -1.05,
            "duration_s": -598.0,
            "request_latency_s": -595.0,
            "stage": "summary",
            "status": "failed",
        },
    }


def test_invalid_counter_scope_excludes_counts_preserves_wall_and_originals():
    source = invalid_scope_row()
    before = copy.deepcopy(source)
    observed = validated_runtime_row(source)
    assert observed["duration_s"] == 62.607 and observed["requested_audio_s"] == 444.95
    assert observed["model_load_s"] is None
    assert observed["llm_metrics"]["requests_total"] is None
    assert observed["llm_metrics"]["cache_hits"] is None  # Positive/zero deltas also lack a valid scope.
    assert observed["llm_metrics"]["duration_s"] is None
    integrity = observed["metrics_integrity"]
    assert integrity["original_measurements"]["llm_metrics.requests_total"] == -10
    assert integrity["original_measurements"]["llm_metrics.cache_hits"] == 0
    assert "llm_metrics.requests_total" in integrity["invalid_fields"]
    assert source == before
    assert validated_runtime_row(observed) == observed


def test_invalid_translation_scope_does_not_use_derived_audio_or_rtf():
    source = invalid_scope_row()
    source.update(stage="translation_context", processed_audio_s=20, rtf=3.1, model_load_s=0.2)
    observed = validated_runtime_row(source)
    assert observed["processed_audio_s"] is None and observed["rtf"] is None
    assert observed["model_load_s"] is None
    assert observed["duration_s"] == 62.607
    assert observed["metrics_integrity"]["original_measurements"]["model_load_s"] == 0.2


def test_valid_and_missing_observations_are_not_replaced_with_zero():
    row = {
        "stage": "translation_context",
        "duration_s": 0.5,
        "processed_audio_s": 0,
        "requested_audio_s": 30,
        "rtf": None,
        "llm_metrics": {"requests_total": 0, "cache_hits": 3},
    }
    assert validated_runtime_row(row) == row
    assert validated_runtime_row({"stage": "asr"}) == {"stage": "asr"}


@pytest.mark.parametrize("value", [-1, "-2.5", float("nan"), float("inf"), "NaN", True, "unmeasured"])
def test_invalid_measurement_values_are_json_safe_and_unavailable(value):
    observed = validated_runtime_row({"stage": "SYNTHETIC", "model_load_s": value, "duration_s": 2})
    assert observed["model_load_s"] is None and observed["duration_s"] == 2
    assert "model_load_s" in observed["metrics_integrity"]["invalid_fields"]
    json.dumps(observed, allow_nan=False)


def test_csv_metric_columns_are_validated_without_discarding_originals():
    row = invalid_scope_row()
    row["llm_metrics_json"] = json.dumps(row.pop("llm_metrics"))
    row["duration_s"], row["model_load_s"] = "62.607", "-1.05"
    before = copy.deepcopy(row)
    observed = validated_runtime_row(row)
    assert observed["duration_s"] == "62.607" and observed["model_load_s"] is None
    assert json.loads(observed["llm_metrics_json"])["requests_total"] is None
    assert observed["metrics_integrity"]["original_measurements"]["model_load_s"] == "-1.05"
    assert row == before


def test_malformed_metric_json_is_marked_unavailable_with_original_text():
    observed = validated_runtime_row({"stage": "summary", "llm_metrics_json": "malformed", "duration_s": 2})
    assert observed["llm_metrics_json"] is None
    assert observed["metrics_integrity"]["original_measurements"]["llm_metrics_json"] == "malformed"

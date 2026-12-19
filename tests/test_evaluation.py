"""SYNTHETIC unit fixtures only; never research observations or human scores."""

import json
from pathlib import Path

import pytest

from vtubeclip.cache import atomic_json, file_sha256
from vtubeclip.evaluation import (
    corpus_cer,
    corpus_chrfpp,
    evaluate_experiment,
    evaluate_ratings,
    normalize_japanese,
    weighted_kappa,
)
from vtubeclip.experiment import (
    CLIP_FIELDS,
    MANIFEST_FIELDS,
    OUTPUT_FIELDS,
    RATING_FIELDS,
    REFERENCE_FIELDS,
    write_csv,
)


def synthetic_control_artifacts(tmp_path: Path):
    """Emulate genuine metadata inside pytest temp storage to test input guards.

    These marker overrides are deliberate test inputs; the final report is
    marked synthetic after every successful test and cannot be reused.
    """
    clip = {
        "source_id": "v1",
        "source_group_id": "broadcast1",
        "video_id": "hash1",
        "creator": "SYNTHETIC_TEST",
        "split": "test",
        "clip_id": "c1",
        "project_path": str(tmp_path / "project"),
        "start_s": 0,
        "end_s": 30,
        "duration_s": 30,
        "segment_ids_json": '["s1"]',
        "synthetic": False,
    }
    outputs = [
        {
            "source_id": "v1",
            "clip_id": "c1",
            "segment_id": "s1",
            "mode": mode,
            "start_s": 0,
            "end_s": 30,
            "text_ja": "猫です。",
            "text_en": "It is a cat.",
            "status": "completed",
            "synthetic": False,
        }
        for mode in ("segment", "context", "context_glossary")
    ]
    write_csv(tmp_path / "clip_manifest.csv", [clip], CLIP_FIELDS)
    write_csv(tmp_path / "system_outputs.csv", outputs, OUTPUT_FIELDS)
    write_csv(
        tmp_path / "manifest.csv",
        [
            {
                "video_id": "v1",
                "source_group_id": "broadcast1",
                "creator": "SYNTHETIC_TEST",
                "split": "test",
                "synthetic": False,
            }
        ],
        MANIFEST_FIELDS,
    )
    state = {
        "synthetic": False,
        "status": "completed",
        "manifest_sha256": file_sha256(tmp_path / "manifest.csv"),
        "frozen_clip_manifest_sha256": file_sha256(tmp_path / "clip_manifest.csv"),
        "system_outputs_sha256": file_sha256(tmp_path / "system_outputs.csv"),
    }
    atomic_json(tmp_path / "experiment.json", state)
    return state, outputs


def mark_test_only(tmp_path):
    state = json.loads((tmp_path / "experiment.json").read_text(encoding="utf-8"))
    atomic_json(tmp_path / "experiment.json", dict(state, synthetic=True))


def test_corpus_cer_uses_character_totals_and_explicit_normalization():
    score = corpus_cer(["猫。", "あいうえおかきくけこ"], ["犬", "あいうえおかきくけこ"])
    assert score["cer"] == pytest.approx(1 / 11)
    assert score["substitutions"] == 1
    assert normalize_japanese(" Ａ、\n猫！ ") == "A猫"
    assert normalize_japanese("猫カナ") == "猫カナ"


def test_cer_silent_reference_insertions_and_zero_denominator():
    score = corpus_cer(["", "猫"], ["幻", "猫"])
    assert score["insertions"] == 1
    assert score["cer"] == 1
    assert corpus_cer([""], ["幻"])["cer"] is None
    with pytest.raises(ValueError, match="lengths"):
        corpus_cer(["猫"], [])


def test_chrfpp_signature_and_wrapping_are_explicit():
    score = corpus_chrfpp(["This is a cat."], ["This is\na cat."])
    assert score["score"] == pytest.approx(100)
    assert "nw:2" in score["signature"]
    assert "version:" in score["signature"]
    assert corpus_chrfpp([], [])["score"] is None


def test_no_references_remains_not_evaluated(tmp_path):
    synthetic_control_artifacts(tmp_path)
    report = evaluate_experiment(tmp_path)
    assert report["status"] == "NOT_EVALUATED"
    assert report["missing_en_references"] == 1
    assert report["missing_ja_references"] == 1
    assert report["asr"]["cer"] is None
    assert not (tmp_path / "figures" / "chrfpp.png").exists()
    mark_test_only(tmp_path)


def test_synthetic_and_tampered_artifacts_rejected(tmp_path):
    state, _ = synthetic_control_artifacts(tmp_path)
    atomic_json(tmp_path / "experiment.json", dict(state, synthetic=True))
    with pytest.raises(ValueError, match="genuine"):
        evaluate_experiment(tmp_path)
    atomic_json(tmp_path / "experiment.json", state)
    with (tmp_path / "system_outputs.csv").open("a", encoding="utf-8") as handle:
        handle.write("tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluate_experiment(tmp_path)


def test_reference_mismatch_and_blank_human_scores_rejected(tmp_path):
    synthetic_control_artifacts(tmp_path)
    reference = {"source_id": "v1", "clip_id": "c1", "segment_id": "invented", "synthetic": False}
    write_csv(tmp_path / "refs.csv", [reference], REFERENCE_FIELDS)
    with pytest.raises(ValueError, match="does not match"):
        evaluate_experiment(tmp_path, references=tmp_path / "refs.csv")
    write_csv(
        tmp_path / "ratings.csv", [{"item_id": "opaque", "rater_id": "R1", "synthetic": False}], RATING_FIELDS
    )
    with pytest.raises(ValueError, match="unfilled"):
        evaluate_ratings(
            tmp_path / "ratings.csv",
            [{"item_id": "opaque", "mode": "segment", "source_id": "v1", "clip_id": "c1"}],
        )


def test_failed_outputs_are_scored_as_empty_and_not_discarded(tmp_path):
    state, outputs = synthetic_control_artifacts(tmp_path)
    outputs[1].update(status="failed", text_en="", error="mock timeout")
    write_csv(tmp_path / "system_outputs.csv", outputs, OUTPUT_FIELDS)
    atomic_json(
        tmp_path / "experiment.json",
        dict(state, system_outputs_sha256=file_sha256(tmp_path / "system_outputs.csv")),
    )
    reference = {
        "source_id": "v1",
        "clip_id": "c1",
        "segment_id": "s1",
        "reference_ja": "猫です。",
        "reference_en": "It is a cat.",
        "annotator_id": "SYNTHETIC_TEST",
        "reviewer_id": "SYNTHETIC_TEST",
        "reference_status": "reviewed",
        "synthetic": False,
    }
    write_csv(tmp_path / "refs.csv", [reference], REFERENCE_FIELDS)
    report = evaluate_experiment(tmp_path, references=tmp_path / "refs.csv")
    assert report["failed_outputs"] == 1
    assert report["empty_outputs"] == 1
    from vtubeclip.experiment import read_csv

    metrics = read_csv(tmp_path / "metrics.csv")
    measured = {
        row["mode"]: float(row["value"])
        for row in metrics
        if row["metric"] == "chrfpp" and row["scope"] == "corpus"
    }
    assert measured["segment"] == pytest.approx(100)
    assert measured["context"] == pytest.approx(0)
    assert (tmp_path / "figures" / "chrfpp.png").is_file()
    mark_test_only(tmp_path)


def test_missing_mode_targets_and_cross_mode_asr_rejected(tmp_path):
    state, outputs = synthetic_control_artifacts(tmp_path)
    write_csv(tmp_path / "system_outputs.csv", outputs[:-1], OUTPUT_FIELDS)
    atomic_json(
        tmp_path / "experiment.json",
        dict(state, system_outputs_sha256=file_sha256(tmp_path / "system_outputs.csv")),
    )
    with pytest.raises(ValueError, match="Missing mode"):
        evaluate_experiment(tmp_path)
    outputs[1]["text_ja"] = "Different ASR"
    write_csv(tmp_path / "system_outputs.csv", outputs, OUTPUT_FIELDS)
    atomic_json(
        tmp_path / "experiment.json",
        dict(state, system_outputs_sha256=file_sha256(tmp_path / "system_outputs.csv")),
    )
    with pytest.raises(ValueError, match="ASR/timing"):
        evaluate_experiment(tmp_path)


def test_kappa_and_zero_terminology_denominator(tmp_path):
    assert weighted_kappa([1, 3, 5], [1, 3, 5]) == 1
    assert weighted_kappa([3, 3], [3, 3]) is None
    assert weighted_kappa([], []) is None
    ratings = [
        {
            "item_id": "opaque",
            "rater_id": rater,
            "faithfulness": 5,
            "fluency": 3,
            "term_errors": 0,
            "term_occurrences": 0,
            "additions": 0,
            "omissions": 0,
            "synthetic": False,
        }
        for rater in ("SYNTHETIC_R1", "SYNTHETIC_R2")
    ]
    write_csv(tmp_path / "ratings.csv", ratings, RATING_FIELDS)
    metrics, agreement = evaluate_ratings(
        tmp_path / "ratings.csv",
        [{"item_id": "opaque", "mode": "segment", "source_id": "v1", "clip_id": "c1"}],
    )
    assert next(item for item in metrics if item["metric"] == "terminology_error_rate")["value"] is None
    assert agreement["rater_count"] == 2
    assert agreement["pairs"][0]["n_paired"] == 1


def test_paper_runtime_table_validates_legacy_negative_load_without_rewriting_csv(tmp_path):
    import json

    from test_runtime_metrics import invalid_scope_row

    from vtubeclip.experiment import RUNTIME_FIELDS

    synthetic_control_artifacts(tmp_path)
    row = invalid_scope_row()
    row["source_id"] = "v1"
    row["llm_metrics_json"] = json.dumps(row.pop("llm_metrics"))
    path = tmp_path / "runtime.csv"
    write_csv(path, [row], RUNTIME_FIELDS)
    original = path.read_bytes()
    evaluate_experiment(tmp_path)
    table = (tmp_path / "paper_tables.md").read_text(encoding="utf-8")
    assert "62.607" in table
    assert "-1.05" not in table
    assert "invalid counter/timing observations" in table
    assert path.read_bytes() == original
    mark_test_only(tmp_path)

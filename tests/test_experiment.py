"""SYNTHETIC/mocked control-flow tests. No real models or research dataset."""

import json
from pathlib import Path

import pytest

from vtubeclip.cache import atomic_json, file_sha256, stable_hash
from vtubeclip.config import Config
from vtubeclip.experiment import (
    FROZEN_CLIP_FIELDS,
    MANIFEST_FIELDS,
    RUNTIME_FIELDS,
    create_annotation_templates,
    read_csv,
    read_manifest,
    run_experiment,
    runtime_row,
    write_csv,
)
from vtubeclip.schemas import Clip, Segment, Transcript, Translation, TranslationMode, TranslationSet, Video


def test_runtime_keeps_requested_and_uncached_audio_separate(tmp_path):
    recorded = {
        "timestamp_utc": "2026-10-01T17:00:00+00:00",
        "stage": "translation_context_glossary",
        "duration_s": 0.5,
        "requested_audio_s": 30,
        "processed_audio_s": 0,
        "rtf": None,
        "cache_hit": True,
        "status": "completed",
        "resource_note": "SYNTHETIC test; Python tree excludes Ollama server",
        "llm_metrics": {
            "requested_audio_duration_s": 30,
            "processed_audio_duration_s": 0,
            "cache_hits": 3,
            "requests_total": 0,
        },
    }
    row = runtime_row(recorded, "SYNTHETIC_SOURCE")
    assert row["mode"] == "context_glossary"
    write_csv(tmp_path / "SYNTHETIC_runtime.csv", [row], RUNTIME_FIELDS)
    persisted = read_csv(tmp_path / "SYNTHETIC_runtime.csv")[0]
    assert persisted["requested_audio_s"] == "30"
    assert persisted["processed_audio_s"] == "0"
    assert persisted["rtf"] == ""
    assert persisted["timestamp_utc"] == recorded["timestamp_utc"]
    assert persisted["resource_note"] == recorded["resource_note"]
    assert json.loads(persisted["llm_metrics_json"]) == recorded["llm_metrics"]
    legacy = runtime_row({"stage": "asr", "processed_audio_s": None}, "SYNTHETIC_SOURCE")
    assert "requested_audio_s" not in legacy  # Missing observations must stay missing.


def test_runtime_csv_excludes_invalid_scope_counts_and_retains_raw_audit(tmp_path):
    from test_runtime_metrics import invalid_scope_row

    recorded = invalid_scope_row()
    row = runtime_row(recorded, "SYNTHETIC_SOURCE")
    write_csv(tmp_path / "SYNTHETIC_runtime.csv", [row], RUNTIME_FIELDS)
    persisted = read_csv(tmp_path / "SYNTHETIC_runtime.csv")[0]
    assert persisted["duration_s"] == "62.607"
    assert persisted["model_load_s"] == ""
    assert json.loads(persisted["llm_metrics_json"])["requests_total"] is None
    assert (
        json.loads(persisted["metrics_integrity_json"])["original_measurements"]["llm_metrics.requests_total"]
        == -10
    )
    assert recorded["llm_metrics"]["requests_total"] == -10


def manifest_row(source: Path, **changes):
    row = {
        "video_id": "v1",
        "input_path": str(source),
        "title": "SYNTHETIC_TEST",
        "creator": "SYNTHETIC_TEST",
        "source_url": "",
        "permission_note": "Mock control fixture only",
        "permission_confirmed": True,
        "source_group_id": "group1",
        "split": "test",
        "sample_start_s": 0,
        "sample_end_s": 900,
        "synthetic": False,
    }
    return dict(row, **changes)


def test_manifest_permission_synthetic_and_group_split(tmp_path):
    source = tmp_path / "SYNTHETIC_fixture.mp4"
    source.write_bytes(b"SYNTHETIC fixture; not playable media or research data")
    path = tmp_path / "manifest.csv"
    write_csv(path, [manifest_row(source, synthetic=True)], MANIFEST_FIELDS)
    with pytest.raises(ValueError, match="Synthetic"):
        read_manifest(path)
    write_csv(path, [manifest_row(source, permission_confirmed=False)], MANIFEST_FIELDS)
    with pytest.raises(ValueError, match="permission"):
        read_manifest(path)
    write_csv(
        path,
        [manifest_row(source, split="development"), manifest_row(source, video_id="v2")],
        MANIFEST_FIELDS,
    )
    with pytest.raises(ValueError, match="leakage"):
        read_manifest(path)


def test_manifest_interval_id_and_explicit_marker(tmp_path):
    source = tmp_path / "SYNTHETIC_fixture.mp4"
    source.write_bytes(b"SYNTHETIC")
    path = tmp_path / "manifest.csv"
    for changes, message in (
        ({"sample_end_s": "nan"}, "finite"),
        ({"sample_end_s": 60}, "15–30"),
        ({"video_id": "../unsafe"}, "ASCII"),
        ({"synthetic": ""}, "Explicit"),
        ({"source_url": "ftp://example.invalid/x"}, "http"),
    ):
        write_csv(path, [manifest_row(source, **changes)], MANIFEST_FIELDS)
        with pytest.raises(ValueError, match=message):
            read_manifest(path)


def test_blinding_is_reproducible_blank_and_private(tmp_path):
    clip = {
        "source_id": "SYNTHETIC_v1",
        "clip_id": "c1",
        "project_path": "opaque_project_id",
        "start_s": 0,
        "end_s": 30,
    }
    outputs = [
        {
            "source_id": clip["source_id"],
            "clip_id": "c1",
            "segment_id": "s1",
            "mode": mode,
            "start_s": 0,
            "text_en": "SYNTHETIC text",
            "status": "completed",
        }
        for mode in ("segment", "context", "context_glossary")
    ]
    create_annotation_templates(tmp_path, [clip], outputs, seed=17)
    mapping_before = (tmp_path / "private" / "blinding_map.csv").read_bytes()
    ratings = read_csv(tmp_path / "ratings_template.csv")
    assert len(ratings) == 6
    assert all(row["faithfulness"] == "" and row["term_occurrences"] == "" for row in ratings)
    blinded = read_csv(tmp_path / "blinded_items.csv")
    assert len({row["item_id"] for row in blinded}) == 3
    assert all("mode" not in row for row in blinded)
    assert all(row["reference_ja"] == "" for row in read_csv(tmp_path / "reference_template.csv"))
    outputs[0]["text_en"] = "SYNTHETIC resumed response"
    create_annotation_templates(tmp_path, [clip], outputs, seed=17)
    assert (tmp_path / "private" / "blinding_map.csv").read_bytes() == mapping_before
    assert any(
        row["text_en"] == "SYNTHETIC resumed response" for row in read_csv(tmp_path / "blinded_items.csv")
    )


def test_experiment_rejects_application_profile_and_synthetic_glossary(tmp_path):
    with pytest.raises(ValueError, match="research=true"):
        run_experiment(tmp_path / "missing.csv", Config(), tmp_path)
    glossary = tmp_path / "SYNTHETIC_glossary.csv"
    write_csv(
        glossary,
        [
            {
                "source_term": "星",
                "preferred_english": "Star",
                "entity_type": "name",
                "note": "",
                "provenance": "SYNTHETIC fixture",
            }
        ],
        ["source_term", "preferred_english", "entity_type", "note", "provenance"],
    )
    with pytest.raises(ValueError, match="genuine curated"):
        run_experiment(tmp_path / "missing.csv", Config(research=True), tmp_path, glossary)


def install_mock_research_adapters(
    tmp_path, monkeypatch, *, fail_mode=None, digest_drift=False, frozen=False
):
    """Deliberate genuine-marker simulation only inside pytest temporary storage.

    No video/model/reference is real; completed artifacts are marked synthetic
    by each caller immediately, preventing accidental research evaluation.
    frozen=True emulates the ASR-only preparation used with a frozen clip list.
    """
    from vtubeclip import pipeline

    events = []
    config = Config(research=True)
    sources = []
    for index in range(2):
        source = tmp_path / f"SYNTHETIC_source{index}.mp4"
        source.write_bytes(f"SYNTHETIC mock source {index}".encode())
        sources.append(source)
    manifest = tmp_path / "SYNTHETIC_manifest.csv"
    write_csv(
        manifest,
        [
            manifest_row(source, video_id=f"v{index}", source_group_id=f"group{index}")
            for index, source in enumerate(sources)
        ],
        MANIFEST_FIELDS,
    )
    glossary = tmp_path / "SYNTHETIC_glossary.csv"
    # Override marker solely to exercise the branch after genuine-data guards.
    write_csv(
        glossary,
        [
            {
                "source_term": "星",
                "preferred_english": "Star",
                "entity_type": "name",
                "note": "Mock adapter input",
                "provenance": "Development metadata emulated by unit test",
            }
        ],
        ["source_term", "preferred_english", "entity_type", "note", "provenance"],
    )

    def process(source, cfg, output, **kwargs):
        events.append(("prepare", source.name))
        assert kwargs["translate"] is False and kwargs["render"] is False
        assert kwargs["sample_start_s"] == 0 and kwargs["sample_end_s"] == 900
        # A frozen external clip list skips summary, selection and LLM preflight.
        assert kwargs["analyze"] is (not frozen)
        project = output / source.stem
        project.mkdir(parents=True)
        video = Video(
            video_id=source.stem,
            source_sha256=file_sha256(source),
            source_path=str(source),
            duration_s=1000,
            permission_note="Mock only",
            permission_confirmed=True,
            width=320,
            height=240,
            frame_rate=30,
        )
        segments = [Segment(segment_id="s1", start_s=0, end_s=30, text_ja="SYNTHETIC_TEST")]
        if frozen:
            segments += [
                Segment(segment_id=identifier, start_s=start, end_s=end, text_ja="SYNTHETIC_TEST")
                for identifier, start, end in (("s2", 30, 40), ("s3", 40, 70), ("s4", 100, 130))
            ]
        transcript = Transcript(
            video_id=video.video_id,
            duration_s=1000,
            segments=segments,
            model=cfg.asr.model,
            model_digest=stable_hash("SYNTHETIC_ASR"),
        )
        clip = Clip(
            clip_id="c1",
            title_en="SYNTHETIC_TEST",
            start_segment_id="s1",
            end_segment_id="s1",
            evidence_segment_ids=["s1"],
            category="explanation",
            selection_reason="Mock only",
            rubric_score=3,
            start_s=0,
            end_s=30,
            segment_ids=["s1"],
        )
        for name, value in (
            ("video.json", video),
            ("transcript.json", transcript),
            ("clips.json", [clip]),
            ("config.json", cfg),
        ):
            if not (frozen and name == "clips.json"):  # analyze=False writes no clips
                atomic_json(project / name, value)
        return project

    def translate(project, cfg, mode, glossary_path, **kwargs):
        events.append(("translate", mode.value))
        assert len([event for event in events if event[0] == "prepare"]) == 2
        assert (
            glossary_path is None if mode != TranslationMode.context_glossary else glossary_path == glossary
        )
        assert kwargs["all_segments"] is False
        if mode == fail_mode:
            raise TimeoutError("SYNTHETIC mocked timeout")
        digest = stable_hash(
            "SYNTHETIC_OTHER_LLM" if digest_drift and mode == TranslationMode.context else "SYNTHETIC_LLM"
        )
        targets = ["s1"]
        if frozen:
            saved = json.loads((project / "clips.json").read_text(encoding="utf-8"))
            targets = sorted({identifier for item in saved for identifier in item["segment_ids"]})
        return TranslationSet(
            mode=mode,
            translations=[
                Translation(segment_id=identifier, text_en="SYNTHETIC output") for identifier in targets
            ],
            model=cfg.llm.model,
            model_digest=digest,
        )

    monkeypatch.setattr(pipeline, "process_video", process)
    monkeypatch.setattr(pipeline, "translate_project", translate)
    monkeypatch.setattr(pipeline, "export_project", lambda *args, **kwargs: [])
    return config, manifest, glossary, events


def mark_experiment_test_only(project):
    state = json.loads((project / "experiment.json").read_text(encoding="utf-8"))
    atomic_json(project / "experiment.json", dict(state, synthetic=True))


def test_selection_is_frozen_before_all_modes_and_resume_does_not_reselect(tmp_path, monkeypatch):
    config, manifest, glossary, events = install_mock_research_adapters(tmp_path, monkeypatch)
    output = run_experiment(manifest, config, tmp_path / "outputs", glossary)
    assert [event[0] for event in events[:2]] == ["prepare", "prepare"]
    rows = read_csv(output / "system_outputs.csv")
    assert len(rows) == 6
    assert {row["mode"] for row in rows} == {"segment", "context", "context_glossary"}
    frozen = (output / "clip_manifest.csv").read_bytes()
    run_experiment(manifest, config, tmp_path / "outputs", glossary)
    assert len([event for event in events if event[0] == "prepare"]) == 2
    assert (output / "clip_manifest.csv").read_bytes() == frozen
    state = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
    project = Path(next(iter(state["sources"].values()))["project_path"])
    (project / "transcript.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen upstream"):
        run_experiment(manifest, config, tmp_path / "outputs", glossary)
    mark_experiment_test_only(output)


def test_research_retains_failed_targets_and_stops_model_drift(tmp_path, monkeypatch):
    config, manifest, glossary, _ = install_mock_research_adapters(
        tmp_path, monkeypatch, fail_mode=TranslationMode.context
    )
    output = run_experiment(manifest, config, tmp_path / "outputs", glossary)
    rows = read_csv(output / "system_outputs.csv")
    assert len(rows) == 6
    failed = [row for row in rows if row["mode"] == "context"]
    assert all(row["status"] == "failed" and row["text_en"] == "" for row in failed)
    assert (
        json.loads((output / "experiment.json").read_text(encoding="utf-8"))["status"]
        == "completed_with_failures"
    )
    mark_experiment_test_only(output)

    drift = tmp_path / "drift"
    drift.mkdir()
    config, manifest, glossary, _ = install_mock_research_adapters(drift, monkeypatch, digest_drift=True)
    with pytest.raises(ValueError, match="digest changed"):
        run_experiment(manifest, config, drift / "outputs", glossary)
    experiment = next((drift / "outputs").glob("experiment_*"))
    assert json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))["status"] == "failed"
    mark_experiment_test_only(experiment)


def frozen_row(**changes):
    row = {
        "source_id": "v0",
        "clip_id": "a1",
        "start_s": 10,
        "end_s": 50,
        "annotator_id": "SYNTHETIC_annotator",
        "selection_origin": "SYNTHETIC independent annotation",
    }
    return dict(row, **changes)


def test_frozen_independent_clips_bypass_selection(tmp_path, monkeypatch):
    config, manifest, glossary, events = install_mock_research_adapters(tmp_path, monkeypatch, frozen=True)
    frozen = tmp_path / "SYNTHETIC_frozen_clips.csv"
    write_csv(frozen, [frozen_row(source_id="v1"), frozen_row()], FROZEN_CLIP_FIELDS)
    output = run_experiment(manifest, config, tmp_path / "outputs", glossary, frozen_clips=frozen)
    clip_rows = read_csv(output / "clip_manifest.csv")
    assert [(row["source_id"], row["clip_id"]) for row in clip_rows] == [
        ("v0", "frozen-a1"),
        ("v1", "frozen-a1"),
    ]
    # Every intersecting whole segment: s1 and s3 lie partly inside 10-50 s, s4 lies outside.
    assert all(json.loads(row["segment_ids_json"]) == ["s1", "s2", "s3"] for row in clip_rows)
    outputs = read_csv(output / "system_outputs.csv")
    assert {row["status"] for row in outputs} == {"completed"}
    targets = {
        mode.value: sorted(
            (row["source_id"], row["segment_id"]) for row in outputs if row["mode"] == mode.value
        )
        for mode in TranslationMode
    }
    assert targets["segment"] == targets["context"] == targets["context_glossary"]
    assert len(targets["segment"]) == 6
    state = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
    assert state["identity"]["frozen_clips_sha256"] == file_sha256(frozen)
    project = Path(state["sources"]["v0"]["project_path"])
    saved = json.loads((project / "clips.json").read_text(encoding="utf-8"))
    assert [clip["selection_mode"] for clip in saved] == ["frozen_external"]
    assert not (project / "summary.json").exists()
    run_experiment(manifest, config, tmp_path / "outputs", glossary, frozen_clips=frozen)
    assert len([event for event in events if event[0] == "prepare"]) == 2  # resume does not re-prepare
    mark_experiment_test_only(output)

    # A changed list is a different experiment; nothing else in the identity changes.
    events.clear()
    write_csv(frozen, [frozen_row(source_id="v1"), frozen_row(end_s=55)], FROZEN_CLIP_FIELDS)
    changed = run_experiment(manifest, config, tmp_path / "outputs", glossary, frozen_clips=frozen)
    assert changed != output
    changed_identity = json.loads((changed / "experiment.json").read_text(encoding="utf-8"))["identity"]
    assert changed_identity.pop("frozen_clips_sha256") != state["identity"].pop("frozen_clips_sha256")
    assert changed_identity == state["identity"]
    mark_experiment_test_only(changed)

    # Without the option the selector path and its identity are unchanged.
    config, manifest, glossary, _ = install_mock_research_adapters(tmp_path, monkeypatch)
    selector = run_experiment(manifest, config, tmp_path / "outputs", glossary)
    selector_state = json.loads((selector / "experiment.json").read_text(encoding="utf-8"))
    assert "frozen_clips_sha256" not in selector_state["identity"]
    assert selector not in {output, changed}
    mark_experiment_test_only(selector)


@pytest.mark.parametrize(
    "rows,message",
    [
        pytest.param(
            [frozen_row(start_s=880, end_s=920)], "outside its preregistered sample", id="outside_sample"
        ),
        pytest.param([frozen_row(end_s=39.5)], "duration", id="under_30_s"),
        pytest.param([frozen_row(start_s=0, end_s=100)], "duration", id="over_90_s"),
        pytest.param(
            [frozen_row(), frozen_row(clip_id="a2", start_s=40, end_s=80)], "overlap", id="overlapping_rows"
        ),
        pytest.param([frozen_row(source_id="v9")], "test source", id="unknown_source"),
        pytest.param([frozen_row(), frozen_row(start_s=60, end_s=100)], "unique", id="duplicate_clip_id"),
        pytest.param([frozen_row(clip_id="クリップ1")], "ASCII", id="non_ascii_clip_id"),
        pytest.param([frozen_row(selection_origin=" ")], "selection_origin", id="missing_origin"),
    ],
)
def test_frozen_clip_list_is_rejected_before_inference(tmp_path, monkeypatch, rows, message):
    config, manifest, glossary, events = install_mock_research_adapters(tmp_path, monkeypatch, frozen=True)
    frozen = tmp_path / "SYNTHETIC_frozen_clips.csv"
    write_csv(frozen, rows, FROZEN_CLIP_FIELDS)
    with pytest.raises(ValueError, match=message):
        run_experiment(manifest, config, tmp_path / "outputs", glossary, frozen_clips=frozen)
    assert events == []
    assert not (tmp_path / "outputs").exists()


def test_experiment_cli_passes_frozen_clip_list(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from vtubeclip import experiment
    from vtubeclip.cli import app

    seen = {}

    def run(*args, **kwargs):
        seen.update(kwargs)
        return tmp_path / "SYNTHETIC_experiment"

    monkeypatch.setattr(experiment, "run_experiment", run)
    profile = tmp_path / "SYNTHETIC_research.yaml"
    profile.write_text("research: true\n", encoding="utf-8")
    manifest, frozen = tmp_path / "SYNTHETIC_manifest.csv", tmp_path / "SYNTHETIC_frozen_clips.csv"
    for path in (manifest, frozen):
        path.write_text("SYNTHETIC", encoding="utf-8")
    arguments = ["experiment", "--manifest", str(manifest), "--config", str(profile)]
    result = CliRunner().invoke(app, [*arguments, "--frozen-clips", str(frozen)])
    assert result.exit_code == 0, result.output
    assert seen["frozen_clips"] == frozen
    assert CliRunner().invoke(app, arguments).exit_code == 0
    assert seen["frozen_clips"] is None

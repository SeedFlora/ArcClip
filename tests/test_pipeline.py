"""SYNTHETIC pipeline adapters; these results are never research evidence."""

import wave
from contextlib import contextmanager

import pytest

from vtubeclip.cache import StageCache, atomic_json, file_sha256, project_lock, read_json, stable_hash
from vtubeclip.config import Config
from vtubeclip.pipeline import _editorialize_project as actual_editorialize_project
from vtubeclip.pipeline import process_video, save_review, translate_project
from vtubeclip.schemas import (
    Clip,
    Segment,
    Summary,
    SummaryPoint,
    Transcript,
    Translation,
    TranslationSet,
)


@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    import vtubeclip.asr as asr
    import vtubeclip.highlights as highlights
    import vtubeclip.llm as llm
    import vtubeclip.pipeline as pipeline
    import vtubeclip.summarize as summarize
    import vtubeclip.translate as translate

    counts = {"audio": 0, "asr": 0, "summary": 0, "highlights": 0, "translation": 0}
    source = tmp_path / "SYNTHETIC video.mp4"
    source.write_bytes(b"SYNTHETIC_NOT_MEDIA")

    @contextmanager
    def resources():
        class Sample:
            ram_peak_mb = None
            vram_peak_mb = None

        yield Sample()

    monkeypatch.setattr(pipeline, "ResourceSampler", resources)
    monkeypatch.setattr(
        pipeline,
        "probe_media",
        lambda *_: {"duration_s": 100, "source_offset_s": 5, "width": 320, "height": 180, "frame_rate": 25},
    )

    def audio(_, output, *args):
        counts["audio"] += 1
        with wave.open(str(output), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            handle.writeframes(b"\0\0" * 16000)
        return output

    def recognize(_, config, output_dir, duration_s, video_id, resume=True):
        counts["asr"] += 1
        return Transcript(
            video_id=video_id,
            duration_s=duration_s,
            model="SYNTHETIC",
            model_digest="SYNTHETIC",
            synthetic=True,
            segments=[
                Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja=f"合成{i}")
                for i in range(int(duration_s // 10))
            ],
            metadata={"chunks": [{"model_load_s": 0.1}]},
        )

    class Client:
        def __init__(self, config, audit_dir, research=False):
            self.digest = "SYNTHETIC"
            self.last_stage_metrics = {}

        def preflight(self):
            return {"digest": "SYNTHETIC", "model": "SYNTHETIC"}

        @contextmanager
        def stage(self, name):
            yield self
            self.last_stage_metrics = {"cache_hits": 0, "requests_total": 1, "ollama_load_s": 0.1}

        def close(self):
            return None

        def metrics_snapshot(self):
            return {}

    def summary(transcript, *_):
        counts["summary"] += 1
        return Summary(
            title_en="SYNTHETIC test",
            points=[
                SummaryPoint(
                    text_en="Synthetic dialogue", evidence_segment_ids=[transcript.segments[0].segment_id]
                )
            ],
        )

    def choose(transcript, *_):
        counts["highlights"] += 1
        segs = transcript.segments[:3]
        return [
            Clip(
                clip_id="clip_001",
                title_en="SYNTHETIC",
                start_segment_id=segs[0].segment_id,
                end_segment_id=segs[-1].segment_id,
                evidence_segment_ids=[segs[0].segment_id],
                category="explanation",
                selection_reason="SYNTHETIC test",
                rubric_score=3,
                start_s=segs[0].start_s,
                end_s=segs[-1].end_s,
                segment_ids=[s.segment_id for s in segs],
            )
        ]

    def translate_targets(transcript, targets, mode, entries, client, config, cache_dir, resume=True):
        counts["translation"] += 1
        return TranslationSet(
            mode=mode,
            model="SYNTHETIC",
            model_digest="SYNTHETIC",
            synthetic=True,
            translations=[Translation(segment_id=sid, text_en="Synthetic dialogue") for sid in targets],
        )

    monkeypatch.setattr(pipeline, "extract_audio", audio)
    # Posting generation is independently tested with a labelled fake LLM in test_editorial.py.
    monkeypatch.setattr(pipeline, "_editorialize_project", lambda *args, **kwargs: [])
    monkeypatch.setattr(asr, "resolve_model_identity", lambda _: {"digest": "SYNTHETIC"})
    monkeypatch.setattr(asr, "run_asr", recognize)
    monkeypatch.setattr(llm, "OllamaClient", Client)
    monkeypatch.setattr(summarize, "summarize", summary)
    monkeypatch.setattr(highlights, "select_highlights", choose)
    monkeypatch.setattr(translate, "translate_segments", translate_targets)
    return source, counts


def test_llm_metrics_difference_is_limited_to_one_active_scope():
    from vtubeclip.pipeline import _llm_metrics_delta

    before = {
        "metrics_scope_id": "SYNTHETIC-A",
        "stage": "analysis",
        "requests_total": 8,
        "cache_hits": 1,
        "ollama_load_s": 0.5,
        "request_latency_s": 10.0,
    }
    after = {
        **before,
        "requests_total": 10,
        "cache_hits": 2,
        "ollama_load_s": 0.75,
        "request_latency_s": 14.0,
    }
    observed = _llm_metrics_delta(before, after)
    assert observed["requests_total"] == 2 and observed["cache_hits"] == 1
    assert observed["ollama_load_s"] == 0.25 and observed["request_latency_s"] == 4.0
    assert observed["metrics_scope_id"] == "SYNTHETIC-A"
    assert before["requests_total"] == 8 and after["requests_total"] == 10


@pytest.mark.parametrize("legacy", [False, True])
def test_llm_metrics_reset_reports_current_stage_instead_of_negative_delta(legacy):
    from vtubeclip.pipeline import _llm_metrics_delta

    before = {
        "stage": "summary",
        "requests_total": 11,
        "failed_attempts": 9,
        "cache_hits": 0,
        "ollama_load_s": 1.05,
        "ollama_total_s": 161.0,
        "request_latency_s": 658.0,
        "duration_s": 660.0,
        "status": "failed",
    }
    after = {
        "stage": "summary",
        "requests_total": 1,
        "failed_attempts": 1,
        "cache_hits": 0,
        "ollama_load_s": 0.0,
        "ollama_total_s": 0.0,
        "request_latency_s": 60.0,
        "duration_s": 62.0,
        "status": "failed",
    }
    if not legacy:
        before["metrics_scope_id"], after["metrics_scope_id"] = "SYNTHETIC-OLD", "SYNTHETIC-NEW"
    assert _llm_metrics_delta(before, after) == after


def test_repeated_scope_with_identical_counts_is_still_new_work():
    from vtubeclip.pipeline import _llm_metrics_delta

    before = {
        "stage": "summary",
        "metrics_scope_id": "SYNTHETIC-OLD",
        "requests_total": 1,
        "cache_hits": 0,
        "ollama_load_s": 0.1,
        "duration_s": 2.0,
        "status": "completed",
    }
    after = {**before, "metrics_scope_id": "SYNTHETIC-NEW"}
    assert _llm_metrics_delta(before, after) == after


def test_timed_failure_records_current_scope_counts_without_negative_measurements(fake_pipeline, tmp_path):
    import json

    from vtubeclip.pipeline import _timed

    project = tmp_path / "SYNTHETIC-runtime-failure"
    counters = {
        "stage": "summary",
        "metrics_scope_id": "SYNTHETIC-OLD",
        "requests_total": 11,
        "failed_attempts": 9,
        "cache_hits": 0,
        "ollama_load_s": 1.05,
        "duration_s": 660.0,
        "status": "failed",
    }

    def fail_new_stage():
        counters.update(
            metrics_scope_id="SYNTHETIC-NEW",
            requests_total=1,
            failed_attempts=1,
            ollama_load_s=0.0,
            duration_s=62.0,
        )
        raise RuntimeError("SYNTHETIC timeout")

    with pytest.raises(RuntimeError, match="SYNTHETIC timeout"):
        _timed(
            project, "summary_selected_conversations", 444.95, fail_new_stage, metrics=lambda: dict(counters)
        )
    row = json.loads((project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["status"] == "failed" and row["processed_audio_s"] is None
    assert row["model_load_s"] == 0.0
    assert row["llm_metrics"]["requests_total"] == 1
    assert row["llm_metrics"]["failed_attempts"] == 1
    assert row["llm_metrics"]["duration_s"] == 62.0
    assert all(value >= 0 for value in row["llm_metrics"].values() if isinstance(value, (int, float)))


def test_timed_cached_result_omits_unchanged_old_finished_metrics(fake_pipeline, tmp_path):
    import json

    from vtubeclip.pipeline import _timed

    project = tmp_path / "SYNTHETIC-runtime-cache"
    cache = StageCache(project / "cache")
    cache.run("summary", "SYNTHETIC", lambda: {"summary": "SYNTHETIC"})
    old = {
        "stage": "previous-summary",
        "metrics_scope_id": "SYNTHETIC-OLD",
        "requests_total": 3,
        "ollama_load_s": 0.1,
        "duration_s": 20.0,
        "status": "completed",
    }

    def unexpected_inference():
        raise AssertionError("Cached stage must not run inference")

    _timed(
        project,
        "summary",
        30,
        lambda: cache.run("summary", "SYNTHETIC", unexpected_inference),
        cache=cache,
        metrics=lambda: dict(old),
    )
    row = json.loads((project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["cache_hit"] and row["processed_audio_s"] == 0 and row["model_load_s"] == 0
    assert row["llm_metrics"] == {}


def test_timed_copies_mutable_provider_snapshot_before_counting(fake_pipeline, tmp_path):
    import json

    from vtubeclip.pipeline import _timed

    project = tmp_path / "SYNTHETIC-mutable-metrics"
    counters = {"stage": "analysis", "metrics_scope_id": "SYNTHETIC-ACTIVE", "requests_total": 3}

    def request():
        counters["requests_total"] += 1
        return {"synthetic": True}

    _timed(project, "summary", 10, request, metrics=lambda: counters)
    row = json.loads((project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["llm_metrics"]["requests_total"] == 1


def test_shared_pipeline_resume_and_glossary_does_not_repeat_asr(fake_pipeline, tmp_path):
    source, counts = fake_pipeline
    args = dict(permission_note="SYNTHETIC test permission", permission_confirmed=True, render=False)
    url = "https://example.invalid/watch?v=synthetic"
    project = process_video(source, Config(), tmp_path / "outputs", source_url=url, **args)
    assert read_json(project / "transcript.json")["synthetic"] is True
    assert (project / "summary.md").is_file()
    process_video(source, Config(), tmp_path / "outputs", **args)
    assert counts["asr"] == counts["summary"] == counts["highlights"] == 1
    # A resume without --source-url keeps the recorded original URL (posting attribution).
    assert read_json(project / "video.json")["source_url"] == url
    import json

    last_runtime = json.loads((project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    # The synthetic translator deliberately has no cache; analysis still resumed.
    assert last_runtime["run_cache_state"] == "partial_resume"
    assert last_runtime["processed_audio_s"] is None and last_runtime["rtf"] is None
    process_video(source, Config(), tmp_path / "outputs", translate=False, **args)
    last_runtime = json.loads((project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last_runtime["run_cache_state"] == "full_resume"
    assert last_runtime["processed_audio_s"] == 0 and last_runtime["rtf"] is None
    glossary = tmp_path / "glossary.csv"
    glossary.write_text(
        "source_term,preferred_english,entity_type,note,provenance\n合成,Synthetic,term,test,SYNTHETIC\n",
        encoding="utf-8",
    )
    translate_project(project, mode="context_glossary", glossary=glossary)
    assert counts["asr"] == 1
    assert (project / "translations" / "context.json").is_file()
    assert (project / "translations" / "context_glossary.json").is_file()
    # A blank URL counts as not given and keeps the recorded one; a non-http value is refused.
    process_video(source, Config(), tmp_path / "outputs", translate=False, source_url="  ", **args)
    assert read_json(project / "video.json")["source_url"] == url
    with pytest.raises(ValueError, match="http"):
        process_video(source, Config(), tmp_path / "outputs", translate=False, source_url="ftp://x", **args)
    # A malformed stored record is replaced instead of breaking the import.
    (project / "video.json").write_text("[]", encoding="utf-8")
    process_video(source, Config(), tmp_path / "outputs", translate=False, **args)
    assert read_json(project / "video.json")["source_url"] is None
    # Export settings saved for the project survive a re-import (no re-render at profile defaults).
    saved = read_json(project / "config.json")
    saved["youtube"]["landscape_font_size"] = 80
    atomic_json(project / "config.json", saved)
    process_video(source, Config(), tmp_path / "outputs", translate=False, **args)
    assert read_json(project / "config.json")["youtube"]["landscape_font_size"] == 80


def test_sampling_restores_source_time_and_review_is_separate(fake_pipeline, tmp_path):
    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        render=False,
        sample_start_s=20,
        sample_end_s=70,
    )
    original = (project / "transcript.json").read_bytes()
    transcript = read_json(project / "transcript.json")
    assert transcript["segments"][0]["start_s"] == 20
    assert transcript["duration_s"] == 100
    save_review(project, "clip_001", "s0", "s3", {"s0": "Human edit"}, {"s0": "人間の修正"}, mode="context")
    assert (project / "transcript.json").read_bytes() == original
    review = read_json(project / "review.json")
    assert review["translation_edits"]["context"]["clip_001"]["s0"] == "Human edit"
    translations = translate_project(project)
    assert "s3" in {t.segment_id for t in translations.translations}


def test_permission_and_bounds_are_checked(fake_pipeline, tmp_path):
    source, _ = fake_pipeline
    with pytest.raises(ValueError, match="izin"):
        process_video(source, Config(), tmp_path)
    with pytest.raises(ValueError, match="Sampling"):
        process_video(
            source,
            Config(),
            tmp_path,
            permission_note="SYNTHETIC",
            permission_confirmed=True,
            sample_end_s=float("nan"),
        )


def test_failed_stage_resume_and_artifact_integrity(tmp_path):
    cache = StageCache(tmp_path)
    key = stable_hash({"input": "SYNTHETIC"})

    def fail():
        raise RuntimeError("interrupted test")

    with pytest.raises(RuntimeError):
        cache.run("test", key, fail)
    assert read_json(tmp_path / "test" / key / "status.json")["status"] == "failed"
    assert cache.run("test", key, lambda: {"value": 1}) == {"value": 1}
    assert cache.run("test", key, fail) == {"value": 1}
    assert cache.last_cache_hit
    atomic_json(tmp_path / "test" / key / "result.json", {"corrupted": True})
    assert cache.run("test", key, lambda: {"value": 2}) == {"value": 2}
    assert not cache.last_cache_hit
    history = (tmp_path / "test" / key / "attempt_history.jsonl").read_text(encoding="utf-8")
    assert "interrupted test" in history


def test_preview_rejects_long_range_before_hashing_or_rendering(fake_pipeline, tmp_path, monkeypatch):
    from vtubeclip import pipeline

    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        render=False,
    )
    video = read_json(project / "video.json")
    video["duration_s"] = 300
    atomic_json(project / "video.json", video)

    def unexpected(*args, **kwargs):
        raise AssertionError("Oversized preview must be rejected before any source read or render")

    monkeypatch.setattr(pipeline, "file_sha256", unexpected)
    with pytest.raises(ValueError, match="120 detik"):
        pipeline.preview_clip(project, "clip_001", 0, 180)


def test_project_lock_and_streaming_hash(tmp_path):
    from filelock import FileLock

    lock = FileLock(str(tmp_path / ".project.lock"), timeout=0)
    with lock:
        with pytest.raises(RuntimeError, match="proses lain"):
            with project_lock(tmp_path):
                raise AssertionError("Must not acquire another writer")
    with project_lock(tmp_path):
        path = tmp_path / "SYNTHETIC.bin"
        path.write_bytes(b"x" * (2 * 1024**2 + 7))
        import hashlib

        assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_editorial_review_keeps_automatic_source_and_records_provenance(fake_pipeline, tmp_path):
    from vtubeclip.pipeline import save_editorial_review

    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        render=False,
    )
    automatic = [{"clip_id": "clip_001", "title_id": "SYNTHETIC original"}]
    atomic_json(project / "editorial.json", automatic)
    automatic_bytes = (project / "editorial.json").read_bytes()
    save_editorial_review(
        project,
        "clip_001",
        "SYNTHETIC title",
        "SYNTHETIC caption",
        "SYNTHETIC essence",
        evidence_segment_ids=["s0", "s1"],
        review_origin="assistant_review",
    )
    saved = read_json(project / "review.json")["editorial_edits"]["clip_001"]
    assert saved["review_origin"] == "assistant_review"
    assert saved["evidence_segment_ids"] == ["s0", "s1"]
    assert saved["automatic_editorial_hash"] == stable_hash(automatic[0])
    assert (project / "editorial.json").read_bytes() == automatic_bytes
    with pytest.raises(ValueError, match="inside the clip"):
        save_editorial_review(
            project,
            "clip_001",
            "Title",
            "Caption",
            "Essence",
            evidence_segment_ids=["s3"],
        )
    assert read_json(project / "review.json")["editorial_edits"]["clip_001"] == saved


def test_editorial_generation_uses_reviewed_japanese_without_changing_asr(
    fake_pipeline, tmp_path, monkeypatch
):
    from vtubeclip import editorial

    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        render=False,
    )
    raw = (project / "transcript.json").read_bytes()
    atomic_json(project / "review.json", {"transcript": {"s0": "SYNTHETIC corrected dialogue"}})
    observed = []

    def generate(transcript, *args, **kwargs):
        observed.append(transcript.segments[0].text_ja)
        return []

    monkeypatch.setattr(editorial, "generate_editorial", generate)
    actual_editorialize_project(project, Config(), creator_display_name="SYNTHETIC")
    assert observed == ["SYNTHETIC corrected dialogue"]
    assert (project / "transcript.json").read_bytes() == raw


@pytest.mark.parametrize("review_origin,expected_review", [("user", False), ("assistant_review", True)])
def test_editorial_export_compares_actual_dialogue_and_merges_review_evidence(
    fake_pipeline, tmp_path, monkeypatch, review_origin, expected_review
):
    from vtubeclip import export, pipeline

    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        render=False,
    )
    transcript = read_json(project / "transcript.json")
    selected = transcript["segments"][:3]
    record = {
        "clip_id": "clip_001",
        "title_id": "SYNTHETIC",
        "caption_id": "SYNTHETIC",
        "essence_id": "SYNTHETIC",
        "evidence_segment_ids": ["s0"],
        "source_segment_ids": ["s0", "s1", "s2"],
        "source_start_s": 0,
        "source_end_s": 30,
        "source_text_digest": stable_hash(
            [{"segment_id": s["segment_id"], "text_ja": s["text_ja"]} for s in selected]
        ),
        "needs_review": False,
    }
    atomic_json(project / "editorial.json", [record])
    pipeline.save_editorial_review(
        project,
        "clip_001",
        "Reviewed",
        "Caption",
        "Essence",
        evidence_segment_ids=["s1"],
        review_origin=review_origin,
    )
    review = read_json(project / "review.json")
    review["transcript"] = {"s0": selected[0]["text_ja"]}
    atomic_json(project / "review.json", review)
    captured = []

    def render(*args, **kwargs):
        captured.append(kwargs["editorial"])
        return {"status": "completed"}

    monkeypatch.setattr(export, "export_clip", render)
    pipeline.export_project(project)
    assert captured[-1]["evidence_segment_ids"] == ["s1"]
    assert captured[-1]["stale_warnings"] == []
    assert captured[-1]["needs_review"] is expected_review
    assert read_json(project / "editorial.json")[0]["needs_review"] is False
    review["transcript"]["s0"] = "SYNTHETIC changed dialogue"
    atomic_json(project / "review.json", review)
    pipeline.export_project(project)
    assert captured[-1]["stale_warnings"] == ["source_dialogue_corrected_since_editorial_generation"]
    assert captured[-1]["needs_review"] is True
    record["source_text_digest"] = stable_hash(
        [
            {
                "segment_id": s["segment_id"],
                "text_ja": review["transcript"].get(s["segment_id"], s["text_ja"]),
            }
            for s in selected
        ]
    )
    atomic_json(project / "editorial.json", [record])
    pipeline.export_project(project)
    assert "source_dialogue_corrected_since_editorial_generation" not in captured[-1]["stale_warnings"]


def test_analyze_false_stops_after_asr_without_llm(fake_pipeline, tmp_path, monkeypatch):
    import json

    import vtubeclip.llm as llm

    source, counts = fake_pipeline

    def no_llm(*args, **kwargs):
        raise AssertionError("analyze=False must not create an LLM client or run its preflight")

    monkeypatch.setattr(llm, "OllamaClient", no_llm)
    args = dict(permission_note="SYNTHETIC", permission_confirmed=True, render=False, analyze=False)
    with pytest.raises(ValueError, match="analyze=False"):
        process_video(source, Config(), tmp_path / "outputs", **args)
    assert counts["asr"] == 0
    project = process_video(source, Config(), tmp_path / "outputs", translate=False, **args)
    assert counts["asr"] == 1 and counts["summary"] == counts["highlights"] == 0
    assert (project / "transcript.json").is_file()
    assert not any((project / name).exists() for name in ("clips.json", "summary.json", "llm_model.json"))
    rows = (project / "runtime.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["stage"] for row in rows] == ["audio", "asr", "total"]
    assert read_json(tmp_path / "outputs" / "last_project.json") == {"project": str(project)}


def test_explicit_target_ids_need_no_selector_and_never_replace_clip_translations(fake_pipeline, tmp_path):
    from vtubeclip.pipeline import explicit_targets_dir

    source, counts = fake_pipeline
    args = dict(permission_note="SYNTHETIC", permission_confirmed=True, render=False)
    # No selection has run: the project has a transcript but no clips.json.
    project = process_video(source, Config(), tmp_path / "outputs", translate=False, analyze=False, **args)
    ids = [segment["segment_id"] for segment in read_json(project / "transcript.json")["segments"]]
    result = translate_project(project, mode="segment", target_ids=[ids[2], ids[0]])
    assert [item.segment_id for item in result.translations] == [ids[0], ids[2]]  # transcript order
    folder = explicit_targets_dir(project, [ids[0], ids[2]])
    saved = read_json(folder / "segment.json")
    assert [item["segment_id"] for item in saved["translations"]] == [ids[0], ids[2]]
    assert read_json(folder / "targets.json") == {
        "segment_ids": [ids[0], ids[2]],
        "modes": {"segment": {"glossary_path": None, "glossary_hash": None}},
    }
    assert [path.name for path in (project / "translations").iterdir()] == [folder.name]
    assert not (project / "translation_settings.json").exists() and counts["highlights"] == 0
    # Clip translations written afterwards stay byte-identical across an explicit-target run.
    process_video(source, Config(), tmp_path / "outputs", **args)
    clip_files = ("translations/context.json", "translation_settings.json")
    before = {name: (project / name).read_bytes() for name in clip_files}
    translate_project(project, mode="context", target_ids=[ids[5]])
    assert {name: (project / name).read_bytes() for name in clip_files} == before
    assert (explicit_targets_dir(project, [ids[5]]) / "context.json").is_file()
    for targets, message in (
        ([ids[0], "SYNTHETIC_missing"], "Unknown target"),
        ([ids[0], ids[0]], "Duplicate"),
        ([], "empty"),
    ):
        with pytest.raises(ValueError, match=message):
            translate_project(project, mode="segment", target_ids=targets)
    with pytest.raises(ValueError, match="all_segments"):
        translate_project(project, mode="segment", target_ids=[ids[0]], all_segments=True)


def test_translate_cli_reads_one_target_id_per_line(fake_pipeline, tmp_path):
    from typer.testing import CliRunner

    from vtubeclip.cli import app
    from vtubeclip.pipeline import explicit_targets_dir

    source, _ = fake_pipeline
    project = process_video(
        source,
        Config(),
        tmp_path / "outputs",
        permission_note="SYNTHETIC",
        permission_confirmed=True,
        translate=False,
        render=False,
        analyze=False,
    )
    ids = [segment["segment_id"] for segment in read_json(project / "transcript.json")["segments"]]
    targets = tmp_path / "SYNTHETIC_targets.txt"
    targets.write_text(f"{ids[4]}\n\n  {ids[1]}  \n", encoding="utf-8")
    command = ["translate", "--project", str(project), "--mode", "segment", "--targets", str(targets)]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    folder = explicit_targets_dir(project, [ids[1], ids[4]])
    assert read_json(folder / "targets.json")["segment_ids"] == [ids[1], ids[4]]
    assert str(folder / "segment.json") in result.output
    assert not (project / "translations" / "segment.json").exists()

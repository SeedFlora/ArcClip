"""Offline UI smoke test. No real video, model, or research result is used."""

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from vtubeclip.cache import atomic_json, file_sha256, read_json, stable_hash
from vtubeclip.schemas import Clip, Segment, Transcript, Translation, TranslationSet, Video


def test_app_starts_with_four_areas_and_does_not_run_pipeline_on_rerun(monkeypatch):
    def unexpected_inference(*args, **kwargs):
        raise AssertionError("UI startup/rerun must not invoke a model or render")

    for name in (
        "process_video",
        "translate_project",
        "export_project",
        "editorialize_project",
        "preview_clip",
    ):
        monkeypatch.setattr(f"vtubeclip.pipeline.{name}", unexpected_inference)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = ""
    app.run()
    assert not app.exception
    assert not app.error
    assert app.title[0].value == "VTubeClip Local"
    assert [tab.label for tab in app.tabs] == [
        "1. Import & Pengaturan",
        "2. Proses",
        "3. Review & Ekspor",
        "4. Research",
    ]
    assert next(button for button in app.button if button.label == "Proses video").disabled
    app.run()
    assert not app.exception
    assert not app.error


def synthetic_review_project(tmp_path):
    project = tmp_path / "SYNTHETIC_UI_PROJECT"
    project.mkdir()
    source = project / "SYNTHETIC_NOT_PLAYABLE.mp4"
    source.write_bytes(b"SYNTHETIC fixture bytes; not media or research data")
    video = Video(
        video_id="SYNTHETIC",
        source_sha256=file_sha256(source),
        source_path=str(source),
        duration_s=10,
        permission_note="Generated test fixture",
        permission_confirmed=True,
        width=320,
        height=180,
        frame_rate=25,
        synthetic=True,
    )
    transcript = Transcript(
        video_id="SYNTHETIC",
        duration_s=10,
        model="mock",
        synthetic=True,
        segments=[
            Segment(segment_id=f"s{i + 1}", start_s=i * 2, end_s=(i + 1) * 2, text_ja=f"合成テスト{i + 1}。")
            for i in range(3)
        ],
    )
    clip = Clip(
        clip_id="clip_001",
        title_en="SYNTHETIC UI fixture",
        start_segment_id="s1",
        end_segment_id="s2",
        evidence_segment_ids=["s1"],
        category="explanation",
        selection_reason="Generated synthetic fixture only",
        rubric_score=1,
        start_s=0,
        end_s=4,
        segment_ids=["s1", "s2"],
    )
    atomic_json(project / "video.json", video)
    atomic_json(project / "transcript.json", transcript)
    atomic_json(project / "clips.json", [clip])
    for mode in ("context", "segment"):
        translations = TranslationSet(
            mode=mode,
            model="mock",
            model_digest="synthetic",
            synthetic=True,
            translations=[
                Translation(segment_id=f"s{i + 1}", text_en=f"Automatic {mode} fixture {i + 1}.")
                for i in range(3)
            ],
        )
        atomic_json(project / "translations" / f"{mode}.json", translations)
    atomic_json(
        project / "review.json",
        {
            "clips": {
                "clip_001": {
                    "start_s": 0,
                    "end_s": 6,
                    "translations": {},
                    "reviewed_at_utc": "synthetic-test-only",
                }
            },
            "transcript": {},
            "translation_edits": {"context": {"clip_001": {"s1": "Human context correction."}}},
        },
    )
    originals = {
        name: (project / name).read_bytes()
        for name in (
            "clips.json",
            "transcript.json",
            "translations/context.json",
            "translations/segment.json",
        )
    }
    return project, originals


def test_saved_synthetic_project_review_preserves_bounds_and_separates_mode_edits(tmp_path, monkeypatch):
    """AppTest reads mocked media bytes; it does not claim video playback/inference."""

    def unexpected_inference(*args, **kwargs):
        raise AssertionError("Reviewing existing artifacts must not invoke a model or render")

    for name in (
        "process_video",
        "translate_project",
        "export_project",
        "editorialize_project",
        "preview_clip",
    ):
        monkeypatch.setattr(f"vtubeclip.pipeline.{name}", unexpected_inference)
    project, originals = synthetic_review_project(tmp_path)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    assert (
        next(box for box in app.selectbox if box.label == "Segmen akhir (snap ke akhir ujaran)").value == "s3"
    )
    rows = next(frame.value for frame in app.dataframe if "text_en" in frame.value.columns)
    assert list(rows["segment_id"]) == ["s1", "s2", "s3"]
    assert rows.iloc[0]["text_en"] == "Human context correction."
    next(button for button in app.button if button.label == "Simpan koreksi manusia terpisah").click().run()
    assert not app.exception and not app.error
    review = read_json(project / "review.json")
    assert review["translation_edits"]["context"]["clip_001"]["s1"] == "Human context correction."
    assert review["clips"]["clip_001"]["end_s"] == 6
    next(box for box in app.selectbox if box.label == "Subtitle otomatis").select("segment").run()
    assert not app.exception and not app.error
    rows = next(frame.value for frame in app.dataframe if "text_en" in frame.value.columns)
    assert rows.iloc[0]["text_en"] == "Automatic segment fixture 1."
    next(button for button in app.button if button.label == "Simpan koreksi manusia terpisah").click().run()
    assert not app.exception and not app.error
    review = read_json(project / "review.json")
    assert review["translation_edits"]["segment"]["clip_001"]["s1"] == "Automatic segment fixture 1."
    assert review["translation_edits"]["context"]["clip_001"]["s1"] == "Human context correction."
    assert review["clips"]["clip_001"]["end_s"] == 6
    assert all((project / name).read_bytes() == content for name, content in originals.items())


def test_completed_processing_updates_existing_project_path_widget(tmp_path, monkeypatch):
    old = tmp_path / "SYNTHETIC_OLD_PROJECT"
    new = tmp_path / "SYNTHETIC_NEW_PROJECT"
    old.mkdir()
    new.mkdir()
    calls = []

    def synthetic_process(**kwargs):
        calls.append(kwargs)
        return new

    monkeypatch.setattr("vtubeclip.pipeline.process_video", synthetic_process)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(old)
    app.session_state["input"] = {
        "input": "SYNTHETIC_NO_INFERENCE.mp4",
        "glossary": None,
        "creator_display_name": "Synthetic Creator attribution",
    }
    app.run()
    assert not app.exception and not app.error
    assert app.session_state["project_path"] == str(old)
    next(button for button in app.button if button.label == "Proses video").click().run()
    assert not app.exception and not app.error
    assert len(calls) == 1
    assert calls[0]["creator_display_name"] == "Synthetic Creator attribution"
    assert app.session_state["project"] == str(new)
    assert app.session_state["project_path"] == str(new)
    assert next(box for box in app.text_input if box.label == "Project untuk resume/review").value == str(new)
    app.run()
    assert not app.exception and not app.error
    assert app.session_state["project"] == str(new)
    assert len(calls) == 1


def test_large_preview_and_export_are_not_loaded_into_streamlit(tmp_path, monkeypatch):
    project, _originals = synthetic_review_project(tmp_path)
    preview = project / "SYNTHETIC_large_preview.mp4"
    preview.write_bytes(b"synthetic small placeholder; file size is mocked")
    export = project / "exports" / "context" / "clip_001"
    atomic_json(export / "quality_report.json", {"synthetic": True, "needs_review": True})
    subbed = export / "clip_subbed.mp4"
    subbed.write_bytes(b"synthetic small placeholder; file size is mocked")
    oversized = {preview, subbed}
    original_stat = Path.stat

    def synthetic_stat(path, *args, **kwargs):
        value = original_stat(path, *args, **kwargs)
        if path in oversized:
            fields = list(value)
            fields[6] = 201 * 1024**2
            return os.stat_result(fields)
        return value

    def unexpected_video(*args, **kwargs):
        raise AssertionError("Streamlit must not receive source/oversized video files")

    monkeypatch.setattr(Path, "stat", synthetic_stat)
    monkeypatch.setattr("streamlit.video", unexpected_video)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.session_state[f"preview:{project}:clip_001:0:6"] = str(preview)
    app.run()
    assert not app.exception and not app.error
    messages = [element.value for element in app.info if "pemutar video eksternal" in element.value]
    assert len(messages) == 2
    assert any(str(preview) in message for message in messages)
    assert any(str(subbed) in message for message in messages)


def synthetic_editorial(project, *, evidence=None, needs_review=False):
    """Posting fixture text is synthetic, never a real creator claim."""
    records = [
        {
            "clip_id": "clip_001",
            "title_id": "Judul cerita sintetis Creator",
            "caption_id": "Caption otomatis sintetis untuk uji antarmuka.",
            "essence_id": "Tokoh sintetis membahas masalah lalu memberi tanggapan.",
            "evidence_segment_ids": evidence or ["s1", "s2"],
            "creator_display_name": "Synthetic Creator attribution",
            "needs_review": needs_review,
            "review_note": "Ketidakpastian ASR sintetis." if needs_review else "",
            "draft": True,
            "synthetic": True,
        }
    ]
    atomic_json(project / "editorial.json", records)
    atomic_json(
        project / "editorial_settings.json",
        {"creator_display_name": "Synthetic Creator attribution"},
    )
    return records


def test_editorial_review_survives_mode_switch_and_subtitle_save(tmp_path, monkeypatch):
    def unexpected_inference(*args, **kwargs):
        raise AssertionError("Existing posting review must not run a model or render")

    for name in (
        "process_video",
        "translate_project",
        "export_project",
        "editorialize_project",
        "preview_clip",
    ):
        monkeypatch.setattr(f"vtubeclip.pipeline.{name}", unexpected_inference)
    project, originals = synthetic_review_project(tmp_path)
    records = synthetic_editorial(project)
    originals["editorial.json"] = (project / "editorial.json").read_bytes()
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    candidate = next(box for box in app.selectbox if box.label == "Kandidat klip")
    assert records[0]["title_id"] in candidate.options[0]
    assert (
        next(box for box in app.text_input if box.label == "Nama tampil kreator pada posting").value
        == "Synthetic Creator attribution"
    )
    next(box for box in app.text_input if box.label == "Judul klip (Indonesia)").set_value(
        "Judul koreksi manusia sintetis"
    )
    next(box for box in app.text_area if box.label == "Caption posting (Indonesia)").set_value(
        "Caption koreksi manusia sintetis."
    )
    next(box for box in app.text_area if box.label == "Inti cerita klip").set_value(
        "Inti cerita koreksi manusia sintetis."
    )
    next(button for button in app.button if button.label == "Simpan koreksi judul/caption").click().run()
    assert not app.exception and not app.error
    edits = read_json(project / "review.json")["editorial_edits"]["clip_001"]
    assert edits["title_id"] == "Judul koreksi manusia sintetis"
    assert edits["caption_id"] == "Caption koreksi manusia sintetis."
    assert edits["essence_id"] == "Inti cerita koreksi manusia sintetis."
    next(button for button in app.button if button.label == "Simpan koreksi manusia terpisah").click().run()
    assert not app.exception and not app.error
    next(box for box in app.selectbox if box.label == "Subtitle otomatis").select("segment").run()
    assert not app.exception and not app.error
    assert (
        next(box for box in app.text_input if box.label == "Judul klip (Indonesia)").value
        == "Judul koreksi manusia sintetis"
    )
    assert (
        next(box for box in app.text_area if box.label == "Caption posting (Indonesia)").value
        == "Caption koreksi manusia sintetis."
    )
    next(button for button in app.button if button.label == "Simpan koreksi manusia terpisah").click().run()
    assert not app.exception and not app.error
    review = read_json(project / "review.json")
    assert review["editorial_edits"]["clip_001"] == edits
    assert review["translation_edits"]["context"]["clip_001"]["s1"] == "Human context correction."
    assert review["translation_edits"]["segment"]["clip_001"]["s1"] == "Automatic segment fixture 1."
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    app.run()
    assert not app.exception and not app.error


def test_editorial_stale_evidence_and_uncertainty_are_visible(tmp_path):
    project, _ = synthetic_review_project(tmp_path)
    synthetic_editorial(project, needs_review=True)
    review = read_json(project / "review.json")
    review["clips"]["clip_001"]["start_s"] = 2
    atomic_json(project / "review.json", review)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    warnings = [element.value for element in app.warning]
    assert any("Ketidakpastian ASR sintetis" in text for text in warnings)
    assert any("Batas edit membuang evidence cerita" in text and "s1" in text for text in warnings)


def test_editorial_generation_uses_entered_attribution_only_on_button(tmp_path, monkeypatch):
    project, originals = synthetic_review_project(tmp_path)
    calls = []

    def synthetic_generate(value, *, creator_display_name=None, resume=True):
        calls.append((value, creator_display_name, resume))
        return synthetic_editorial(value)

    monkeypatch.setattr("vtubeclip.pipeline.editorialize_project", synthetic_generate)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error and not calls
    next(box for box in app.text_input if box.label == "Nama tampil kreator pada posting").set_value(
        "Synthetic creator alias"
    )
    next(
        button for button in app.button if button.label == "Generate judul, caption & inti cerita"
    ).click().run()
    assert not app.exception and not app.error
    assert calls == [(project, "Synthetic creator alias", True)]
    assert next(box for box in app.text_input if box.label == "Judul klip (Indonesia)").value
    app.run()
    assert not app.exception and not app.error
    assert len(calls) == 1
    assert all((project / name).read_bytes() == content for name, content in originals.items())


def test_export_offers_posting_sidecar_downloads(tmp_path):
    project, _ = synthetic_review_project(tmp_path)
    export = project / "exports" / "context" / "clip_001"
    atomic_json(export / "quality_report.json", {"synthetic": True, "needs_review": True})
    for name in ("title.txt", "caption.txt", "editorial.json", "posting.md"):
        (export / name).write_text("SYNTHETIC posting artifact", encoding="utf-8")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    labels = {element.proto.label for element in app.get("download_button")}
    assert {"title.txt", "caption.txt", "editorial.json", "posting.md"} <= labels


def test_reviewed_editorial_evidence_is_used_for_display_and_bounds_warning(tmp_path):
    project, _ = synthetic_review_project(tmp_path)
    synthetic_editorial(project, evidence=["s1", "s2"])
    review = read_json(project / "review.json")
    review["clips"]["clip_001"]["start_s"] = 2
    review["editorial_edits"] = {
        "clip_001": {
            "title_id": "Judul review sintetis",
            "caption_id": "Caption review sintetis.",
            "essence_id": "Inti review sintetis.",
            "evidence_segment_ids": ["s2", "s3"],
            "review_origin": "assistant_review",
        }
    }
    atomic_json(project / "review.json", review)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    evidence = next(item.value for item in app.caption if "Evidence:" in item.value)
    assert evidence.endswith("Evidence: s2, s3")
    assert not any("Batas edit membuang evidence cerita" in item.value for item in app.warning)
    next(box for box in app.text_area if box.label == "Caption posting (Indonesia)").set_value(
        "Caption review pengguna sintetis."
    )
    next(button for button in app.button if button.label == "Simpan koreksi judul/caption").click().run()
    assert not app.exception and not app.error
    review = read_json(project / "review.json")
    assert review["editorial_edits"]["clip_001"]["evidence_segment_ids"] == ["s2", "s3"]
    review["clips"]["clip_001"]["end_s"] = 4
    atomic_json(project / "review.json", review)
    app.run()
    assert not app.exception and not app.error
    warning = next(item.value for item in app.warning if "Batas edit membuang evidence cerita" in item.value)
    assert warning.endswith("s3")


def test_regenerated_editorial_warns_when_review_based_on_previous_draft(tmp_path):
    project, _ = synthetic_review_project(tmp_path)
    records = synthetic_editorial(project)
    review = read_json(project / "review.json")
    review["editorial_edits"] = {
        "clip_001": {
            "title_id": "Judul koreksi manusia sintetis",
            "caption_id": "Caption koreksi manusia sintetis.",
            "essence_id": "Inti koreksi manusia sintetis.",
            "automatic_editorial_hash": stable_hash(records[0]),
        }
    }
    atomic_json(project / "review.json", review)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15)
    app.session_state["project"] = str(project)
    app.run()
    assert not app.exception and not app.error
    assert not any("draft sebelumnya" in item.value for item in app.warning)
    records[0]["essence_id"] = "Inti draft regenerasi sintetis dengan dialog yang dikoreksi."
    atomic_json(project / "editorial.json", records)
    generated_content = (project / "editorial.json").read_bytes()
    app.run()
    assert not app.exception and not app.error
    assert any("draft sebelumnya" in item.value for item in app.warning)
    assert (
        next(box for box in app.text_input if box.label == "Judul klip (Indonesia)").value
        == "Judul koreksi manusia sintetis"
    )
    next(button for button in app.button if button.label == "Simpan koreksi judul/caption").click().run()
    assert not app.exception and not app.error
    assert not any("draft sebelumnya" in item.value for item in app.warning)
    assert (project / "editorial.json").read_bytes() == generated_content

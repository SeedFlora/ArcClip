"""Local API checks against labelled synthetic artifacts; no model inference."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from test_web_ui import _synthetic_project

from vtubeclip.cache import atomic_json, read_json, stable_hash
from vtubeclip.config import Config, LLMConfig
from vtubeclip.web import create_app
from vtubeclip.web_jobs import (
    ExportOptions,
    JobManager,
    ProcessOptions,
    TranslationOptions,
    export_with_options,
    process_config,
)


@pytest.fixture
def api(tmp_path):
    project, original = _synthetic_project(tmp_path)
    app = create_app(tmp_path, start_worker=False, include_synthetic=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, project, original, app.state.jobs


def test_catalog_grounded_statistics_and_reviewed_story(api):
    client, _, _, _ = api
    data = client.get("/api/dashboard").json()
    assert data["stats"]["video_count"] == data["stats"]["story_count"] == 1
    assert data["stats"]["source_duration_s"] == 90
    assert data["stats"]["analyzed_duration_s"] == 40
    assert data["stories"][0]["title"] == "Cerita sintetis sudah direview"
    assert data["stories"][0]["needs_review"]
    hidden = create_app(api[1].parent, start_worker=False)
    with TestClient(hidden, base_url="http://localhost") as normal:
        assert normal.get("/api/dashboard").json()["stats"]["video_count"] == 0


def test_api_runtime_omits_invalid_measurements_without_rewriting_jsonl(api):
    import json

    from test_runtime_metrics import invalid_scope_row

    client, project, _, _ = api
    path = project / "runtime.jsonl"
    content = json.dumps(invalid_scope_row()) + "\n"
    path.write_text(content, encoding="utf-8")
    before = path.stat().st_mtime_ns
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    runtime = client.get(f"/api/projects/{ident}").json()["runtime"][0]
    assert runtime["duration_s"] == 62.607 and runtime["model_load_s"] is None
    assert runtime["llm_metrics"]["requests_total"] is None
    assert runtime["metrics_integrity"]["original_measurements"]["llm_metrics.requests_total"] == -10
    assert path.read_text(encoding="utf-8") == content and path.stat().st_mtime_ns == before


def test_origin_and_artifact_boundaries(api):
    client, _, _, _ = api
    assert client.get("/api/health", headers={"host": "untrusted.example"}).status_code == 403
    assert (
        client.post("/api/jobs", json={}, headers={"origin": "https://untrusted.example"}).status_code == 403
    )
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    assert client.get(f"/api/projects/{ident}/files/config.json").status_code == 404
    assert client.get(f"/api/projects/{ident}/files/requirements-lock.txt").status_code == 404
    response = client.get(f"/api/projects/{ident}/source", headers={"Range": "bytes=0-31"})
    assert response.status_code == 206 and len(response.content) == 32
    assert client.get("/api/projects/not-a-known-id").status_code == 404


def test_invalid_import_does_not_enqueue_and_glossary_default_is_usable(api):
    client, project, _, _ = api
    response = client.post(
        "/api/jobs",
        json={
            "action": "process",
            "options": {
                "source_path": str(project / "missing.mp4"),
                "permission_confirmed": True,
            },
        },
    )
    assert response.status_code == 422
    assert client.get("/api/jobs").json()["jobs"] == []
    assert ProcessOptions(source_path="SYNTHETIC.mp4", permission_confirmed=True).mode.value == "context"
    assert TranslationOptions().mode.value == "context"
    # Optional original URL for posting attribution: trimmed, blank means not recorded.
    url = " https://example.invalid/watch?v=synthetic "
    assert (
        ProcessOptions(source_path="SYNTHETIC.mp4", permission_confirmed=True, source_url=url).source_url
        == url.strip()
    )
    assert (
        ProcessOptions(source_path="SYNTHETIC.mp4", permission_confirmed=True, source_url=" ").source_url
        is None
    )
    with pytest.raises(ValueError, match="URL video asli"):
        ProcessOptions(
            source_path="SYNTHETIC.mp4", permission_confirmed=True, source_url="javascript:alert(1)"
        )


def test_job_queue_cancel_and_retry_preserve_failed_record(api):
    client, _, _, manager = api
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    response = client.post("/api/jobs", json={"action": "editorial", "project_id": ident, "options": {}})
    assert response.status_code == 202
    job = response.json()["job"]
    record = manager._read(job["id"])
    record.update(status="failed", error="SYNTHETIC failure")
    manager._save(record)
    retried = client.post(f"/api/jobs/{job['id']}/retry", json={})
    assert retried.status_code == 202
    new_job = retried.json()["job"]
    assert new_job["id"] != job["id"] and new_job["status"] == "queued"
    cancelled = client.post(f"/api/jobs/{new_job['id']}/cancel", json={})
    assert cancelled.status_code == 200 and cancelled.json()["job"]["status"] == "cancelled"
    assert manager._read(job["id"])["status"] == "failed"


def test_cancel_cleanup_only_unloads_marked_owned_model(tmp_path, monkeypatch):
    from vtubeclip import web_jobs

    manager = JobManager(tmp_path)
    ident = "a" * 32
    marker = manager._path(ident, ".ownership.json")
    config = LLMConfig()
    requests = []
    loaded = True

    def transport(request):
        nonlocal loaded
        requests.append((request.method, request.url.path))
        if request.method == "POST":
            loaded = False
            return httpx.Response(200, json={"done": True})
        return httpx.Response(200, json={"models": [{"digest": "SYNTHETIC"}] if loaded else []})

    original_client = httpx.Client
    monkeypatch.setattr(
        web_jobs.httpx, "Client", lambda **kw: original_client(transport=httpx.MockTransport(transport))
    )
    atomic_json(marker, {"owned": False, "digest": "SYNTHETIC", "config": config.model_dump()})
    manager._cleanup_owned_model(ident)
    assert requests == []
    atomic_json(marker, {"owned": True, "digest": "SYNTHETIC", "config": config.model_dump()})
    manager._cleanup_owned_model(ident)
    assert requests.count(("POST", "/api/generate")) == 1
    assert read_json(marker)["owned"] is False
    assert read_json(marker)["cleanup_status"] == "released"


def test_preview_matches_current_reviewed_bounds(api):
    client, project, _, _ = api
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    clip_id = "clip-browser-test"
    relative = "previews/" + "a" * 20 + ".mp4"
    (project / "previews").mkdir()
    (project / relative).write_bytes(b"SYNTHETIC preview artifact")
    record_path = project / ".web" / "previews" / f"{stable_hash(clip_id)[:24]}.json"
    atomic_json(record_path, {"path": relative, "start_s": 10, "end_s": 45})
    assert client.get(f"/api/projects/{ident}").json()["clips"][0]["preview_url"] is None
    atomic_json(record_path, {"path": relative, "start_s": 10, "end_s": 50})
    assert client.get(f"/api/projects/{ident}").json()["clips"][0]["preview_url"]


def test_youtube_variant_catalog_has_sizes_urls_and_one_clip_count(api):
    client, project, _, _ = api
    folder = project / "exports" / "context_glossary" / "clip-browser-test"
    metadata = read_json(folder / "metadata.json")
    metadata["youtube_variants"] = {}
    for ident, width, height, font in (("landscape", 1920, 1080, 60), ("shorts", 1080, 1920, 72)):
        filename = f"youtube_{ident}.mp4"
        (folder / filename).write_bytes(b"SYNTHETIC not playable variant")
        metadata["youtube_variants"][ident] = {
            "status": "completed",
            "filename": filename,
            "width": width,
            "height": height,
            "frame_rate": 25,
            "subtitle_font_size": font,
        }
    atomic_json(folder / "metadata.json", metadata)
    dashboard = client.get("/api/dashboard").json()
    assert dashboard["stats"]["clip_count"] == dashboard["stats"]["video_count"] == 1
    assert dashboard["stats"]["ready_video_variant_count"] == 2
    variants = dashboard["stories"][0]["exports"][0]["formats"]
    assert {(item["id"], item["width"], item["height"]) for item in variants} == {
        ("landscape", 1920, 1080),
        ("shorts", 1080, 1920),
    }
    assert client.get(variants[1]["video_url"], headers={"Range": "bytes=0-3"}).status_code == 206
    metadata["youtube_variants"]["shorts"]["filename"] = "../../outside.mp4"
    atomic_json(folder / "metadata.json", metadata)
    exports = client.get("/api/dashboard").json()["stories"][0]["exports"][0]
    assert len(exports["formats"]) == 1
    assert not any(item["name"] == "youtube_shorts.mp4" for item in exports["files"])


def test_workspace_hashes_effective_transcript_once_for_all_clips_and_modes(api, monkeypatch):
    from copy import deepcopy

    from vtubeclip import web
    from vtubeclip.schemas import Transcript

    _, project, _, _ = api
    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    clip = read_json(project / "clips.json")[0]
    template = read_json(project / "exports" / "context_glossary" / clip["clip_id"] / "metadata.json")
    clips = []
    for i in range(8):
        current = {**clip, "clip_id": f"clip-count-test-{i}"}
        clips.append(current)
        for mode in ("context", "context_glossary"):
            folder = project / "exports" / mode / current["clip_id"]
            folder.mkdir(parents=True)
            (folder / "clip_subbed.mp4").write_bytes(b"SYNTHETIC provenance fixture only")
            metadata = deepcopy(template)
            metadata["clip"] = current
            metadata["transcript_provenance"] = {"artifact_hash": stable_hash(transcript)}
            atomic_json(folder / "metadata.json", metadata)
    atomic_json(project / "clips.json", clips)
    counts = {"transcript_reads": 0, "config_reads": 0, "transcript_hashes": 0}
    actual_json, actual_hash = web._json, web.stable_hash

    def counted_json(path, *args):
        if path.name == "transcript.json":
            counts["transcript_reads"] += 1
        if path.name == "config.json":
            counts["config_reads"] += 1
        return actual_json(path, *args)

    def counted_hash(value):
        if isinstance(value, Transcript):
            counts["transcript_hashes"] += 1
        return actual_hash(value)

    monkeypatch.setattr(web, "_json", counted_json)
    monkeypatch.setattr(web, "stable_hash", counted_hash)
    detail = web.ProjectStore(project.parent, include_synthetic=True).detail(project)
    exports = [export for item in detail["clips"] for export in item["exports"]]
    assert len(exports) == 16 and not any(export["stale"] for export in exports)
    assert counts == {"transcript_reads": 1, "config_reads": 1, "transcript_hashes": 1}


def test_workspace_provenance_refreshes_after_every_transcript_and_review_edit(api):
    from vtubeclip.schemas import Transcript
    from vtubeclip.web import ProjectStore

    _, project, _, _ = api
    store = ProjectStore(project.parent, include_synthetic=True)
    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
    path = project / "exports" / "context_glossary" / "clip-browser-test" / "metadata.json"
    metadata = read_json(path)
    metadata["transcript_provenance"] = {"artifact_hash": stable_hash(transcript)}
    atomic_json(path, metadata)

    def exported():
        return store.detail(project)["clips"][0]["exports"][0]

    assert not exported()["stale"]
    review = read_json(project / "review.json")
    review["transcript"]["s1"] = "SYNTHETIC reviewed Japanese correction"
    atomic_json(project / "review.json", review)
    assert exported()["stale"]
    corrected = transcript.model_copy(
        update={
            "segments": [
                segment.model_copy(
                    update={"text_ja": review["transcript"].get(segment.segment_id, segment.text_ja)}
                )
                for segment in transcript.segments
            ]
        }
    )
    metadata["transcript_provenance"]["artifact_hash"] = stable_hash(corrected)
    atomic_json(path, metadata)
    assert not exported()["stale"]
    raw = read_json(project / "transcript.json")
    raw["segments"][1]["text_ja"] = "SYNTHETIC changed automatic Japanese"
    atomic_json(project / "transcript.json", raw)
    assert exported()["stale"]
    atomic_json(project / "transcript.json", transcript)
    assert not exported()["stale"]
    review["transcript"] = {}
    atomic_json(project / "review.json", review)
    assert exported()["stale"]
    # A source URL recorded after the export makes its posting files outdated.
    url_warning = "URL sumber berubah; export ulang untuk memperbarui file posting."
    assert url_warning not in exported()["stale_warnings"]
    video = read_json(project / "video.json")
    atomic_json(project / "video.json", {**video, "source_url": "https://example.invalid/watch?v=synthetic"})
    assert url_warning in exported()["stale_warnings"]
    metadata["video"] = {**video, "source_url": " https://example.invalid/watch?v=synthetic "}
    atomic_json(path, metadata)
    assert url_warning not in exported()["stale_warnings"]


def test_process_job_forwards_original_source_url(tmp_path, monkeypatch):
    from vtubeclip import llm, web_jobs

    monkeypatch.setattr(llm, "OllamaClient", llm.OllamaClient)  # run_job swaps the client class
    captured = {}

    def fake_process_video(source, config, output_root, **kwargs):  # no media, no model
        captured.update(kwargs)
        project = Path(output_root) / "video_SYNTHETIC"
        project.mkdir(parents=True, exist_ok=True)
        return project

    monkeypatch.setattr("vtubeclip.pipeline.process_video", fake_process_video)
    record = tmp_path / "job.json"
    options = {
        "source_path": "SYNTHETIC.mp4",
        "permission_confirmed": True,
        "source_url": " https://example.invalid/watch?v=synthetic ",
    }
    atomic_json(record, {"action": "process", "output_root": str(tmp_path / "out"), "options": options})
    assert web_jobs.run_job(record) == 0
    assert captured["source_url"] == "https://example.invalid/watch?v=synthetic"


def test_cached_thumbnail_uses_current_reviewed_bounds_without_catalog_build(api, monkeypatch):
    from vtubeclip.web import ProjectStore

    client, project, _, _ = api
    ident = client.get("/api/projects").json()["projects"][0]["id"]

    def unexpected_detail(*args, **kwargs):
        raise AssertionError("Cached thumbnail must not build full project/export metadata")

    monkeypatch.setattr(ProjectStore, "detail", unexpected_detail)
    url = f"/api/projects/{ident}/thumbnail?clip_id=clip-browser-test"
    initial = client.get(url)
    assert initial.status_code == 200 and initial.headers["content-type"] == "image/jpeg"
    source = read_json(project / "video.json")["source_sha256"]
    key = stable_hash({"source": source, "at": 35.0, "width": 640, "version": 1})[:24]
    expected = project / ".web" / "thumbnails" / f"{key}.jpg"
    expected.write_bytes(initial.content)
    review = read_json(project / "review.json")
    review["clips"]["clip-browser-test"] = {"start_s": 30, "end_s": 50}
    atomic_json(project / "review.json", review)
    assert client.get(url).content == expected.read_bytes()
    review["clips"]["clip-browser-test"]["end_s"] = 500
    atomic_json(project / "review.json", review)
    assert client.get(url).status_code == 404


def test_export_settings_are_validated_and_saved_in_project_lock(api, monkeypatch):
    _, project, _, _ = api
    called = []

    def render(project_path, config, **kwargs):
        assert read_json(project_path / "config.json")["youtube"]["landscape_font_size"] == 80
        called.append((config.youtube.formats, config.youtube.shorts_font_size, kwargs))
        return []

    monkeypatch.setattr("vtubeclip.pipeline._export_project", render)
    export_with_options(project, ExportOptions(subtitle_font_size=80, render_formats="shorts"))
    assert called == [(["shorts"], 96, {"mode": ExportOptions().mode, "resume": True})]
    config = Config.model_validate(read_json(project / "config.json"))
    config.research = True
    atomic_json(project / "config.json", config)
    frozen = (project / "config.json").read_bytes()
    with pytest.raises(ValueError, match="dibekukan"):
        export_with_options(project, ExportOptions(subtitle_font_size=60))
    assert (project / "config.json").read_bytes() == frozen and len(called) == 1


@pytest.mark.parametrize(
    "options", [{"subtitle_font_size": 1}, {"subtitle_font_size": 101}, {"render_formats": "fake"}]
)
def test_invalid_export_settings_cannot_enqueue(api, options):
    client, _, _, _ = api
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    response = client.post("/api/jobs", json={"action": "export", "project_id": ident, "options": options})
    assert response.status_code == 422
    assert client.get("/api/jobs").json()["jobs"] == []


def test_dashboard_deduplicates_sources_and_unions_overlapping_analysis(api):
    import shutil

    client, project, _, _ = api
    second = project.with_name("video_SYNTHETIC_OVERLAP")
    shutil.copytree(project, second)
    atomic_json(second / "sampling.json", {"start_s": 30, "end_s": 80, "duration_s": 50})
    data = client.get("/api/dashboard").json()
    assert data["stats"]["video_count"] == 1
    assert data["stats"]["analysis_count"] == 2
    assert data["stats"]["clip_count"] == data["stats"]["story_count"] == 1
    assert data["stats"]["source_duration_s"] == 90
    assert data["stats"]["analyzed_duration_s"] == 70
    assert ProcessOptions(source_path="synthetic.mp4", permission_confirmed=True, top_k=12).top_k == 12


def test_transcript_coverage_does_not_claim_story_selection_completed(api):
    client, project, _, _ = api
    ident = client.get("/api/projects").json()["projects"][0]["id"]
    detail = client.get(f"/api/projects/{ident}").json()
    assert detail["analyzed_duration_s"] == 40
    assert detail["story_selection_status"] == "not_run"
    clips = read_json(project / "clips.json")
    clips[0]["selection_mode"] = "llm_partial"
    atomic_json(project / "clips.json", clips)
    atomic_json(project / "status" / "highlights.json", {"stage": "highlights", "status": "completed"})
    assert client.get(f"/api/projects/{ident}").json()["story_selection_status"] == "partial"
    clips[0]["selection_mode"] = "assistant_curated_from_asr"
    atomic_json(project / "clips.json", clips)
    detail = client.get(f"/api/projects/{ident}").json()
    assert detail["story_selection_status"] == "curated"
    assert detail["clips"][0]["rubric_score_evaluated"] is False
    assert detail["clips"][0]["needs_review"] is True
    assert detail["analyzed_duration_s"] == 40


@pytest.mark.parametrize(
    "options",
    [
        {"llm_model": "https://remote/model"},
        {"llm_model": "qwen3:cloud"},
        {"llm_model": "bad model name"},
        {"llm_model": "a" * 129},
        {"llm_device": "cuda"},
    ],
)
def test_invalid_import_model_and_device_cannot_enqueue(api, options):
    client, project, _, _ = api
    response = client.post(
        "/api/jobs",
        json={
            "action": "process",
            "options": {
                "source_path": str(project / "SYNTHETIC_NOT_PLAYABLE.mp4"),
                "permission_confirmed": True,
                **options,
            },
        },
    )
    assert response.status_code == 422
    assert client.get("/api/jobs").json()["jobs"] == []


def test_new_import_model_cpu_choice_is_explicit_and_research_remains_frozen(monkeypatch):
    original = Config()
    monkeypatch.setattr("vtubeclip.config.load_config", lambda profile: original.model_copy(deep=True))
    defaults = ProcessOptions(source_path="SYNTHETIC.mp4", permission_confirmed=True)
    normal = process_config(defaults)
    assert normal.llm.model == original.llm.model == "qwen3:8b"
    assert normal.llm.num_gpu is None
    chosen = process_config(defaults.model_copy(update={"llm_model": "qwen3:4b", "llm_device": "cpu"}))
    assert chosen.llm.model == "qwen3:4b" and chosen.llm.num_gpu == 0
    assert original.llm.model == "qwen3:8b" and original.llm.num_gpu is None
    research = Config(research=True)
    monkeypatch.setattr("vtubeclip.config.load_config", lambda profile: research.model_copy(deep=True))
    with pytest.raises(ValueError, match="dibekukan"):
        process_config(defaults.model_copy(update={"llm_model": "qwen3:4b"}))
    with pytest.raises(ValueError, match="dibekukan"):
        process_config(defaults.model_copy(update={"llm_device": "cpu"}))

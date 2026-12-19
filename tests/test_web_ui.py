"""Opt-in real Chromium checks against an isolated labelled synthetic catalog.

These checks exercise the browser and local HTTP server. They never run models,
modify the user's project, or claim that synthetic fixture bytes are playable.
Run after building frontend/dist: pytest --run-browser tests/test_web_ui.py -q.
"""

from __future__ import annotations

import re
import socket
import threading
import time
from pathlib import Path

import pytest

from vtubeclip.cache import atomic_json, file_sha256, read_json, stable_hash
from vtubeclip.config import ROOT, Config
from vtubeclip.editorial import EditorialRecord
from vtubeclip.schemas import Clip, Segment, Summary, Transcript, TranslationSet, Video

pytestmark = pytest.mark.browser

PROJECT_ID = "video_SYNTHETIC_BROWSER"
CLIP_ID = "clip-browser-test"


def _synthetic_project(output_root: Path) -> tuple[Path, dict[str, bytes]]:
    """A reviewable story fixture, explicitly excluded by the normal catalog."""
    project = output_root / PROJECT_ID
    project.mkdir(parents=True)
    source = project / "SYNTHETIC_NOT_PLAYABLE.mp4"
    source.write_bytes(b"SYNTHETIC browser range fixture; not research media" * 20)
    video = Video(
        video_id=PROJECT_ID,
        source_sha256=file_sha256(source),
        source_path=str(source),
        title="SYNTHETIC browser catalog",
        creator="Synthetic creator",
        duration_s=90,
        permission_note="Generated synthetic browser fixture only",
        permission_confirmed=True,
        width=320,
        height=180,
        frame_rate=25,
        synthetic=True,
    )
    transcript = Transcript(
        video_id=PROJECT_ID,
        duration_s=90,
        model="synthetic-mock",
        model_digest="synthetic",
        synthetic=True,
        segments=[
            Segment(
                segment_id=f"s{i + 1}", start_s=10 + i * 10, end_s=20 + i * 10, text_ja=f"合成テスト{i + 1}。"
            )
            for i in range(4)
        ],
    )
    clip = Clip(
        clip_id=CLIP_ID,
        title_en="SYNTHETIC question and reaction",
        start_segment_id="s1",
        end_segment_id="s4",
        evidence_segment_ids=["s1", "s4"],
        category="reaction_dialogue",
        selection_reason="SYNTHETIC beginning and reaction for software testing",
        essence_en="A synthetic question gets a synthetic reaction",
        setup_segment_id="s1",
        payoff_segment_id="s4",
        completeness_note="All fixture utterances are present",
        rubric_score=4,
        start_s=10,
        end_s=50,
        segment_ids=["s1", "s2", "s3", "s4"],
    )
    editorial = EditorialRecord(
        clip_id=CLIP_ID,
        creator="Synthetic creator",
        creator_display_name="Synthetic creator",
        title_id="Cerita sintetis untuk uji browser",
        caption_id="Caption sintetis untuk memastikan editor menyimpan perubahan dengan benar.",
        essence_id="Pertanyaan dan reaksi sintetis untuk uji perangkat lunak.",
        evidence_segment_ids=["s1", "s4"],
        needs_review=True,
        review_note="Synthetic fixture uncertainty must stay visible",
        model="synthetic-mock",
        model_digest="synthetic",
        source_asr_digest="synthetic",
        source_segment_ids=clip.segment_ids,
        source_start_s=10,
        source_end_s=50,
        synthetic=True,
    )
    atomic_json(project / "video.json", video)
    atomic_json(project / "transcript.json", transcript)
    atomic_json(project / "clips.json", [clip])
    atomic_json(project / "config.json", Config())
    atomic_json(project / "editorial.json", [editorial])
    atomic_json(project / "editorial_settings.json", {"creator_display_name": "Synthetic creator"})
    atomic_json(project / "sampling.json", {"start_s": 10, "end_s": 50, "duration_s": 40})
    atomic_json(
        project / "summary.json",
        Summary(
            title_en="Synthetic story summary",
            points=[{"text_en": "Synthetic core event", "evidence_segment_ids": ["s1", "s4"]}],
        ),
    )
    atomic_json(
        project / "translations" / "context_glossary.json",
        TranslationSet(
            mode="context_glossary",
            model="synthetic-mock",
            model_digest="synthetic",
            synthetic=True,
            translations=[
                {"segment_id": sid, "text_en": f"Synthetic subtitle {sid}."} for sid in clip.segment_ids
            ],
        ),
    )
    atomic_json(
        project / "review.json",
        {
            "clips": {},
            "transcript": {},
            "editorial_edits": {
                CLIP_ID: {
                    "title_id": "Cerita sintetis sudah direview",
                    "caption_id": "Caption review sintetis tetap terpisah dari draft otomatis.",
                    "essence_id": "Inti cerita sintetis yang sudah direview.",
                    "evidence_segment_ids": ["s1", "s4"],
                    "review_origin": "user",
                    "automatic_editorial_hash": stable_hash(editorial.model_dump(mode="json")),
                    "reviewed_at_utc": "2026-01-01T00:00:00+00:00",
                }
            },
        },
    )
    export = project / "exports" / "context_glossary" / CLIP_ID
    export.mkdir(parents=True)
    (export / "clip_subbed.mp4").write_bytes(source.read_bytes())
    (export / "title.txt").write_text("SYNTHETIC title download", encoding="utf-8")
    (export / "caption.txt").write_text("SYNTHETIC caption download", encoding="utf-8")
    (export / "posting.md").write_text("# SYNTHETIC posting download\n", encoding="utf-8")
    variants = {}
    for ident, width, height, font in (("landscape", 1920, 1080, 60), ("shorts", 1080, 1920, 72)):
        filename = f"youtube_{ident}.mp4"
        (export / filename).write_bytes(source.read_bytes())
        variants[ident] = {
            "status": "completed",
            "filename": filename,
            "width": width,
            "height": height,
            "frame_rate": 25,
            "aspect_ratio": "16:9" if ident == "landscape" else "9:16",
            "subtitle_font_size": font,
            "needs_review": True,
        }
    posting = read_json(project / "review.json")["editorial_edits"][CLIP_ID]
    atomic_json(
        export / "metadata.json",
        {
            "status": "completed",
            "clip": clip.model_dump(mode="json"),
            "synthetic": True,
            "editorial": posting,
            "youtube_variants": variants,
        },
    )
    # Tiny labelled fixture posters bypass FFmpeg: fixture bytes are not media.
    from PIL import Image

    thumbnails = project / ".web" / "thumbnails"
    thumbnails.mkdir(parents=True)
    for at in (25, 15.0):
        key = stable_hash({"source": video.source_sha256, "at": at, "width": 640, "version": 1})[:24]
        Image.new("RGB", (32, 18), (35, 48, 64)).save(thumbnails / f"{key}.jpg")
    originals = {
        name: (project / name).read_bytes()
        for name in ("clips.json", "transcript.json", "editorial.json", "translations/context_glossary.json")
    }
    return project, originals


@pytest.fixture
def local_browser_server(tmp_path, monkeypatch):
    import uvicorn

    from vtubeclip.web import create_app

    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        pytest.fail("Build frontend/dist before running --run-browser")

    def forbidden_inference(*args, **kwargs):
        pytest.fail("Browser startup, navigation, and edits must not run models or render")

    for name in (
        "process_video",
        "translate_project",
        "editorialize_project",
        "export_project",
        "preview_clip",
    ):
        monkeypatch.setattr(f"vtubeclip.pipeline.{name}", forbidden_inference)
    output_root = tmp_path / "outputs"
    project, originals = _synthetic_project(output_root)
    app = create_app(
        output_root=output_root,
        frontend_dist=ROOT / "frontend" / "dist",
        start_worker=False,
        include_synthetic=True,
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "Local browser fixture server did not start"
    yield f"http://127.0.0.1:{port}", project, originals
    server.should_exit = True
    thread.join(timeout=5)
    listener.close()
    assert not thread.is_alive(), "Local browser fixture server did not shut down"


@pytest.fixture
def browser_page():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page = context.new_page()
        page.route(
            "**/api/system",
            lambda route: route.fulfill(
                json={
                    "application": "SYNTHETIC browser system fixture",
                    "version": "synthetic",
                    "profiles": ["laptop", "cpu"],
                    "models": {"asr": "synthetic-mock", "llm": "qwen3:8b"},
                    "ffmpeg_available": True,
                    "ollama": {
                        "available": True,
                        "models": [
                            {"name": "qwen3:4b"},
                            {"name": "qwen3:1.7b"},
                            {"name": "synthetic:cloud", "remote_host": "https://SYNTHETIC.invalid"},
                        ],
                        "loaded_models": [],
                        "error": None,
                    },
                    "storage": {"outputs_path": "SYNTHETIC", "project_count": 1},
                    "constraints": {"max_top_k": 12, "min_clip_s": 30, "max_clip_s": 90},
                    "local_only": True,
                }
            ),
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        yield page, errors
        context.close()
        browser.close()


def test_dashboard_navigation_and_import_validation(local_browser_server, browser_page):
    from playwright.sync_api import expect

    base_url, project, originals = local_browser_server
    page, errors = browser_page
    page.goto(base_url)
    expect(page.get_by_test_id("app-shell")).to_be_visible()
    expect(page.get_by_test_id("dashboard-stats")).to_be_visible()
    expect(page.get_by_text("Cerita sintetis sudah direview", exact=True).first).to_be_visible()
    dashboard = page.request.get(f"{base_url}/api/dashboard").json()
    assert dashboard["stats"]["video_count"] == 1
    assert dashboard["stats"]["clip_count"] == 1
    assert dashboard["stats"]["source_duration_s"] == 90
    assert dashboard["stats"]["analyzed_duration_s"] == 40
    assert dashboard["stories"][0]["needs_review"] is True
    for label in ("Video Library", "Cerita & Klip", "Aktivitas", "Pengaturan", "Dashboard"):
        page.get_by_role("navigation").get_by_role("button", name=label).click()
        expect(page.get_by_test_id("app-shell")).to_be_visible()
    page.get_by_role("button", name="Import video", exact=True).first.click()
    dialog = page.get_by_role("dialog", name="Import video lokal")
    expect(dialog).to_be_visible()
    start = dialog.get_by_role("button", name="Mulai analisis", exact=True)
    expect(start).to_be_disabled()
    dialog.get_by_label("Lokasi file video").fill(str(project / "missing-video.mp4"))
    dialog.get_by_label("Nama kreator", exact=True).fill("Synthetic creator")
    dialog.get_by_label("Catatan izin").fill("SYNTHETIC test permission")
    dialog.get_by_label("Saya memiliki izin menggunakan video ini").check()
    start.click()
    expect(dialog.get_by_role("alert")).to_be_visible()
    assert page.request.get(f"{base_url}/api/dashboard").json()["jobs"] == []
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    assert errors == []


def test_editor_save_download_range_and_mobile(local_browser_server, browser_page, tmp_path):
    from playwright.sync_api import expect

    base_url, project, originals = local_browser_server
    page, errors = browser_page
    page.goto(base_url)
    page.get_by_role("button", name="Lanjutkan review", exact=True).click()
    expect(page.get_by_test_id("project-detail")).to_be_visible()
    editor = page.get_by_test_id("clip-editor")
    expect(editor).to_be_visible()
    title = "Judul uji browser sudah diperbarui"
    caption = "Caption baru uji browser disimpan tanpa mengubah draft, subtitle, atau video."
    essence = "Satu cerita sintetis yang jelas untuk menguji formulir editor."
    editor.get_by_label("Judul posting").fill(title)
    editor.get_by_label("Caption posting").fill(caption)
    editor.get_by_label("Inti cerita").fill(essence)
    with page.expect_response(
        lambda response: response.request.method == "PUT" and response.url.endswith("/editorial")
    ) as saved:
        editor.get_by_role("button", name="Simpan cerita & caption", exact=True).click()
    assert saved.value.status == 200
    expect(editor.get_by_label("Judul posting")).to_have_value(title)
    # The copy action carries the same source attribution as caption.txt and posting.md.
    page.evaluate("navigator.clipboard.writeText = async (text) => { window.__copied = text; }")
    editor.get_by_role("button", name="Salin posting", exact=True).click()
    page.wait_for_function("window.__copied !== undefined")
    copied = page.evaluate("window.__copied")
    source_stem = Path(read_json(project / "video.json")["source_path"]).stem
    assert copied.startswith(f"{title}\n\nSumber asli: {source_stem} ")
    assert "URL video asli: BELUM TERCATAT" in copied and copied.endswith(f"\n\n{caption}")
    review = read_json(project / "review.json")["editorial_edits"][CLIP_ID]
    assert (review["title_id"], review["caption_id"], review["essence_id"]) == (title, caption, essence)
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    project_id = page.request.get(f"{base_url}/api/dashboard").json()["projects"][0]["id"]
    detail = page.request.get(f"{base_url}/api/projects/{project_id}").json()
    assert detail["clips"][0]["title"] == title
    assert detail["clips"][0]["needs_review"] is True
    video_url = detail["clips"][0]["exports"][0]["video_url"]
    response = page.request.get(f"{base_url}{video_url}", headers={"Range": "bytes=0-31"})
    assert response.status == 206
    assert len(response.body()) == 32
    assert response.headers["content-range"].startswith("bytes 0-31/")
    posting = next(item for item in detail["clips"][0]["exports"][0]["files"] if item["name"] == "posting.md")
    response = page.request.get(f"{base_url}{posting['url']}")
    assert response.status == 200
    assert "attachment" in response.headers.get("content-disposition", "")
    assert response.body().decode().replace("\r\n", "\n") == "# SYNTHETIC posting download\n"
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="Buka navigasi", exact=True).click()
    page.get_by_role("navigation").get_by_role("button", name="Dashboard", exact=True).click()
    expect(page.get_by_test_id("dashboard-stats")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    page.screenshot(path=str(tmp_path / "SYNTHETIC-mobile.png"), full_page=True)
    assert errors == []


def test_reopen_another_clip_cancels_old_refresh_without_waiting_for_poll(local_browser_server, browser_page):
    from playwright.sync_api import expect

    base_url, project, _ = local_browser_server
    page, errors = browser_page
    second_id = "clip-browser-second"
    second_title = "Cerita sintetis kedua untuk uji navigasi"
    clips = read_json(project / "clips.json")
    clips.append(
        {
            **clips[0],
            "clip_id": second_id,
            "title_en": "SYNTHETIC second story",
            "start_s": 20,
            "start_segment_id": "s2",
            "setup_segment_id": "s2",
            "segment_ids": ["s2", "s3", "s4"],
            "evidence_segment_ids": ["s2", "s4"],
        }
    )
    atomic_json(project / "clips.json", clips)
    editorial = read_json(project / "editorial.json")
    editorial.append(
        {
            **editorial[0],
            "clip_id": second_id,
            "title_id": second_title,
            "source_start_s": 20,
            "source_segment_ids": ["s2", "s3", "s4"],
            "evidence_segment_ids": ["s2", "s4"],
        }
    )
    atomic_json(project / "editorial.json", editorial)
    originals = {
        name: (project / name).read_bytes()
        for name in ("clips.json", "transcript.json", "editorial.json", "review.json")
    }
    detail_url = f"{base_url}/api/projects/{stable_hash({'project_folder': project.name})[:24]}"
    # Isolate navigation from polling: reopening must fetch immediately even
    # when the normal six-second interval never fires.
    page.add_init_script(
        """const originalSetInterval = window.setInterval;
        window.setInterval = (handler, delay, ...args) => delay === 6000
          ? 0 : originalSetInterval(handler, delay, ...args);"""
    )
    held_refresh = []
    requests = []
    failures = []

    def project_request(route):
        requests.append(route.request)
        if len(requests) == 2:
            held_refresh.append(route)
        else:
            route.continue_()

    page.route(re.compile(rf"^{re.escape(detail_url)}$"), project_request)
    page.on("requestfailed", lambda request: failures.append((request.url, request.failure)))
    page.goto(base_url)
    page.get_by_role("button", name="Lanjutkan review", exact=True).click()
    expect(page.get_by_test_id("clip-editor")).to_be_visible(timeout=3000)
    with page.expect_request(lambda request: request.url == detail_url):
        page.get_by_role("button", name="Refresh data", exact=True).click()
    page.get_by_role("button", name="Refresh data", exact=True).click()
    assert len(held_refresh) == 1
    page.get_by_role("button", name="Kembali ke Cerita & Klip", exact=True).click()
    card = page.locator(".story-card").filter(has=page.get_by_role("heading", name=second_title, exact=True))
    with page.expect_request(lambda request: request.url == detail_url):
        card.get_by_role("button", name="Review klip", exact=True).click()
    expect(page.get_by_test_id("clip-editor")).to_be_visible(timeout=3000)
    expect(page.get_by_label("Judul posting", exact=True)).to_have_value(second_title)
    page.evaluate(
        "hash => { location.hash = hash; }",
        f"project/{detail_url.rsplit('/', 1)[-1]}/{CLIP_ID}",
    )
    expect(page.get_by_label("Judul posting", exact=True)).to_have_value("Cerita sintetis sudah direview")
    expect(page.get_by_test_id("project-detail")).to_be_visible()
    assert len(requests) == 3, "Repeated refreshes must share one project request"
    assert (detail_url, "net::ERR_ABORTED") in failures
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    assert errors == []


def test_activity_shows_failure_retry_and_cancel_without_worker(local_browser_server, browser_page):
    from playwright.sync_api import expect

    base_url, project, _ = local_browser_server
    page, errors = browser_page
    project_id = page.request.get(f"{base_url}/api/dashboard").json()["projects"][0]["id"]
    submitted = page.request.post(
        f"{base_url}/api/jobs", data={"action": "editorial", "project_id": project_id, "options": {}}
    )
    assert submitted.status == 202
    job = submitted.json()["job"]
    job_path = project.parent / ".web" / "jobs" / f"{job['id']}.json"
    record = read_json(job_path)
    record.update(
        status="failed",
        message="SYNTHETIC deliberate browser fixture failure",
        error="SYNTHETIC model unavailable; no inference was attempted",
        finished_at="2026-01-01T00:00:00+00:00",
    )
    atomic_json(job_path, record)
    page.goto(base_url)
    page.get_by_role("button", name="Aktivitas", exact=True).click()
    expect(page.get_by_text(record["error"], exact=True)).to_be_visible()
    with page.expect_response(lambda response: response.url.endswith("/retry")) as retried:
        page.get_by_role("button", name="Coba lagi", exact=True).first.click()
    assert retried.value.status == 202
    retried_id = retried.value.json()["job"]["id"]
    with page.expect_response(lambda response: response.url.endswith(f"/{retried_id}/cancel")) as cancelled:
        page.get_by_role("button", name="Batalkan", exact=True).first.click()
    assert cancelled.value.status == 200
    assert cancelled.value.json()["job"]["status"] == "cancelled"
    assert read_json(job_path)["status"] == "failed"
    assert errors == []


def test_generate_and_preview_buttons_submit_valid_action_options(local_browser_server, browser_page):
    from playwright.sync_api import expect

    base_url, project, originals = local_browser_server
    page, errors = browser_page
    page.goto(base_url)
    page.get_by_role("button", name="Lanjutkan review", exact=True).click()
    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith("/api/jobs")
    ) as response:
        page.get_by_role("button", name="Generate cerita", exact=True).click()
    assert response.value.status == 202
    job = response.value.json()["job"]
    assert job["action"] == "editorial" and "mode" not in job["options"]
    assert page.request.post(f"{base_url}/api/jobs/{job['id']}/cancel", data={}).status == 200
    page.reload()
    preview = page.get_by_role("button", name="Buat preview", exact=True)
    expect(preview).to_be_enabled()
    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith("/api/jobs")
    ) as response:
        preview.click()
    assert response.value.status == 202
    job = response.value.json()["job"]
    assert job["action"] == "preview" and "mode" not in job["options"]
    assert job["options"]["clip_id"] == CLIP_ID
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    assert errors == []


def test_two_formats_font_control_and_export_request(local_browser_server, browser_page):
    from playwright.sync_api import expect

    base_url, project, originals = local_browser_server
    page, errors = browser_page
    page.goto(base_url)
    page.get_by_role("button", name="Lanjutkan review", exact=True).click()
    player = page.get_by_label("Video preview klip")
    expect(player).to_have_attribute("src", re.compile(r"youtube_landscape\.mp4$"))
    page.get_by_role("button", name="YouTube Shorts · 9:16", exact=True).click()
    expect(player).to_have_attribute("src", re.compile(r"youtube_shorts\.mp4$"))
    expect(page.locator(".portrait-player")).to_be_visible()
    page.get_by_role("tab", name="Export & unduh").click()
    expect(page.get_by_test_id("export-format-controls")).to_be_visible()
    font_control = page.get_by_label("Ukuran subtitle", exact=True)
    font_control.press("End")
    for _ in range(10):
        font_control.press("ArrowLeft")
    page.get_by_label("Format export", exact=True).select_option("both")
    expect(page.get_by_text("80 px / 96 px Shorts", exact=True)).to_be_visible()
    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith("/api/jobs")
    ) as submitted:
        page.get_by_role("button", name="Export klip", exact=True).click()
    assert submitted.value.status == 202
    job = submitted.value.json()["job"]
    assert job["options"]["subtitle_font_size"] == 80
    assert job["options"]["render_formats"] == "both"
    assert job["options"]["mode"] == "context_glossary"
    assert (
        page.get_by_role("link", name="Video biasa · 16:9 · 1080p", exact=True)
        .get_attribute("href")
        .endswith("youtube_landscape.mp4")
    )
    assert (
        page.get_by_role("link", name="YouTube Shorts · 9:16 · 1080 × 1920", exact=True)
        .get_attribute("href")
        .endswith("youtube_shorts.mp4")
    )
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    assert errors == []


def test_curated_story_has_no_placeholder_rating_and_discloses_model_and_scope(
    local_browser_server, browser_page
):
    from playwright.sync_api import expect

    base_url, project, _ = local_browser_server
    page, errors = browser_page
    clips = read_json(project / "clips.json")
    clips[0].update(selection_mode="assistant_curated_from_asr", rubric_score=0)
    atomic_json(project / "clips.json", clips)
    config = read_json(project / "config.json")
    config["llm"]["model"] = "qwen3:4b"
    atomic_json(project / "config.json", config)
    atomic_json(
        project / "model_fallback.json",
        {
            "requested_model": "qwen3:8b",
            "actual_model": "qwen3:4b",
            "needs_review": True,
            "synthetic": True,
        },
    )
    atomic_json(project / "summary_scope.json", {"kind": "selected_conversation_windows", "synthetic": True})
    page.goto(base_url)
    page.get_by_role("navigation").get_by_role("button", name="Cerita & Klip", exact=True).click()
    card = page.locator(".story-card").first
    expect(card.get_by_text("Kurasi asisten · skor belum dinilai", exact=True)).to_be_visible()
    assert card.locator(".score-dots").count() == 0
    card.get_by_role("button", name="Review klip", exact=True).click()
    expect(page.get_by_text("Kurasi asisten · skor belum dinilai", exact=True)).to_be_visible()
    assert page.locator(".context-score, .score-track").count() == 0
    expect(page.get_by_text("Model bahasa: qwen3:4b", exact=True)).to_be_visible()
    expect(
        page.get_by_text("Sesi ini memakai qwen3:4b sebagai alternatif qwen3:8b.", exact=False)
    ).to_be_visible()
    expect(page.get_by_text("Perlu pemeriksaan konteks", exact=True)).to_be_visible()
    page.get_by_text("Ringkasan percakapan terpilih", exact=True).click()
    expect(
        page.get_by_text("Merangkum hanya percakapan terpilih, belum seluruh isi stream.", exact=False)
    ).to_be_visible()
    assert errors == []


def test_import_selects_installed_model_and_explicit_cpu_without_inference(
    local_browser_server, browser_page
):
    from playwright.sync_api import expect

    base_url, project, originals = local_browser_server
    page, errors = browser_page
    page.goto(base_url)
    page.get_by_role("button", name="Import video", exact=True).first.click()
    dialog = page.get_by_role("dialog", name="Import video lokal")
    model = dialog.get_by_label("Model bahasa lokal", exact=True)
    expect(model).to_have_value("qwen3:4b")
    assert model.locator("option").all_text_contents() == ["qwen3:1.7b", "qwen3:4b"]
    dialog.get_by_label("Perangkat model bahasa", exact=True).select_option("cpu")
    dialog.get_by_label("Lokasi file video", exact=True).fill(str(project / "SYNTHETIC_NOT_PLAYABLE.mp4"))
    dialog.get_by_label("URL video asli", exact=True).fill("https://example.invalid/watch?v=synthetic")
    dialog.get_by_label("Nama kreator", exact=True).fill("Synthetic creator")
    dialog.get_by_label("Catatan izin", exact=True).fill("SYNTHETIC browser job; no worker enabled")
    dialog.get_by_label("Saya memiliki izin menggunakan video ini").check()
    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith("/api/jobs")
    ) as response:
        dialog.get_by_role("button", name="Mulai analisis", exact=True).click()
    assert response.value.status == 202
    options = response.value.json()["job"]["options"]
    assert options["llm_model"] == "qwen3:4b" and options["llm_device"] == "cpu"
    assert options["source_url"] == "https://example.invalid/watch?v=synthetic"
    assert options["analysis_only"] is True
    assert all((project / name).read_bytes() == content for name, content in originals.items())
    assert errors == []

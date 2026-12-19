"""Read-only browser validation and screenshots of the running local dashboard.

Unlike tests/test_web_ui.py, this script uses existing real project artifacts.
It navigates and plays an existing export but never submits inference or edits.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

from vtubeclip.cache import file_sha256
from vtubeclip.config import ROOT


def _settle_capture_layout(page) -> dict:
    # Full-page captures otherwise place fixed elements at the current scroll
    # offset, and a viewport resize can catch the mobile sidebar's 200ms exit.
    page.evaluate("window.scrollTo({left: 0, top: 0, behavior: 'instant'})")
    page.wait_for_function(
        """() => {
            const sidebar = document.querySelector('.sidebar');
            if (!sidebar || sidebar.classList.contains('is-open')) return false;
            const rect = sidebar.getBoundingClientRect();
            const mobile = matchMedia('(max-width: 740px)').matches;
            return Math.abs(scrollY) < 0.5 && Math.abs(scrollX) < 0.5 &&
              Math.abs(rect.top) < 0.5 && Math.abs(rect.height - innerHeight) < 0.5 &&
              (mobile ? rect.right <= 0.5 : Math.abs(rect.left) < 0.5);
        }""",
        timeout=5000,
    )
    page.evaluate(
        """async () => {
          await new Promise(resolve => requestAnimationFrame(resolve));
          await new Promise(resolve => requestAnimationFrame(resolve));
        }"""
    )
    layout = page.evaluate(
        """() => {
          const sidebar = document.querySelector('.sidebar');
          const rect = sidebar.getBoundingClientRect();
          const style = getComputedStyle(sidebar);
          return {viewport: {width: innerWidth, height: innerHeight},
            scroll_x: scrollX, scroll_y: scrollY,
            sidebar: {left: rect.left, right: rect.right, top: rect.top,
              width: rect.width, height: rect.height, position: style.position,
              transform: style.transform, is_open: sidebar.classList.contains('is-open')}};
        }"""
    )
    assert layout["scroll_x"] == layout["scroll_y"] == layout["sidebar"]["top"] == 0
    assert not layout["sidebar"]["is_open"]
    if layout["viewport"]["width"] <= 740:
        assert layout["sidebar"]["right"] <= 0.5
    else:
        assert abs(layout["sidebar"]["left"]) < 0.5
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    return layout


def _capture_screenshot(page, path: Path) -> dict:
    layout = _settle_capture_layout(page)
    page.screenshot(path=str(path), full_page=True, animations="disabled")
    assert page.evaluate("Math.abs(scrollY) < 0.5 && Math.abs(scrollX) < 0.5")
    return layout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "validation" / "web-ui")
    parser.add_argument("--expected-videos", type=int)
    parser.add_argument("--expected-analyses", type=int)
    parser.add_argument("--expected-stories", type=int)
    parser.add_argument("--expected-variants", type=int)
    args = parser.parse_args()
    origin = args.url.rstrip("/")
    host = urlparse(origin).hostname
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This validation script only opens a local dashboard")
    args.output.mkdir(parents=True, exist_ok=True)
    watched = [
        path
        for folder in (ROOT / "outputs").iterdir()
        if folder.is_dir() and (folder / "video.json").is_file()
        for name in (
            "video.json",
            "transcript.json",
            "clips.json",
            "editorial.json",
            "review.json",
            "config.json",
            "summary_scope.json",
            "model_fallback.json",
            "additional_story_selection.json",
        )
        if (path := folder / name).is_file()
    ]
    hashes_before = {str(path): file_sha256(path) for path in watched}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = context.new_page()
        errors = []
        nonlocal_requests = []
        api_request_timings = []

        def record_api_timing(request):
            path = urlparse(request.url).path
            if path in {"/api/dashboard", "/api/projects", "/api/system"} or re.fullmatch(
                r"/api/projects/[0-9a-f]{24}", path
            ):
                api_request_timings.append(
                    {"path": path, "duration_ms": round(request.timing["responseEnd"], 2)}
                )

        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfinished", record_api_timing)
        page.on(
            "request",
            lambda request: (
                nonlocal_requests.append(request.url)
                if urlparse(request.url).hostname not in {"127.0.0.1", "localhost", "::1", None}
                else None
            ),
        )
        page.goto(origin, wait_until="networkidle")
        expect(page.get_by_test_id("dashboard-stats")).to_be_visible()
        dashboard = page.request.get(f"{origin}/api/dashboard").json()
        expected_stats = {
            "video_count": args.expected_videos,
            "analysis_count": args.expected_analyses,
            "story_count": args.expected_stories,
            "ready_video_variant_count": args.expected_variants,
        }
        for name, expected in expected_stats.items():
            if expected is not None:
                assert expected >= 0 and dashboard["stats"][name] == expected, (
                    f"Expected {name}={expected}, actual {dashboard['stats'][name]}"
                )
        assert dashboard["stats"]["video_count"] == len(
            {project["source_sha256"] for project in dashboard["projects"]}
        )
        assert dashboard["stats"]["analysis_count"] == len(dashboard["projects"])
        assert dashboard["stats"]["clip_count"] == len(dashboard["stories"])
        assert len(
            {
                (story["source_sha256"], round(story["start_s"], 3), round(story["end_s"], 3))
                for story in dashboard["stories"]
            }
        ) == len(dashboard["stories"])
        assert dashboard["stats"]["story_count"] == sum(
            bool(story["essence"].strip()) for story in dashboard["stories"]
        )
        assert dashboard["stats"]["analyzed_duration_s"] <= dashboard["stats"]["source_duration_s"]
        assert dashboard["stories"], "An existing story is required for real clip validation"
        playable_stories = [
            story
            for story in dashboard["stories"]
            if any(
                not export["stale"]
                and {variant["id"] for variant in export["formats"] if not variant["stale"]}
                >= {"landscape", "shorts"}
                for export in story["exports"]
            )
        ]
        assert playable_stories, "A real existing clip with both YouTube formats is required"
        # Prefer a newly curated source conversation when both old and new
        # exports exist; this validates the additional clips' real UI path.
        playable_story = next(
            (story for story in playable_stories if story["selection_mode"] == "assistant_curated_from_asr"),
            playable_stories[0],
        )
        screenshot_layouts = {}
        screenshot_layouts["dashboard-desktop.png"] = _capture_screenshot(
            page, args.output / "dashboard-desktop.png"
        )
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.get_by_test_id("dashboard-stats")).to_be_visible()
        screenshot_layouts["dashboard-mobile.png"] = _capture_screenshot(
            page, args.output / "dashboard-mobile.png"
        )
        page.set_viewport_size({"width": 1440, "height": 1000})
        _settle_capture_layout(page)
        # The accessible button name includes its live story-count badge.
        page.get_by_role("navigation", name="Navigasi utama", exact=True).get_by_role(
            "button", name=re.compile(r"^Cerita & Klip(?:\s*\d+)?$")
        ).click()
        card = (
            page.locator(".story-card")
            .filter(has=page.get_by_role("heading", name=playable_story["title"], exact=True))
            .first
        )
        workspace_open_started = time.perf_counter()
        card.get_by_role("button", name="Review klip", exact=True).click()
        expect(page.get_by_test_id("clip-editor")).to_be_visible(timeout=20_000)
        workspace_open_s = round(time.perf_counter() - workspace_open_started, 3)
        project_id = playable_story["project_id"]
        detail = page.request.get(f"{origin}/api/projects/{project_id}").json()
        selected_clip = next(clip for clip in detail["clips"] if clip["id"] == playable_story["id"])
        if selected_clip["selection_mode"] == "assistant_curated_from_asr":
            assert not selected_clip["rubric_score_evaluated"] and selected_clip["needs_review"]
            expect(page.get_by_text("Kurasi asisten · skor belum dinilai", exact=True)).to_be_visible()
            assert page.locator(".context-score, .score-track").count() == 0
        expect(page.get_by_text(f"Model bahasa: {detail['llm_model']}", exact=True)).to_be_visible()
        if detail.get("summary_scope_kind") == "selected_conversation_windows":
            expect(page.get_by_text("Ringkasan percakapan terpilih", exact=True)).to_be_visible()
        available = next(
            export
            for export in selected_clip["exports"]
            if not export["stale"]
            and {variant["id"] for variant in export["formats"] if not variant["stale"]}
            >= {"landscape", "shorts"}
        )
        page.get_by_role("tab", name="Export & unduh").click()
        page.get_by_label("Mode subtitle", exact=True).select_option(available["mode"])
        page.get_by_role("tab", name="Cerita & caption").click()
        played_variants = []
        screenshot_names = ["dashboard-desktop.png", "dashboard-mobile.png"]
        for format_id, label, width, height in (
            ("landscape", "Video biasa · 16:9", 1920, 1080),
            ("shorts", "YouTube Shorts · 9:16", 1080, 1920),
        ):
            page.get_by_role("button", name=label, exact=True).click()
            video = page.get_by_label("Video preview klip")
            expect(video).to_be_attached()
            played = video.evaluate(
                """async video => {
              video.muted = true;
              await video.play();
              await new Promise((resolve, reject) => {
                const timer = setTimeout(() => reject(new Error('Video did not decode a frame')), 10000);
                video.requestVideoFrameCallback(() => { clearTimeout(timer); resolve(); });
              });
              video.pause();
              return { width: video.videoWidth, height: video.videoHeight,
                duration_s: video.duration, ready_state: video.readyState, current_time_s: video.currentTime };
            }"""
            )
            assert (played["width"], played["height"]) == (width, height)
            assert played["ready_state"] >= 2
            assert abs(played["duration_s"] - selected_clip["duration_s"]) < 0.2
            source = video.get_attribute("src")
            assert source and source.endswith(f"youtube_{format_id}.mp4")
            range_response = page.request.get(f"{origin}{source}", headers={"Range": "bytes=0-31"})
            assert range_response.status == 206 and len(range_response.body()) == 32
            assert range_response.headers["content-range"].startswith("bytes 0-31/")
            for viewport_name, viewport in (
                ("desktop", {"width": 1440, "height": 1000}),
                ("mobile", {"width": 390, "height": 844}),
            ):
                page.set_viewport_size(viewport)
                screenshot = f"clip-{format_id}-{viewport_name}.png"
                screenshot_names.append(screenshot)
                screenshot_layouts[screenshot] = _capture_screenshot(page, args.output / screenshot)
                if format_id == "shorts":
                    box = video.bounding_box()
                    assert box and abs(box["height"] / box["width"] - 16 / 9) < 0.05
            page.set_viewport_size({"width": 1440, "height": 1000})
            played_variants.append(
                {"format": format_id, "url": source, **played, "range_status": range_response.status}
            )
        page.get_by_role("tab", name="Export & unduh").click()
        expect(page.get_by_label("Ukuran subtitle", exact=True)).to_be_visible()
        for label, filename in (
            ("Video biasa · 16:9 · 1080p", "youtube_landscape.mp4"),
            ("YouTube Shorts · 9:16 · 1080 × 1920", "youtube_shorts.mp4"),
        ):
            link = page.get_by_role("link", name=label, exact=True).first
            assert link.get_attribute("href").endswith(filename)
        screenshot_layouts["clip-export-controls.png"] = _capture_screenshot(
            page, args.output / "clip-export-controls.png"
        )
        screenshot_names.append("clip-export-controls.png")
        assert errors == [], errors
        assert nonlocal_requests == [], nonlocal_requests
        context.close()
        version = browser.version
        browser.close()
    assert hashes_before == {str(path): file_sha256(path) for path in watched}, (
        "Read-only browser changed a core artifact"
    )
    report = {
        "status": "passed",
        "scope": "Read-only existing local catalog and exported clip; no inference or edits",
        "browser": version,
        "stats": dashboard["stats"],
        "story_titles": [story["title"] for story in dashboard["stories"]],
        "project_id": project_id,
        "clip_id": playable_story["id"],
        "selection_mode": selected_clip["selection_mode"],
        "story_selection_status": detail["story_selection_status"],
        "llm_model": detail["llm_model"],
        "model_fallback": detail.get("model_fallback"),
        "summary_scope_kind": detail.get("summary_scope_kind"),
        "expected_stats": {
            name: expected for name, expected in expected_stats.items() if expected is not None
        },
        "played_variants": played_variants,
        "workspace_open_s": workspace_open_s,
        "api_request_timings": api_request_timings,
        "core_artifacts_unchanged": len(watched),
        "page_errors": errors,
        "nonlocal_requests": nonlocal_requests,
        "screenshots": screenshot_names,
        "screenshot_layouts": screenshot_layouts,
    }
    (args.output / "browser-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

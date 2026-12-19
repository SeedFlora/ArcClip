"""Synthetic media/adapters only; these are never research observations."""

import json
from pathlib import Path

import pytest

from vtubeclip.cache import file_sha256
from vtubeclip.config import Config
from vtubeclip.export import CORE_OUTPUTS, POSTING_OUTPUTS, export_clip
from vtubeclip.schemas import Clip, Segment, Transcript, Translation, TranslationSet, Video


def inputs(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "合成 source's.mp4"
    source.write_bytes(b"synthetic source; mocked media adapter")
    video = Video(
        video_id="synthetic",
        source_sha256=file_sha256(source),
        source_path=str(source),
        duration_s=10,
        source_offset_s=5,
        permission_note="Synthetic fixture only",
        permission_confirmed=True,
        width=320,
        height=180,
        frame_rate=25,
        synthetic=True,
    )
    segments = [
        Segment(segment_id="s1", start_s=1, end_s=3, text_ja="これは合成です。"),
        Segment(segment_id="s2", start_s=4, end_s=6, text_ja="テストです。"),
    ]
    transcript = Transcript(
        video_id=video.video_id, duration_s=10, segments=segments, model="mock", synthetic=True
    )
    clip = Clip(
        clip_id="c1",
        title_en="Synthetic",
        start_segment_id="s1",
        end_segment_id="s2",
        evidence_segment_ids=["s1"],
        category="explanation",
        selection_reason="Synthetic fixture",
        rubric_score=1,
        start_s=1,
        end_s=6,
        segment_ids=["s1", "s2"],
    )
    translations = TranslationSet(
        mode="context",
        model="mock",
        model_digest="synthetic",
        synthetic=True,
        translations=[
            Translation(segment_id="s1", text_en="This is synthetic."),
            Translation(segment_id="s2", text_en="This is a test."),
        ],
    )
    return (
        video,
        clip,
        transcript,
        translations,
        tmp_path / "出力 space's",
        Config(youtube={"enabled": False}),
    )


@pytest.fixture
def mocked_media(monkeypatch):
    calls = []

    def render(source, output, start_s, end_s, **kwargs):
        calls.append(("render", start_s, end_s, kwargs))
        Path(output).write_bytes(b"synthetic rendered clip")
        return output

    def burn(source, ass, output):
        calls.append(("burn", str(ass)))
        Path(output).write_bytes(b"synthetic burned clip" + Path(ass).read_bytes())
        return output

    def verify(path, expected_duration_s=None):
        width, height = (320, 180)
        if Path(path).name == "youtube_landscape.mp4":
            width, height = 1920, 1080
        elif Path(path).name == "youtube_shorts.mp4":
            width, height = 1080, 1920
        return {
            "duration_s": expected_duration_s,
            "width": width,
            "height": height,
            "frame_rate": 25,
            "source_offset_s": 0,
            "video_start_s": 0,
            "audio_start_s": 0,
        }

    monkeypatch.setattr("vtubeclip.export.render_clip", render)
    monkeypatch.setattr("vtubeclip.export.burn_subtitles", burn)
    monkeypatch.setattr("vtubeclip.export.verify_media", verify)

    def youtube(source, ass, output, *, preset):
        calls.append(("youtube", preset))
        Path(output).write_bytes(b"synthetic YouTube variant " + Path(ass).read_bytes())
        return output

    monkeypatch.setattr("vtubeclip.export.render_youtube_variant", youtube)
    return calls


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def editorial(title="Creator menjelaskan contoh sintetis 日本語"):
    return {
        "title_id": title,
        "caption_id": "Creator menjelaskan bahwa percakapan ini adalah contoh sintetis untuk pengujian.",
        "essence_id": "Pembicara menyatakan bahwa ini contoh, kemudian menyebutnya sebagai tes.",
        "evidence_segment_ids": ["s1", "s2"],
        "clip_id": "c1",
        "needs_review": True,
        "review_note": "Fixture sintetis; bukan hasil penelitian atau peristiwa nyata.",
        "draft": True,
        "model": "mock",
        "model_digest": "synthetic-editorial",
        "source_asr_digest": "synthetic-asr",
        "source_start_s": 1,
        "source_end_s": 6,
        "source_segment_ids": ["s1", "s2"],
        "automatic_editorial": {"title_id": title, "model_digest": "synthetic-editorial"},
        "human_edits": {},
        "stale_warnings": [],
    }


def test_export_files_provenance_source_times_and_idempotent_resume(tmp_path, mocked_media):
    args = inputs(tmp_path)
    result = export_clip(*args)
    output = args[4]
    expected = {
        "clip.mp4",
        "clip_subbed.mp4",
        "subtitles.en.srt",
        "subtitles.en.ass",
        "subtitles.ja.srt",
        "metadata.json",
        "quality_report.json",
    }
    assert expected <= {p.name for p in output.iterdir()}
    assert result["synthetic"] and not result["cache_hit"]
    assert set(result["output_sha256"]) == CORE_OUTPUTS
    assert "editorial" not in result
    assert not POSTING_OUTPUTS & {p.name for p in output.iterdir()}
    assert result["timeline"]["source_segment_times_unchanged"]
    assert mocked_media[0] == ("render", 1, 6, {"audio_track": 0, "source_offset_s": 5})
    quality = read(output / "quality_report.json")
    assert quality["english"]["cues"][0]["start_s"] == 0
    assert quality["english"]["cues"][0]["source_start_s"] == 1
    before = {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}
    resumed = export_clip(*args)
    assert resumed["cache_hit"]
    assert len(mocked_media) == 2
    assert before == {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}


def test_edits_are_separate_persisted_and_invalidate_render(tmp_path, mocked_media):
    args = inputs(tmp_path)
    export_clip(*args)
    output = args[4]
    automatic = read(output / "translations.automatic.json")
    edited = export_clip(*args, edits={"s1": "A bilingual human correction."})
    assert not edited["cache_hit"] and len(mocked_media) == 4
    assert read(output / "translations.automatic.json") == automatic
    assert (
        read(output / "translations.edited.json")["translations"][0]["text_en"]
        == "A bilingual human correction."
    )
    assert "A bilingual human correction." in (output / "subtitles.en.srt").read_text(encoding="utf-8")
    assert export_clip(*args)["cache_hit"]
    assert len(mocked_media) == 4
    export_clip(*args, edits={})
    assert len(mocked_media) == 6
    assert read(output / "edits.json") == {"translations": {}}


def test_formatter_and_missing_or_corrupt_artifacts_invalidate_cache(tmp_path, mocked_media):
    args = inputs(tmp_path)
    export_clip(*args)
    args[-1].subtitle.font_size = 30
    assert not export_clip(*args)["cache_hit"]
    assert len(mocked_media) == 4
    (args[4] / "clip_subbed.mp4").unlink()
    assert not export_clip(*args)["cache_hit"]
    assert len(mocked_media) == 6
    (args[4] / "subtitles.en.srt").write_text("corrupt", encoding="utf-8")
    assert not export_clip(*args)["cache_hit"]
    assert len(mocked_media) == 8


def test_resume_after_failed_render(tmp_path, mocked_media, monkeypatch):
    args = inputs(tmp_path)
    normal = __import__("vtubeclip.export", fromlist=["render_clip"]).render_clip

    def fail(*args, **kwargs):
        raise RuntimeError("Synthetic interrupted render")

    monkeypatch.setattr("vtubeclip.export.render_clip", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        export_clip(*args)
    status = read(args[4] / "export_status.json")
    assert status["status"] == "failed" and "interrupted" in status["error"]
    monkeypatch.setattr("vtubeclip.export.render_clip", normal)
    assert export_clip(*args)["status"] == "completed"
    assert not export_clip(*args, resume=False)["cache_hit"]


def test_changed_source_fails_instead_of_reusing_wrong_render(tmp_path, mocked_media):
    args = inputs(tmp_path)
    export_clip(*args)
    Path(args[0].source_path).write_bytes(b"different source")
    with pytest.raises(ValueError, match="changed since import"):
        export_clip(*args)
    assert len(mocked_media) == 2


def test_export_rejects_destination_that_would_overwrite_original(tmp_path, mocked_media):
    video, clip, transcript, translations, _output, config = inputs(tmp_path)
    source = tmp_path / "clip.mp4"
    source.write_bytes(Path(video.source_path).read_bytes())
    video.source_path = str(source)
    with pytest.raises(ValueError, match="overwrite the original"):
        export_clip(video, clip, transcript, translations, tmp_path, config)
    assert source.read_bytes() == b"synthetic source; mocked media adapter"
    assert not mocked_media


def test_manual_boundary_cuts_are_recorded_and_source_times_preserved(tmp_path, mocked_media):
    args = inputs(tmp_path)
    result = export_clip(*args, edits={"start_s": 2, "end_s": 5})
    assert result["clip"]["start_s"] == 2
    assert result["automatic_clip"]["start_s"] == 1
    assert "edited_boundary_cuts_utterance" in result["clip"]["review_flags"]
    assert result["needs_review"]
    quality = read(args[4] / "quality_report.json")
    assert quality["english"]["cues"][0]["source_start_s"] == 1
    assert quality["english"]["cues"][0]["start_s"] == 0
    assert quality["clamps"]


def test_boundary_extension_requires_new_translation_and_invalid_edits_fail(tmp_path, mocked_media):
    video, clip, transcript, translations, output, config = inputs(tmp_path)
    clip = clip.model_copy(update={"end_s": 3.0, "end_segment_id": "s1", "segment_ids": ["s1"]})
    translations = translations.model_copy(update={"translations": translations.translations[:1]})
    with pytest.raises(ValueError, match="Missing translations"):
        export_clip(video, clip, transcript, translations, output, config, edits={"end_s": 6})
    for edit in ({"start_s": -1}, {"end_s": 20}, {"end_s": float("nan")}, {"s1": ""}):
        with pytest.raises(ValueError):
            export_clip(video, clip, transcript, translations, output, config, edits=edit)
    assert not mocked_media


def test_posting_description_opens_with_original_source_title_and_url(tmp_path, mocked_media):
    video, clip, transcript, translations, output, config = inputs(tmp_path)
    draft = {**editorial(), "needs_review": False}  # reviewed text: only the missing URL holds it
    missing = export_clip(video, clip, transcript, translations, output, config, editorial=draft)
    text = (output / "posting.md").read_text(encoding="utf-8")
    assert "Status: draft, perlu review manusia." in text
    description = text.split("## Deskripsi\n\n", 1)[1]
    assert description.startswith(f"Sumber asli: {Path(video.source_path).stem}")
    assert "BELUM TERCATAT" in description.split(draft["caption_id"], 1)[0]
    caption = (output / "caption.txt").read_text(encoding="utf-8")  # platform description sidecar
    assert caption.startswith(f"Sumber asli: {Path(video.source_path).stem}")
    assert "BELUM TERCATAT" in caption.split(draft["caption_id"], 1)[0]
    assert caption.endswith(draft["caption_id"] + "\n")
    assert missing["needs_review"] and missing["posting_review_reasons"] == ["source_url_missing"]
    renders = len(mocked_media)
    linked = video.model_copy(update={"source_url": "https://example.invalid/watch?v=synthetic"})
    result = export_clip(linked, clip, transcript, translations, output, config, editorial=draft)
    assert result["cache_hit"] and len(mocked_media) == renders  # attribution does not re-render media
    text = (output / "posting.md").read_text(encoding="utf-8")
    assert (
        "URL video asli: https://example.invalid/watch?v=synthetic" in text.split(draft["caption_id"], 1)[0]
    )
    caption = (output / "caption.txt").read_text(encoding="utf-8")
    assert (
        "URL video asli: https://example.invalid/watch?v=synthetic"
        in caption.split(draft["caption_id"], 1)[0]
    )
    assert result["posting_review_reasons"] == []
    assert "Status: draft.\n" in text
    # The provenance record shows the video record the posting text was written from.
    assert (
        read(output / "metadata.json")["video"]["source_url"] == "https://example.invalid/watch?v=synthetic"
    )


def test_posting_sidecars_utf8_and_title_edits_reuse_media_and_subtitles(tmp_path, mocked_media):
    args = inputs(tmp_path)
    original = export_clip(*args)
    output = args[4]
    core_hashes = dict(original["output_sha256"])
    draft = editorial()
    generated = export_clip(*args, editorial=draft)
    assert generated["cache_hit"] and len(mocked_media) == 2
    assert set(generated["output_sha256"]) == CORE_OUTPUTS | POSTING_OUTPUTS
    assert generated["editorial"] == draft
    assert read(output / "editorial.json") == draft
    assert (output / "title.txt").read_text(encoding="utf-8") == draft["title_id"] + "\n"
    caption = (output / "caption.txt").read_text(encoding="utf-8")
    assert caption.startswith("Sumber asli: ") and caption.endswith(draft["caption_id"] + "\n")
    assert draft["essence_id"] in (output / "posting.md").read_text(encoding="utf-8")
    assert all(file_sha256(output / name) == digest for name, digest in generated["output_sha256"].items())
    before = {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}
    assert export_clip(*args, editorial=draft)["cache_hit"]
    assert before == {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}
    assert read(output / "metadata.json")["cache_hit"] is False

    changed = {
        **draft,
        "title_id": "Creator mengklarifikasi bahwa ini pengujian sintetis",
        "caption_id": "Caption manusia untuk contoh sintetis.",
        "human_edits": {"title_id": "Creator mengklarifikasi bahwa ini pengujian sintetis"},
    }
    updated = export_clip(*args, editorial=changed)
    assert updated["cache_hit"] and len(mocked_media) == 2
    assert updated["export_key"] == original["export_key"]
    assert all(updated["output_sha256"][name] == digest for name, digest in core_hashes.items())
    assert updated["editorial"]["automatic_editorial"] == draft["automatic_editorial"]
    assert read(output / "metadata.json")["editorial"]["title_id"] == changed["title_id"]
    assert (output / "title.txt").read_text(encoding="utf-8") == changed["title_id"] + "\n"


@pytest.mark.parametrize("filename", sorted(POSTING_OUTPUTS))
@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_posting_sidecars_repaired_without_media_render_when_editorial_omitted(
    tmp_path, mocked_media, filename, damage
):
    args = inputs(tmp_path)
    original = export_clip(*args, editorial=editorial())
    output = args[4]
    original_content = (output / filename).read_bytes()
    untouched = {
        p.name: p.stat().st_mtime_ns
        for p in output.iterdir()
        if p.is_file() and p.name not in {filename, "metadata.json"}
    }
    if damage == "missing":
        (output / filename).unlink()
    else:
        (output / filename).write_text("Tampered sidecar, including invalid JSON.", encoding="utf-8")
    resumed = export_clip(*args)
    assert resumed["cache_hit"] and len(mocked_media) == 2
    assert resumed["editorial"] == original["editorial"]
    assert (output / filename).read_bytes() == original_content
    assert resumed["output_sha256"][filename] == file_sha256(output / filename)
    assert untouched == {name: (output / name).stat().st_mtime_ns for name in untouched}


def test_existing_posting_metadata_extras_preserved_on_plain_resume(tmp_path, mocked_media):
    args = inputs(tmp_path)
    export_clip(*args, editorial=editorial())
    metadata_path = args[4] / "metadata.json"
    metadata = read(metadata_path)
    metadata["review_provenance"] = {"kind": "synthetic-human-review", "reviewer": "SYNTHETIC"}
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    before = metadata_path.stat().st_mtime_ns
    resumed = export_clip(*args)
    assert resumed["cache_hit"] and len(mocked_media) == 2
    assert resumed["review_provenance"] == metadata["review_provenance"]
    assert resumed["editorial"] == metadata["editorial"]
    assert metadata_path.stat().st_mtime_ns == before


@pytest.mark.parametrize(
    "updates",
    [
        {"title_id": " "},
        {"caption_id": ""},
        {"essence_id": None},
        {"evidence_segment_ids": []},
        {"evidence_segment_ids": ["s1", "s1"]},
        {"evidence_segment_ids": ["invented"]},
        {"evidence_segment_ids": ["invented"], "needs_review": False, "stale_warnings": ["changed bounds"]},
        {"clip_id": "another-clip"},
    ],
)
def test_invalid_posting_fails_before_render(tmp_path, mocked_media, updates):
    with pytest.raises(ValueError):
        export_clip(*inputs(tmp_path), editorial={**editorial(), **updates})
    assert not mocked_media


def test_explicit_stale_posting_preserves_warning_and_review_status(tmp_path, mocked_media):
    draft = {
        **editorial(),
        "evidence_segment_ids": ["s1", "previous-boundary-segment"],
        "stale_warnings": ["Reviewed bounds exclude earlier editorial evidence; regenerate or review."],
    }
    result = export_clip(*inputs(tmp_path), editorial=draft)
    assert result["needs_review"]
    assert result["editorial"] == draft
    assert draft["stale_warnings"][0] in (tmp_path / "出力 space's" / "posting.md").read_text(
        encoding="utf-8"
    )


def test_unknown_output_hash_key_does_not_trust_media_cache(tmp_path, mocked_media):
    args = inputs(tmp_path)
    export_clip(*args, editorial=editorial())
    path = args[4] / "metadata.json"
    metadata = read(path)
    metadata["output_sha256"]["unexpected.txt"] = "untrusted"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert not export_clip(*args, editorial=editorial())["cache_hit"]
    assert len(mocked_media) == 4


@pytest.mark.parametrize("changed_core", ["bounds", "subtitle_format"])
def test_new_core_without_editorial_removes_only_stale_reserved_posting_files(
    tmp_path, mocked_media, changed_core
):
    args = inputs(tmp_path)
    original = export_clip(*args, editorial=editorial())
    output = args[4]
    notes = output / "human-notes.md"
    notes.write_text("Keep this unrelated human note.", encoding="utf-8")
    notes_before = notes.stat().st_mtime_ns
    if changed_core == "bounds":
        updated = export_clip(*args, edits={"start_s": 2, "end_s": 5})
    else:
        args[-1].subtitle.font_size = 30
        updated = export_clip(*args)
    assert not updated["cache_hit"] and len(mocked_media) == 4
    assert updated["export_key"] != original["export_key"]
    assert set(updated["output_sha256"]) == CORE_OUTPUTS
    assert "editorial" not in updated
    assert not POSTING_OUTPUTS & {path.name for path in output.iterdir()}
    assert read(output / "metadata.json")["output_sha256"] == updated["output_sha256"]
    assert notes.read_text(encoding="utf-8") == "Keep this unrelated human note."
    assert notes.stat().st_mtime_ns == notes_before
    assert export_clip(*args)["cache_hit"]
    assert len(mocked_media) == 4


def youtube_inputs(tmp_path):
    args = inputs(tmp_path)
    args[-1].youtube.enabled = True
    return args


def test_youtube_variants_native_styles_provenance_and_idempotence(tmp_path, mocked_media):
    import pysubs2

    from vtubeclip.export import YOUTUBE_OUTPUTS

    args = youtube_inputs(tmp_path)
    result = export_clip(*args, editorial=editorial())
    output = args[4]
    assert set(result["output_sha256"]) == CORE_OUTPUTS | POSTING_OUTPUTS | YOUTUBE_OUTPUTS
    assert [entry["id"] for entry in result["formats"]] == ["landscape", "shorts"]
    assert mocked_media[-2:] == [("youtube", "landscape"), ("youtube", "shorts")]
    for name, dimensions, font_size in (("landscape", (1920, 1080), 60), ("shorts", (1080, 1920), 72)):
        variant = result["youtube_variants"][name]
        assert (variant["width"], variant["height"]) == dimensions
        assert variant["source_clip_sha256"] == result["output_sha256"]["clip.mp4"]
        assert variant["subtitle_font_size"] == font_size
        assert not variant["cache_hit"]
        subs = pysubs2.load(output / variant["subtitle_filename"])
        assert (int(subs.info["PlayResX"]), int(subs.info["PlayResY"])) == dimensions
        assert subs.styles["Default"].fontsize == font_size
        assert subs.styles["Default"].bold and subs.styles["Default"].outline == 4
        assert subs.styles["Default"].marginr == 100
        assert subs.styles["Default"].marginv == (320 if name == "shorts" else 75)
        assert all(file_sha256(output / file) == digest for file, digest in variant["output_sha256"].items())
    before = {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}
    resumed = export_clip(*args, editorial=editorial())
    assert resumed["cache_hit"] and len(mocked_media) == 4
    assert all(v["cache_hit"] for v in resumed["youtube_variants"].values())
    assert before == {p.name: p.stat().st_mtime_ns for p in output.iterdir() if p.is_file()}
    assert "cache_hit" not in read(output / "metadata.json")["youtube_variants"]["shorts"]


def test_youtube_font_change_preserves_core_and_other_variant(tmp_path, mocked_media):
    args = youtube_inputs(tmp_path)
    original = export_clip(*args)
    before = {name: (args[4] / name).stat().st_mtime_ns for name in CORE_OUTPUTS}
    args[-1].youtube.shorts_font_size = 84
    updated = export_clip(*args)
    assert updated["cache_hit"] and len(mocked_media) == 5
    assert updated["export_key"] == original["export_key"]
    assert updated["youtube_variants"]["landscape"]["cache_hit"]
    assert not updated["youtube_variants"]["shorts"]["cache_hit"]
    assert (
        updated["youtube_variants"]["landscape"]["cache_key"]
        == original["youtube_variants"]["landscape"]["cache_key"]
    )
    assert (
        updated["youtube_variants"]["shorts"]["cache_key"]
        != original["youtube_variants"]["shorts"]["cache_key"]
    )
    assert before == {name: (args[4] / name).stat().st_mtime_ns for name in CORE_OUTPUTS}


def test_youtube_large_font_wraps_more_tightly_without_losing_text(tmp_path, mocked_media):
    import re

    import pysubs2

    from vtubeclip.export import _youtube_subtitle_config

    args = youtube_inputs(tmp_path)
    config = args[-1]
    assert _youtube_subtitle_config(config, "landscape").line_width == 38
    assert _youtube_subtitle_config(config, "shorts").line_width == 24
    config.youtube.landscape_font_size = 100
    config.youtube.shorts_font_size = 120
    text = "This ordinary sentence needs clear large subtitles with every word kept."
    args[3].translations[0].text_en = text
    args[3].translations[1].text_en = text
    result = export_clip(*args)
    for preset, width in (("landscape", 22), ("shorts", 14)):
        variant = result["youtube_variants"][preset]
        assert variant["style"]["subtitle_config"]["line_width"] == width
        report = read(args[4] / variant["quality_report_filename"])
        cues = report["english"]["cues"]
        assert all(len(cue["text"].splitlines()) <= 2 for cue in cues)
        assert all(len(line) <= width for cue in cues for line in cue["text"].splitlines())
        assert re.sub(r"\s", "", "".join(cue["text"] for cue in cues)) == re.sub(r"\s", "", text * 2)
        assert [
            (event.start, event.end) for event in pysubs2.load(args[4] / variant["subtitle_filename"])
        ] == [(round(cue["start_s"] * 1000), round(cue["end_s"] * 1000)) for cue in cues]
    assert config.youtube.landscape_line_width == 38
    assert config.youtube.shorts_line_width == 24


@pytest.mark.parametrize(
    "damaged", ["youtube_shorts.mp4", "subtitles.youtube_shorts.ass", "quality_report.youtube_shorts.json"]
)
def test_youtube_variant_damage_repairs_only_that_preset(tmp_path, mocked_media, damaged):
    args = youtube_inputs(tmp_path)
    first = export_clip(*args)
    original = (args[4] / damaged).read_bytes()
    (args[4] / damaged).write_bytes(b"tampered")
    resumed = export_clip(*args)
    assert resumed["cache_hit"] and len(mocked_media) == 5
    assert resumed["youtube_variants"]["landscape"]["cache_hit"]
    assert not resumed["youtube_variants"]["shorts"]["cache_hit"]
    if damaged.endswith(".json"):
        assert read(args[4] / damaged)["youtube_preset"] == "shorts"
    else:
        assert (args[4] / damaged).read_bytes() == original
    assert (
        first["output_sha256"]["youtube_landscape.mp4"] == resumed["output_sha256"]["youtube_landscape.mp4"]
    )


def test_youtube_posting_edit_preserves_both_final_videos(tmp_path, mocked_media):
    args = youtube_inputs(tmp_path)
    first = export_clip(*args, editorial=editorial())
    resumed = export_clip(*args, editorial=editorial("Creator memperjelas contoh sintetis"))
    assert resumed["cache_hit"] and len(mocked_media) == 4
    assert all(v["cache_hit"] for v in resumed["youtube_variants"].values())
    for name in ("clip.mp4", "clip_subbed.mp4", "youtube_landscape.mp4", "youtube_shorts.mp4"):
        assert first["output_sha256"][name] == resumed["output_sha256"][name]


def test_youtube_partial_encoder_failure_resumes_finished_preset(tmp_path, mocked_media, monkeypatch):
    import vtubeclip.export as module

    args = youtube_inputs(tmp_path)
    compositor = module.render_youtube_variant

    def fail_shorts(source, ass, output, *, preset):
        if preset == "shorts":
            raise RuntimeError("Synthetic interrupted encoder")
        return compositor(source, ass, output, preset=preset)

    monkeypatch.setattr(module, "render_youtube_variant", fail_shorts)
    with pytest.raises(RuntimeError, match="interrupted encoder"):
        export_clip(*args)
    assert read(args[4] / "metadata.json")["youtube_variants"]["landscape"]["status"] == "completed"
    monkeypatch.setattr(module, "render_youtube_variant", compositor)
    resumed = export_clip(*args)
    assert resumed["cache_hit"] and len(mocked_media) == 4
    assert resumed["youtube_variants"]["landscape"]["cache_hit"]
    assert not resumed["youtube_variants"]["shorts"]["cache_hit"]


def test_youtube_selected_preset_and_research_exclusion(tmp_path, mocked_media):
    args = youtube_inputs(tmp_path)
    args[-1].youtube.formats = ["shorts"]
    exported = export_clip(*args)
    assert set(exported["youtube_variants"]) == {"shorts"}
    assert not (args[4] / "youtube_landscape.mp4").exists()
    args = youtube_inputs(tmp_path / "research")
    args[-1].research = True
    research = export_clip(*args, youtube=True)
    assert "youtube_variants" not in research
    assert set(research["output_sha256"]) == CORE_OUTPUTS


@pytest.mark.media
def test_high_font_youtube_render_glyphs_remain_inside_safe_zone(tmp_path):
    import numpy as np
    from PIL import Image

    from vtubeclip.media import executable, probe_media, run_command

    args = list(youtube_inputs(tmp_path))
    source = Path(args[0].source_path)
    run_command(
        [
            executable("ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=25:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=48000",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ]
    )
    info = probe_media(source)
    args[0] = args[0].model_copy(
        update={
            "source_sha256": file_sha256(source),
            "source_offset_s": info["source_offset_s"],
            "duration_s": info["duration_s"],
        }
    )
    args[1] = args[1].model_copy(
        update={
            "start_s": 0.0,
            "end_s": 2.0,
            "start_segment_id": "s1",
            "end_segment_id": "s1",
            "segment_ids": ["s1"],
        }
    )
    args[2] = args[2].model_copy(
        update={
            "duration_s": info["duration_s"],
            "segments": [Segment(segment_id="s1", start_s=0, end_s=2, text_ja="合成テストです。")],
        }
    )
    text = "This ordinary sentence needs clear large subtitles with every word kept."
    args[3] = args[3].model_copy(update={"translations": [Translation(segment_id="s1", text_en=text)]})
    args[-1].youtube.landscape_font_size = 100
    args[-1].youtube.shorts_font_size = 120
    result = export_clip(*args)
    bounds = []
    for preset, variant in result["youtube_variants"].items():
        width, height = variant["width"], variant["height"]
        quality = read(args[4] / variant["quality_report_filename"])
        assert quality["thresholds"]["line_width"] == (22 if preset == "landscape" else 14)
        assert quality["english"]["warning_counts"]["layout"] == 0
        assert quality["needs_review"]  # Faster cues from splitting are still honestly flagged.
        for index, cue in enumerate(quality["english"]["cues"]):
            assert len(cue["text"].splitlines()) <= 2
            screenshot = tmp_path / f"high-font-{preset}-{index}.png"
            run_command(
                [
                    executable("ffmpeg"),
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    str((cue["start_s"] + cue["end_s"]) / 2),
                    "-i",
                    str(args[4] / variant["filename"]),
                    "-frames:v",
                    "1",
                    str(screenshot),
                ]
            )
            pixels = np.asarray(Image.open(screenshot).convert("RGB"))
            # The fixture has only blue backgrounds. These bright pale-pink
            # pixels identify the actual decoded caption glyphs, not an ASS
            # configuration assertion that might miss real rendering overflow.
            pink = (pixels[:, :, 0] > 220) & (pixels[:, :, 1] > 180) & (pixels[:, :, 2] > 180)
            ys, xs = np.where(pink)
            assert len(xs), "Caption glyphs were not rendered"
            assert xs.min() >= 100 - 8 and xs.max() <= width - 100 + 8
            margin_v = variant["style"]["subtitle_config"]["margin_v"]
            assert ys.max() <= height - margin_v + 3
            bounds.append(
                {
                    "preset": preset,
                    "cue_id": cue["cue_id"],
                    "text": cue["text"],
                    "glyph_bounds_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "screenshot": str(screenshot),
                }
            )
    (tmp_path / "high-font-bounds.json").write_text(json.dumps(bounds, indent=2), encoding="utf-8")


@pytest.mark.media
def test_ffmpeg_export_smoke_on_synthetic_unicode_path(tmp_path):
    from vtubeclip.media import executable, probe_media, run_command

    source = tmp_path / "合成 fixture's source.mp4"
    run_command(
        [
            executable("ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=25:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ]
    )
    info = probe_media(source)
    video = Video(
        video_id="synthetic",
        source_sha256=file_sha256(source),
        source_path=str(source),
        duration_s=info["duration_s"],
        source_offset_s=info["source_offset_s"],
        permission_note="Generated synthetic fixture, not research data",
        permission_confirmed=True,
        width=info["width"],
        height=info["height"],
        frame_rate=info["frame_rate"],
        synthetic=True,
    )
    transcript = Transcript(
        video_id="synthetic",
        duration_s=video.duration_s,
        model="mock",
        synthetic=True,
        segments=[Segment(segment_id="s1", start_s=0.4, end_s=1.8, text_ja="合成です。")],
    )
    clip = Clip(
        clip_id="c1",
        title_en="Synthetic",
        start_segment_id="s1",
        end_segment_id="s1",
        evidence_segment_ids=["s1"],
        category="explanation",
        selection_reason="Synthetic fixture",
        rubric_score=1,
        start_s=0.4,
        end_s=1.8,
        segment_ids=["s1"],
    )
    translations = TranslationSet(
        mode="segment",
        model="mock",
        model_digest="synthetic",
        synthetic=True,
        translations=[Translation(segment_id="s1", text_en="Synthetic fixture.")],
    )
    output = tmp_path / "字幕 export's"
    result = export_clip(video, clip, transcript, translations, output, Config())
    assert result["synthetic"] and result["status"] == "completed"
    rendered = probe_media(output / "clip_subbed.mp4")
    assert rendered["duration_s"] == pytest.approx(1.4, abs=0.15)
    assert rendered["width"] / rendered["height"] == pytest.approx(320 / 180)
    assert "00:00:00,000 --> 00:00:01,400" in (output / "subtitles.en.srt").read_text(encoding="utf-8")
    assert export_clip(video, clip, transcript, translations, output, Config())["cache_hit"]

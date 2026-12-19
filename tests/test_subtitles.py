"""All transcript/translation inputs in this module are synthetic test fixtures."""

import re

import pysubs2
import pytest

from vtubeclip.config import SubtitleConfig
from vtubeclip.schemas import Clip, Segment, Transcript, Translation, TranslationSet
from vtubeclip.subtitles import (
    SubtitleCue,
    build_subtitles,
    check_quality,
    source_to_clip,
    split_text,
    wrap_text,
    write_creator_ass,
    write_subtitles,
)


def artifacts(
    text_en="Hello, this is a synthetic test.", text_ja="これは合成テストです。", start=10.0, end=14.0
):
    transcript = Transcript(
        video_id="synthetic",
        duration_s=40,
        model="mock",
        synthetic=True,
        segments=[Segment(segment_id="s1", start_s=start, end_s=end, text_ja=text_ja)],
    )
    clip = Clip(
        clip_id="c1",
        title_en="Synthetic",
        start_segment_id="s1",
        end_segment_id="s1",
        evidence_segment_ids=["s1"],
        category="explanation",
        selection_reason="Synthetic test only",
        rubric_score=1,
        start_s=10,
        end_s=14,
        segment_ids=["s1"],
    )
    translations = TranslationSet(
        mode="context",
        model="mock",
        model_digest="synthetic",
        synthetic=True,
        translations=[Translation(segment_id="s1", text_en=text_en)],
    )
    return transcript, clip, translations


def letters(text):
    return re.sub(r"\s", "", text)


def test_source_time_offset_clamp_is_logged_and_does_not_mutate_sources():
    transcript, clip, translations = artifacts(start=9, end=15)
    before = transcript.model_dump()
    bundle = build_subtitles(transcript, clip, translations)
    assert bundle.english[0].start_s == 0
    assert bundle.english[-1].end_s == 4
    assert len(bundle.quality_report["clamps"]) == 4
    assert bundle.quality_report["needs_review"]
    assert transcript.model_dump() == before
    assert bundle.english[0].source_start_s == 9
    assert bundle.english[0].source_end_s == 15


@pytest.mark.parametrize(
    "values", [(0, 1, 0, 0), (1, 0, 0, 2), (float("nan"), 2, 0, 3), (0, float("inf"), 0, 3)]
)
def test_source_time_rejects_invalid_intervals(values):
    with pytest.raises(ValueError):
        source_to_clip(*values)


def test_source_time_is_exact_and_nonnegative():
    assert source_to_clip(12.25, 13.5, 10, 14) == (2.25, 3.5, [])
    assert source_to_clip(9, 16, 10, 14)[:2] == (0, 4)


def test_english_long_clause_splitting_preserves_every_word():
    text = (
        "The first sentence contains many carefully chosen words for this synthetic test; "
        "the next clause contains all its original details, with no shortened meaning. "
        "The final sentence also remains complete and accurately preserved."
    )
    config = SubtitleConfig(line_width=30)
    pieces = split_text(text, config)
    assert len(pieces) > 1
    assert " ".join(" ".join(pieces).split()) == text
    assert all(len(piece.splitlines()) <= 2 for piece in pieces)
    assert all(len(line) <= 30 for piece in pieces for line in piece.splitlines())
    transcript, clip, translations = artifacts(text_en=text)
    bundle = build_subtitles(transcript, clip, translations, config)
    assert all(c.estimated_timing for c in bundle.english)
    assert bundle.english[0].start_s == 0
    assert bundle.english[-1].end_s == 4
    assert all(a.end_s == b.start_s for a, b in zip(bundle.english, bundle.english[1:]))
    assert letters("".join(c.text for c in bundle.english)) == letters(text)
    assert bundle.quality_report["english"]["warning_counts"]["reading_speed"] > 0


def test_japanese_wrap_and_split_add_no_spaces_and_lose_no_characters():
    text = "これは合成テストです。元の日本語の文字を一つも消さずに保持します。" * 6
    pieces = split_text(text, SubtitleConfig(line_width=16))
    assert "".join(p.replace("\n", "") for p in pieces) == text
    assert not any(" " in p for p in pieces)


def test_unbreakable_word_is_preserved_and_warned():
    text = "A " + "a" * 80 + " word."
    wrapped = wrap_text(text)
    assert " ".join(wrapped.split()) == text
    transcript, clip, translations = artifacts(text_en=text)
    bundle = build_subtitles(transcript, clip, translations)
    assert bundle.quality_report["english"]["warning_counts"]["layout"] > 0
    assert bundle.quality_report["needs_review"]


def test_overlap_empty_and_short_invalid_intervals_are_reported():
    cues = [
        SubtitleCue("a", "s1", 0, 0.3, "Hello", 10, 10.3),
        SubtitleCue("b", "s2", 0.2, 0.5, "", 10.2, 10.5),
        SubtitleCue("c", "s3", 0.5, 2, "word " * 60, 10.5, 12),
    ]
    report = check_quality(cues, 1, SubtitleConfig())
    assert report["warning_counts"]["overlap"] == 1
    assert report["warning_counts"]["empty_text"] == 1
    assert report["warning_counts"]["too_short"] == 2
    assert report["warning_counts"]["invalid_interval"] == 1
    assert report["warning_counts"]["layout"] == 1
    assert report["needs_review"]
    assert check_quality([], 1, SubtitleConfig())["warning_percentages"]["reading_speed"] is None


def test_missing_unknown_and_nonoverlapping_segments_fail():
    transcript, clip, translations = artifacts()
    with pytest.raises(ValueError, match="Missing translations"):
        build_subtitles(transcript, clip, translations.model_copy(update={"translations": []}))
    with pytest.raises(ValueError, match="unknown"):
        build_subtitles(transcript, clip.model_copy(update={"segment_ids": ["fake"]}), translations)
    with pytest.raises(ValueError, match="does not overlap"):
        build_subtitles(transcript, clip.model_copy(update={"start_s": 20, "end_s": 24}), translations)


def test_human_text_edits_do_not_change_automatic_translation():
    transcript, clip, translations = artifacts()
    before = translations.model_dump()
    bundle = build_subtitles(transcript, clip, translations, edits={"s1": "A human correction."})
    assert bundle.english[0].text == "A human correction."
    assert translations.model_dump() == before
    with pytest.raises(ValueError, match="Unknown edited"):
        build_subtitles(transcript, clip, translations, edits={"not-real": "Hello"})
    with pytest.raises(ValueError, match="nonempty"):
        build_subtitles(transcript, clip, translations, edits={"s1": " "})


def test_subtitle_files_have_same_valid_timing_and_literal_content(tmp_path):
    text = r"A {literal} and \N and <i> literal text."
    transcript, clip, translations = artifacts(text_en=text)
    bundle = build_subtitles(transcript, clip, translations)
    paths = write_subtitles(bundle, tmp_path / "字幕 space's")
    srt_text = paths["en_srt"].read_text(encoding="utf-8")
    assert "{literal}" in srt_text
    assert r"\N" in srt_text
    assert "&lt;i&gt;" in srt_text
    ass_text = paths["en_ass"].read_text(encoding="utf-8")
    assert r"\{literal\}" in ass_text
    assert "\\\u2060N" in ass_text
    srt = pysubs2.load(paths["en_srt"], keep_html_tags=True)
    ass = pysubs2.load(paths["en_ass"])
    assert [(c.start, c.end) for c in srt] == [(c.start, c.end) for c in ass]
    assert srt[0].start == 0 and srt[-1].end == 4000
    assert "Outline" in ass_text and "Arial" in ass_text
    assert "これは合成テストです。" in paths["ja_srt"].read_text(encoding="utf-8")


def test_subcentisecond_clip_rejects_instead_of_emitting_invalid_subtitle():
    transcript, clip, translations = artifacts(start=10, end=10.001)
    with pytest.raises(ValueError, match="precision"):
        build_subtitles(transcript, clip, translations)


def test_creator_portrait_splitting_keeps_all_words_in_safe_zone(tmp_path):
    text = "A synthetic sentence with every word retained while the creator subtitles use a larger font."
    transcript, clip, translations = artifacts(text_en=text)
    config = SubtitleConfig(font_size=72, line_width=24, max_lines=2, margin_v=320)
    bundle = build_subtitles(transcript, clip, translations, config)
    output = write_creator_ass(bundle, tmp_path / "portrait.ass", config, width=1080, height=1920)
    subs = pysubs2.load(output)
    assert letters("".join(cue.text for cue in bundle.english)) == letters(text)
    assert all(len(cue.text.splitlines()) <= 2 for cue in bundle.english)
    assert all(len(line) <= 24 for cue in bundle.english for line in cue.text.splitlines())
    assert subs.styles["Default"].fontsize == 72
    assert subs.styles["Default"].marginv == 320
    assert subs[0].start == 0 and subs[-1].end == 4000
    assert not any(r"\k" in event.text for event in subs)


@pytest.mark.parametrize(
    "options",
    [
        {"formats": []},
        {"formats": ["shorts", "shorts"]},
        {"shorts_margin_v": 100},
        {"landscape_font_size": 200},
    ],
)
def test_youtube_configuration_rejects_unsafe_or_duplicate_presets(options):
    from vtubeclip.config import YouTubeExportConfig

    with pytest.raises(ValueError):
        YouTubeExportConfig(**options)

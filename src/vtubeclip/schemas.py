"""Shared validated artifacts. Time is seconds on the normalized source timeline."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TranslationMode(str, Enum):
    segment = "segment"
    context = "context"
    context_glossary = "context_glossary"


class Word(Schema):
    text: str
    start_s: FiniteFloat = Field(ge=0)
    end_s: FiniteFloat = Field(ge=0)
    probability: FiniteFloat | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def interval(self):
        if self.end_s < self.start_s:
            raise ValueError("word end precedes start")
        return self


class Segment(Schema):
    segment_id: str = Field(min_length=1)
    start_s: FiniteFloat = Field(ge=0)
    end_s: FiniteFloat = Field(gt=0)
    text_ja: str
    avg_logprob: FiniteFloat | None = None
    no_speech_prob: FiniteFloat | None = Field(default=None, ge=0, le=1)
    words: list[Word] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def interval(self):
        if self.end_s <= self.start_s:
            raise ValueError("segment duration must be positive")
        if any(w.start_s < self.start_s - 0.05 or w.end_s > self.end_s + 0.05 for w in self.words):
            raise ValueError("word outside segment")
        return self


class Video(Schema):
    video_id: str
    source_sha256: str
    source_path: str
    title: str = ""
    source_url: str | None = None
    creator: str = ""
    duration_s: FiniteFloat = Field(gt=0)
    source_offset_s: FiniteFloat = 0
    permission_note: str
    permission_confirmed: bool
    audio_track: int = Field(default=0, ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_rate: FiniteFloat = Field(gt=0)
    synthetic: bool = False


class Transcript(Schema):
    video_id: str
    duration_s: FiniteFloat = Field(gt=0)
    segments: list[Segment]
    model: str
    model_digest: str = "unresolved"
    language: str = "ja"
    synthetic: bool = False
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_segments(self):
        ids = [s.segment_id for s in self.segments]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate segment ID")
        if any(s.end_s > self.duration_s + 0.05 for s in self.segments):
            raise ValueError("segment outside source duration")
        if any(b.start_s < a.start_s for a, b in zip(self.segments, self.segments[1:])):
            raise ValueError("segments must be chronologically ordered")
        return self


class SummaryPoint(Schema):
    text_en: str = Field(min_length=1)
    evidence_segment_ids: list[str] = Field(min_length=1)


class Summary(Schema):
    title_en: str = Field(min_length=1)
    points: list[SummaryPoint]


class HighlightCandidate(Schema):
    title_en: str = Field(min_length=1)
    essence_en: str = ""
    setup_segment_id: str = ""
    payoff_segment_id: str = ""
    completeness_note: str = ""
    start_segment_id: str
    end_segment_id: str
    evidence_segment_ids: list[str] = Field(min_length=1)
    category: Literal[
        "anecdote", "humorous_dialogue", "gameplay_commentary", "explanation", "reaction_dialogue"
    ]
    selection_reason: str = Field(min_length=1)
    rubric_score: FiniteFloat = Field(ge=0, le=5)


class Clip(HighlightCandidate):
    clip_id: str
    start_s: FiniteFloat = Field(ge=0)
    end_s: FiniteFloat = Field(gt=0)
    segment_ids: list[str] = Field(min_length=1)
    review_flags: list[str] = Field(default_factory=list)
    selection_mode: str = "llm"

    @model_validator(mode="after")
    def interval(self):
        if self.end_s <= self.start_s:
            raise ValueError("clip duration must be positive")
        return self


class GlossaryEntry(Schema):
    source_term: str = Field(min_length=1)
    preferred_english: str = Field(min_length=1)
    entity_type: str
    note: str = ""
    provenance: str = Field(min_length=1)


class Translation(Schema):
    segment_id: str = Field(min_length=1)
    text_en: str = Field(min_length=1)
    uncertainty_note: str = ""
    applied_glossary_terms: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def nonempty(self):
        if not self.text_en.strip():
            raise ValueError("empty translation")
        return self


class TranslationSet(Schema):
    mode: TranslationMode
    translations: list[Translation]
    model: str
    model_digest: str
    synthetic: bool = False

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [x.segment_id for x in self.translations]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate translation target ID")
        return self

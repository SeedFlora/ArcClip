"""Profiles are explicit; research never silently changes devices or models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import Field, FiniteFloat, model_validator

from .schemas import Schema

ROOT = Path(__file__).resolve().parents[2]


class ASRConfig(Schema):
    model: str = "medium"
    device: Literal["cuda", "cpu"] = "cuda"
    compute_type: str = "int8_float16"
    language: Literal["ja"] = "ja"
    task: Literal["transcribe"] = "transcribe"
    beam_size: int = Field(default=5, ge=1)
    vad_filter: bool = True
    word_timestamps: bool = True
    chunk_seconds: int = Field(default=900, ge=30)
    timeout_s: int = Field(default=7200, gt=0)
    local_files_only: bool = True
    download_root: str = "models/asr"


class LLMConfig(Schema):
    model: str = "qwen3:8b"
    base_url: str = "http://localhost:11434"
    num_ctx: int = Field(default=4096, ge=1024)
    temperature: FiniteFloat = Field(default=0, ge=0)
    seed: int = 42
    timeout_s: int = Field(default=300, gt=0)
    retries: int = Field(default=2, ge=0, le=2)
    keep_alive: str = "10m"
    think: bool = False
    # None preserves Ollama's placement; 0 explicitly selects CPU inference.
    num_gpu: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def localhost_only(self):
        url = urlparse(self.base_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username
            or url.password
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise ValueError("Ollama must use plain HTTP on localhost without credentials")
        return self


class HighlightConfig(Schema):
    top_k: int = Field(default=3, ge=1, le=12)
    min_seconds: FiniteFloat = Field(default=30, gt=0)
    max_seconds: FiniteFloat = Field(default=90, gt=0)
    padding_segments: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def duration_range(self):
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds must be >= min_seconds")
        return self


class SubtitleConfig(Schema):
    max_lines: int = Field(default=2, ge=1)
    line_width: int = Field(default=42, ge=10)
    max_cps: FiniteFloat = Field(default=20, gt=0)
    min_duration_s: FiniteFloat = Field(default=0.5, gt=0)
    font_name: str = "Arial"
    font_size: int = Field(default=22, gt=0)
    margin_v: int = Field(default=40, ge=0)


class YouTubeExportConfig(Schema):
    """Creator export presets; independent of research subtitle formatting."""

    enabled: bool = True
    formats: list[Literal["landscape", "shorts"]] = Field(default_factory=lambda: ["landscape", "shorts"])
    font_name: str = "Arial"
    font_bold: bool = True
    outline_size: int = Field(default=4, ge=1, le=12)
    landscape_font_size: int = Field(default=60, ge=24, le=144)
    shorts_font_size: int = Field(default=72, ge=24, le=144)
    landscape_line_width: int = Field(default=38, ge=10, le=60)
    shorts_line_width: int = Field(default=24, ge=10, le=40)
    landscape_margin_v: int = Field(default=75, ge=75, le=300)
    shorts_margin_v: int = Field(default=320, ge=320, le=600)
    horizontal_safe_margin: int = Field(default=100, ge=100, le=250)

    @model_validator(mode="after")
    def unique_formats(self):
        if not self.formats or len(self.formats) != len(set(self.formats)):
            raise ValueError("YouTube formats must contain one or both unique presets")
        if not self.font_name.strip():
            raise ValueError("YouTube font name must contain nonempty text")
        return self


class Config(Schema):
    profile: str = "laptop"
    research: bool = False
    asr: ASRConfig = Field(default_factory=ASRConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    highlight: HighlightConfig = Field(default_factory=HighlightConfig)
    subtitle: SubtitleConfig = Field(default_factory=SubtitleConfig)
    youtube: YouTubeExportConfig = Field(default_factory=YouTubeExportConfig)
    context_before: int = Field(default=3, ge=0, le=3)
    context_after: int = Field(default=3, ge=0, le=3)
    prompt_version: str = "v1"

    @model_validator(mode="after")
    def research_clip_limit(self):
        if self.research and self.highlight.top_k > 3:
            raise ValueError("Research permits at most 3 highlights per source; application mode permits 12")
        return self


def load_config(profile: str | Path = "laptop") -> Config:
    path = Path(profile)
    if not path.is_file():
        path = ROOT / "configs" / f"{profile}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {profile}")
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

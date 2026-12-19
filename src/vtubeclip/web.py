"""Local FastAPI application for the VTubeClip dashboard.

Artifact reads and review edits share the existing pipeline's source-of-truth
files. Import, model calls and rendering are explicit persistent background jobs.
"""

from __future__ import annotations

import json
import re
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .cache import read_json, stable_hash
from .config import ROOT, Config, load_config
from .runtime_metrics import validated_runtime_row
from .schemas import Clip, Transcript, TranslationMode, Video
from .web_jobs import OPTION_TYPES, JobManager, project_id

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}
EXPORT_FILES = {
    "clip.mp4",
    "clip_subbed.mp4",
    "youtube_landscape.mp4",
    "youtube_shorts.mp4",
    "subtitles.youtube_landscape.ass",
    "subtitles.youtube_shorts.ass",
    "quality_report.youtube_landscape.json",
    "quality_report.youtube_shorts.json",
    "subtitles.en.srt",
    "subtitles.en.ass",
    "subtitles.ja.srt",
    "title.txt",
    "caption.txt",
    "posting.md",
    "editorial.json",
    "metadata.json",
    "quality_report.json",
    "translations.automatic.json",
    "translations.edited.json",
    "edits.json",
}
PROJECT_FILES = {
    "summary.md",
    "editorial.md",
    "summary.json",
    "clips.json",
    "transcript.json",
    "editorial.json",
}
MODES = {mode.value for mode in TranslationMode}
YOUTUBE_FORMATS = {
    "landscape": ("youtube_landscape.mp4", "Video biasa · 16:9"),
    "shorts": ("youtube_shorts.mp4", "YouTube Shorts · 9:16"),
}


def _export_settings(project: Path, *, config: Config | None = None) -> dict:
    config = config or Config.model_validate(_json(project / "config.json", {}))
    return {
        "subtitle_font_size": config.youtube.landscape_font_size,
        "shorts_font_size": config.youtube.shorts_font_size,
        "render_formats": config.youtube.formats,
        "youtube_enabled": config.youtube.enabled and not config.research,
        "locked": config.research,
    }


def _source_statistics(projects: list[dict]) -> dict:
    """Count source videos once and union sampled analysis intervals per source."""
    sources: dict[str, dict] = {}
    for project in projects:
        key = project["source_sha256"]
        source = sources.setdefault(key, {"duration": 0, "ranges": [], "analyzed": False})
        source["duration"] = max(source["duration"], project["duration_s"])
        source["analyzed"] = source["analyzed"] or project["analyzed"]
        if project["analyzed_duration_s"]:
            sample = project.get("sample")
            if sample:
                start = max(0, sample.get("start_s", 0))
                end = min(project["duration_s"], sample.get("end_s", start))
                if end > start:
                    source["ranges"].append((start, end))
    analyzed_duration = 0
    for source in sources.values():
        intervals = sorted(source["ranges"])
        if not intervals:
            continue
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end:
                end = max(end, next_end)
            else:
                analyzed_duration += end - start
                start, end = next_start, next_end
        analyzed_duration += end - start
    return {
        "video_count": len(sources),
        "analysis_count": len(projects),
        "analyzed_video_count": sum(source["analyzed"] for source in sources.values()),
        "source_duration_s": sum(source["duration"] for source in sources.values()),
        "analyzed_duration_s": analyzed_duration,
    }


def _json(path: Path, default=None):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return default


def _url(value) -> str | None:
    """A recorded original-source URL, stripped; anything else counts as not recorded."""
    return (value.strip() or None) if isinstance(value, str) else None


def _safe_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise HTTPException(404, "File tidak ditemukan")
    return path


def _artifact_url(ident: str, kind: str, mode: str, clip_id: str, name: str) -> str:
    return f"/api/projects/{ident}/artifacts/{kind}/{mode}/{quote(clip_id, safe='')}/{quote(name, safe='')}"


def _runtime(project: Path) -> list[dict]:
    path = project / "runtime.jsonl"
    if not path.is_file():
        return []
    rows = []
    try:
        # Read only the recent tail even for a long-lived project.
        with path.open("rb") as handle:
            offset = max(0, path.stat().st_size - 100_000)
            handle.seek(offset)
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
        for line in lines[-60:]:
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(validated_runtime_row(value))
            except ValueError:
                continue
    except OSError:
        pass
    return rows


class ProjectStore:
    def __init__(self, output_root: Path, *, include_synthetic: bool = False):
        self.root = output_root.resolve()
        self.include_synthetic = include_synthetic

    def folders(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        rows = []
        for folder in self.root.iterdir():
            # Direct video projects only: nested engineering and research runs
            # cannot inflate the user's actual video library.
            if not folder.name.startswith("video_") or not folder.is_dir() or folder.is_symlink():
                continue
            if folder.resolve().parent != self.root or not (folder / "video.json").is_file():
                continue
            try:
                video = Video.model_validate(read_json(folder / "video.json"))
            except (OSError, ValueError):
                continue
            if video.synthetic and not self.include_synthetic:
                continue
            rows.append(folder)
        return rows

    def folder(self, ident: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{24}", ident):
            raise HTTPException(404, "Video tidak ditemukan")
        for folder in self.folders():
            if project_id(folder) == ident:
                return folder
        raise HTTPException(404, "Video tidak ditemukan")

    def clip(self, project: Path, clip_id: str) -> dict:
        clips = _json(project / "clips.json", [])
        found = next((item for item in clips if item.get("clip_id") == clip_id), None)
        if found is None:
            raise HTTPException(404, "Klip tidak ditemukan")
        return found

    def exports(
        self,
        project: Path,
        ident: str,
        clip: Clip,
        editorial: dict,
        review: dict,
        *,
        effective_transcript_hash: str | None,
        settings: dict,
    ) -> list[dict]:
        exports = []
        stored_video = _json(project / "video.json", {})
        current_source_url = _url(stored_video.get("source_url") if isinstance(stored_video, dict) else None)
        for kind in ("exports_reviewed", "exports"):
            for mode in sorted(MODES):
                folder = project / kind / mode / clip.clip_id
                metadata = _json(folder / "metadata.json", {})
                if metadata.get("status") != "completed":
                    continue
                video = folder / "clip_subbed.mp4"
                if not video.is_file() or not video.resolve().is_relative_to(project.resolve()):
                    continue
                old_clip = metadata.get("clip", {})
                stale = []
                if old_clip.get("start_s") != clip.start_s or old_clip.get("end_s") != clip.end_s:
                    stale.append("Batas klip berubah; export ulang untuk menerapkan koreksi.")
                if effective_transcript_hash and metadata.get("transcript_provenance", {}).get(
                    "artifact_hash"
                ):
                    if metadata["transcript_provenance"]["artifact_hash"] != effective_transcript_hash:
                        stale.append(
                            "Dialog berubah sejak export ini dibuat; export ulang untuk menerapkan koreksi."
                        )
                legacy_trans = review.get("clips", {}).get(clip.clip_id, {}).get("translations", {})
                current_trans = (
                    review.get("translation_edits", {}).get(mode, {}).get(clip.clip_id, legacy_trans)
                )
                exported_trans = metadata.get("edits", {}).get("translations", {})
                if current_trans != exported_trans:
                    stale.append(
                        "Subtitle berubah sejak export ini dibuat; export ulang untuk menerapkan koreksi."
                    )
                posted = metadata.get("editorial", {})
                if editorial and any(
                    posted.get(key) != editorial.get(key) for key in ("title_id", "caption_id", "essence_id")
                ):
                    stale.append("Judul/caption berubah; export ulang untuk memperbarui file posting.")
                exported_video = metadata.get("video")
                exported_url = _url(
                    exported_video.get("source_url") if isinstance(exported_video, dict) else None
                )
                if posted and exported_url != current_source_url:
                    stale.append("URL sumber berubah; export ulang untuk memperbarui file posting.")
                files = []
                formats = []
                for format_id, (filename, label) in YOUTUBE_FORMATS.items():
                    item = metadata.get("youtube_variants", {}).get(format_id, {})
                    candidate = folder / filename
                    if (
                        item.get("status") != "completed"
                        or item.get("filename") != filename
                        or not candidate.is_file()
                        or not candidate.resolve().is_relative_to(project.resolve())
                        or not isinstance(item.get("width"), int)
                        or not isinstance(item.get("height"), int)
                        or item["width"] <= 0
                        or item["height"] <= 0
                    ):
                        continue
                    expected_font = settings[
                        "subtitle_font_size" if format_id == "landscape" else "shorts_font_size"
                    ]
                    format_stale = bool(stale) or item.get("subtitle_font_size") != expected_font
                    formats.append(
                        {
                            "id": format_id,
                            "label": label,
                            "filename": filename,
                            "video_url": _artifact_url(ident, kind, mode, clip.clip_id, filename),
                            "width": item["width"],
                            "height": item["height"],
                            "aspect_ratio": item.get("aspect_ratio"),
                            "frame_rate": item.get("frame_rate"),
                            "subtitle_font_size": item.get("subtitle_font_size"),
                            "stale": format_stale,
                            "needs_review": bool(item.get("needs_review")),
                        }
                    )
                for name in sorted(EXPORT_FILES):
                    if name.startswith(("youtube_", "subtitles.youtube_", "quality_report.youtube_")):
                        if not any(
                            name
                            in {
                                item["filename"],
                                f"subtitles.youtube_{item['id']}.ass",
                                f"quality_report.youtube_{item['id']}.json",
                            }
                            for item in formats
                        ):
                            continue
                    candidate = folder / name
                    if candidate.is_file() and candidate.resolve().is_relative_to(project.resolve()):
                        files.append(
                            {"name": name, "url": _artifact_url(ident, kind, mode, clip.clip_id, name)}
                        )
                exports.append(
                    {
                        "mode": mode,
                        "reviewed": kind == "exports_reviewed",
                        "video_url": _artifact_url(ident, kind, mode, clip.clip_id, "clip_subbed.mp4"),
                        "files": files,
                        "formats": formats,
                        "stale": bool(stale),
                        "stale_warnings": stale,
                    }
                )
        return exports

    def detail(self, project: Path, *, detailed: bool = True) -> dict:
        from .export import _edited_clip

        video = Video.model_validate(read_json(project / "video.json"))
        ident = project_id(project)
        transcript_data = _json(project / "transcript.json", {})
        transcript = None
        if transcript_data:
            try:
                transcript = Transcript.model_validate(transcript_data)
            except ValidationError:
                pass
        review = _json(project / "review.json", {})
        settings = _json(project / "editorial_settings.json", {})
        project_config = Config.model_validate(_json(project / "config.json", {}))
        export_settings = _export_settings(project, config=project_config)
        # Share one exact snapshot across this request's clips and export modes.
        # A later request rereads artifacts and recomputes the digest, so every
        # transcript/review edit still invalidates existing exports immediately.
        effective_transcript = transcript
        current_ja = review.get("transcript", {})
        if transcript and current_ja:
            effective_transcript = transcript.model_copy(
                update={
                    "segments": [
                        segment.model_copy(
                            update={"text_ja": current_ja.get(segment.segment_id, segment.text_ja)}
                        )
                        for segment in transcript.segments
                    ]
                }
            )
        effective_transcript_hash = stable_hash(effective_transcript) if effective_transcript else None
        fallback = _json(project / "model_fallback.json", {})
        records = {
            item["clip_id"]: item for item in _json(project / "editorial.json", []) if "clip_id" in item
        }
        clips = []
        for raw in _json(project / "clips.json", []):
            try:
                automatic = Clip.model_validate(raw)
                clip = (
                    _edited_clip(automatic, transcript, review.get("clips", {}).get(automatic.clip_id, {}))
                    if transcript
                    else automatic
                )
            except (ValidationError, ValueError):
                continue
            original = records.get(clip.clip_id, {})
            edited = review.get("editorial_edits", {}).get(clip.clip_id, {})
            editorial = {
                **original,
                **{
                    key: edited[key]
                    for key in ("title_id", "caption_id", "essence_id", "evidence_segment_ids")
                    if key in edited
                },
            }
            warnings = []
            if original and (
                original.get("source_segment_ids") != clip.segment_ids
                or original.get("source_start_s") != clip.start_s
                or original.get("source_end_s") != clip.end_s
            ):
                warnings.append("Batas klip berubah sejak judul/caption dibuat.")
            if editorial and not set(editorial.get("evidence_segment_ids", [])) <= set(clip.segment_ids):
                warnings.append("Sebagian bukti cerita berada di luar batas klip.")
            if original and edited and edited.get("automatic_editorial_hash") != stable_hash(original):
                warnings.append("Koreksi judul/caption mengacu pada draft sebelumnya.")
            if original and transcript:
                source_ids = set(original.get("source_segment_ids", []))
                raw_digest = stable_hash(
                    [
                        {"segment_id": segment.segment_id, "text_ja": segment.text_ja}
                        for segment in transcript.segments
                        if segment.segment_id in source_ids
                    ]
                )
                current_digest = stable_hash(
                    [
                        {
                            "segment_id": segment.segment_id,
                            "text_ja": review.get("transcript", {}).get(segment.segment_id, segment.text_ja),
                        }
                        for segment in transcript.segments
                        if segment.segment_id in source_ids
                    ]
                )
                if current_digest != (original.get("source_text_digest") or raw_digest):
                    warnings.append("Dialog telah dikoreksi sejak judul/caption dibuat.")
            exports = self.exports(
                project,
                ident,
                clip,
                editorial,
                review,
                effective_transcript_hash=effective_transcript_hash,
                settings=export_settings,
            )
            preview_url = None
            saved_preview = _json(
                project / ".web" / "previews" / f"{stable_hash(clip.clip_id)[:24]}.json", {}
            )
            preview_path = saved_preview.get("path", "")
            if (
                re.fullmatch(r"previews/[0-9a-f]{20}\.mp4", preview_path)
                and saved_preview.get("start_s") == clip.start_s
                and saved_preview.get("end_s") == clip.end_s
            ):
                try:
                    _safe_file(project, preview_path)
                    preview_url = f"/api/projects/{ident}/{preview_path}"
                except HTTPException:
                    pass
            flags = list(dict.fromkeys(clip.review_flags))
            thumbnail_version = stable_hash(
                {"source": video.source_sha256, "start": clip.start_s, "end": clip.end_s}
            )[:12]
            clips.append(
                {
                    "id": clip.clip_id,
                    "title": editorial.get("title_id") or clip.title_en,
                    "caption": editorial.get("caption_id", ""),
                    "essence": editorial.get("essence_id") or clip.essence_en,
                    "start_s": clip.start_s,
                    "end_s": clip.end_s,
                    "duration_s": clip.end_s - clip.start_s,
                    "start_segment_id": clip.start_segment_id,
                    "end_segment_id": clip.end_segment_id,
                    "category": clip.category,
                    "rubric_score": clip.rubric_score,
                    "selection_reason": clip.selection_reason,
                    "selection_mode": clip.selection_mode,
                    "needs_review": bool(
                        original.get("needs_review")
                        or flags
                        or warnings
                        or not original
                        or clip.selection_mode == "assistant_curated_from_asr"
                    ),
                    "rubric_score_evaluated": clip.selection_mode != "assistant_curated_from_asr",
                    "review_note": original.get("review_note", "")
                    or ("Judul dan inti cerita belum dibuat." if not original else ""),
                    "review_flags": flags,
                    "stale_warnings": warnings,
                    "evidence_segment_ids": editorial.get("evidence_segment_ids", clip.evidence_segment_ids),
                    "segment_ids": clip.segment_ids,
                    "editorial_generated": bool(original),
                    "editorial_reviewed": bool(edited),
                    "editorial_review_origin": edited.get("review_origin"),
                    "thumbnail_url": f"/api/projects/{ident}/thumbnail?clip_id={quote(clip.clip_id, safe='')}&v={thumbnail_version}",
                    "exports": exports,
                    "preview_url": preview_url,
                }
            )
        sample = _json(project / "sampling.json")
        if not sample and transcript:
            metadata = transcript.metadata
            if metadata.get("sample_end_s") is not None:
                start, end = metadata.get("sample_start_s", 0), metadata["sample_end_s"]
                sample = {"start_s": start, "end_s": end, "duration_s": end - start}
        # A transcript's source duration is not proof that all of it was analyzed.
        analyzed_duration = (
            min(
                video.duration_s,
                max(0, sample.get("duration_s", sample.get("end_s", 0) - sample.get("start_s", 0))),
            )
            if sample and transcript
            else 0
        )
        stage_rows = []
        for path in (project / "status").glob("*.json"):
            item = _json(path)
            if isinstance(item, dict):
                stage_rows.append(item)
        highlight_stage = next((row for row in stage_rows if row.get("stage") == "highlights"), {})
        if any(clip["selection_mode"] == "assistant_curated_from_asr" for clip in clips):
            story_selection_status = "curated"
        elif any(clip["selection_mode"] == "llm_partial" for clip in clips):
            story_selection_status = "partial"
        elif highlight_stage.get("status") in {"failed", "running"}:
            story_selection_status = highlight_stage["status"]
        elif highlight_stage.get("status") == "completed":
            story_selection_status = "completed" if clips else "no_story"
        else:
            story_selection_status = "not_run"
        ready_count = sum(bool(clip["exports"]) for clip in clips)
        review_count = sum(clip["needs_review"] for clip in clips)
        status = "ready" if ready_count else "analyzed" if transcript else "imported"
        if review_count:
            status = "review"
        if any(row.get("status") == "failed" for row in stage_rows):
            status = "error"
        important = _json(project / "summary.json", {})
        updated = max(
            (path.stat().st_mtime for path in project.glob("*.json") if path.is_file()),
            default=project.stat().st_mtime,
        )
        result = {
            "id": ident,
            "title": video.title or Path(video.source_path).stem,
            "creator": video.creator,
            "creator_display_name": settings.get("creator_display_name") or video.creator or "Kreator",
            "duration_s": video.duration_s,
            "width": video.width,
            "height": video.height,
            "source_available": Path(video.source_path).is_file(),
            "source_path": video.source_path,
            "source_sha256": video.source_sha256,
            "synthetic": video.synthetic,
            "thumbnail_url": f"/api/projects/{ident}/thumbnail?v={video.source_sha256[:12]}",
            "source_url": f"/api/projects/{ident}/source",
            "original_source_url": video.source_url,
            "audio_track": video.audio_track,
            "status": status,
            "clip_count": len(clips),
            "story_count": sum(bool(clip["essence"].strip()) for clip in clips),
            "important_topic_count": len(important.get("points", [])),
            "ready_clip_count": ready_count,
            "review_clip_count": review_count,
            "analyzed_duration_s": analyzed_duration,
            "analyzed": bool(transcript),
            "story_selection_status": story_selection_status,
            "llm_model": project_config.llm.model,
            "model_fallback": {
                key: fallback[key]
                for key in ("requested_model", "actual_model", "needs_review")
                if key in fallback
            }
            if fallback
            else None,
            "sample": sample,
            "updated_at": datetime.fromtimestamp(updated, timezone.utc).isoformat(),
            "clips": clips,
        }
        if detailed:
            summary_scope = _json(project / "summary_scope.json", {})
            selected_summary = summary_scope.get("kind") == "selected_conversation_windows" or str(
                summary_scope.get("scope", "")
            ).startswith("Selected conversation windows only")
            translation_settings = _json(project / "translation_settings.json", {})
            glossary_path = translation_settings.get("glossary_path")
            translations = {}
            for mode in sorted(MODES):
                artifact = _json(project / "translations" / f"{mode}.json", {})
                values = {item["segment_id"]: item["text_en"] for item in artifact.get("translations", [])}
                for edits in review.get("translation_edits", {}).get(mode, {}).values():
                    values.update(edits)
                if values:
                    translations[mode] = values
            result.update(
                transcript=[
                    {
                        "segment_id": segment.segment_id,
                        "start_s": segment.start_s,
                        "end_s": segment.end_s,
                        "text_ja": review.get("transcript", {}).get(segment.segment_id, segment.text_ja),
                        "automatic_text_ja": segment.text_ja,
                        "review_flags": segment.review_flags,
                    }
                    for segment in transcript.segments
                ]
                if transcript
                else [],
                summary=important or None,
                summary_scope_kind="selected_conversation_windows" if selected_summary else None,
                translations=translations,
                translation_modes=[
                    {"mode": mode, "count": len(values)} for mode, values in translations.items()
                ],
                stages=stage_rows,
                runtime=_runtime(project),
                downloads=[
                    {"name": name, "url": f"/api/projects/{ident}/files/{name}"}
                    for name in sorted(PROJECT_FILES)
                    if (project / name).is_file()
                ],
                permission_note=video.permission_note,
                permission_confirmed=video.permission_confirmed,
                glossary_path=glossary_path,
                saved_glossary_available=bool(glossary_path and Path(glossary_path).is_file()),
                export_settings=export_settings,
            )
        return result

    def list(self) -> list[dict]:
        rows = []
        for folder in self.folders():
            try:
                rows.append(self.detail(folder, detailed=False))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["process", "editorial", "translate", "export", "preview"]
    project_id: str | None = None
    options: dict = Field(default_factory=dict)


class EditorialReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title_id: str = Field(min_length=1, max_length=180)
    caption_id: str = Field(min_length=1, max_length=1000)
    essence_id: str = Field(min_length=1, max_length=600)
    evidence_segment_ids: list[str] | None = Field(default=None, min_length=1, max_length=3)


class ClipReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_segment_id: str = Field(min_length=1)
    end_segment_id: str = Field(min_length=1)
    translations: dict[str, str] = Field(default_factory=dict)
    transcript_edits: dict[str, str] = Field(default_factory=dict)
    mode: TranslationMode | None = None


def create_app(
    output_root: Path = ROOT / "outputs",
    frontend_dist: Path = ROOT / "frontend" / "dist",
    *,
    start_worker: bool = True,
    include_synthetic: bool = False,
) -> FastAPI:
    store = ProjectStore(Path(output_root), include_synthetic=include_synthetic)
    jobs = JobManager(Path(output_root))
    frontend_dist = Path(frontend_dist).resolve()

    @asynccontextmanager
    async def lifespan(_app):
        if start_worker:
            jobs.start()
        try:
            yield
        finally:
            jobs.close()

    app = FastAPI(title="VTubeClip Local", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    app.state.jobs = jobs

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        hostname = request.url.hostname
        if hostname not in {"127.0.0.1", "localhost", "::1"}:
            return JSONResponse({"detail": "Dashboard hanya menerima host localhost"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.scheme != request.url.scheme or parsed.netloc.lower() != request.url.netloc.lower():
                    return JSONResponse(
                        {"detail": "Permintaan perubahan harus berasal dari dashboard yang sama"},
                        status_code=403,
                    )
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Permintaan lintas situs ditolak"}, status_code=403)
            if request.headers.get("content-type", "").split(";")[0].lower() != "application/json":
                # Cancellation/retry are bodyless but use the same browser JSON convention.
                return JSONResponse({"detail": "Gunakan request JSON dari dashboard lokal"}, status_code=415)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.exception_handler(KeyError)
    async def missing(_request, exc):
        return JSONResponse({"detail": str(exc).strip("'")}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def busy(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/api/health")
    def health():
        return {"app": "vtubeclip", "status": "ok"}

    @app.get("/api/projects")
    def projects():
        return {"projects": store.list()}

    @app.get("/api/dashboard")
    def dashboard():
        projects = store.list()
        job_rows = jobs.list()
        active = {job["project_id"] for job in job_rows if job["status"] in {"queued", "running"}}
        for project in projects:
            if project["id"] in active:
                project["status"] = "processing"
        stats = {
            **_source_statistics(projects),
            "clip_count": sum(project["clip_count"] for project in projects),
            "story_count": sum(project["story_count"] for project in projects),
            "important_topic_count": sum(project["important_topic_count"] for project in projects),
            "ready_clip_count": sum(project["ready_clip_count"] for project in projects),
            "review_clip_count": sum(project["review_clip_count"] for project in projects),
        }
        stories = [
            {
                **clip,
                "project_id": project["id"],
                "project_title": project["title"],
                "creator": project["creator_display_name"],
                "source_sha256": project["source_sha256"],
            }
            for project in projects
            for clip in project["clips"]
        ]
        unique_stories = {}
        for story in stories:
            key = (story["source_sha256"], round(story["start_s"], 3), round(story["end_s"], 3))
            previous = unique_stories.get(key)

            def priority(item):
                return item["editorial_reviewed"], bool(item["exports"]), item["editorial_generated"]

            if previous is None or priority(story) > priority(previous):
                unique_stories[key] = story
        stories = list(unique_stories.values())
        stories.sort(key=lambda row: (bool(row["essence"]), row["rubric_score"]), reverse=True)
        stats.update(
            clip_count=len(stories),
            story_count=sum(bool(story["essence"].strip()) for story in stories),
            ready_clip_count=sum(bool(story["exports"]) for story in stories),
            review_clip_count=sum(story["needs_review"] for story in stories),
            ready_video_variant_count=sum(
                len(
                    {
                        variant["id"]
                        for export in story["exports"]
                        for variant in export["formats"]
                        if not export["stale"] and not variant["stale"]
                    }
                )
                for story in stories
            ),
        )
        topics = [
            {"project_id": project["id"], "project_title": project["title"], **point}
            for project in projects
            for point in _json(store.folder(project["id"]) / "summary.json", {}).get("points", [])
        ]
        return {
            "stats": stats,
            "projects": projects,
            "stories": stories,
            "important_topics": topics,
            "jobs": job_rows,
        }

    @app.get("/api/projects/{ident}")
    def project_detail(ident: str):
        return store.detail(store.folder(ident))

    @app.get("/api/jobs")
    def job_list():
        return {"jobs": jobs.list()}

    @app.get("/api/jobs/{ident}")
    def job_detail(ident: str):
        return {"job": jobs.get(ident)}

    @app.post("/api/jobs", status_code=202)
    def create_job(body: JobRequest):
        try:
            options = OPTION_TYPES[body.action].model_validate(body.options)
        except ValidationError as exc:
            errors = "; ".join(error["msg"] for error in exc.errors())
            raise HTTPException(422, errors) from exc
        project = None
        if body.action == "process":
            if body.project_id:
                raise HTTPException(422, "Import video baru tidak memakai project_id")
            source = Path(options.source_path).expanduser().resolve()
            if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
                raise HTTPException(
                    422, "Path harus menunjuk file video lokal MP4, MKV, MOV, atau WebM yang tersedia"
                )
            options.source_path = str(source)
        else:
            if not body.project_id:
                raise HTTPException(422, "Pilih video sebelum menjalankan aksi ini")
            project = store.folder(body.project_id)
            if not (project / "transcript.json").is_file():
                raise HTTPException(409, "Analisis video terlebih dahulu untuk menyiapkan transkrip")
            if body.action in {"editorial", "export", "preview"} and not _json(project / "clips.json", []):
                raise HTTPException(409, "Belum ada kandidat klip pada video ini")
            if body.action == "preview":
                raw = store.clip(project, options.clip_id)
                detail = store.detail(project)
                effective = next(clip for clip in detail["clips"] if clip["id"] == raw["clip_id"])
                if options.start_s is None:
                    options.start_s = effective["start_s"]
                if options.end_s is None:
                    options.end_s = effective["end_s"]
                video = Video.model_validate(read_json(project / "video.json"))
                if (
                    options.end_s <= options.start_s
                    or options.end_s > video.duration_s
                    or options.end_s - options.start_s > 120
                ):
                    raise HTTPException(422, "Preview harus berada dalam video dan maksimal 120 detik")
            if (
                body.action == "export"
                and not (project / "translations" / f"{options.mode.value}.json").is_file()
            ):
                raise HTTPException(409, "Terjemahkan mode subtitle ini sebelum export")
            if (
                body.action == "export"
                and (options.subtitle_font_size is not None or options.render_formats is not None)
                and _export_settings(project)["locked"]
            ):
                raise HTTPException(409, "Pengaturan render eksperimen penelitian dibekukan.")
        if body.action in {"process", "translate"}:
            glossary = options.glossary_path
            if options.mode == TranslationMode.context_glossary and not glossary and project:
                glossary = _json(project / "translation_settings.json", {}).get("glossary_path")
            if glossary:
                glossary_path = Path(glossary).expanduser().resolve()
                if not glossary_path.is_file() or glossary_path.suffix.lower() != ".csv":
                    raise HTTPException(422, "Glossary harus berupa path file CSV lokal yang tersedia")
                from .translate import load_glossary

                try:
                    entries = load_glossary(glossary_path)
                except (ValueError, OSError) as exc:
                    raise HTTPException(422, f"Glossary tidak valid: {exc}") from exc
                if not entries:
                    raise HTTPException(422, "Glossary CSV tidak berisi entri")
                options.glossary_path = str(glossary_path)
            elif options.mode == TranslationMode.context_glossary:
                raise HTTPException(
                    422, "Mode M2 membutuhkan path glossary CSV; pilih mode konteks atau tambahkan glossary"
                )
        return {"job": jobs.submit(body.action, options.model_dump(mode="json"), project)}

    @app.post("/api/jobs/{ident}/cancel")
    def cancel_job(ident: str):
        return {"job": jobs.cancel(ident)}

    @app.post("/api/jobs/{ident}/retry", status_code=202)
    def retry_job(ident: str):
        # Revalidate source/project paths before retrying a persisted request.
        previous = jobs._read(ident)
        if previous["status"] not in {"failed", "cancelled", "interrupted"}:
            raise HTTPException(409, "Job ini belum dapat dicoba ulang")
        return create_job(
            JobRequest(
                action=previous["action"],
                project_id=previous["project_id"] if previous["action"] != "process" else None,
                options={**previous["options"], "resume": True},
            )
        )

    @app.put("/api/projects/{ident}/clips/{clip_id}/editorial")
    def save_editorial(ident: str, clip_id: str, body: EditorialReview):
        from .pipeline import save_editorial_review

        project = store.folder(ident)
        store.clip(project, clip_id)
        save_editorial_review(
            project,
            clip_id,
            body.title_id,
            body.caption_id,
            body.essence_id,
            evidence_segment_ids=body.evidence_segment_ids,
        )
        return {"project": store.detail(project)}

    @app.put("/api/projects/{ident}/clips/{clip_id}/review")
    def save_clip_review(ident: str, clip_id: str, body: ClipReview):
        from .pipeline import save_review

        project = store.folder(ident)
        store.clip(project, clip_id)
        save_review(
            project,
            clip_id,
            body.start_segment_id,
            body.end_segment_id,
            body.translations,
            body.transcript_edits,
            mode=body.mode.value if body.mode else None,
        )
        return {"project": store.detail(project)}

    @app.get("/api/projects/{ident}/source")
    def source(ident: str):
        video = Video.model_validate(read_json(store.folder(ident) / "video.json"))
        path = Path(video.source_path).resolve()
        if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
            raise HTTPException(404, "Video sumber tidak tersedia di lokasi yang tercatat")
        return FileResponse(path)

    @app.get("/api/projects/{ident}/artifacts/{kind}/{mode}/{clip_id}/{name}")
    def artifact(ident: str, kind: str, mode: str, clip_id: str, name: str, download: bool = False):
        project = store.folder(ident)
        store.clip(project, clip_id)
        if kind not in {"exports", "exports_reviewed"} or mode not in MODES or name not in EXPORT_FILES:
            raise HTTPException(404, "Artifact tidak ditemukan")
        path = _safe_file(project, f"{kind}/{mode}/{clip_id}/{name}")
        if _json(path.parent / "metadata.json", {}).get("status") != "completed":
            raise HTTPException(404, "Export belum selesai")
        return FileResponse(path, filename=path.name if download or path.suffix != ".mp4" else None)

    @app.get("/api/projects/{ident}/files/{name}")
    def project_file(ident: str, name: str):
        if name not in PROJECT_FILES:
            raise HTTPException(404, "Artifact tidak ditemukan")
        return FileResponse(_safe_file(store.folder(ident), name), filename=name)

    @app.get("/api/projects/{ident}/previews/{name}")
    def preview(ident: str, name: str):
        if not re.fullmatch(r"[0-9a-f]{20}\.mp4", name):
            raise HTTPException(404, "Preview tidak ditemukan")
        return FileResponse(_safe_file(store.folder(ident), f"previews/{name}"))

    @app.get("/api/projects/{ident}/thumbnail")
    def thumbnail(ident: str, clip_id: str | None = None, v: str = ""):
        from .media import MediaError, executable, run_command

        project = store.folder(ident)
        video = Video.model_validate(read_json(project / "video.json"))
        if not Path(video.source_path).is_file():
            raise HTTPException(404, "Sumber gambar tidak tersedia")
        sample = _json(project / "sampling.json", {})
        at = sample.get("start_s", 0) + min(15, max(0, sample.get("duration_s", video.duration_s)) / 2)
        if clip_id:
            # A cached poster needs only current clip bounds, not a complete
            # catalog build with every export's provenance checks.
            from .export import _edited_clip

            try:
                clip = Clip.model_validate(store.clip(project, clip_id))
                edits = _json(project / "review.json", {}).get("clips", {}).get(clip_id, {})
                if "start_s" in edits or "end_s" in edits:
                    transcript = Transcript.model_validate(read_json(project / "transcript.json"))
                    clip = _edited_clip(clip, transcript, edits)
            except (OSError, ValueError, TypeError) as exc:
                raise HTTPException(404, "Klip tidak ditemukan") from exc
            at = clip.start_s + min(5, (clip.end_s - clip.start_s) / 2)
        at = min(max(0, at + video.source_offset_s), max(0, video.duration_s - 0.1))
        key = stable_hash({"source": video.source_sha256, "at": at, "width": 640, "version": 1})[:24]
        folder = project / ".web" / "thumbnails"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"{key}.jpg"
        try:
            with FileLock(str(folder / f"{key}.lock"), timeout=5):
                if not output.is_file():
                    temporary = folder / f"{key}.partial.jpg"
                    run_command(
                        [
                            executable("ffmpeg"),
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-ss",
                            str(at),
                            "-i",
                            video.source_path,
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=640:-2",
                            "-q:v",
                            "3",
                            str(temporary),
                        ],
                        timeout=30,
                    )
                    if not temporary.is_file() or temporary.stat().st_size == 0:
                        raise MediaError("FFmpeg tidak menghasilkan gambar")
                    temporary.replace(output)
        except (Timeout, MediaError, OSError) as exc:
            raise HTTPException(503, f"Gambar preview belum tersedia: {exc}") from exc
        return FileResponse(
            output, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
        )

    @app.get("/api/system")
    def system():
        from .media import MediaError, executable

        config = load_config("laptop")
        try:
            ffmpeg_available = bool(executable("ffmpeg"))
        except MediaError:
            ffmpeg_available = False
        ollama = {"available": False, "models": [], "loaded_models": [], "error": None}
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                tags = client.get(config.llm.base_url + "/api/tags")
                tags.raise_for_status()
                loaded = client.get(config.llm.base_url + "/api/ps")
                loaded.raise_for_status()
            ollama.update(
                available=True,
                models=tags.json().get("models", []),
                loaded_models=loaded.json().get("models", []),
            )
        except (httpx.HTTPError, ValueError) as exc:
            ollama["error"] = str(exc)
        usage = shutil.disk_usage(store.root if store.root.exists() else store.root.parent)
        return {
            "application": "VTubeClip Local",
            "version": "0.1.0",
            "profiles": ["laptop", "cpu"],
            "models": {"asr": config.asr.model, "llm": config.llm.model},
            "ffmpeg_available": ffmpeg_available,
            "ollama": ollama,
            "storage": {
                "outputs_path": str(store.root),
                "project_count": len(store.folders()),
                "free_bytes": usage.free,
                "total_bytes": usage.total,
            },
            "constraints": {
                "max_top_k": 12,
                "min_clip_s": config.highlight.min_seconds,
                "max_clip_s": config.highlight.max_seconds,
            },
            "local_only": True,
        }

    @app.get("/{path:path}")
    def frontend(path: str):
        if path.startswith("api/") or path == "api":
            raise HTTPException(404, "Endpoint tidak ditemukan")
        candidate = (frontend_dist / path).resolve()
        if path and candidate.is_relative_to(frontend_dist) and candidate.is_file():
            return FileResponse(candidate)
        # Missing asset paths must not receive the SPA HTML with a misleading 200.
        if path.startswith("assets/") or Path(path).suffix:
            raise HTTPException(404, "File frontend tidak ditemukan")
        index = frontend_dist / "index.html"
        if not index.is_file():
            raise HTTPException(
                503, "Frontend belum dibangun. Jalankan npm ci dan npm run build di folder frontend."
            )
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app

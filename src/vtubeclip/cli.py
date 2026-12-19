"""Command line entry point; all application work uses the shared pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from .config import ROOT, Config, load_config
from .schemas import TranslationMode

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

app = typer.Typer(no_args_is_help=True, help="VTubeClip Local: video Jepang → draft subtitle Inggris lokal")


def _error(error: Exception):
    typer.echo(f"Gagal: {type(error).__name__}: {error}", err=True)
    raise typer.Exit(1)


@app.command()
def serve(port: Annotated[int, typer.Option(min=1024, max=65535)] = 8765):
    """Start the local dashboard and API at http://127.0.0.1:8765."""
    import uvicorn

    from .web import create_app

    typer.echo(f"Dashboard: http://127.0.0.1:{port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="info")


@app.command()
def doctor(profile: str = "laptop", infer: bool = False, output: Path | None = None):
    """Check installation/assets. --infer also probes real Ollama JSON output."""
    from .cache import atomic_json
    from .doctor import doctor as inspect

    try:
        report = inspect(load_config(profile), infer=infer)
        if output:
            atomic_json(output, report)
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ready"]:
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as error:
        _error(error)


@app.command()
def run(
    input: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    profile: str = "laptop",
    mode: TranslationMode | None = None,
    top_k: Annotated[int, typer.Option(min=1, max=12)] = 3,
    glossary: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    title: str = "",
    creator: str = "",
    creator_display_name: str | None = None,
    source_url: str | None = None,
    permission_note: str = "",
    permission_confirmed: bool = False,
    audio_track: Annotated[int, typer.Option(min=0)] = 0,
    output_root: Path = ROOT / "outputs",
    resume: bool = True,
    analysis_only: bool = False,
    skip_render: bool = False,
    sample_start_s: float = 0,
    sample_end_s: float | None = None,
):
    """Import, transcribe, summarize, select, translate and render a local video."""
    from .pipeline import process_video

    try:
        config = load_config(profile)
        config.highlight.top_k = top_k
        config = Config.model_validate(config.model_dump())
        project = process_video(
            input,
            config,
            output_root,
            title=title,
            creator=creator,
            creator_display_name=creator_display_name,
            source_url=source_url,
            permission_note=permission_note,
            permission_confirmed=permission_confirmed,
            audio_track=audio_track,
            mode=mode,
            glossary=glossary,
            resume=resume,
            translate=not analysis_only,
            render=not skip_render and not analysis_only,
            sample_start_s=sample_start_s,
            sample_end_s=sample_end_s,
            progress=lambda stage, state, detail: typer.echo(f"{stage}: {state} {detail}"),
        )
        typer.echo(f"Project: {project}")
    except Exception as error:
        _error(error)


@app.command("translate")
def translate_command(
    project: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    mode: TranslationMode | None = None,
    glossary: Annotated[Path | None, typer.Option(exists=True)] = None,
    profile: str | None = None,
    all_segments: bool = False,
    targets: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Text file with one segment ID per line; translates exactly these IDs without the selector.",
        ),
    ] = None,
    resume: bool = True,
):
    """Translate selected clips, --all-segments for full-video subtitles, or --targets FILE."""
    from .pipeline import explicit_targets_dir, translate_project

    try:
        target_ids = (
            [line.strip() for line in targets.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if targets
            else None
        )
        result = translate_project(
            project,
            load_config(profile) if profile else None,
            mode,
            glossary,
            resume=resume,
            all_segments=all_segments,
            target_ids=target_ids,
        )
        if target_ids is None:
            typer.echo(f"{result.mode.value}: {len(result.translations)} translated target segments")
        else:
            folder = explicit_targets_dir(project.resolve(), [t.segment_id for t in result.translations])
            typer.echo(
                f"{result.mode.value}: {len(result.translations)} explicit target segments -> "
                f"{folder / (result.mode.value + '.json')}"
            )
    except Exception as error:
        _error(error)


@app.command("export")
def export_command(
    project: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    mode: TranslationMode | None = None,
    resume: bool = True,
    automatic: bool = False,
):
    """Render source clip and English subtitle video; use saved review by default."""
    from .pipeline import export_project

    try:
        result = export_project(project, mode=mode, resume=resume, use_edits=not automatic)
        typer.echo(f"Exported {len(result)} clips from {project}")
    except Exception as error:
        _error(error)


@app.command("editorial")
def editorial_command(
    project: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    creator_display_name: str | None = None,
    resume: bool = True,
):
    """Generate Indonesian titles, captions and essence from the selected clip dialogue."""
    from .pipeline import editorialize_project

    try:
        records = editorialize_project(project, creator_display_name=creator_display_name, resume=resume)
        for record in records:
            typer.echo(f"{record.clip_id}: {record.title_id}\n{record.caption_id}")
    except Exception as error:
        _error(error)


@app.command()
def experiment(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = ROOT / "configs" / "research.yaml",
    glossary: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    output_root: Path = ROOT / "outputs",
    resume: bool = True,
    frozen_clips: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="CSV source_id,clip_id,start_s,end_s,annotator_id,selection_origin (source seconds): "
            "independently selected clips replace the LLM selector.",
        ),
    ] = None,
):
    """Freeze clips once and run M0/M1/M2 under the same research settings."""
    from .experiment import run_experiment

    try:
        result = run_experiment(
            manifest,
            load_config(config),
            output_root,
            glossary=glossary,
            resume=resume,
            frozen_clips=frozen_clips,
        )
        typer.echo(f"Experiment: {result}")
    except Exception as error:
        _error(error)


@app.command()
def evaluate(
    experiment: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    references: Annotated[Path | None, typer.Option(exists=True)] = None,
    ratings: Annotated[Path | None, typer.Option(exists=True)] = None,
):
    """Compute actual metrics; missing references/ratings remain unavailable."""
    from .evaluation import evaluate_experiment

    try:
        report = evaluate_experiment(experiment, references=references, ratings=ratings)
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    except Exception as error:
        _error(error)


@app.command("prepare-models")
def prepare_models(profile: str = "laptop", asr_only: bool = False, llm_only: bool = False):
    """Explicit online asset download. Normal pipeline defaults to offline ASR."""
    import shutil
    import subprocess

    from faster_whisper.utils import download_model

    try:
        config = load_config(profile)
        if asr_only and llm_only:
            raise ValueError("Choose at most one of --asr-only / --llm-only")
        if not llm_only:
            if Path(config.asr.model).is_dir():
                typer.echo(f"ASR local directory: {config.asr.model}")
            else:
                path = download_model(config.asr.model, cache_dir=config.asr.download_root)
                typer.echo(f"ASR snapshot: {path}")
        if not asr_only:
            ollama = shutil.which("ollama")
            if not ollama:
                raise RuntimeError("Install Ollama and start it before model preparation")
            subprocess.run([ollama, "pull", config.llm.model], check=True, shell=False)
            typer.echo(f"Ollama model downloaded: {config.llm.model}")
    except Exception as error:
        _error(error)


if __name__ == "__main__":
    app()

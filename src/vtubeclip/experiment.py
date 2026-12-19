"""Controlled genuine-data experiments; selection is frozen before translation."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path

from .config import Config
from .runtime_metrics import validated_runtime_row
from .schemas import Clip, Transcript, TranslationMode, TranslationSet, Video

MANIFEST_FIELDS = [
    "video_id",
    "input_path",
    "title",
    "creator",
    "source_url",
    "permission_note",
    "permission_confirmed",
    "source_group_id",
    "split",
    "sample_start_s",
    "sample_end_s",
    "synthetic",
]
CLIP_FIELDS = [
    "source_id",
    "source_group_id",
    "video_id",
    "creator",
    "split",
    "clip_id",
    "project_path",
    "start_s",
    "end_s",
    "duration_s",
    "segment_ids_json",
    "synthetic",
]
OUTPUT_FIELDS = [
    "source_id",
    "clip_id",
    "segment_id",
    "mode",
    "start_s",
    "end_s",
    "text_ja",
    "text_en",
    "uncertainty_note",
    "status",
    "error",
    "synthetic",
]
REFERENCE_FIELDS = [
    "source_id",
    "clip_id",
    "segment_id",
    "reference_ja",
    "reference_en",
    "annotator_id",
    "reviewer_id",
    "reference_status",
    "silent_reference",
    "synthetic",
]
RATING_FIELDS = [
    "item_id",
    "rater_id",
    "faithfulness",
    "fluency",
    "term_errors",
    "term_occurrences",
    "additions",
    "omissions",
    "comment",
    "synthetic",
]
ERROR_FIELDS = ["source_id", "clip_id", "segment_id", "mode", "stage", "error"]
RUNTIME_FIELDS = [
    "timestamp_utc",
    "source_id",
    "stage",
    "mode",
    "duration_s",
    "requested_audio_s",
    "processed_audio_s",
    "rtf",
    "cache_hit",
    "status",
    "model_load_s",
    "ram_peak_mb",
    "vram_peak_mb",
    "resource_note",
    "llm_metrics_json",
    "metrics_integrity_json",
]
# Independently selected clips (times in source seconds) replacing the LLM selector.
FROZEN_CLIP_FIELDS = ["source_id", "clip_id", "start_s", "end_s", "annotator_id", "selection_origin"]


class ExperimentIntegrityError(ValueError):
    """Contamination/configuration drift stops the run instead of becoming a score."""


def truth(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Atomic CSV write, preserving blanks as blanks (never replacing with zero)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".csv-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def runtime_row(recorded: dict, source_id: str) -> dict:
    """Retain observed denominators and machine-readable request/cache metrics."""
    result = dict(validated_runtime_row(recorded), source_id=source_id)
    result.setdefault(
        "mode",
        next(
            (mode.value for mode in TranslationMode if recorded.get("stage", "").endswith("_" + mode.value)),
            "",
        ),
    )
    if "llm_metrics" in result:
        result["llm_metrics_json"] = json.dumps(
            result["llm_metrics"], ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    if "metrics_integrity" in result:
        result["metrics_integrity_json"] = json.dumps(
            result["metrics_integrity"], ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    return result


def read_manifest(path: Path) -> list[dict]:
    """Validate permission, preregistered intervals, and broadcast-group split."""
    rows = read_csv(path)
    if not rows:
        raise ValueError("Manifest is empty: add genuine permitted source videos first")
    required = set(MANIFEST_FIELDS)
    if not required.issubset(rows[0]):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(rows[0]))}")
    ids, groups, inputs = set(), {}, {}
    for row in rows:
        identifier = row["video_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in ids:
            raise ValueError("video_id must be unique and contain only ASCII letters, digits, _ or -")
        ids.add(identifier)
        if truth(row["synthetic"]):
            raise ValueError("Synthetic/mock fixtures are prohibited in genuine experiments")
        if row["synthetic"].strip().lower() not in {"false", "0", "no"}:
            raise ValueError("Explicit synthetic=false is required for every source")
        if not truth(row["permission_confirmed"]) or not row["permission_note"].strip():
            raise ValueError("Every source requires a permission declaration and note")
        if not row["creator"].strip() or not row["source_group_id"].strip():
            raise ValueError("creator and source_group_id are required")
        if row["split"] not in {"development", "test"}:
            raise ValueError("split must be development or test")
        url = (row.get("source_url") or "").strip()
        if url and not re.fullmatch(r"https?://\S+", url, flags=re.IGNORECASE):
            raise ValueError("source_url must be blank or an http(s) URL")
        row["source_url"] = url
        group = row["source_group_id"]
        if group in groups and groups[group] != row["split"]:
            raise ValueError(f"Source-group leakage across splits: {group}")
        groups[group] = row["split"]
        source = Path(row["input_path"]).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Input video not found: {source}")
        if str(source) in inputs and inputs[str(source)] != row["split"]:
            raise ValueError("The same input video cannot occur in both splits")
        inputs[str(source)] = row["split"]
        row["input_path"] = str(source)
        start, end = float(row["sample_start_s"]), float(row["sample_end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or not 900 <= end - start <= 1800:
            raise ValueError("Research samples must be preregistered finite 15–30 minute intervals")
        row["sample_start_s"], row["sample_end_s"] = start, end
    return rows


def create_annotation_templates(
    experiment: Path, clips: list[dict], outputs: list[dict], seed: int = 42
) -> None:
    """Blank human fields, opaque per-item IDs, randomized order, private mapping."""
    experiment = Path(experiment)
    ref_rows, seen = [], set()
    for output in outputs:
        key = (output["source_id"], output["clip_id"], output["segment_id"])
        if key not in seen:
            seen.add(key)
            ref_rows.append(dict(zip(["source_id", "clip_id", "segment_id"], key), synthetic=False))
    if not (experiment / "reference_template.csv").exists():
        write_csv(experiment / "reference_template.csv", ref_rows, REFERENCE_FIELDS)
    existing = (
        read_csv(experiment / "private" / "blinding_map.csv")
        if (experiment / "private" / "blinding_map.csv").exists()
        else []
    )
    existing_ids = {(item["source_id"], item["clip_id"], item["mode"]): item["item_id"] for item in existing}
    generator = random.Random(seed)
    clip_order = list(clips)
    generator.shuffle(clip_order)
    by_clip = {}
    for output in outputs:
        by_clip.setdefault((output["source_id"], output["clip_id"], output["mode"]), []).append(output)
    mapping, items, ratings = [], [], []
    for clip in clip_order:
        modes = [mode.value for mode in TranslationMode]
        generator.shuffle(modes)
        for mode in modes:
            candidate_id = "B" + f"{generator.getrandbits(64):016x}"
            item_id = existing_ids.get((clip["source_id"], clip["clip_id"], mode), candidate_id)
            rows = sorted(
                by_clip.get((clip["source_id"], clip["clip_id"], mode), []),
                key=lambda row: float(row["start_s"]),
            )
            mapping.append(
                {"item_id": item_id, "source_id": clip["source_id"], "clip_id": clip["clip_id"], "mode": mode}
            )
            items.append(
                {
                    "item_id": item_id,
                    "project_path": clip["project_path"],
                    "start_s": clip["start_s"],
                    "end_s": clip["end_s"],
                    "text_en": " ".join(row["text_en"] for row in rows),
                    "output_status": "completed"
                    if rows and all(row["status"] == "completed" for row in rows)
                    else "failed",
                }
            )
            for rater in ("R1", "R2"):
                ratings.append({"item_id": item_id, "rater_id": rater, "synthetic": False})
    write_csv(
        experiment / "private" / "blinding_map.csv", mapping, ["item_id", "source_id", "clip_id", "mode"]
    )
    write_csv(
        experiment / "blinded_items.csv",
        items,
        ["item_id", "project_path", "start_s", "end_s", "text_en", "output_status"],
    )
    # Never overwrite human work placed into an existing template.
    if not (experiment / "ratings_template.csv").exists():
        write_csv(experiment / "ratings_template.csv", ratings, RATING_FIELDS)


def read_frozen_clips(path: Path, rows: list[dict], config: Config) -> dict[str, list[dict]]:
    """Validate an independently selected clip list before any inference.

    Every clip must belong to a test source of the manifest, lie inside its
    preregistered sample and respect the configured highlight duration bounds.
    Clip IDs are ASCII and unique per source, clips of one source must not
    overlap, and selection_origin is required. Returns each source's clips in
    time order with float bounds.
    """
    table = read_csv(Path(path))
    if not table:
        raise ValueError("Frozen clip list is empty")
    missing = set(FROZEN_CLIP_FIELDS) - set(table[0])
    if missing:
        raise ValueError(f"Frozen clip list missing columns: {sorted(missing)}")
    tests = {row["video_id"]: row for row in rows if row["split"] == "test"}
    grouped: dict[str, list[dict]] = {}
    for line, item in enumerate(table, 2):
        if None in item or any(item.get(field) is None for field in FROZEN_CLIP_FIELDS):
            raise ValueError(f"Malformed frozen clip row {line}")
        source = tests.get(item["source_id"])
        if source is None:
            raise ValueError(f"Frozen clip row {line}: source_id must be a test source of the manifest")
        try:
            start, end = float(item["start_s"]), float(item["end_s"])
        except ValueError:
            raise ValueError(
                f"Frozen clip row {line}: start_s/end_s must be numbers (source seconds)"
            ) from None
        if not (math.isfinite(start) and math.isfinite(end)) or not (
            source["sample_start_s"] <= start < end <= source["sample_end_s"]
        ):
            raise ValueError(f"Frozen clip row {line} lies outside its preregistered sample")
        if not config.highlight.min_seconds <= end - start <= config.highlight.max_seconds:
            raise ValueError(f"Frozen clip row {line}: duration is outside the preregistered bounds")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", item["clip_id"]):
            raise ValueError(
                f"Frozen clip row {line}: clip_id must contain only ASCII letters, digits, _ or -"
            )
        if not item["selection_origin"].strip():
            raise ValueError(f"Frozen clip row {line}: selection_origin is required")
        grouped.setdefault(item["source_id"], []).append({**item, "start_s": start, "end_s": end})
    for source_id, items in grouped.items():
        items.sort(key=lambda clip: (clip["start_s"], clip["end_s"]))
        if len({clip["clip_id"] for clip in items}) != len(items):
            raise ValueError(f"Frozen clip IDs must be unique within source {source_id}")
        for first, second in zip(items, items[1:]):
            if second["start_s"] < first["end_s"]:
                raise ValueError(
                    f"Frozen clips {first['clip_id']} and {second['clip_id']} of source {source_id} overlap"
                )
    return grouped


def frozen_clip_objects(transcript: Transcript, items: list[dict]) -> list[Clip]:
    """Frozen bounds cover every intersecting whole ASR segment, as reviewed bounds do."""
    clips = []
    for item in items:
        start, end = item["start_s"], item["end_s"]
        selected = [s for s in transcript.segments if s.start_s < end and s.end_s > start]
        if not selected:
            raise ExperimentIntegrityError(f"Frozen clip {item['clip_id']} contains no ASR dialogue")
        clips.append(
            Clip(
                clip_id="frozen-" + item["clip_id"],
                title_en="Frozen clip " + item["clip_id"],
                start_segment_id=selected[0].segment_id,
                end_segment_id=selected[-1].segment_id,
                evidence_segment_ids=[selected[0].segment_id],
                # Placeholders: the external list carries no category or rubric score.
                category="explanation",
                selection_reason=(
                    f"Independent selection ({item['selection_origin'].strip()}; "
                    f"annotator {item['annotator_id'].strip() or 'not recorded'})"
                ),
                rubric_score=0,
                start_s=start,
                end_s=end,
                segment_ids=[s.segment_id for s in selected],
                selection_mode="frozen_external",
            )
        )
    return clips


def _artifacts(project: Path, expected_mode: str = "llm") -> tuple[Video, Transcript, list[Clip]]:
    video = Video.model_validate_json((project / "video.json").read_text(encoding="utf-8"))
    transcript = Transcript.model_validate_json((project / "transcript.json").read_text(encoding="utf-8"))
    clips = [
        Clip.model_validate(item) for item in json.loads((project / "clips.json").read_text(encoding="utf-8"))
    ]
    if video.synthetic or transcript.synthetic:
        raise ExperimentIntegrityError("Synthetic pipeline artifacts cannot enter an experiment")
    if video.video_id != transcript.video_id:
        raise ExperimentIntegrityError("Video/transcript ID mismatch")
    segments = {segment.segment_id: segment for segment in transcript.segments}
    if len({clip.clip_id for clip in clips}) != len(clips):
        raise ExperimentIntegrityError("Duplicate frozen clip IDs")
    for clip in clips:
        if clip.selection_mode != expected_mode:
            raise ExperimentIntegrityError(
                "The core experiment requires the same genuine LLM highlight configuration"
                if expected_mode == "llm"
                else f"One selection mode per run: expected {expected_mode}, found {clip.selection_mode}"
            )
        if clip.end_s > video.duration_s or any(
            identifier not in segments for identifier in clip.segment_ids
        ):
            raise ExperimentIntegrityError("Frozen clip references an invalid source interval or segment")
    return video, transcript, clips


def run_experiment(
    manifest: Path,
    config: Config,
    output_root: Path = Path("outputs"),
    glossary: Path | None = None,
    resume: bool = True,
    frozen_clips: Path | None = None,
) -> Path:
    """Run M0/M1/M2 using one ASR and one frozen clip selection per source.

    frozen_clips (CSV with FROZEN_CLIP_FIELDS) replaces the LLM selector with an
    independently selected list: Phase 1 runs ASR only (no summary, selection or
    LLM preflight), and Phase 2 translates all modes on exactly those clips.
    """
    from .cache import atomic_json, file_sha256, project_lock, stable_hash
    from .pipeline import export_project, process_video, translate_project

    if not config.research:
        raise ValueError("Use a profile with research=true; fallback is prohibited")
    if glossary is None or not Path(glossary).is_file():
        raise ValueError("The three-mode experiment requires a curated glossary with provenance")
    # Reuse the translator's validated CSV parser; references never reach prompts.
    from .translate import load_glossary

    entries = load_glossary(Path(glossary))
    if not entries or any("synthetic" in entry.provenance.lower() for entry in entries):
        raise ValueError("Research glossary must contain genuine curated entries with provenance")
    rows = read_manifest(Path(manifest))
    frozen_items = read_frozen_clips(Path(frozen_clips), rows, config) if frozen_clips is not None else None
    selection_mode = "llm" if frozen_items is None else "frozen_external"
    sources = {row["video_id"]: file_sha256(Path(row["input_path"])) for row in rows}
    # Catch renamed duplicates even when a mistaken group identifier was entered.
    hash_splits = {}
    for row in rows:
        digest = sources[row["video_id"]]
        if digest in hash_splits and hash_splits[digest] != row["split"]:
            raise ValueError("Identical source content leaks across development and test")
        hash_splits[digest] = row["split"]
    prompt_directory = Path(__file__).parent / "prompts"
    identity = {
        "manifest": rows,
        "sources": sources,
        "config": config.model_dump(mode="json"),
        "glossary_sha256": file_sha256(Path(glossary)),
        "prompt_sha256": {path.name: file_sha256(path) for path in sorted(prompt_directory.glob("*.txt"))},
    }
    if frozen_clips is not None:
        # Only added when given, so identities of selector-based experiments are unchanged.
        identity["frozen_clips_sha256"] = file_sha256(Path(frozen_clips))
    experiment = Path(output_root).resolve() / ("experiment_" + stable_hash(identity)[:16])
    experiment.mkdir(parents=True, exist_ok=True)
    with project_lock(experiment):
        state_file = experiment / "experiment.json"
        state = (
            json.loads(state_file.read_text(encoding="utf-8"))
            if state_file.exists()
            else {
                "schema_version": 1,
                "synthetic": False,
                "identity": identity,
                "sources": {},
                "seed": config.llm.seed,
            }
        )
        if state["identity"] != identity:
            raise ValueError("Frozen experiment identity changed; create a new experiment")
        if state["sources"] and not resume:
            raise ValueError("Frozen experiment exists; use resume or a new configuration/output directory")
        ratings_file = experiment / "ratings.csv"
        rating_template = experiment / "ratings_template.csv"
        if ratings_file.exists() or (
            rating_template.exists()
            and any(
                row.get("faithfulness", "").strip() or row.get("fluency", "").strip()
                for row in read_csv(rating_template)
            )
        ):
            raise ValueError(
                "Human ratings already exist; freeze automatic outputs and evaluate instead of rerunning inference"
            )
        state["status"] = "running"
        atomic_json(state_file, state)
        write_csv(experiment / "manifest.csv", rows, MANIFEST_FIELDS)
        state["manifest_sha256"] = file_sha256(experiment / "manifest.csv")
        outputs, clip_rows, errors, runtimes, prepared = [], [], [], [], []
        experiment_started = time.perf_counter()
        phase = "preparation"

        def flush():
            # Upstream verification must not overwrite already frozen automatic
            # outputs/manifests when a resume attempt is rejected.
            if phase == "translation":
                write_csv(experiment / "clip_manifest.csv", clip_rows, CLIP_FIELDS)
                write_csv(experiment / "system_outputs.csv", outputs, OUTPUT_FIELDS)
            write_csv(experiment / "error_cases.csv", errors, ERROR_FIELDS)
            write_csv(experiment / "runtime.csv", runtimes, RUNTIME_FIELDS)

        def integrity_failure(source_id, stage, exc):
            errors.append({"source_id": source_id, "stage": stage, "error": f"{type(exc).__name__}: {exc}"})
            state["status"] = "failed"
            atomic_json(state_file, state)
            flush()

        # Phase 1: select every source before observing any mode's translation.
        for row in rows:
            # Development data is declared and hashed, but excluded from test scores.
            if row["split"] != "test":
                continue
            source_id = row["video_id"]
            frozen = state["sources"].get(source_id)
            try:
                if frozen:
                    project = Path(frozen["project_path"])
                    for filename, digest in frozen["artifact_hashes"].items():
                        if file_sha256(project / filename) != digest:
                            raise ExperimentIntegrityError(
                                f"Frozen upstream artifact changed: {source_id}/{filename}"
                            )
                else:
                    project = process_video(
                        Path(row["input_path"]),
                        config,
                        experiment / "projects",
                        title=row["title"],
                        creator=row["creator"],
                        source_url=row["source_url"] or None,
                        permission_note=row["permission_note"],
                        permission_confirmed=True,
                        mode=TranslationMode.context,
                        glossary=None,
                        resume=resume,
                        translate=False,
                        render=False,
                        sample_start_s=row["sample_start_s"],
                        sample_end_s=row["sample_end_s"],
                        analyze=frozen_items is None,
                    )
                    if frozen_items is not None:
                        transcript = Transcript.model_validate_json(
                            (project / "transcript.json").read_text(encoding="utf-8")
                        )
                        atomic_json(
                            project / "clips.json",
                            frozen_clip_objects(transcript, frozen_items.get(source_id, [])),
                        )
                video, transcript, clips = _artifacts(project, selection_mode)
                if video.source_sha256 != sources[source_id]:
                    raise ExperimentIntegrityError(
                        "Pipeline source hash does not match the preregistered input"
                    )
                if (
                    transcript.model != config.asr.model
                    or not transcript.model_digest
                    or transcript.model_digest == "unresolved"
                ):
                    raise ExperimentIntegrityError(
                        "ASR model/digest is not the frozen research configuration"
                    )
                if any(
                    clip.start_s < row["sample_start_s"] or clip.end_s > row["sample_end_s"] for clip in clips
                ):
                    raise ExperimentIntegrityError("Highlight lies outside the preregistered sample")
                if not frozen:
                    eligible_clips = []
                    for clip in clips:
                        duration = clip.end_s - clip.start_s
                        if (
                            clip.review_flags
                            or not config.highlight.min_seconds <= duration <= config.highlight.max_seconds
                        ):
                            errors.append(
                                {
                                    "source_id": source_id,
                                    "clip_id": clip.clip_id,
                                    "stage": "highlights",
                                    "error": "Candidate excluded before translation: needs_review or duration outside preregistered bounds",
                                }
                            )
                        else:
                            eligible_clips.append(clip)
                    # Preserve the unedited automatic selection and freeze the
                    # deterministic eligible subset used by all three modes.
                    atomic_json(project / "clips.unfiltered.json", clips)
                    clips = eligible_clips
                    atomic_json(project / "clips.json", clips)
                    artifact_names = ["video.json", "transcript.json", "clips.json", "config.json"]
                    artifact_names.extend(
                        name
                        for name in ("summary.json", "llm_model.json", "sampling.json", "environment.json")
                        if (project / name).exists()
                    )
                    frozen = {
                        "project_path": str(project),
                        "artifact_hashes": {name: file_sha256(project / name) for name in artifact_names},
                        "asr_model": transcript.model,
                        "asr_digest": transcript.model_digest,
                    }
                    state["sources"][source_id] = frozen
                    atomic_json(state_file, state)
                for clip in clips:
                    clip_rows.append(
                        {
                            "source_id": source_id,
                            "source_group_id": row["source_group_id"],
                            "video_id": video.video_id,
                            "creator": row["creator"],
                            "split": row["split"],
                            "clip_id": clip.clip_id,
                            "project_path": str(project),
                            "start_s": clip.start_s,
                            "end_s": clip.end_s,
                            "duration_s": clip.end_s - clip.start_s,
                            "segment_ids_json": json.dumps(clip.segment_ids),
                            "synthetic": False,
                        }
                    )
                if not clips:
                    errors.append(
                        {
                            "source_id": source_id,
                            "stage": "highlights",
                            "error": "No valid highlight candidates; source retained in dataset counts"
                            if frozen_items is None
                            else "No frozen clips listed for this source; source retained in dataset counts",
                        }
                    )
                prepared.append((source_id, project, transcript, clips, frozen))
            except Exception as exc:
                if isinstance(exc, ExperimentIntegrityError):
                    integrity_failure(source_id, "preparation", exc)
                    raise
                errors.append(
                    {"source_id": source_id, "stage": "preparation", "error": f"{type(exc).__name__}: {exc}"}
                )
            flush()
        candidate_manifest = experiment / ".clip_manifest.candidate.csv"
        write_csv(candidate_manifest, clip_rows, CLIP_FIELDS)
        clip_manifest_hash = file_sha256(candidate_manifest)
        if state.get("frozen_clip_manifest_sha256") not in (None, clip_manifest_hash):
            candidate_manifest.unlink()
            error = ExperimentIntegrityError(
                "Frozen clip manifest changed; failed preparations cannot add clips to the same experiment after observing test outputs"
            )
            integrity_failure("", "freeze", error)
            raise error
        os.replace(candidate_manifest, experiment / "clip_manifest.csv")
        state["frozen_clip_manifest_sha256"] = clip_manifest_hash
        atomic_json(state_file, state)
        phase = "translation"
        # Phase 2: each call receives only its specified context/glossary.
        for source_id, project, transcript, clips, frozen in prepared:
            segment_map = {segment.segment_id: segment for segment in transcript.segments}
            target_ids = {identifier for clip in clips for identifier in clip.segment_ids}
            for mode in TranslationMode:
                translated, mode_error = {}, ""
                try:
                    if file_sha256(Path(glossary)) != identity["glossary_sha256"]:
                        raise ExperimentIntegrityError("Glossary changed after experiment freeze")
                    if {
                        path.name: file_sha256(path) for path in sorted(prompt_directory.glob("*.txt"))
                    } != identity["prompt_sha256"]:
                        raise ExperimentIntegrityError("Prompt templates changed after experiment freeze")
                    for filename, digest in frozen["artifact_hashes"].items():
                        if file_sha256(project / filename) != digest:
                            raise ExperimentIntegrityError("Frozen ASR/clip artifact changed between modes")
                    if target_ids:
                        result = translate_project(
                            project,
                            config,
                            mode,
                            Path(glossary) if mode == TranslationMode.context_glossary else None,
                            resume=resume,
                            all_segments=False,
                        )
                        if not isinstance(result, TranslationSet) or result.synthetic or result.mode != mode:
                            raise ExperimentIntegrityError("Wrong-mode or synthetic translation artifact")
                        if (
                            result.model != config.llm.model
                            or not result.model_digest
                            or result.model_digest == "unresolved"
                        ):
                            raise ExperimentIntegrityError(
                                "Actual LLM model/digest does not match a reproducible research run"
                            )
                        if state.get("llm_digest") not in (None, result.model_digest):
                            raise ExperimentIntegrityError("LLM digest changed between sources or modes")
                        state["llm_digest"] = result.model_digest
                        atomic_json(state_file, state)
                        translated = {item.segment_id: item for item in result.translations}
                        if set(translated) != target_ids:
                            raise ExperimentIntegrityError("Translation targets differ from the frozen clips")
                        export_project(project, config, mode=mode, resume=resume)
                except Exception as exc:
                    if isinstance(exc, ExperimentIntegrityError):
                        integrity_failure(source_id, "translation", exc)
                        raise
                    mode_error = f"{type(exc).__name__}: {exc}"
                    errors.append(
                        {
                            "source_id": source_id,
                            "mode": mode.value,
                            "stage": "translation_or_export",
                            "error": mode_error,
                        }
                    )
                for clip in clips:
                    for identifier in clip.segment_ids:
                        segment, item = segment_map[identifier], translated.get(identifier)
                        outputs.append(
                            {
                                "source_id": source_id,
                                "clip_id": clip.clip_id,
                                "segment_id": identifier,
                                "mode": mode.value,
                                "start_s": segment.start_s,
                                "end_s": segment.end_s,
                                "text_ja": segment.text_ja,
                                "text_en": item.text_en if item else "",
                                "uncertainty_note": item.uncertainty_note if item else "",
                                "status": "completed" if item else "failed",
                                "error": mode_error if not item else "",
                                "synthetic": False,
                            }
                        )
                flush()
            runtime_file = project / "runtime.jsonl"
            if runtime_file.exists():
                for line in runtime_file.read_text(encoding="utf-8").splitlines():
                    recorded = json.loads(line)
                    runtimes.append(runtime_row(recorded, source_id))
        flush()
        # Preparation failures can leave valuable stage runtime in a partial
        # project even though process_video could not return that project's path.
        prepared_paths = {project for _, project, _, _, _ in prepared}
        for video_path in sorted((experiment / "projects").glob("*/video.json")):
            project = video_path.parent
            if project in prepared_paths:
                continue
            metadata = json.loads(video_path.read_text(encoding="utf-8"))
            sampling_path = project / "sampling.json"
            sampling = json.loads(sampling_path.read_text(encoding="utf-8")) if sampling_path.exists() else {}
            source_row = next(
                (
                    row
                    for row in rows
                    if row["split"] == "test"
                    and metadata.get("source_sha256") == sources[row["video_id"]]
                    and sampling.get("start_s") == row["sample_start_s"]
                    and sampling.get("end_s") == row["sample_end_s"]
                ),
                None,
            )
            runtime_path = project / "runtime.jsonl"
            if source_row and runtime_path.exists():
                for line in runtime_path.read_text(encoding="utf-8").splitlines():
                    recorded = json.loads(line)
                    runtimes.append(runtime_row(recorded, source_row["video_id"]))
        flush()
        create_annotation_templates(experiment, clip_rows, outputs, seed=config.llm.seed)
        if not (experiment / "audit_template.csv").exists():
            write_csv(
                experiment / "audit_template.csv",
                [{"source_id": row["source_id"], "clip_id": row["clip_id"]} for row in clip_rows],
                [
                    "source_id",
                    "clip_id",
                    "reviewer_id",
                    "summary_evidence_supported",
                    "utterance_boundaries_intact",
                    "context_sufficient",
                    "comment",
                ],
            )
        state.update(
            status="completed_with_failures" if errors else "completed",
            total_wall_s=time.perf_counter() - experiment_started,
            frozen_clip_manifest_sha256=file_sha256(experiment / "clip_manifest.csv"),
            system_outputs_sha256=file_sha256(experiment / "system_outputs.csv"),
            error_count=len(errors),
            evaluation_status="NOT_EVALUATED",
        )
        atomic_json(state_file, state)
    return experiment

"""Reference-grounded research metrics; missing human evidence remains unavailable."""

from __future__ import annotations

import itertools
import json
import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from .experiment import ERROR_FIELDS, read_csv, truth, write_csv
from .runtime_metrics import validated_runtime_row
from .schemas import TranslationMode

CER_NORMALIZATION = (
    "Unicode NFKC; remove all Unicode whitespace and punctuation (category P*); preserve case, kanji and kana"
)
METRIC_FIELDS = ["scope", "source_id", "mode", "metric", "value", "n", "status", "signature"]
MODES = [mode.value for mode in TranslationMode]


def normalize_japanese(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def corpus_cer(references: list[str], hypotheses: list[str]) -> dict:
    """Total S+D+I / total reference characters, including silent-reference insertions."""
    from jiwer import process_characters

    if len(references) != len(hypotheses):
        raise ValueError("CER reference/hypothesis lengths differ")
    totals = Counter(substitutions=0, deletions=0, insertions=0, reference_characters=0)
    empty_references = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref, hyp = normalize_japanese(reference), normalize_japanese(hypothesis)
        empty_references += int(not ref)
        # jiwer 4 explicitly supports empty reference strings.
        score = process_characters(ref, hyp)
        for key in ("substitutions", "deletions", "insertions"):
            totals[key] += getattr(score, key)
        totals["reference_characters"] += len(ref)
    edits = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    return dict(
        totals,
        edits=edits,
        cer=edits / totals["reference_characters"] if totals["reference_characters"] else None,
        empty_references=empty_references,
        normalization=CER_NORMALIZATION,
    )


def corpus_chrfpp(references: list[str], hypotheses: list[str]) -> dict:
    from sacrebleu.metrics import CHRF

    if len(references) != len(hypotheses):
        raise ValueError("chrF++ reference/hypothesis lengths differ")
    if not references:
        return {"score": None, "signature": None, "version": version("sacrebleu"), "n": 0}
    metric = CHRF(char_order=6, word_order=2, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)
    refs = [" ".join(text.split()) for text in references]
    hyps = [" ".join(text.split()) for text in hypotheses]
    result = metric.corpus_score(hyps, [refs])
    return {
        "score": result.score,
        "signature": str(metric.get_signature()),
        "version": version("sacrebleu"),
        "n": len(refs),
    }


def weighted_kappa(first: list[int], second: list[int]) -> float | None:
    """Quadratic weighted Cohen's kappa on fixed ordinal categories 1–5."""
    if len(first) != len(second):
        raise ValueError("Kappa ratings must be paired")
    if not first:
        return None
    if any(value not in range(1, 6) for value in first + second):
        raise ValueError("Kappa scores must be integers 1–5")
    count, left, right = len(first), Counter(first), Counter(second)
    observed = sum(((a - b) / 4) ** 2 for a, b in zip(first, second)) / count
    expected = sum(
        ((a - b) / 4) ** 2 * left[a] * right[b] / count**2 for a in range(1, 6) for b in range(1, 6)
    )
    return 1 - observed / expected if expected else None


def _validate_outputs(clips: list[dict], outputs: list[dict]) -> set[tuple[str, str, str]]:
    expected, intervals = set(), {}
    for clip in clips:
        if truth(clip.get("synthetic", "false")):
            raise ValueError("Synthetic clips cannot be evaluated as genuine research")
        key = (clip["source_id"], clip["clip_id"])
        if key in intervals:
            raise ValueError("Duplicate clip in frozen manifest")
        start, end = float(clip["start_s"]), float(clip["end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("Invalid frozen clip interval")
        intervals[key] = (start, end)
        ids = json.loads(clip["segment_ids_json"])
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Invalid frozen target segment IDs")
        expected.update((key[0], key[1], identifier) for identifier in ids)
    found = set()
    for row in outputs:
        if truth(row.get("synthetic", "false")):
            raise ValueError("Synthetic/mock outputs are prohibited in genuine evaluation")
        target = (row["source_id"], row["clip_id"], row["segment_id"])
        if target not in expected or row["mode"] not in MODES:
            raise ValueError("Output does not match frozen clip targets or mode")
        key = target + (row["mode"],)
        if key in found:
            raise ValueError("Duplicate output segment/mode")
        found.add(key)
        if row.get("status") not in {"completed", "failed"}:
            raise ValueError("Output status must be completed or failed")
        start, end = float(row["start_s"]), float(row["end_s"])
        clip_start, clip_end = intervals[(row["source_id"], row["clip_id"])]
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or end <= start
            or start < clip_start - 0.05
            or end > clip_end + 0.05
        ):
            raise ValueError("Output target has an invalid or out-of-clip source interval")
        if row["status"] == "completed" and not row["text_en"].strip():
            raise ValueError("Completed output has an empty translation")
    required = {key + (mode,) for key in expected for mode in MODES}
    if found != required:
        raise ValueError(
            "Missing mode/target rows: failures must be retained explicitly, not silently dropped"
        )
    # One ASR and one source timeline are mandatory across all three modes.
    by_target = defaultdict(list)
    for row in outputs:
        by_target[(row["source_id"], row["clip_id"], row["segment_id"])].append(row)
    for target_rows in by_target.values():
        if len({(row["text_ja"], row["start_s"], row["end_s"]) for row in target_rows}) != 1:
            raise ValueError("ASR/timing differs between experimental modes")
    return expected


def _read_references(path: Path | None, expected: set) -> dict:
    if path is None or not path.exists():
        return {}
    result = {}
    for row in read_csv(path):
        if truth(row.get("synthetic", "false")):
            raise ValueError("Synthetic references are forbidden")
        key = (row.get("source_id"), row.get("clip_id"), row.get("segment_id"))
        if key not in expected:
            raise ValueError(f"Reference does not match frozen clip/segment: {key}")
        if key in result:
            raise ValueError("Duplicate reference segment")
        status = row.get("reference_status", "").strip()
        if status not in {"", "draft", "reviewed"}:
            raise ValueError("reference_status must be blank, draft or reviewed")
        if status == "reviewed" and (
            not row.get("annotator_id", "").strip() or not row.get("reviewer_id", "").strip()
        ):
            raise ValueError("Reviewed references need human annotator and reviewer identifiers")
        if (
            not row.get("reference_ja", "").strip()
            and not truth(row.get("silent_reference", "false"))
            and status == "reviewed"
        ):
            raise ValueError("Empty reviewed Japanese reference needs explicit silent_reference=true")
        result[key] = row
    return result


def evaluate_ratings(path: Path, mapping: list[dict]) -> tuple[list[dict], dict]:
    """Reject incomplete human CSV; never invent unfilled scores."""
    rows = read_csv(path)
    if not rows:
        raise ValueError("Human ratings are unfilled: empty CSV")
    by_id = {item["item_id"]: item for item in mapping}
    seen, prepared = set(), []
    for row in rows:
        if truth(row.get("synthetic", "false")):
            raise ValueError("Synthetic human ratings are forbidden")
        if row.get("item_id") not in by_id:
            raise ValueError("Unknown blinded human item ID")
        if not row.get("rater_id", "").strip():
            raise ValueError("Human ratings are unfilled: rater_id missing")
        key = (row["item_id"], row["rater_id"])
        if key in seen:
            raise ValueError("Duplicate rater/item")
        seen.add(key)
        for field in ("faithfulness", "fluency", "term_errors", "term_occurrences", "additions", "omissions"):
            text = row.get(field, "").strip()
            if not text:
                raise ValueError(f"Human ratings are unfilled: {field} for {row['item_id']}")
            try:
                number = int(text)
            except ValueError as exc:
                raise ValueError(f"Human {field} must be an integer") from exc
            if (
                field in {"faithfulness", "fluency"}
                and not 1 <= number <= 5
                or field not in {"faithfulness", "fluency"}
                and number < 0
            ):
                raise ValueError(f"Human {field} is outside its valid range")
            row[field] = number
        if row["term_errors"] > row["term_occurrences"]:
            raise ValueError("term_errors cannot exceed annotated term_occurrences")
        prepared.append(
            dict(row, **{name: by_id[row["item_id"]][name] for name in ("mode", "source_id", "clip_id")})
        )
    metrics = []
    for mode in MODES:
        group = [row for row in prepared if row["mode"] == mode]
        if not group:
            continue
        for field in ("faithfulness", "fluency"):
            metrics.append(
                {
                    "scope": "human",
                    "mode": mode,
                    "metric": field + "_mean",
                    "value": statistics.mean(row[field] for row in group),
                    "n": len(group),
                    "status": "MEASURED",
                }
            )
        terms, errors = (
            sum(row["term_occurrences"] for row in group),
            sum(row["term_errors"] for row in group),
        )
        metrics.append(
            {
                "scope": "human",
                "mode": mode,
                "metric": "terminology_error_rate",
                "value": errors / terms if terms else None,
                "n": terms,
                "status": "MEASURED" if terms else "N/A",
            }
        )
        for field in ("additions", "omissions"):
            metrics.append(
                {
                    "scope": "human",
                    "mode": mode,
                    "metric": field,
                    "value": sum(row[field] for row in group),
                    "n": len(group),
                    "status": "MEASURED",
                }
            )
    raters = sorted({row["rater_id"] for row in prepared})
    agreement = {
        "status": "MEASURED",
        "raters": raters,
        "rater_count": len(raters),
        "n_blinded_items": len(mapping),
        "n_rating_rows": len(prepared),
        "rater_item_counts": {rater: sum(row["rater_id"] == rater for row in prepared) for rater in raters},
        "missing_items_by_rater": {
            rater: len(mapping) - sum(row["rater_id"] == rater for row in prepared) for rater in raters
        },
        "method": "quadratic_weighted_cohens_kappa_fixed_1_to_5",
        "pairs": [],
    }
    scores = {(row["item_id"], row["rater_id"]): row for row in prepared}
    for left, right in itertools.combinations(raters, 2):
        shared = sorted(
            {
                row["item_id"]
                for row in prepared
                if (row["item_id"], left) in scores and (row["item_id"], right) in scores
            }
        )
        for field in ("faithfulness", "fluency"):
            agreement["pairs"].append(
                {
                    "rater_a": left,
                    "rater_b": right,
                    "dimension": field,
                    "n_paired": len(shared),
                    "kappa": weighted_kappa(
                        [scores[(item, left)][field] for item in shared],
                        [scores[(item, right)][field] for item in shared],
                    ),
                }
            )
    paired_modes = []
    paired_scores = {
        (row["source_id"], row["clip_id"], row["rater_id"], row["mode"]): row for row in prepared
    }
    for source in sorted({row["source_id"] for row in prepared}):
        for baseline, treatment in (("segment", "context"), ("context", "context_glossary")):
            shared = sorted(
                {
                    (row["clip_id"], row["rater_id"])
                    for row in prepared
                    if row["source_id"] == source
                    and (source, row["clip_id"], row["rater_id"], baseline) in paired_scores
                    and (source, row["clip_id"], row["rater_id"], treatment) in paired_scores
                }
            )
            paired = {
                "source_id": source,
                "baseline": baseline,
                "treatment": treatment,
                "n_paired_rater_items": len(shared),
            }
            for field in ("faithfulness", "fluency"):
                paired[field + "_difference"] = (
                    statistics.mean(
                        paired_scores[(source, clip, rater, treatment)][field]
                        - paired_scores[(source, clip, rater, baseline)][field]
                        for clip, rater in shared
                    )
                    if shared
                    else None
                )
            paired_modes.append(paired)
    agreement["paired_mode_differences"] = paired_modes
    return metrics, agreement


def _quality_metrics(clips: list[dict]) -> list[dict]:
    metrics = []
    for mode in MODES:
        total, counts, missing = 0, Counter(), 0
        for clip in clips:
            path = Path(clip["project_path"]) / "exports" / mode / clip["clip_id"] / "quality_report.json"
            if not path.exists():
                missing += 1
                continue
            english = json.loads(path.read_text(encoding="utf-8")).get("english", {})
            total += english.get("cue_count", 0)
            counts.update(english.get("warning_counts", {}))
        for warning in ("reading_speed", "layout", "invalid_interval"):
            metrics.append(
                {
                    "scope": "subtitle_heuristic",
                    "mode": mode,
                    "metric": warning + "_warning_percent",
                    "value": 100 * counts[warning] / total if total else None,
                    "n": total,
                    "status": "MEASURED" if total else "NOT_EVALUATED",
                }
            )
        metrics.append(
            {
                "scope": "subtitle_heuristic",
                "mode": mode,
                "metric": "missing_quality_reports",
                "value": missing,
                "n": len(clips),
                "status": "COUNTED",
            }
        )
    return metrics


def _plots(experiment: Path, metrics: list[dict]) -> None:
    """Graphs contain measured values only; no dummy/example curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(metrics)
    if frame.empty:
        return
    for name, scope in (("chrfpp", "corpus"), ("faithfulness_mean", "human"), ("fluency_mean", "human")):
        selected = frame[(frame["metric"] == name) & (frame["scope"] == scope) & frame["value"].notna()]
        if selected.empty:
            previous = experiment / "figures" / f"{name}.png"
            if previous.exists():
                previous.unlink()
            continue
        figure, axes = plt.subplots(figsize=(7, 4))
        axes.bar(selected["mode"], selected["value"].astype(float))
        axes.set_ylabel("chrF++ score (not accuracy %)" if name == "chrfpp" else name.replace("_", " "))
        axes.set_title("Measured automatic outputs" if name == "chrfpp" else "Actual human ratings")
        axes.set_ylim(0, 100 if name == "chrfpp" else 5)
        figure.tight_layout()
        directory = experiment / "figures"
        directory.mkdir(exist_ok=True)
        figure.savefig(directory / f"{name}.png", dpi=160)
        plt.close(figure)


def _paper_tables(experiment: Path, report: dict, metrics: list[dict], state: dict) -> None:
    """Readable tables derived exclusively from the validated experiment."""

    def cell(value):
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    index = {(row.get("scope"), row.get("mode", ""), row["metric"]): row for row in metrics}

    def metric(scope, mode, name):
        row = index.get((scope, mode, name))
        if row is None or row.get("value") is None:
            return row.get("status", "NOT_EVALUATED") if row else "NOT_EVALUATED"
        return cell(row["value"])

    lines = [
        "# Tables from validated experiment",
        "",
        f"Evaluation status: **{report['status']}**. Automatic outputs before user edits. Missing evidence is reported explicitly.",
        "",
        "## Dataset and coverage",
        "",
        "| Quantity | Actual value |",
        "|---|---|",
    ]
    for key in (
        "n_sources_declared_test",
        "n_source_files_test",
        "n_sources_with_clips",
        "n_creators_test",
        "n_clips",
        "n_segments",
        "clip_duration_s",
        "missing_ja_references",
        "missing_en_references",
        "clips_with_complete_en_reference",
        "empty_outputs",
        "failed_outputs",
        "failure_cases",
    ):
        lines.append(f"| {key} | {cell(report[key])} |")
    lines += [
        "",
        "## Shared ASR",
        "",
        f"Corpus CER: {cell(report['asr']['cer'])}; edits {report['asr']['edits']}; reference characters {report['asr']['reference_characters']}.",
        "",
        f"Normalization: {CER_NORMALIZATION}.",
        "",
        "## Controlled translation modes",
        "",
        "| Mode | chrF++ | Faithfulness mean | Fluency mean | Term error rate | Failure rate |",
        "|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        values = [
            mode,
            metric("corpus", mode, "chrfpp"),
            metric("human", mode, "faithfulness_mean"),
            metric("human", mode, "fluency_mean"),
            metric("human", mode, "terminology_error_rate"),
            metric("corpus", mode, "translation_failure_rate"),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "chrF++ is an overlap score, not percentage accuracy. Failure-rate denominator is target segment/mode rows. Human means use actual completed rater/item rows.",
        "",
        "| Mode | Reading-speed warning % | Layout warning % | Invalid-interval warning % | Missing reports |",
        "|---|---|---|---|---|",
    ]
    for mode in MODES:
        lines.append(
            "| "
            + " | ".join(
                [mode]
                + [
                    metric("subtitle_heuristic", mode, name)
                    for name in (
                        "reading_speed_warning_percent",
                        "layout_warning_percent",
                        "invalid_interval_warning_percent",
                        "missing_quality_reports",
                    )
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Subtitle warning rates are heuristic formatting checks, not semantic correctness.",
        "",
        "## Configuration and measurement signatures",
        "",
        "| Field | Recorded value |",
        "|---|---|",
    ]
    config = state.get("identity", {}).get("config", {})
    for key, value in (
        ("ASR configuration", config.get("asr")),
        ("LLM configuration", config.get("llm")),
        ("LLM digest", state.get("llm_digest")),
        ("Glossary SHA256", state.get("identity", {}).get("glossary_sha256")),
        ("Prompt version", config.get("prompt_version")),
        ("SacreBLEU version", report["sacrebleu_version"]),
        ("jiwer version", report["jiwer_version"]),
        ("Reference SHA256", report["references_sha256"]),
        ("Rating SHA256", report["ratings_sha256"]),
    ):
        lines.append(
            f"| {key} | {cell(json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value)} |"
        )
    for row in metrics:
        if row["metric"] == "chrfpp" and row["scope"] == "corpus":
            lines.append(f"| chrF++ signature {row['mode']} | {cell(row.get('signature'))} |")
    lines += [
        "",
        "## Runtime attempt history",
        "",
        "Runtime rows are actual project attempts, including resume/cache hits. Requested audio is the requested stage coverage; processed audio is newly processed uncached coverage. RTF is N/A when no new audio is processed. Do not add total rows to their substage rows. RAM is the Python process tree and excludes the separate Ollama server; VRAM is device-wide sampled usage. Null load/resource values remain N/A.",
        "",
        "| Source | Stage | Mode | Wall seconds | Requested audio seconds | Newly processed audio seconds | RTF | Cache hit | Status | Load seconds | Python tree RAM MB | Device VRAM MB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    runtime_path = experiment / "runtime.csv"
    runtime = [validated_runtime_row(row) for row in read_csv(runtime_path)] if runtime_path.exists() else []
    for row in runtime:
        lines.append(
            "| "
            + " | ".join(
                cell(row.get(key) or None)
                for key in (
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
                )
            )
            + " |"
        )
    if not runtime:
        lines.append("| NOT_EVALUATED | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    invalid_runtime = sum(bool(row.get("metrics_integrity")) for row in runtime)
    if invalid_runtime:
        lines.extend(
            [
                "",
                f"{invalid_runtime} runtime attempts contain invalid counter/timing observations. Affected measurements are N/A; valid wall time is retained. Original observations remain in the project runtime JSONL and exported metrics_integrity_json.",
            ]
        )
    lines += [
        "",
        "## Error cases",
        "",
        "| Source | Clip | Segment | Mode | Stage | Error |",
        "|---|---|---|---|---|---|",
    ]
    error_path = experiment / "error_cases.csv"
    errors = read_csv(error_path) if error_path.exists() else []
    for row in errors:
        lines.append("| " + " | ".join(cell(row.get(key) or None) for key in ERROR_FIELDS) + " |")
    if not errors:
        lines.append("| No recorded errors | N/A | N/A | N/A | N/A | N/A |")
    lines += [
        "",
        "Paired per-source scores are in paired_comparisons.csv. Human agreement and actual coverage are in evaluation.json. No bootstrap confidence interval has been computed automatically.",
        "",
    ]
    (experiment / "paper_tables.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_experiment(
    experiment: Path, references: Path | None = None, ratings: Path | None = None
) -> dict:
    from .cache import atomic_json, file_sha256, project_lock

    experiment = Path(experiment).resolve()
    with project_lock(experiment):
        state = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
        if state.get("synthetic") or state.get("status") not in {"completed", "completed_with_failures"}:
            raise ValueError("Only a completed genuine experiment can be evaluated")
        for filename, key in (
            ("manifest.csv", "manifest_sha256"),
            ("clip_manifest.csv", "frozen_clip_manifest_sha256"),
            ("system_outputs.csv", "system_outputs_sha256"),
        ):
            if state.get(key) != file_sha256(experiment / filename):
                raise ValueError(f"Frozen research artifact hash mismatch: {filename}")
        clips, outputs = (
            read_csv(experiment / "clip_manifest.csv"),
            read_csv(experiment / "system_outputs.csv"),
        )
        expected = _validate_outputs(clips, outputs)
        manifest = read_csv(experiment / "manifest.csv")
        if any(truth(row.get("synthetic", "false")) for row in manifest):
            raise ValueError("Synthetic manifest entries are prohibited")
        refs_path = Path(references) if references else experiment / "references.csv"
        if references is not None and not refs_path.exists():
            raise FileNotFoundError(refs_path)
        reference_rows = _read_references(refs_path, expected)
        metrics, per_source = [], {}
        errors = read_csv(experiment / "error_cases.csv") if (experiment / "error_cases.csv").exists() else []
        valid_ja = {
            key: row
            for key, row in reference_rows.items()
            if row.get("reference_status") == "reviewed"
            and (row.get("reference_ja", "").strip() or truth(row.get("silent_reference", "false")))
        }
        valid_en = {
            key: row
            for key, row in reference_rows.items()
            if row.get("reference_status") == "reviewed" and row.get("reference_en", "").strip()
        }
        # ASR is shared: score once, including every eligible clip target once.
        first_mode = [row for row in outputs if row["mode"] == MODES[0]]
        asr_rows = [
            row for row in first_mode if (row["source_id"], row["clip_id"], row["segment_id"]) in valid_ja
        ]
        asr = corpus_cer(
            [
                valid_ja[(row["source_id"], row["clip_id"], row["segment_id"])]["reference_ja"]
                for row in asr_rows
            ],
            [row["text_ja"] for row in asr_rows],
        )
        metrics.append(
            {
                "scope": "corpus",
                "metric": "cer",
                "value": asr["cer"],
                "n": len(asr_rows),
                "status": "MEASURED" if asr["cer"] is not None else "NOT_EVALUATED",
                "signature": CER_NORMALIZATION,
            }
        )
        sources = sorted({row["source_id"] for row in clips})
        for source in sources:
            source_asr = [row for row in asr_rows if row["source_id"] == source]
            source_cer = corpus_cer(
                [
                    valid_ja[(row["source_id"], row["clip_id"], row["segment_id"])]["reference_ja"]
                    for row in source_asr
                ],
                [row["text_ja"] for row in source_asr],
            )
            metrics.append(
                {
                    "scope": "source",
                    "source_id": source,
                    "metric": "cer",
                    "value": source_cer["cer"],
                    "n": len(source_asr),
                    "status": "MEASURED" if source_cer["cer"] is not None else "NOT_EVALUATED",
                    "signature": CER_NORMALIZATION,
                }
            )
        clip_index = {(row["source_id"], row["clip_id"]): row for row in clips}
        # Score only clips with complete reviewed English references. Failures on
        # those clips contribute empty hypotheses, rather than being discarded.
        eligible = {
            key
            for key, clip in clip_index.items()
            if all(
                (key[0], key[1], identifier) in valid_en
                for identifier in json.loads(clip["segment_ids_json"])
            )
        }
        for mode in MODES:
            mode_rows = [row for row in outputs if row["mode"] == mode]
            hypotheses, clip_refs, clip_sources = [], [], []
            for key in sorted(eligible):
                ids = json.loads(clip_index[key]["segment_ids_json"])
                by_id = {
                    row["segment_id"]: row for row in mode_rows if (row["source_id"], row["clip_id"]) == key
                }
                hypotheses.append(
                    " ".join(
                        by_id[identifier]["text_en"] if by_id[identifier]["status"] == "completed" else ""
                        for identifier in ids
                    )
                )
                clip_refs.append(
                    " ".join(valid_en[(key[0], key[1], identifier)]["reference_en"] for identifier in ids)
                )
                clip_sources.append(key[0])
            score = corpus_chrfpp(clip_refs, hypotheses)
            metrics.append(
                {
                    "scope": "corpus",
                    "mode": mode,
                    "metric": "chrfpp",
                    "value": score["score"],
                    "n": score["n"],
                    "status": "MEASURED" if score["n"] else "NOT_EVALUATED",
                    "signature": score["signature"],
                }
            )
            for source in sources:
                indices = [index for index, name in enumerate(clip_sources) if name == source]
                source_score = corpus_chrfpp(
                    [clip_refs[index] for index in indices], [hypotheses[index] for index in indices]
                )
                per_source[(source, mode)] = source_score["score"]
                metrics.append(
                    {
                        "scope": "source",
                        "source_id": source,
                        "mode": mode,
                        "metric": "chrfpp",
                        "value": source_score["score"],
                        "n": len(indices),
                        "status": "MEASURED" if indices else "NOT_EVALUATED",
                        "signature": source_score["signature"],
                    }
                )
            failures = sum(row["status"] == "failed" for row in mode_rows)
            metrics.append(
                {
                    "scope": "corpus",
                    "mode": mode,
                    "metric": "translation_failure_rate",
                    "value": failures / len(mode_rows) if mode_rows else None,
                    "n": len(mode_rows),
                    "status": "MEASURED" if mode_rows else "NOT_EVALUATED",
                }
            )
            for row in mode_rows:
                if row["status"] == "failed" or not row["text_en"].strip():
                    errors.append(
                        {
                            "source_id": row["source_id"],
                            "clip_id": row["clip_id"],
                            "segment_id": row["segment_id"],
                            "mode": mode,
                            "stage": "translation",
                            "error": row.get("error") or "Empty or failed automatic translation",
                        }
                    )
        paired = []
        for baseline, treatment in (("segment", "context"), ("context", "context_glossary")):
            for source in sources:
                left, right = per_source.get((source, baseline)), per_source.get((source, treatment))
                paired.append(
                    {
                        "source_id": source,
                        "baseline": baseline,
                        "treatment": treatment,
                        "chrfpp_difference": right - left if left is not None and right is not None else None,
                        "status": "MEASURED" if left is not None and right is not None else "NOT_EVALUATED",
                    }
                )
        write_csv(
            experiment / "paired_comparisons.csv",
            paired,
            ["source_id", "baseline", "treatment", "chrfpp_difference", "status"],
        )
        metrics.extend(_quality_metrics(clips))
        agreement = {"status": "NOT_EVALUATED", "rater_count": 0}
        ratings_path = Path(ratings) if ratings else experiment / "ratings.csv"
        if ratings_path.exists():
            mapping = read_csv(experiment / "private" / "blinding_map.csv")
            human, agreement = evaluate_ratings(ratings_path, mapping)
            metrics.extend(human)
            write_csv(
                experiment / "human_paired_comparisons.csv",
                agreement["paired_mode_differences"],
                [
                    "source_id",
                    "baseline",
                    "treatment",
                    "n_paired_rater_items",
                    "faithfulness_difference",
                    "fluency_difference",
                ],
            )
        elif ratings is not None:
            raise FileNotFoundError(ratings_path)
        report = {
            "status": "MEASURED" if valid_ja or eligible or agreement.get("rater_count") else "NOT_EVALUATED",
            "n_sources_declared_test": len(
                {row["source_group_id"] for row in manifest if row["split"] == "test"}
            ),
            "n_source_files_test": sum(row["split"] == "test" for row in manifest),
            "n_sources_with_clips": len(sources),
            "n_clips": len(clips),
            "n_segments": len(expected),
            "clip_duration_s": sum(float(row["duration_s"]) for row in clips),
            "n_creators_test": len({row["creator"] for row in manifest if row["split"] == "test"}),
            "missing_ja_references": len(expected - set(valid_ja)),
            "missing_en_references": len(expected - set(valid_en)),
            "clips_with_complete_en_reference": len(eligible),
            "empty_outputs": sum(not row["text_en"].strip() for row in outputs),
            "failed_outputs": sum(row["status"] == "failed" for row in outputs),
            "asr": asr,
            "human_agreement": agreement,
            "sacrebleu_version": version("sacrebleu"),
            "jiwer_version": version("jiwer"),
            "references_sha256": file_sha256(refs_path) if refs_path.exists() else None,
            "ratings_sha256": file_sha256(ratings_path) if ratings_path.exists() else None,
        }
        write_csv(experiment / "metrics.csv", metrics, METRIC_FIELDS)
        # Keep preparation/render errors and deduplicate repeated evaluations.
        unique = {tuple(str(row.get(field, "")) for field in ERROR_FIELDS): row for row in errors}
        report["failure_cases"] = len(unique)
        write_csv(experiment / "error_cases.csv", list(unique.values()), ERROR_FIELDS)
        atomic_json(experiment / "evaluation.json", report)
        state["evaluation_status"] = report["status"]
        atomic_json(experiment / "experiment.json", state)
        _paper_tables(experiment, report, metrics, state)
        _plots(experiment, metrics)
        return report

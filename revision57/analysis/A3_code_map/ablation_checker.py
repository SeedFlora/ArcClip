"""Deterministic structural checker for the ID-vs-timestamp selection ablation.

Reviewer comment 1 asks whether identifier constraints improve valid boundary
and evidence rates over a timestamp-generating prompt on the same inputs. This
module scores BOTH conditions with one rule set (paper Eq. 1 plus the code's
extra checks), so that any difference comes from the reference format only.

Conditions
----------
ID  : the model returns segment IDs (current NarrativeCandidate schema).
TS  : the model returns seconds on the payload's ``elapsed_s`` scale
      (``TimedNarrativeCandidate`` below); times are mapped back onto the
      chunk's segments with an explicit tolerance before the same rules run.

Rules (identical for both conditions after mapping):
  R1 references resolvable inside the request chunk (ID present / time maps)
  R2 start <= end
  R3 1-2 unique evidence items, all inside [start, end]
  R4 {setup, payoff} subset of evidence
  R5 start <= setup <= payoff <= end   (R5s: strict setup < payoff)
  R6 30 <= max_{s<=i<=e} t_end_i - t_start_s <= 90
  R7 no strict majority of high_no_speech_indicator segments
  R8 non-empty text fields, word caps 16/40/40/30, three distinct descriptions

Self-test (``python -B ablation_checker.py``): reads the audited highlight
requests of the arc-based runs, re-scores every model candidate with the ID
path, compares each verdict with the production validator (oracle), converts
each resolvable candidate to exact times and re-scores it with the TS path, and
perturbs times to show tolerance behaviour. Output: ablation_checker_selftest.json
next to this script. Read-only; no model inference; no transcript text output.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import unicodedata  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Literal  # noqa: E402

from pydantic import Field, FiniteFloat  # noqa: E402

from vtubeclip.config import HighlightConfig, LLMConfig  # noqa: E402
from vtubeclip.highlights import (  # noqa: E402
    NARRATIVE_WORD_CAPS,
    HighlightResponse,
    NarrativeCandidate,
    _candidate_duration,
    _dialogue_gate,
    _validate_brief_narratives,
    build_clip,
    chunk_highlight_segments,
    highlight_payload,
    validate_candidate,
)
from vtubeclip.llm import estimated_tokens, payload_budget, read_prompt  # noqa: E402
from vtubeclip.schemas import Schema, Segment, Transcript  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTPUTS = Path(r"<PROJECT_ROOT>\outputs")
RUNS = {
    "arc_v4_pilot_sample": {
        "transcript": OUTPUTS / "meaningful" / "video_e5d8005471cdccc8_c4db33ee" / "transcript.json",
        "requests": OUTPUTS / "meaningful" / "video_e5d8005471cdccc8_c4db33ee" / "requests",
        "policy": "complete_arc_v4 (older word caps; caps rule R8 not comparable)",
    },
    "arc_v5_fullstream_windows": {
        "transcript": OUTPUTS / "video_e5d8005471cdccc8_850a0554" / "transcript.json",
        "requests": OUTPUTS / "video_e5d8005471cdccc8_850a0554" / "requests" / "additional-stories",
        "policy": "complete_arc_v5 (current code)",
    },
}
CATEGORIES = Literal["anecdote", "humorous_dialogue", "gameplay_commentary", "explanation", "reaction_dialogue"]
TOLERANCES_S = (0.1, 0.25, 0.5, 1.0, 2.0)
DEFAULT_TOL_S = 0.5


# --------------------------------------------------------------------------- schemas
class TimedNarrativeCandidate(Schema):
    """TS-condition output: same fields/order as NarrativeCandidate, times instead of IDs."""

    title_en: str = Field(min_length=1, max_length=180)
    essence_en: str = Field(min_length=1, max_length=512)
    setup_s: FiniteFloat = Field(ge=0)
    payoff_s: FiniteFloat = Field(ge=0)
    completeness_note: str = Field(min_length=1, max_length=384)
    start_s: FiniteFloat = Field(ge=0)
    end_s: FiniteFloat = Field(ge=0)
    evidence_s: list[FiniteFloat] = Field(min_length=1, max_length=2)
    category: CATEGORIES
    selection_reason: str = Field(min_length=1, max_length=512)
    rubric_score: FiniteFloat = Field(ge=0, le=5)


class TimedHighlightResponse(Schema):
    candidates: list[TimedNarrativeCandidate] = Field(max_length=2)


ID_SENTENCES = (
    "Use exact supplied IDs and whole utterances; output no timestamps. elapsed_s and\n"
    "duration_s are input-only. Setup/payoff IDs must be ordered within start/end and\n"
    "both included in the 1-2 evidence_segment_ids.\n"
)
TS_SENTENCES = (
    "Use whole utterances; output times in seconds on the supplied elapsed_s scale,\n"
    "never IDs. start_s, setup_s, payoff_s and evidence_s are utterance elapsed_s values;\n"
    "end_s is elapsed_s+duration_s of the last utterance. Setup/payoff times must be\n"
    "ordered within start/end and both included in the 1-2 evidence_s.\n"
)


def timestamp_prompt(id_prompt: str) -> str:
    """TS system prompt = current highlights prompt with only the reference sentences replaced."""
    if id_prompt.count(ID_SENTENCES) != 1:
        raise ValueError("highlights prompt changed; update ID_SENTENCES before building the TS variant")
    return id_prompt.replace(ID_SENTENCES, TS_SENTENCES)


def strip_ids(payload: dict) -> dict:
    """Optional secondary arm: identical payload without the segment_id field."""
    return {
        **payload,
        "segments": [{k: v for k, v in segment.items() if k != "segment_id"} for segment in payload["segments"]],
    }


# --------------------------------------------------------------------------- chunk view
@dataclass
class ChunkView:
    ids: list[str]
    positions: list[int]  # positions in the full transcript
    elapsed_start: list[float]
    elapsed_end: list[float]
    origin: float

    @classmethod
    def from_ids(cls, transcript: Transcript, ids: list[str]) -> "ChunkView":
        index = {s.segment_id: i for i, s in enumerate(transcript.segments)}
        positions = [index[sid] for sid in ids]
        if positions != list(range(positions[0], positions[-1] + 1)):
            raise ValueError("chunk segment IDs are not a contiguous transcript interval")
        segments = [transcript.segments[i] for i in positions]
        origin = segments[0].start_s
        starts = [round(s.start_s - origin, 3) for s in segments]
        # As presented to the model: elapsed_s + duration_s (both rounded to ms).
        ends = [round(round(s.start_s - origin, 3) + round(s.end_s - s.start_s, 3), 3) for s in segments]
        return cls(list(ids), positions, starts, ends, origin)

    def local(self, sid: str) -> int | None:
        try:
            return self.ids.index(sid)
        except ValueError:
            return None


def _nearest(candidates: list[tuple[float, int]]) -> tuple[int | None, bool]:
    if not candidates:
        return None, False
    candidates.sort()
    ambiguous = len(candidates) > 1
    return candidates[0][1], ambiguous


def map_start(view: ChunkView, t: float, tol: float) -> tuple[int | None, bool]:
    return _nearest([(abs(view.elapsed_start[i] - t), i) for i in range(len(view.ids)) if abs(view.elapsed_start[i] - t) <= tol])


def map_end(view: ChunkView, t: float, tol: float) -> tuple[int | None, bool]:
    return _nearest([(abs(view.elapsed_end[i] - t), i) for i in range(len(view.ids)) if abs(view.elapsed_end[i] - t) <= tol])


def map_point(view: ChunkView, t: float, tol: float) -> tuple[int | None, bool]:
    """Point reference (setup/payoff/evidence): containing utterance, nearest start wins."""
    hits = []
    for i in range(len(view.ids)):
        lo, hi = view.elapsed_start[i], view.elapsed_end[i]
        if lo - tol <= t <= hi + tol:
            inside = 0 if lo <= t <= hi else 1
            hits.append(((inside, abs(t - lo)), i))
    if not hits:
        return None, False
    hits.sort()
    return hits[0][1], len(hits) > 1


def map_end_lenient(view: ChunkView, t: float, tol: float) -> tuple[int | None, bool]:
    hits = []
    for i in range(len(view.ids)):
        lo, hi = view.elapsed_start[i], view.elapsed_end[i]
        if lo - tol <= t <= hi + tol:
            hits.append(((0 if lo <= t <= hi else 1, abs(t - hi)), i))
    if not hits:
        return None, False
    hits.sort()
    return hits[0][1], len(hits) > 1


# --------------------------------------------------------------------------- rules
def _words(text: str) -> int:
    return len(text.split())


def text_rules(c: dict) -> dict:
    fields = ("title_en", "selection_reason", "essence_en", "completeness_note")
    nonempty = all(isinstance(c.get(f), str) and c.get(f, "").strip() for f in fields)
    caps = nonempty and all(_words(c[f]) <= NARRATIVE_WORD_CAPS[f] for f in NARRATIVE_WORD_CAPS)
    distinct = nonempty and (
        len(
            {
                "".join(ch for ch in unicodedata.normalize("NFKC", c[f]).casefold() if ch.isalnum())
                for f in ("essence_en", "selection_reason", "completeness_note")
            }
        )
        > 1
    )
    return {"R8_text_nonempty": bool(nonempty), "R8_word_caps": bool(caps), "R8_distinct_descriptions": bool(distinct)}


def structural_rules(
    transcript: Transcript,
    view: ChunkView,
    s: int | None,
    e: int | None,
    a: int | None,
    p: int | None,
    evidence: list[int | None],
    config: HighlightConfig,
) -> dict:
    """Indices are LOCAL chunk indices (None = unresolved)."""
    r = {}
    r["R1_boundaries_resolved"] = s is not None and e is not None
    r["R1_anchors_resolved"] = a is not None and p is not None
    r["R1_evidence_resolved"] = bool(evidence) and all(x is not None for x in evidence)
    r["R1_all_resolved"] = r["R1_boundaries_resolved"] and r["R1_anchors_resolved"] and r["R1_evidence_resolved"]
    r["R2_ordered_boundaries"] = r["R1_boundaries_resolved"] and s <= e
    ev = [x for x in evidence if x is not None]
    r["R3_evidence_count_unique"] = 1 <= len(evidence) <= 2 and len(set(ev)) == len(ev) == len(evidence)
    r["R3_evidence_inside_span"] = (
        r["R2_ordered_boundaries"] and r["R1_evidence_resolved"] and all(s <= x <= e for x in ev)
    )
    r["R4_anchors_in_evidence"] = r["R1_anchors_resolved"] and r["R1_evidence_resolved"] and {a, p} <= set(ev)
    r["R5_anchor_order"] = r["R2_ordered_boundaries"] and r["R1_anchors_resolved"] and s <= a <= p <= e
    r["R5s_anchor_order_strict"] = r["R5_anchor_order"] and a < p
    duration = None
    if r["R2_ordered_boundaries"]:
        segs = transcript.segments[view.positions[s] : view.positions[e] + 1]
        duration = max(x.end_s for x in segs) - segs[0].start_s
        flagged = sum("high_no_speech_indicator" in x.review_flags for x in segs)
        r["R7_dialogue_gate"] = flagged * 2 <= len(segs)
    else:
        r["R7_dialogue_gate"] = False
    r["duration_s"] = duration
    r["R6_duration_bounds"] = duration is not None and config.min_seconds <= duration <= config.max_seconds
    r["boundary_valid"] = r["R2_ordered_boundaries"]
    r["evidence_valid"] = (
        r["R1_evidence_resolved"] and r["R3_evidence_count_unique"] and r["R3_evidence_inside_span"] and r["R4_anchors_in_evidence"]
    )
    r["structurally_valid"] = (
        r["R1_all_resolved"]
        and r["R2_ordered_boundaries"]
        and r["R3_evidence_count_unique"]
        and r["R3_evidence_inside_span"]
        and r["R4_anchors_in_evidence"]
        and r["R5_anchor_order"]
    )
    r["structurally_valid_strict"] = r["structurally_valid"] and r["R5s_anchor_order_strict"]
    r["eq1_valid"] = r["structurally_valid"] and r["R6_duration_bounds"]
    r["eq1_valid_strict"] = r["structurally_valid_strict"] and r["R6_duration_bounds"]
    r["accepted_like_production"] = r["eq1_valid"] and r["R7_dialogue_gate"]
    return r


def score_id_candidate(transcript: Transcript, view: ChunkView, c: dict, config: HighlightConfig) -> dict:
    known = {seg.segment_id for seg in transcript.segments}

    def res(sid):
        return view.local(sid) if isinstance(sid, str) else None

    refs = [c.get("start_segment_id"), c.get("end_segment_id"), c.get("setup_segment_id"), c.get("payoff_segment_id")]
    refs += list(c.get("evidence_segment_ids") or [])
    invented = [sid for sid in refs if isinstance(sid, str) and sid not in known]
    outside = [sid for sid in refs if isinstance(sid, str) and sid in known and view.local(sid) is None]
    result = structural_rules(
        transcript,
        view,
        res(c.get("start_segment_id")),
        res(c.get("end_segment_id")),
        res(c.get("setup_segment_id")),
        res(c.get("payoff_segment_id")),
        [res(x) for x in (c.get("evidence_segment_ids") or [])],
        config,
    )
    result.update(text_rules(c))
    result["invented_references"] = len(invented)
    result["references_outside_chunk"] = len(outside)
    result["unresolved_references"] = len(invented) + len(outside) + sum(1 for sid in refs if not isinstance(sid, str))
    return result


def score_ts_candidate(
    transcript: Transcript, view: ChunkView, c: dict, config: HighlightConfig, tol: float = DEFAULT_TOL_S, lenient: bool = False
) -> dict:
    s, amb_s = (map_point if lenient else map_start)(view, c["start_s"], tol)
    e, amb_e = (map_end_lenient if lenient else map_end)(view, c["end_s"], tol)
    a, amb_a = map_point(view, c["setup_s"], tol)
    p, amb_p = map_point(view, c["payoff_s"], tol)
    ev = [map_point(view, t, tol) for t in c["evidence_s"]]
    result = structural_rules(transcript, view, s, e, a, p, [x[0] for x in ev], config)
    result.update(text_rules(c))
    chunk_end = view.elapsed_end[-1]
    times = [c["start_s"], c["end_s"], c["setup_s"], c["payoff_s"], *c["evidence_s"]]
    result["references_outside_chunk"] = sum(1 for t in times if t < -tol or t > chunk_end + tol)
    result["unresolved_references"] = sum(1 for idx in [s, e, a, p, *[x[0] for x in ev]] if idx is None)
    result["ambiguous_mappings"] = sum([amb_s, amb_e, amb_a, amb_p, *[x[1] for x in ev]])
    result["boundary_error_s"] = {
        "start": None if s is None else round(c["start_s"] - view.elapsed_start[s], 3),
        "end": None if e is None else round(c["end_s"] - view.elapsed_end[e], 3),
    }
    result["mapped_local_indices"] = {"s": s, "e": e, "a": a, "p": p, "E": [x[0] for x in ev]}
    return result


def id_to_times(view: ChunkView, c: dict) -> dict | None:
    """Exact TS rendering of an ID candidate (None if a reference cannot be resolved)."""
    idx = {k: view.local(c.get(k)) for k in ("start_segment_id", "end_segment_id", "setup_segment_id", "payoff_segment_id")}
    ev = [view.local(x) for x in (c.get("evidence_segment_ids") or [])]
    if any(v is None for v in idx.values()) or not ev or any(v is None for v in ev):
        return None
    out = {k: c[k] for k in ("title_en", "essence_en", "completeness_note", "category", "selection_reason", "rubric_score")}
    out.update(
        start_s=view.elapsed_start[idx["start_segment_id"]],
        end_s=view.elapsed_end[idx["end_segment_id"]],
        setup_s=view.elapsed_start[idx["setup_segment_id"]],
        payoff_s=view.elapsed_start[idx["payoff_segment_id"]],
        evidence_s=[view.elapsed_start[i] for i in ev],
    )
    return out


# --------------------------------------------------------------------------- oracle
def oracle(transcript: Transcript, view: ChunkView, c: dict, config: HighlightConfig) -> dict:
    """Production verdicts for the same candidate (ID condition only)."""
    out = {"schema_valid": True}
    try:
        cand = NarrativeCandidate.model_validate(c)
    except Exception as exc:  # pydantic.ValidationError
        return {"schema_valid": False, "error": type(exc).__name__}
    allowed = set(view.ids)
    try:
        validate_candidate(cand, transcript, allowed, require_narrative=True)
        out["validate_candidate"] = True
    except ValueError as exc:
        out["validate_candidate"] = False
        out["validate_candidate_error"] = str(exc)
    try:
        _validate_brief_narratives([cand], transcript, allowed)
        out["brief_narratives"] = True
    except ValueError as exc:
        out["brief_narratives"] = False
        out["brief_narratives_error"] = str(exc)[:80]
    if out["validate_candidate"]:
        duration = _candidate_duration(cand, transcript)
        out["duration_ok"] = config.min_seconds <= duration <= config.max_seconds
        try:
            clip = build_clip(cand, transcript, config)
            out["dialogue_gate"] = _dialogue_gate(clip, transcript)["passed"]
        except ValueError:
            out["dialogue_gate"] = None
    return out


# --------------------------------------------------------------------------- audits
def load_attempts(requests_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(requests_dir.glob("*/attempt-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        request_id = record.get("request_id", "")
        if not request_id.startswith("highlights"):
            continue
        payload = json.loads(record["request"]["messages"][1]["content"])
        segment_ids = [segment["segment_id"] for segment in payload["segments"]]
        presented = [(segment["elapsed_s"], segment["duration_s"]) for segment in payload["segments"]]
        candidates, parse_error = None, None
        raw = record.get("raw_response")
        if raw:
            try:
                envelope = json.loads(raw)
                content = (envelope.get("message") or {}).get("content") or ""
                parsed = json.loads(content) if content.strip() else None
                candidates = parsed.get("candidates") if isinstance(parsed, dict) else None
            except Exception as exc:  # malformed or truncated JSON
                parse_error = type(exc).__name__
        rows.append(
            {
                "path": str(path.relative_to(OUTPUTS)).replace("\\", "/"),
                "request_id": request_id,
                "phase": "repair" if request_id.startswith("highlights-repair") else "initial",
                "attempt": record.get("attempt"),
                "status": record.get("status"),
                "error_head": (record.get("error") or "")[:90],
                "segment_ids": segment_ids,
                "presented": presented,
                "candidates": candidates,
                "parse_error": parse_error,
                "system_sha256": hashlib.sha256(record["request"]["messages"][0]["content"].encode("utf-8")).hexdigest(),
            }
        )
    return rows


def rate(values: list[bool]) -> dict:
    n = len(values)
    k = sum(bool(v) for v in values)
    return {"n": n, "true": k, "rate": round(k / n, 4) if n else None}


def production_anchor_rule() -> str:
    """Detect whether the installed validator accepts setup == payoff (v5) or not (v6)."""
    probe = Transcript(
        video_id="probe",
        duration_s=60,
        model="probe",
        synthetic=True,
        segments=[Segment(segment_id=f"s{i}", start_s=i * 10, end_s=(i + 1) * 10, text_ja="probe") for i in range(5)],
    )
    candidate = NarrativeCandidate(
        title_en="Probe",
        essence_en="Probe essence.",
        completeness_note="Probe note.",
        selection_reason="Probe reason.",
        start_segment_id="s1",
        end_segment_id="s3",
        setup_segment_id="s2",
        payoff_segment_id="s2",
        evidence_segment_ids=["s2"],
        category="explanation",
        rubric_score=1,
    )
    try:
        validate_candidate(candidate, probe, require_narrative=True)
        return "non_strict_a_le_p"
    except ValueError:
        return "strict_a_lt_p"


def selftest() -> dict:
    config = HighlightConfig()
    rule = production_anchor_rule()
    structural_key = "structurally_valid_strict" if rule == "strict_a_lt_p" else "structurally_valid"
    report = {"tolerance_default_s": DEFAULT_TOL_S, "production_anchor_rule": rule, "runs": {}}
    for name, spec in RUNS.items():
        transcript = Transcript.model_validate_json(spec["transcript"].read_text(encoding="utf-8"))
        attempts = load_attempts(spec["requests"])
        presented_ok = True
        id_scores, oracle_rows, agreements, ts_equiv, perturb = [], [], [], [], {}
        anchors_equal = 0
        n_candidates = 0
        for row in attempts:
            view = ChunkView.from_ids(transcript, row["segment_ids"])
            presented_ok &= all(
                abs(el - view.elapsed_start[i]) < 1e-6 and abs(round(el + du, 3) - view.elapsed_end[i]) < 1e-6
                for i, (el, du) in enumerate(row["presented"])
            )
            for c in row["candidates"] or []:
                n_candidates += 1
                if c.get("setup_segment_id") and c.get("setup_segment_id") == c.get("payoff_segment_id"):
                    anchors_equal += 1
                idr = score_id_candidate(transcript, view, c, config)
                orc = oracle(transcript, view, c, config)
                id_scores.append(idr)
                oracle_rows.append(orc)
                if orc.get("schema_valid"):
                    agree = {
                        "structural_vs_validate_candidate": (idr[structural_key] and idr["R8_text_nonempty"])
                        == orc["validate_candidate"],
                    }
                    if orc["validate_candidate"]:
                        agree["duration_vs_production"] = idr["R6_duration_bounds"] == orc["duration_ok"]
                        if orc.get("dialogue_gate") is not None:
                            agree["gate_vs_production"] = idr["R7_dialogue_gate"] == orc["dialogue_gate"]
                    if name == "arc_v5_fullstream_windows":
                        agree["text_rules_vs_brief_narratives"] = (
                            (idr[structural_key] and idr["R8_text_nonempty"] and idr["R8_word_caps"] and idr["R8_distinct_descriptions"])
                            == orc["brief_narratives"]
                        )
                    agreements.append(agree)
                timed = id_to_times(view, c)
                if timed is not None:
                    tsr = score_ts_candidate(transcript, view, timed, config)
                    keys = [k for k in idr if k.startswith(("R", "boundary", "evidence", "structurally", "eq1", "accepted"))]
                    ts_equiv.append(all(idr[k] == tsr[k] for k in keys))
                    for delta in (0.25, 0.49, 0.51, 1.0):
                        shifted = {**timed, "start_s": timed["start_s"] + delta, "end_s": timed["end_s"] + delta,
                                   "setup_s": timed["setup_s"] + delta, "payoff_s": timed["payoff_s"] + delta,
                                   "evidence_s": [t + delta for t in timed["evidence_s"]]}
                        strict = score_ts_candidate(transcript, view, shifted, config, DEFAULT_TOL_S)
                        lenient = score_ts_candidate(transcript, view, shifted, config, DEFAULT_TOL_S, lenient=True)
                        perturb.setdefault(str(delta), {"strict_same_verdict": [], "lenient_same_verdict": []})
                        perturb[str(delta)]["strict_same_verdict"].append(strict["structurally_valid"] == idr["structurally_valid"])
                        perturb[str(delta)]["lenient_same_verdict"].append(lenient["structurally_valid"] == idr["structurally_valid"])
        flat = [v for a in agreements for v in a.values()]
        report["runs"][name] = {
            "policy": spec["policy"],
            "requests_dir": str(spec["requests"]),
            "highlight_attempt_records": len(attempts),
            "attempts_with_parseable_candidates": sum(1 for r in attempts if r["candidates"] is not None),
            "attempt_status_counts": {
                status: sum(1 for r in attempts if r["status"] == status) for status in sorted({r["status"] for r in attempts})
            },
            "system_prompt_sha256_by_phase": {
                phase: sorted({r["system_sha256"] for r in attempts if r["phase"] == phase and r["attempt"] == 1})
                for phase in ("initial", "repair")
            },
            "payload_times_equal_transcript_times": presented_ok,
            "model_candidates_in_raw_responses": n_candidates,
            "candidates_with_setup_equal_payoff": anchors_equal,
            "schema_valid_candidates": sum(1 for o in oracle_rows if o.get("schema_valid")),
            "id_path_rates": {
                key: rate([s[key] for s in id_scores])
                for key in (
                    "R1_all_resolved",
                    "boundary_valid",
                    "evidence_valid",
                    "structurally_valid",
                    "structurally_valid_strict",
                    "R6_duration_bounds",
                    "eq1_valid",
                    "accepted_like_production",
                    "R8_word_caps",
                )
            },
            "id_path_invented_references": sum(s["invented_references"] for s in id_scores),
            "id_path_references_outside_chunk": sum(s["references_outside_chunk"] for s in id_scores),
            "id_path_duration_s": {
                "min": round(min(d for d in (s["duration_s"] for s in id_scores) if d is not None), 3) if id_scores else None,
                "median": round(statistics.median(d for d in (s["duration_s"] for s in id_scores) if d is not None), 3) if id_scores else None,
                "max": round(max(d for d in (s["duration_s"] for s in id_scores) if d is not None), 3) if id_scores else None,
            },
            "checker_vs_production_oracle": {"comparisons": len(flat), "agree": sum(flat), "all_agree": all(flat)},
            "ts_exact_conversion_equivalent": rate(ts_equiv),
            "ts_shift_robustness_tol_0_5s": {
                delta: {k: rate(v) for k, v in values.items()} for delta, values in perturb.items()
            },
            "note": "Candidates include initial and repair responses and retried attempts; these are checker self-test counts, not an ablation result.",
        }
    return report


def chunk_plan(transcript_path: Path, num_ctx_values=(4096, 8192)) -> dict:
    """How the current chunker would split the full-stream transcript for the ablation."""
    transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    system = read_prompt("highlights")
    ts_system = timestamp_prompt(system)
    plans = {}
    for num_ctx in num_ctx_values:
        cfg = LLMConfig(num_ctx=num_ctx)
        budget = payload_budget(cfg, system, HighlightResponse)
        ts_budget = payload_budget(cfg, ts_system, TimedHighlightResponse)
        chunks = chunk_highlight_segments(transcript.segments, budget, HighlightConfig(), overlap=3)
        sizes = [len(c) for c in chunks]
        spans = [max(s.end_s for s in c) - c[0].start_s for c in chunks]
        id_tokens = [estimated_tokens(highlight_payload(c, HighlightConfig())) for c in chunks]
        ts_tokens = [estimated_tokens(strip_ids(highlight_payload(c, HighlightConfig()))) for c in chunks]
        long_enough = sum(1 for x in spans if x >= HighlightConfig().min_seconds)
        plans[str(num_ctx)] = {
            "id_payload_budget": budget,
            "ts_payload_budget": ts_budget,
            "chunks": len(chunks),
            "segments_per_chunk": {"min": min(sizes), "median": statistics.median(sizes), "max": max(sizes)},
            "chunk_span_s": {"min": round(min(spans), 3), "median": round(statistics.median(spans), 3), "max": round(max(spans), 3)},
            "chunks_spanning_at_least_30s": long_enough,
            "estimated_id_payload_tokens": {"min": min(id_tokens), "median": statistics.median(id_tokens), "max": max(id_tokens)},
            "estimated_payload_tokens_without_ids": {"min": min(ts_tokens), "median": statistics.median(ts_tokens), "max": max(ts_tokens)},
            "requests_per_condition_single_attempt": len(chunks),
            "first_last_segment_of_each_chunk": [[c[0].segment_id.rsplit(":", 1)[-1], c[-1].segment_id.rsplit(":", 1)[-1]] for c in chunks],
        }
    return {
        "transcript": str(transcript_path),
        "segments": len(transcript.segments),
        "duration_s": transcript.duration_s,
        "overlap_segments": 3,
        "plans": plans,
    }


def main() -> None:
    system = read_prompt("highlights")
    ts_system = timestamp_prompt(system)
    (HERE / "prompt_highlights_ids.txt").write_text(system, encoding="utf-8", newline="\n")
    (HERE / "prompt_highlights_timestamps.txt").write_text(ts_system, encoding="utf-8", newline="\n")
    result = {
        "generated_by": str(Path(__file__).resolve()),
        "prompts": {
            "ids_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "timestamps_sha256": hashlib.sha256(ts_system.encode("utf-8")).hexdigest(),
            "replaced_sentences_only": True,
        },
        "ts_schema": TimedHighlightResponse.model_json_schema(),
        "id_schema_sha256": hashlib.sha256(json.dumps(HighlightResponse.model_json_schema(), sort_keys=True).encode()).hexdigest(),
        "ts_schema_sha256": hashlib.sha256(json.dumps(TimedHighlightResponse.model_json_schema(), sort_keys=True).encode()).hexdigest(),
        "chunk_plan_fullstream": chunk_plan(RUNS["arc_v5_fullstream_windows"]["transcript"]),
        "selftest": selftest(),
    }
    output = HERE / "ablation_checker_selftest.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, run in result["selftest"]["runs"].items():
        print(name, json.dumps({k: run[k] for k in ("highlight_attempt_records", "model_candidates_in_raw_responses", "candidates_with_setup_equal_payoff", "checker_vs_production_oracle", "ts_exact_conversion_equivalent", "payload_times_equal_transcript_times")}))
    for num_ctx, plan in result["chunk_plan_fullstream"]["plans"].items():
        print(num_ctx, {k: plan[k] for k in ("id_payload_budget", "ts_payload_budget", "chunks", "segments_per_chunk", "chunk_span_s", "chunks_spanning_at_least_30s")})
    print("wrote", output)


if __name__ == "__main__":
    main()

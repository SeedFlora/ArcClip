"""Shared read-only helpers for the A2 pilot-request analysis (revision #57).

All inputs are read-only. Outputs are written only next to this file.
Run with the project venv (<PROJECT_ROOT>\\.venv\\Scripts\\python.exe) so that the
optional checks that reuse project code (cache keys, formatter, legacy padding)
can import ``vtubeclip``; without it those checks are reported as not computed.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# HERE = <root>/outputs/revision57/analysis/A2_pilot_requests
ROOT = Path(os.environ.get("PROJECT_ROOT", str(HERE.parents[3]))).resolve()
OUTPUTS = ROOT / "outputs"
PILOT = OUTPUTS / "video_e5d8005471cdccc8_c4db33ee"
FULL = OUTPUTS / "video_e5d8005471cdccc8_850a0554"
MEANINGFUL = OUTPUTS / "meaningful" / "video_e5d8005471cdccc8_c4db33ee"
VALIDATION = OUTPUTS / "validation"
GLOSSARY = OUTPUTS / "pilot" / "glossary.csv"
SRC = ROOT / "src"
OLLAMA_LOG_DIR = Path(os.environ.get("OLLAMA_LOG_DIR", str(Path.home() / "AppData" / "Local" / "Ollama")))


def p(path: Path | str) -> str:
    """Absolute, forward-slash path string for 'source' fields."""
    return Path(path).resolve().as_posix()


def ns_to_utc(ns: int) -> str:
    return _dt.datetime.fromtimestamp(ns / 1e9, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def mtime_utc(path: Path) -> str:
    return ns_to_utc(os.stat(path).st_mtime_ns)


def iso_to_dt(value: str) -> _dt.datetime:
    value = value.replace("Z", "+00:00")
    # Python 3.11 accepts at most 6 fractional digits.
    if "." in value:
        head, tail = value.split(".", 1)
        frac, sep, zone = tail.partition("+")
        if not sep:
            frac, sep, zone = tail.partition("-")
        value = f"{head}.{frac[:6]}{sep}{zone}"
    return _dt.datetime.fromisoformat(value)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(name: str, value) -> Path:
    target = HERE / name
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return target


def runtime_rows(project: Path) -> list[tuple[int, dict]]:
    """(1-based line number, row) for runtime.jsonl."""
    rows = []
    with open(project / "runtime.jsonl", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                rows.append((number, json.loads(line)))
    return rows


def classify(request_id: str) -> dict:
    """Kind/mode/target from an audit request_id."""
    if request_id == "capability-probe":
        return {"kind": "capability_probe", "mode": None, "target": None}
    if request_id.startswith("translation-"):
        _, mode, target = request_id.split("-", 2)
        return {"kind": "translation", "mode": mode, "target": target}
    if request_id.startswith("highlights-repair-"):
        return {"kind": "selection_repair", "mode": None, "target": request_id}
    if request_id.startswith("highlights-"):
        return {"kind": "selection", "mode": None, "target": request_id}
    if request_id.startswith("summary-"):
        return {"kind": "summary", "mode": None, "target": request_id}
    if request_id.startswith("editorial-"):
        return {"kind": "editorial", "mode": None, "target": request_id}
    return {"kind": "other", "mode": None, "target": request_id}


MODE_LABEL = {"segment": "M0", "context": "M1", "context_glossary": "M2"}


def error_class(record: dict) -> str | None:
    status = record.get("status")
    if status == "completed":
        return None
    error = record.get("error") or ""
    if status == "interrupted":
        return "interrupted_by_operator_recovery"
    if "incomplete/truncated" in error:
        return "truncated_response"
    if "ReadTimeout" in error or "timed out" in error.lower():
        return "http_timeout"
    if error.startswith("ValueError") or error.startswith("ValidationError"):
        return "validation_rejected"
    return "other_failure:" + error[:60]


def load_attempts(requests_dir: Path) -> list[dict]:
    """All attempt-N.json files directly below request folders of ``requests_dir``."""
    rows = []
    for attempt_path in sorted(requests_dir.glob("*/attempt-*.json")):
        folder = attempt_path.parent.name
        try:
            prefix, ns_text, seq_text = folder.rsplit("-", 2)
            ns, seq = int(ns_text), int(seq_text)
        except ValueError:
            continue
        record = read_json(attempt_path)
        raw = record.get("raw_response")
        envelope = None
        if isinstance(raw, str):
            try:
                envelope = json.loads(raw)
            except ValueError:
                envelope = None
        runtime = record.get("ollama_runtime") or {}
        messages = (record.get("request") or {}).get("messages") or [{}, {}]
        system = messages[0].get("content", "") if messages else ""
        base_system = system.split("\nPrevious validation failed")[0]
        info = classify(record.get("request_id", ""))
        rows.append(
            {
                "path": attempt_path,
                "folder": folder,
                "folder_hash16": prefix,
                "folder_ns": ns,
                "request_start_utc": ns_to_utc(ns),
                "seq": seq,
                "request_id": record.get("request_id"),
                **info,
                "attempt": record.get("attempt"),
                "status": record.get("status"),
                "error": record.get("error"),
                "error_class": error_class(record),
                "latency_s": record.get("latency_s"),
                "http_status": record.get("http_status"),
                "done": envelope.get("done") if isinstance(envelope, dict) else None,
                "done_reason": envelope.get("done_reason") if isinstance(envelope, dict) else None,
                "created_at": envelope.get("created_at") if isinstance(envelope, dict) else None,
                "content": ((envelope or {}).get("message") or {}).get("content") if isinstance(envelope, dict) else None,
                "total_duration_ns": runtime.get("total_duration"),
                "load_duration_ns": runtime.get("load_duration"),
                "prompt_eval_count": runtime.get("prompt_eval_count"),
                "prompt_eval_duration_ns": runtime.get("prompt_eval_duration"),
                "eval_count": runtime.get("eval_count"),
                "eval_duration_ns": runtime.get("eval_duration"),
                "options": (record.get("request") or {}).get("options"),
                "model": (record.get("request") or {}).get("model"),
                "model_digest": record.get("model_digest"),
                "system_prompt_sha256": sha256_text(base_system) if base_system else None,
                "system_prompt_chars": len(base_system),
                "format_sha256": sha256_text(json.dumps((record.get("request") or {}).get("format"), sort_keys=True)),
                "user_payload": _decode(messages[1].get("content")) if len(messages) > 1 else None,
                "validated_response": record.get("validated_response"),
                "has_token_estimator_field": "token_estimator" in record,
                "estimated_input_tokens": record.get("estimated_input_tokens"),
                "prompt_budget_check": record.get("prompt_budget_check"),
            }
        )
    rows.sort(key=lambda r: (r["folder_ns"], r["attempt"] or 0))
    return rows


def _decode(text):
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def sessions(attempts: list[dict]) -> list[list[dict]]:
    """Split attempts into client sessions: a request with seq == 1 opens a session."""
    groups: list[list[dict]] = []
    for row in attempts:
        if row["seq"] == 1 and row["attempt"] == 1:
            groups.append([])
        if not groups:
            groups.append([])
        groups[-1].append(row)
    return groups


def requests_from_attempts(attempts: list[dict]) -> list[dict]:
    """Logical requests (one per request folder) with their attempts."""
    by_folder: dict[str, list[dict]] = {}
    for row in attempts:
        by_folder.setdefault(row["folder"], []).append(row)
    out = []
    for folder, rows in by_folder.items():
        rows.sort(key=lambda r: r["attempt"] or 0)
        last = rows[-1]
        out.append(
            {
                "folder": folder,
                "request_id": rows[0]["request_id"],
                "kind": rows[0]["kind"],
                "mode": rows[0]["mode"],
                "target": rows[0]["target"],
                "folder_ns": rows[0]["folder_ns"],
                "attempts": rows,
                "n_attempts": len(rows),
                "first_attempt_ok": rows[0]["status"] == "completed",
                "final_status": last["status"],
                "accepted": last["status"] == "completed",
            }
        )
    out.sort(key=lambda r: r["folder_ns"])
    return out


def describe(values: list[float], digits: int = 3) -> dict:
    """n/min/median/mean/p90/max. p90 is given two ways and both are labelled."""
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals:
        return {"n": 0}
    n = len(vals)
    rank = math.ceil(0.9 * n)  # nearest-rank definition
    pos = 0.9 * (n - 1)  # linear interpolation (numpy default)
    lo, hi = math.floor(pos), math.ceil(pos)
    p90_lin = vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
    r = lambda x: round(x, digits)  # noqa: E731
    return {
        "n": n,
        "min": r(vals[0]),
        "median": r(statistics.median(vals)),
        "mean": r(statistics.fmean(vals)),
        "p90_nearest_rank": r(vals[rank - 1]),
        "p90_linear_interpolation": r(p90_lin),
        "max": r(vals[-1]),
        "p90_definitions": "nearest-rank = sorted[ceil(0.9*n)-1]; linear = numpy-style interpolation at 0.9*(n-1)",
    }


def has_japanese(text: str) -> bool:
    for ch in text or "":
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xFF66 <= o <= 0xFF9F:
            return True
    return False


def char_classes(text: str) -> str:
    """Describe a string without reproducing it: J = Japanese char, ? = literal '?', a = ASCII alnum."""
    out = []
    for ch in text:
        o = ord(ch)
        if ch == "?":
            out.append("?")
        elif 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            out.append("J")
        elif ch.isascii() and ch.isalnum():
            out.append("a")
        elif ch == "\ufffd":
            out.append("<U+FFFD>")
        else:
            out.append(f"<U+{o:04X}>")
    return "".join(out)


def try_import_vtubeclip():
    """Import project code read-only (no side effects at import time)."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    try:
        import vtubeclip  # noqa: F401

        return True, None
    except Exception as exc:  # pragma: no cover - environment dependent
        return False, f"{type(exc).__name__}: {exc}"


def generated_stamp(script: str) -> dict:
    return {
        "script": p(HERE / script),
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "root": p(ROOT),
        "read_only_inputs": True,
    }

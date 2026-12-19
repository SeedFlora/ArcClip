#!/usr/bin/env python3
"""A1: story-selection candidate and review funnel of the full-stream run.

Read-only reconstruction from the audit records of project
outputs/video_e5d8005471cdccc8_850a0554 and the helper/QA artifacts in
outputs/validation. Writes funnel.json and funnel.md next to this script only.

Run (stdlib only, no project imports, no model inference):
    py -3 build_funnel.py
Set PROJECT_ROOT to point at another checkout of the project tree if needed.

De-identification: no transcript text, no titles/captions, and no person,
channel, group, or work names are copied into the outputs. Examples are
paraphrased in English and cite segment IDs. Some *file paths* of the original
helper scripts and delivery folder embed the streamer's name in lower case;
they are cited verbatim only as source locations.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PROJECT_ROOT") or HERE.parents[3])
PROJECT = ROOT / "outputs" / "video_e5d8005471cdccc8_850a0554"
VALID = ROOT / "outputs" / "validation"
DELIVERY = ROOT / "outputs" / "deliveries" / "creator-youtube-2026-10-02"
SEL_DIR = PROJECT / "requests" / "additional-stories"
PILOT = ROOT / "outputs" / "video_e5d8005471cdccc8_c4db33ee"
MEANINGFUL = ROOT / "outputs" / "meaningful" / "video_e5d8005471cdccc8_c4db33ee"
OUT_JSON = HERE / "funnel.json"
OUT_MD = HERE / "funnel.md"

CAPS = {"title_en": 16, "selection_reason": 40, "essence_en": 40, "completeness_note": 30}


# ----------------------------------------------------------------- helpers
def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(value) -> str:
    """Replicates vtubeclip.cache.stable_hash for plain JSON values."""
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sid(x):
    return x.rsplit(":", 1)[-1] if isinstance(x, str) else x


def sids(xs):
    return [sid(x) for x in (xs or [])]


def ns_to_utc(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).isoformat(timespec="milliseconds")


def ts_to_utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="milliseconds")


def mtime_utc(path) -> str:
    return dt.datetime.fromtimestamp(Path(path).stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds")


def rnd(x, n=2):
    return None if x is None else round(float(x), n)


def ascii_or_class(text, fallback):
    if text is None:
        return None
    return text if all(ord(ch) < 128 for ch in text) else fallback


# ------------------------------------------------------------- transcript
transcript = load(PROJECT / "transcript.json")
SEGS = transcript["segments"]
POS = {s["segment_id"]: i for i, s in enumerate(SEGS)}


def span(start_id, end_id):
    if start_id not in POS or end_id not in POS:
        return None
    a, b = POS[start_id], POS[end_id]
    if b < a:
        return None
    return round(max(s["end_s"] for s in SEGS[a:b + 1]) - SEGS[a]["start_s"], 3)


# ------------------------------------------------------- core run artifacts
audit = load(VALID / "more-clips-story-audit.json")
AUDIT_BY_ID = {c["window_id"]: c for c in audit["candidates"]}
ALTERNATIVES = audit.get("alternatives", [])
sel = load(PROJECT / "additional_story_selection.json")
SEL_W = {w["window_id"]: w for w in sel["windows"]}
WINDOW_IDS = [w["window_id"] for w in sorted(sel["windows"], key=lambda w: w["source_start_s"])]
WIN_SEGS = {wid: set(SEL_W[wid]["clip"]["segment_ids"]) for wid in WINDOW_IDS}
clips = load(PROJECT / "clips.json")
CLIP_BY_ID = {c["clip_id"]: c for c in clips}
review = load(PROJECT / "review.json")
editorial_auto = {e["clip_id"]: e for e in load(PROJECT / "editorial.json")}
summary = load(PROJECT / "summary.json")
summary_prov = load(PROJECT / "summary_provenance.json")
summary_fail = load(PROJECT / "summary_model_failure.json")
summary_scope = load(PROJECT / "summary_scope.json")
recovery = load(PROJECT / "application_recovery.json")
fallback = load(PROJECT / "model_fallback.json")
llm_model = load(PROJECT / "llm_model.json")
project_config = load(PROJECT / "config.json")
auto_translations = {t["segment_id"]: t for t in load(PROJECT / "translations" / "context.json")["translations"]}
runtime = [json.loads(line) for line in (PROJECT / "runtime.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
RUNTIME_HL = {r["stage"][len("highlights_"):]: r for r in runtime if r["stage"].startswith("highlights_")}
RUNTIME_SUMMARY = next((r for r in runtime if r["stage"] == "summary_selected_conversations"), None)
posting_evidence = load(VALID / "more-clips-posting-evidence.json")
sub_review = load(VALID / "more-clips-subtitle-review.json")
sub_qa = load(VALID / "more-clips-subtitle-actual-qa.json")
review_applied = load(VALID / "more-clips-review-applied.json")
editorial_qa = load(VALID / "more-clips-editorial-qa.json")
selection_qa = load(VALID / "more-clips-selection-qa.json")
visual_review = load(VALID / "more-creator-visual-agent" / "visual-review.json")
media_qa = load(VALID / "more-creator-media" / "qa.json")
manifest = load(DELIVERY / "manifest.json")
MANIFEST_BY_CLIP = {s["clip_id"]: s for s in manifest["stories"]}
plan_additional = load(PROJECT / "requests" / "highlights-plan-additional-stories.json")


# ----------------------------------------------------------- request audit
REQ_RE = re.compile(r"([0-9a-f]{16})-(\d+)-(\d+)")


def classify_error(rec):
    status = rec.get("status")
    if status == "completed":
        return None
    if status == "interrupted":
        return "interrupted"
    err = rec.get("error") or ""
    rules = [
        ("ReadTimeout", "timeout"),
        ("below minimum duration", "duration_below_min"),
        ("exceeds maximum duration", "duration_above_max"),
        ("highlight title <=16 words", "word_caps_or_evidence_count"),
        ("must be ordered", "ordering"),
        ("end ID precedes start ID", "ordering"),
        ("unknown or unavailable segment ID", "ids_outside_chunk_or_unknown"),
        ("evidence must include", "evidence_rule"),
        ("evidence is outside", "evidence_rule"),
        ("duplicate evidence", "evidence_rule"),
        ("repeat one label", "repeated_label"),
        ("Repaired story must contain", "repair_does_not_contain_hint"),
        ("incomplete/truncated", "truncated"),
    ]
    for needle, label in rules:
        if needle in err:
            return label
    return "other"


def classify_reason(reason: str) -> str:
    if "below minimum duration" in reason:
        return "duration_below_min"
    if "exceeds maximum duration" in reason:
        return "duration_above_max"
    if "unreliable_dialogue_candidate" in reason:
        return "no_speech_majority"
    return "other"


def cand_summary(c, allowed=None, bounds=(30.0, 90.0)):
    s_, a_, p_, e_ = (c.get(k) for k in ("start_segment_id", "setup_segment_id", "payoff_segment_id", "end_segment_id"))
    ev = c.get("evidence_segment_ids") or []
    ids = [x for x in (s_, a_, p_, e_, *ev) if x]
    known = all(x in POS for x in ids)
    in_chunk = None if allowed is None else all(x in allowed for x in ids)
    ordered = bool(known and POS[s_] <= POS[a_] <= POS[p_] <= POS[e_])
    ev_ok = bool(
        known
        and {a_, p_} <= set(ev)
        and all(POS[s_] <= POS[x] <= POS[e_] for x in ev)
        and 1 <= len(ev) <= 2
        and len(set(ev)) == len(ev)
    )
    dur = span(s_, e_) if known else None
    words = {k: len((c.get(k) or "").split()) for k in CAPS}
    return {
        "start": sid(s_), "setup": sid(a_), "payoff": sid(p_), "end": sid(e_),
        "evidence": sids(ev), "n_evidence": len(ev),
        "category": c.get("category"), "rubric_score": c.get("rubric_score"),
        "duration_s": dur,
        "setup_equals_payoff": a_ == p_,
        "start_equals_setup_and_payoff_equals_end": bool(s_ == a_ and p_ == e_),
        "ids_within_request_chunk": in_chunk,
        "ordered_s_le_a_le_p_le_e": ordered,
        "evidence_rule_ok": ev_ok,
        "within_duration_bounds": None if dur is None else bool(bounds[0] <= dur <= bounds[1]),
        "word_counts": words,
        "word_caps_ok": all(words[k] <= cap for k, cap in CAPS.items()),
    }


def raw_candidates(rec):
    raw = rec.get("raw_response")
    if not raw:
        return []
    try:
        envelope = json.loads(raw)
        content = json.loads(envelope.get("message", {}).get("content", ""))
        return content.get("candidates", []) if isinstance(content, dict) else []
    except (ValueError, TypeError, AttributeError):
        return []


def kind_of(request_id: str) -> str:
    if request_id == "capability-probe":
        return "probe"
    if request_id.startswith("highlights-repair-chunk-"):
        return "selection_repair"
    if request_id.startswith("highlights-chunk-"):
        return "selection_initial"
    if request_id.startswith("summary-chunk-"):
        return "summary"
    return "other"


REQUESTS = []
for d in sorted(SEL_DIR.iterdir()):
    m = REQ_RE.fullmatch(d.name)
    if not (d.is_dir() and m):
        continue
    files = sorted(d.glob("attempt-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    recs = [(p, load(p)) for p in files]
    first = recs[0][1]
    try:
        payload = json.loads(first["request"]["messages"][-1]["content"])
    except (ValueError, KeyError, IndexError):
        payload = None
    seg_ids = [x["segment_id"] for x in payload.get("segments", [])] if isinstance(payload, dict) else []
    hint = payload.get("unverified_short_hint") if isinstance(payload, dict) else None
    allowed = set(seg_ids) if seg_ids else None
    attempts = []
    for path, rec in recs:
        rt = rec.get("ollama_runtime") or {}
        system = rec["request"]["messages"][0]["content"]
        validated = rec.get("validated_response") or {}
        vcands = validated.get("candidates", []) if isinstance(validated, dict) else []
        rcands = raw_candidates(rec) if rec.get("status") != "completed" else []
        eval_s = (rt.get("eval_duration") or 0) / 1e9
        prompt_s = (rt.get("prompt_eval_duration") or 0) / 1e9
        attempts.append({
            "file": rel(path),
            "attempt": rec.get("attempt"),
            "status": rec.get("status"),
            "latency_s": rnd(rec.get("latency_s"), 3),
            "http_status": rec.get("http_status"),
            "error_class": classify_error(rec),
            "error": ascii_or_class(rec.get("error"), classify_error(rec)),
            "options": rec["request"].get("options"),
            "num_gpu_option_sent": "num_gpu" in (rec["request"].get("options") or {}),
            "prompt_eval_count": rt.get("prompt_eval_count"),
            "eval_count": rt.get("eval_count"),
            "eval_tokens_per_s": rnd(rt["eval_count"] / eval_s, 2) if eval_s and rt.get("eval_count") else None,
            "prompt_tokens_per_s": rnd(rt["prompt_eval_count"] / prompt_s, 1) if prompt_s and rt.get("prompt_eval_count") else None,
            "estimated_input_tokens": rec.get("estimated_input_tokens"),
            "estimated_payload_tokens": rec.get("estimated_payload_tokens"),
            "payload_budget": rec.get("payload_budget"),
            "system_prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "system_prompt_stable_hash": stable_hash(system),
            "retry_correction_appended": "Previous validation failed" in system,
            "validated_candidates": [cand_summary(c, allowed) for c in vcands],
            "raw_candidates_in_failed_attempt": [cand_summary(c, allowed) for c in rcands],
        })
    last = attempts[-1]
    REQUESTS.append({
        "dir": rel(d),
        "request_id": first["request_id"],
        "kind": kind_of(first["request_id"]),
        "created_ns": int(m.group(2)),
        "created_utc": ns_to_utc(int(m.group(2))),
        "client_sequence": int(m.group(3)),
        "segment_ids": sids(seg_ids),
        "n_segments": len(seg_ids),
        "hint": None if not hint else {"start": sid(hint.get("start_segment_id")), "end": sid(hint.get("end_segment_id"))},
        "attempts": attempts,
        "n_attempts": len(attempts),
        "final_status": last["status"],
        "final_error_class": last["error_class"],
        "_seg_full": seg_ids,
    })
REQUESTS.sort(key=lambda r: r["created_ns"])
PROBES = [r for r in REQUESTS if r["kind"] == "probe"]
for r in REQUESTS:
    r["worker"] = sum(1 for p in PROBES if p["created_ns"] <= r["created_ns"])
    ids = set(r["_seg_full"])
    match = [w for w in WINDOW_IDS if ids and ids <= WIN_SEGS[w]]
    r["window_id"] = match[0] if len(match) == 1 else None
    if r["kind"] == "summary":
        r["windows_covered"] = [w for w in WINDOW_IDS if ids & WIN_SEGS[w]]

# ------------------------------------------------------------- plan files
PLANS = []
for p in sorted(SEL_DIR.glob("highlights-plan-*.json")) + sorted((SEL_DIR / "interrupted-plans").glob("highlights-plan-*.json")):
    o = load(p)
    ids = {x for chunk in o["chunks"] for x in chunk}
    wid = next(w for w in WINDOW_IDS if ids <= WIN_SEGS[w])
    PLANS.append({"file": rel(p), "window_id": wid, "interrupted": "interrupted-plans" in p.parts, "plan": o})
FINAL_PLAN = {p["window_id"]: p for p in PLANS if not p["interrupted"]}
INTERRUPTED_PLAN = {p["window_id"]: p for p in PLANS if p["interrupted"]}

# run label per selection request
for r in REQUESTS:
    if r["kind"].startswith("selection") and r["window_id"]:
        final_worker = max(x["worker"] for x in REQUESTS if x["window_id"] == r["window_id"] and x["kind"].startswith("selection"))
        if r["worker"] < final_worker:
            r["run"] = "interrupted_run" if r["window_id"] in INTERRUPTED_PLAN else "superseded_run"
        else:
            r["run"] = "final_run"
    else:
        r["run"] = None

# check that the aggregated llm_plans equal the eight final plan files
agg = sorted(json.dumps({"status": p["status"], "failed_chunks": p["failed_chunks"], "rejected_candidates": p["rejected_candidates"]}, sort_keys=True) for p in sel["llm_plans"])
files = sorted(json.dumps({"status": p["plan"]["status"], "failed_chunks": p["plan"]["failed_chunks"], "rejected_candidates": p["plan"]["rejected_candidates"]}, sort_keys=True) for p in FINAL_PLAN.values())
LLM_PLANS_MATCH_FILES = agg == files

# --------------------------------------------------------- Ollama server logs
STDOUT_LOG = VALID / "ollama-more-clips.stdout.log"
STDERR_LOG = VALID / "ollama-more-clips.stderr.log"


def go_duration(text: str) -> float:
    units = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}
    return sum(float(n) * units[u] for n, u in re.findall(r"([0-9.]+)(h|ms|µs|us|ns|m|s)", text.strip()))


tz_offset = dt.timedelta(0)
gpu_loads = []
decode_progress = collections.defaultdict(list)  # (server index, task) -> [(n_decoded, tg, tg_3s)]
cancels = []  # (server index, task)
with open(STDERR_LOG, encoding="utf-8", errors="replace") as handle:
    current = None
    for line in handle:
        mt = re.match(r"time=(\S+) ", line)
        if mt and tz_offset == dt.timedelta(0):
            stamp = dt.datetime.fromisoformat(mt.group(1))
            tz_offset = stamp.utcoffset() or dt.timedelta(0)
        if 'msg="starting llama-server"' in line:
            stamp = dt.datetime.fromisoformat(re.match(r"time=(\S+) ", line).group(1))
            ctx = re.search(r" -c (\d+) ", line)
            current = {
                "server_start_utc": stamp.astimezone(dt.timezone.utc).isoformat(timespec="seconds"),
                "context_flag": int(ctx.group(1)) if ctx else None,
                "ngl_0_flag": " -ngl 0" in line,
                "placement": None,
                "gpu_available_at_load": None,
                "system_ram_free_at_load": None,
            }
            gpu_loads.append(current)
            continue
        if current is not None:
            if current["gpu_available_at_load"] is None and 'msg="gpu memory"' in line:
                mg = re.search(r'available="([^"]+)"', line)
                current["gpu_available_at_load"] = mg.group(1) if mg else None
            if current["system_ram_free_at_load"] is None and 'msg="system memory"' in line:
                mg = re.search(r' free="([^"]+)"', line)
                current["system_ram_free_at_load"] = mg.group(1) if mg else None
            if current["placement"] is None:
                off = re.search(r"offloaded (\d+)/(\d+) layers to GPU", line)
                if off:
                    current["placement"] = f"{off.group(1)}/{off.group(2)} layers offloaded to GPU"
                elif "no usable GPU found" in line:
                    current["placement"] = "CPU only (no usable GPU / -ngl 0)"
        md_ = re.search(r"task (\d+) \| n_decoded =\s*(\d+), tg =\s*([0-9.]+) t/s, tg_3s =\s*([0-9.]+) t/s", line)
        if md_ and gpu_loads:
            decode_progress[(len(gpu_loads), int(md_.group(1)))].append((int(md_.group(2)), float(md_.group(3)), float(md_.group(4))))
        mc = re.search(r"cancel task, id_task = (\d+)", line)
        if mc and gpu_loads:
            cancels.append((len(gpu_loads), int(mc.group(1))))
CANCELLED_TASKS = []
for server, task in cancels:
    prog = decode_progress.get((server, task), [])
    CANCELLED_TASKS.append({
        "llama_server_load_index": server,
        "server_start_utc": gpu_loads[server - 1]["server_start_utc"],
        "task": task,
        "last_logged_n_decoded": prog[-1][0] if prog else 0,
        "last_logged_mean_tokens_per_s": prog[-1][1] if prog else None,
        "max_3s_tokens_per_s": max((p[2] for p in prog), default=None),
        "min_3s_tokens_per_s": min((p[2] for p in prog), default=None),
        "last_3s_tokens_per_s": prog[-1][2] if prog else None,
    })

GIN = []
gin_re = re.compile(r'^\[GIN\] (\d{4}/\d{2}/\d{2}) - (\d{2}:\d{2}:\d{2}) \|\s*(\d{3}) \|\s*(\S+) \|\s*\S+ \|\s*(\w+)\s+"([^"]+)"')
with open(STDOUT_LOG, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        mg = gin_re.match(line)
        if not mg:
            continue
        local = dt.datetime.strptime(mg.group(1) + " " + mg.group(2), "%Y/%m/%d %H:%M:%S")
        end_utc = (local - tz_offset).replace(tzinfo=dt.timezone.utc)
        GIN.append({"end_utc": end_utc, "status": int(mg.group(3)), "duration_s": go_duration(mg.group(4)), "method": mg.group(5), "path": mg.group(6)})
GIN_CHAT = [g for g in GIN if g["path"] == "/api/chat"]

# match every attempt to the server-side /api/chat line (start time within 2.5 s)
for r in REQUESTS:
    start = r["created_ns"] / 1e9
    for a in r["attempts"]:
        best = None
        for g in GIN_CHAT:
            server_start = g["end_utc"].timestamp() - g["duration_s"]
            diff = abs(server_start - start)
            if diff <= 2.5 and (best is None or diff < best[0]):
                best = (diff, g)
        a["server_log_match"] = None if best is None else {
            "server_end_utc": best[1]["end_utc"].isoformat(timespec="seconds"),
            "http_status": best[1]["status"],
            "server_duration_s": rnd(best[1]["duration_s"], 3),
        }
        a["estimated_start_utc"] = ts_to_utc(start)
        start += (a["latency_s"] if a["latency_s"] is not None else (best[1]["duration_s"] if best else 0.0))

# ------------------------------------------------------- per-window funnel
DUR_BOUNDS = tuple(FINAL_PLAN[WINDOW_IDS[0]]["plan"]["duration_bounds_s"])


def stats(reqs):
    atts = [a for r in reqs for a in r["attempts"]]
    vfail = collections.Counter(a["error_class"] for a in atts if a["error_class"] not in (None, "timeout", "interrupted"))
    timeouts = [a for a in atts if a["error_class"] == "timeout"]
    return {
        "requests": len(reqs),
        "requests_initial": sum(r["kind"] == "selection_initial" for r in reqs),
        "requests_repair": sum(r["kind"] == "selection_repair" for r in reqs),
        "attempts": len(atts),
        "retries": len(atts) - len(reqs),
        "timeouts_attempt_level": len(timeouts),
        "timeout_latencies_s": [a["latency_s"] for a in timeouts],
        "validation_failures_attempt_level": dict(vfail),
        "interrupted_attempts": sum(a["error_class"] == "interrupted" for a in atts),
        "failed_requests": sum(r["final_status"] != "completed" for r in reqs),
        "failed_requests_by_final_error": dict(collections.Counter(r["final_error_class"] for r in reqs if r["final_status"] != "completed")),
        "completed_requests": sum(r["final_status"] == "completed" for r in reqs),
        "validated_candidates_initial": sum(len(a["validated_candidates"]) for r in reqs if r["kind"] == "selection_initial" for a in r["attempts"]),
        "validated_candidates_repair": sum(len(a["validated_candidates"]) for r in reqs if r["kind"] == "selection_repair" for a in r["attempts"]),
        "raw_candidates_in_failed_attempts": sum(len(a["raw_candidates_in_failed_attempt"]) for a in atts),
        "request_latency_sum_s": rnd(sum(a["latency_s"] or 0.0 for a in atts), 3),
    }


WINDOW_ROWS = []
for wid in WINDOW_IDS:
    w = SEL_W[wid]
    a = AUDIT_BY_ID[wid]
    clip = CLIP_BY_ID[w["clip_id"]]
    fp = FINAL_PLAN[wid]["plan"]
    reqs_final = [r for r in REQUESTS if r["window_id"] == wid and r["run"] == "final_run"]
    reqs_int = [r for r in REQUESTS if r["window_id"] == wid and r["run"] == "interrupted_run"]
    rejected = fp["rejected_candidates"]
    rej_by_reason = collections.Counter(classify_reason(x["reason"]) for x in rejected)
    rej_detail = []
    for x in rejected:
        cs = cand_summary(x["candidate"], {i for i in fp["chunks"][x["chunk_index"]]}, DUR_BOUNDS)
        rej_detail.append({"chunk_index": x["chunk_index"], "origin": x["origin"], "reason_class": classify_reason(x["reason"]), **{k: cs[k] for k in ("start", "setup", "payoff", "end", "evidence", "duration_s", "rubric_score")}})
    repairs = [{"chunk_index": x["chunk_index"], "request_id": x["request_id"], "hint": [sid(x["source_candidate"]["start_segment_id"]), sid(x["source_candidate"]["end_segment_id"])], "status": x["status"], "error_class": classify_error({"status": "failed", "error": x.get("error", "")}) if x["status"] == "failed" else None} for x in fp["repair_attempts"]]
    valid = fp.get("candidates_before_selection", [])
    selected = fp.get("selected_clips", [])
    ev_scope = w["assistant_scope_evidence_ids"]
    coverage = [{
        "clip_id": c["clip_id"], "start": sid(c["start_segment_id"]), "end": sid(c["end_segment_id"]),
        "setup": sid(c["setup_segment_id"]), "payoff": sid(c["payoff_segment_id"]),
        "duration_s": rnd(c["end_s"] - c["start_s"], 2), "selection_mode": c.get("selection_mode"),
        "covers_all_assistant_evidence": set(ev_scope) <= set(c["segment_ids"]),
        "assistant_evidence_missing": [sid(x) for x in ev_scope if x not in c["segment_ids"]],
    } for c in selected]
    gate = fp.get("dialogue_gate_results", [])
    st_final = stats(reqs_final)
    st_int = stats(reqs_int) if reqs_int else None
    if w["selection_origin"] == "llm_with_assistant_scope_review":
        outcome = "delivered_automatic"
    elif selected:
        outcome = "replaced_by_assistant (code-valid automatic arc did not contain all assistant-marked evidence)"
    else:
        outcome = "none_automatic -> assistant_curated"
    if selected:
        why = "code-valid arc found; missing assistant evidence " + ",".join(coverage[0]["assistant_evidence_missing"])
    elif st_final["requests_initial"] and st_final["completed_requests"] == 0:
        why = "every chunk request timed out; no candidate returned"
    elif rejected:
        why = "all returned candidates < %.0f s; repair requests ended %s" % (DUR_BOUNDS[0], "/".join(sorted({x["error_class"] or x["status"] for x in repairs})))
    else:
        why = "no candidate"
    rt = RUNTIME_HL.get(wid, {})
    stage_metrics = rt.get("llm_metrics", {})
    final_worker = reqs_final[0]["worker"] if reqs_final else None
    WINDOW_ROWS.append({
        "window_id": wid,
        "chosen_by": "cloud AI assistant (assistant_source_review)",
        "audit_priority": a.get("priority"),
        "audit_selected": a.get("selected"),
        "audit_review_origin": a.get("review_origin"),
        "source_start_s": w["source_start_s"],
        "source_end_s": w["source_end_s"],
        "duration_s": rnd(w["source_end_s"] - w["source_start_s"], 2),
        "n_segments": len(WIN_SEGS[wid]),
        "window_equals_delivered_interval": (w["source_start_s"], w["source_end_s"]) == (clip["start_s"], clip["end_s"]) and set(clip["segment_ids"]) == WIN_SEGS[wid],
        "audit_bounds_equal_window": (a["start_s"], a["end_s"]) == (w["source_start_s"], w["source_end_s"]) and set(a.get("normalized_source_segment_ids", [])) == WIN_SEGS[wid],
        "n_assistant_scope_evidence_ids": len(ev_scope),
        "assistant_scope_evidence_ids": sids(ev_scope),
        "no_speech_flagged_segments": sum("high_no_speech_indicator" in SEGS[POS[x]].get("review_flags", []) for x in WIN_SEGS[wid]),
        "worker_final_run": final_worker,
        "plan_file": FINAL_PLAN[wid]["file"],
        "selection_policy": fp.get("selection_policy"),
        "prompt_version": fp.get("prompt_version"),
        "n_chunks": len(fp["chunks"]),
        "chunk_sizes": [len(c) for c in fp["chunks"]],
        "chunk_ranges": [[sid(c[0]), sid(c[-1])] for c in fp["chunks"]],
        "final_run": st_final,
        "interrupted_run": None if not reqs_int else {**st_int, "plan_file": INTERRUPTED_PLAN[wid]["file"], "worker": reqs_int[0]["worker"]},
        "plan_status": fp["status"],
        "rejected_candidates_by_reason": {k: rej_by_reason.get(k, 0) for k in ("duration_below_min", "duration_above_max", "no_speech_majority", "other")},
        "rejected_candidates": rej_detail,
        "repair_attempts": repairs,
        "dialogue_gate_results": [{"clip_id": g["clip_id"], "passed": g["passed"], "flagged": g["flagged_count"], "segments": g["segment_count"]} for g in gate],
        "structurally_valid_arcs": len(valid),
        "local_selector_selected": coverage,
        "failed_chunks_in_selection_record": len(fp["failed_chunks"]),
        "failed_chunks_by_class": dict(collections.Counter(classify_error({"status": "failed", "error": f["error"]}) for f in fp["failed_chunks"])),
        "selection_origin": w["selection_origin"],
        "outcome": outcome,
        "reason_no_automatic_delivery": why,
        "delivered_clip_id": w["clip_id"],
        "delivered_interval_s": [clip["start_s"], clip["end_s"]],
        "delivered_video_files": len(MANIFEST_BY_CLIP.get(w["clip_id"], {}).get("files", {})),
        "runtime_stage_duration_s": rnd(rt.get("duration_s"), 3),
        "runtime_requests_total_field": stage_metrics.get("requests_total"),
        "runtime_failed_attempts_field": stage_metrics.get("failed_attempts"),
        "runtime_fields_match_attempt_records": stage_metrics.get("requests_total") == st_final["attempts"] and stage_metrics.get("failed_attempts") == st_final["attempts"] - st_final["completed_requests"],
    })


def total(key, run="final_run"):
    return sum((row[run] or {}).get(key, 0) for row in WINDOW_ROWS)


def total_counter(key, run="final_run"):
    c = collections.Counter()
    for row in WINDOW_ROWS:
        c.update((row[run] or {}).get(key, {}))
    return dict(c)


TOTALS = {
    "windows": len(WINDOW_ROWS),
    "alternative_windows_suggested_not_exported": len(ALTERNATIVES),
    "segments_in_windows": sum(r["n_segments"] for r in WINDOW_ROWS),
    "audio_in_windows_s": rnd(sum(r["duration_s"] for r in WINDOW_ROWS), 2),
    "chunks": sum(r["n_chunks"] for r in WINDOW_ROWS),
    "final_run": {k: total(k) for k in ("requests", "requests_initial", "requests_repair", "attempts", "retries", "timeouts_attempt_level", "interrupted_attempts", "failed_requests", "completed_requests", "validated_candidates_initial", "validated_candidates_repair", "raw_candidates_in_failed_attempts")},
    "interrupted_run": {k: total(k, "interrupted_run") for k in ("requests", "requests_initial", "requests_repair", "attempts", "retries", "timeouts_attempt_level", "interrupted_attempts", "failed_requests", "completed_requests", "validated_candidates_initial", "raw_candidates_in_failed_attempts")},
    "validation_failures_attempt_level_final_run": total_counter("validation_failures_attempt_level"),
    "validation_failures_attempt_level_interrupted_run": total_counter("validation_failures_attempt_level", "interrupted_run"),
    "failed_requests_by_final_error_final_run": total_counter("failed_requests_by_final_error"),
    "rejected_candidates_by_reason": {k: sum(r["rejected_candidates_by_reason"][k] for r in WINDOW_ROWS) for k in ("duration_below_min", "duration_above_max", "no_speech_majority", "other")},
    "repair_requests": sum(len(r["repair_attempts"]) for r in WINDOW_ROWS),
    "dialogue_gate_evaluations": sum(len(r["dialogue_gate_results"]) for r in WINDOW_ROWS),
    "dialogue_gate_failures": sum(not g["passed"] for r in WINDOW_ROWS for g in r["dialogue_gate_results"]),
    "structurally_valid_arcs": sum(r["structurally_valid_arcs"] for r in WINDOW_ROWS),
    "valid_arcs_covering_all_assistant_evidence": sum(c["covers_all_assistant_evidence"] for r in WINDOW_ROWS for c in r["local_selector_selected"]),
    "delivered_automatic": sum(r["selection_origin"] == "llm_with_assistant_scope_review" for r in WINDOW_ROWS),
    "delivered_assistant_curated": sum(r["selection_origin"] == "assistant_curated_from_asr" for r in WINDOW_ROWS),
    "delivered_video_files": sum(r["delivered_video_files"] for r in WINDOW_ROWS),
    "runtime_stage_duration_sum_s": rnd(sum(r["runtime_stage_duration_s"] or 0 for r in WINDOW_ROWS), 3),
}
TOTALS["all_runs"] = {k: TOTALS["final_run"][k] + TOTALS["interrupted_run"].get(k, 0) for k in TOTALS["final_run"] if k in TOTALS["interrupted_run"]}

# ------------------------------------------------------ paper reconciliation
FC = sel["failed_chunks"]


def fc_class(f):
    return classify_error({"status": "failed", "error": f["error"]})


def fc_window(f):
    ids = set(f["segment_ids"])
    return next(w for w in WINDOW_IDS if ids <= WIN_SEGS[w])


fc_rows = [{"window_id": fc_window(f), "phase": f["phase"], "request_id": f["request_id"], "chunk_index": f["chunk_index"], "error_class": fc_class(f), "attempts_reported": int(re.search(r"after (\d+) attempts", f["error"]).group(1))} for f in FC]
rej_all = [(row["window_id"], x) for row in WINDOW_ROWS for x in row["rejected_candidates"]]
repair_rows = [(row["window_id"], x) for row in WINDOW_ROWS for x in row["repair_attempts"]]
repair_req_records = [r for r in REQUESTS if r["kind"] == "selection_repair" and r["run"] == "final_run"]
repair_raw = []
for r in repair_req_records:
    for a in r["attempts"]:
        for c in a["raw_candidates_in_failed_attempt"]:
            repair_raw.append({"window_id": r["window_id"], "request_dir": r["dir"], "attempt": a["attempt"], "start": c["start"], "end": c["end"], "duration_s": c["duration_s"], "same_interval_as_hint": [c["start"], c["end"]] == [r["hint"]["start"], r["hint"]["end"]] if r["hint"] else None})
timeout_fc = [x for x in fc_rows if x["error_class"] == "timeout"]
short_fc = [x for x in fc_rows if x["error_class"] == "duration_below_min"]
timeout_latencies = [a["latency_s"] for r in REQUESTS if r["run"] == "final_run" for a in r["attempts"] if a["error_class"] == "timeout"]
w04 = next((row for row in WINDOW_ROWS if row["structurally_valid_arcs"]), None)

summary_req = next(r for r in REQUESTS if r["kind"] == "summary")
summary_plan_file = next(SEL_DIR.glob("summary-plan-*.json"))
summary_plan = load(summary_plan_file)
stage_files = {p.name: load(p) for p in SEL_DIR.glob("stage-*.json")}
sel_stage = next(v for v in stage_files.values() if v["stage"] == "additional_story_selection")
sum_stage = next(v for v in stage_files.values() if v["stage"] == "summary")
int_row = next((row for row in WINDOW_ROWS if row["interrupted_run"]), None)
int_reqs = [r for r in REQUESTS if r["run"] == "interrupted_run"]
int_attempts = [a for r in int_reqs for a in r["attempts"]]
int_server_s = sum((a["latency_s"] if a["latency_s"] is not None else (a["server_log_match"] or {}).get("server_duration_s", 0.0)) for a in int_attempts)
worker_windows = collections.defaultdict(list)
for row in WINDOW_ROWS:
    worker_windows[row["worker_final_run"]].append(row["window_id"])
sel_requests_all = [r for r in REQUESTS if r["kind"].startswith("selection")]
last_sel_end = max(r["created_ns"] / 1e9 + sum(a["latency_s"] or 0 for a in r["attempts"]) for r in sel_requests_all)
first_probe_start = PROBES[0]["created_ns"] / 1e9

RECON = {
    "failed_chunk_requests": {
        "paper": "Twelve chunk requests failed",
        "unit": "distinct model requests (request_id within one window run) whose last attempt failed; initial chunk requests and repair requests are both counted",
        "value": len(FC),
        "by_class": dict(collections.Counter(x["error_class"] for x in fc_rows)),
        "by_phase": dict(collections.Counter(x["phase"] for x in fc_rows)),
        "by_window": {w: [f"{x['phase']}:{x['request_id']}:{x['error_class']}" for x in fc_rows if x["window_id"] == w] for w in WINDOW_IDS},
        "cross_check_attempt_records": TOTALS["final_run"]["failed_requests"],
        "source": "outputs/video_e5d8005471cdccc8_850a0554/additional_story_selection.json: failed_chunks[] (len) and llm_plans[]; cross-checked against final-run requests/additional-stories/*/attempt-N.json (last attempt status != completed)",
    },
    "timeouts_60s": {
        "paper": "8 time-outs at the 60 s limit",
        "unit": "failed requests whose final error is ReadTimeout (with retries=0 each is also exactly one attempt)",
        "value": len(timeout_fc),
        "by_phase": dict(collections.Counter(x["phase"] for x in timeout_fc)),
        "by_window": dict(collections.Counter(x["window_id"] for x in timeout_fc)),
        "attempt_latencies_s": sorted(timeout_latencies),
        "all_in_worker": sorted({r["worker"] for r in REQUESTS if r["run"] == "final_run" for a in r["attempts"] if a["error_class"] == "timeout"}),
        "not_counted_here": {
            "interrupted_run_timeout_attempts": TOTALS["interrupted_run"]["timeouts_attempt_level"],
            "interrupted_run_timeout_latency_s": [a["latency_s"] for a in int_attempts if a["error_class"] == "timeout"],
            "summary_timeout_attempts": sum(a["error_class"] == "timeout" for a in summary_req["attempts"]),
        },
        "source": "additional_story_selection.json failed_chunks[].error contains 'ReadTimeout'; latencies from requests/additional-stories/*/attempt-N.json latency_s",
    },
    "repairs_still_short": {
        "paper": "4 repaired arcs still shorter than 30 s",
        "unit": "repair requests (one per chunk) whose every attempt returned an arc below 30 s; attempts are counted separately",
        "value": len(short_fc),
        "repair_attempts_still_short": sum(1 for x in repair_raw if x["duration_s"] is not None and x["duration_s"] < DUR_BOUNDS[0]),
        "by_window": dict(collections.Counter(x["window_id"] for x in short_fc)),
        "attempts_per_request": {x["window_id"] + ":" + x["request_id"]: x["attempts_reported"] for x in short_fc},
        "repair_returned_same_interval_as_hint_attempts": sum(1 for x in repair_raw if x["same_interval_as_hint"]),
        "repaired_arc_durations_s_unique": sorted({x["duration_s"] for x in repair_raw}),
        "repair_raw_candidates": repair_raw,
        "source": "additional_story_selection.json failed_chunks[] phase=repair with 'below minimum duration'; raw candidates parsed from raw_response of the failed repair attempt records",
    },
    "duration_rejected_candidates": {
        "paper": "6 candidates were rejected by the duration rule in Eq. (1)",
        "unit": "candidates (one model response may hold up to 2)",
        "value": len(rej_all),
        "below_min": sum(1 for _, x in rej_all if x["reason_class"] == "duration_below_min"),
        "above_max": sum(1 for _, x in rej_all if x["reason_class"] == "duration_above_max"),
        "durations_s": sorted(x["duration_s"] for _, x in rej_all),
        "from_chunk_responses": len({(w, x["chunk_index"]) for w, x in rej_all}),
        "by_window": dict(collections.Counter(w for w, _ in rej_all)),
        "source": "additional_story_selection.json llm_plans[].rejected_candidates[] (reason 'complete narrative is below minimum duration'); durations recomputed from transcript.json segment times",
    },
    "overlap_explanation": {
        "repair_requests_triggered_by_rejected_candidates": len(repair_rows),
        "repairs_ending_still_short": sum(1 for _, x in repair_rows if x["error_class"] == "duration_below_min"),
        "repairs_ending_in_timeout": sum(1 for _, x in repair_rows if x["error_class"] == "timeout"),
        "initial_requests_ending_in_timeout": sum(1 for x in timeout_fc if x["phase"] == "initial"),
        "text": "The 6 rejected candidates (unit: candidates) came from %d completed chunk responses in %d windows; each such chunk triggered exactly one repair request (%d repair requests). %d of these repair requests are the '%d repaired arcs still shorter than 30 s' and %d is one of the '%d time-outs'. The other %d time-outs are initial chunk requests that returned nothing. Hence the 12 failed requests = %d time-outs + %d still-short repairs (disjoint), and 5 of the 12 are repair requests caused by the 6 rejected candidates. The code-valid 43.7 s arc came from a chunk whose sibling chunk in the same window produced one of the 6 rejected candidates." % (
            len({(w, x["chunk_index"]) for w, x in rej_all}), len({w for w, _ in rej_all}), len(repair_rows),
            sum(1 for _, x in repair_rows if x["error_class"] == "duration_below_min"), len(short_fc),
            sum(1 for _, x in repair_rows if x["error_class"] == "timeout"), len(timeout_fc),
            sum(1 for x in timeout_fc if x["phase"] == "initial"), len(timeout_fc), len(short_fc)),
        "source": "plan files requests/additional-stories/highlights-plan-*.json (rejected_candidates, repair_attempts, failed_chunks)",
    },
    "code_valid_arc": {
        "paper": "its code-validated 43.7 s arc did not cover all assistant-marked evidence and was replaced",
        "window_id": w04["window_id"] if w04 else None,
        "arc": w04["local_selector_selected"][0] if w04 else None,
        "assistant_evidence_ids": w04["assistant_scope_evidence_ids"] if w04 else None,
        "acceptance_rule": "generate_more_creator.py: complete = [c for c in actual if set(evidence) <= set(c.segment_ids)] where evidence = assistant setup/payoff/evidence-quote segment IDs",
        "source": "requests/additional-stories/highlights-plan-9dbaa99acd70dad9.json selected_clips[0]; additional_story_selection.json windows[assistant-story-04].llm_candidates and assistant_scope_evidence_ids; outputs/validation/generate_more_creator.py",
    },
    "summary_timeout": {
        "paper": "The automatic summary of the selected windows (445.0 s of audio) also timed out",
        "requested_audio_s": rnd(RUNTIME_SUMMARY["requested_audio_s"], 2) if RUNTIME_SUMMARY else None,
        "summary_plan_chunks": len(summary_plan["chunks"]),
        "summary_plan_chunk_sizes": [len(c) for c in summary_plan["chunks"]],
        "requests_sent": 1,
        "request_id": summary_req["request_id"],
        "segments_in_request": summary_req["n_segments"],
        "windows_covered_by_request": summary_req.get("windows_covered"),
        "attempt_latency_s": summary_req["attempts"][0]["latency_s"],
        "error_class": summary_req["final_error_class"],
        "stage_status": sum_stage["status"],
        "stage_duration_s": rnd(sum_stage["duration_s"], 3),
        "source": "requests/additional-stories/baa56485102088a5-1790913632878513000-13/attempt-1.json; summary-plan-a413998aed6f0018.json chunks; stage-fa7209f7c1fdc815-1790913695391429500.json; runtime.jsonl stage summary_selected_conversations; summary_model_failure.json",
    },
    "selection_stage_time": {
        "paper": "Table 3: Selection, 8 windows, Qwen3 4B, GPU, 796.5 s",
        "sum_of_8_runtime_stage_durations_s": TOTALS["runtime_stage_duration_sum_s"],
        "by_worker_s": {f"worker{wk}": rnd(sum(RUNTIME_HL[w]["duration_s"] for w in ws), 3) for wk, ws in sorted(worker_windows.items())},
        "windows_by_worker": {f"worker{wk}": ws for wk, ws in sorted(worker_windows.items())},
        "excluded_capability_probes_s": rnd(sum(a["latency_s"] for r in PROBES for a in r["attempts"]), 3),
        "excluded_interrupted_run_s": rnd(int_server_s, 3),
        "interrupted_run_attempt_times_s": [a["latency_s"] if a["latency_s"] is not None else (a["server_log_match"] or {}).get("server_duration_s") for a in int_attempts],
        "worker2_stage_file_duration_s": rnd(sel_stage["duration_s"], 3),
        "worker2_stage_file_request_latency_s": rnd(sel_stage["request_latency_s"], 3),
        "worker2_stage_file_attempts": sel_stage["requests_total"],
        "worker2_stage_file_failed_attempts": sel_stage["failed_attempts"],
        "wall_clock_first_probe_to_last_selection_response_s": rnd(last_sel_end - first_probe_start, 1),
        "source": "runtime.jsonl stages highlights_assistant-story-* (duration_s); requests/additional-stories/stage-4ba99e91eeb74993-1790913632755395900.json; capability-probe attempt records; interrupted attempt 3 duration from outputs/validation/ollama-more-clips.stdout.log (server-side /api/chat line)",
    },
}

# ------------------------------------------------------- selector versions
def first_attempt(kind, worker):
    r = next(x for x in REQUESTS if x["kind"] == kind and x["worker"] == worker)
    return r["attempts"][0]


laptop_yaml = (ROOT / "configs" / "laptop.yaml").read_text(encoding="utf-8")
yaml_llm = {k: re.search(rf"^\s+{k}:\s*(\S+)", laptop_yaml, re.M).group(1) for k in ("model", "num_ctx", "retries", "timeout_s")}
prompt_dir = ROOT / "src" / "vtubeclip" / "prompts"
hl_prompt = (prompt_dir / "highlights.txt").read_text(encoding="utf-8")
rp_prompt = (prompt_dir / "highlights_repair.txt").read_text(encoding="utf-8")
gen_script = (VALID / "generate_more_creator.py").read_text(encoding="utf-8")
top_k_match = re.search(r"config\.highlight\.top_k\s*=\s*(\d+)", gen_script)
w1_failed = [r for r in REQUESTS if r["worker"] == 1 and r["kind"].startswith("selection") and r["final_status"] != "completed"]
w1_attempt_counts = sorted({r["n_attempts"] for r in w1_failed})
w1_timeout = [a["latency_s"] for r in REQUESTS if r["worker"] == 1 for a in r["attempts"] if a["error_class"] == "timeout"]
fp0 = FINAL_PLAN[WINDOW_IDS[0]]["plan"]
first_initial = [a for r in REQUESTS if r["kind"] == "selection_initial" for a in r["attempts"] if not a["retry_correction_appended"]]
first_repair = [a for r in REQUESTS if r["kind"] == "selection_repair" for a in r["attempts"] if not a["retry_correction_appended"]]
plan_repair_hashes = sorted({p["plan"].get("repair_prompt_hash") for p in PLANS})
overlaps = sorted({len(set(p["plan"]["chunks"][i]) & set(p["plan"]["chunks"][i + 1])) for p in PLANS for i in range(len(p["plan"]["chunks"]) - 1)})
options_by_worker = {f"worker{wk}": sorted({json.dumps(a["options"], sort_keys=True) for r in REQUESTS if r["worker"] == wk and r["kind"].startswith("selection") for a in r["attempts"]}) for wk in sorted({r["worker"] for r in REQUESTS})}
SELECTOR = {
    "window_level_policy": plan_additional.get("selection_policy"),
    "window_level_policy_source": "outputs/video_e5d8005471cdccc8_850a0554/requests/highlights-plan-additional-stories.json selection_policy",
    "chunk_level_policy": sorted({p["plan"].get("selection_policy") for p in PLANS}),
    "prompt_version": sorted({p["plan"].get("prompt_version") for p in PLANS}),
    "highlights_prompt_sha256_in_first_attempts": sorted({a["system_prompt_sha256"] for a in first_initial}),
    "highlights_prompt_single_version_in_run": len({a["system_prompt_sha256"] for a in first_initial}) == 1,
    "repair_prompt_hash_in_plans": plan_repair_hashes,
    "repair_prompt_first_attempts_match_plan_hash": len(plan_repair_hashes) == 1 and all(a["system_prompt_stable_hash"] == plan_repair_hashes[0] for a in first_repair),
    "current_prompt_files_equal_run_prompts": {
        "highlights.txt": {a["system_prompt_sha256"] for a in first_initial} == {hashlib.sha256(hl_prompt.encode("utf-8")).hexdigest()},
        "highlights_repair.txt": [stable_hash(rp_prompt)] == plan_repair_hashes,
        "note": "informational only; src/ is being edited concurrently and has no commit history",
    },
    "plan_parameters": {k: fp0.get(k) for k in ("candidate_limit_per_chunk", "repair_limit_per_chunk", "duration_bounds_s", "budget_estimate", "repair_budget_estimate", "estimator", "dialogue_gate", "fresh_candidate_padding", "output_word_caps")},
    "chunk_overlap_segments_observed": overlaps,
    "top_k_per_window": int(top_k_match.group(1)) if top_k_match else None,
    "top_k_source": "outputs/validation/generate_more_creator.py: config.highlight.top_k assignment",
    "request_options_by_worker": options_by_worker,
    "model": llm_model.get("model"),
    "model_digest": llm_model.get("digest"),
    "ollama_version": llm_model.get("version"),
    "quantization": llm_model.get("model_details", {}).get("quantization_level"),
    "request_options_seen": sorted({json.dumps(a["options"], sort_keys=True) for r in REQUESTS if r["kind"] != "probe" for a in r["attempts"]}),
    "num_gpu_sent_in_any_selection_or_summary_request": any(a["num_gpu_option_sent"] for r in REQUESTS for a in r["attempts"]),
    "workers": {
        "worker1": {
            "windows": worker_windows.get(1, []) + ([int_row["window_id"] + " (interrupted first run)"] if int_row else []),
            "timeout_s": "300 (inferred: the only time-out attempt ended after %s s; the server logged status 500 after 5m0s)" % w1_timeout,
            "retries": "%s (inferred: every failed worker-1 request has %s attempts and its error reads 'failed after %s attempts')" % (max(w1_attempt_counts) - 1 if w1_attempt_counts else None, w1_attempt_counts, max(w1_attempt_counts) if w1_attempt_counts else None),
            "config_file_record": "none preserved: llm_model.json and requests/additional-stories/preflight.json were overwritten by worker 2 / the summary stage",
            "consistent_with": "configs/laptop.yaml llm: %s" % yaml_llm,
            "num_ctx": 4096,
            "placement": gpu_loads[0]["placement"] if gpu_loads else None,
            "placement_source": "outputs/validation/ollama-more-clips.stderr.log first 'starting llama-server' (%s UTC) followed by load_tensors offload line" % (gpu_loads[0]["server_start_utc"] if gpu_loads else None),
        },
        "worker2": {
            "windows": worker_windows.get(2, []),
            "timeout_s": llm_model["config"]["timeout_s"],
            "retries": llm_model["config"]["retries"],
            "num_ctx": llm_model["config"]["num_ctx"],
            "config_source": "outputs/video_e5d8005471cdccc8_850a0554/llm_model.json config; application_recovery.json new_request_timeout_s/new_retries",
            "placement": gpu_loads[1]["placement"] if len(gpu_loads) > 1 else None,
            "placement_source": "ollama-more-clips.stderr.log second 'starting llama-server' (%s UTC)" % (gpu_loads[1]["server_start_utc"] if len(gpu_loads) > 1 else None),
            "summary_request_placement": gpu_loads[2]["placement"] if len(gpu_loads) > 2 else None,
        },
    },
    "recovery_record": recovery,
    "ollama_model_loads": gpu_loads[:5],
    "throughput_by_worker": {
        f"worker{wk}": (lambda vals, pvals: {
            "attempts_with_runtime": len(vals),
            "eval_tokens_per_s_min": min(vals) if vals else None,
            "eval_tokens_per_s_median": sorted(vals)[len(vals) // 2] if vals else None,
            "eval_tokens_per_s_max": max(vals) if vals else None,
            "prompt_tokens_per_s_min": min(pvals) if pvals else None,
            "prompt_tokens_per_s_max": max(pvals) if pvals else None,
        })(
            [a["eval_tokens_per_s"] for r in REQUESTS if r["worker"] == wk and r["kind"].startswith("selection") for a in r["attempts"] if a["eval_tokens_per_s"]],
            [a["prompt_tokens_per_s"] for r in REQUESTS if r["worker"] == wk and r["kind"].startswith("selection") for a in r["attempts"] if a["prompt_tokens_per_s"] and not a["retry_correction_appended"]],
        )
        for wk in sorted({r["worker"] for r in REQUESTS})
    },
    "throughput_source": "ollama_runtime.eval_count / eval_duration and prompt_eval_count / prompt_eval_duration in requests/additional-stories/*/attempt-N.json (selection requests; prompt rate excludes retries that reuse the prompt cache)",
    "cancelled_server_tasks": CANCELLED_TASKS,
    "cancelled_server_tasks_source": "outputs/validation/ollama-more-clips.stderr.log: 'cancel task, id_task = N' lines and the preceding 'task N | n_decoded = X, tg = Y t/s, tg_3s = Z t/s' progress lines, grouped by llama-server load",
    "other_runs_for_labelling": {
        "pilot_c4db33ee": {"selection_policy": load(next(PILOT.joinpath("requests").glob("highlights-plan-*.json"))).get("selection_policy"), "prompt_version": load(next(PILOT.joinpath("requests").glob("highlights-plan-*.json"))).get("prompt_version"), "source": rel(next(PILOT.joinpath("requests").glob("highlights-plan-*.json")))},
        "meaningful_arc_experiments": {"selection_policy": load(next(MEANINGFUL.joinpath("requests").glob("highlights-plan-*.json"))).get("selection_policy"), "source": rel(next(MEANINGFUL.joinpath("requests").glob("highlights-plan-*.json")))},
    },
}

# ---------------------------------------------- (b) setup == payoff checks
all_cands = []
for r in REQUESTS:
    if not r["kind"].startswith("selection"):
        continue
    for a in r["attempts"]:
        for c in a["validated_candidates"]:
            all_cands.append({"source": "validated", "window_id": r["window_id"], "run": r["run"], "request": r["request_id"], "attempt": a["attempt"], **c})
        for c in a["raw_candidates_in_failed_attempt"]:
            all_cands.append({"source": "raw_in_failed_attempt", "window_id": r["window_id"], "run": r["run"], "request": r["request_id"], "attempt": a["attempt"], **c})
uniq = {}
for c in all_cands:
    uniq.setdefault((c["window_id"], c["start"], c["setup"], c["payoff"], c["end"]), c)
curated = []
for wid in WINDOW_IDS:
    c = CLIP_BY_ID[SEL_W[wid]["clip_id"]]
    curated.append({"window_id": wid, "start": sid(c["start_segment_id"]), "setup": sid(c["setup_segment_id"]), "payoff": sid(c["payoff_segment_id"]), "end": sid(c["end_segment_id"]), "setup_equals_payoff": c["setup_segment_id"] == c["payoff_segment_id"], "start_equals_setup": c["start_segment_id"] == c["setup_segment_id"], "payoff_equals_end": c["payoff_segment_id"] == c["end_segment_id"]})
alt_rows = []
for alt in ALTERNATIVES:
    sq, pq = alt.get("setup_quote") or {}, alt.get("payoff_quote") or {}
    alt_rows.append({"window_id": alt.get("window_id") or alt.get("audit_id"), "setup": sid(sq.get("segment_id")), "payoff": sid(pq.get("segment_id")), "setup_equals_payoff": bool(sq.get("segment_id")) and sq.get("segment_id") == pq.get("segment_id")})
SETUP_PAYOFF = {
    "model_candidates_all_attempts": {
        "n": len(all_cands),
        "n_validated": sum(c["source"] == "validated" for c in all_cands),
        "n_raw_in_failed_attempts": sum(c["source"] == "raw_in_failed_attempt" for c in all_cands),
        "setup_equals_payoff": sum(c["setup_equals_payoff"] for c in all_cands),
        "start_equals_setup_and_payoff_equals_end": sum(c["start_equals_setup_and_payoff_equals_end"] for c in all_cands),
        "ids_outside_chunk": sum(c["ids_within_request_chunk"] is False for c in all_cands),
        "ordering_violations": sum(not c["ordered_s_le_a_le_p_le_e"] for c in all_cands),
        "evidence_rule_violations": sum(not c["evidence_rule_ok"] for c in all_cands),
        "word_cap_violations": sum(not c["word_caps_ok"] for c in all_cands),
    },
    "model_candidates_unique_tuples": {
        "n": len(uniq),
        "setup_equals_payoff": sum(c["setup_equals_payoff"] for c in uniq.values()),
        "start_equals_setup_and_payoff_equals_end": sum(c["start_equals_setup_and_payoff_equals_end"] for c in uniq.values()),
        "tuples": [{"window_id": k[0], "s": k[1], "a": k[2], "p": k[3], "e": k[4], "duration_s": v["duration_s"]} for k, v in sorted(uniq.items())],
    },
    "assistant_curated_delivered": {
        "n": len(curated),
        "setup_equals_payoff": sum(c["setup_equals_payoff"] for c in curated),
        "start_equals_setup_and_payoff_equals_end": sum(c["start_equals_setup"] and c["payoff_equals_end"] for c in curated),
        "start_equals_setup_only": sum(c["start_equals_setup"] and not c["payoff_equals_end"] for c in curated),
        "payoff_equals_end_only": sum(c["payoff_equals_end"] and not c["start_equals_setup"] for c in curated),
        "neither": sum(not c["start_equals_setup"] and not c["payoff_equals_end"] for c in curated),
        "rows": curated,
    },
    "assistant_alternative_windows_not_exported": {"n": len(alt_rows), "setup_equals_payoff": sum(r["setup_equals_payoff"] for r in alt_rows)},
    "source": "validated_response / raw_response candidates in requests/additional-stories/*/attempt-N.json; clips.json; outputs/validation/more-clips-story-audit.json alternatives[]",
}

# ---------------------------------------------- (c) provenance per element
edit_ctx = review.get("translation_edits", {}).get("context", {})
qa_by_seg = {c["segment_id"]: c for c in sub_qa["corrections"]}
proposal_ids = {c["segment_id"] for c in sub_review["corrections"]}
editorial_requests = {}
for d in (PROJECT / "requests").iterdir():
    if d.is_dir() and REQ_RE.fullmatch(d.name):
        files = sorted(d.glob("attempt-*.json"), key=lambda p: int(p.stem.split("-")[1]))
        rec = load(files[0])
        if rec["request_id"].startswith("editorial-"):
            last = load(files[-1])
            editorial_requests[rec["request_id"][len("editorial-"):]] = {"dir": rel(d), "attempts": len(files), "final_status": last["status"], "payload": json.loads(rec["request"]["messages"][-1]["content"]), "first_error_class": "creator_attribution_missing_in_title" if "creator attribution" in (rec.get("error") or "") else (None if rec["status"] == "completed" else "other")}

STORIES = []
for row in WINDOW_ROWS:
    wid = row["window_id"]
    w = SEL_W[wid]
    a = AUDIT_BY_ID[wid]
    cid = w["clip_id"]
    c = CLIP_BY_ID[cid]
    ed_auto = editorial_auto[cid]
    ed_final = review["editorial_edits"][cid]
    prev = ed_final.get("previous_reviews", [])
    man = MANIFEST_BY_CLIP[cid]
    eq = editorial_requests.get(cid)
    plan_hint = (eq or {}).get("payload", {}).get("unverified_story_plan", {})
    exp_dir = PROJECT / "exports_reviewed" / "context" / cid
    delivered_tr = {t["segment_id"]: t["text_en"] for t in load(exp_dir / "translations.edited.json")["translations"]}
    meta = load(exp_dir / "metadata.json")
    edits = edit_ctx.get(cid, {})
    n_corr = sum(1 for s_ in c["segment_ids"] if s_ in edits)
    delivered_ok = all(delivered_tr.get(s_) == (edits[s_] if s_ in edits else auto_translations[s_]["text_en"]) for s_ in c["segment_ids"])
    files_ok = all(
        man["files"][k]["sha256"] == meta["youtube_variants"][k]["output_sha256"][meta["youtube_variants"][k]["filename"]]
        for k in ("landscape", "shorts")
    )
    english_fields = {k: {"clip_equals_assistant_audit": c.get(k) == a.get(k)} for k in ("title_en", "essence_en", "completeness_note", "selection_reason", "category")}
    llm_valid = row["local_selector_selected"]
    auto_ev = ed_auto.get("evidence_segment_ids", [])
    final_ev = ed_final.get("evidence_segment_ids", [])
    first_ev = prev[0]["evidence_segment_ids"] if prev else None
    sum_point = summary["points"][WINDOW_IDS.index(wid)] if len(summary.get("points", [])) == len(WINDOW_IDS) else None
    if llm_valid:
        interval_class = "automatic_replaced_by_assistant"
        interval_note = "code-valid automatic arc %s-%s (%.2f s) discarded; assistant window interval delivered" % (llm_valid[0]["start"], llm_valid[0]["end"], llm_valid[0]["duration_s"])
    elif row["rejected_candidates"]:
        interval_class = "assistant_written (automatic candidates rejected by code)"
        interval_note = "automatic candidates %s rejected (< %.0f s); assistant window interval delivered" % (", ".join(f"{x['start']}-{x['end']} ({x['duration_s']} s)" for x in row["rejected_candidates"]), DUR_BOUNDS[0])
    else:
        interval_class = "assistant_written (no automatic candidate: all chunk requests timed out)"
        interval_note = "no automatic candidate; assistant window interval delivered"
    STORIES.append({
        "window_id": wid,
        "clip_id": cid,
        "elements": {
            "window_bounds": {"class": "assistant_written_from_start", "note": "assistant-marked window, fixed before the local model ran", "source": "more-clips-story-audit.json candidates[window_id].start_s/end_s; additional_story_selection.json windows[].source_start_s/source_end_s"},
            "interval_start_end": {"class": interval_class, "note": interval_note, "delivered": [c["start_s"], c["end_s"]], "equals_window": row["window_equals_delivered_interval"], "source": "clips.json; highlights plan file for the window; generate_more_creator.py fallback branch"},
            "setup_payoff": {"class": "automatic_replaced_by_assistant" if llm_valid else ("assistant_written (automatic candidates rejected by code)" if row["rejected_candidates"] else "assistant_written (no automatic candidate)"), "delivered": [sid(c["setup_segment_id"]), sid(c["payoff_segment_id"])], "automatic_valid": [llm_valid[0]["setup"], llm_valid[0]["payoff"]] if llm_valid else None, "automatic_rejected": [[x["setup"], x["payoff"]] for x in row["rejected_candidates"]], "equals_audit_quotes": [c["setup_segment_id"], c["payoff_segment_id"]] == [a["setup_quote"]["segment_id"], a["payoff_quote"]["segment_id"]], "source": "clips.json setup/payoff_segment_id; more-clips-story-audit.json setup_quote/payoff_quote.segment_id"},
            "clip_evidence_ids": {"class": "assistant_written_from_start", "delivered": sids(c["evidence_segment_ids"]), "source": "clips.json evidence_segment_ids (= assistant anchors in generate_more_creator.py)"},
            "window_scope_evidence_ids": {"class": "assistant_written_from_start", "n": len(w["assistant_scope_evidence_ids"]), "source": "additional_story_selection.json windows[].assistant_scope_evidence_ids"},
            "english_story_text": {"class": "assistant_written_from_start" + ("; selection_reason later corrected by assistant" if not english_fields["selection_reason"]["clip_equals_assistant_audit"] else ""), "fields_equal_to_assistant_audit": {k: v["clip_equals_assistant_audit"] for k, v in english_fields.items()}, "automatic_english_text_discarded": bool(llm_valid) or bool(row["rejected_candidates"]), "curation_review_note_present": "curation_review_note" in w, "source": "clips.json vs more-clips-story-audit.json title_en/essence_en/completeness_note/selection_reason/category; prepare_more_creator_posting.py; more-clips-selection-qa.json required_english_text_correction"},
            "rubric_score": {"class": "assistant_set (unscored, 0)", "value": c.get("rubric_score"), "source": "clips.json rubric_score; generate_more_creator.py rubric_score=0"},
            "indonesian_posting_text": {
                "class": "automatic_replaced_by_assistant",
                "automatic_draft_exists": all(ed_auto.get(k) for k in ("title_id", "caption_id", "essence_id")),
                "automatic_draft_attempts": (eq or {}).get("attempts"),
                "automatic_draft_conditioned_on_assistant_plan": bool(plan_hint) and plan_hint.get("essence_en") == c.get("essence_en") and plan_hint.get("setup_segment_id") == c.get("setup_segment_id") and plan_hint.get("payoff_segment_id") == c.get("payoff_segment_id"),
                "automatic_draft_segments_equal_clip": [x["segment_id"] for x in (eq or {}).get("payload", {}).get("segments", [])] == c["segment_ids"],
                "delivered_equals_assistant_review": man["title"] == ed_final["title_id"] and man["caption"] == ed_final["caption_id"] and man["essence"] == ed_final["essence_id"],
                "assistant_review_equals_audit_text": all(ed_final[k] == a[k] for k in ("title_id", "caption_id", "essence_id")),
                "assistant_review_equals_posting_draft": all(ed_final[k] == w["posting_draft"][k] for k in ("title_id", "caption_id", "essence_id")),
                "delivered_fields_equal_automatic": sum(man[m] == ed_auto[k] for m, k in (("title", "title_id"), ("caption", "caption_id"), ("essence", "essence_id"))),
                "text_unchanged_between_first_and_final_assistant_review": bool(prev) and all(prev[0][k] == ed_final[k] for k in ("title_id", "caption_id", "essence_id")),
                "review_origin": ed_final.get("review_origin"),
                "source": "editorial.json (automatic); review.json editorial_edits[clip] (+previous_reviews); outputs/deliveries/creator-youtube-2026-10-02/manifest.json stories[]; more-clips-story-audit.json title_id/caption_id/essence_id; editorial request payload unverified_story_plan",
            },
            "editorial_evidence_ids": {
                "class": "automatic_replaced_by_assistant",
                "automatic": sids(auto_ev),
                "assistant_first_review": sids(first_ev) if first_ev else None,
                "assistant_final": sids(final_ev),
                "final_equals_posting_evidence_file": final_ev == posting_evidence[wid]["evidence_segment_ids"],
                "overlap_automatic_final": len(set(auto_ev) & set(final_ev)),
                "automatic_list_kept_verbatim": auto_ev == final_ev,
                "source": "editorial.json evidence_segment_ids; review.json editorial_edits[clip].previous_reviews[0] and evidence_segment_ids; more-clips-posting-evidence.json",
            },
            "summary_point": {
                "class": "assistant_written (automatic summary request timed out)",
                "point_text_equals_clip_essence_en": None if sum_point is None else sum_point["text_en"] == c["essence_en"],
                "point_evidence_equals_clip_evidence": None if sum_point is None else sum_point["evidence_segment_ids"] == c["evidence_segment_ids"],
                "source": "summary.json points[]; summary_provenance.json origin; prepare_more_creator_posting.py",
            },
            "english_subtitles": {
                "class": "mixed: automatic kept / automatic replaced by assistant",
                "targets": len(c["segment_ids"]),
                "automatic_kept": len(c["segment_ids"]) - n_corr,
                "assistant_corrected": n_corr,
                "corrections_with_pretranslation_proposal": sum(1 for s_ in c["segment_ids"] if s_ in edits and s_ in proposal_ids),
                "delivered_text_matches_review_plus_automatic": delivered_ok,
                "delivered_video_hashes_match_reviewed_export": files_ok,
                "source": "translations/context.json; review.json translation_edits.context[clip]; exports_reviewed/context/<clip>/translations.edited.json; more-clips-subtitle-review.json; manifest.json files[].sha256 vs metadata.json youtube_variants",
            },
            "japanese_asr": {"class": "automatic_kept", "segments": len(c["segment_ids"]), "transcript_edits": len(review.get("transcript", {})), "source": "review.json transcript (empty)"},
            "frame_check": {"class": "assistant_performed", "frames": sum(v["frame_count"] for v in visual_review["clips"][cid]["variants"].values()), "source": "outputs/validation/more-creator-visual-agent/visual-review.json clips[clip]"},
        },
    })

ELEMENT_COUNTS = {
    "interval_start_end": dict(collections.Counter(s["elements"]["interval_start_end"]["class"] for s in STORIES)),
    "setup_payoff": dict(collections.Counter(s["elements"]["setup_payoff"]["class"] for s in STORIES)),
    "clip_evidence_ids": dict(collections.Counter(s["elements"]["clip_evidence_ids"]["class"] for s in STORIES)),
    "english_story_text": dict(collections.Counter(s["elements"]["english_story_text"]["class"] for s in STORIES)),
    "indonesian_posting_text_stories": dict(collections.Counter(s["elements"]["indonesian_posting_text"]["class"] for s in STORIES)),
    "indonesian_posting_fields_total": 3 * len(STORIES),
    "indonesian_posting_fields_delivered_equal_automatic": sum(s["elements"]["indonesian_posting_text"]["delivered_fields_equal_automatic"] for s in STORIES),
    "indonesian_posting_fields_delivered_equal_assistant": 3 * sum(s["elements"]["indonesian_posting_text"]["delivered_equals_assistant_review"] for s in STORIES),
    "editorial_evidence_lists_replaced": sum(not s["elements"]["editorial_evidence_ids"]["automatic_list_kept_verbatim"] for s in STORIES),
    "editorial_evidence_ids_overlapping_automatic": sum(s["elements"]["editorial_evidence_ids"]["overlap_automatic_final"] for s in STORIES),
    "editorial_evidence_ids_final_total": sum(len(s["elements"]["editorial_evidence_ids"]["assistant_final"]) for s in STORIES),
    "summary": {"automatic_requests": 1, "automatic_outcome": summary_req["final_error_class"], "delivered_origin": summary_prov.get("origin"), "points": len(summary.get("points", [])), "points_equal_assistant_essence": sum(bool(s["elements"]["summary_point"]["point_text_equals_clip_essence_en"]) for s in STORIES)},
    "english_subtitles": {"targets": sum(s["elements"]["english_subtitles"]["targets"] for s in STORIES), "automatic_kept": sum(s["elements"]["english_subtitles"]["automatic_kept"] for s in STORIES), "assistant_corrected": sum(s["elements"]["english_subtitles"]["assistant_corrected"] for s in STORIES), "cross_check_more_clips_subtitle_actual_qa": {"material_correction_count": sub_qa.get("material_correction_count"), "retained_automatic_count": sub_qa.get("retained_automatic_count"), "existing_proposal_count": sub_qa.get("existing_proposal_count"), "existing_proposals_applied_count": sub_qa.get("existing_proposals_applied_count"), "additional_material_correction_count": sub_qa.get("additional_material_correction_count")}},
    "japanese_asr_segments_kept": sum(s["elements"]["japanese_asr"]["segments"] for s in STORIES),
    "frames_checked_by_assistant": sum(s["elements"]["frame_check"]["frames"] for s in STORIES),
    "automatic_evidence_id_lists_kept_in_delivery": sum(s["elements"]["editorial_evidence_ids"]["automatic_list_kept_verbatim"] for s in STORIES),
}

# selected example values (paraphrased text is hand-written; numbers are computed)
w03 = next(r for r in WINDOW_ROWS if r["window_id"] == "assistant-story-03")
w08 = next(r for r in WINDOW_ROWS if r["window_id"] == "assistant-story-08")
w10s = next(s for s in STORIES if s["window_id"] == "assistant-story-10")
w02s = next(s for s in STORIES if s["window_id"] == "assistant-story-02")
w04s = next(s for s in STORIES if s["window_id"] == "assistant-story-04")
ex_corr, ex_keep = "video_e5d8005471cdccc8_850a0554:s0000388", "video_e5d8005471cdccc8_850a0554:s0000221"
EXAMPLES = [
    {"transition": "automatic code-valid arc -> replaced by assistant interval", "window_id": w04["window_id"],
     "example": "The local model returned one arc %s-%s (%.2f s) about the streamer's first visit to a music group's concert, ending at her surprise. Code accepted it, but it lacked the assistant-marked opening and closing segments %s. The assistant's window %s-%s (%.2f s) was delivered instead: it starts at the streamer's topic opener and ends at her conclusion that the show had no spoken stage talk at all." % (
         w04["local_selector_selected"][0]["start"], w04["local_selector_selected"][0]["end"], w04["local_selector_selected"][0]["duration_s"], ", ".join(w04["local_selector_selected"][0]["assistant_evidence_missing"]), w04s["elements"]["setup_payoff"]["delivered"][0], w04s["elements"]["setup_payoff"]["delivered"][1], w04["duration_s"]),
     "source": "highlights-plan-9dbaa99acd70dad9.json selected_clips; clips.json clip-392e42bdf024f65d"},
    {"transition": "automatic candidate rejected by duration rule -> repair repeated it -> assistant interval", "window_id": w03["window_id"],
     "example": "The model proposed %s-%s (%.2f s), about the streamer searching for a song and getting many similar-sounding results. Code rejected it as shorter than 30 s; the single repair request returned the identical interval in all %d attempts. The assistant interval %s-%s (%.2f s) begins %d segments earlier, where the streamer first names the song she wants." % (
         w03["rejected_candidates"][0]["start"], w03["rejected_candidates"][0]["end"], w03["rejected_candidates"][0]["duration_s"],
         next(x for x in fc_rows if x["window_id"] == "assistant-story-03")["attempts_reported"],
         sid(CLIP_BY_ID[SEL_W["assistant-story-03"]["clip_id"]]["start_segment_id"]), sid(CLIP_BY_ID[SEL_W["assistant-story-03"]["clip_id"]]["end_segment_id"]), w03["duration_s"],
         POS[SEL_W["assistant-story-03"]["llm_candidates"][0]["start_segment_id"]] - POS[CLIP_BY_ID[SEL_W["assistant-story-03"]["clip_id"]]["start_segment_id"]] if SEL_W["assistant-story-03"]["llm_candidates"] else int(w03["rejected_candidates"][0]["start"][1:]) - int(sid(CLIP_BY_ID[SEL_W["assistant-story-03"]["clip_id"]]["start_segment_id"])[1:])),
     "source": "highlights-plan-4e61a34d14dbdfd9.json; requests/additional-stories/6ba2ecc40bec83bf-1790912449866948300-5/attempt-1..3.json; clips.json clip-dba963507d5396cc"},
    {"transition": "automatic request timed out -> no candidate -> interval, setup and payoff written by assistant", "window_id": w08["window_id"],
     "example": "The window's only chunk request (%d segments) timed out after %.2f s and produced nothing. The delivered interval %s-%s (%.2f s), setup %s and payoff %s come from the assistant's audit: the streamer realizes that the writer of the song she just sang also wrote one of her own songs." % (
         w08["chunk_sizes"][0], w08["final_run"]["timeout_latencies_s"][0], w08["chunk_ranges"][0][0], w08["chunk_ranges"][0][1], w08["duration_s"],
         sid(CLIP_BY_ID[SEL_W["assistant-story-08"]["clip_id"]]["setup_segment_id"]), sid(CLIP_BY_ID[SEL_W["assistant-story-08"]["clip_id"]]["payoff_segment_id"])),
     "source": "requests/additional-stories/73ed8e1d459501b5-1790913195518365200-6/attempt-1.json; clips.json clip-6cd35422cf2b54e6"},
    {"transition": "automatic summary timed out -> summary written by assistant", "window_id": "all eight",
     "example": "The summary stage sent 1 of %d planned chunk requests (%d segments) and it timed out after %.2f s; the stage stopped. summary.json was then built by the assistant's script from its own eight English essence sentences, each with the two anchor IDs (e.g. point 1: the streamer wonders whether a mermaid has legs and laughs at the mismatch, evidence s0000150, s0000161)." % (len(summary_plan["chunks"]), summary_req["n_segments"], summary_req["attempts"][0]["latency_s"]),
     "source": "summary-plan-a413998aed6f0018.json; baa56485102088a5-1790913632878513000-13/attempt-1.json; summary_provenance.json; prepare_more_creator_posting.py"},
    {"transition": "automatic Indonesian posting draft -> replaced by assistant text", "window_id": "assistant-story-02",
     "example": "The local model's draft title (Indonesian) asked a question whose wording the dialogue does not support, and its caption pasted raw Japanese ASR and segment numbers. The delivered title, caption and story core are the assistant's own Indonesian text from its pre-selection audit.",
     "source": "editorial.json (clip-20fea4ac5fc44118); more-clips-editorial-qa.json records[0].findings; review.json editorial_edits; manifest.json"},
    {"transition": "automatic editorial evidence IDs -> assistant draft -> assistant correction", "window_id": "assistant-story-02",
     "example": "Evidence for the posting text: automatic %s -> first assistant review %s (first three window-scope IDs) -> final assistant claim-bearing list %s." % (w02s["elements"]["editorial_evidence_ids"]["automatic"], w02s["elements"]["editorial_evidence_ids"]["assistant_first_review"], w02s["elements"]["editorial_evidence_ids"]["assistant_final"]),
     "source": "editorial.json; review.json editorial_edits[clip-20fea4ac5fc44118].previous_reviews[0]; more-clips-posting-evidence.json"},
    {"transition": "automatic English subtitle -> corrected by assistant", "window_id": "assistant-story-04",
     "example": "%s: the automatic M1 line framed a past first concert visit as being at the venue now; the assistant changed it to a past-tense statement that she went for the first time (apply=%s)." % (sid(ex_corr), qa_by_seg[ex_corr]["apply"]),
     "source": "more-clips-subtitle-actual-qa.json corrections[%s]; review.json translation_edits.context" % sid(ex_corr)},
    {"transition": "automatic English subtitle -> kept", "window_id": "assistant-story-03",
     "example": "%s: the automatic line about the search taking a long time was judged awkward but faithful and kept unchanged (apply=%s, decision=%s)." % (sid(ex_keep), qa_by_seg[ex_keep]["apply"], qa_by_seg[ex_keep]["decision"]),
     "source": "more-clips-subtitle-actual-qa.json corrections[%s]" % sid(ex_keep)},
    {"transition": "assistant English story text -> corrected by assistant", "window_id": "assistant-story-10",
     "example": "The assistant's selection reason originally called the technical problem 'visible'; it later removed that word because the curation used transcript evidence only (fields equal to audit: %s)." % w10s["elements"]["english_story_text"]["fields_equal_to_assistant_audit"],
     "source": "prepare_more_creator_posting.py (4900 < start_s < 5020 branch); additional_story_selection.json windows[assistant-story-10].curation_review_note; more-clips-selection-qa.json required_english_text_correction"},
]

# ---------------------------------------------- (d) assistant data & decisions
ASSISTANT = {
    "data_accessed": [
        {"item": "full Japanese ASR transcript with timestamps and ASR confidence values", "evidence": "more-clips-story-audit.json: full_source_raw_asr_audited=%s, completed_chunk_indices=%s, normalized_segment_count=%s, audit_scope='%s'; per-window evidence/source_segments carry text_ja, start_s/end_s, avg_logprob, no_speech_prob; tail_notes describe the final ASR chunk" % (audit.get("full_source_raw_asr_audited"), audit.get("completed_chunk_indices"), audit.get("normalized_segment_count"), audit.get("audit_scope"))},
        {"item": "all 160 Japanese segments of the eight windows during translation review", "evidence": "more-clips-subtitle-review.json review_scope='%s'; prepare_subtitle_review.py reads transcript.json" % sub_review.get("review_scope")},
        {"item": "the source file name/path (contains the stream title and the streamer's name) and the pilot story", "evidence": "outputs/validation/more-clips-story-plan.md 'Source:' line and 'Existing pilot evidence' section"},
        {"item": "local-model selection plans, failures and candidates", "evidence": "prepare_more_creator_posting.py copies requests/additional-stories/highlights-plan-*.json into additional_story_selection.json llm_plans/failed_chunks"},
        {"item": "the eight automatic Indonesian editorial drafts", "evidence": "more-clips-editorial-qa.json records[].automatic_draft and findings (review_origin=%s)" % editorial_qa["records"][0].get("review_origin")},
        {"item": "all 160 automatic English M1 translations (with raw cache paths/hashes)", "evidence": "more-clips-subtitle-actual-qa.json corrections[].automatic_en, raw_cache_path, raw_cache_sha256; _review_story_translations.py reads translation_cache/*/result.json"},
        {"item": "32 sampled frames of the rendered (subtitled) exports", "evidence": "more-creator-visual-agent/visual-review.json review_origin=%s, reviewed_frame_count=%s; frames.json image paths; record_review.py stores the observations" % (visual_review.get("review_origin"), visual_review.get("reviewed_frame_count"))},
        {"item": "no audio listening and no external fact checking recorded", "evidence": "more-clips-subtitle-review.json audiovisual_review_performed=%s, external_fact_verification_performed=%s; more-clips-subtitle-actual-qa.json measurement_policy" % (sub_review.get("audiovisual_review_performed"), sub_review.get("external_fact_verification_performed"))},
    ],
    "decisions": [
        {"decision": "marked candidate conversation windows (11 proposed: 8 selected, %d alternatives not exported) and their exact bounds" % len(ALTERNATIVES), "evidence": "more-clips-story-audit.json candidate_review_origin=%s, candidates[].selected/priority, alternatives[].status; generate_more_creator.py takes the top 8 by priority" % audit.get("candidate_review_origin")},
        {"decision": "chose setup, payoff and evidence segments per window (2-9 IDs)", "evidence": "more-clips-story-audit.json setup_quote/payoff_quote/evidence_quotes -> additional_story_selection.json assistant_scope_evidence_ids"},
        {"decision": "set the acceptance rule for the local model (arc must contain all assistant evidence; at most 1 clip per window) and the curation fallback", "evidence": "generate_more_creator.py ('complete = [c for c in actual if set(evidence) <= set(c.segment_ids)]', top_k = 1, fallback HighlightCandidate from the window)"},
        {"decision": "delivered interval, setup/payoff, English title/essence/completeness/selection reason/category, rubric 0", "evidence": "generate_more_creator.py fallback branch; clips.json selection_mode=assistant_curated_from_asr"},
        {"decision": "Indonesian posting title/caption/story core", "evidence": "more-clips-story-audit.json title_id/caption_id/essence_id; save_editorial_review(..., review_origin='assistant_review') in prepare_more_creator_posting.py and apply_more_creator_review.py"},
        {"decision": "posting evidence IDs (first window-scope IDs, then a claim-bearing map)", "evidence": "review.json editorial_edits[].previous_reviews; more-clips-posting-evidence.json"},
        {"decision": "summary fallback text after the automatic time-out", "evidence": "prepare_more_creator_posting.py (Summary built from clip essence_en); summary_provenance.json origin=%s" % summary_prov.get("origin")},
        {"decision": "translation review: %d proposals before seeing model output, then %d corrections applied and %d automatic lines kept" % (sub_review.get("proposed_correction_count"), sub_qa.get("material_correction_count"), sub_qa.get("retained_automatic_count")), "evidence": "more-clips-subtitle-review.json; more-clips-subtitle-actual-qa.json; apply_more_creator_review.py; review.json translation_review_provenance.context.origin"},
        {"decision": "visual pass/fail of 32 sampled frames", "evidence": "more-creator-visual-agent/visual-review.json status=%s" % visual_review.get("status")},
        {"decision": "packaging and delivery naming of 9 stories / 18 files (8 new stories)", "evidence": "package_creator_youtube.py; deliveries manifest.json clip_count=%s, video_file_count=%s, new_story_count=%s" % (manifest.get("clip_count"), manifest.get("video_file_count"), manifest.get("new_story_count"))},
    ],
    "decisions_actor_not_recorded": [
        {"decision": "model fallback 8B -> 4B and CPU placement for editorial/translation", "evidence": "model_fallback.json (no actor field)"},
        {"decision": "terminating the stalled selection worker; 60 s time-out and 0 retries for the remaining windows", "evidence": "application_recovery.json (no actor field)"},
    ],
}


def docstring_first_line(path: Path):
    m = re.match(r'\s*"""(.*?)(?:\n|""")', path.read_text(encoding="utf-8"), re.S)
    line = m.group(1).strip() if m else None
    return ascii_or_class(line, None)


ASSISTANT_ARTIFACTS = [
    ("more-clips-story-audit.json", "windows, priorities, anchors, English and Indonesian story text (assistant_source_review)"),
    ("more-clips-story-audit.md", "human-readable version of the audit"),
    ("more-clips-story-plan.md", "planning note on the source, pilot story and selection guidance"),
    ("more-clips-posting-evidence.json", "claim-bearing evidence IDs for posting text"),
    ("more-clips-subtitle-review.json", "63 pre-translation risk proposals"),
    ("more-clips-subtitle-actual-qa.json", "160 keep/correct decisions on the automatic M1 output"),
    ("more-clips-editorial-qa.json", "review of the eight automatic Indonesian drafts"),
    ("more-clips-selection-qa.json", "window/interval QA and the selection-reason correction"),
    ("more-clips-review-applied.json", "record of the 70 applied subtitle corrections"),
    ("more-clips-review-application-qa.json", "QA of the applied review"),
    ("more-creator-visual-agent/visual-review.json", "32-frame visual inspection"),
    ("generate_more_creator.py", "window-scoped selection with curation fallback"),
    ("prepare_more_creator_posting.py", "plans aggregation, summary fallback, editorial review overlay, translation run"),
    ("prepare_subtitle_review.py", "writes the pre-translation proposals"),
    ("_review_story_translations.py", "compares proposals with the automatic output"),
    ("apply_more_creator_review.py", "applies 70 subtitle corrections and final posting evidence"),
    ("qa_more_creator_exports.py", "media integrity QA, extracts a second set of 32 frames"),
    ("more-creator-visual-agent/extract_ready.py", "extracts the inspected frames"),
    ("more-creator-visual-agent/record_review.py", "records the frame observations"),
    ("package_creator_youtube.py", "packages the delivery"),
]
ASSISTANT["artifacts_produced"] = [
    {"path": rel(VALID / p), "exists": (VALID / p).is_file(), "mtime_utc": mtime_utc(VALID / p) if (VALID / p).is_file() else None, "role": role,
     "docstring_first_line": docstring_first_line(VALID / p) if p.endswith(".py") and (VALID / p).is_file() else None}
    for p, role in ASSISTANT_ARTIFACTS
]
ASSISTANT["attribution_note"] = "Attribution of these files to the cloud assistant follows the task brief and the files' own review_origin fields (assistant_source_review, assistant_text_review, assistant_review, assistant_manual_image_inspection) and docstrings; no file records a human author."

# ---------------------------------------------------------------- timeline
TIMELINE = [
    {"utc": next(r["timestamp_utc"] for r in runtime if r["stage"] == "asr"), "event": "ASR stage finished (record timestamp = stage end)", "source": "runtime.jsonl stage asr"},
    {"utc": mtime_utc(VALID / "more-clips-story-audit.json"), "event": "assistant story audit file last modified (windows, anchors, English and Indonesian texts); its content hash equals the scope_audit_hash recorded at selection time: %s" % (stable_hash(audit) == sel["scope_audit_hash"]), "source": "file mtime; additional_story_selection.json scope_audit_hash"},
    {"utc": PROBES[0]["created_utc"], "event": "worker 1 capability probe; selection of windows 02, 03, 04 follows", "source": PROBES[0]["dir"]},
    {"utc": int_reqs[0]["created_utc"] if int_reqs else None, "event": "worker 1 starts window 06 (attempt 1 fails validation, attempt 2 times out at 300 s, attempt 3 interrupted)", "source": int_reqs[0]["dir"] if int_reqs else None},
    {"utc": mtime_utc(PROJECT / "application_recovery.json"), "event": "application_recovery.json written (worker terminated; 60 s / 0 retries)", "source": "file mtime"},
    {"utc": PROBES[1]["created_utc"] if len(PROBES) > 1 else None, "event": "worker 2 capability probe; windows 06, 08, 09, 10, 11", "source": PROBES[1]["dir"] if len(PROBES) > 1 else None},
    {"utc": summary_req["created_utc"], "event": "automatic summary request (times out after 60 s)", "source": summary_req["dir"]},
    {"utc": sub_review.get("created_at_utc"), "event": "assistant translation-risk proposals written before automatic translations existed", "source": "more-clips-subtitle-review.json created_at_utc"},
    {"utc": next(r["timestamp_utc"] for r in runtime if r["stage"] == "editorial"), "event": "automatic editorial stage finished", "source": "runtime.jsonl stage editorial"},
    {"utc": next(r["timestamp_utc"] for r in runtime if r["stage"] == "translation_context"), "event": "automatic M1 translation stage finished", "source": "runtime.jsonl stage translation_context"},
    {"utc": review.get("translation_review_provenance", {}).get("context", {}).get("reviewed_at_utc"), "event": "assistant translation and posting review applied", "source": "review.json translation_review_provenance.context.reviewed_at_utc"},
    {"utc": visual_review.get("finalized_at_utc"), "event": "assistant visual frame check finalized", "source": "visual-review.json finalized_at_utc"},
]

# ---------------------------------------------------------- consistency checks
CHECKS = {
    "transcript_hash_matches_selection_record": stable_hash(transcript) == sel["source_transcript_hash"],
    "audit_hash_matches_selection_record": stable_hash(audit) == sel["scope_audit_hash"],
    "audit_file_sha256_matches_subtitle_review_record": sha256_file(VALID / "more-clips-story-audit.json") == sub_review.get("source_story_audit_sha256"),
    "llm_plans_in_selection_record_equal_plan_files": LLM_PLANS_MATCH_FILES,
    "all_windows_equal_delivered_intervals": all(r["window_equals_delivered_interval"] for r in WINDOW_ROWS),
    "audit_bounds_equal_windows": all(r["audit_bounds_equal_window"] for r in WINDOW_ROWS),
    "runtime_counters_match_attempt_records": all(r["runtime_fields_match_attempt_records"] for r in WINDOW_ROWS),
    "every_attempt_matched_to_server_log": all(a["server_log_match"] is not None for r in REQUESTS for a in r["attempts"]),
    "selection_attempt_files": sum(len(r["attempts"]) for r in REQUESTS),
    "selection_request_dirs": len(REQUESTS),
    "summary_runtime_record_has_negative_counters": bool(RUNTIME_SUMMARY and (RUNTIME_SUMMARY.get("llm_metrics", {}).get("requests_total", 0) < 0)),
    "selection_qa_windows_pass": all(x.get("contains_all_audited_evidence") and x.get("duration_valid") for x in selection_qa["windows"]),
    "translation_review_counts_match": ELEMENT_COUNTS["english_subtitles"]["assistant_corrected"] == sub_qa.get("material_correction_count") == review_applied.get("correction_count"),
}

alt_hits = []
for alt in ALTERNATIVES:
    for r in REQUESTS:
        for s_ in r["_seg_full"]:
            if alt["start_s"] - 0.06 <= SEGS[POS[s_]]["start_s"] <= alt["end_s"] + 0.06:
                alt_hits.append((alt.get("audit_id"), r["request_id"]))
CHECKS["alternative_windows_never_sent_to_model"] = not any(h for h in alt_hits if not h[1].startswith("summary"))
CHECKS["identical_fallback_reason_and_origin_in_all_windows"] = len({(w["selection_origin"], w["fallback_reason"]) for w in sel["windows"]}) == 1
CHECKS["cancelled_server_tasks_worker1_worker2_summary"] = [sum(1 for c in CANCELLED_TASKS if c["llama_server_load_index"] == i) for i in (1, 2, 3)]

for r in REQUESTS:
    r.pop("_seg_full", None)

fr, ir_ = TOTALS["final_run"], TOTALS["interrupted_run"]
tp = SELECTOR["throughput_by_worker"]
stall = next((c for c in CANCELLED_TASKS if c["llama_server_load_index"] == 1), None)
w2_cancels = [c for c in CANCELLED_TASKS if c["llama_server_load_index"] == 2]
FUNNEL = [
    {"stage": "windows marked by the cloud assistant", "value": TOTALS["windows"], "note": f"+{TOTALS['alternative_windows_suggested_not_exported']} alternative windows suggested but never sent to the model", "source": "more-clips-story-audit.json candidates[] (selected) and alternatives[]"},
    {"stage": "segments / audio in windows", "value": f"{TOTALS['segments_in_windows']} segments / {TOTALS['audio_in_windows_s']} s", "source": "clips.json segment_ids, start_s/end_s"},
    {"stage": "chunks", "value": TOTALS["chunks"], "source": "plan files chunks[]"},
    {"stage": "selection requests (final runs)", "value": f"{fr['requests']} ({fr['requests_initial']} initial + {fr['requests_repair']} repair)", "note": f"+{ir_['requests']} request in the interrupted first run of W06; +{len(PROBES)} capability probes; +1 summary request", "source": "requests/additional-stories/<hash>-<ns>-<seq>/ directories"},
    {"stage": "attempts (HTTP calls)", "value": fr["attempts"], "note": f"+{ir_['attempts']} in the interrupted run; 30 attempt files in total incl. probes and summary", "source": "attempt-N.json files"},
    {"stage": "retries", "value": fr["retries"], "note": f"+{ir_['retries']} in the interrupted run (all retries in worker 1)", "source": "attempts minus requests"},
    {"stage": "time-outs (attempt level)", "value": fr["timeouts_attempt_level"], "note": f"+{ir_['timeouts_attempt_level']} at 300 s in the interrupted run; +1 summary time-out", "source": "attempt error 'ReadTimeout'"},
    {"stage": "schema/validation failures (attempt level)", "value": sum(TOTALS["validation_failures_attempt_level_final_run"].values()), "note": f"{TOTALS['validation_failures_attempt_level_final_run']}; +{sum(TOTALS['validation_failures_attempt_level_interrupted_run'].values())} in the interrupted run {TOTALS['validation_failures_attempt_level_interrupted_run']}", "source": "attempt error strings"},
    {"stage": "failed requests", "value": fr["failed_requests"], "note": f"{TOTALS['failed_requests_by_final_error_final_run']}; +1 interrupted", "source": "additional_story_selection.json failed_chunks[] = last attempt failed"},
    {"stage": "candidates returned in validated responses", "value": fr["validated_candidates_initial"], "note": f"+{fr['raw_candidates_in_failed_attempts']} candidates inside failed repair attempts (all < 30 s); +{ir_['raw_candidates_in_failed_attempts']} inside the failed interrupted-run attempt", "source": "validated_response / raw_response"},
    {"stage": "candidates rejected by code", "value": sum(TOTALS["rejected_candidates_by_reason"].values()), "note": f"{TOTALS['rejected_candidates_by_reason']}", "source": "plan rejected_candidates[]"},
    {"stage": "repair requests", "value": TOTALS["repair_requests"], "source": "plan repair_attempts[]"},
    {"stage": "structurally valid arcs", "value": TOTALS["structurally_valid_arcs"], "source": "plan candidates_before_selection[] (passed build_clip and dialogue gate)"},
    {"stage": "valid arcs containing all assistant evidence (accepted)", "value": TOTALS["valid_arcs_covering_all_assistant_evidence"], "source": "generate_more_creator.py acceptance rule applied to selected_clips[]"},
    {"stage": "delivered automatically", "value": TOTALS["delivered_automatic"], "source": "additional_story_selection.json windows[].selection_origin"},
    {"stage": "delivered assistant-curated", "value": f"{TOTALS['delivered_assistant_curated']} stories / {TOTALS['delivered_video_files']} video files", "source": "manifest.json stories[].files (landscape + shorts)"},
]


UNKNOWNS = [
    "Worker-1 time-out (300 s) and retries (2) are inferred, not read from a stored configuration: llm_model.json and requests/additional-stories/preflight.json were overwritten by worker 2 and the summary stage. Evidence used: one ReadTimeout attempt at 300.008 s, Ollama log '500, 5m0s', three attempts on every failed worker-1 request, configs/laptop.yaml.",
    "Exact code at run time cannot be verified: src/ has no commit history. When this analysis started, src/vtubeclip/highlights.py had mtime 2026-10-02T03:50:59Z (observed with stat in this session), i.e. after worker 2 started (%s); during this analysis a concurrent process modified highlights.py, pipeline.py and export.py again (current highlights.py mtime %s). The selection logic described here was read from the pre-revision file; this script does not import src/. Run-time prompts are verified from the attempt records and the plans' repair_prompt_hash, and plan files label the policy complete_arc_v5." % (PROBES[1]["created_utc"] if len(PROBES) > 1 else None, mtime_utc(ROOT / "src" / "vtubeclip" / "highlights.py")),
    "The helper script outputs/validation/generate_more_creator.py was last modified %s, %s s before worker 2's capability probe, so the version that ran in worker 1 is not preserved. All eight windows carry the same selection_origin and fallback_reason (%s), which is consistent with the same acceptance and fallback logic in both workers but does not prove it." % (
        mtime_utc(VALID / "generate_more_creator.py"), rnd(PROBES[1]["created_ns"] / 1e9 - (VALID / "generate_more_creator.py").stat().st_mtime, 1) if len(PROBES) > 1 else None, CHECKS["identical_fallback_reason_and_origin_in_all_windows"]),
    "Who decided the 8B->4B fallback, the CPU placement for editorial and translation, and the worker termination with 60 s/0 retries is not recorded (model_fallback.json and application_recovery.json have no actor field).",
    "What was transmitted to the cloud assistant's service is not logged locally. Access is inferred from artifacts the assistant wrote (audit with Japanese segment text and confidences, proposals, QA files) and from what its helper scripts read.",
    "Whether the assistant looked at the second set of 32 frames extracted by qa_more_creator_exports.py (outputs/validation/more-creator-media) is not recorded; the documented inspection (visual-review.json) covers the 32 frames in more-creator-visual-agent.",
    "The client-side latency of the interrupted attempt was not recorded (latency_s null); the ~59.4 s used here is the server-side duration from ollama-more-clips.stdout.log.",
    "No record shows a human reviewing or approving the assistant's window marking, curation, posting text or translation corrections; all review origins are assistant_* labels.",
    "Which other processes reduced free GPU memory and RAM during worker 2 is not recorded beyond model_fallback.json ('Unrelated Python GPU workloads occupy most device memory') and the Ollama memory lines.",
]


result = {
    "meta": {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "script": rel(Path(__file__)),
        "project": rel(PROJECT),
        "deidentification": "No transcript text, titles, captions or names are copied; examples are paraphrased. Some cited file paths embed the streamer's name in lower case.",
        "units": {"window": "assistant-marked conversation window", "chunk": "contiguous segment block sent in one selection request (3-segment overlap)", "request": "distinct request_id directory (initial chunk, repair, probe, summary)", "attempt": "one HTTP call (attempt-N.json)", "candidate": "one arc object returned by the model", "structurally_valid_arc": "candidate that passed build_clip (Eq. 1 incl. duration) and the dialogue gate"},
    },
    "funnel_at_a_glance": FUNNEL,
    "selector": SELECTOR,
    "windows": WINDOW_ROWS,
    "totals": TOTALS,
    "paper_reconciliation": RECON,
    "requests": REQUESTS,
    "setup_payoff_check": SETUP_PAYOFF,
    "provenance": {"stories": STORIES, "element_counts": ELEMENT_COUNTS, "examples": EXAMPLES},
    "assistant": ASSISTANT,
    "timeline": TIMELINE,
    "checks": CHECKS,
    "unknowns": UNKNOWNS,
}

# ------------------------------------------------------------- guard + write
text = json.dumps(result, ensure_ascii=False, indent=2)
cjk = re.findall(r"[぀-ヿ㐀-鿿＀-￯]", text)
forbidden = [w for w in ("<masked content terms>",) if w in text]
if cjk or forbidden:
    raise SystemExit(f"De-identification guard failed: {len(cjk)} CJK chars, names {forbidden}")
OUT_JSON.write_text(text + "\n", encoding="utf-8")


# ------------------------------------------------------------------ markdown
def md_cell(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v)
    return str(v).replace("|", "\\|")


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(md_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


def vf(d):
    return ", ".join(f"{k}:{v}" for k, v in sorted(d.items())) or "0"


md = []
md.append("# A1 - Story-selection funnel of the full-stream run (project `850a0554`)\n")
md.append("Generated by `%s` at %s from read-only audit records. All counts are recomputed from files; sources are listed per table and in `funnel.json`. No transcript text or names are reproduced.\n" % (result["meta"]["script"], result["meta"]["generated_at_utc"]))
md.append("**Units.** window = assistant-marked conversation window; chunk = contiguous segment block in one selection request; request = one `request_id` directory; attempt = one HTTP call (`attempt-N.json`); candidate = one arc object returned by the model; structurally valid arc = candidate that passed `build_clip` (Eq. 1 incl. 30-90 s) and the no-speech gate. W02 etc. abbreviate the window IDs `assistant-story-02` etc.\n")

md.append("## 0. Funnel at a glance\n")
md.append(md_table(["Stage", "Count", "Note", "Source"], [[x["stage"], x["value"], x.get("note", ""), x["source"]] for x in FUNNEL]))
md.append("")

md.append("## 1. Selector versions and configuration\n")
w1, w2 = SELECTOR["workers"]["worker1"], SELECTOR["workers"]["worker2"]
tp1, tp2 = SELECTOR["throughput_by_worker"]["worker1"], SELECTOR["throughput_by_worker"]["worker2"]
md.append(md_table(["Item", "Worker 1", "Worker 2"], [
    ["Windows", ", ".join(w.replace("assistant-story-", "W") for w in w1["windows"]), ", ".join(w.replace("assistant-story-", "W") for w in w2["windows"])],
    ["Chunk-level policy / prompt version", f"{', '.join(SELECTOR['chunk_level_policy'])} / {', '.join(SELECTOR['prompt_version'])}", "same"],
    ["Window-level policy", SELECTOR["window_level_policy"], "same"],
    ["Model", f"{SELECTOR['model']} ({SELECTOR['quantization']}), digest {SELECTOR['model_digest'][:12]}..., Ollama {SELECTOR['ollama_version']}", "same"],
    ["Request options (as sent)", "; ".join(SELECTOR["request_options_by_worker"].get("worker1", [])), "; ".join(SELECTOR["request_options_by_worker"].get("worker2", []))],
    ["Time-out", w1["timeout_s"], f"{w2['timeout_s']} s (llm_model.json)"],
    ["Retries", w1["retries"], f"{w2['retries']} (llm_model.json)"],
    ["Device placement (num_gpu not sent = default)", f"{gpu_loads[0]['placement']}; GPU available at load {gpu_loads[0]['gpu_available_at_load']}; free RAM {gpu_loads[0]['system_ram_free_at_load']}", f"{gpu_loads[1]['placement']}; GPU available at load {gpu_loads[1]['gpu_available_at_load']}; free RAM {gpu_loads[1]['system_ram_free_at_load']}"],
    ["Generation rate (tokens/s, min-median-max)", f"{tp1['eval_tokens_per_s_min']}-{tp1['eval_tokens_per_s_median']}-{tp1['eval_tokens_per_s_max']} (n={tp1['attempts_with_runtime']})", f"{tp2['eval_tokens_per_s_min']}-{tp2['eval_tokens_per_s_median']}-{tp2['eval_tokens_per_s_max']} (n={tp2['attempts_with_runtime']})"],
    ["Prompt processing (tokens/s, min-max)", f"{tp1['prompt_tokens_per_s_min']}-{tp1['prompt_tokens_per_s_max']}", f"{tp2['prompt_tokens_per_s_min']}-{tp2['prompt_tokens_per_s_max']}"],
    ["Candidates / repairs per chunk; bounds", f"{SELECTOR['plan_parameters']['candidate_limit_per_chunk']} / {SELECTOR['plan_parameters']['repair_limit_per_chunk']}; {SELECTOR['plan_parameters']['duration_bounds_s']} s", "same"],
    ["Payload budget (est. tokens); chunk overlap", f"{SELECTOR['plan_parameters']['budget_estimate']} (repair {SELECTOR['plan_parameters']['repair_budget_estimate']}); {SELECTOR['chunk_overlap_segments_observed']} segments", "same"],
    ["Clips kept per window (top_k)", SELECTOR["top_k_per_window"], SELECTOR["top_k_per_window"]],
]))
md.append("\nPrompts (checked against run-time records only): one highlights system prompt across all first attempts = %s; repair system prompt of every first repair attempt matches the plan's repair_prompt_hash %s = %s. Labels for other runs: pilot plan has no selection_policy field (earlier selector, prompt %s); arc experiments on the pilot sample = v2 to v4 (three prompts; only the last plan, labelled %s, survives); this full-stream run = %s.\n" % (
    SELECTOR["highlights_prompt_single_version_in_run"], SELECTOR["repair_prompt_hash_in_plans"][0][:12] + "...", SELECTOR["repair_prompt_first_attempts_match_plan_hash"],
    SELECTOR["other_runs_for_labelling"]["pilot_c4db33ee"]["prompt_version"],
    SELECTOR["other_runs_for_labelling"]["meaningful_arc_experiments"]["selection_policy"], ", ".join(SELECTOR["chunk_level_policy"])))
if stall:
    md.append("Stall evidence: the 300 s time-out in worker 1 corresponds to llama-server task %d, whose 3-second generation rate fell from %s to %s tokens/s after %d decoded tokens before the client cancelled it. Worker 2's %d cancelled tasks had decoded %d-%d tokens at %s-%s tokens/s on average.\n" % (
        stall["task"], stall["max_3s_tokens_per_s"], stall["last_3s_tokens_per_s"], stall["last_logged_n_decoded"], len(w2_cancels),
        min(c["last_logged_n_decoded"] for c in w2_cancels), max(c["last_logged_n_decoded"] for c in w2_cancels), min(c["last_logged_mean_tokens_per_s"] for c in w2_cancels), max(c["last_logged_mean_tokens_per_s"] for c in w2_cancels)))
md.append("Sources: plan files `requests/additional-stories/highlights-plan-*.json`; attempt records (`ollama_runtime`); `llm_model.json`; `application_recovery.json`; `configs/laptop.yaml`; `outputs/validation/ollama-more-clips.stderr.log` / `.stdout.log`.\n")

md.append("## 2. Per-window funnel (final run of each window)\n")
md.append("### 2a. Requests and attempts\n")
rows = []
for r in WINDOW_ROWS:
    f = r["final_run"]
    rows.append([
        r["window_id"].replace("assistant-story-", "W"),
        f"{r['source_start_s']}-{r['source_end_s']}", r["duration_s"], r["n_segments"],
        f"assistant, priority {r['audit_priority']}", r["n_assistant_scope_evidence_ids"],
        f"w{r['worker_final_run']}" + (" (300 s, 2 retries)" if r["worker_final_run"] == 1 else " (60 s, 0 retries)"),
        f"{r['n_chunks']} ({'+'.join(map(str, r['chunk_sizes']))})",
        f"{f['requests']} ({f['requests_initial']}+{f['requests_repair']})",
        f["attempts"], f["retries"], f["timeouts_attempt_level"], vf(f["validation_failures_attempt_level"]),
        f"{f['failed_requests']} ({vf(f['failed_requests_by_final_error'])})", r["runtime_stage_duration_s"],
    ])
f = TOTALS["final_run"]
rows.append(["Total", "", TOTALS["audio_in_windows_s"], TOTALS["segments_in_windows"], "", sum(r["n_assistant_scope_evidence_ids"] for r in WINDOW_ROWS), "", TOTALS["chunks"], f"{f['requests']} ({f['requests_initial']}+{f['requests_repair']})", f["attempts"], f["retries"], f["timeouts_attempt_level"], vf(TOTALS["validation_failures_attempt_level_final_run"]), f"{f['failed_requests']} ({vf(TOTALS['failed_requests_by_final_error_final_run'])})", TOTALS["runtime_stage_duration_sum_s"]])
md.append(md_table(["Win", "Interval (s)", "Dur (s)", "Segs", "Chosen by", "Assistant evidence IDs", "Worker (time-out, retries)", "Chunks (sizes)", "Requests (init+rep)", "Attempts", "Retries", "Time-outs (attempts)", "Validation failures (attempts)", "Failed requests (by final error)", "Stage time (s)"], rows))
md.append("\n### 2b. Candidates and outcome\n")
rows = []
for r in WINDOW_ROWS:
    f = r["final_run"]
    sel_ = r["local_selector_selected"]
    rows.append([
        r["window_id"].replace("assistant-story-", "W"),
        f["validated_candidates_initial"], f["raw_candidates_in_failed_attempts"],
        r["rejected_candidates_by_reason"]["duration_below_min"], r["rejected_candidates_by_reason"]["duration_above_max"], r["rejected_candidates_by_reason"]["no_speech_majority"],
        "; ".join(f"{x['request_id'].replace('highlights-', '')}: {x['error_class'] or x['status']}" for x in r["repair_attempts"]) or "-",
        r["structurally_valid_arcs"],
        (f"{sel_[0]['start']}-{sel_[0]['end']} ({sel_[0]['duration_s']} s); missing {', '.join(sel_[0]['assistant_evidence_missing'])}" if sel_ else "-"),
        ("replaced by assistant" if sel_ else "none -> assistant-curated"),
        f"{r['delivered_clip_id']} ({r['delivered_video_files']} files)",
    ])
rows.append(["Total", TOTALS["final_run"]["validated_candidates_initial"], TOTALS["final_run"]["raw_candidates_in_failed_attempts"], TOTALS["rejected_candidates_by_reason"]["duration_below_min"], TOTALS["rejected_candidates_by_reason"]["duration_above_max"], TOTALS["rejected_candidates_by_reason"]["no_speech_majority"], f"{TOTALS['repair_requests']} repairs", TOTALS["structurally_valid_arcs"], f"{TOTALS['valid_arcs_covering_all_assistant_evidence']} cover all evidence", f"{TOTALS['delivered_automatic']} automatic / {TOTALS['delivered_assistant_curated']} curated", f"{TOTALS['delivered_video_files']} files"])
md.append(md_table(["Win", "Candidates returned (validated, initial)", "Candidates inside failed attempts", "Rejected < 30 s", "Rejected > 90 s", "Rejected no-speech", "Repair requests: outcome", "Structurally valid arcs", "Local selector pick vs assistant evidence", "Automatic outcome", "Delivered"], rows))
md.append("\nOther rejection reasons over all %d model candidates (validated and inside failed attempts): above 90 s = %d; no-speech majority = %d (gate evaluated %d time, %d failure); ordering = %d; IDs outside the request's chunk = %d; evidence rule = %d (the interrupted-run candidate, rejected at attempt level); overlap/dedup = 0 (top_k = 1 and at most one valid arc per window); interrupted = %d request (first run of W06, outside this table). Every delivered window has `selection_origin = assistant_curated_from_asr`; none was delivered automatically.\n" % (
    len(all_cands), TOTALS["rejected_candidates_by_reason"]["duration_above_max"], TOTALS["rejected_candidates_by_reason"]["no_speech_majority"], TOTALS["dialogue_gate_evaluations"], TOTALS["dialogue_gate_failures"],
    SETUP_PAYOFF["model_candidates_all_attempts"]["ordering_violations"], SETUP_PAYOFF["model_candidates_all_attempts"]["ids_outside_chunk"], SETUP_PAYOFF["model_candidates_all_attempts"]["evidence_rule_violations"], TOTALS["interrupted_run"]["requests"]))
if int_row:
    ir = int_row["interrupted_run"]
    md.append("**Interrupted first run of %s (worker 1, not in the paper's counts):** %d request (initial chunk 0), %d attempts, %d retries; attempt-level outcomes: %s validation failure, %d time-out (%s s), %d interrupted. The raw candidate of attempt 1 cited %d evidence IDs (cap 2). Plan saved under `interrupted-plans/`.\n" % (
        int_row["window_id"], ir["requests"], ir["attempts"], ir["retries"], vf(ir["validation_failures_attempt_level"]), ir["timeouts_attempt_level"], ir["timeout_latencies_s"], ir["interrupted_attempts"],
        max((c["n_evidence"] for r in int_reqs for a in r["attempts"] for c in a["raw_candidates_in_failed_attempt"]), default=0)))
md.append("Why no automatic delivery, per window:\n")
for r in WINDOW_ROWS:
    md.append(f"- {r['window_id']}: {r['reason_no_automatic_delivery']}.")
md.append("\nSources: `additional_story_selection.json` (windows, llm_plans, failed_chunks); `requests/additional-stories/*/attempt-N.json`; plan files; `runtime.jsonl` (stage `highlights_<window>`; its `requests_total` counts attempts, matches records: %s).\n" % CHECKS["runtime_counters_match_attempt_records"])

md.append("## 3. How the paper's counts relate (units and overlap)\n")
rec = RECON
md.append(md_table(["Paper statement", "Unit", "Recomputed", "Composition"], [
    ["12 chunk requests failed", "requests", rec["failed_chunk_requests"]["value"], f"{vf(rec['failed_chunk_requests']['by_class'])}; phase {vf(rec['failed_chunk_requests']['by_phase'])}"],
    ["8 time-outs at 60 s", "requests (= attempts, retries 0)", rec["timeouts_60s"]["value"], f"phase {vf(rec['timeouts_60s']['by_phase'])}; windows {vf({k.replace('assistant-story-', 'W'): v for k, v in rec['timeouts_60s']['by_window'].items()})}; latencies {min(rec['timeouts_60s']['attempt_latencies_s'])}-{max(rec['timeouts_60s']['attempt_latencies_s'])} s"],
    ["4 repaired arcs still < 30 s", "repair requests", rec["repairs_still_short"]["value"], f"{rec['repairs_still_short']['repair_attempts_still_short']} attempts; {rec['repairs_still_short']['repair_returned_same_interval_as_hint_attempts']} of them returned exactly the hinted short interval ({rec['repairs_still_short']['repaired_arc_durations_s_unique']} s); windows {vf({k.replace('assistant-story-', 'W'): v for k, v in rec['repairs_still_short']['by_window'].items()})}"],
    ["6 candidates rejected by duration", "candidates", rec["duration_rejected_candidates"]["value"], f"below 30 s: {rec['duration_rejected_candidates']['below_min']}, above 90 s: {rec['duration_rejected_candidates']['above_max']}; durations {rec['duration_rejected_candidates']['durations_s']} s; from {rec['duration_rejected_candidates']['from_chunk_responses']} chunk responses; windows {vf({k.replace('assistant-story-', 'W'): v for k, v in rec['duration_rejected_candidates']['by_window'].items()})}"],
    ["1 code-valid 43.7 s arc", "arc", 1 if w04 else 0, f"{rec['code_valid_arc']['window_id']}: {rec['code_valid_arc']['arc']['start']}-{rec['code_valid_arc']['arc']['end']} ({rec['code_valid_arc']['arc']['duration_s']} s), missing assistant evidence {rec['code_valid_arc']['arc']['assistant_evidence_missing']}" if w04 else ""],
    ["Summary timed out (445.0 s)", "requests", 1, f"1 of {rec['summary_timeout']['summary_plan_chunks']} planned chunks sent ({rec['summary_timeout']['segments_in_request']} segments), {rec['summary_timeout']['attempt_latency_s']} s, stage {rec['summary_timeout']['stage_status']}; requested audio {rec['summary_timeout']['requested_audio_s']} s"],
    ["Selection 796.5 s (Table 3)", "s", rec["selection_stage_time"]["sum_of_8_runtime_stage_durations_s"], "; ".join(f"{wk.replace('worker', 'worker ')}: {v} s ({', '.join(w.replace('assistant-story-', 'W') for w in rec['selection_stage_time']['windows_by_worker'][wk])})" for wk, v in rec["selection_stage_time"]["by_worker_s"].items()) + f"; excludes probes {rec['selection_stage_time']['excluded_capability_probes_s']} s and the interrupted run {rec['selection_stage_time']['excluded_interrupted_run_s']} s; wall clock first probe to last selection response {rec['selection_stage_time']['wall_clock_first_probe_to_last_selection_response_s']} s"],
]))
md.append("\n" + rec["overlap_explanation"]["text"] + "\n")

md.append("## 4. Candidates with setup = payoff, and with start = setup and payoff = end\n")
sp = SETUP_PAYOFF
md.append(md_table(["Set", "n", "a = p", "s = a and p = e"], [
    ["Model candidates, all attempts (validated + raw in failed attempts)", sp["model_candidates_all_attempts"]["n"], sp["model_candidates_all_attempts"]["setup_equals_payoff"], sp["model_candidates_all_attempts"]["start_equals_setup_and_payoff_equals_end"]],
    ["Model candidates, unique (s,a,p,e) tuples", sp["model_candidates_unique_tuples"]["n"], sp["model_candidates_unique_tuples"]["setup_equals_payoff"], sp["model_candidates_unique_tuples"]["start_equals_setup_and_payoff_equals_end"]],
    ["Assistant-curated delivered stories", sp["assistant_curated_delivered"]["n"], sp["assistant_curated_delivered"]["setup_equals_payoff"], sp["assistant_curated_delivered"]["start_equals_setup_and_payoff_equals_end"]],
]))
md.append("\nUnique model tuples: " + "; ".join(f"{t['window_id'].replace('assistant-story-', 'W')} {t['s']}/{t['a']}/{t['p']}/{t['e']} ({t['duration_s']} s)" for t in sp["model_candidates_unique_tuples"]["tuples"]) + ".\n")
md.append("Curated stories: start = setup only %d, payoff = end only %d, neither %d.\n" % (sp["assistant_curated_delivered"]["start_equals_setup_only"], sp["assistant_curated_delivered"]["payoff_equals_end_only"], sp["assistant_curated_delivered"]["neither"]))

md.append("## 5. Provenance of every delivered story element\n")
prow = []
for s in STORIES:
    e = s["elements"]
    prow.append([
        s["window_id"].replace("assistant-story-", "W"),
        e["interval_start_end"]["class"].replace("assistant_written", "A-written").replace("automatic_replaced_by_assistant", "auto->A"),
        "A-written" if "assistant_written" in e["setup_payoff"]["class"] else "auto->A",
        "A-written",
        "A-written" + (" (+A fix)" if "corrected" in e["english_story_text"]["class"] else ""),
        f"auto->A (delivered=A: {e['indonesian_posting_text']['delivered_equals_assistant_review']})",
        f"{e['editorial_evidence_ids']['automatic']} -> {e['editorial_evidence_ids']['assistant_final']}",
        "A-written after time-out",
        f"{e['english_subtitles']['automatic_kept']} kept / {e['english_subtitles']['assistant_corrected']} A-corrected",
    ])
md.append(md_table(["Win", "Interval", "Setup/payoff", "Clip evidence", "English story text", "Indonesian title/caption/core", "Posting evidence IDs (auto -> final)", "Summary point", "English subtitles"], prow))
ec = ELEMENT_COUNTS
md.append("\nA = cloud assistant; auto = local Qwen3 4B. Counts: interval %s; setup/payoff %s; Indonesian posting fields delivered equal to automatic draft %d of %d, equal to assistant text %d of %d; posting-evidence lists replaced %d of 8 (automatic IDs that reappear in the final lists: %d of %d); summary: %d automatic request -> %s, %d points, %d equal to the assistant's essence sentences; English subtitles: %d targets, %d automatic kept, %d assistant-corrected (cross-check QA file: %s/%s); Japanese ASR segments kept unchanged: %d; frames checked by assistant: %d.\n" % (
    vf(ec["interval_start_end"]), vf(ec["setup_payoff"]), ec["indonesian_posting_fields_delivered_equal_automatic"], ec["indonesian_posting_fields_total"], ec["indonesian_posting_fields_delivered_equal_assistant"], ec["indonesian_posting_fields_total"],
    ec["editorial_evidence_lists_replaced"], ec["editorial_evidence_ids_overlapping_automatic"], ec["editorial_evidence_ids_final_total"],
    ec["summary"]["automatic_requests"], ec["summary"]["automatic_outcome"], ec["summary"]["points"], ec["summary"]["points_equal_assistant_essence"],
    ec["english_subtitles"]["targets"], ec["english_subtitles"]["automatic_kept"], ec["english_subtitles"]["assistant_corrected"], ec["english_subtitles"]["cross_check_more_clips_subtitle_actual_qa"]["material_correction_count"], ec["english_subtitles"]["cross_check_more_clips_subtitle_actual_qa"]["retained_automatic_count"],
    ec["japanese_asr_segments_kept"], ec["frames_checked_by_assistant"]))
md.append("Note on order of events: the assistant's windows, anchors, English story text and Indonesian posting text were already in `more-clips-story-audit.json` before the local model ran (content hash recorded at selection time: %s). The automatic Indonesian drafts were generated afterwards from the assistant's span and an assistant-written story-plan hint (conditioned: %d of 8) and were then superseded by the pre-existing assistant text.\n" % (CHECKS["audit_hash_matches_selection_record"], sum(s["elements"]["indonesian_posting_text"]["automatic_draft_conditioned_on_assistant_plan"] for s in STORIES)))
md.append("### De-identified examples of each transition that occurred\n")
for ex in EXAMPLES:
    md.append(f"- **{ex['transition']}** ({ex['window_id']}): {ex['example']} _Source: {ex['source']}._")
md.append("")

md.append("## 6. Data the external assistant accessed and decisions it made\n")
md.append("Accessed (per records):\n")
for x in ASSISTANT["data_accessed"]:
    md.append(f"- {x['item']}. _Evidence: {x['evidence']}._")
md.append("\nDecisions:\n")
for x in ASSISTANT["decisions"]:
    md.append(f"- {x['decision']}. _Evidence: {x['evidence']}._")
md.append("\nDecisions whose actor is not recorded:\n")
for x in ASSISTANT["decisions_actor_not_recorded"]:
    md.append(f"- {x['decision']}. _Evidence: {x['evidence']}._")
md.append("\nArtifacts produced by the assistant (all under `outputs/validation/`):\n")
md.append(md_table(["File", "Last modified (UTC)", "Role", "Docstring (first line)"], [[a["path"].replace("outputs/validation/", ""), a["mtime_utc"], a["role"], a["docstring_first_line"] or ""] for a in ASSISTANT["artifacts_produced"]]))
md.append("\n" + ASSISTANT["attribution_note"] + "\n")

md.append("## 7. Request ledger (selection, probes, summary)\n")
lrows = []
for r in REQUESTS:
    lrows.append([r["created_utc"][11:19], f"w{r['worker']}", (r["window_id"] or ("summary" if r["kind"] == "summary" else "-")).replace("assistant-story-", "W"), r["request_id"], r["run"] or "", r["n_segments"],
                  " / ".join(f"{a['status']}{' (' + a['error_class'] + ')' if a['error_class'] and a['error_class'] != a['status'] else ''} " + (f"{a['latency_s']} s" if a["latency_s"] is not None else (f"~{a['server_log_match']['server_duration_s']} s server-side" if a["server_log_match"] else "?")) for a in r["attempts"]),
                  " / ".join(str(a["eval_tokens_per_s"]) if a["eval_tokens_per_s"] else "-" for a in r["attempts"])])
md.append(md_table(["Start (UTC)", "Worker", "Window", "Request", "Run", "Segs", "Attempts (status, latency)", "Generation tokens/s"], lrows))
md.append("\nEvery attempt was matched to a server-side `/api/chat` line in `ollama-more-clips.stdout.log` (%s). Source: `requests/additional-stories/*/attempt-N.json`.\n" % CHECKS["every_attempt_matched_to_server_log"])

md.append("## 8. Timeline (UTC)\n")
for t in TIMELINE:
    md.append(f"- {t['utc']}: {t['event']} ({t['source']})")
md.append("\n## 9. Consistency checks\n")
for k, v in CHECKS.items():
    md.append(f"- {k}: {v}")
md.append("\n## 10. Unknowns\n")
for x in UNKNOWNS:
    md.append(f"- {x}")
md_text = "\n".join(md) + "\n"
cjk = re.findall(r"[぀-ヿ㐀-鿿＀-￯]", md_text)
forbidden = [w for w in ("<masked content terms>",) if w in md_text]
if cjk or forbidden:
    raise SystemExit(f"De-identification guard failed for markdown: {len(cjk)} CJK chars, names {forbidden}")
OUT_MD.write_text(md_text, encoding="utf-8")
print(json.dumps({"funnel_json": str(OUT_JSON), "funnel_md": str(OUT_MD), "checks": CHECKS, "totals": TOTALS}, indent=2))

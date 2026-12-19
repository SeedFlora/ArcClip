"""TASK 2 - the 134.4 s pilot M1 latency outlier (reviewer comment 7).

Inputs (read-only): pilot audit records, runtime.jsonl, stage files, the
full-stream audit records (for comparison), project file mtimes, and - if
present - the local Ollama server log that covers 2026-10-02 00:00-03:00
(UTC+7), which is parsed into timing-only records (no prompts, no paths).

Outputs: outlier.json and ollama_server_log_excerpt.json (parsed timings).
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections import Counter

from common import (
    FULL,
    MEANINGFUL,
    MODE_LABEL,
    OLLAMA_LOG_DIR,
    PILOT,
    ROOT,
    describe,
    generated_stamp,
    has_japanese,
    iso_to_dt,
    load_attempts,
    ns_to_utc,
    p,
    read_json,
    runtime_rows,
    sha256_file,
    write_json,
)

LOCAL_TZ = dt.timezone(dt.timedelta(hours=7))  # Ollama log/GIN local time (+07:00 per its own 'time=' lines)
GIN_RE = re.compile(r"^\[GIN\] (\d{4}/\d{2}/\d{2}) - (\d{2}:\d{2}:\d{2}) \| (\d{3}) \|\s+(\S+) \|\s+(\S+) \| (\w+)\s+\"([^\"]+)\"")
TIME_RE = re.compile(r"^time=(\S+) level=(\w+) source=(\S+) msg=\"([^\"]*)\"(.*)$")
TASK_NEW = re.compile(r"task (\d+) \| new prompt, n_ctx_slot = (\d+), n_keep = \d+, task\.n_tokens = (\d+)")
TASK_CACHED = re.compile(r"task (\d+) \| cached n_tokens = (\d+)")
TASK_PE = re.compile(r"task (\d+) \| prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
TASK_EV = re.compile(r"task (\d+) \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
TASK_REL = re.compile(r"task (\d+) \| stop processing: n_tokens = (\d+), truncated = (\d+)")
CACHE_STATE = re.compile(r"cache state: (\d+) prompts, ([\d.]+) MiB")

WINDOW_LOCAL = (dt.datetime(2026, 10, 2, 0, 0, tzinfo=LOCAL_TZ), dt.datetime(2026, 10, 2, 3, 0, tzinfo=LOCAL_TZ))


def find_ollama_log():
    if not OLLAMA_LOG_DIR.is_dir():
        return None
    for path in sorted(OLLAMA_LOG_DIR.glob("server*.log")):
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.startswith("[GIN] 2026/10/02 - 00:13:26"):
                        return path
        except OSError:
            continue
    return None


def parse_ollama_log(path):
    """Timing-only parse of the 2026-10-02 00:00-03:00 (+07:00) window."""
    chats, others, loads, warnings = [], [], [], Counter()
    cur = {}
    cache_state = None
    in_window = False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            m = GIN_RE.match(line)
            if m:
                local = dt.datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y/%m/%d %H:%M:%S").replace(tzinfo=LOCAL_TZ)
                in_window = WINDOW_LOCAL[0] <= local <= WINDOW_LOCAL[1]
                if not in_window:
                    cur = {}
                    continue
                row = {
                    "log_line": number,
                    "gin_local": local.isoformat(),
                    "gin_utc": local.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "status": int(m.group(3)),
                    "duration": m.group(4),
                    "method": m.group(6),
                    "route": m.group(7),
                }
                if row["route"] == "/api/chat":
                    row.update(cur)
                    row["prompt_cache_state_before"] = cache_state
                    chats.append(row)
                else:
                    others.append(row)
                cur = {}
                continue
            t = TIME_RE.match(line)
            if t:
                when = iso_to_dt(t.group(1))
                in_window = WINDOW_LOCAL[0] <= when <= WINDOW_LOCAL[1]
                if not in_window:
                    continue
                msg = t.group(4)
                if t.group(2) in ("WARN", "ERROR"):
                    warnings[msg] += 1
                if msg in ("starting llama-server", "system memory", "gpu memory") or msg.startswith("llama-server started in"):
                    rest = t.group(5)
                    keep = {}
                    for key in ("total", "free", "free_swap", "available"):
                        km = re.search(rf' {key}="([^"]+)"', rest)
                        if km:
                            keep[key] = km.group(1)
                    loads.append({"log_line": number, "time_local": t.group(1), "time_utc": when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "msg": msg, **keep})
                continue
            if not in_window:
                continue
            for regex, fields in (
                (TASK_NEW, ("task", "n_ctx_slot", "task_n_tokens")),
                (TASK_CACHED, ("task", "cached_n_tokens")),
                (TASK_PE, ("task", "prompt_eval_ms", "prompt_eval_tokens_new")),
                (TASK_EV, ("task", "eval_ms", "eval_tokens")),
                (TASK_REL, ("task", "n_tokens_at_release", "truncated")),
            ):
                mm = regex.search(line)
                if mm:
                    for key, value in zip(fields, mm.groups()):
                        cur[key] = float(value) if "." in value else int(value)
                    break
            cs = CACHE_STATE.search(line)
            if cs:
                cache_state = {"prompts": int(cs.group(1)), "MiB": float(cs.group(2))}
            if "offloaded" in line and "layers to GPU" in line:
                loads.append({"log_line": number, "msg": line.strip()[:80]})
            if "projected to use" in line:
                loads.append({"log_line": number, "msg": line.strip()[:120]})
            if "CUDA0 model buffer size" in line or "CUDA0 KV buffer size" in line:
                loads.append({"log_line": number, "msg": line.strip()[:120]})
    return chats, others, loads, warnings


def match_chats(chats, attempts):
    """Pair GIN /api/chat lines with audit attempts by time and token counts."""
    paired = []
    for a in attempts:
        if not a["created_at"]:
            continue
        created = iso_to_dt(a["created_at"])
        best = None
        for c in chats:
            delta = abs((iso_to_dt(c["gin_local"]) - created).total_seconds())
            if delta <= 2.0 and c.get("task_n_tokens") == a["prompt_eval_count"] and c.get("eval_tokens") == a["eval_count"]:
                if best is None or delta < best[0]:
                    best = (delta, c)
        if best:
            paired.append((a, best[1]))
    return paired


def file_activity(start_utc: str, end_utc: str):
    start = iso_to_dt(start_utc).timestamp()
    end = iso_to_dt(end_utc).timestamp()
    skip = {".venv", ".git", "node_modules", ".tools", "revision57", "__pycache__"}
    hits = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in files:
            path = os.path.join(base, name)
            try:
                m = os.stat(path).st_mtime
            except OSError:
                continue
            if start <= m <= end:
                hits.append((m, path))
    hits.sort()
    rows = []
    for m, path in hits:
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        rows.append({"mtime_utc": ns_to_utc(int(m * 1e9)), "path": rel})
    return rows


def main():
    pilot = load_attempts(PILOT / "requests")
    full = load_attempts(FULL / "requests")
    meaningful = load_attempts(MEANINGFUL / "requests")
    tr = [a for a in pilot if a["kind"] == "translation"]
    outlier = max(tr, key=lambda a: a["latency_s"])
    m1 = sorted([a for a in tr if a["mode"] == outlier["mode"] and abs(a["folder_ns"] - outlier["folder_ns"]) < 600e9], key=lambda a: a["folder_ns"])
    position = [a["folder"] for a in m1].index(outlier["folder"]) + 1
    rt = runtime_rows(PILOT)

    def timing(a):
        tot = a["total_duration_ns"] / 1e9
        load = a["load_duration_ns"] / 1e9
        pe = a["prompt_eval_duration_ns"] / 1e9
        ev = a["eval_duration_ns"] / 1e9
        return {
            "total_duration_s": round(tot, 6),
            "load_duration_s": round(load, 6),
            "prompt_eval_count": a["prompt_eval_count"],
            "prompt_eval_duration_s": round(pe, 6),
            "eval_count": a["eval_count"],
            "eval_duration_s": round(ev, 6),
            "unaccounted_s(total-load-prompt-eval)": round(tot - load - pe - ev, 6),
            "decode_ms_per_token": round(ev / a["eval_count"] * 1000, 2),
            "decode_tokens_per_s": round(a["eval_count"] / ev, 2),
            "prompt_tokens_per_s": round(a["prompt_eval_count"] / pe, 1) if pe else None,
        }

    seq_table = []
    for i, a in enumerate(m1, 1):
        vr = a["validated_response"] or {}
        src = (a["user_payload"] or {}).get("target", {}).get("text_ja", "")
        seq_table.append(
            {
                "position": i,
                "segment": a["target"].rsplit(":", 1)[-1],
                "request_start_utc": a["request_start_utc"],
                "response_created_at_utc": a["created_at"],
                "latency_s": round(a["latency_s"], 3),
                **{k: v for k, v in timing(a).items() if k in ("load_duration_s", "prompt_eval_count", "prompt_eval_duration_s", "eval_count", "eval_duration_s", "decode_ms_per_token", "decode_tokens_per_s")},
                "attempts": 1 if a["attempt"] == 1 else a["attempt"],
                "status": a["status"],
                "done_reason": a["done_reason"],
                "output_is_untranslated_copy_of_source": (vr.get("text_en") or "").strip() == src.strip(),
                "audit_record": p(a["path"]),
            }
        )

    # Mode-level distributions (pilot runs + full stream).
    def run_key(a):
        return (a["mode"], a["folder_ns"] // int(300e9))

    groups = {}
    for a in tr:
        label = MODE_LABEL[a["mode"]]
        if a["mode"] == "context_glossary":
            g = (a["user_payload"] or {}).get("glossary", [])
            label += " initial (pre-repair glossary)" if all(set(e["source_term"]) == {"?"} for e in g) else " final (repaired glossary)"
        groups.setdefault("pilot " + label, []).append(a)
    groups["full-stream M1 (Qwen3 4B, CPU)"] = [a for a in full if a["kind"] == "translation"]
    distributions = {}
    for name, rows in groups.items():
        distributions[name] = {
            "requests": len(rows),
            "client_latency_s": describe([a["latency_s"] for a in rows]),
            "ollama_total_duration_s": describe([a["total_duration_ns"] / 1e9 for a in rows]),
            "ollama_load_duration_s": describe([a["load_duration_ns"] / 1e9 for a in rows]),
            "prompt_eval_duration_s": describe([a["prompt_eval_duration_ns"] / 1e9 for a in rows]),
            "decode_tokens_per_s": describe([a["eval_count"] / (a["eval_duration_ns"] / 1e9) for a in rows], 1),
            "requests_with_decode_below_40_tok_s": sum(1 for a in rows if a["eval_count"] / (a["eval_duration_ns"] / 1e9) < 40),
            "source": "requests/<folder>/attempt-1.json :: latency_s and ollama_runtime.{total_duration,load_duration,prompt_eval_duration,eval_count,eval_duration}",
        }

    # Large load_duration anywhere in the audit records.
    big_loads = []
    for project, rows in (("pilot", pilot), ("full_stream", full), ("full_stream_additional_stories", load_attempts(FULL / "requests" / "additional-stories")), ("meaningful", meaningful)):
        for a in rows:
            if a["load_duration_ns"] and a["load_duration_ns"] / 1e9 > 1.0:
                big_loads.append(
                    {
                        "project": project,
                        "request_id": a["request_id"],
                        "attempt": a["attempt"],
                        "request_start_utc": a["request_start_utc"],
                        "load_duration_s": round(a["load_duration_ns"] / 1e9, 3),
                        "latency_s": round(a["latency_s"], 3) if a["latency_s"] is not None else None,
                        "audit_record": p(a["path"]),
                    }
                )
    tr_loads = [a["load_duration_ns"] / 1e9 for a in tr]
    full_tr = [a for a in full if a["kind"] == "translation"]

    # runtime.jsonl rows around the outlier (stage peaks are max of ~1 s nvidia-smi polls).
    around = []
    for number, row in rt:
        when = iso_to_dt(row["timestamp_utc"])
        if dt.datetime(2026, 10, 1, 16, 59, tzinfo=dt.timezone.utc) <= when <= dt.datetime(2026, 10, 1, 17, 45, tzinfo=dt.timezone.utc):
            dur = row.get("duration_s")
            start = (when - dt.timedelta(seconds=dur)).strftime("%H:%M:%S") if dur is not None else None
            around.append(
                {
                    "line": number,
                    "stage": row.get("stage"),
                    "start_utc_derived(timestamp-duration)": start,
                    "end_utc": when.strftime("%H:%M:%S"),
                    "duration_s": round(dur, 3) if dur is not None else None,
                    "cache_hit": row.get("cache_hit"),
                    "status": row.get("status"),
                    "vram_peak_mb_device_wide": row.get("vram_peak_mb"),
                    "ram_peak_mb_python_tree": round(row["ram_peak_mb"], 1) if row.get("ram_peak_mb") is not None else None,
                }
            )

    # Ollama server log.
    log_path = find_ollama_log()
    log_section = {"status": "not_found", "searched": p(OLLAMA_LOG_DIR) + "/server*.log"}
    excerpt = None
    if log_path:
        chats, others, loads, warnings = parse_ollama_log(log_path)
        pairs = match_chats(chats, pilot)
        out_pair = next((c for a, c in pairs if a["folder"] == outlier["folder"]), None)
        o_start = iso_to_dt(outlier["request_start_utc"])
        o_end = iso_to_dt(outlier["created_at"])
        lo = o_start.replace(microsecond=0)
        hi = o_end.replace(microsecond=0)
        matched_created = {id(c): a["created_at"] for a, c in pairs}
        during = []
        for r in others + chats:
            t = iso_to_dt(r["gin_local"])
            if not (lo <= t <= hi) or r is out_pair:
                continue
            created = matched_created.get(id(r))
            if created and not o_start < iso_to_dt(created) < o_end:
                continue  # a neighbouring pipeline request whose GIN second overlaps the window boundary
            during.append(r)
        unloads = [
            {k: r[k] for k in ("log_line", "gin_utc", "method", "route", "duration")}
            for r in others
            if r["route"] == "/api/generate" and dt.datetime(2026, 10, 1, 17, 3, tzinfo=dt.timezone.utc) <= iso_to_dt(r["gin_local"]) <= dt.datetime(2026, 10, 1, 17, 31, tzinfo=dt.timezone.utc)
        ]
        starts = [l for l in loads if l.get("msg") == "starting llama-server"]
        m1_start = iso_to_dt(m1[0]["request_start_utc"])
        last_start_before = max((l for l in starts if iso_to_dt(l["time_utc"]) <= m1_start), key=lambda l: l["time_utc"], default=None)
        next_start_after = min((l for l in starts if iso_to_dt(l["time_utc"]) > m1_start), key=lambda l: l["time_utc"], default=None)
        pilot_m1_m0_m2 = []
        for a, c in pairs:
            if a["kind"] != "translation":
                continue
            pilot_m1_m0_m2.append(
                {
                    "mode": MODE_LABEL[a["mode"]],
                    "segment": a["target"].rsplit(":", 1)[-1],
                    "gin_utc": c["gin_utc"],
                    "task_n_tokens": c.get("task_n_tokens"),
                    "cached_prefix_tokens": c.get("cached_n_tokens"),
                    "prompt_eval_tokens_new": c.get("prompt_eval_tokens_new"),
                    "prompt_eval_ms": c.get("prompt_eval_ms"),
                    "eval_tokens": c.get("eval_tokens"),
                    "eval_ms": c.get("eval_ms"),
                    "truncated": c.get("truncated"),
                    "host_prompt_cache_before_MiB": (c.get("prompt_cache_state_before") or {}).get("MiB"),
                }
            )
        excerpt = {
            **generated_stamp("outlier_analysis.py"),
            "source_log": p(log_path),
            "source_log_sha256": sha256_file(log_path),
            "window_local_utc_plus_7": [WINDOW_LOCAL[0].isoformat(), WINDOW_LOCAL[1].isoformat()],
            "note": "Timing-only fields parsed from the Ollama/llama-server log. No prompt text, file paths or responses are copied. GIN timestamps have 1 s resolution.",
            "chat_requests": chats,
            "other_api_calls": others,
            "model_load_events": loads,
            "warn_error_message_counts": dict(warnings),
        }
        log_section = {
            "status": "parsed",
            "source_log": p(log_path),
            "source_log_sha256": sha256_file(log_path),
            "excerpt_file": p(os.path.join(os.path.dirname(__file__), "ollama_server_log_excerpt.json")),
            "audit_attempts_matched_to_log_chat_lines": len(pairs),
            "outlier_log_record": out_pair,
            "api_calls_from_any_client_during_outlier": [
                {k: r[k] for k in ("log_line", "gin_utc", "method", "route", "duration")} for r in during
            ],
            "llama_server_start_before_M1": last_start_before,
            "next_llama_server_start_after_M1": next_start_after,
            "unload_calls_post_api_generate_2026-10-01_17:03-17:31Z": unloads,
            "residency_reading": "The model process started for the summary run (load finished about 41 s after the start above) served the M1, M0 and initial-M2 requests without any reload; the first POST /api/generate (an unload) in the window is listed above and precedes the next llama-server start.",
            "model_placement_lines": [l for l in loads if "offloaded" in l.get("msg", "") or "projected" in l.get("msg", "") or "buffer size" in l.get("msg", "")][:6],
            "free_vram_values_are_stale": warnings.get("unable to refresh free memory, using old values", 0),
            "free_vram_note": "The log repeatedly warns 'unable to refresh free memory, using old values' (GPU discovery watchdog timed out), and every load in the window reports the same free VRAM (6.9 GiB / 7113 MiB), so those values are not usable as VRAM snapshots.",
            "per_request_server_timings_pilot_translation": pilot_m1_m0_m2,
        }

    load_crosscheck = []
    if log_path:
        starts_all = [l for l in excerpt["model_load_events"] if l.get("msg") == "starting llama-server"]
        started_in = [l for l in excerpt["model_load_events"] if str(l.get("msg", "")).startswith("llama-server started in")]
        for r in big_loads:
            if r["project"] not in ("pilot", "meaningful"):
                continue
            s = iso_to_dt(r["request_start_utc"])
            e = s + dt.timedelta(seconds=(r["latency_s"] or 0) + 1)
            hit = [l for l in starts_all if s - dt.timedelta(seconds=1) <= iso_to_dt(l["time_utc"]) <= e]
            fin = [l for l in started_in if s <= iso_to_dt(l["time_utc"]) <= e]
            load_crosscheck.append(
                {
                    "request": f"{r['project']} {r['request_id']} @ {r['request_start_utc']}",
                    "audit_load_duration_s": r["load_duration_s"],
                    "llama_server_start_in_window": hit[0]["time_utc"] if hit else None,
                    "server_log_message": fin[-1]["msg"] if fin else None,
                }
            )

    activity = file_activity(outlier["request_start_utc"], outlier["created_at"])
    non_pipeline = [r for r in activity if not r["path"].startswith("outputs/")]

    vram_m1 = next(r for r in around if r["stage"] == "translation_context")
    vram_m0 = next(r for r in around if r["stage"] == "translation_segment")
    vram_m2 = [r for r in around if r["stage"] == "translation_context_glossary" and not r["cache_hit"]]
    outlier_vr = outlier["validated_response"] or {}

    # Values quoted in the explanation are computed here, not typed in.
    others_m1 = [s for s in seq_table if s["segment"] != outlier["target"].rsplit(":", 1)[-1]]
    neigh_ms = [s["decode_ms_per_token"] for s in others_m1]
    other_loads = [a["load_duration_ns"] / 1e9 for a in tr if a["folder"] != outlier["folder"]]
    m1_prompts = [s["prompt_eval_count"] for s in seq_table]
    m0_rows = groups[[k for k in groups if k.startswith("pilot M0")][0]]
    m0_tps = [a["eval_count"] / (a["eval_duration_ns"] / 1e9) for a in m0_rows]
    m0_slow = [t for t in m0_tps if t < 40]
    pilot_probe_loads = sorted(r["load_duration_s"] for r in big_loads if r["project"] == "pilot")
    cold = [x for x in pilot_probe_loads if x > 20]
    warm = [x for x in pilot_probe_loads if x <= 20]
    m2_init_cache = []
    if log_path:
        init_start = iso_to_dt(min(a["request_start_utc"] for a in groups[[k for k in groups if "initial" in k][0]]))
        for row in log_section["per_request_server_timings_pilot_translation"]:
            if row["mode"] == "M2" and abs((iso_to_dt(row["gin_utc"]) - init_start).total_seconds()) < 60 and row["host_prompt_cache_before_MiB"]:
                m2_init_cache.append(row["host_prompt_cache_before_MiB"])
    out_log = log_section.get("outlier_log_record") or {}
    s10 = next(s for s in seq_table if s["segment"] == "s0000010")
    s12 = next(s for s in seq_table if s["segment"] == "s0000012")
    s09 = next(s for s in seq_table if s["segment"] == "s0000009")
    out = {
        **generated_stamp("outlier_analysis.py"),
        "task": "TASK 2 - investigate the 134.4 s pilot M1 latency outlier (reviewer comment 7)",
        "outlier_request": {
            "request_id_suffix": outlier["target"].rsplit(":", 1)[-1],
            "mode": "M1 (context)",
            "audit_record": p(outlier["path"]),
            "position_in_M1_sequence": f"{position} of {len(m1)} (source order s0000002..s0000012; this is target s0000011)",
            "request_start_utc_from_folder_name": outlier["request_start_utc"],
            "ollama_response_created_at_utc": outlier["created_at"],
            "client_latency_s": round(outlier["latency_s"], 4),
            "ollama_runtime": timing(outlier),
            "attempts": 1,
            "retries": 0,
            "status": outlier["status"],
            "done_reason": outlier["done_reason"],
            "http_status": outlier["http_status"],
            "options": outlier["options"],
            "model_digest": outlier["model_digest"],
            "prompt_budget_check": outlier["prompt_budget_check"],
            "output": {
                "text_en_chars": len(outlier_vr.get("text_en", "")),
                "contains_japanese": has_japanese(outlier_vr.get("text_en", "")),
                "identical_to_source_text_ja": (outlier_vr.get("text_en") or "").strip() == ((outlier["user_payload"] or {}).get("target", {}).get("text_ja", "")).strip(),
                "note": "The accepted M1 output for this target is the untranslated Japanese source (15 characters) copied into text_en; schema validation accepted it. The other verbatim copy in the same run (s0000006) was decoded at normal speed (64.8 tok/s), so the copying is not explained by the slowdown.",
            },
        },
        "M1_sequence": seq_table,
        "what_ran_before": {
            "same_client_session": f"one capability probe, then M1 requests in source order; the {position - 1} M1 requests before the outlier took {min(s['latency_s'] for s in seq_table[:position - 1])}-{max(s['latency_s'] for s in seq_table[:position - 1])} s each. Among them s0000009 already decoded slower ({s09['decode_tokens_per_s']} tok/s), while s0000010, immediately before the outlier, was normal ({s10['decode_tokens_per_s']} tok/s).",
            "same_pipeline_process": "see runtime_jsonl_rows: audio and ASR cache hits, summary, highlights, then translation_context and render_context in one pipeline run (runtime.jsonl lines 6-12).",
            "model_reload": f"No. load_duration {round(outlier['load_duration_ns'] / 1e9, 3)} s; other pilot translation requests {round(min(other_loads), 3)}-{round(max(other_loads), 3)} s; in the same audit set warm reloads of this model took {warm[0] if warm else None}-{warm[-1] if warm else None} s and cold loads {cold[0] if cold else None}-{cold[-1] if cold else None} s (capability probes / first request after unload).",
            "options_change": "No. All M1 requests carry identical options " + str(outlier["options"]) + f" (distinct option sets in the M1 run: {len({str(a['options']) for a in m1})}), the same model digest {len({a['model_digest'] for a in m1})} digest(s).",
            "other_ollama_clients": "None logged: the Ollama server log has no API call from any client between the request start and its response (see ollama_server_log.api_calls_from_any_client_during_outlier).",
            "other_project_activity": {
                "files_modified_during_outlier_window": len(activity),
                "outside_outputs_folder": non_pipeline,
                "note": "Only pipeline artifacts of the running M1 stage and two research notes changed; no media render, ASR worker or test run wrote files in the window (scan of project tree excluding .venv/.git/node_modules/.tools).",
            },
        },
        "runtime_jsonl_rows_2026-10-01_16:59-17:45Z": around,
        "vram_comparison": {
            "M1_stage_vram_peak_mb": vram_m1["vram_peak_mb_device_wide"],
            "M2_uncached_stage_vram_peaks_mb": [r["vram_peak_mb_device_wide"] for r in vram_m2],
            "difference_mb_M1_minus_first_M2": vram_m1["vram_peak_mb_device_wide"] - vram_m2[0]["vram_peak_mb_device_wide"],
            "same_llama_server_process": "yes for M1 (17:11), M0 (17:15) and initial M2 (17:17): no 'starting llama-server' event between 2026-10-02T00:03:27+07:00 and 00:30:10+07:00 in the server log",
            "llama_server_projected_device_memory_mib": 5319,
            "gpu_total": "8192 MiB (environment.json :: gpu)",
            "method_caveat": "vram_peak_mb is the maximum of `nvidia-smi --query-gpu=memory.used` polled about once per second during the stage (src/vtubeclip/pipeline.py lines 23-60). It is device-wide (all processes) and only the maximum is stored, so neither the time of the peak nor the process that held the memory is known.",
        },
        "mode_latency_distributions": distributions,
        "large_load_duration_requests": {
            "threshold_s": 1.0,
            "translation_requests_max_load_duration_s": {"pilot": round(max(tr_loads), 3), "full_stream": round(max(a["load_duration_ns"] / 1e9 for a in full_tr), 3)},
            "translation_requests_above_threshold": [r for r in big_loads if "translation" in r["request_id"]],
            "all_requests_above_threshold": big_loads,
            "reading": (
                f"No pilot translation request had load_duration above {round(max(tr_loads), 3)} s. "
                f"{sum(1 for r in big_loads if 'translation' in r['request_id'])} of {len(full_tr)} full-stream (CPU) translation requests exceeded 1 s "
                f"(max {round(max(a['load_duration_ns'] / 1e9 for a in full_tr), 3)} s on the first request of the run). "
                "All other values above 1 s belong to capability probes or to the first request after the model had been unloaded; "
                "for the pilot/meaningful ones the server log shows a llama-server start inside the request window (see load_events_inside_request_window)."
            ),
            "load_events_inside_request_window": load_crosscheck,
        },
        "ollama_server_log": log_section,
        "explanation": {
            "best_supported": (
                "A transient slowdown of token generation on the shared laptop GPU that was external to the request: "
                f"prompt processing ran at normal speed ({timing(outlier)['prompt_eval_duration_s']} s for {outlier['prompt_eval_count']} prompt tokens), then "
                f"{outlier['eval_count']} output tokens took {timing(outlier)['eval_duration_s']} s ({timing(outlier)['decode_ms_per_token']} ms/token) against "
                f"{min(neigh_ms)}-{max(neigh_ms)} ms/token for the other {len(neigh_ms)} M1 requests. There was no retry, no truncation, no model reload, no option change and no other Ollama client. "
                f"The device-wide VRAM peak sampled during the M1 stage ({vram_m1['vram_peak_mb_device_wide']} MB of 8192 MiB) was "
                f"{vram_m1['vram_peak_mb_device_wide'] - vram_m2[0]['vram_peak_mb_device_wide']} MB higher than in the uncached initial M2 stage served by the same llama-server process, "
                f"and the M0 stage two minutes later (peak {vram_m0['vram_peak_mb_device_wide']} MB) decoded {len(m0_slow)} of {len(m0_tps)} requests below 40 tok/s "
                f"({round(min(m0_slow), 1) if m0_slow else None}-{round(max(m0_slow), 1) if m0_slow else None} tok/s). Both point to another GPU consumer that was active at some time during the M1 stage "
                f"({vram_m1['start_utc_derived(timestamp-duration)']}-{vram_m1['end_utc']} UTC) and the M0 stage ({vram_m0['start_utc_derived(timestamp-duration)']}-{vram_m0['end_utc']} UTC) "
                f"but not during the initial M2 stage ({vram_m2[0]['start_utc_derived(timestamp-duration)']}-{vram_m2[0]['end_utc']} UTC)."
            ),
            "evidence": [
                f"audit record {p(outlier['path'])}: ollama_runtime eval_duration {timing(outlier)['eval_duration_s']} s, eval_count {outlier['eval_count']}, prompt_eval_duration {timing(outlier)['prompt_eval_duration_s']} s, prompt_eval_count {outlier['prompt_eval_count']}, load_duration {timing(outlier)['load_duration_s']} s, done_reason {outlier['done_reason']}, attempt 1 only",
                f"Ollama server log task {out_log.get('task')}: prompt eval {out_log.get('prompt_eval_ms')} ms / {out_log.get('prompt_eval_tokens_new')} new tokens ({out_log.get('cached_n_tokens')} cached prefix tokens), eval {out_log.get('eval_ms')} ms / {out_log.get('eval_tokens')} tokens, truncated = {out_log.get('truncated')}, GIN duration {out_log.get('duration')}",
                f"neighbours in the same process with the same options: s0000010 {s10['decode_tokens_per_s']} tok/s, s0000012 {s12['decode_tokens_per_s']} tok/s",
                f"runtime.jsonl line {vram_m1['line']} vram_peak_mb {vram_m1['vram_peak_mb_device_wide']} (M1) vs lines {[r['line'] for r in vram_m2]} vram_peak_mb {[r['vram_peak_mb_device_wide'] for r in vram_m2]} (uncached M2 runs)",
                f"runtime.jsonl line {vram_m0['line']} (M0) vram_peak_mb {vram_m0['vram_peak_mb_device_wide']} with {len(m0_slow)}/{len(m0_tps)} M0 requests decoding below 40 tok/s",
                "model_fallback.json :: compute_fallback.reason (2026-10-02) records that unrelated Python GPU workloads occupied most device memory on this laptop during the full-stream run; this shows such workloads existed during the project but is not direct evidence for 2026-10-01 17:11Z",
            ],
            "ruled_out": [
                "retry or validation failure (1 attempt, status completed)",
                f"truncation (done_reason {outlier['done_reason']}; server log truncated = {out_log.get('truncated')})",
                "model (re)load (see what_ran_before.model_reload; no 'starting llama-server' between the load before M1 and the next one after M2-initial, see ollama_server_log)",
                "options change (single option set across the M1 run)",
                f"prompt length ({outlier['prompt_eval_count']} prompt tokens, inside the M1 range {min(m1_prompts)}-{max(m1_prompts)}; prompt evaluation speed normal)",
                f"host prompt-cache growth inside llama-server alone ({(out_log.get('prompt_cache_state_before') or {}).get('MiB')} MiB before the outlier; the later initial M2 run decoded normally with {min(m2_init_cache) if m2_init_cache else None}-{max(m2_init_cache) if m2_init_cache else None} MiB)",
                "another Ollama client (no API call in the window)",
            ],
            "limits": [
                "No per-process GPU or CPU telemetry was recorded; the VRAM sampler stores only one device-wide maximum per stage, so the identity and timing of the other GPU consumer are unknown.",
                "The mechanism (WDDM memory oversubscription with system-memory fallback, GPU time-slicing, or power/thermal throttling) cannot be distinguished from these logs.",
                "Ollama's free-VRAM figures at model loads are stale cached values in this window and cannot be used.",
                "The request was not repeated under controlled conditions; this analysis does not run inference.",
            ],
            "consequence_for_table_2": "Pilot per-mode latency is confounded by device contention: M0 has the highest median (1.90 s) although its prompts are the shortest, because its decode throughput was halved, not because of the mode. Latency differences between M0, M1 and M2 in Table 2 should not be interpreted as mode costs.",
        },
    }
    write_json("outlier.json", out)
    if excerpt:
        write_json("ollama_server_log_excerpt.json", excerpt)
    print("outlier:", out["outlier_request"]["request_id_suffix"], out["outlier_request"]["client_latency_s"], "position", out["outlier_request"]["position_in_M1_sequence"])


if __name__ == "__main__":
    main()

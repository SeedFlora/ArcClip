"""Read-only runtime views: invalid observations remain unavailable, never corrected."""

from __future__ import annotations

import copy
import json
import math

RUNTIME_MEASUREMENTS = {
    "duration_s",
    "requested_audio_s",
    "processed_audio_s",
    "rtf",
    "model_load_s",
    "ram_peak_mb",
    "vram_peak_mb",
}
LLM_MEASUREMENTS = {
    "requests_total",
    "failed_attempts",
    "cache_hits",
    "ollama_load_s",
    "ollama_total_s",
    "request_latency_s",
    "duration_s",
    "requested_audio_duration_s",
    "processed_audio_duration_s",
}
COUNT_MEASUREMENTS = {"requests_total", "failed_attempts", "cache_hits"}


def _invalid_measurement(value, *, count=False) -> bool:
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return True
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return True
    return not math.isfinite(numeric) or numeric < 0 or (count and not numeric.is_integer())


def _original_value(value):
    # Keep non-finite legacy values as their textual representation so the
    # validated API/report view can still be serialized as standards-compliant
    # JSON. The original runtime JSONL is never rewritten by this helper.
    return str(value) if isinstance(value, float) and not math.isfinite(value) else copy.deepcopy(value)


def validated_runtime_row(recorded: dict) -> dict:
    """Return a copy with invalid measurements null and originals in audit metadata.

    A negative LLM counter indicates that the scope's numeric snapshot cannot
    support counts/timings. Exclude all numeric measurements from that block,
    including positive deltas that could also span a reset. Independent valid
    wall time, requested source coverage and resource observations are retained.
    Legacy CSV rows with JSON metric columns are supported for report rendering.
    """
    result = copy.deepcopy(recorded)
    invalid, excluded, originals = [], [], {}
    if not isinstance(result.get("metrics_integrity"), dict) and result.get("metrics_integrity_json"):
        try:
            existing = json.loads(result["metrics_integrity_json"])
            if isinstance(existing, dict):
                result["metrics_integrity"] = existing
        except (TypeError, ValueError):
            pass
    if "llm_metrics" not in result and result.get("llm_metrics_json"):
        try:
            result["llm_metrics"] = json.loads(result["llm_metrics_json"])
        except (TypeError, ValueError):
            originals["llm_metrics_json"] = result["llm_metrics_json"]
            invalid.append("llm_metrics_json")
            excluded.append("llm_metrics_json")
            result["llm_metrics_json"] = None
            result["llm_metrics"] = {}

    def exclude(container: dict, key: str, path: str):
        if path not in originals:
            originals[path] = _original_value(container[key])
        container[key] = None
        excluded.append(path)

    for key in RUNTIME_MEASUREMENTS:
        if key in result and _invalid_measurement(result[key]):
            invalid.append(key)
            exclude(result, key, key)

    llm = result.get("llm_metrics")
    if isinstance(llm, dict):
        invalid_llm = [
            key
            for key in LLM_MEASUREMENTS
            if key in llm and _invalid_measurement(llm[key], count=key in COUNT_MEASUREMENTS)
        ]
        invalid.extend("llm_metrics." + key for key in invalid_llm)
        if invalid_llm:
            for key in LLM_MEASUREMENTS:
                if key in llm and llm[key] not in (None, ""):
                    exclude(llm, key, "llm_metrics." + key)
            # Model load comes from the same counter snapshot. Its apparent
            # positive value is not a corrected observation after a bad reset.
            if result.get("model_load_s") not in (None, ""):
                exclude(result, "model_load_s", "model_load_s")
            stage = recorded.get("stage")
            if isinstance(stage, str) and (stage.startswith("translation_") or stage == "editorial"):
                for key in ("processed_audio_s", "rtf"):
                    if result.get(key) not in (None, ""):
                        exclude(result, key, key)
    if invalid:
        previous = result.get("metrics_integrity")
        previous = previous if isinstance(previous, dict) else {}
        result["metrics_integrity"] = {
            "status": "invalid_measurements_excluded",
            "invalid_fields": sorted(set(invalid) | set(previous.get("invalid_fields", []))),
            "excluded_fields": sorted(set(excluded) | set(previous.get("excluded_fields", []))),
            "original_measurements": {**previous.get("original_measurements", {}), **originals},
            "note": "Invalid model counts/timings are unavailable; original values are retained. Valid independent wall time is preserved. No corrected counts were inferred.",
        }
    if "llm_metrics_json" in result and "llm_metrics_json" not in invalid and isinstance(llm, dict):
        result["llm_metrics_json"] = json.dumps(llm, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if "metrics_integrity_json" in result and isinstance(result.get("metrics_integrity"), dict):
        result["metrics_integrity_json"] = json.dumps(
            result["metrics_integrity"], ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    return result

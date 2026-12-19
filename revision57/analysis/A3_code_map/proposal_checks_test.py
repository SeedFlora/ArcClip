"""Sandboxed checks backing proposals.md (run from <PROJECT_ROOT> with -p no:cacheprovider).

1. P2(b): the proposed failure-class test passes on the current llm.py.
2. P1(b): a repaired arc ("s1","s2") that contains the hint but is < 30 s fails in build_clip.
3. P2(c): the current OwnedWorkerClient override (copied verbatim from web_jobs.run_job)
   never writes the ownership marker during real chat requests.
Synthetic data only; all temporary files go to pytest's --basetemp.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(r"<PROJECT_ROOT>\tests")))
import test_highlights as th  # noqa: E402  (reuses the project's synthetic fixtures)

from vtubeclip.cache import atomic_json, read_json  # noqa: E402
from vtubeclip.config import Config, LLMConfig  # noqa: E402
from vtubeclip.highlights import select_highlights  # noqa: E402
from vtubeclip.llm import LLMError, OllamaClient  # noqa: E402
from vtubeclip.schemas import Translation  # noqa: E402


def make_client(tmp_path, responses, client_class=OllamaClient):
    """tests/test_llm.py::make_client plus the proposed httpx.Response pass-through."""
    requests = []
    client = client_class(LLMConfig(), tmp_path)

    def handle(request):
        body = json.loads(request.content) if request.content else {}
        requests.append((request.url.path, body))
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "mock-synthetic"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b", "digest": "synthetic-digest"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "thinking"], "thinking": {"values": [True, False]}})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        if '"probe": true' in body["messages"][1]["content"]:
            return httpx.Response(200, json={"done": True, "message": {"content": '{"ok":true}'}})
        response = responses.pop(0)
        if isinstance(response, httpx.Response):
            return response
        if isinstance(response, Exception):
            raise response
        if isinstance(response, (list, dict)):
            return httpx.Response(200, json=response)
        return httpx.Response(200, json={"done": True, "message": {"content": response}, "load_duration": 1000000})

    client.http.close()
    client.http = httpx.Client(base_url=client.config.base_url, transport=httpx.MockTransport(handle))
    return client, requests


@pytest.mark.parametrize(
    "envelope, reason",
    [
        ({"done": True, "done_reason": "length", "message": {"content": "{}"}}, "truncated"),
        ({"done": False, "message": {"content": "{}"}}, "truncated"),
        ({"done": True, "message": {"content": "{}", "tool_calls": [{"function": {"name": "x"}}]}}, "tool calls"),
        ({"done": True, "message": {"content": "{}", "thinking": "hidden"}}, "thinking"),
        ({"done": True, "remote_host": "https://example.invalid", "message": {"content": "{}"}}, "remote"),
        (httpx.Response(500, text="SYNTHETIC server error"), "HTTPStatusError"),
    ],
)
def test_p2b_truncated_forbidden_and_http_error_responses_are_failed_attempts(tmp_path, envelope, reason):
    client, _ = make_client(tmp_path, [envelope] * 3)
    with pytest.raises(LLMError, match=reason):
        client.structured("Translate data.", {"target": "合成。"}, Translation, "synthetic-forbidden")
    attempts = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.rglob("attempt-*.json")]
    failed = [r for r in attempts if r["request_id"] == "synthetic-forbidden"]
    assert len(failed) == 3 and all(r["status"] == "failed" and r.get("validated_response") is None for r in failed)


def test_p1b_short_repair_is_rejected_by_duration_not_order(tmp_path):
    client = th.SyntheticRepairClient(tmp_path, [th.narrative_candidate("s1", "s2")], [th.narrative_candidate("s1", "s2")])
    assert select_highlights(th.story_transcript(), client, Config()) == []
    attempt = th.load_plan(tmp_path)["repair_attempts"][0]
    assert attempt["status"] == "failed"
    assert "below minimum duration" in attempt["error"]


def test_p2c_current_worker_override_never_writes_ownership_marker(tmp_path):
    marker = tmp_path / "job.ownership.json"

    class OwnedWorkerClient(OllamaClient):  # verbatim logic of web_jobs.run_job (current tree)
        def _post(self, route, payload):
            if route == "/api/generate" and payload.get("keep_alive") != 0 and self._owned:
                atomic_json(marker, {"owned": True, "digest": self.digest, "worker_pid": os.getpid()})
            return super()._post(route, payload)

        def unload(self):
            super().unload()
            if not self._owned and marker.is_file():
                ownership = read_json(marker)
                ownership.update(owned=False, cleanup_status="released_by_worker")
                atomic_json(marker, ownership)

    valid = json.dumps({"segment_id": "synthetic:s1", "text_en": "Hello.", "uncertainty_note": "", "applied_glossary_terms": []})
    client, requests = make_client(tmp_path / "audit", [valid], OwnedWorkerClient)
    with client.stage("synthetic-owned"):
        client.structured("Translate data.", {"target": "合成。"}, Translation, "synthetic-owned")
        assert client._owned, "model was loaded by this job"
    assert any(path == "/api/chat" for path, _ in requests)
    assert not marker.exists(), "defect reproduced: no ownership marker although the job loaded the model"

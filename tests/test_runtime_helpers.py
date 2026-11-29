"""Unit tests for small runtime helpers: NO_PROXY sanitising, the harness event log and stderr capture."""

from __future__ import annotations

import json
from collections import deque
from types import SimpleNamespace

import httpx
import pytest

from app.config import sanitize_no_proxy_env
from app.harness_runner import MAX_EVENT_FIELD_CHARS, _EventLog, _save_runtime_stderr, _shrink


@pytest.mark.parametrize(("value", "expected"), [
    ("127.0.0.1,localhost,::1,[::1]", "127.0.0.1,localhost,::1"),
    ("[::1]", "::1"),
    (" example.com , [fd00::1]:8080 ", "example.com,all://[fd00::1]:8080"),
    ("a.example,a.example,,b.example", "a.example,b.example"),
])
def test_no_proxy_entries_become_parseable(value, expected):
    env = {"NO_PROXY": value, "no_proxy": value}
    sanitize_no_proxy_env(env)
    assert env == {"NO_PROXY": expected, "no_proxy": expected}


def test_sanitized_no_proxy_lets_httpx_build_clients(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1,[::1]")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    sanitize_no_proxy_env()
    httpx.AsyncClient()  # no longer raises
    sanitize_no_proxy_env()  # idempotent
    assert httpx.AsyncClient is not None


def test_missing_no_proxy_is_left_alone():
    env: dict[str, str] = {}
    sanitize_no_proxy_env(env)
    assert env == {}


def test_shrink_keeps_json_valid_and_marks_the_cut():
    payload = {"reasoning": "r" * 30_000, "items": list(range(500)), "nested": [{"text": "t" * 5000}]}
    small = _shrink(payload)
    assert len(small["reasoning"]) < MAX_EVENT_FIELD_CHARS + 40 and small["reasoning"].endswith("chars]")
    assert small["items"][-1] == "… [+300 items]"
    json.dumps(small)


def test_event_log_lines_are_always_valid_json(tmp_path):
    log = _EventLog(tmp_path / "events.jsonl")
    log(SimpleNamespace(method="session.event", payload={"event": {"type": "reasoning", "text": "x" * 50_000}}))
    log(SimpleNamespace(method="session.event", payload={f"k{i}": "y" * 3_000 for i in range(200)}))  # huge overall
    log(SimpleNamespace(method="session.status", payload={"obj": object()}))  # not JSON-serialisable
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert records[1]["truncated"] is True
    assert records[2]["payload"]["obj"].startswith("<object object")


def test_runtime_stderr_is_saved(tmp_path):
    harness = SimpleNamespace(client=SimpleNamespace(_stderr_lines=deque(["boot ok", "tool server ready"])))
    _save_runtime_stderr(harness, tmp_path / "harness_stderr.log")
    assert (tmp_path / "harness_stderr.log").read_text() == "boot ok\ntool server ready\n"
    _save_runtime_stderr(SimpleNamespace(client=SimpleNamespace(_stderr_lines=deque())), tmp_path / "empty.log")
    assert not (tmp_path / "empty.log").exists()

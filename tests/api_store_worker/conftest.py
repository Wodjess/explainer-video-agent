"""Fixtures for the API, Redis store and queue worker tests.

Everything runs against the fakeredis ``store`` fixture from ``tests/conftest.py``: no real Redis, no
network, and ``env.env`` is never read (``Settings`` is built explicitly and ``get_settings`` is patched).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import app.worker as worker_mod
from app.config import Settings
from app.harness_runner import RunOutcome
from app.main import app as fastapi_app
from app.store import JobStore

# Nothing listens here. Even if something built a real client from these settings, it could not
# reach the dev Redis on localhost:6379.
UNREACHABLE_REDIS_URL = "redis://fakeredis.invalid:1/0"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    voice = tmp_path / "voice-sample.mp3"
    voice.write_bytes(b"ID3 fake voice sample")
    music = tmp_path / "background-music.mp3"
    music.write_bytes(b"ID3 fake background music")
    return Settings(
        openrouter_api_key="test",
        redis_url=UNREACHABLE_REDIS_URL,
        data_dir=tmp_path / "data",
        worker_concurrency=2,
        job_timeout_seconds=60,
        voice_sample_path=voice,
        background_music_enabled=True,
        background_music_path=music,
    )


@pytest.fixture
async def client(store: JobStore, monkeypatch: pytest.MonkeyPatch):
    # httpx's ASGITransport does not run the lifespan, so the app never builds its own JobStore.
    monkeypatch.setattr(fastapi_app.state, "store", store, raising=False)
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# --- fake harness agent ---------------------------------------------------------------------------


class AgentScript:
    """What the fake AgentRun does in one test, plus a record of every run the worker created."""

    def __init__(self) -> None:
        self.outcome = RunOutcome(video_ready=True, cancelled=False, timed_out=False, error=None,
                                  final_response="done", turns=1)
        self.raises: BaseException | None = None
        # Optional coroutine run inside execute(); a RunOutcome it returns replaces `outcome`.
        self.on_execute: Callable[[FakeAgentRun], Awaitable[RunOutcome | None]] | None = None
        self.runs: list[FakeAgentRun] = []


class FakeAgentRun:
    """Stands in for app.harness_runner.AgentRun (same constructor, execute() and stop())."""

    script: AgentScript  # set on the per-test subclass

    def __init__(self, settings: Settings, store: JobStore, job_id: str, prompt: str, run_no: int) -> None:
        self.settings = settings
        self.store = store
        self.job_id = job_id
        self.prompt = prompt
        self.run_no = run_no
        self.executed = False
        self.job_at_start = None
        self.stop_reasons: list[str] = []
        self.stopped = asyncio.Event()
        self.script.runs.append(self)

    async def execute(self) -> RunOutcome:
        self.executed = True
        self.job_at_start = await self.store.get(self.job_id)
        if self.script.on_execute is not None:
            result = await self.script.on_execute(self)
            if result is not None:
                return result
        if self.script.raises is not None:
            raise self.script.raises
        return self.script.outcome

    async def stop(self, reason: str) -> None:
        self.stop_reasons.append(reason)
        self.stopped.set()


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> AgentScript:
    script = AgentScript()
    monkeypatch.setattr(worker_mod, "AgentRun", type("FakeAgentRun", (FakeAgentRun,), {"script": script}))
    return script


# --- worker ---------------------------------------------------------------------------------------


@pytest.fixture
def make_worker(store: JobStore, settings: Settings, agent: AgentScript,
                monkeypatch: pytest.MonkeyPatch) -> Callable[..., worker_mod.Worker]:
    """Build a Worker that uses the fakeredis store and the fake agent; kwargs override Settings fields."""

    def factory(**settings_update: Any) -> worker_mod.Worker:
        s = settings.model_copy(update=settings_update) if settings_update else settings
        monkeypatch.setattr(worker_mod, "get_settings", lambda: s)
        # Swapped before Worker() runs, so no client for settings.redis_url is ever created.
        monkeypatch.setattr(worker_mod, "JobStore", lambda url: store)
        return worker_mod.Worker()

    return factory


@pytest.fixture
def worker(make_worker: Callable[..., worker_mod.Worker]) -> worker_mod.Worker:
    return make_worker()


class RunPrereqs:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.claims: list[str | None] = []


@pytest.fixture
def run_prereqs(monkeypatch: pytest.MonkeyPatch, store: JobStore) -> RunPrereqs:
    """Let Worker.run() start offline: no ffmpeg check, no profile copy, and a claim that yields."""
    prereqs = RunPrereqs()
    monkeypatch.setattr(worker_mod, "require_ffmpeg", lambda: prereqs.calls.append("require_ffmpeg"))
    monkeypatch.setattr(worker_mod, "ensure_profile_installed",
                        lambda s: prereqs.calls.append(("ensure_profile_installed", s)))
    claim = store.claim_next

    async def claim_next(timeout: float = 5.0, worker_id: str | None = None) -> str | None:
        # fakeredis answers BLMOVE on an empty list at once and without yielding to the event loop, so
        # the worker's claim loop would spin forever. Real Redis blocks for `timeout`; emulate a short block.
        job_id = await claim(timeout=timeout, worker_id=worker_id)
        prereqs.claims.append(job_id)
        if job_id is None:
            await asyncio.sleep(0.01)
        return job_id

    monkeypatch.setattr(store, "claim_next", claim_next)
    return prereqs

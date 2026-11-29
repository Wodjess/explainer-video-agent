"""Runs one video job through the DeepSeek Harness agent.

Each job gets its own harness runtime process (the bundled ``dsh`` binary,
launched by the Python SDK with the ``video-agent`` profile). That process in
turn launches ``app.mcp_server`` as its MCP tool server, so stopping a job is
simply closing its runtime: the SDK wire has no per-session cancel, and closing
the process also tears down the tool server and any tool call in flight.
"""

from __future__ import annotations

import asyncio
import filecmp
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepseek_harness import DeepSeekHarness

from .config import PROJECT_ROOT, Settings, env_file_path
from .prompts import agent_nudge_prompt, agent_system_prompt, agent_task_prompt
from .store import JobStore

log = logging.getLogger("video_agent.harness")

PROFILE_NAME = "video-agent"
PROFILE_SOURCE = PROJECT_ROOT / "harness" / "profiles" / PROFILE_NAME
MAX_EVENT_LOG_BYTES = 5_000_000
MAX_EVENT_FIELD_CHARS = 4_000
MAX_EVENT_LIST_ITEMS = 200
MAX_EVENT_LINE_CHARS = 200_000


def ensure_profile_installed(settings: Settings) -> Path:
    """Copy the repo's profile into ``$DSH_HOME/profiles`` when it changed."""
    target = settings.dsh_home / "profiles" / PROFILE_NAME
    target.mkdir(parents=True, exist_ok=True)
    for src in PROFILE_SOURCE.iterdir():
        if src.is_file():
            dst = target / src.name
            if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
                shutil.copy2(src, dst)
    return target


def runtime_env(settings: Settings, job_id: str) -> dict[str, str]:
    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured (env.env)")
    return {
        "OPENROUTER_API_KEY": key,
        "OPENROUTER_BASE_URL": settings.openrouter_base_url,
        "VIDEO_JOB_ID": job_id,
        "VIDEO_AGENT_PYTHON": sys.executable,
        "VIDEO_AGENT_ROOT": str(PROJECT_ROOT),
        "VIDEO_AGENT_ENV_FILE": str(env_file_path()),
        "VIDEO_AGENT_SYSTEM_PROMPT": agent_system_prompt(settings),
        "VIDEO_TOOL_TIMEOUT_MS": str(30 * 60 * 1000),
        "VIDEO_AGENT_SETTINGS": settings.model_dump_json(exclude={"openrouter_api_key"}),
    }


@dataclass(slots=True)
class RunOutcome:
    video_ready: bool
    cancelled: bool
    timed_out: bool
    error: str | None
    final_response: str
    turns: int


def _shrink(value: Any, limit: int = MAX_EVENT_FIELD_CHARS) -> Any:
    """Shorten long strings (and long lists) inside a JSON-like value, keeping it valid JSON."""
    if isinstance(value, str):
        return value if len(value) <= limit else f"{value[:limit]}… [+{len(value) - limit} chars]"
    if isinstance(value, dict):
        return {str(key): _shrink(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_shrink(item, limit) for item in value[:MAX_EVENT_LIST_ITEMS]]
        if len(value) > MAX_EVENT_LIST_ITEMS:
            items.append(f"… [+{len(value) - MAX_EVENT_LIST_ITEMS} items]")
        return items
    return value


class _EventLog:
    """Appends harness notifications to ``harness_events.jsonl`` for debugging (one valid JSON per line)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.written = 0

    def __call__(self, notification: Any) -> None:
        if self.written > MAX_EVENT_LOG_BYTES:
            return
        try:
            record = {"t": time.time(), "method": notification.method, "payload": _shrink(notification.payload)}
            line = json.dumps(record, default=lambda o: _shrink(str(o)), ensure_ascii=False)
            if len(line) > MAX_EVENT_LINE_CHARS:  # many medium fields: keep a valid stub instead
                line = json.dumps({"t": record["t"], "method": record["method"], "truncated": True,
                                   "chars": len(line)})
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self.written += len(line) + 1
        except Exception as exc:  # debugging aid only; never break the run
            log.debug("could not log notification: %s", exc)


def _save_runtime_stderr(harness: DeepSeekHarness, path: Path) -> None:
    """Persist the runtime's recent stderr (the SDK keeps the last 400 lines in memory) for debugging."""
    lines = getattr(getattr(harness, "client", None), "_stderr_lines", None)
    if not lines:
        return
    try:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        log.debug("could not save runtime stderr: %s", exc)


class AgentRun:
    def __init__(self, settings: Settings, store: JobStore, job_id: str, prompt: str, run_no: int) -> None:
        self.settings = settings
        self.store = store
        self.job_id = job_id
        self.prompt = prompt
        self.run_no = run_no
        self.job_dir = settings.job_dir(job_id)
        self._harness: DeepSeekHarness | None = None
        self._harness_closed = False
        self._stop_reason: str | None = None
        self._closed = asyncio.Event()

    async def _close_harness(self) -> None:
        """Close the runtime (idempotent); also ends its MCP tool server and any call in flight."""
        harness = self._harness
        if harness is not None and not self._harness_closed:
            self._harness_closed = True
            await asyncio.to_thread(harness.close)
        self._closed.set()

    async def stop(self, reason: str) -> None:
        if self._stop_reason is None:
            self._stop_reason = reason
            log.info("job %s: stopping agent (%s)", self.job_id, reason)
            await self._close_harness()

    async def _watch(self, deadline: float) -> None:
        while not self._closed.is_set():
            if await self.store.is_cancelled(self.job_id):
                await self.stop("cancelled")
                return
            if time.monotonic() > deadline:
                await self.stop("timeout")
                return
            await asyncio.sleep(1.0)

    async def _video_ready(self) -> bool:
        job = await self.store.get(self.job_id)
        return bool(job and job.video_path and Path(job.video_path).is_file())

    async def execute(self) -> RunOutcome:
        if self._stop_reason is not None:  # stopped before the agent was even launched
            return RunOutcome(video_ready=False, cancelled=self._stop_reason == "cancelled",
                              timed_out=self._stop_reason == "timeout", error=None, final_response="", turns=0)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        ensure_profile_installed(self.settings)
        events = _EventLog(self.job_dir / "harness_events.jsonl")
        harness = DeepSeekHarness(
            dsh_home=str(self.settings.dsh_home),
            cwd=str(self.job_dir),
            profile=PROFILE_NAME,
            provider=self.settings.agent_provider,
            model=self.settings.agent_model,
            reasoning_effort=self.settings.agent_reasoning_effort,
            env=runtime_env(self.settings, self.job_id),
            initialize_timeout_seconds=120,
            shutdown_timeout_seconds=5,
        )
        self._harness = harness
        watcher = asyncio.create_task(self._watch(time.monotonic() + self.settings.job_timeout_seconds))
        final_response, turns, error = "", 0, None
        try:
            await asyncio.to_thread(harness.start)
            if self._stop_reason is not None:  # stop() arrived while the runtime was starting
                raise RuntimeError(f"stopped during start-up ({self._stop_reason})")
            session = harness.start_session(f"job-{self.job_id}-{self.run_no}")
            task = agent_task_prompt(self.prompt)
            if self.run_no > 1 and await self.store.assets(self.job_id):
                task += ("\n\nThis job was restarted: assets generated by the previous attempt still exist. "
                         "Call mcp__video__list_assets first and reuse them where they fit.")
            message = task
            while True:
                turns += 1
                result = await asyncio.to_thread(session.run, message, on_notification=events)
                final_response = result.final_response
                log.info("job %s: agent turn %d finished: %s", self.job_id, turns, result.finish_reason)
                if await self._video_ready():
                    break
                if turns > self.settings.max_agent_nudges:
                    error = "The agent stopped without producing a finished video"
                    break
                reason = (f"the last turn ended with '{result.finish_reason}'."
                          if result.finish_reason not in (None, "completed")
                          else "finalize_video has not completed successfully.")
                await self.store.add_event(self.job_id, f"Agent stopped early ({reason}); nudging it to continue", None)
                message = agent_nudge_prompt(reason)
        except Exception as exc:  # transport closed by stop(), provider failure, ...
            if self._stop_reason is None:
                error = f"{type(exc).__name__}: {exc}"
                log.exception("job %s: harness run failed", self.job_id)
        finally:
            watcher.cancel()
            await self._close_harness()  # idempotent: also covers a stop() that came before the runtime existed
            _save_runtime_stderr(harness, self.job_dir / "harness_stderr.log")

        # A finished render counts unless the user explicitly stopped the job.
        video_ready = self._stop_reason != "cancelled" and await self._video_ready()
        return RunOutcome(
            video_ready=video_ready,
            cancelled=self._stop_reason == "cancelled",
            timed_out=self._stop_reason == "timeout",
            error=None if video_ready else error,
            final_response=final_response,
            turns=turns,
        )

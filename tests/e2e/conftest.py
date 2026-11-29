"""Fixtures for the offline end-to-end suite.

How isolation from real services is guaranteed (each point is asserted before a
worker or API is started, see ``E2EEnv.check_isolation``):

* Redis: a private ``redis-server`` per test on a random 127.0.0.1 port (never
  6379), persistence off, working dir inside ``tmp_path``, stopped through its own
  Popen handle. Nothing ever connects to the live Redis or flushes anything.
* Files: ``DATA_DIR`` is the test's ``tmp_path`` (jobs, assets, ``dsh_home``);
  the project's ``data/`` directory is never written.
* Settings: every ``Settings`` field is cleared from the environment and only the
  values below are set; ``VIDEO_AGENT_ENV_FILE`` points at a temp file holding just
  ``OPENROUTER_API_KEY=test-key``, so ``env.env`` is never read.
* OpenRouter: ``OPENROUTER_BASE_URL`` (harness runtime) and ``openrouter_base_url``
  in ``VIDEO_AGENT_SETTINGS`` (tool server) point at the local fake; after a run the
  tests check that every request reached the fake with the test key and that
  "openrouter.ai" appears nowhere in the runtime/tool-server stderr, the harness
  events or the session logs. Proxy variables are removed from the environment
  (a proxy triggers a known bug, see ``test_pipeline_behind_http_proxy``), except
  when a test routes external traffic to the recording ``TrapProxy`` on purpose.
* API: in-process through ``httpx.ASGITransport`` (no port is opened); the worker
  runs in-process as an asyncio task.
* Processes: harness processes are looked up only in this test's own process tree
  (runtimes that are children of this pytest process, tool servers whose parent is
  one of them or orphans of parent 1) and must also carry this test's ``tmp_path``
  in their environment (``ps -E``: ``DSH_HOME=<tmp_path>/dsh_home`` for the runtime,
  ``DATA_DIR``/``VIDEO_AGENT_SETTINGS`` for the tool server). Only such PIDs are
  ever signalled, and only as a last-resort cleanup; nothing is killed by name.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest

from .fake_openrouter import TEST_API_KEY, FakeOpenRouter, TrapProxy

LIVE_REDIS_PORT = 6379
TERMINAL_STATUSES = frozenset({"Complete", "Stopped", "Failed"})
RUNTIME_PROCESS = "deepseek-harness-sdk-runtime"
TOOL_SERVER_PROCESS = "app.mcp_server"
REQUIRED_EXECUTABLES = ("redis-server", "ffmpeg", "ffprobe", "ps")
LOOPBACK_NO_PROXY = "127.0.0.1,localhost"
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy",
                   "no_proxy", "NODE_USE_ENV_PROXY")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "e2e: offline end-to-end pipeline test (real harness runtime, fake OpenRouter, private Redis)")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"e2e_report_{report.when}", report)


# ----------------------------------------------------------------------------
# session-wide helpers: requirements, fake OpenRouter, trap proxy
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def e2e_requirements() -> None:
    missing = [name for name in REQUIRED_EXECUTABLES if shutil.which(name) is None]
    if missing:
        pytest.skip(f"the e2e suite needs {', '.join(missing)} on PATH")
    try:
        from deepseek_harness_runtime import resolve_bundled_launch_args

        resolve_bundled_launch_args("exe")
    except Exception as exc:  # pragma: no cover - depends on the installed wheel
        pytest.skip(f"the bundled DeepSeek Harness runtime is unavailable: {exc}")
    from app.config import Settings

    # The worker refuses to start without these project assets (it raises SystemExit).
    for name in ("voice_sample_path", "background_music_path"):
        path = Settings.model_fields[name].default
        if not Path(path).is_file():
            pytest.skip(f"the e2e suite needs the project's {name.replace('_', ' ')}: {path}")


@pytest.fixture(scope="session")
def fake_openrouter(e2e_requirements, tmp_path_factory: pytest.TempPathFactory) -> Iterator[FakeOpenRouter]:
    fake = FakeOpenRouter(media_dir=tmp_path_factory.mktemp("fake_media"),
                          debug_dir=tmp_path_factory.mktemp("fake_debug"))
    fake.start()
    try:
        yield fake
    finally:
        fake.stop()


@pytest.fixture(scope="session")
def trap_proxy(e2e_requirements) -> Iterator[TrapProxy]:
    trap = TrapProxy()
    trap.start()
    try:
        yield trap
    finally:
        trap.stop()


# ----------------------------------------------------------------------------
# private redis-server, one per test
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class PrivateRedis:
    port: int
    proc: subprocess.Popen
    workdir: Path

    @property
    def url(self) -> str:
        return f"redis://127.0.0.1:{self.port}/0"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _redis_ping(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5) as sock:
            sock.sendall(b"PING\r\n")
            return sock.recv(64).startswith(b"+PONG")
    except OSError:
        return False


def _stop_process(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)


@pytest.fixture
def private_redis(e2e_requirements, tmp_path: Path) -> Iterator[PrivateRedis]:
    workdir = tmp_path / "redis"
    workdir.mkdir()
    for _ in range(5):
        port = _free_port()
        if port == LIVE_REDIS_PORT:
            continue
        with (workdir / f"redis-{port}.log").open("wb") as log:
            proc = subprocess.Popen(
                ["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no",
                 "--dir", str(workdir), "--protected-mode", "yes", "--daemonize", "no"],
                cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and proc.poll() is None and not _redis_ping(port):
            time.sleep(0.05)
        if proc.poll() is None and _redis_ping(port):
            try:
                yield PrivateRedis(port, proc, workdir)
            finally:
                _stop_process(proc)
            return
        _stop_process(proc)
    pytest.fail(f"could not start a private redis-server (logs in {workdir})")


# ----------------------------------------------------------------------------
# process inspection (scoped to this test's tmp_path)
# ----------------------------------------------------------------------------
def _ps_rows() -> list[tuple[int, int, str, str]]:
    out = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,stat=,command="], capture_output=True, text=True,
                         timeout=20).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2], parts[3]))
    return rows


def _process_environment(pid: int) -> str:
    """Environment of a process (``/proc/<pid>/environ`` on Linux, ``ps -E`` on macOS); empty if unreadable."""
    proc_environ = Path(f"/proc/{pid}/environ")
    try:
        if proc_environ.exists():
            return proc_environ.read_bytes().replace(b"\0", b"\n").decode(errors="replace")
        return subprocess.run(["ps", "-E", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True,
                              text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _tail(path: Path, lines: int, width: int = 600) -> list[str]:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [f"({path} not found)"]
    return [line[:width] + ("..." if len(line) > width else "") for line in content[-lines:]]


# ----------------------------------------------------------------------------
# the per-test environment
# ----------------------------------------------------------------------------
@dataclass
class E2EEnv:
    tmp_path: Path
    fake: FakeOpenRouter
    trap: TrapProxy
    redis: PrivateRedis
    env_file: Path
    stderr_log: Path
    settings: Any = None
    client: httpx.AsyncClient | None = None
    worker: Any = None
    worker_task: asyncio.Task | None = None
    runtime_pids: list[int] = field(default_factory=list)
    job_ids: list[str] = field(default_factory=list)
    snapshots: dict[str, list[tuple[float, str, str | None, str | None]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    monkeypatch: pytest.MonkeyPatch | None = None

    # -- isolation -------------------------------------------------------------------
    def route_external_traffic_to_trap(self) -> None:
        """Set HTTP(S)_PROXY to the trap proxy (loopback stays direct); call before ``start_worker``."""
        for name, value in _trap_proxy_env(self.trap).items():
            self.monkeypatch.setenv(name, value)

    def openrouter_ai_mentions(self) -> list[str]:
        """Lines of the runtime/tool-server stderr, harness events and session logs naming openrouter.ai.

        The only legitimate mention is the default in the copied profile (cordis.patch.yml), which is not
        scanned. A component that tried to reach the real OpenRouter would log the host here.
        """
        files = [self.stderr_log, *self.tmp_path.glob("jobs/*/harness_events.jsonl"),
                 *(self.tmp_path / "dsh_home").glob("sessions/**/*.jsonl"),
                 *(self.tmp_path / "dsh_home").glob("logs/**/*")]
        hits = []
        for path in files:
            if path.is_file():
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "openrouter.ai" in line:
                        hits.append(f"{path.name}: {line[:300]}")
        return hits

    def check_isolation(self) -> None:
        """Fail before anything starts unless every service points at this test's private copies."""
        from app.config import Settings, env_file_path
        from app.harness_runner import runtime_env

        s = self.settings
        redis_port = urlsplit(s.redis_url).port
        assert redis_port == self.redis.port and redis_port != LIVE_REDIS_PORT, s.redis_url
        assert urlsplit(s.redis_url).hostname == "127.0.0.1", s.redis_url
        assert Path(s.data_dir) == self.tmp_path and s.dsh_home == self.tmp_path / "dsh_home", s.data_dir
        assert s.openrouter_base_url == self.fake.base_url, s.openrouter_base_url
        assert s.openrouter_api_key.get_secret_value() == TEST_API_KEY, "settings did not take the test key"
        assert env_file_path() == self.env_file
        assert self.env_file.read_text().strip() == f"OPENROUTER_API_KEY={TEST_API_KEY}"

        # What the worker hands to the harness runtime and, through it, to the tool server.
        env = runtime_env(s, "isolation-check")
        assert env["OPENROUTER_BASE_URL"] == self.fake.base_url
        assert env["OPENROUTER_API_KEY"] == TEST_API_KEY
        assert env["VIDEO_AGENT_ENV_FILE"] == str(self.env_file)
        tool_settings = json.loads(env["VIDEO_AGENT_SETTINGS"])
        assert tool_settings["openrouter_base_url"] == self.fake.base_url
        assert tool_settings["redis_url"] == self.redis.url
        assert tool_settings["data_dir"] == str(self.tmp_path)
        assert "openrouter.ai" not in env["VIDEO_AGENT_SETTINGS"]
        # Exactly how app.mcp_server builds its settings from that JSON and the env file.
        tool_side = Settings(_env_file=self.env_file, **tool_settings)
        assert tool_side.openrouter_base_url == self.fake.base_url
        assert tool_side.openrouter_api_key.get_secret_value() == TEST_API_KEY
        assert urlsplit(tool_side.redis_url).port == self.redis.port

    @staticmethod
    def _store_port(store: Any) -> int | None:
        return store.redis.connection_pool.connection_kwargs.get("port")

    # -- API helpers -------------------------------------------------------------------
    async def create(self, prompt: str) -> dict[str, Any]:
        resp = await self.client.post("/CreateAVideo", json={"prompt": prompt})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        self.job_ids.append(body["video_id"])
        self._remember(body["video_id"], body["status"], None, None)
        return body

    async def status(self, video_id: str, events: int = 100) -> dict[str, Any]:
        resp = await self.client.get("/GetAStatus", params={"video_id": video_id, "events": events})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        self._remember(video_id, body["status"], body.get("stage"), body.get("stage_detail"))
        return body

    def _remember(self, video_id: str, status: str, stage: str | None, detail: str | None) -> None:
        history = self.snapshots.setdefault(video_id, [])
        if not history or history[-1][1:] != (status, stage, detail):
            history.append((time.monotonic(), status, stage, detail))

    async def wait_for(self, video_id: str, predicate: Callable[[dict[str, Any]], bool], *, timeout: float,
                       what: str, interval: float = 0.2) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            body = await self.status(video_id)
            if predicate(body):
                return body
            if self.worker_task is not None and self.worker_task.done():
                exc = self.worker_task.exception() if not self.worker_task.cancelled() else None
                pytest.fail(f"the worker stopped while waiting for {what}: {exc!r}")
            if time.monotonic() > deadline:
                pytest.fail(f"timed out after {timeout:.0f}s waiting for {what}; last status: "
                            f"{body['status']} / {body.get('stage')} / {body.get('stage_detail')}")
            await asyncio.sleep(interval)

    def statuses_seen(self, video_id: str) -> list[str]:
        seen: list[str] = []
        for _, status, _, _ in self.snapshots.get(video_id, []):
            if not seen or seen[-1] != status:
                seen.append(status)
        return seen

    def stages_seen(self, video_id: str) -> set[str]:
        return {stage for _, _, stage, _ in self.snapshots.get(video_id, []) if stage}

    def job_dir(self, video_id: str) -> Path:
        return self.settings.job_dir(video_id)

    # -- worker ------------------------------------------------------------------------
    async def start_worker(self) -> None:
        from app.worker import Worker

        worker = Worker()
        port = self._store_port(worker.store)
        assert port == self.redis.port and port != LIVE_REDIS_PORT, f"worker would use Redis port {port}"
        assert worker.settings is self.settings
        self.worker = worker
        self.worker_task = asyncio.create_task(worker.run(), name="e2e-worker")

    async def stop_worker(self, timeout: float = 60.0) -> None:
        task, self.worker_task = self.worker_task, None
        if task is None:
            return
        self.worker.shutting_down.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            self.notes.append(f"worker did not stop within {timeout:.0f}s; cancelled it")
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        except Exception as exc:
            self.notes.append(f"worker exited with {exc!r}")

    # -- processes ---------------------------------------------------------------------
    def own_processes(self) -> dict[str, list[int]]:
        """Live harness runtimes and tool servers started by this test.

        Candidates come from this test's own process tree: runtimes that are children of this
        pytest process (or whose PID the SDK reported), tool servers whose parent is one of them or
        that were orphaned (parent 1). Each candidate must also carry this test's tmp_path in its
        environment (``ps -E``): DSH_HOME for the runtime, DATA_DIR/VIDEO_AGENT_SETTINGS for the tool
        server. Other processes with the same names (e.g. a live pipeline) are never matched.
        """
        marker = str(self.tmp_path)
        rows = [row for row in _ps_rows() if not row[2].startswith("Z")]  # zombies have exited
        runtimes = [pid for pid, ppid, _, command in rows
                    if RUNTIME_PROCESS in command and "--profile" in command
                    and (pid in self.runtime_pids or ppid == os.getpid())]
        parents = set(runtimes) | set(self.runtime_pids) | {1}
        tool_servers = [pid for pid, ppid, _, command in rows if TOOL_SERVER_PROCESS in command and ppid in parents]
        return {"runtime": [pid for pid in runtimes if marker in _process_environment(pid)],
                "tool_server": [pid for pid in tool_servers if marker in _process_environment(pid)]}

    def alive(self, pids: list[int]) -> list[int]:
        live = {pid for pid, _, stat, _ in _ps_rows() if not stat.startswith("Z")}
        return [pid for pid in pids if pid in live]

    async def wait_for_exit(self, pids: list[int], timeout: float) -> list[int]:
        deadline = time.monotonic() + timeout
        remaining = self.alive(pids)
        while remaining and time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            remaining = self.alive(remaining)
        return remaining

    def terminate_own_processes(self) -> list[int]:
        """Last-resort cleanup: signal only processes whose environment carries this test's tmp_path."""
        signalled: list[int] = []
        procs = self.own_processes()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in procs["tool_server"] + procs["runtime"]:
                if str(self.tmp_path) not in _process_environment(pid):  # re-check right before signalling
                    continue
                try:
                    os.kill(pid, sig)
                    if pid not in signalled:
                        signalled.append(pid)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and self.alive(procs["tool_server"] + procs["runtime"]):
                time.sleep(0.1)
            procs = self.own_processes()
            if not procs["tool_server"] and not procs["runtime"]:
                break
        return signalled

    # -- diagnostics -------------------------------------------------------------------
    async def diagnostics(self) -> str:
        lines = ["", "=" * 30 + " e2e diagnostics " + "=" * 30]
        lines += [f"note: {n}" for n in self.notes]
        lines += ["--- fake OpenRouter request log (tail) ---", self.fake.log_tail(60)]
        lines += [f"--- trap proxy hits: {self.trap.hits() or 'none'}"]
        for video_id in self.job_ids:
            try:
                body = await self.status(video_id)
            except Exception as exc:  # the store may already be closed
                body = {"status": f"unavailable ({exc!r})"}
            lines.append(f"--- job {video_id}: status={body.get('status')} stage={body.get('stage')} "
                         f"error={body.get('error')!r}")
            for event in body.get("recent_events") or []:
                lines.append(f"    {event.get('at')} [{event.get('stage')}] {event.get('message')}")
            polled = [f"{s}/{st}" for _, s, st, _ in self.snapshots.get(video_id, [])]
            lines.append("    polled: " + " -> ".join(polled))
            events_file = self.job_dir(video_id) / "harness_events.jsonl"
            lines.append(f"--- {events_file} (tail) ---")
            lines += ["    " + line for line in _tail(events_file, 12, 400)]
        lines.append(f"--- harness runtime stderr {self.stderr_log} (tail) ---")
        lines += ["    " + line for line in _tail(self.stderr_log, 60, 400)]
        try:
            lines.append(f"--- own harness processes: {self.own_processes()}")
        except Exception as exc:
            lines.append(f"--- own harness processes: unavailable ({exc!r})")
        return "\n".join(lines)


def _stderr_tee(env: E2EEnv) -> Callable[[Any], None]:
    """Replacement for HarnessClient._stderr_loop that also appends the runtime's stderr to a file.

    It keeps the SDK's own behaviour (the in-memory tail used in its error messages) and records
    the runtime PID this test started.
    """

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        env.runtime_pids.append(proc.pid)
        with env.stderr_log.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(f"----- runtime pid {proc.pid} started {time.strftime('%H:%M:%S')} -----\n")
            fh.flush()
            for line in proc.stderr:
                self._stderr_lines.append(line.rstrip())
                fh.write(line)
                fh.flush()

    return _stderr_loop


def _settings_env(env: E2EEnv) -> dict[str, str]:
    return {
        # where everything lives
        "VIDEO_AGENT_ENV_FILE": str(env.env_file),
        "OPENROUTER_API_KEY": TEST_API_KEY,
        "OPENROUTER_BASE_URL": env.fake.base_url,
        "REDIS_URL": env.redis.url,
        "DATA_DIR": str(env.tmp_path),
        # small, fast media
        "OUTPUT_WIDTH": "640",
        "OUTPUT_HEIGHT": "360",
        "VIDEO_RESOLUTION": "480p",
        "WORKER_CONCURRENCY": "2",
        # modest budgets so a misbehaving loop ends quickly
        "JOB_TIMEOUT_SECONDS": "300",
        "HTTP_TIMEOUT_SECONDS": "60",
        "MAX_VIDEO_SEGMENTS": "4",
        "MAX_PHOTOS": "3",
        "MAX_TOOL_CALLS_PER_JOB": "12",
        "MAX_JUDGE_ATTEMPTS_PER_ASSET": "2",
        "MAX_JUDGE_CYCLES_PER_JOB": "10",
        "MAX_SEGMENT_SECONDS": "6",
        "MAX_AGENT_NUDGES": "1",
    }


def _trap_proxy_env(trap: TrapProxy) -> dict[str, str]:
    """Send every proxy-aware client's non-loopback traffic to the recording trap proxy."""
    env = {name: trap.url for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                                       "all_proxy")}
    env.update(NO_PROXY=LOOPBACK_NO_PROXY, no_proxy=LOOPBACK_NO_PROXY, NODE_USE_ENV_PROXY="1")
    return env


@pytest.fixture
async def e2e(request: pytest.FixtureRequest, tmp_path: Path, fake_openrouter: FakeOpenRouter,
              trap_proxy: TrapProxy, private_redis: PrivateRedis) -> AsyncIterator[E2EEnv]:
    from deepseek_harness.client import HarnessClient

    from app.config import Settings, get_settings
    from app.main import app

    fake_openrouter.reset()
    trap_proxy.clear()
    env_file = tmp_path / "test.env"
    env_file.write_text(f"OPENROUTER_API_KEY={TEST_API_KEY}\n")
    env = E2EEnv(tmp_path=tmp_path, fake=fake_openrouter, trap=trap_proxy, redis=private_redis, env_file=env_file,
                 stderr_log=tmp_path / "harness_stderr.log")
    app_logger = logging.getLogger("video_agent")
    previous_level = app_logger.level

    with pytest.MonkeyPatch.context() as mp:
        # Settings come from these variables only (plus defaults), never from the caller's shell.
        for name in Settings.model_fields:
            mp.delenv(name.upper(), raising=False)
            mp.delenv(name, raising=False)
        for name in ("DSH_HOME", "DSH_RUNTIME_MODE", "VIDEO_AGENT_SETTINGS", "VIDEO_JOB_ID",
                     "VIDEO_AGENT_SYSTEM_PROMPT", *PROXY_VARIABLES):
            mp.delenv(name, raising=False)
        for name, value in _settings_env(env).items():
            mp.setenv(name, value)
        env.monkeypatch = mp
        # Private SDK hook (deepseek-harness-sdk 0.2.2rc2); if a later SDK renames it, only the stderr
        # copy is lost: own_processes() still finds the runtime as a child of this process.
        mp.setattr(HarnessClient, "_stderr_loop", _stderr_tee(env), raising=False)
        app_logger.setLevel(logging.INFO)
        get_settings.cache_clear()
        try:
            env.settings = get_settings()
            env.check_isolation()
            async with app.router.lifespan_context(app):
                port = E2EEnv._store_port(app.state.store)
                assert port == private_redis.port and port != LIVE_REDIS_PORT, f"API would use Redis port {port}"
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://e2e.test", timeout=60) as client:
                    env.client = client
                    try:
                        yield env
                    finally:
                        fake_openrouter.dump(tmp_path / "fake_openrouter_log.json")
                        report = getattr(request.node, "e2e_report_call", None)
                        if report is not None and report.failed:
                            print(await env.diagnostics())
                            print(f"full fake OpenRouter log: {tmp_path / 'fake_openrouter_log.json'}")
                        await env.stop_worker()
                        leftovers = await env.wait_for_exit(sum(env.own_processes().values(), []), timeout=10)
                        if leftovers:
                            killed = env.terminate_own_processes()
                            print(f"e2e cleanup: terminated leftover harness processes {killed}")
        finally:
            app_logger.setLevel(previous_level)
            get_settings.cache_clear()

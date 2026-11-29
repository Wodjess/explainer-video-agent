"""Tests for app/worker.py: Worker.process(), _maintenance() and run(), with fakeredis and a fake AgentRun."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

import app.worker as worker_mod
from app.harness_runner import RunOutcome
from app.schemas import JobStatus
from app.store import PROCESSING_KEY, QUEUE_KEY, events_key, job_key

PROMPT = "Explain how tides work"


def outcome(**fields) -> RunOutcome:
    values = {"video_ready": False, "cancelled": False, "timed_out": False, "error": None,
              "final_response": "", "turns": 1}
    values.update(fields)
    return RunOutcome(**values)


async def claim(store, worker, prompt: str = PROMPT) -> str:
    """Queue a job and claim it with a slot held, the way Worker.run() hands it to process()."""
    job = await store.create_job(prompt)
    assert await store.claim_next(timeout=0.1) == job.id
    await worker.slots.acquire()
    return job.id


async def processing(store) -> list[str]:
    return await store.redis.lrange(PROCESSING_KEY, 0, -1)


async def queue(store) -> list[str]:
    return await store.redis.lrange(QUEUE_KEY, 0, -1)


async def last_event(store, job_id: str) -> str:
    return (await store.events(job_id, limit=1))[0]["message"]


async def wait_until(condition, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        result = condition()
        if inspect.isawaitable(result):
            result = await result
        if result:
            return
        if loop.time() > deadline:
            raise AssertionError(f"condition not met within {timeout}s")
        await asyncio.sleep(0.005)


async def stale_heartbeat(store, job_id: str) -> None:
    await store.redis.hset(job_key(job_id), "heartbeat", f"{time.time() - 600:.0f}")


async def finish_run(task: asyncio.Task, worker, agent, grace: float = 2.0) -> bool:
    """Request shutdown and wait for Worker.run(); returns whether it returned within `grace` seconds.

    Fake agents still running after that are released, so nothing outlives the test.
    """
    worker.shutting_down.set()
    await asyncio.wait({task}, timeout=grace)
    exited = task.done()
    if not exited:
        for run in agent.runs:
            run.stopped.set()
        await asyncio.wait({task}, timeout=2)
    task.result()  # re-raise whatever run() raised
    return exited


# --- construction --------------------------------------------------------------------------------------


async def test_worker_takes_store_and_slots_from_settings(settings, store, monkeypatch):
    urls = []
    monkeypatch.setattr(worker_mod, "get_settings", lambda: settings.model_copy(update={"worker_concurrency": 3}))
    monkeypatch.setattr(worker_mod, "JobStore", lambda url: urls.append(url) or store)
    worker = worker_mod.Worker()
    assert urls == [settings.redis_url]
    assert worker.store is store
    host, pid, suffix = worker.worker_id.rsplit(":", 2)
    assert host and pid == str(os.getpid()) and len(suffix) == 6
    for _ in range(3):
        assert not worker.slots.locked()
        await worker.slots.acquire()
    assert worker.slots.locked()
    assert worker.running == {} and not worker.shutting_down.is_set()


# --- process(): outcomes -------------------------------------------------------------------------------


async def test_ready_video_completes_the_job(worker, agent, store):
    job_id = await claim(store, worker)
    agent.outcome = outcome(video_ready=True, final_response="All done", turns=3)
    await worker.process(job_id)

    job = await store.get(job_id)
    assert job.status is JobStatus.COMPLETE
    assert job.stage_detail == "Video is ready to download"
    assert job.error is None and job.finished_at is not None
    assert await last_event(store, job_id) == "Video is ready to download"

    [run] = agent.runs
    assert run.settings is worker.settings and run.store is store
    assert (run.job_id, run.prompt, run.run_no) == (job_id, PROMPT, 1)
    # mark_started ran before the agent did.
    assert run.job_at_start.status is JobStatus.GENERATING
    assert run.job_at_start.started_at is not None
    # The worker heartbeats the job as soon as it takes it.
    assert await store.redis.hget(job_key(job_id), "worker") == worker.worker_id
    assert abs(time.time() - float(await store.redis.hget(job_key(job_id), "heartbeat"))) < 2
    assert await processing(store) == []
    assert worker.running == {}


@pytest.mark.parametrize(
    ("result", "status", "error", "event"),
    [
        pytest.param(outcome(cancelled=True), JobStatus.STOPPED, None, "Stopped by the user", id="cancelled"),
        pytest.param(outcome(timed_out=True), JobStatus.FAILED, "Timed out after 60s", "Timed out after 60s",
                     id="timed-out"),
        pytest.param(outcome(error="The agent stopped without producing a finished video"), JobStatus.FAILED,
                     "The agent stopped without producing a finished video",
                     "The agent stopped without producing a finished video", id="error"),
        pytest.param(outcome(), JobStatus.FAILED, "Unknown failure", "Unknown failure", id="no-error-message"),
    ],
)
async def test_unsuccessful_outcomes_finish_the_job(worker, agent, store, result, status, error, event):
    job_id = await claim(store, worker)
    agent.outcome = result
    await worker.process(job_id)

    job = await store.get(job_id)
    assert job.status is status
    assert job.error == error
    assert job.finished_at is not None
    assert await last_event(store, job_id) == event
    if status is JobStatus.STOPPED:
        assert job.stage_detail == "Stopped by the user"
    assert await processing(store) == []
    assert worker.running == {}


async def test_exception_inside_execute_fails_the_job_with_worker_error(worker, agent, store):
    job_id = await claim(store, worker)
    agent.raises = RuntimeError("harness transport closed")
    await worker.process(job_id)  # does not raise

    job = await store.get(job_id)
    assert job.status is JobStatus.FAILED
    assert job.error == "Worker error: harness transport closed"
    assert await processing(store) == []
    assert worker.running == {}


async def test_agent_is_registered_as_running_only_while_it_executes(worker, agent, store):
    job_id = await claim(store, worker)
    seen = {}

    async def look(run):
        seen["registered"] = worker.running.get(job_id) is run
        return None  # fall back to agent.outcome

    agent.on_execute = look
    await worker.process(job_id)
    assert seen == {"registered": True}
    assert job_id not in worker.running


# --- process(): jobs that must not run -----------------------------------------------------------------


async def test_job_cancelled_before_start_is_stopped_without_running_the_agent(worker, agent, store):
    job_id = await claim(store, worker)
    await store.request_cancel(job_id)
    await worker.process(job_id)

    job = await store.get(job_id)
    assert job.status is JobStatus.STOPPED
    assert job.stage_detail == "Stopped by the user before generation started"
    assert job.started_at is None
    assert agent.runs == []
    assert await store.redis.hget(job_key(job_id), "runs") is None
    assert await processing(store) == []


@pytest.mark.parametrize("final", [JobStatus.COMPLETE, JobStatus.STOPPED, JobStatus.FAILED])
async def test_terminal_job_is_skipped(worker, agent, store, final):
    job_id = await claim(store, worker)
    await store.mark_finished(job_id, final, error="earlier failure" if final is JobStatus.FAILED else None)
    before = await store.get(job_id)
    events_before = await store.events(job_id, limit=100)

    await worker.process(job_id)
    assert agent.runs == []
    assert await store.get(job_id) == before
    assert await store.events(job_id, limit=100) == events_before
    assert await store.redis.hget(job_key(job_id), "runs") is None
    assert await processing(store) == []


async def test_vanished_job_is_skipped_without_writing_to_redis(worker, agent, store):
    ghost = "0123456789abcdef0123456789abcdef"
    await store.redis.lpush(PROCESSING_KEY, ghost)  # claimed, but its record is gone
    await worker.slots.acquire()
    await worker.process(ghost)

    assert agent.runs == []
    assert await processing(store) == []
    assert await store.redis.hgetall(job_key(ghost)) == {}, "process() wrote a partial job record"
    assert await store.redis.llen(events_key(ghost)) == 0


# --- process(): bookkeeping ----------------------------------------------------------------------------


async def test_runs_counter_counts_every_attempt(make_worker, agent, store):
    first = make_worker()
    job_id = await claim(store, first)

    async def interrupted(run):
        first.shutting_down.set()  # the worker is shut down while the agent runs
        return outcome()

    agent.on_execute = interrupted
    await first.process(job_id)
    assert await store.redis.hget(job_key(job_id), "runs") == "1"

    # Shutdown puts the job straight back in the queue; the next worker runs it again.
    assert await queue(store) == [job_id]
    second = make_worker()
    assert await store.claim_next(timeout=0.1) == job_id
    await second.slots.acquire()
    agent.on_execute = None
    agent.outcome = outcome(video_ready=True)
    await second.process(job_id)

    assert [run.run_no for run in agent.runs] == [1, 2]
    assert await store.redis.hget(job_key(job_id), "runs") == "2"
    assert (await store.get(job_id)).status is JobStatus.COMPLETE


@pytest.mark.parametrize("path", ["complete", "failed", "exception", "cancelled-before-start", "terminal",
                                  "shutdown"])
async def test_slot_is_released_on_every_path(make_worker, agent, store, path):
    worker = make_worker(worker_concurrency=1)
    job_id = await claim(store, worker)
    assert worker.slots.locked()
    if path == "failed":
        agent.outcome = outcome(error="nope")
    elif path == "exception":
        agent.raises = RuntimeError("boom")
    elif path == "cancelled-before-start":
        await store.request_cancel(job_id)
    elif path == "terminal":
        await store.mark_finished(job_id, JobStatus.FAILED, error="old")
    elif path == "shutdown":
        async def shut_down(run):
            worker.shutting_down.set()
            return outcome()

        agent.on_execute = shut_down

    await worker.process(job_id)
    assert not worker.slots.locked()
    assert worker.running == {}


async def test_slot_is_returned_even_when_releasing_the_job_fails(make_worker, agent, store, monkeypatch):
    worker = make_worker(worker_concurrency=1)
    job_id = await claim(store, worker)

    async def release_fails(job_id: str) -> None:
        raise RedisConnectionError("Connection closed by server.")

    monkeypatch.setattr(store, "release", release_fails)
    try:
        await worker.process(job_id)
    except RedisConnectionError:
        pass  # whether process() re-raises is beside the point
    assert not worker.slots.locked(), "the worker lost its only slot"


# --- process(): worker shutdown ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [outcome(), outcome(error="RemoteProtocolError: transport closed"), outcome(timed_out=True)],
    ids=["closed-by-shutdown", "error", "timed-out"],
)
async def test_shutdown_requeues_an_unfinished_job_at_once(worker, agent, store, result):
    job_id = await claim(store, worker)

    async def shut_down_mid_run(run):
        worker.shutting_down.set()
        return result

    agent.on_execute = shut_down_mid_run
    await worker.process(job_id)

    job = await store.get(job_id)
    assert job.status is JobStatus.IN_QUEUE
    assert job.finished_at is None and job.error is None
    assert await last_event(store, job_id) == "Re-queued: the worker shut down while generating"
    assert await processing(store) == []
    assert await queue(store) == [job_id]  # at the consuming end: it runs next
    assert await store.redis.hget(job_key(job_id), "heartbeat") is None  # ownership cleared
    assert worker.running == {}


@pytest.mark.parametrize(("result", "final"), [(outcome(video_ready=True), JobStatus.COMPLETE),
                                               (outcome(cancelled=True), JobStatus.STOPPED)],
                         ids=["ready", "cancelled"])
async def test_shutdown_still_records_ready_and_cancelled_outcomes(worker, agent, store, result, final):
    job_id = await claim(store, worker)

    async def shut_down_mid_run(run):
        worker.shutting_down.set()
        return result

    agent.on_execute = shut_down_mid_run
    await worker.process(job_id)
    assert (await store.get(job_id)).status is final
    assert await processing(store) == []  # released even during shutdown
    assert await queue(store) == []
    assert await processing(store) == []
    assert await store.redis.llen(QUEUE_KEY) == 0


# --- _maintenance() ------------------------------------------------------------------------------------


async def test_maintenance_refreshes_running_jobs_and_requeues_orphans(worker, store):
    mine = await store.create_job("running in this worker")
    orphan = await store.create_job("claimed by a dead worker")
    other = await store.create_job("running in another live worker")
    for job in (mine, orphan, other):
        assert await store.claim_next(timeout=0.1) == job.id
        await store.mark_started(job.id)
    waiting = await store.create_job("still waiting")
    old = f"{time.time() - 600:.0f}"
    await store.redis.hset(job_key(mine.id), mapping={"worker": worker.worker_id, "heartbeat": old})
    await store.redis.hset(job_key(orphan.id), mapping={"worker": "dead-worker", "heartbeat": old})
    await store.heartbeat(other.id, "other-live-worker")
    worker.running[mine.id] = object()  # what process() registers while its agent runs

    task = asyncio.create_task(worker._maintenance())
    try:
        await wait_until(lambda: store.queue_position(orphan.id))
    finally:
        worker.shutting_down.set()
        await asyncio.wait_for(task, timeout=1)

    # Our own job got a fresh heartbeat before the sweep, so it was not mistaken for an orphan.
    assert abs(time.time() - float(await store.redis.hget(job_key(mine.id), "heartbeat"))) < 2
    assert await store.redis.hget(job_key(mine.id), "worker") == worker.worker_id
    assert sorted(await processing(store)) == sorted([mine.id, other.id])
    assert (await store.get(mine.id)).status is JobStatus.GENERATING
    # The dead worker's job is queued again, ahead of the waiting one.
    assert (await store.get(orphan.id)).status is JobStatus.IN_QUEUE
    assert [await store.queue_position(i) for i in (orphan.id, waiting.id)] == [1, 2]
    # The live worker's job is untouched.
    assert await store.redis.hget(job_key(other.id), "worker") == "other-live-worker"
    assert (await store.get(other.id)).status is JobStatus.GENERATING


async def test_maintenance_heartbeats_every_tick_and_sweeps_every_fourth(worker, store, monkeypatch):
    # Binary fractions keep ORPHAN_SWEEP_SECONDS // HEARTBEAT_SECONDS exactly 4, as with the real 60 / 15.
    monkeypatch.setattr(worker_mod, "HEARTBEAT_SECONDS", 1 / 1024)
    monkeypatch.setattr(worker_mod, "ORPHAN_SWEEP_SECONDS", 4 / 1024)
    calls: list = []

    async def heartbeat(job_id: str, worker_id: str) -> None:
        calls.append(("heartbeat", job_id))

    async def requeue_orphans(stale_after: float = 90.0, missing_grace: float | None = None) -> list[str]:
        calls.append(("sweep", stale_after))
        return []

    monkeypatch.setattr(store, "heartbeat", heartbeat)
    monkeypatch.setattr(store, "requeue_orphans", requeue_orphans)
    worker.running["job-1"] = object()

    task = asyncio.create_task(worker._maintenance())
    try:
        await wait_until(lambda: calls.count(("heartbeat", "job-1")) >= 9)
    finally:
        worker.shutting_down.set()
        await asyncio.wait_for(task, timeout=1)

    expected = []
    for tick in range(calls.count(("heartbeat", "job-1"))):
        expected.append(("heartbeat", "job-1"))
        if tick % 4 == 0:
            expected.append(("sweep", 6 / 1024))  # stale after six missed heartbeats
    assert calls == expected


async def test_maintenance_survives_redis_errors(worker, store, monkeypatch, caplog):
    beats, sweeps = [], []

    async def heartbeat(job_id: str, worker_id: str) -> None:
        beats.append(job_id)
        if job_id == "job-a":
            raise RedisConnectionError("Connection reset by peer")

    async def requeue_orphans(stale_after: float = 90.0, missing_grace: float | None = None) -> list[str]:
        sweeps.append(stale_after)
        raise RedisConnectionError("Connection reset by peer")

    monkeypatch.setattr(store, "heartbeat", heartbeat)
    monkeypatch.setattr(store, "requeue_orphans", requeue_orphans)
    worker.running.update({"job-a": object(), "job-b": object()})
    caplog.set_level(logging.WARNING, logger="video_agent.worker")

    task = asyncio.create_task(worker._maintenance())
    try:
        await wait_until(lambda: sweeps)
    finally:
        worker.shutting_down.set()
        await asyncio.wait_for(task, timeout=1)  # the loop did not die

    assert beats == ["job-a", "job-b"]  # one failing heartbeat does not skip the others
    assert sweeps == [90]  # HEARTBEAT_SECONDS * 6 with the real constants
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("heartbeat for job-a failed") for m in messages)
    assert any(m.startswith("orphan sweep failed") for m in messages)


# --- run() ---------------------------------------------------------------------------------------------


async def test_run_processes_jobs_concurrently_and_exits_on_shutdown(make_worker, agent, store, run_prereqs):
    worker = make_worker(worker_concurrency=2)
    both_running = asyncio.Event()
    active, peak = 0, 0

    async def needs_a_partner(run):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            both_running.set()
        try:
            await asyncio.wait_for(both_running.wait(), timeout=2)
        finally:
            active -= 1
        return outcome(video_ready=True)

    agent.on_execute = needs_a_partner
    task = asyncio.create_task(worker.run())
    try:
        await wait_until(lambda: run_prereqs.claims)  # started and waiting on the empty queue
        ids = [(await store.create_job(f"prompt {n}")).id for n in range(2)]

        async def all_complete() -> bool:
            return all([(await store.get(i)).status is JobStatus.COMPLETE for i in ids])

        await wait_until(all_complete)
    finally:
        exited = await finish_run(task, worker, agent)

    assert exited
    assert peak == 2
    assert sorted(run.job_id for run in agent.runs) == sorted(ids)
    assert await processing(store) == []
    assert run_prereqs.calls == ["require_ffmpeg", ("ensure_profile_installed", worker.settings)]


async def test_run_shutdown_stops_running_agents_and_requeues_their_jobs(make_worker, agent, store, run_prereqs):
    worker = make_worker(worker_concurrency=2)
    started = asyncio.Event()

    async def runs_until_stopped(run):
        started.set()
        await run.stopped.wait()  # the real AgentRun returns once its harness is closed
        return outcome()

    agent.on_execute = runs_until_stopped
    task = asyncio.create_task(worker.run())
    try:
        await wait_until(lambda: run_prereqs.claims)
        job = await store.create_job(PROMPT)
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        exited = await finish_run(task, worker, agent)

    assert exited
    [run] = agent.runs
    assert run.stop_reasons == ["worker shutdown"]
    left = await store.get(job.id)
    assert left.status is JobStatus.IN_QUEUE and left.finished_at is None  # back in line for the next worker
    assert await processing(store) == []
    assert await queue(store) == [job.id]


async def test_run_shutdown_with_every_slot_busy_stops_the_agents_promptly(make_worker, agent, store, run_prereqs):
    worker = make_worker(worker_concurrency=1)
    started = asyncio.Event()

    async def runs_until_stopped(run):
        started.set()
        await run.stopped.wait()
        return outcome()

    agent.on_execute = runs_until_stopped
    task = asyncio.create_task(worker.run())
    try:
        await wait_until(lambda: run_prereqs.claims)
        await store.create_job(PROMPT)
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        exited_promptly = await finish_run(task, worker, agent, grace=1)

    assert exited_promptly, "run() was still running 1 s after shutdown was requested"
    assert agent.runs[0].stop_reasons == ["worker shutdown"]


async def test_run_does_not_leave_an_unstopped_agent_when_shutdown_races_a_claim(make_worker, agent, store,
                                                                                run_prereqs, monkeypatch):
    worker = make_worker(worker_concurrency=2)
    claim = store.claim_next

    async def claim_as_shutdown_begins(timeout: float = 5.0, worker_id: str | None = None) -> str | None:
        job_id = await claim(timeout=timeout, worker_id=worker_id)
        if job_id is not None:
            worker.shutting_down.set()  # SIGTERM arrives while BLMOVE hands out this job
        return job_id

    monkeypatch.setattr(store, "claim_next", claim_as_shutdown_begins)

    async def runs_until_stopped(run):
        await run.stopped.wait()
        return outcome()

    agent.on_execute = runs_until_stopped
    task = asyncio.create_task(worker.run())
    try:
        await wait_until(lambda: run_prereqs.claims)
        job = await store.create_job(PROMPT)
        await wait_until(lambda: worker.shutting_down.is_set())  # the claim that coincides with SIGTERM
    finally:
        exited_promptly = await finish_run(task, worker, agent, grace=1)

    assert exited_promptly, "run() was still running 1 s after shutdown was requested"
    left = await store.get(job.id)
    assert not left.status.is_terminal
    assert agent.runs == [] or all(run.stop_reasons for run in agent.runs)  # never left running
    # Put straight back at the front of the queue for the next worker.
    assert left.status is JobStatus.IN_QUEUE
    assert await processing(store) == []
    assert await queue(store) == [job.id]


async def test_startup_sweep_does_not_requeue_a_job_the_worker_just_claimed(make_worker, agent, store,
                                                                             run_prereqs):
    worker = make_worker(worker_concurrency=2)
    job = await store.create_job(PROMPT)  # already waiting when the worker starts
    finish = asyncio.Event()

    async def slow_agent(run):
        await asyncio.wait_for(finish.wait(), timeout=3)
        return outcome(video_ready=True)

    agent.on_execute = slow_agent
    task = asyncio.create_task(worker.run())
    try:
        await wait_until(lambda: agent.runs)
        claims_so_far = len(run_prereqs.claims)
        # Give the free slot a few claim attempts (each waits 10 ms on an empty queue).
        await wait_until(lambda: len(agent.runs) > 1 or len(run_prereqs.claims) >= claims_so_far + 3)
        agent_job_ids = [run.job_id for run in agent.runs]
    finally:
        finish.set()  # let every agent complete before shutting down
        await wait_until(lambda: not worker.running)
        exited = await finish_run(task, worker, agent)

    assert exited
    assert agent_job_ids == [job.id], "the same job was handed to two agents"


async def test_run_refuses_to_start_without_the_voice_sample(make_worker, run_prereqs, tmp_path):
    worker = make_worker(voice_sample_path=tmp_path / "missing-voice.mp3")
    with pytest.raises(SystemExit, match="Voice sample not found"):
        await worker.run()
    assert run_prereqs.calls == ["require_ffmpeg"]


async def test_run_refuses_to_start_without_the_background_music(make_worker, run_prereqs, tmp_path):
    worker = make_worker(background_music_path=tmp_path / "missing-music.mp3")
    with pytest.raises(SystemExit, match="Background music not found"):
        await worker.run()
    assert run_prereqs.calls == ["require_ffmpeg"]


async def test_run_starts_without_music_when_music_is_disabled(make_worker, run_prereqs, store, tmp_path):
    worker = make_worker(background_music_enabled=False, background_music_path=tmp_path / "missing-music.mp3")
    worker.shutting_down.set()  # stop right after start-up
    await asyncio.wait_for(worker.run(), timeout=2)
    assert run_prereqs.calls == ["require_ffmpeg", ("ensure_profile_installed", worker.settings)]
    assert run_prereqs.claims == []
    assert await store.ping()  # the store stays usable after run() closed its client

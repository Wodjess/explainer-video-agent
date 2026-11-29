"""Tests for app/store.py (JobStore, Job) against fakeredis."""

from __future__ import annotations

import itertools
import re
import time
from datetime import datetime

import pytest

import app.store as store_mod
from app.schemas import JobStage, JobStatus
from app.store import MAX_EVENTS, PROCESSING_KEY, QUEUE_KEY, Job, cancel_key, events_key, job_key


async def claimed(store, prompt: str = "Explain how tides work") -> Job:
    """A job a worker has claimed and started."""
    job = await store.create_job(prompt)
    assert await store.claim_next(timeout=0.1) == job.id
    await store.mark_started(job.id)
    return job


async def beat(store, job_id: str, age: float, worker: str = "some-worker") -> None:
    await store.redis.hset(job_key(job_id), mapping={"worker": worker, "heartbeat": f"{time.time() - age:.0f}"})


async def queue(store) -> list[str]:
    return await store.redis.lrange(QUEUE_KEY, 0, -1)


async def processing(store) -> list[str]:
    return await store.redis.lrange(PROCESSING_KEY, 0, -1)


# --- creation, queue order and positions ---------------------------------------------------------------


async def test_create_job_stores_the_record_queues_it_and_logs_an_event(store):
    job = await store.create_job("Why is the sky blue?")
    assert re.fullmatch(r"[0-9a-f]{32}", job.id)
    assert job == await store.get(job.id)
    assert (job.prompt, job.status, job.stage, job.stage_detail) == (
        "Why is the sky blue?", JobStatus.IN_QUEUE, None, "Waiting in the queue")
    assert job.created_at == job.updated_at
    assert datetime.fromisoformat(job.created_at).tzinfo is not None
    assert await queue(store) == [job.id]
    [event] = await store.events(job.id)
    assert (event["message"], event["stage"]) == ("Job queued", None)


async def test_jobs_are_claimed_in_fifo_order(store):
    ids = [(await store.create_job(f"prompt {n}")).id for n in range(5)]
    claimed_ids = [await store.claim_next(timeout=0.1) for _ in range(5)]
    assert claimed_ids == ids
    assert await queue(store) == []
    # BLMOVE ... LEFT: the most recent claim is at the head of the processing list.
    assert await processing(store) == list(reversed(ids))


async def test_claim_next_on_an_empty_queue_times_out_with_none(store):
    assert await store.claim_next(timeout=0.05) is None
    assert await store.redis.exists(QUEUE_KEY, PROCESSING_KEY) == 0

    job = await store.create_job("only one")
    assert await store.claim_next(timeout=0.05) == job.id
    assert await store.claim_next(timeout=0.05) is None
    assert await processing(store) == [job.id]


async def test_queue_position_is_one_based_from_the_consuming_end(store):
    a, b, c, d = [(await store.create_job(f"prompt {n}")).id for n in "abcd"]
    assert [await store.queue_position(i) for i in (a, b, c, d)] == [1, 2, 3, 4]

    assert await store.claim_next(timeout=0.1) == a
    assert await store.queue_position(a) is None  # claimed: not in the queue any more
    assert [await store.queue_position(i) for i in (b, c, d)] == [1, 2, 3]

    assert await store.remove_from_queue(c)
    assert [await store.queue_position(i) for i in (b, c, d)] == [1, None, 2]

    await store.redis.rpush(QUEUE_KEY, a)  # what requeue_orphans does: back at the consuming end
    assert [await store.queue_position(i) for i in (a, b, d)] == [1, 2, 3]
    assert await store.queue_position("unknown") is None


async def test_queue_position_stays_consistent_when_a_job_is_enqueued_concurrently(store, monkeypatch):
    head = await store.create_job("next in line")
    lpos = store.redis.lpos

    async def lpos_after_a_concurrent_create(*args, **kwargs):
        await store.redis.lpush(QUEUE_KEY, "submitted-meanwhile")  # another /CreateAVideo lands here
        return await lpos(*args, **kwargs)

    monkeypatch.setattr(store.redis, "lpos", lpos_after_a_concurrent_create)
    assert await store.queue_position(head.id) == 1


async def test_release_removes_every_copy_and_ignores_unknown_ids(store):
    await store.redis.lpush(PROCESSING_KEY, "job-a", "job-b", "job-a")
    await store.release("job-a")
    assert await processing(store) == ["job-b"]
    await store.release("never-claimed")
    assert await processing(store) == ["job-b"]


# --- heartbeats and orphan recovery --------------------------------------------------------------------


async def test_heartbeat_records_the_worker_and_a_whole_second_timestamp(store):
    job = await claimed(store)
    before = time.time()
    await store.heartbeat(job.id, "host:123:abcdef")
    raw = await store.redis.hgetall(job_key(job.id))
    assert raw["worker"] == "host:123:abcdef"
    assert raw["heartbeat"].isdigit()
    assert before - 1 <= int(raw["heartbeat"]) <= time.time() + 1

    await store.heartbeat(job.id, "other-host:7:000000")
    assert await store.redis.hget(job_key(job.id), "worker") == "other-host:7:000000"


async def test_heartbeat_leaves_the_job_fields_alone(store):
    job = await claimed(store)
    before = await store.get(job.id)
    await store.heartbeat(job.id, "host:1:aaaaaa")
    assert await store.get(job.id) == before


async def test_requeue_orphans_compares_heartbeat_age_with_stale_after(store):
    fresh = await claimed(store, "beat 30 s ago")
    stale = await claimed(store, "beat 150 s ago")
    await beat(store, fresh.id, age=30)
    await beat(store, stale.id, age=150)

    assert await store.requeue_orphans(stale_after=90) == [stale.id]
    assert await processing(store) == [fresh.id]
    assert await store.requeue_orphans(stale_after=90) == []  # nothing changes on a second sweep
    # With a tighter limit the 30 s old heartbeat counts as stale too.
    assert await store.requeue_orphans(stale_after=10) == [fresh.id]
    assert await processing(store) == []


async def test_requeue_orphans_recovers_a_claimed_job_that_never_got_a_heartbeat(store):
    # Claimed by a worker that crashed before its first heartbeat.
    job = await store.create_job("claimed, then the worker died")
    assert await store.remove_from_queue(job.id)
    await store.redis.lpush(PROCESSING_KEY, job.id)
    assert await store.redis.hget(job_key(job.id), "heartbeat") is None

    # A missing heartbeat usually means "claimed a moment ago": the first sweep only notes it.
    assert await store.requeue_orphans(stale_after=90) == []
    assert await processing(store) == [job.id]
    assert await store.redis.hget(job_key(job.id), "orphan_suspect_since") is not None
    # Still no heartbeat once the grace period has passed: the claimer died, so it is re-queued.
    await store.redis.hset(job_key(job.id), "orphan_suspect_since", f"{time.time() - 600:.0f}")
    assert await store.requeue_orphans(stale_after=90) == [job.id]
    assert await queue(store) == [job.id]
    assert await processing(store) == []
    assert await store.redis.hget(job_key(job.id), "orphan_suspect_since") is None


async def test_a_late_first_heartbeat_clears_the_orphan_suspicion(store):
    job = await store.create_job("claimed; first heartbeat arrives after a sweep")
    assert await store.remove_from_queue(job.id)
    await store.redis.lpush(PROCESSING_KEY, job.id)
    assert await store.requeue_orphans(stale_after=90) == []  # noted as suspect
    await store.heartbeat(job.id, "live-worker")
    assert await store.redis.hget(job_key(job.id), "orphan_suspect_since") is None
    await store.redis.hset(job_key(job.id), "heartbeat", f"{time.time():.0f}")
    assert await store.requeue_orphans(stale_after=90, missing_grace=0) == []
    assert await processing(store) == [job.id]


async def test_requeued_job_is_reset_to_queued_and_logged(store):
    job = await claimed(store)
    await store.set_stage(job.id, JobStage.VIDEO_GENERATING, "Generating video_1 (take 2)")
    await beat(store, job.id, age=600)

    assert await store.requeue_orphans(stale_after=90) == [job.id]
    recovered = await store.get(job.id)
    assert recovered.status is JobStatus.IN_QUEUE
    assert recovered.stage is None
    assert recovered.stage_detail == "Re-queued after its worker stopped"
    [event] = await store.events(job.id, limit=1)
    assert (event["message"], event["stage"]) == ("Re-queued after its worker stopped", None)


@pytest.mark.parametrize("final", [JobStatus.STOPPED, JobStatus.FAILED])
async def test_requeue_orphans_drops_terminal_jobs(store, final):
    job = await claimed(store)
    await store.mark_finished(job.id, final, error="boom" if final is JobStatus.FAILED else None)
    await beat(store, job.id, age=600)
    assert await store.requeue_orphans(stale_after=90) == []
    assert await processing(store) == []
    assert await queue(store) == []
    assert (await store.get(job.id)).status is final


async def test_requeue_orphans_drops_ids_whose_record_vanished(store):
    await store.redis.lpush(PROCESSING_KEY, "vanished")
    assert await store.requeue_orphans(stale_after=90) == []
    assert await processing(store) == []
    assert await queue(store) == []
    assert not await store.redis.exists(job_key("vanished"))


async def test_recovered_jobs_run_next_in_their_original_claim_order(store):
    first = await claimed(store, "orphan claimed first")
    second = await claimed(store, "orphan claimed second")
    for job in (first, second):
        await beat(store, job.id, age=600, worker="dead-worker")
    waiting = [(await store.create_job(f"waiting {n}")).id for n in range(2)]

    assert sorted(await store.requeue_orphans(stale_after=90)) == sorted([first.id, second.id])
    order = [first.id, second.id, *waiting]
    assert [await store.queue_position(i) for i in order] == [1, 2, 3, 4]
    assert [await store.claim_next(timeout=0.1) for _ in range(4)] == order


async def test_requeue_orphans_skips_a_job_another_sweeper_took_first(store, monkeypatch):
    job = await claimed(store)
    await beat(store, job.id, age=600)
    hmget = store.redis.hmget

    async def hmget_racing_another_sweeper(name, *keys):
        await store.redis.lrem(PROCESSING_KEY, 0, job.id)  # another worker's sweep removes it first
        return await hmget(name, *keys)

    monkeypatch.setattr(store.redis, "hmget", hmget_racing_another_sweeper)
    assert await store.requeue_orphans(stale_after=90) == []
    assert await queue(store) == []  # not pushed a second time
    assert (await store.get(job.id)).status is JobStatus.GENERATING


# --- events and assets ---------------------------------------------------------------------------------


async def test_events_are_trimmed_to_max_events(store):
    job = await store.create_job("chatty job")  # event 0 is "Job queued"
    extra = MAX_EVENTS + 25
    for n in range(1, extra + 1):
        await store.add_event(job.id, f"event {n}", None)

    assert await store.redis.llen(events_key(job.id)) == MAX_EVENTS
    kept = await store.events(job.id, limit=MAX_EVENTS * 2)
    assert len(kept) == MAX_EVENTS
    assert kept[0]["message"] == f"event {extra - MAX_EVENTS + 1}"
    assert kept[-1]["message"] == f"event {extra}"


async def test_events_returns_the_newest_events_oldest_first(store):
    job = await store.create_job("x y z")
    await store.set_stage(job.id, JobStage.VIDEO_GENERATING, "Generating video_1")
    await store.add_event(job.id, "Judge accepted video_1", JobStage.VIDEO_GENERATING)
    await store.add_event(job.id, "a note", None)

    last_two = await store.events(job.id, limit=2)
    assert [e["message"] for e in last_two] == ["Judge accepted video_1", "a note"]
    assert [e["stage"] for e in last_two] == ["VideoGenerating", None]
    for event in last_two:
        assert set(event) == {"at", "stage", "message"}
        assert datetime.fromisoformat(event["at"]).tzinfo is not None

    for n in range(25):
        await store.add_event(job.id, f"n{n}", None)
    newest = await store.events(job.id)  # default limit is 20
    assert [e["message"] for e in newest] == [f"n{n}" for n in range(5, 25)]
    assert await store.events("unknown-job") == []


async def test_assets_round_trip_through_json(store):
    job = await store.create_job("x y z")
    video = {"kind": "video", "path": "/data/jobs/x/video_1.mp4", "duration_seconds": 6.04, "accepted": True,
             "score": 8, "issues": [], "prompt": "Ein blauer Himmel ☀️", "takes": 2, "cost_usd": 0.6,
             "url": None, "created_at": "2026-11-29T10:00:00+00:00"}
    audio = {"kind": "audio", "duration_seconds": 41.5, "script": "Hello", "accepted": True}
    await store.put_asset(job.id, "video_1", video)
    await store.put_asset(job.id, "audio_1", audio)

    assert await store.asset(job.id, "video_1") == video
    assert await store.assets(job.id) == {"video_1": video, "audio_1": audio}
    assert await store.asset(job.id, "photo_9") is None
    assert await store.assets("unknown-job") == {}

    await store.put_asset(job.id, "video_1", {**video, "accepted": False})
    assert (await store.asset(job.id, "video_1"))["accepted"] is False
    assert set(await store.assets(job.id)) == {"video_1", "audio_1"}


# --- updates and lifecycle -----------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """Make store timestamps predictable: each _now() call returns the next second."""
    ticks = itertools.count(1)

    def now() -> str:
        n = next(ticks)
        return f"2030-01-01T00:{n // 60:02d}:{n % 60:02d}+00:00"

    monkeypatch.setattr(store_mod, "_now", now)


async def test_update_serialises_enums_none_and_scalars(store, clock):
    job = await store.create_job("x y z")
    await store.update(job.id, status=JobStatus.GENERATING, stage=JobStage.PHOTO_GENERATING,
                       stage_detail="Generating photo_1", video_duration=12.5, error=None, runs=3)
    raw = await store.redis.hgetall(job_key(job.id))
    assert (raw["status"], raw["stage"], raw["stage_detail"]) == ("Generating", "PhotoGenerating", "Generating photo_1")
    assert (raw["video_duration"], raw["error"], raw["runs"]) == ("12.5", "", "3")
    assert raw["created_at"] == job.created_at
    assert raw["updated_at"] > job.updated_at

    parsed = await store.get(job.id)
    assert parsed.status is JobStatus.GENERATING
    assert parsed.stage is JobStage.PHOTO_GENERATING
    assert parsed.video_duration == 12.5
    assert parsed.error is None

    await store.update(job.id, stage=None, stage_detail=None)
    parsed = await store.get(job.id)
    assert parsed.stage is None and parsed.stage_detail is None
    assert parsed.status is JobStatus.GENERATING  # untouched fields keep their values


async def test_set_stage_updates_the_job_and_logs_the_detail(store, clock):
    job = await store.create_job("x y z")
    await store.set_stage(job.id, JobStage.AUDIO_GENERATING, "Voicing the narration")
    updated = await store.get(job.id)
    assert (updated.stage, updated.stage_detail) == (JobStage.AUDIO_GENERATING, "Voicing the narration")
    [event] = await store.events(job.id, limit=1)
    assert event == {"at": event["at"], "stage": "AudioGenerating", "message": "Voicing the narration"}


async def test_mark_started_sets_generating_fields(store, clock):
    job = await store.create_job("x y z")
    await store.mark_started(job.id)
    started = await store.get(job.id)
    assert started.status is JobStatus.GENERATING
    assert started.stage is JobStage.TEXT_NARRATING
    assert started.stage_detail == "Agent is planning the video and writing the narration"
    assert started.started_at is not None and started.started_at > job.created_at
    assert started.finished_at is None
    [event] = await store.events(job.id, limit=1)
    assert (event["message"], event["stage"]) == ("Worker picked up the job", "TextNarrating")


@pytest.mark.parametrize(
    ("final", "error", "detail", "stage_detail", "message"),
    [
        (JobStatus.COMPLETE, None, "Video is ready to download", "Video is ready to download",
         "Video is ready to download"),
        (JobStatus.FAILED, "Timed out after 60s", None, "Agent is planning the video and writing the narration",
         "Timed out after 60s"),
        (JobStatus.FAILED, "boom", "Render failed", "Render failed", "Render failed"),
        (JobStatus.STOPPED, None, None, "Agent is planning the video and writing the narration", "Stopped"),
    ],
    ids=["complete-with-detail", "failed-with-error", "detail-wins-for-the-event", "status-as-message"],
)
async def test_mark_finished_sets_terminal_fields(store, clock, final, error, detail, stage_detail, message):
    job = await claimed(store)
    await store.mark_finished(job.id, final, error=error, detail=detail)
    done = await store.get(job.id)
    assert done.status is final
    assert done.error == error
    assert done.stage_detail == stage_detail
    assert done.finished_at is not None and done.finished_at > done.started_at
    [event] = await store.events(job.id, limit=1)
    assert (event["message"], event["stage"]) == (message, None)


async def test_cancel_flag_is_per_job_and_idempotent(store):
    a = await store.create_job("job a")
    b = await store.create_job("job b")
    assert not await store.is_cancelled(a.id)
    await store.request_cancel(a.id)
    await store.request_cancel(a.id)
    assert await store.is_cancelled(a.id)
    assert not await store.is_cancelled(b.id)
    assert await store.redis.get(cancel_key(a.id)) == "1"


async def test_remove_from_queue_reports_whether_the_job_was_queued(store):
    a = await store.create_job("job a")
    b = await store.create_job("job b")
    assert await store.remove_from_queue(b.id) is True
    assert await store.remove_from_queue(b.id) is False
    assert await store.remove_from_queue("unknown") is False
    assert await store.claim_next(timeout=0.1) == a.id
    assert await store.remove_from_queue(a.id) is False  # claimed jobs are not touched
    assert await processing(store) == [a.id]


async def test_ping(store):
    assert await store.ping() is True


# --- Job.from_hash and statuses ------------------------------------------------------------------------


def test_job_from_hash_fills_in_defaults():
    job = Job.from_hash({"id": "abc", "status": "Generating", "created_at": "2026-11-29T10:00:00+00:00"})
    assert job == Job(id="abc", prompt="", status=JobStatus.GENERATING, stage=None, stage_detail=None,
                      created_at="2026-11-29T10:00:00+00:00", updated_at="2026-11-29T10:00:00+00:00")


def test_job_from_hash_parses_types_and_blank_fields():
    job = Job.from_hash({
        "id": "abc", "prompt": "p", "status": "InQuery", "stage": "CreateAFullVideo", "stage_detail": "",
        "created_at": "c", "updated_at": "u", "started_at": "s", "finished_at": "", "error": "",
        "video_path": "/v.mp4", "video_duration": "7.25", "heartbeat": "123", "runs": "2",
    })
    assert job.status is JobStatus.IN_QUEUE  # legacy spelling
    assert job.stage is JobStage.CREATE_A_FULL_VIDEO
    assert job.stage_detail is job.finished_at is job.error is None
    assert (job.started_at, job.video_path, job.video_duration) == ("s", "/v.mp4", 7.25)


def test_inquery_is_the_only_accepted_alias():
    assert JobStatus("InQuery") is JobStatus.IN_QUEUE
    with pytest.raises(ValueError):
        JobStatus("inqueue")
    with pytest.raises(ValueError):
        Job.from_hash({"id": "abc", "status": "Queued", "created_at": "c"})


@pytest.mark.parametrize(
    ("status", "terminal"),
    [(JobStatus.IN_QUEUE, False), (JobStatus.GENERATING, False), (JobStatus.COMPLETE, True),
     (JobStatus.STOPPED, True), (JobStatus.FAILED, True)],
)
def test_is_terminal(status, terminal):
    assert status.is_terminal is terminal

from __future__ import annotations

import time

from app.schemas import JobStatus
from app.store import PROCESSING_KEY, QUEUE_KEY, job_key


async def test_fifo_claim_and_release(store):
    first = await store.create_job("first prompt")
    second = await store.create_job("second prompt")
    assert await store.claim_next(timeout=0.1) == first.id
    assert await store.redis.lrange(PROCESSING_KEY, 0, -1) == [first.id]
    await store.release(first.id)
    assert await store.redis.llen(PROCESSING_KEY) == 0
    assert await store.queue_position(second.id) == 1


async def test_orphan_with_stale_heartbeat_is_requeued_first(store):
    waiting = await store.create_job("still waiting")
    orphan = await store.create_job("claimed by a dead worker")
    # Claim both, then put "waiting" back: it is queued, "orphan" is in processing.
    assert await store.claim_next(timeout=0.1) == waiting.id
    assert await store.claim_next(timeout=0.1) == orphan.id
    await store.release(waiting.id)
    await store.redis.rpush(QUEUE_KEY, waiting.id)
    await store.mark_started(orphan.id)
    await store.redis.hset(job_key(orphan.id), "heartbeat", f"{time.time() - 600:.0f}")

    assert await store.requeue_orphans(stale_after=90) == [orphan.id]
    job = await store.get(orphan.id)
    assert job.status is JobStatus.IN_QUEUE
    assert await store.claim_next(timeout=0.1) == orphan.id  # recovered jobs run next


async def test_live_worker_jobs_are_left_alone(store):
    job = await store.create_job("running elsewhere")
    await store.claim_next(timeout=0.1)
    await store.heartbeat(job.id, "other-worker")
    assert await store.requeue_orphans(stale_after=90) == []
    assert await store.redis.lrange(PROCESSING_KEY, 0, -1) == [job.id]


async def test_terminal_orphans_are_dropped_not_requeued(store):
    job = await store.create_job("already done")
    await store.claim_next(timeout=0.1)
    await store.mark_finished(job.id, JobStatus.COMPLETE)
    assert await store.requeue_orphans(stale_after=90) == []
    assert await store.redis.llen(PROCESSING_KEY) == 0
    assert await store.redis.llen(QUEUE_KEY) == 0

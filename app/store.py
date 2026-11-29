"""Redis-backed job store and queue.

Keys (all prefixed with ``video:``):

* ``video:job:<id>``           hash with the job record
* ``video:job:<id>:events``    list of JSON progress events (newest last)
* ``video:job:<id>:assets``    hash asset_id -> JSON asset metadata
* ``video:job:<id>:cancel``    flag set by /StopGenerating
* ``video:queue``              list of queued job ids (LPUSH in, BLMOVE out)
* ``video:processing``         ids a worker has claimed but not finished

The store is async (``redis.asyncio``) and is shared by the API, the worker and
the MCP tool server.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis

from .schemas import JobStage, JobStatus

PREFIX = "video"
QUEUE_KEY = f"{PREFIX}:queue"
PROCESSING_KEY = f"{PREFIX}:processing"
MAX_EVENTS = 200


def _now() -> str:
    return datetime.now(UTC).isoformat()


def job_key(job_id: str) -> str:
    return f"{PREFIX}:job:{job_id}"


def events_key(job_id: str) -> str:
    return f"{job_key(job_id)}:events"


def assets_key(job_id: str) -> str:
    return f"{job_key(job_id)}:assets"


def cancel_key(job_id: str) -> str:
    return f"{job_key(job_id)}:cancel"


@dataclass(slots=True)
class Job:
    id: str
    prompt: str
    status: JobStatus
    stage: JobStage | None
    stage_detail: str | None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    video_path: str | None = None
    video_duration: float | None = None

    @classmethod
    def from_hash(cls, data: dict[str, str]) -> "Job":
        def opt(name: str) -> str | None:
            value = data.get(name)
            return value if value not in (None, "") else None

        stage = opt("stage")
        duration = opt("video_duration")
        return cls(
            id=data["id"],
            prompt=data.get("prompt", ""),
            status=JobStatus(data["status"]),
            stage=JobStage(stage) if stage else None,
            stage_detail=opt("stage_detail"),
            created_at=data["created_at"],
            updated_at=data.get("updated_at", data["created_at"]),
            started_at=opt("started_at"),
            finished_at=opt("finished_at"),
            error=opt("error"),
            video_path=opt("video_path"),
            video_duration=float(duration) if duration else None,
        )


class JobStore:
    def __init__(self, redis_url: str) -> None:
        self.redis: aioredis.Redis = aioredis.from_url(redis_url, decode_responses=True)

    async def close(self) -> None:
        await self.redis.aclose()

    async def ping(self) -> bool:
        return bool(await self.redis.ping())

    # --- creation & queue ---------------------------------------------------
    async def create_job(self, prompt: str) -> Job:
        job_id = uuid.uuid4().hex
        now = _now()
        record = {
            "id": job_id,
            "prompt": prompt,
            "status": JobStatus.IN_QUEUE.value,
            "stage": "",
            "stage_detail": "Waiting in the queue",
            "created_at": now,
            "updated_at": now,
        }
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(job_key(job_id), mapping=record)
            pipe.lpush(QUEUE_KEY, job_id)
            await pipe.execute()
        await self.add_event(job_id, "Job queued", None)
        return Job.from_hash(record)

    async def queue_position(self, job_id: str) -> int | None:
        # The queue is consumed from the right, so the rightmost id is next. LLEN and LPOS run in
        # one MULTI/EXEC so a concurrent LPUSH cannot land between them.
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.llen(QUEUE_KEY)
            pipe.lpos(QUEUE_KEY, job_id)
            length, index = await pipe.execute()
        if index is None:
            return None
        return int(length) - int(index)

    async def claim_next(self, timeout: float = 5.0, worker_id: str | None = None) -> str | None:
        """Atomically move the next queued id to the processing list, then stamp its first heartbeat.

        A sweep that runs between the move and the heartbeat sees a job without a heartbeat;
        ``requeue_orphans`` gives such jobs a grace period, so a fresh claim is never stolen.
        """
        job_id = await self.redis.blmove(QUEUE_KEY, PROCESSING_KEY, timeout, "RIGHT", "LEFT")
        if job_id and worker_id:
            await self.heartbeat(job_id, worker_id)
        return job_id

    async def release(self, job_id: str) -> None:
        await self.redis.lrem(PROCESSING_KEY, 0, job_id)

    async def heartbeat(self, job_id: str, worker_id: str) -> None:
        """Refresh the owner's heartbeat. Never re-creates the record of a job that was deleted."""
        key = job_key(job_id)
        if not await self.redis.exists(key):
            return
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping={"worker": worker_id, "heartbeat": f"{time.time():.0f}"})
            pipe.hdel(key, "orphan_suspect_since")
            await pipe.execute()

    async def requeue(self, job_id: str, reason: str) -> bool:
        """Move a claimed job back to the consuming end of the queue, so it runs next.

        Returns False when the job was no longer in the processing list (someone else handled it).
        Ownership fields are cleared, so the next claimer starts with a clean heartbeat.
        """
        if not await self.redis.lrem(PROCESSING_KEY, 1, job_id):
            return False
        await self.redis.rpush(QUEUE_KEY, job_id)
        await self.redis.hdel(job_key(job_id), "heartbeat", "worker", "orphan_suspect_since")
        await self.update(job_id, status=JobStatus.IN_QUEUE, stage=None, stage_detail=reason)
        await self.add_event(job_id, reason, None)
        return True

    async def requeue_orphans(self, stale_after: float = 90.0, missing_grace: float | None = None) -> list[str]:
        """Re-queue claimed jobs whose worker died; safe to run from any number of workers.

        * A stale heartbeat means the owner stopped: heartbeats are written only by the owner and
          cleared whenever a job is re-queued, so the job is re-queued at once.
        * A missing heartbeat usually means the job was claimed a moment ago, so it is re-queued
          only if it is still missing ``missing_grace`` seconds (default: ``stale_after``) after a
          sweep first noticed it, i.e. the claimer died before its first heartbeat.
        * Ids whose record is gone or already finished are dropped from the processing list.
        """
        grace = stale_after if missing_grace is None else missing_grace
        moved: list[str] = []
        now = time.time()
        for job_id in await self.redis.lrange(PROCESSING_KEY, 0, -1):
            key = job_key(job_id)
            status, beat, suspect = await self.redis.hmget(key, "status", "heartbeat", "orphan_suspect_since")
            try:
                finished = status is None or JobStatus(status).is_terminal
            except ValueError:
                finished = False
            if finished:
                await self.redis.lrem(PROCESSING_KEY, 1, job_id)
                continue
            if beat:
                if now - float(beat) < stale_after:
                    continue
            elif not suspect:
                await self.redis.hset(key, "orphan_suspect_since", f"{now:.0f}")
                continue
            elif now - float(suspect) < grace:
                continue
            if await self.requeue(job_id, "Re-queued after its worker stopped"):
                moved.append(job_id)
        return moved

    # --- reads ----------------------------------------------------------------
    async def get(self, job_id: str) -> Job | None:
        data = await self.redis.hgetall(job_key(job_id))
        # A partial record (e.g. only ownership fields) is treated as missing, never as a crash.
        if not data or not {"id", "status", "created_at"} <= data.keys():
            return None
        try:
            return Job.from_hash(data)
        except (KeyError, ValueError):
            return None

    async def events(self, job_id: str, limit: int = 20) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        raw = await self.redis.lrange(events_key(job_id), -limit, -1)
        return [json.loads(item) for item in raw]

    async def assets(self, job_id: str) -> dict[str, dict[str, Any]]:
        raw = await self.redis.hgetall(assets_key(job_id))
        return {asset_id: json.loads(value) for asset_id, value in raw.items()}

    async def asset(self, job_id: str, asset_id: str) -> dict[str, Any] | None:
        raw = await self.redis.hget(assets_key(job_id), asset_id)
        return json.loads(raw) if raw else None

    # --- writes ---------------------------------------------------------------
    async def update(self, job_id: str, **fields: Any) -> None:
        mapping: dict[str, str] = {"updated_at": _now()}
        for name, value in fields.items():
            if value is None:
                mapping[name] = ""
            elif isinstance(value, (JobStatus, JobStage)):
                mapping[name] = value.value
            else:
                mapping[name] = str(value)
        await self.redis.hset(job_key(job_id), mapping=mapping)

    async def set_stage(self, job_id: str, stage: JobStage, detail: str) -> None:
        await self.update(job_id, stage=stage, stage_detail=detail)
        await self.add_event(job_id, detail, stage)

    async def add_event(self, job_id: str, message: str, stage: JobStage | None) -> None:
        event = json.dumps({"at": _now(), "stage": stage.value if stage else None, "message": message})
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.rpush(events_key(job_id), event)
            pipe.ltrim(events_key(job_id), -MAX_EVENTS, -1)
            await pipe.execute()

    async def put_asset(self, job_id: str, asset_id: str, meta: dict[str, Any]) -> None:
        await self.redis.hset(assets_key(job_id), asset_id, json.dumps(meta))

    async def mark_started(self, job_id: str) -> None:
        await self.update(job_id, status=JobStatus.GENERATING, stage=JobStage.TEXT_NARRATING,
                          stage_detail="Agent is planning the video and writing the narration", started_at=_now())
        await self.add_event(job_id, "Worker picked up the job", JobStage.TEXT_NARRATING)

    async def mark_finished(self, job_id: str, status: JobStatus, *, error: str | None = None,
                            detail: str | None = None) -> None:
        fields: dict[str, Any] = {"status": status, "finished_at": _now(), "error": error}
        if detail:
            fields["stage_detail"] = detail
        await self.update(job_id, **fields)
        await self.add_event(job_id, detail or error or status.value, None)

    # --- cancellation -------------------------------------------------------
    async def request_cancel(self, job_id: str) -> None:
        await self.redis.set(cancel_key(job_id), "1")

    async def is_cancelled(self, job_id: str) -> bool:
        return bool(await self.redis.exists(cancel_key(job_id)))

    async def remove_from_queue(self, job_id: str) -> bool:
        return bool(await self.redis.lrem(QUEUE_KEY, 0, job_id))

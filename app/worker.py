"""Queue worker: claims jobs from Redis and runs them through the harness agent.

Run with ``python -m app.worker``. Any number of workers (each with
``WORKER_CONCURRENCY`` slots) can share the same Redis queue:

* a claim stamps the job's heartbeat right away and running jobs keep it fresh;
* a job whose worker dies is re-queued by the other workers' periodic sweep;
* ``Ctrl+C`` / SIGTERM stops the running agents promptly and puts their jobs
  straight back at the front of the queue.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import uuid

from .config import get_settings
from .harness_runner import AgentRun, ensure_profile_installed
from .media import require_ffmpeg
from .schemas import JobStatus
from .store import JobStore, job_key

log = logging.getLogger("video_agent.worker")

HEARTBEAT_SECONDS = 15
ORPHAN_SWEEP_SECONDS = 60


class Worker:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = JobStore(self.settings.redis_url)
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self.slots = asyncio.Semaphore(self.settings.worker_concurrency)
        self.running: dict[str, AgentRun] = {}
        self.shutting_down = asyncio.Event()

    async def process(self, job_id: str) -> None:
        try:
            job = await self.store.get(job_id)
            if job is None:
                # The record is gone: drop the dangling id and write nothing that would re-create it.
                log.warning("job %s vanished from Redis; dropping it", job_id)
                return
            if job.status.is_terminal:
                return
            await self.store.heartbeat(job_id, self.worker_id)
            if await self.store.is_cancelled(job_id):
                await self.store.mark_finished(job_id, JobStatus.STOPPED, detail="Stopped by the user before generation started")
                return
            if self.shutting_down.is_set():
                await self.store.requeue(job_id, "Re-queued: the worker shut down before starting it")
                return

            run_no = await self.store.redis.hincrby(job_key(job_id), "runs", 1)
            await self.store.mark_started(job_id)
            run = AgentRun(self.settings, self.store, job_id, job.prompt, int(run_no))
            self.running[job_id] = run
            log.info("job %s: started (run %d)", job_id, run_no)
            outcome = await run.execute()

            if self.shutting_down.is_set() and not outcome.cancelled and not outcome.video_ready:
                await self.store.requeue(job_id, "Re-queued: the worker shut down while generating")
                log.info("job %s: interrupted by worker shutdown and re-queued", job_id)
                return
            if outcome.cancelled:
                await self.store.mark_finished(job_id, JobStatus.STOPPED, detail="Stopped by the user")
            elif outcome.video_ready:
                await self.store.mark_finished(job_id, JobStatus.COMPLETE, detail="Video is ready to download")
            elif outcome.timed_out:
                await self.store.mark_finished(job_id, JobStatus.FAILED,
                                               error=f"Timed out after {self.settings.job_timeout_seconds}s")
            else:
                await self.store.mark_finished(job_id, JobStatus.FAILED, error=outcome.error or "Unknown failure")
            log.info("job %s: finished (video_ready=%s cancelled=%s error=%s)", job_id,
                     outcome.video_ready, outcome.cancelled, outcome.error)
        except Exception as exc:
            log.exception("job %s: worker error", job_id)
            try:
                if await self.store.get(job_id) is not None:
                    await self.store.mark_finished(job_id, JobStatus.FAILED, error=f"Worker error: {exc}")
            except Exception as mark_exc:
                log.warning("job %s: could not record the failure: %s", job_id, mark_exc)
        finally:
            self.running.pop(job_id, None)
            try:
                await self.store.release(job_id)  # idempotent; re-queued jobs already left the list
            except Exception as exc:
                log.warning("job %s: could not release it from the processing list: %s", job_id, exc)
            finally:
                self.slots.release()  # always, or the worker would slowly lose capacity

    async def _maintenance(self) -> None:
        """Keep heartbeats of running jobs fresh and recover jobs of dead workers."""
        ticks = 0
        while not self.shutting_down.is_set():
            for job_id in list(self.running):
                try:
                    await self.store.heartbeat(job_id, self.worker_id)
                except Exception as exc:
                    log.warning("heartbeat for %s failed: %s", job_id, exc)
            if ticks % (ORPHAN_SWEEP_SECONDS // HEARTBEAT_SECONDS) == 0:
                try:
                    stale_after = HEARTBEAT_SECONDS * 6  # six missed heartbeats
                    moved = await self.store.requeue_orphans(stale_after=stale_after, missing_grace=stale_after)
                    if moved:
                        log.info("re-queued %d orphaned job(s): %s", len(moved), moved)
                except Exception as exc:
                    log.warning("orphan sweep failed: %s", exc)
            ticks += 1
            try:
                await asyncio.wait_for(self.shutting_down.wait(), timeout=HEARTBEAT_SECONDS)
            except TimeoutError:
                pass

    async def _acquire_slot(self) -> bool:
        """Wait for a free slot; return False as soon as shutdown starts (even if all slots are busy)."""
        if self.shutting_down.is_set():
            return False
        acquire = asyncio.create_task(self.slots.acquire())
        stop = asyncio.create_task(self.shutting_down.wait())
        await asyncio.wait({acquire, stop}, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        if not acquire.done():
            acquire.cancel()
        try:
            await acquire
        except asyncio.CancelledError:
            if acquire.cancelled():
                return False  # the slot was never taken
            raise
        if self.shutting_down.is_set():
            self.slots.release()
            return False
        return True

    async def run(self) -> None:
        require_ffmpeg()
        s = self.settings
        if not s.voice_sample_path.is_file():
            raise SystemExit(f"Voice sample not found: {s.voice_sample_path} (set VOICE_SAMPLE_PATH)")
        if s.background_music_enabled and not s.background_music_path.is_file():
            raise SystemExit(f"Background music not found: {s.background_music_path} "
                             "(set BACKGROUND_MUSIC_PATH or BACKGROUND_MUSIC_ENABLED=false)")
        ensure_profile_installed(self.settings)
        await self.store.ping()
        log.info("worker %s ready (concurrency=%d, redis=%s)", self.worker_id,
                 self.settings.worker_concurrency, self.settings.redis_url)
        maintenance = asyncio.create_task(self._maintenance())
        tasks: set[asyncio.Task] = set()
        while not self.shutting_down.is_set():
            if not await self._acquire_slot():
                break
            job_id = None
            while job_id is None and not self.shutting_down.is_set():
                job_id = await self.store.claim_next(timeout=2.0, worker_id=self.worker_id)
            if job_id is None:
                self.slots.release()
                break
            task = asyncio.create_task(self.process(job_id))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        if self.running:
            log.info("shutting down: stopping %d running job(s)", len(self.running))
            await asyncio.gather(*(run.stop("worker shutdown") for run in list(self.running.values())),
                                 return_exceptions=True)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await maintenance
        await self.store.close()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    worker = Worker()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, worker.shutting_down.set)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())

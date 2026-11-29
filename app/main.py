"""FastAPI application: the four public endpoints plus a health check.

Run with ``uvicorn app.main:app``; Swagger UI is served at ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, RedirectResponse

from .config import get_settings
from .schemas import (
    AssetSummary,
    CreateVideoRequest,
    CreateVideoResponse,
    ErrorResponse,
    JobEvent,
    JobStatus,
    StatusResponse,
    StopRequest,
    StopResponse,
)
from .store import Job, JobStore

DESCRIPTION = """
Turn a prompt into a narrated explainer video.

1. **POST /CreateAVideo** with `{"prompt": "..."}`. You get back a `video_id` and the job joins the Redis queue.
2. **GET /GetAStatus?video_id=...** shows the status (`InQueue` → `Generating` → `Complete`, or `Stopped` / `Failed`)
   and, while generating, the current stage: `TextNarrating`, `VideoGenerating`, `PhotoGenerating`,
   `AudioGenerating` or `CreateAFullVideo`.
3. **GET /GetAVideo?video_id=...** downloads the MP4 once the status is `Complete`.
4. **POST /StopGenerating** with `{"video_id": "..."}` cancels a queued or running job.

A DeepSeek Harness agent (GLM-5.3 Flash, max reasoning) researches with Exa web search, writes the narration,
voices it with Fish Audio S2.1 Pro using the reference voice sample, generates Wan 3.0 video segments and
GPT Image 2.5 photos (each checked by a GLM-5.3 Flash judge), and assembles the final video with transitions.
"""

TAGS = [{"name": "Video", "description": "Create, track, download and stop video jobs."}]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.store = JobStore(settings.redis_url)
    try:
        yield
    finally:
        await app.state.store.close()


app = FastAPI(
    title="Video Agent API",
    version="0.1.0",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    lifespan=lifespan,
)


def _store(request: Request) -> JobStore:
    return request.app.state.store


async def _get_job_or_404(store: JobStore, video_id: str) -> Job:
    job = await store.get(video_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No video with id {video_id!r}")
    return job


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", include_in_schema=False)
async def health(request: Request) -> dict[str, str]:
    await _store(request).ping()
    return {"status": "ok"}


@app.post(
    "/CreateAVideo",
    tags=["Video"],
    status_code=status.HTTP_202_ACCEPTED,
    response_model=CreateVideoResponse,
    summary="Create a video from a prompt",
)
async def create_a_video(body: CreateVideoRequest, request: Request) -> CreateVideoResponse:
    store = _store(request)
    job = await store.create_job(body.prompt.strip())
    return CreateVideoResponse(video_id=job.id, status=job.status, queue_position=await store.queue_position(job.id))


@app.get(
    "/GetAStatus",
    tags=["Video"],
    response_model=StatusResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get the status and current stage of a video",
)
async def get_a_status(
    request: Request,
    video_id: str = Query(description="The id returned by /CreateAVideo"),
    events: int = Query(default=10, ge=0, le=100, description="How many recent progress events to include"),
) -> StatusResponse:
    store = _store(request)
    job = await _get_job_or_404(store, video_id)
    assets = await store.assets(video_id)
    recent = await store.events(video_id, limit=events) if events else []
    video_url = None
    if job.status is JobStatus.COMPLETE:
        video_url = str(request.url_for("get_a_video").include_query_params(video_id=video_id))
    return StatusResponse(
        video_id=job.id,
        status=job.status,
        stage=job.stage,
        stage_detail=job.stage_detail,
        queue_position=await store.queue_position(job.id) if job.status is JobStatus.IN_QUEUE else None,
        prompt=job.prompt,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        error=job.error,
        video_url=video_url,
        video_duration_seconds=job.video_duration,
        assets=[
            AssetSummary(
                asset_id=asset_id,
                kind=meta.get("kind", "unknown"),
                duration_seconds=meta.get("duration_seconds"),
                description=meta.get("prompt") or meta.get("description"),
                accepted=meta.get("accepted"),
            )
            for asset_id, meta in sorted(assets.items(), key=lambda kv: kv[1].get("created_at", ""))
        ],
        recent_events=[JobEvent(**event) for event in recent],
    )


@app.get(
    "/GetAVideo",
    tags=["Video"],
    response_class=FileResponse,
    responses={
        200: {"content": {"video/mp4": {}}, "description": "The finished MP4"},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse, "description": "The video is not complete yet"},
    },
    summary="Download a finished video",
)
async def get_a_video(request: Request, video_id: str = Query(description="The id returned by /CreateAVideo")):
    job = await _get_job_or_404(_store(request), video_id)
    if job.status is not JobStatus.COMPLETE:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Video is not ready: status={job.status.value}"
            + (f", stage={job.stage.value}" if job.stage else ""),
        )
    path = Path(job.video_path or "")
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video file is missing on the server")
    return FileResponse(path, media_type="video/mp4", filename=f"{video_id}.mp4")


@app.post(
    "/StopGenerating",
    tags=["Video"],
    response_model=StopResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Stop a queued or running video job",
)
async def stop_generating(body: StopRequest, request: Request) -> StopResponse:
    store = _store(request)
    job = await _get_job_or_404(store, body.video_id)
    if job.status.is_terminal:
        return StopResponse(video_id=job.id, status=job.status, message=f"Job already finished with status {job.status.value}")

    await store.request_cancel(job.id)
    if job.status is JobStatus.IN_QUEUE and await store.remove_from_queue(job.id):
        await store.mark_finished(job.id, JobStatus.STOPPED, detail="Stopped by the user before generation started")
        return StopResponse(video_id=job.id, status=JobStatus.STOPPED, message="Removed from the queue")

    # A worker owns the job: it watches the cancel flag, shuts the agent down and marks the job Stopped.
    await store.add_event(job.id, "Stop requested by the user", job.stage)
    return StopResponse(video_id=job.id, status=JobStatus.GENERATING, message="Stop requested; the worker is shutting the agent down")

"""API and job data models."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class JobStatus(StrEnum):
    """Lifecycle of a video request.

    ``InQueue``, ``Generating`` and ``Complete`` are the states from the spec;
    ``Stopped`` (after /StopGenerating) and ``Failed`` are terminal states the
    pipeline also needs to report honestly.
    """

    IN_QUEUE = "InQueue"
    GENERATING = "Generating"
    COMPLETE = "Complete"
    STOPPED = "Stopped"
    FAILED = "Failed"

    @property
    def is_terminal(self) -> bool:
        return self in (JobStatus.COMPLETE, JobStatus.STOPPED, JobStatus.FAILED)

    @classmethod
    def _missing_(cls, value: object) -> "JobStatus | None":
        # Records written before the rename stored "InQuery".
        return cls.IN_QUEUE if value == "InQuery" else None


class JobStage(StrEnum):
    """What is being produced right now while the job is ``Generating``."""

    TEXT_NARRATING = "TextNarrating"
    VIDEO_GENERATING = "VideoGenerating"
    PHOTO_GENERATING = "PhotoGenerating"
    AUDIO_GENERATING = "AudioGenerating"
    CREATE_A_FULL_VIDEO = "CreateAFullVideo"


class CreateVideoRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"prompt": "Why is the sky blue? Explain it simply."}]})

    # Whitespace is stripped before the length check, so "     " is rejected (422) instead of
    # starting a paid run on an empty prompt.
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=4000)] = Field(
        description="What the video should explain or show.")


class CreateVideoResponse(BaseModel):
    video_id: str = Field(description="ID of the queued job. Use it with /GetAStatus, /GetAVideo and /StopGenerating.")
    status: JobStatus
    queue_position: int | None = Field(default=None, description="1-based position in the queue.")


class StopRequest(BaseModel):
    video_id: str


class JobEvent(BaseModel):
    at: datetime
    stage: JobStage | None = None
    message: str


class AssetSummary(BaseModel):
    asset_id: str
    kind: str
    duration_seconds: float | None = None
    description: str | None = None
    accepted: bool | None = None


class StatusResponse(BaseModel):
    video_id: str
    status: JobStatus
    stage: JobStage | None = Field(default=None, description="What is being generated right now (null while queued).")
    stage_detail: str | None = Field(default=None, description="Human-readable detail about the current step.")
    queue_position: int | None = None
    prompt: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    video_url: str | None = Field(default=None, description="Download URL once status is Complete.")
    video_duration_seconds: float | None = None
    assets: list[AssetSummary] = Field(default_factory=list)
    recent_events: list[JobEvent] = Field(default_factory=list)


class StopResponse(BaseModel):
    video_id: str
    status: JobStatus
    message: str


class ErrorResponse(BaseModel):
    detail: str

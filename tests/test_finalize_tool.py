"""finalize_video must refuse a video without narration audio or without video footage."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from app import mcp_server
from app.config import Settings
from app.mcp_server import TimelineEntry, finalize_video


@pytest.fixture
async def job(store, tmp_path: Path, monkeypatch):
    settings = Settings(data_dir=tmp_path, openrouter_api_key="test")
    job_id = "job123"
    monkeypatch.setattr(mcp_server.JOB, "__dict__", {})  # reset cached properties
    mcp_server.JOB.__dict__.update({"id": job_id, "settings": settings, "store": store})
    await store.redis.hset(f"video:job:{job_id}", mapping={"id": job_id, "status": "Generating",
                                                           "created_at": "2026-01-01T00:00:00+00:00"})
    yield store, job_id, tmp_path


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


async def _add(store, job_id, asset_id, kind, path: Path, **extra):
    await store.put_asset(job_id, asset_id, {"kind": kind, "path": str(path), **extra})


async def test_declines_without_audio(job):
    store, job_id, tmp = job
    clip = tmp / "clip.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3", "-pix_fmt", "yuv420p", str(clip))
    await _add(store, job_id, "video_1", "video", clip, duration_seconds=3)
    with pytest.raises(ToolError, match="no narration audio"):
        await finalize_video("audio_1", [TimelineEntry(asset_id="video_1")])


async def test_declines_without_video_segment(job):
    store, job_id, tmp = job
    audio = tmp / "n.mp3"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:duration=4", str(audio))
    photo = tmp / "p.png"
    _ffmpeg("-f", "lavfi", "-i", "color=c=blue:size=640x360", "-frames:v", "1", str(photo))
    await _add(store, job_id, "audio_1", "audio", audio, duration_seconds=4)
    await _add(store, job_id, "photo_1", "photo", photo)
    with pytest.raises(ToolError, match="no video segment"):
        await finalize_video("audio_1", [TimelineEntry(asset_id="photo_1")])


async def test_renders_with_audio_and_video(job):
    store, job_id, tmp = job
    audio = tmp / "n.mp3"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:duration=6", str(audio))
    clip = tmp / "clip.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=854x480:rate=24:duration=4", "-pix_fmt", "yuv420p", str(clip))
    photo = tmp / "p.png"
    _ffmpeg("-f", "lavfi", "-i", "color=c=orange:size=1536x864", "-frames:v", "1", str(photo))
    await _add(store, job_id, "audio_1", "audio", audio, duration_seconds=6)
    await _add(store, job_id, "video_1", "video", clip, duration_seconds=4)
    await _add(store, job_id, "photo_1", "photo", photo)

    result = json.loads(await finalize_video(
        "audio_1", [TimelineEntry(asset_id="video_1"), TimelineEntry(asset_id="photo_1", transition="circleopen")]))
    assert result["status"] == "complete"
    assert result["duration_seconds"] == pytest.approx(6.6, abs=0.15)
    assert result["timeline"][1]["transition_in"] == "circleopen"
    job_record = await store.get(job_id)
    assert job_record.video_path and Path(job_record.video_path).is_file()


async def test_tool_server_exposes_the_tools():
    tools = {t.name for t in await mcp_server.server.list_tools()}
    assert {"web_search", "generate_narration_audio", "generate_video_segment", "generate_photo",
            "list_assets", "finalize_video"} <= tools

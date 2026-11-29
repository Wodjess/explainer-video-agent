from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.main import app
from app.schemas import JobStage, JobStatus


@pytest.fixture
async def client(store):
    app.state.store = store
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_create_and_status(client, store):
    r = await client.post("/CreateAVideo", json={"prompt": "Why is the sky blue?"})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "InQueue"
    assert body["queue_position"] == 1

    r2 = await client.post("/CreateAVideo", json={"prompt": "How do volcanoes work?"})
    assert r2.json()["queue_position"] == 2

    s = await client.get("/GetAStatus", params={"video_id": body["video_id"]})
    assert s.status_code == 200
    status = s.json()
    assert status["status"] == "InQueue"
    assert status["stage"] is None
    assert status["queue_position"] == 1
    assert status["recent_events"][0]["message"] == "Job queued"


async def test_validation_and_unknown_ids(client):
    assert (await client.post("/CreateAVideo", json={"prompt": ""})).status_code == 422
    assert (await client.get("/GetAStatus", params={"video_id": "nope"})).status_code == 404
    assert (await client.get("/GetAVideo", params={"video_id": "nope"})).status_code == 404
    assert (await client.post("/StopGenerating", json={"video_id": "nope"})).status_code == 404


async def test_stop_while_queued(client, store):
    vid = (await client.post("/CreateAVideo", json={"prompt": "Explain photosynthesis"})).json()["video_id"]
    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.json()["status"] == "Stopped"
    assert await store.claim_next(timeout=0.1) is None  # removed from the queue
    s = (await client.get("/GetAStatus", params={"video_id": vid})).json()
    assert s["status"] == "Stopped"
    # stopping again is a no-op
    again = await client.post("/StopGenerating", json={"video_id": vid})
    assert again.json()["status"] == "Stopped"


async def test_stop_while_generating_sets_flag(client, store):
    vid = (await client.post("/CreateAVideo", json={"prompt": "Explain tides"})).json()["video_id"]
    assert await store.claim_next(timeout=0.1) == vid
    await store.mark_started(vid)
    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.json()["status"] == "Generating"
    assert await store.is_cancelled(vid)


async def test_status_stage_and_download(client, store, tmp_path: Path):
    vid = (await client.post("/CreateAVideo", json={"prompt": "Explain rainbows"})).json()["video_id"]
    await store.claim_next(timeout=0.1)
    await store.mark_started(vid)
    await store.set_stage(vid, JobStage.VIDEO_GENERATING, "Generating video_1")

    s = (await client.get("/GetAStatus", params={"video_id": vid})).json()
    assert s["status"] == "Generating"
    assert s["stage"] == "VideoGenerating"
    assert s["stage_detail"] == "Generating video_1"
    assert (await client.get("/GetAVideo", params={"video_id": vid})).status_code == 409

    video = tmp_path / "final.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    await store.update(vid, video_path=str(video), video_duration=12.5)
    await store.mark_finished(vid, JobStatus.COMPLETE, detail="Video is ready to download")

    s = (await client.get("/GetAStatus", params={"video_id": vid})).json()
    assert s["status"] == "Complete"
    assert s["video_url"].endswith(f"/GetAVideo?video_id={vid}")
    r = await client.get("/GetAVideo", params={"video_id": vid})
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"
    assert r.content == video.read_bytes()


async def test_openapi_has_the_four_endpoints(client):
    paths = (await client.get("/openapi.json")).json()["paths"]
    assert {"/CreateAVideo", "/GetAStatus", "/GetAVideo", "/StopGenerating"} <= set(paths)

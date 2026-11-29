"""HTTP-level tests for app/main.py, run through httpx's ASGITransport against the fakeredis store."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from app.schemas import JobStage, JobStatus
from app.store import PROCESSING_KEY, QUEUE_KEY, cancel_key, job_key

ENDPOINTS = {"/CreateAVideo": "post", "/GetAStatus": "get", "/GetAVideo": "get", "/StopGenerating": "post"}


async def create(client, prompt: str = "Why is the sky blue?") -> dict:
    r = await client.post("/CreateAVideo", json={"prompt": prompt})
    assert r.status_code == 202, r.text
    return r.json()


async def status_of(client, video_id: str, **params) -> dict:
    r = await client.get("/GetAStatus", params={"video_id": video_id, **params})
    assert r.status_code == 200, r.text
    return r.json()


async def start(store, video_id: str) -> None:
    """Do what a worker does when it picks a job up: claim it, then mark it Generating."""
    assert await store.claim_next(timeout=0.1) == video_id
    await store.mark_started(video_id)


# --- /CreateAVideo ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "error_type"),
    [
        pytest.param({"prompt": ""}, "string_too_short", id="empty"),
        pytest.param({"prompt": "ab"}, "string_too_short", id="below-min-length"),
        pytest.param({"prompt": "x" * 4001}, "string_too_long", id="too-long"),
        pytest.param({}, "missing", id="missing-field"),
        pytest.param({"text": "Why is the sky blue?"}, "missing", id="wrong-field-name"),
        pytest.param({"prompt": None}, "string_type", id="null"),
        pytest.param({"prompt": 42}, "string_type", id="number"),
    ],
)
async def test_create_rejects_invalid_prompts_without_queueing(client, store, body, error_type):
    r = await client.post("/CreateAVideo", json=body)
    assert r.status_code == 422
    [error] = r.json()["detail"]
    assert error["type"] == error_type
    assert error["loc"] == ["body", "prompt"]
    assert await store.redis.llen(QUEUE_KEY) == 0
    assert await store.redis.keys("video:job:*") == []


async def test_create_rejects_a_body_that_is_not_json(client, store):
    r = await client.post("/CreateAVideo", content=b"Why is the sky blue?", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert await store.redis.llen(QUEUE_KEY) == 0


@pytest.mark.parametrize("length", [3, 4000])
async def test_create_accepts_prompts_at_the_length_limits(client, store, length):
    body = await create(client, "a" * length)
    assert (await store.get(body["video_id"])).prompt == "a" * length


async def test_create_returns_202_and_persists_a_queued_job(client, store):
    bodies = [await create(client, f"Explain topic number {n}") for n in range(1, 4)]
    assert [b["queue_position"] for b in bodies] == [1, 2, 3]

    body = bodies[0]
    assert set(body) == {"video_id", "status", "queue_position"}
    assert re.fullmatch(r"[0-9a-f]{32}", body["video_id"])
    assert body["status"] == "InQueue"
    assert len({b["video_id"] for b in bodies}) == 3

    job = await store.get(body["video_id"])
    assert job.prompt == "Explain topic number 1"
    assert job.status is JobStatus.IN_QUEUE
    assert job.stage is None
    assert job.stage_detail == "Waiting in the queue"
    assert job.started_at is job.finished_at is job.error is None
    # LPUSH in, consumed from the right: the oldest job sits at the consuming (right) end.
    assert await store.redis.lrange(QUEUE_KEY, 0, -1) == [b["video_id"] for b in reversed(bodies)]


async def test_create_strips_surrounding_whitespace(client, store):
    body = await create(client, "  \n Why is the sky blue?\t ")
    assert (await store.get(body["video_id"])).prompt == "Why is the sky blue?"


async def test_create_queue_position_counts_only_waiting_jobs(client, store):
    first = await create(client, "first prompt")
    await create(client, "second prompt")
    await start(store, first["video_id"])
    third = await create(client, "third prompt")
    assert third["queue_position"] == 2


@pytest.mark.parametrize("prompt", ["     ", "\n\t  a  \n"], ids=["whitespace-only", "one-char-after-strip"])
async def test_create_rejects_prompts_that_are_too_short_after_stripping(client, store, prompt):
    r = await client.post("/CreateAVideo", json={"prompt": prompt})
    assert r.status_code == 422, f"queued a job with prompt {(await store.get(r.json()['video_id'])).prompt!r}"


# --- /GetAStatus -------------------------------------------------------------------------------------


async def test_status_of_unknown_id_is_404_with_detail(client):
    r = await client.get("/GetAStatus", params={"video_id": "nope"})
    assert r.status_code == 404
    assert r.json() == {"detail": "No video with id 'nope'"}


async def test_status_requires_video_id(client):
    r = await client.get("/GetAStatus")
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["query", "video_id"]


async def test_status_reports_queue_position_of_every_waiting_job(client, store):
    ids = [(await create(client, f"prompt {n}"))["video_id"] for n in range(3)]
    assert [(await status_of(client, i))["queue_position"] for i in ids] == [1, 2, 3]

    # The first job is claimed by a worker: it leaves the queue and the others move up.
    await start(store, ids[0])
    statuses = [await status_of(client, i) for i in ids]
    assert [s["status"] for s in statuses] == ["Generating", "InQueue", "InQueue"]
    assert [s["queue_position"] for s in statuses] == [None, 1, 2]

    # Its worker dies; the orphan sweep puts it back at the consuming end, ahead of the waiting jobs.
    await store.redis.hset(job_key(ids[0]), "heartbeat", f"{time.time() - 600:.0f}")
    assert await store.requeue_orphans(stale_after=90) == [ids[0]]
    statuses = [await status_of(client, i) for i in ids]
    assert [s["status"] for s in statuses] == ["InQueue"] * 3
    assert [s["queue_position"] for s in statuses] == [1, 2, 3]
    assert statuses[0]["stage"] is None
    assert statuses[0]["stage_detail"] == "Re-queued after its worker stopped"


async def test_status_while_generating_shows_stage_and_detail(client, store):
    vid = (await create(client))["video_id"]
    await start(store, vid)
    s = await status_of(client, vid)
    assert s["status"] == "Generating"
    assert s["stage"] == "TextNarrating"
    assert s["stage_detail"] == "Agent is planning the video and writing the narration"
    assert s["queue_position"] is None
    assert s["started_at"] is not None
    assert s["finished_at"] is s["error"] is s["video_url"] is None

    for stage in JobStage:
        detail = f"working on {stage.value}"
        await store.set_stage(vid, stage, detail)
        s = await status_of(client, vid, events=1)
        assert (s["status"], s["stage"], s["stage_detail"]) == ("Generating", stage.value, detail)
        assert s["recent_events"] == [{"at": s["recent_events"][0]["at"], "stage": stage.value, "message": detail}]


async def test_status_events_query_returns_the_newest_events_oldest_first(client, store):
    vid = (await create(client))["video_id"]
    for n in range(1, 15):
        await store.add_event(vid, f"step {n}", JobStage.TEXT_NARRATING if n % 2 else None)

    default = (await status_of(client, vid))["recent_events"]
    assert [e["message"] for e in default] == [f"step {n}" for n in range(5, 15)]  # default is 10

    last3 = (await status_of(client, vid, events=3))["recent_events"]
    assert [e["message"] for e in last3] == ["step 12", "step 13", "step 14"]
    assert [e["stage"] for e in last3] == [None, "TextNarrating", None]

    assert (await status_of(client, vid, events=0))["recent_events"] == []
    everything = (await status_of(client, vid, events=100))["recent_events"]
    assert [e["message"] for e in everything] == ["Job queued"] + [f"step {n}" for n in range(1, 15)]


@pytest.mark.parametrize(
    ("events", "error_type"),
    [("101", "less_than_equal"), ("-1", "greater_than_equal"), ("lots", "int_parsing")],
)
async def test_status_events_query_out_of_bounds_is_422(client, events, error_type):
    vid = (await create(client))["video_id"]
    r = await client.get("/GetAStatus", params={"video_id": vid, "events": events})
    assert r.status_code == 422
    [error] = r.json()["detail"]
    assert (error["loc"], error["type"]) == (["query", "events"], error_type)


async def test_status_lists_assets_by_creation_time_with_mapped_fields(client, store):
    vid = (await create(client))["video_id"]
    await store.put_asset(vid, "video_1", {
        "kind": "video", "path": "/data/video_1.mp4", "duration_seconds": 6.04, "prompt": "Sunlight scattering",
        "accepted": True, "score": 8, "issues": [], "created_at": "2026-11-29T10:00:02+00:00",
    })
    await store.put_asset(vid, "photo_1", {
        "kind": "photo", "path": "/data/photo_1.png", "prompt": "A red sunset", "description": "not used: prompt wins",
        "accepted": False, "created_at": "2026-11-29T10:00:03+00:00",
    })
    await store.put_asset(vid, "audio_1", {
        "kind": "audio", "path": "/data/audio_1.mp3", "duration_seconds": 41.5, "description": "Why is the sky…",
        "script": "Why is the sky blue? ...", "accepted": True, "created_at": "2026-11-29T10:00:01+00:00",
    })
    await store.put_asset(vid, "legacy", {"path": "/data/legacy.bin"})  # no kind and no created_at

    assets = (await status_of(client, vid))["assets"]
    assert assets == [
        {"asset_id": "legacy", "kind": "unknown", "duration_seconds": None, "description": None, "accepted": None},
        {"asset_id": "audio_1", "kind": "audio", "duration_seconds": 41.5, "description": "Why is the sky…",
         "accepted": True},
        {"asset_id": "video_1", "kind": "video", "duration_seconds": 6.04, "description": "Sunlight scattering",
         "accepted": True},
        {"asset_id": "photo_1", "kind": "photo", "duration_seconds": None, "description": "A red sunset",
         "accepted": False},
    ]


async def test_video_url_is_present_only_when_complete(client, store, tmp_path: Path):
    queued, generating, stopped, failed, complete = [
        (await create(client, f"prompt {name}"))["video_id"] for name in ("q", "g", "s", "f", "c")
    ]
    for vid in (generating, stopped, failed, complete):
        assert await store.remove_from_queue(vid)
    await store.mark_started(generating)
    await store.mark_finished(stopped, JobStatus.STOPPED, detail="Stopped by the user")
    await store.mark_finished(failed, JobStatus.FAILED, error="Unknown failure")
    video = tmp_path / "final.mp4"
    video.write_bytes(b"fake mp4")
    await store.update(complete, video_path=str(video), video_duration=12.5)
    await store.mark_finished(complete, JobStatus.COMPLETE, detail="Video is ready to download")

    for vid in (queued, generating, stopped, failed):
        assert (await status_of(client, vid))["video_url"] is None
    done = await status_of(client, complete)
    assert done["video_url"] == f"http://test/GetAVideo?video_id={complete}"
    assert done["video_duration_seconds"] == 12.5
    assert done["queue_position"] is None
    assert done["finished_at"] is not None


async def test_failed_job_reports_its_error(client, store):
    vid = (await create(client))["video_id"]
    await start(store, vid)
    await store.mark_finished(vid, JobStatus.FAILED, error="Timed out after 60s")
    s = await status_of(client, vid)
    assert s["status"] == "Failed"
    assert s["error"] == "Timed out after 60s"
    assert s["finished_at"] is not None
    assert s["video_url"] is s["queue_position"] is None
    assert s["recent_events"][-1]["message"] == "Timed out after 60s"


async def test_legacy_inquery_record_is_reported_as_inqueue(client, store):
    vid = "0123456789abcdef0123456789abcdef"
    await store.redis.hset(job_key(vid), mapping={
        "id": vid, "prompt": "an old job", "status": "InQuery", "stage": "", "stage_detail": "Waiting in the queue",
        "created_at": "2026-11-01T09:00:00+00:00", "updated_at": "2026-11-01T09:00:00+00:00",
    })
    await store.redis.lpush(QUEUE_KEY, vid)
    s = await status_of(client, vid)
    assert s["status"] == "InQueue"
    assert s["queue_position"] == 1
    # The old record can still be stopped like any queued job.
    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.json()["status"] == "Stopped"
    assert await store.redis.llen(QUEUE_KEY) == 0


# --- /GetAVideo --------------------------------------------------------------------------------------


async def test_get_video_of_unknown_id_is_404(client):
    r = await client.get("/GetAVideo", params={"video_id": "nope"})
    assert r.status_code == 404
    assert r.json() == {"detail": "No video with id 'nope'"}


async def test_get_video_requires_video_id(client):
    assert (await client.get("/GetAVideo")).status_code == 422


@pytest.mark.parametrize(
    ("state", "detail"),
    [
        ("queued", "Video is not ready: status=InQueue"),
        ("generating", "Video is not ready: status=Generating, stage=TextNarrating"),
        ("photo", "Video is not ready: status=Generating, stage=PhotoGenerating"),
        ("rendering-file-already-on-disk", "Video is not ready: status=Generating, stage=CreateAFullVideo"),
        ("stopped", "Video is not ready: status=Stopped"),
        ("failed", "Video is not ready: status=Failed"),
    ],
)
async def test_get_video_is_409_until_complete(client, store, tmp_path: Path, state, detail):
    vid = (await create(client))["video_id"]
    if state == "stopped":
        await store.mark_finished(vid, JobStatus.STOPPED)
    elif state == "failed":
        await store.mark_finished(vid, JobStatus.FAILED, error="boom")
    elif state != "queued":
        await start(store, vid)
        if state == "photo":
            await store.set_stage(vid, JobStage.PHOTO_GENERATING, "Generating photo_1 (take 1)")
        elif state == "rendering-file-already-on-disk":
            video = tmp_path / "final.mp4"
            video.write_bytes(b"partially written")
            await store.update(vid, video_path=str(video))
            await store.set_stage(vid, JobStage.CREATE_A_FULL_VIDEO, "Rendering the final cut")
    r = await client.get("/GetAVideo", params={"video_id": vid})
    assert r.status_code == 409
    assert r.json() == {"detail": detail}


@pytest.mark.parametrize("video_path", ["missing-file", "no-path", "directory"])
async def test_get_video_is_404_when_complete_but_the_file_is_missing(client, store, tmp_path: Path, video_path):
    vid = (await create(client))["video_id"]
    path = {"missing-file": str(tmp_path / "gone.mp4"), "no-path": None, "directory": str(tmp_path)}[video_path]
    await store.update(vid, video_path=path)
    await store.mark_finished(vid, JobStatus.COMPLETE, detail="Video is ready to download")
    r = await client.get("/GetAVideo", params={"video_id": vid})
    assert r.status_code == 404
    assert r.json() == {"detail": "Video file is missing on the server"}


async def test_get_video_streams_the_mp4_as_an_attachment(client, store, tmp_path: Path):
    vid = (await create(client))["video_id"]
    payload = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 1024  # > 1 chunk of FileResponse
    video = tmp_path / "final.mp4"
    video.write_bytes(payload)
    await store.update(vid, video_path=str(video), video_duration=3.0)
    await store.mark_finished(vid, JobStatus.COMPLETE, detail="Video is ready to download")

    r = await client.get("/GetAVideo", params={"video_id": vid})
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"
    assert r.headers["content-length"] == str(len(payload))
    assert r.headers["content-disposition"] == f'attachment; filename="{vid}.mp4"'
    assert r.content == payload


# --- /StopGenerating ---------------------------------------------------------------------------------


async def test_stop_queued_job_marks_it_stopped_and_the_rest_move_up(client, store):
    a, b, c = [(await create(client, f"prompt {n}"))["video_id"] for n in "abc"]
    r = await client.post("/StopGenerating", json={"video_id": b})
    assert r.status_code == 200
    assert r.json() == {"video_id": b, "status": "Stopped", "message": "Removed from the queue"}

    s = await status_of(client, b)
    assert s["status"] == "Stopped"
    assert s["stage_detail"] == "Stopped by the user before generation started"
    assert s["finished_at"] is not None
    assert s["queue_position"] is None
    assert s["recent_events"][-1]["message"] == "Stopped by the user before generation started"
    assert await store.is_cancelled(b)

    assert [(await status_of(client, v))["queue_position"] for v in (a, c)] == [1, 2]
    assert [await store.claim_next(timeout=0.1) for _ in range(3)] == [a, c, None]


async def test_stop_generating_job_sets_the_cancel_flag_for_the_worker(client, store):
    vid = (await create(client))["video_id"]
    await start(store, vid)
    await store.set_stage(vid, JobStage.VIDEO_GENERATING, "Generating video_2 (take 1)")

    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.status_code == 200
    assert r.json() == {"video_id": vid, "status": "Generating",
                        "message": "Stop requested; the worker is shutting the agent down"}
    assert await store.is_cancelled(vid)
    # The API does not finish the job itself: the worker owns it and will mark it Stopped.
    s = await status_of(client, vid)
    assert (s["status"], s["finished_at"]) == ("Generating", None)
    assert s["recent_events"][-1]["message"] == "Stop requested by the user"
    assert s["recent_events"][-1]["stage"] == "VideoGenerating"
    assert await store.redis.lrange(PROCESSING_KEY, 0, -1) == [vid]


@pytest.mark.parametrize("final", [JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.STOPPED])
async def test_stop_terminal_job_is_a_noop(client, store, final):
    vid = (await create(client))["video_id"]
    await start(store, vid)
    await store.mark_finished(vid, final, error="boom" if final is JobStatus.FAILED else None)
    record = await store.redis.hgetall(job_key(vid))
    events = await store.events(vid, limit=100)

    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.status_code == 200
    assert r.json() == {"video_id": vid, "status": final.value,
                        "message": f"Job already finished with status {final.value}"}
    assert not await store.redis.exists(cancel_key(vid))
    assert await store.redis.hgetall(job_key(vid)) == record
    assert await store.events(vid, limit=100) == events


async def test_stop_right_after_a_worker_claimed_the_job(client, store, worker, agent):
    """Race: the job left the queue (BLMOVE) but the worker has not marked it Generating yet."""
    vid = (await create(client))["video_id"]
    assert await store.claim_next(timeout=0.1) == vid
    assert (await store.get(vid)).status is JobStatus.IN_QUEUE

    r = await client.post("/StopGenerating", json={"video_id": vid})
    assert r.status_code == 200
    assert r.json() == {"video_id": vid, "status": "Generating",
                        "message": "Stop requested; the worker is shutting the agent down"}
    assert (await store.get(vid)).status is JobStatus.IN_QUEUE  # not finished by the API...
    assert await store.is_cancelled(vid)
    assert (await store.events(vid, limit=1))[0]["message"] == "Stop requested by the user"

    # ...the worker that claimed it sees the flag before starting the agent.
    await worker.slots.acquire()
    await worker.process(vid)
    assert agent.runs == []
    s = await status_of(client, vid)
    assert s["status"] == "Stopped"
    assert s["stage_detail"] == "Stopped by the user before generation started"
    assert await store.redis.llen(PROCESSING_KEY) == 0


async def test_stop_of_unknown_id_is_404_and_body_is_validated(client):
    r = await client.post("/StopGenerating", json={"video_id": "nope"})
    assert (r.status_code, r.json()) == (404, {"detail": "No video with id 'nope'"})
    r = await client.post("/StopGenerating", json={})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "video_id"]


# --- /health, / and the docs -------------------------------------------------------------------------


async def test_health_pings_redis(client, store, monkeypatch):
    pings = []
    ping = store.ping

    async def counting_ping() -> bool:
        pings.append(True)
        return await ping()

    monkeypatch.setattr(store, "ping", counting_ping)
    r = await client.get("/health")
    assert (r.status_code, r.json()) == (200, {"status": "ok"})
    assert pings == [True]


async def test_root_redirects_to_swagger_ui(client):
    r = await client.get("/")
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"
    docs = await client.get("/docs")
    assert docs.status_code == 200
    assert "swagger-ui" in docs.text
    assert "/openapi.json" in docs.text


# --- OpenAPI schema ----------------------------------------------------------------------------------


async def test_openapi_documents_exactly_the_four_endpoints(client):
    schema = (await client.get("/openapi.json")).json()
    paths = schema["paths"]
    assert set(paths) == set(ENDPOINTS)  # /health and / are hidden
    for path, method in ENDPOINTS.items():
        assert set(paths[path]) == {method}
        assert paths[path][method]["tags"] == ["Video"]

    assert "202" in paths["/CreateAVideo"]["post"]["responses"]
    video_responses = paths["/GetAVideo"]["get"]["responses"]
    assert "video/mp4" in video_responses["200"]["content"]
    assert {"404", "409"} <= set(video_responses)
    assert "404" in paths["/GetAStatus"]["get"]["responses"]
    assert "404" in paths["/StopGenerating"]["post"]["responses"]

    events = next(p for p in paths["/GetAStatus"]["get"]["parameters"] if p["name"] == "events")
    assert (events["schema"]["minimum"], events["schema"]["maximum"], events["schema"]["default"]) == (0, 100, 10)
    prompt = schema["components"]["schemas"]["CreateVideoRequest"]["properties"]["prompt"]
    assert (prompt["minLength"], prompt["maxLength"]) == (3, 4000)


async def test_openapi_status_enum_says_inqueue_not_inquery(client):
    r = await client.get("/openapi.json")
    schemas = r.json()["components"]["schemas"]
    assert schemas["JobStatus"]["enum"] == ["InQueue", "Generating", "Complete", "Stopped", "Failed"]
    assert schemas["JobStage"]["enum"] == [
        "TextNarrating", "VideoGenerating", "PhotoGenerating", "AudioGenerating", "CreateAFullVideo",
    ]
    assert "InQuery" not in r.text

"""OpenRouterClient.generate_video: Wan 3.0 submit body, billing-safe retries, polling and download."""

from __future__ import annotations

import httpx
import pytest

from app.openrouter import OpenRouterError

SUBMIT = "/api/v1/videos"
POLL = "/api/v1/videos/job-1"
CONTENT = "/api/v1/videos/job-1/content"
SIGNED = "https://cdn.example/wan/job-1.mp4"


def job(status: str, **extra) -> dict:
    return {"id": "job-1", "status": status, **extra}


async def generate(orc, tmp_path, **kwargs):
    params = {"duration": 6, "resolution": "720p", "aspect_ratio": "16:9"}
    params.update(kwargs)
    return await orc.generate_video("A red fox runs through snow, tracking shot.", tmp_path / "clip.mp4", **params)


def submitted(router, url=SUBMIT) -> dict:
    (body,) = router.bodies("POST", url)
    return body


# ----------------------------------------------------------------------------- submit body
async def test_text_to_video_submit_body(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1", "status": "pending"}))
    router.on("GET", POLL, router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path, duration=6.0)
    body = submitted(router)
    assert body == {
        "model": "alibaba/wan-3.0",
        "prompt": "A red fox runs through snow, tracking shot.",
        "duration": 6,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "generate_audio": False,
    }
    assert type(body["duration"]) is int


async def test_image_to_video_submit_body_with_seed(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path, duration=8, resolution="1080p", aspect_ratio="9:16", seed=8926,
                   start_image_url="https://img.example/start.png")
    assert submitted(router) == {
        "model": "alibaba/wan-3.0",
        "prompt": "A red fox runs through snow, tracking shot.",
        "duration": 8,
        "resolution": "1080p",
        "aspect_ratio": "9:16",
        "generate_audio": False,
        "seed": 8926,
        "frame_images": [{"type": "image_url", "image_url": {"url": "https://img.example/start.png"},
                          "frame_type": "first_frame"}],
    }


async def test_seed_zero_is_still_sent(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path, seed=0)
    assert submitted(router)["seed"] == 0


# ----------------------------------------------------------------------------- submit retries (billing)
@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_submit_5xx_is_not_retried_to_avoid_double_billing(orc, router, clock, tmp_path, status):
    router.on("POST", SUBMIT, router.json_reply({"error": {"message": "upstream error"}}, status=status))
    with pytest.raises(OpenRouterError, match=f"POST videos -> HTTP {status}: upstream error") as info:
        await generate(orc, tmp_path)
    assert info.value.status == status
    assert len(router.requests) == 1  # one submit, no retry and no polling
    assert clock.sleeps == []


@pytest.mark.parametrize("error", [httpx.ConnectError("connection reset"), httpx.ReadTimeout("read timed out")],
                         ids=["connect-error", "read-timeout"])
async def test_submit_transport_error_is_not_retried(orc, router, clock, tmp_path, error):
    router.on("POST", SUBMIT, error)
    with pytest.raises(OpenRouterError, match=f"POST videos failed: {type(error).__name__}"):
        await generate(orc, tmp_path)
    assert len(router.requests) == 1
    assert clock.sleeps == []


async def test_submit_rate_limit_is_retried(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"error": {"message": "rate limited"}}, status=429,
                                                headers={"Retry-After": "4"}),
              router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert len(router.sent("POST", SUBMIT)) == 2
    assert clock.sleeps[0] == 4.0


async def test_submit_402_with_retry_after_is_retried(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"error": {"message": "in-flight budget full"}}, status=402,
                                                headers={"Retry-After": "9"}),
              router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert len(router.sent("POST", SUBMIT)) == 2
    assert clock.sleeps[0] == 9.0


async def test_submit_402_without_retry_after_fails_at_once(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"error": {"message": "Insufficient credits"}}, status=402))
    with pytest.raises(OpenRouterError, match="HTTP 402: Insufficient credits") as info:
        await generate(orc, tmp_path)
    assert info.value.status == 402
    assert len(router.requests) == 1
    assert clock.sleeps == []


async def test_submit_without_job_id_raises(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"status": "rejected", "error": {"message": "prompt refused"}}))
    with pytest.raises(OpenRouterError, match="video submit returned no job id: prompt refused"):
        await generate(orc, tmp_path)
    assert router.sent("GET", POLL) == []


# ----------------------------------------------------------------------------- polling
async def test_polls_until_completed_and_reports_progress(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1", "status": "pending"}))
    router.on("GET", POLL,
              router.json_reply(job("pending")),
              router.json_reply(job("in_progress", progress=10)),
              router.json_reply(job("in_progress", progress=10)),  # unchanged: no new message
              router.json_reply(job("in_progress", status_detail="generating", progress=55)),
              router.json_reply(job("completed", urls=[SIGNED], usage={"cost": 0.6})))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    messages: list[str] = []

    async def on_progress(message: str) -> None:
        messages.append(message)

    result = await generate(orc, tmp_path, on_progress=on_progress, poll_seconds=10)
    assert messages == ["provider status: pending", "provider status: in_progress 10%",
                        "provider status: generating 55%"]
    assert len(router.sent("GET", POLL)) == 5
    assert clock.sleeps == [5.0, 10.0, 10.0, 10.0, 10.0]  # first wait is min(poll, 5 s)
    assert result == {"job_id": "job-1", "cost": 0.6}


async def test_short_poll_interval_is_used_for_the_first_wait(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("in_progress")), router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path, poll_seconds=2)
    assert clock.sleeps == [2.0, 2.0]


async def test_transient_poll_errors_are_retried(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply({"error": {"message": "busy"}}, status=503),
              router.json_reply(job("completed", urls=[SIGNED])))
    router.on("GET", SIGNED, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert len(router.sent("GET", POLL)) == 2


@pytest.mark.parametrize("status", ["failed", "cancelled", "expired"])
async def test_terminal_status_raises_with_the_error_text(orc, router, tmp_path, status):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(status, error="content policy violation")))
    with pytest.raises(OpenRouterError, match=f"video job job-1 {status}: content policy violation") as info:
        await generate(orc, tmp_path)
    assert info.value.body["status"] == status
    assert len(router.sent("GET", POLL)) == 1
    assert not (tmp_path / "clip.mp4").exists()


async def test_terminal_status_without_error_uses_the_status_detail(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("failed", status_detail="provider timed out")))
    with pytest.raises(OpenRouterError, match="video job job-1 failed: provider timed out"):
        await generate(orc, tmp_path)


async def test_poll_timeout(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("in_progress", progress=3)))
    messages: list[str] = []

    async def on_progress(message: str) -> None:
        messages.append(message)

    with pytest.raises(OpenRouterError, match="video job job-1 did not finish within 25s"):
        await generate(orc, tmp_path, poll_seconds=10, timeout_seconds=25, on_progress=on_progress)
    # virtual time: polls at t=5, 15, 25 are within the deadline, the one at t=35 is not
    assert len(router.sent("GET", POLL)) == 4
    assert messages == ["provider status: in_progress 3%"]
    assert not [url for url in router.urls if "content" in url or "cdn.example" in url]


# ----------------------------------------------------------------------------- download
async def test_download_prefers_the_first_signed_url(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(
        "completed", urls=[SIGNED + "?sig=1", "https://cdn.example/wan/job-1-b.mp4?sig=2"],
        unsigned_urls=["/api/v1/videos/job-1/content?index=0"], usage={"cost": 0.6})))
    router.on("GET", SIGNED, router.bytes_reply(b"SIGNED-MP4", content_type="video/mp4"))
    result = await generate(orc, tmp_path)
    assert (tmp_path / "clip.mp4").read_bytes() == b"SIGNED-MP4"
    assert result == {"job_id": "job-1", "cost": 0.6}
    (download,) = router.sent("GET", SIGNED)
    assert download.url.params["sig"] == "1"
    assert "authorization" not in download.headers  # a provider URL never gets the OpenRouter key
    assert router.sent("GET", CONTENT) == []


async def test_download_falls_back_to_unsigned_url_with_auth(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(
        "completed", urls=[SIGNED], unsigned_urls=["/api/v1/videos/job-1/content?index=0"])))
    router.on("GET", SIGNED, router.bytes_reply(b"AccessDenied", status=403, content_type="application/xml"))
    router.on("GET", CONTENT, router.bytes_reply(b"UNSIGNED-MP4", content_type="video/mp4"))
    result = await generate(orc, tmp_path)
    assert (tmp_path / "clip.mp4").read_bytes() == b"UNSIGNED-MP4"
    assert result == {"job_id": "job-1", "cost": None}
    assert len(router.sent("GET", SIGNED)) == 1  # a 403 is not retried
    (fallback,) = router.sent("GET", CONTENT)
    assert str(fallback.url) == "https://openrouter.ai/api/v1/videos/job-1/content?index=0"
    assert fallback.headers["authorization"] == "Bearer test-key"


async def test_download_retries_409_not_ready(orc, router, clock, tmp_path):
    not_ready = router.json_reply({"error": {"message": "video not ready"}}, status=409)
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", unsigned_urls=["api/v1/videos/job-1/content?index=0"])))
    router.on("GET", CONTENT, not_ready, not_ready, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert (tmp_path / "clip.mp4").read_bytes() == b"MP4"
    assert len(router.sent("GET", CONTENT)) == 3
    assert clock.sleeps[-2:] == [5, 5]


async def test_download_gives_a_candidate_three_tries_on_409_then_moves_on(orc, router, clock, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(
        "completed", urls=[SIGNED], unsigned_urls=["/api/v1/videos/job-1/content?index=0"])))
    router.on("GET", SIGNED, router.bytes_reply(b"not ready", status=409))
    router.on("GET", CONTENT, router.bytes_reply(b"MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert len(router.sent("GET", SIGNED)) == 3
    assert len(router.sent("GET", CONTENT)) == 1
    assert (tmp_path / "clip.mp4").read_bytes() == b"MP4"


async def test_download_uses_the_default_content_url_when_none_is_listed(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job("completed", usage={"cost": 0.3})))
    router.on("GET", CONTENT, router.bytes_reply(b"DEFAULT-MP4", content_type="video/mp4"))
    result = await generate(orc, tmp_path)
    (request,) = router.sent("GET", CONTENT)
    assert str(request.url) == "https://openrouter.ai/api/v1/videos/job-1/content?index=0"
    assert request.headers["authorization"] == "Bearer test-key"
    assert (tmp_path / "clip.mp4").read_bytes() == b"DEFAULT-MP4"
    assert result == {"job_id": "job-1", "cost": 0.3}


async def test_download_failure_on_every_candidate_raises(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(
        "completed", urls=[SIGNED], unsigned_urls=["/api/v1/videos/job-1/content?index=0"])))
    router.on("GET", SIGNED, router.bytes_reply(b"gone", status=410))
    router.on("GET", CONTENT, router.bytes_reply(b"missing", status=404))
    # Query strings are stripped from error messages on purpose (presigned URLs carry tokens).
    with pytest.raises(OpenRouterError, match=r"could not download video job-1: download https://openrouter.ai/"
                                              r"api/v1/videos/job-1/content -> HTTP 404"):
        await generate(orc, tmp_path)
    assert [r.url.host for r in router.requests[-2:]] == ["cdn.example", "openrouter.ai"]


async def test_transport_error_on_signed_url_falls_back_to_unsigned_url(orc, router, tmp_path):
    router.on("POST", SUBMIT, router.json_reply({"id": "job-1"}))
    router.on("GET", POLL, router.json_reply(job(
        "completed", urls=[SIGNED], unsigned_urls=["/api/v1/videos/job-1/content?index=0"])))
    router.on("GET", SIGNED, httpx.ReadTimeout("read timed out"))
    router.on("GET", CONTENT, router.bytes_reply(b"UNSIGNED-MP4", content_type="video/mp4"))
    await generate(orc, tmp_path)
    assert (tmp_path / "clip.mp4").read_bytes() == b"UNSIGNED-MP4"

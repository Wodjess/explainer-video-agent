"""Job-stage tracking of the MCP tools: what /GetAStatus shows while a tool runs and afterwards,
parallel activities, and the cancel flag."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from app import mcp_server
from app.judge import Verdict
from app.mcp_server import TimelineEntry
from app.openrouter import OpenRouterError
from app.schemas import JobStage
from app.webpage import WebPage

REVIEWING = "Agent is reviewing results and planning the next step"


def _page(url: str, text: str = "Readable article text. " * 50) -> WebPage:
    return WebPage(url, url, "Article", text, "text/html", "direct")


async def _assert_reviewing(job) -> None:
    assert await job.stage() == ("TextNarrating", REVIEWING)
    assert await job.active() == {}


# --------------------------------------------------------------------------------------------
# one stage per tool, then back to TextNarrating "reviewing"
# --------------------------------------------------------------------------------------------
async def test_web_search_shows_research_stage_then_reviewing(job):
    result = json.loads(await mcp_server.web_search("why is the sky blue", max_results=3))

    assert result["query"] == "why is the sky blue" and len(result["sources"]) == 2
    (call,) = job.client.called("web_search")
    assert call.args == {"query": "why is the sky blue", "max_results": 3}
    assert (call.stage, call.detail) == ("TextNarrating", "Researching the web: why is the sky blue")
    await _assert_reviewing(job)
    events = await job.events()
    assert ("TextNarrating", "Researching the web: why is the sky blue") in events
    assert events[-1] == ("TextNarrating", "Web search returned 2 source(s)")


async def test_long_queries_are_shortened_in_the_stage_detail(job):
    query = "history of " + "very " * 40 + "long query"
    await mcp_server.web_search(query)
    (call,) = job.client.called("web_search")
    assert call.detail.startswith("Researching the web: history of very")
    assert call.detail.endswith("…") and len(call.detail) == len("Researching the web: ") + 90


async def test_open_web_page_shows_reading_stage_then_reviewing(job, monkeypatch):
    seen = {}

    async def fake_read(url, settings, client=None):
        seen["stage"] = await job.stage()
        seen["settings"], seen["client"] = settings, client
        return _page(url, "x" * 1000)

    monkeypatch.setattr(mcp_server, "read_web_page", fake_read)
    await mcp_server.open_web_page("https://example.org/article")

    assert seen["stage"] == ("TextNarrating", "Reading web page: https://example.org/article")
    assert seen["settings"] is job.settings and seen["client"] is job.client
    await _assert_reviewing(job)
    assert (await job.events())[-1] == ("TextNarrating", "Read web page (1000 chars from 0, via direct): "
                                                         "https://example.org/article")


async def test_narration_shows_audio_stage_then_reviewing(job):
    await mcp_server.generate_narration_audio("Sunlight scatters off the tiny molecules of air.")

    (call,) = job.client.called("speech")
    assert (call.stage, call.detail) == ("AudioGenerating", "Voicing the narration (8 words)")
    await _assert_reviewing(job)
    events = await job.events()
    assert ("AudioGenerating", "Voicing the narration (8 words)") in events
    assert events[-1] == ("AudioGenerating", "Narration ready: audio_1 (4.0s)")


async def test_video_segment_shows_generation_progress_and_judging(job):
    prompt = "A slow dolly shot across a misty pine forest at dawn"

    async def provider_progress(call):
        await call.args["on_progress"]("provider status: in_progress 40%")
        call.extra["after_progress"] = await job.stage()

    job.client.video_hook = provider_progress
    await mcp_server.generate_video_segment(prompt, 5)

    (call,) = job.client.called("generate_video")
    assert (call.stage, call.detail) == ("VideoGenerating", f"Generating video_1 (5s, take 1/3): {prompt}")
    assert call.extra["after_progress"] == ("VideoGenerating",
                                            "Generating video_1 (take 1): provider status: in_progress 40%")
    (judged,) = job.judge.calls
    assert (judged.stage, judged.detail) == ("VideoGenerating", "Checking video_1 take 1 for artifacts (GLM-5.3 Flash)")
    await _assert_reviewing(job)

    events = await job.events()
    assert ("VideoGenerating", f"Generating video_1 (5s, take 1/3): {prompt}") in events
    assert ("VideoGenerating", "Checking video_1 take 1 for artifacts (GLM-5.3 Flash)") in events
    assert events[-1] == ("VideoGenerating", "Judge accepted video_1 take 1 (score 8)")
    # provider progress updates the status but is not logged as an event
    assert not any("provider status" in message for _, message in events)


async def test_photo_shows_photo_stage_then_reviewing(job):
    prompt = "A red apple on a rustic wooden table, soft window light"
    await mcp_server.generate_photo(prompt)

    (call,) = job.client.called("generate_image")
    assert (call.stage, call.detail) == ("PhotoGenerating", f"Generating photo_1 (take 1/3): {prompt}")
    (judged,) = job.judge.calls
    assert (judged.stage, judged.detail) == ("PhotoGenerating", "Checking photo_1 take 1 (GLM-5.3 Flash)")
    await _assert_reviewing(job)
    assert (await job.events())[-1] == ("PhotoGenerating", "Judge accepted photo_1 take 1 (score 8)")


async def test_rejected_takes_are_logged_with_their_issues(job):
    job.judge.queue(Verdict(False, 3, ["melting hands", "flicker"], method="video"))
    await mcp_server.generate_video_segment("A potter shaping clay on a wheel", 4)
    events = await job.events()
    assert ("VideoGenerating", "Judge rejected video_1 take 1 (score 3): melting hands; flicker") in events
    assert ("VideoGenerating", "Generating video_1 (4s, take 2/3): A potter shaping clay on a wheel") in events


async def test_finalize_shows_assembly_stage_then_rendered(job, media, monkeypatch):
    await job.add_asset("audio_1", "audio", media.tone(3.0), duration_seconds=3.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    seen = {}
    real_compose = mcp_server.compose

    async def spy(*args, **kwargs):
        seen["stage"] = await job.stage()
        return await real_compose(*args, **kwargs)

    monkeypatch.setattr(mcp_server, "compose", spy)
    result = json.loads(await mcp_server.finalize_video("audio_1", [TimelineEntry(asset_id="video_1")]))

    assert result["status"] == "complete"
    assert seen["stage"] == ("CreateAFullVideo", "Assembling 1 items with transitions over the narration")
    # finalize is the last step: it leaves CreateAFullVideo showing instead of "reviewing"
    assert await job.stage() == ("CreateAFullVideo", "Final video rendered")
    assert await job.active() == {}
    events = await job.events()
    assert ("CreateAFullVideo", "Assembling 1 items with transitions over the narration") in events
    assert events[-1][0] == "CreateAFullVideo" and events[-1][1].startswith("Final video rendered (")


async def _fail_search(job):
    job.client.search_error = OpenRouterError("chat error: upstream timeout")
    await mcp_server.web_search("volcano eruptions")


async def _fail_video(job):
    job.client.video_errors = [OpenRouterError("POST videos -> HTTP 500: provider down", status=500)]
    await mcp_server.generate_video_segment("A lava flow at night, wide shot", 4)


async def _fail_photo(job):
    job.client.image_errors = [OpenRouterError("POST images -> HTTP 503", status=503)]
    await mcp_server.generate_photo("A cross-section diagram of a volcano")


async def _fail_speech(job):
    job.client.speech_error = OpenRouterError("POST audio/speech -> HTTP 500", status=500)
    await mcp_server.generate_narration_audio("Volcanoes form where magma reaches the surface.")


async def _fail_finalize_plan(job):
    media = job.client.media
    await job.add_asset("audio_1", "audio", media.tone(20.0), duration_seconds=20.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    await mcp_server.finalize_video("audio_1", [TimelineEntry(asset_id="video_1")])


@pytest.mark.parametrize("fail", [_fail_search, _fail_video, _fail_photo, _fail_speech, _fail_finalize_plan],
                         ids=["web_search", "video", "photo", "narration", "finalize-plan"])
async def test_a_failing_tool_still_returns_to_reviewing(job, fail):
    with pytest.raises(ToolError):
        await fail(job)
    await _assert_reviewing(job)


# --------------------------------------------------------------------------------------------
# parallel activities
# --------------------------------------------------------------------------------------------
class Activity:
    """Runs _begin ... _end in its own task, i.e. under its own context token."""

    def __init__(self, stage: JobStage, detail: str) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.task = asyncio.create_task(self._run(stage, detail))

    async def _run(self, stage: JobStage, detail: str) -> None:
        await mcp_server._begin(stage, detail)
        self.started.set()
        await self.release.wait()
        await mcp_server._end()

    async def end(self) -> None:
        self.release.set()
        await self.task


@pytest.mark.parametrize("end_first", ["older", "newer"])
async def test_ending_one_activity_leaves_the_other_showing(job, end_first):
    video = Activity(JobStage.VIDEO_GENERATING, "Generating video_1 (6s, take 1/3): waves")
    await video.started.wait()
    photo = Activity(JobStage.PHOTO_GENERATING, "Generating photo_1 (take 1/3): a lighthouse")
    await photo.started.wait()

    assert len(await job.active()) == 2  # two tokens, one per activity
    assert await job.stage() == ("PhotoGenerating", "Generating photo_1 (take 1/3): a lighthouse")

    first, other = (video, photo) if end_first == "older" else (photo, video)
    await first.end()
    expected = (("PhotoGenerating", "Generating photo_1 (take 1/3): a lighthouse") if end_first == "older"
                else ("VideoGenerating", "Generating video_1 (6s, take 1/3): waves"))
    assert await job.stage() == expected
    assert len(await job.active()) == 1

    await other.end()
    await _assert_reviewing(job)


async def test_repeated_begin_in_one_call_reuses_its_token(job):
    await mcp_server._begin(JobStage.VIDEO_GENERATING, "take 1")
    await mcp_server._begin(JobStage.VIDEO_GENERATING, "take 2", log_event=False)
    active = await job.active()
    assert [a["detail"] for a in active.values()] == ["take 2"]
    assert ("VideoGenerating", "take 2") not in await job.events()  # log_event=False: status only
    await mcp_server._end()
    await _assert_reviewing(job)


async def test_parallel_tools_keep_the_still_running_stage(job):
    gate, entered = asyncio.Event(), asyncio.Event()

    async def hold_video(call):
        entered.set()
        await gate.wait()

    job.client.video_hook = hold_video
    video_task = asyncio.create_task(mcp_server.generate_video_segment("Waves crashing on black sand, slow motion", 6))
    await entered.wait()

    photo = json.loads(await mcp_server.generate_photo("A lighthouse on a cliff at dusk"))
    assert photo["photo_id"] == "photo_1"
    stage, detail = await job.stage()
    assert stage == "VideoGenerating" and detail.startswith("Generating video_1 (6s, take 1/3)")

    gate.set()
    assert json.loads(await video_task)["segment_id"] == "video_1"
    await _assert_reviewing(job)


# --------------------------------------------------------------------------------------------
# cancellation
# --------------------------------------------------------------------------------------------
CANCELLABLE = {
    "web_search": lambda: mcp_server.web_search("solar eclipses"),
    "open_web_page": lambda: mcp_server.open_web_page("https://example.org/eclipse"),
    "generate_narration_audio": lambda: mcp_server.generate_narration_audio("An eclipse happens when the moon..."),
    "generate_video_segment": lambda: mcp_server.generate_video_segment("The moon sliding across the sun", 4),
    "generate_photo": lambda: mcp_server.generate_photo("A total solar eclipse corona, telescope view"),
}


@pytest.mark.parametrize("tool", sorted(CANCELLABLE))
async def test_cancel_flag_stops_each_tool(job, tool, monkeypatch):
    async def never(*_args, **_kwargs):
        raise AssertionError("a cancelled tool must not read the page")

    monkeypatch.setattr(mcp_server, "read_web_page", never)
    await job.cancel()

    with pytest.raises(ToolError, match="cancelled by the user"):
        await CANCELLABLE[tool]()

    assert job.client.calls == [] and job.judge.calls == []
    stage, _ = await job.stage()
    assert stage == "TextNarrating"  # never flipped to a generating stage
    assert await job.active() == {}
    assert await job.store.assets(job.id) == {}


async def test_cancel_flag_stops_finalize_before_rendering(job, media, monkeypatch):
    await job.add_asset("audio_1", "audio", media.tone(3.0), duration_seconds=3.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)

    async def no_render(*_args, **_kwargs):
        raise AssertionError("a cancelled job must not render")

    monkeypatch.setattr(mcp_server, "compose", no_render)
    await job.cancel()
    with pytest.raises(ToolError, match="cancelled by the user"):
        await mcp_server.finalize_video("audio_1", [TimelineEntry(asset_id="video_1")])
    assert not (job.dir / "final.mp4").exists()
    assert (await job.store.get(job.id)).video_path is None


async def test_cancel_between_takes_stops_regeneration(job):
    async def cancel_while_judging(call):
        await job.cancel()

    job.judge.hook = cancel_while_judging
    job.judge.queue(Verdict(False, 2, ["morphing"], method="video"))

    with pytest.raises(ToolError, match="cancelled by the user"):
        await mcp_server.generate_video_segment("A butterfly landing on a flower", 4)

    assert len(job.client.called("generate_video")) == 1  # take 2 never started
    assert await job.asset("video_1") is None
    await _assert_reviewing(job)


async def test_cancel_while_the_provider_is_polling(job):
    async def cancel_then_progress(call):
        await job.cancel()
        await call.args["on_progress"]("provider status: queued")

    job.client.video_hook = cancel_then_progress
    with pytest.raises(ToolError, match="cancelled by the user"):
        await mcp_server.generate_video_segment("Clouds racing over mountains, time-lapse", 4)
    assert job.judge.calls == []
    assert await job.asset("video_1") is None
    await _assert_reviewing(job)

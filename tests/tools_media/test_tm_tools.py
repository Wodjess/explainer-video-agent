"""Behaviour of the individual MCP tools: image-to-video sourcing and fallback, narration checks,
web page chunking, search errors, list_assets, and argument validation at the MCP layer."""

from __future__ import annotations

import base64
import inspect
import json
import re
import time
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from app import mcp_server
from app.judge import Verdict
from app.media import TRANSITIONS, probe
from app.openrouter import OpenRouterClient, OpenRouterError
from app.webpage import UnsafeUrlError, WebPage, WebPageError

SHOT = "The camera slowly pushes in on the lighthouse as waves crash"


async def _make_photo(job, *, url: str | None, expires_in: float | None) -> Path:
    job.client.image_url = url
    job.client.image_expires_at = None if expires_in is None else time.time() + expires_in
    assert json.loads(await mcp_server.generate_photo("A lighthouse on a cliff at dusk"))["photo_id"] == "photo_1"
    return Path((await job.asset("photo_1"))["path"])


# --------------------------------------------------------------------------------------------
# generate_video_segment(start_from_photo_id=...)
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("url,expires_in,hosted", [
    ("https://images.test/p1.png", 3600, True),    # valid hosted URL
    ("https://images.test/p1.png", None, True),    # hosted URL without an expiry
    ("https://images.test/p1.png", 300, False),    # expires within the 10-minute safety margin
    ("https://images.test/p1.png", -60, False),    # already expired
    (None, None, False),                           # no hosted URL at all
], ids=["valid", "no-expiry", "expiring-soon", "expired", "no-url"])
async def test_animating_a_photo_uses_its_url_or_a_data_url(job, url, expires_in, hosted):
    photo_path = await _make_photo(job, url=url, expires_in=expires_in)
    result = json.loads(await mcp_server.generate_video_segment(SHOT, 5, start_from_photo_id="photo_1"))
    assert result["segment_id"] == "video_1"

    (call,) = job.client.called("generate_video")
    start = call.args["start_image_url"]
    if hosted:
        assert start == url
    else:
        prefix = "data:image/png;base64,"
        assert start.startswith(prefix)
        assert base64.b64decode(start[len(prefix):]) == photo_path.read_bytes()


async def test_image_to_video_400_falls_back_to_text_to_video(job):
    await _make_photo(job, url="https://images.test/p1.png", expires_in=3600)
    job.client.video_errors = [OpenRouterError("POST videos -> HTTP 400: frame_images not supported", status=400)]
    job.judge.queue(Verdict(False, 4, ["jitter"], method="video"), Verdict(True, 8, method="video"))

    result = json.loads(await mcp_server.generate_video_segment(SHOT, 5, start_from_photo_id="photo_1"))

    assert (result["takes"], result["accepted_by_judge"]) == (2, True)
    calls = job.client.called("generate_video")
    # refused image-to-video, its text-to-video retry, then take 2 stays text-to-video
    assert [c.args["start_image_url"] for c in calls] == ["https://images.test/p1.png", None, None]
    assert calls[0].args["seed"] == calls[1].args["seed"] != calls[2].args["seed"]
    assert calls[0].args["prompt"] == calls[1].args["prompt"] == SHOT


@pytest.mark.parametrize("status", [500, 402, None])
async def test_other_image_to_video_errors_are_not_retried_as_text(job, status):
    await _make_photo(job, url="https://images.test/p1.png", expires_in=3600)
    job.client.video_errors = [OpenRouterError(f"POST videos -> HTTP {status}", status=status)]
    with pytest.raises(ToolError, match="generate_video_segment failed: POST videos"):
        await mcp_server.generate_video_segment(SHOT, 5, start_from_photo_id="photo_1")
    assert len(job.client.called("generate_video")) == 1


async def test_a_400_without_a_start_image_is_not_retried(job):
    job.client.video_errors = [OpenRouterError("POST videos -> HTTP 400: bad prompt", status=400)]
    with pytest.raises(ToolError, match="HTTP 400: bad prompt"):
        await mcp_server.generate_video_segment(SHOT, 5)
    assert len(job.client.called("generate_video")) == 1


@pytest.mark.parametrize("ref", ["photo_9", "video_1", "audio_1"])
async def test_unknown_or_non_photo_start_ids_are_refused(job, media, ref):
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    await job.add_asset("audio_1", "audio", media.tone(3.0), duration_seconds=3.0)
    with pytest.raises(ToolError, match=rf"Unknown photo_id '{ref}'\. Use list_assets to see valid ids\."):
        await mcp_server.generate_video_segment(SHOT, 5, start_from_photo_id=ref)
    assert job.client.calls == []
    assert await job.counter("n_video") is None  # a bad reference does not burn the video budget


async def test_clip_length_is_capped_and_provider_settings_are_passed(job):
    job.configure(max_segment_seconds=8, video_resolution="480p", video_aspect_ratio="16:9")
    await mcp_server.generate_video_segment(SHOT, 25)
    (call,) = job.client.called("generate_video")
    assert (call.args["duration"], call.args["resolution"], call.args["aspect_ratio"]) == (8, "480p", "16:9")
    assert call.args["start_image_url"] is None
    assert call.detail.startswith("Generating video_1 (8s, take 1/3)")


async def test_segment_result_and_asset_metadata(job):
    result = json.loads(await mcp_server.generate_video_segment(SHOT, 4))
    assert result == {"segment_id": "video_1", "duration_seconds": 3.0, "accepted_by_judge": True, "score": 8,
                      "issues": [], "takes": 1}
    meta = await job.asset("video_1")
    assert meta["kind"] == "video" and meta["prompt"] == SHOT and meta["duration_seconds"] == 3.0
    assert Path(meta["path"]) == job.dir / "assets" / "video" / "video_1_take1.mp4"
    assert meta["cost_usd"] == pytest.approx(0.1)


async def test_photo_asset_keeps_its_hosted_url(job):
    expires = time.time() + 7200
    job.client.image_url, job.client.image_expires_at = "https://images.test/x.png", expires
    result = json.loads(await mcp_server.generate_photo("A lighthouse on a cliff at dusk"))
    assert result == {"photo_id": "photo_1", "accepted_by_judge": True, "score": 8, "issues": [], "takes": 1}
    meta = await job.asset("photo_1")
    assert (meta["url"], meta["url_expires_at"]) == ("https://images.test/x.png", expires)
    assert Path(meta["path"]) == job.dir / "assets" / "photo" / "photo_1_take1.png"


# --------------------------------------------------------------------------------------------
# generate_narration_audio
# --------------------------------------------------------------------------------------------
async def test_narration_is_voiced_and_registered_with_its_duration(job, media):
    script = "  Rainbows   appear when sunlight\nis refracted inside raindrops.  "
    result = json.loads(await mcp_server.generate_narration_audio(script))

    normalized = "Rainbows appear when sunlight is refracted inside raindrops."
    expected = round((await probe(media.tone(4.0, 220))).duration, 2)
    assert result == {"audio_id": "audio_1", "duration_seconds": expected, "words": 8}
    (call,) = job.client.called("speech")
    assert call.args["text"] == normalized
    assert call.args["reference_audio"] == job.settings.voice_sample_path
    assert call.args["reference_text"] == job.settings.voice_sample_text

    meta = await job.asset("audio_1")
    assert meta["kind"] == "audio" and meta["accepted"] is True
    assert meta["duration_seconds"] == expected and meta["script"] == normalized
    assert meta["description"] == normalized
    assert Path(meta["path"]) == job.dir / "assets" / "audio" / "audio_1.mp3" and Path(meta["path"]).is_file()

    again = json.loads(await mcp_server.generate_narration_audio("A replacement narration for the video."))
    assert again["audio_id"] == "audio_2"


async def test_script_length_limit_counts_normalized_characters(job):
    job.configure(max_narration_chars=100)
    with pytest.raises(ToolError, match="The script has 101 characters; the limit is 100. Shorten it."):
        await mcp_server.generate_narration_audio("a" * 101)
    assert job.client.calls == []
    # 187 raw characters, but only 99 once runs of whitespace are collapsed
    padded = "   ".join(["word"] * 20) + "\n" * 50
    assert len(" ".join(padded.split())) == 99
    assert json.loads(await mcp_server.generate_narration_audio(padded))["audio_id"] == "audio_1"


async def test_missing_voice_sample_is_refused(job, tmp_path):
    job.configure(voice_sample_path=tmp_path / "no-such-voice.mp3")
    with pytest.raises(ToolError, match="The reference voice sample is missing: .*no-such-voice.mp3"):
        await mcp_server.generate_narration_audio("A narration that would need the voice sample.")
    assert job.client.calls == []


@pytest.mark.parametrize("source", ["short", "video_only"])
async def test_empty_or_silent_speech_is_rejected(job, media, source):
    job.client.speech_source = media.tone(0.4) if source == "short" else media.clip(2.0)
    with pytest.raises(ToolError, match="The speech model returned an empty or unreadable audio file. Try again."):
        await mcp_server.generate_narration_audio("Rainbows appear when sunlight is refracted.")
    assert await job.asset("audio_1") is None
    assert await job.stage() == ("TextNarrating", "Agent is reviewing results and planning the next step")


async def test_unreadable_speech_and_provider_errors_become_tool_errors(job, media):
    job.client.speech_source = media.garbage()
    with pytest.raises(ToolError, match="generate_narration_audio failed: ffprobe failed"):
        await mcp_server.generate_narration_audio("Rainbows appear when sunlight is refracted.")
    job.client.speech_error = OpenRouterError("speech returned an empty body")
    with pytest.raises(ToolError, match="generate_narration_audio failed: speech returned an empty body"):
        await mcp_server.generate_narration_audio("Rainbows appear when sunlight is refracted.")
    assert await job.store.assets(job.id) == {}


# --------------------------------------------------------------------------------------------
# open_web_page
# --------------------------------------------------------------------------------------------
PAGE_TEXT = "".join(f"{i:04d}|" for i in range(240))  # 1200 chars; every slice is unique


@pytest.fixture
def page(monkeypatch):
    seen: list[tuple] = []

    async def fake_read(url, settings, client=None):
        seen.append((url, settings, client))
        return WebPage(url, url + "?final", "Rain - Wikipedia", PAGE_TEXT, "text/html", "direct")

    monkeypatch.setattr(mcp_server, "read_web_page", fake_read)
    return seen


@pytest.mark.parametrize("offset,max_chars,next_offset", [
    (0, 500, 500), (500, 500, 1000), (1000, 500, None), (700, 500, None), (0, 1200, None),
    (0, 30000, None), (1200, 500, None), (5000, 500, None),
])
async def test_open_web_page_returns_a_chunk_and_the_next_offset(job, page, offset, max_chars, next_offset):
    result = json.loads(await mcp_server.open_web_page("https://example.org/rain", max_chars=max_chars,
                                                      offset=offset))
    assert result == {"url": "https://example.org/rain", "final_url": "https://example.org/rain?final",
                      "title": "Rain - Wikipedia", "content_type": "text/html", "source": "direct",
                      "total_chars": 1200, "offset": offset, "next_offset": next_offset,
                      "text": PAGE_TEXT[offset:offset + max_chars]}


async def test_following_next_offset_reads_the_whole_page(job, page):
    parts, offset = [], 0
    while offset is not None:
        result = json.loads(await mcp_server.open_web_page("https://example.org/rain", max_chars=530, offset=offset))
        parts.append(result["text"])
        offset = result["next_offset"]
    assert "".join(parts) == PAGE_TEXT and len(parts) == 3
    assert all(s is job.settings and c is job.client for _, s, c in page)


async def test_paging_reuses_the_downloaded_page(job, page):
    for offset in (0, 500, 1000):
        await mcp_server.open_web_page("https://example.org/rain", max_chars=500, offset=offset)
    await mcp_server.open_web_page(" https://example.org/rain ", max_chars=500)  # same URL, stray spaces
    assert len(page) == 1, "the page was downloaded again while paging"
    assert (await job.events())[-1][1] == "Read web page (1200 chars from 0, via cache): https://example.org/rain"
    await mcp_server.open_web_page("https://example.org/other")
    assert [url for url, _, _ in page] == ["https://example.org/rain", "https://example.org/other"]


@pytest.mark.parametrize("error", [WebPageError("https://example.org/x returned HTTP 404"),
                                   UnsafeUrlError("'localhost' resolves to a non-public address")])
async def test_open_web_page_errors_become_tool_errors(job, monkeypatch, error):
    async def failing(url, settings, client=None):
        raise error

    monkeypatch.setattr(mcp_server, "read_web_page", failing)
    with pytest.raises(ToolError, match=re.escape(f"open_web_page failed: {error}")):
        await mcp_server.open_web_page("https://example.org/x")
    assert await job.stage() == ("TextNarrating", "Agent is reviewing results and planning the next step")


# --------------------------------------------------------------------------------------------
# web_search
# --------------------------------------------------------------------------------------------
async def test_web_search_returns_the_digest_as_json(job):
    job.client.search_result = {"query": "arc-en-ciel", "digest": "Les arcs-en-ciel… réfraction",
                                "sources": [{"title": "Météo", "url": "https://m.test/a"}]}
    raw = await mcp_server.web_search("arc-en-ciel", max_results=1)
    assert "réfraction" in raw  # ensure_ascii=False keeps the language readable for the agent
    assert json.loads(raw) == job.client.search_result
    assert (await job.events())[-1] == ("TextNarrating", "Web search returned 1 source(s)")


async def test_web_search_errors_become_tool_errors(job):
    job.client.search_error = OpenRouterError("POST chat/completions -> HTTP 429: rate limited", status=429)
    with pytest.raises(ToolError, match="web_search failed: POST chat/completions -> HTTP 429: rate limited"):
        await mcp_server.web_search("volcanoes")
    assert not any("returned" in message for _, message in await job.events())


# --------------------------------------------------------------------------------------------
# list_assets
# --------------------------------------------------------------------------------------------
async def test_list_assets_is_empty_for_a_new_job(job):
    assert json.loads(await mcp_server.list_assets()) == {"assets": []}


async def test_list_assets_orders_by_creation_time_and_summarises(job):
    await job.add_asset("photo_1", "photo", Path("p.png"), prompt="A red fox in snow", accepted=False, score=4,
                        created_at="2026-01-01T00:00:03+00:00")
    await job.add_asset("audio_1", "audio", Path("a.mp3"), duration_seconds=31.5, description="Foxes are…",
                        script="Foxes are clever.", accepted=True, created_at="2026-01-01T00:00:01+00:00")
    await job.add_asset("video_1", "video", Path("v.mp4"), duration_seconds=6.0, prompt="A fox running",
                        accepted=True, score=8, created_at="2026-01-01T00:00:02+00:00")
    await job.store.put_asset(job.id, "legacy_1", {"kind": "photo", "path": "old.png", "prompt": "old"})

    listing = json.loads(await mcp_server.list_assets())["assets"]
    assert [a["id"] for a in listing] == ["legacy_1", "audio_1", "video_1", "photo_1"]
    assert listing[1] == {"id": "audio_1", "kind": "audio", "duration_seconds": 31.5, "accepted_by_judge": True,
                          "score": None, "description": "Foxes are…"}
    assert listing[2] == {"id": "video_1", "kind": "video", "duration_seconds": 6.0, "accepted_by_judge": True,
                          "score": 8, "description": "A fox running"}
    assert listing[3] == {"id": "photo_1", "kind": "photo", "duration_seconds": None, "accepted_by_judge": False,
                          "score": 4, "description": "A red fox in snow"}


async def test_list_assets_after_generating(job):
    await mcp_server.generate_narration_audio("Foxes hunt by listening for mice under the snow.")
    job.judge.queue(Verdict(False, 3, ["blur"], method="video"), Verdict(False, 5, ["blur"], method="video"),
                    Verdict(False, 4, ["blur"], method="video"))
    await mcp_server.generate_video_segment("A fox pouncing into deep snow, slow motion", 4)
    await mcp_server.generate_photo("A close-up of a fox's ears, winter light")
    listing = json.loads(await mcp_server.list_assets())["assets"]
    assert [(a["id"], a["kind"]) for a in listing] == [("audio_1", "audio"), ("video_1", "video"),
                                                       ("photo_1", "photo")]
    assert listing[0]["description"] == "Foxes hunt by listening for mice under the snow."
    assert (listing[1]["accepted_by_judge"], listing[1]["score"]) == (False, 5)
    assert listing[2]["description"] == "A close-up of a fox's ears, winter light"


# --------------------------------------------------------------------------------------------
# MCP layer: schemas and argument validation (no tool body runs for invalid arguments)
# --------------------------------------------------------------------------------------------
async def test_tool_schemas(job):
    tools = {t.name: t for t in await mcp_server.server.list_tools()}
    assert set(tools) == {"web_search", "open_web_page", "generate_narration_audio", "generate_video_segment",
                          "generate_photo", "list_assets", "finalize_video"}
    schema = json.dumps(tools["finalize_video"].input_schema)
    for name in TRANSITIONS:
        assert f'"{name}"' in schema


@pytest.mark.parametrize("tool,args", [
    ("web_search", {"query": "x"}),
    ("web_search", {"query": "valid query", "max_results": 11}),
    ("open_web_page", {"url": "https://example.org/x", "max_chars": 100}),
    ("open_web_page", {"url": "https://example.org/x", "offset": -1}),
    ("generate_narration_audio", {"script": "too short"}),
    ("generate_video_segment", {"prompt": "A cat napping in the sun", "duration_seconds": 31}),
    ("generate_video_segment", {"prompt": "A cat napping in the sun", "duration_seconds": 1}),
    ("generate_photo", {"prompt": "tiny"}),
    ("finalize_video", {"audio_id": "audio_1", "timeline": []}),
    ("finalize_video", {"audio_id": "audio_1", "timeline": [{"asset_id": "video_1", "transition": "spin"}]}),
    ("finalize_video", {"audio_id": "audio_1", "timeline": [{"asset_id": "photo_1", "duration_seconds": 0}]}),
    ("finalize_video", {"audio_id": "audio_1", "timeline": [{"asset_id": "photo_1", "duration_seconds": 31}]}),
], ids=lambda v: v if isinstance(v, str) else None)
async def test_invalid_arguments_are_rejected_before_the_tool_runs(job, tool, args):
    with pytest.raises(ToolError, match=f"Error executing tool {tool}"):
        await mcp_server.server.call_tool(tool, args)
    assert job.client.calls == [] and await job.counter("tool_calls") is None


async def test_call_tool_returns_text_content_and_tool_errors(job):
    result = await mcp_server.server.call_tool("list_assets", {})
    assert json.loads(result.content[0].text) == {"assets": []}
    with pytest.raises(ToolError, match="Declined: the video has no narration audio"):
        await mcp_server.server.call_tool("finalize_video", {"audio_id": "audio_1",
                                                             "timeline": [{"asset_id": "video_1"}]})


async def test_fake_client_mirrors_the_openrouter_client_api(job):
    for name in ("web_search", "web_fetch", "speech", "generate_video", "generate_image", "chat_json"):
        real = inspect.signature(getattr(OpenRouterClient, name)).parameters
        fake = inspect.signature(getattr(type(job.client), name)).parameters
        assert [(p.name, p.kind) for p in real.values()] == [(p.name, p.kind) for p in fake.values()], name

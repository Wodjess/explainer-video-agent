"""finalize_video: every decline path, and the synced render it produces (checked with ffprobe).

tests/test_finalize_tool.py already covers the basic "no audio", "photos only" and one happy
path; these tests cover the remaining declines and verify the render in detail.
"""

from __future__ import annotations

import json
import math
import re
import shutil

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from app import mcp_server
from app.mcp_server import TimelineEntry
from app.media import MAX_FREEZE_SECONDS, MAX_STRETCH, probe

PLANNING = ("TextNarrating", "Agent is planning the video and writing the narration")
REVIEWING = ("TextNarrating", "Agent is reviewing results and planning the next step")


def E(asset_id: str, **kwargs) -> TimelineEntry:
    return TimelineEntry(asset_id=asset_id, **kwargs)


@pytest.fixture
async def material(job, media):
    await job.add_asset("audio_1", "audio", media.tone(4.0), duration_seconds=4.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    await job.add_asset("photo_1", "photo", media.gradient(1))
    await job.add_asset("photo_2", "photo", media.photo("teal"))
    return job


async def _declined(job, audio_id: str, timeline: list[TimelineEntry], match: str) -> str:
    with pytest.raises(ToolError, match=match) as exc:
        await mcp_server.finalize_video(audio_id, timeline)
    assert not (job.dir / "final.mp4").exists()
    assert (await job.store.get(job.id)).video_path is None
    return str(exc.value)


# --------------------------------------------------------------------------------------------
# declines that happen before anything is assembled
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("audio_id,timeline,match", [
    ("video_1", [E("video_1")], "Declined: the video has no narration audio. Call generate_narration_audio first"),
    ("audio_9", [E("video_1")], "Declined: the video has no narration audio"),
    ("audio_1", [E("video_1"), E("video_7"), E("photo_9")],
     re.escape("Declined: unknown asset ids ['video_7', 'photo_9']. Use list_assets to see valid ids.")),
    ("audio_1", [E("video_1"), E("audio_1")],
     re.escape("Declined: timeline items must be video segments or photos, not ['audio_1'].")),
    ("audio_1", [E("photo_1", duration_seconds=2.0), E("photo_2")],
     "Declined: the timeline has no video segment. A finished video needs video footage"),
], ids=["audio-id-is-a-clip", "unknown-audio", "unknown-items", "audio-in-timeline", "photos-only"])
async def test_declines_before_assembly(material, audio_id, timeline, match):
    job = material
    await _declined(job, audio_id, timeline, match)
    assert await job.stage() == PLANNING  # nothing started, so the stage did not change
    assert not any(stage == "CreateAFullVideo" for stage, _ in await job.events())


async def test_declines_when_the_narration_file_is_gone(job, media, tmp_path):
    narration = tmp_path / "narration.mp3"
    shutil.copyfile(media.tone(4.0), narration)
    await job.add_asset("audio_1", "audio", narration, duration_seconds=4.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    narration.unlink()
    await _declined(job, "audio_1", [E("video_1")], "Declined: the video has no narration audio")


async def test_declines_when_background_music_is_enabled_but_missing(material, tmp_path):
    job = material
    job.configure(background_music_enabled=True, background_music_path=tmp_path / "missing-bed.mp3")
    await _declined(job, "audio_1", [E("video_1")],
                    re.escape("Background music file is missing on the server: missing-bed.mp3. This is a server "
                              "configuration problem; report it in your final answer."))


# --------------------------------------------------------------------------------------------
# declines found while assembling (the stage goes back to "reviewing")
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gone,kind,source", [("video_1", "video", "clip"), ("photo_1", "photo", "gradient")])
async def test_declines_when_a_timeline_file_is_missing(job, media, tmp_path, gone, kind, source):
    await job.add_asset("audio_1", "audio", media.tone(4.0), duration_seconds=4.0)
    await job.add_asset("video_2", "video", media.clip(3.0), duration_seconds=3.0)
    path = tmp_path / f"{gone}.{'mp4' if kind == 'video' else 'png'}"
    shutil.copyfile(media.clip(3.0) if source == "clip" else media.gradient(1), path)
    await job.add_asset(gone, kind, path)
    path.unlink()
    await _declined(job, "audio_1", [E("video_2"), E(gone)],
                    re.escape(f"Declined: the file for {gone} is missing; regenerate it."))
    assert await job.stage() == REVIEWING


async def test_declines_a_clip_without_a_video_stream(job, media):
    await job.add_asset("audio_1", "audio", media.tone(4.0), duration_seconds=4.0)
    await job.add_asset("video_1", "video", media.tone(3.0), duration_seconds=3.0)  # audio-only file
    await _declined(job, "audio_1", [E("video_1")], "Declined: video_1 has no video stream; regenerate it.")
    assert await job.stage() == REVIEWING


async def test_declines_a_narration_without_an_audio_stream(job, media):
    await job.add_asset("audio_1", "audio", media.clip(3.0), duration_seconds=3.0)  # video-only file
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    await _declined(job, "audio_1", [E("video_1")],
                    "Declined: the narration file has no audio stream. Regenerate the narration.")
    assert await job.stage() == REVIEWING


async def test_an_unreadable_clip_is_reported_as_a_failure(job, media):
    await job.add_asset("audio_1", "audio", media.tone(4.0), duration_seconds=4.0)
    await job.add_asset("video_1", "video", media.garbage(), duration_seconds=3.0)
    await _declined(job, "audio_1", [E("video_1")], "finalize_video failed: ffprobe failed")
    assert await job.stage() == REVIEWING


async def test_declines_when_the_material_cannot_cover_the_narration(job, media):
    narration, clip = media.tone(20.0), media.clip(3.0)
    await job.add_asset("audio_1", "audio", narration, duration_seconds=20.0)
    await job.add_asset("video_1", "video", clip, duration_seconds=3.0)

    message = await _declined(job, "audio_1", [E("video_1")], "Declined: The narration lasts")
    found = re.search(r"lasts ([\d.]+)s but the timeline can only cover ([\d.]+)s .* "
                      r"Generate about (\d+)s more material \(video segments or photos\)", message)
    assert found, message
    narration_seconds = (await probe(narration)).audio_duration
    target = round((narration_seconds + 0.6) * 30) / 30
    coverable = (await probe(clip)).duration * MAX_STRETCH + MAX_FREEZE_SECONDS
    assert float(found[1]) == pytest.approx(narration_seconds, abs=0.051)
    assert float(found[2]) == pytest.approx(coverable, abs=0.051)
    assert abs(int(found[3]) - (target - coverable + 2)) <= 0.5 + 1e-9  # the shortfall plus a 2 s margin
    assert await job.stage() == REVIEWING


async def test_declines_a_timeline_far_too_long_for_the_narration(job, media):
    await job.add_asset("audio_1", "audio", media.tone(2.0), duration_seconds=2.0)
    for i in range(1, 6):
        await job.add_asset(f"video_{i}", "video", media.clip(3.0), duration_seconds=3.0)
    message = await _declined(job, "audio_1", [E(f"video_{i}") for i in range(1, 6)], "Remove some items")
    found = re.search(r"The timeline is ([\d.]+)s longer than the ([\d.]+)s narration", message)
    narration_seconds = (await probe(media.tone(2.0))).audio_duration
    target = round((narration_seconds + 0.6) * 30) / 30
    shortest = 5 * 1.5 - 4 * 0.6  # every clip trimmed to 1.5 s, minus four transitions
    assert float(found[1]) == pytest.approx(shortest - target, abs=0.051)


# --------------------------------------------------------------------------------------------
# the render
# --------------------------------------------------------------------------------------------
async def test_final_render_is_synced_to_the_narration(job, media):
    music = media.tone(2.0, 440, stereo=True)
    settings = job.configure(background_music_enabled=True, background_music_path=music,
                             background_music_volume=0.2, narration_tail_seconds=0.4, transition_seconds=0.5)
    narration = media.tone(7.0, 250)
    clip_a, clip_b = media.clip(3.0, size="320x240"), media.clip(2.5, size="640x360", rate=30)
    await job.add_asset("audio_1", "audio", narration, duration_seconds=7.0)
    await job.add_asset("video_1", "video", clip_a, duration_seconds=3.0)
    await job.add_asset("photo_1", "photo", media.gradient(2))
    await job.add_asset("video_2", "video", clip_b, duration_seconds=2.5)

    result = json.loads(await mcp_server.finalize_video("audio_1", [
        E("video_1"), E("photo_1", transition="circleopen", duration_seconds=2.0), E("video_2", transition="radial")]))

    output = settings.job_dir(job.id) / "final.mp4"
    narration_seconds = (await probe(narration)).audio_duration
    frames = round((narration_seconds + 0.4) * 30)

    # the file: H.264 + AAC, exact frame count, streams end together
    video, audio = media.stream(output, "video", count_frames=True), media.stream(output, "audio")
    assert (video["codec_name"], video["width"], video["height"], video["r_frame_rate"]) == ("h264", 320, 180, "30/1")
    assert audio["codec_name"] == "aac"
    assert int(video["nb_read_frames"]) == frames
    assert abs(float(video["duration"]) - float(audio["duration"])) <= 0.05
    assert float(video["duration"]) == pytest.approx(frames / 30, abs=0.034)

    # the report
    assert result["status"] == "complete" and result["resolution"] == "320x180"
    assert result["duration_seconds"] == round((await probe(output)).duration, 2)
    sync = result["sync"]
    assert set(sync) == {"narration_seconds", "tail_seconds", "visual_seconds_before_sync",
                         "visual_seconds_after_sync", "video_stream_seconds", "audio_stream_seconds"}
    assert sync["narration_seconds"] == round(narration_seconds, 3)
    assert sync["tail_seconds"] == 0.4
    assert sync["visual_seconds_after_sync"] == round(frames / 30, 3)
    a, b = (await probe(clip_a)).duration, (await probe(clip_b)).duration
    assert sync["visual_seconds_before_sync"] == round(a + 2.0 + b - 2 * 0.5, 3)
    assert abs(sync["video_stream_seconds"] - sync["audio_stream_seconds"]) <= 0.05
    assert sync["video_stream_seconds"] == pytest.approx(sync["visual_seconds_after_sync"], abs=0.05)

    music_seconds = (await probe(music)).duration
    assert result["background_music"] == {"file": music.name, "volume": 0.2,
                                          "loops": math.ceil(sync["visual_seconds_after_sync"] / music_seconds)}
    assert result["background_music"]["loops"] >= 4

    timeline = result["timeline"]
    assert [(t["asset_id"], t["kind"], t["transition_in"]) for t in timeline] == [
        ("video_1", "video", None), ("photo_1", "photo", "circleopen"), ("video_2", "video", "radial")]
    assert sum(t["seconds_on_screen"] for t in timeline) - 2 * 0.5 == pytest.approx(frames / 30, abs=0.02)
    assert timeline[0]["seconds_on_screen"] == pytest.approx(a, abs=0.02)  # clips keep their natural length
    assert "Photo durations were rescaled to match the narration." in result["notes"]

    # the job record
    record = await job.record()
    assert record["video_path"] == str(output)
    assert float(record["video_duration"]) == result["duration_seconds"]
    stored = await job.store.get(job.id)
    assert (stored.video_path, stored.video_duration) == (str(output), result["duration_seconds"])


async def test_render_without_music_uses_default_transitions(job, media, tmp_path):
    job.configure(background_music_enabled=False, background_music_path=tmp_path / "absent.mp3")
    narration = media.tone(5.0, 260)
    await job.add_asset("audio_1", "audio", narration, duration_seconds=5.0)
    await job.add_asset("video_1", "video", media.clip(3.0), duration_seconds=3.0)
    await job.add_asset("photo_1", "photo", media.gradient(3))
    await job.add_asset("video_2", "video", media.clip(2.5, size="640x360", rate=30), duration_seconds=2.5)

    result = json.loads(await mcp_server.finalize_video("audio_1", [E("video_1"), E("photo_1"), E("video_2")]))

    assert result["background_music"] is None
    assert [t["transition_in"] for t in result["timeline"]] == [None, "fade", "smoothleft"]
    output = job.dir / "final.mp4"
    frames = round(((await probe(narration)).audio_duration + 0.6) * 30)
    assert media.frame_count(output) == frames
    assert abs(result["sync"]["video_stream_seconds"] - result["sync"]["audio_stream_seconds"]) <= 0.05
    mean_db, _ = media.volume(output, start=0.5, duration=3.0)
    assert mean_db > -30  # the narration is the soundtrack


async def test_skewed_photo_durations_still_render(job, media):
    job.configure(output_width=160, output_height=90, output_fps=15)
    await job.add_asset("audio_1", "audio", media.silence(53.8), duration_seconds=53.8)
    await job.add_asset("video_1", "video", media.clip(4.0), duration_seconds=4.0)
    await job.add_asset("video_2", "video", media.clip(4.0), duration_seconds=4.0)
    for i in range(1, 6):
        await job.add_asset(f"photo_{i}", "photo", media.gradient(i))
    requested = [30, 30, 30, 0.1, 0.1]  # all valid TimelineEntry durations

    result = json.loads(await mcp_server.finalize_video("audio_1", [
        E("video_1"), *(E(f"photo_{i}", duration_seconds=d) for i, d in enumerate(requested, 1)), E("video_2")]))

    assert result["status"] == "complete"
    assert result["timeline"][-1]["seconds_on_screen"] <= 4.0 * MAX_STRETCH + MAX_FREEZE_SECONDS

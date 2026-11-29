"""app/media.py rendering: compose with the looped music bed, the render's sync verification,
probe, MusicBed, extract_frames, concat_audio and frame-exact render_item. Real ffmpeg on tiny
synthetic media (160x90), except where ``_run``/``probe`` are faked to reach the checks directly."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app import media as media_mod
from app.media import (
    MediaError,
    MusicBed,
    ProbeResult,
    TimelineItem,
    compose,
    concat_audio,
    extract_frames,
    plan_timeline,
    probe,
    render_item,
)

W, H, FPS = 160, 90, 30
BED_GAIN_DB = -20.0  # 20*log10(0.10)


async def _plan(media, narration_seconds: float, *, clip_seconds: float = 3.0, transition: float = 0.5):
    # testsrc2 clips last exactly ``clip_seconds`` (no probe, so this also works with ffmpeg faked)
    items = [TimelineItem("video", media.clip(clip_seconds), natural_duration=clip_seconds),
             TimelineItem("photo", media.gradient(2))]
    return plan_timeline(items, narration_seconds, transition, tail_seconds=0.6, fps=FPS)


# --------------------------------------------------------------------------------------------
# compose: the music bed
# --------------------------------------------------------------------------------------------
async def test_music_bed_loops_under_a_longer_video_at_minus_20_db(media, tmp_path):
    """A 3 s bed under a 6.6 s cut must loop, at 10 % (-20 dB) of its own level.

    The narration is silent, so everything audible is the bed. The bed is stereo like the real
    track (a mono file would also lose 3 dB in the mono->stereo upmix)."""
    music = media.tone(3.0, 440, stereo=True)
    plan = await _plan(media, 6.0)
    out = tmp_path / "bed.mp4"
    result = await compose(plan, media.silence(6.0), tmp_path / "work", out, W, H, FPS, music=MusicBed(music, 0.10))
    assert result.has_video and result.has_audio

    source_db, _ = media.volume(music)
    first_pass_db, _ = media.volume(out, start=1.2, duration=1.6)  # after the 1 s fade-in
    looped_db, looped_peak = media.volume(out, start=3.3, duration=2.4)  # after the 3 s track ended once
    assert looped_peak > -60, "the bed went silent after its first pass: it did not loop"
    assert first_pass_db == pytest.approx(source_db + BED_GAIN_DB, abs=1.5)
    assert looped_db == pytest.approx(source_db + BED_GAIN_DB, abs=1.5)
    assert await MusicBed(music, 0.10).loops_needed(plan.total_duration) == 3


async def test_narration_keeps_its_level_over_the_bed(media, tmp_path):
    """amix runs with normalize=0: the narration is not halved by mixing in the bed."""
    narration = media.tone(6.0, 330, stereo=True)
    out = tmp_path / "voice.mp4"
    await compose(await _plan(media, 6.0), narration, tmp_path / "work", out, W, H, FPS,
                  music=MusicBed(media.tone(3.0, 440, stereo=True), 0.10))
    voice_db, _ = media.volume(narration)
    mixed_db, _ = media.volume(out, start=1.2, duration=4.0)
    assert mixed_db == pytest.approx(voice_db, abs=1.0)  # a normalising mix would be about -6 dB


async def test_no_bed_is_mixed_without_music(media, tmp_path, monkeypatch):
    commands: list[list[str]] = []
    real_run = media_mod._run

    async def spy(args, timeout=600.0):
        commands.append(args)
        return await real_run(args, timeout)

    monkeypatch.setattr(media_mod, "_run", spy)
    out = tmp_path / "silent.mp4"
    result = await compose(await _plan(media, 4.0), media.silence(4.0), tmp_path / "work", out, W, H, FPS)

    assert result.has_audio
    _, peak_db = media.volume(out)
    assert peak_db < -80  # digital silence: nothing but the (silent) narration
    final = commands[-2]  # the last command is the verification probe
    assert "-stream_loop" not in final and "amix" not in " ".join(final)


# --------------------------------------------------------------------------------------------
# compose: verification and the filter graph (ffmpeg faked)
# --------------------------------------------------------------------------------------------
@pytest.fixture
def no_ffmpeg(monkeypatch):
    commands: list[list[str]] = []

    async def fake_run(args, timeout=600.0):
        commands.append(args)
        return ""

    monkeypatch.setattr(media_mod, "_run", fake_run)
    return commands


def _fake_probe(monkeypatch, *, video: float | None, audio: float | None, has_video=True, has_audio=True):
    async def fake_probe(path):
        return ProbeResult(duration=max(video or 0, audio or 0), width=W, height=H, has_video=has_video,
                           has_audio=has_audio, video_duration=video, audio_duration=audio)

    monkeypatch.setattr(media_mod, "probe", fake_probe)


async def _compose(plan, tmp_path, **kwargs):
    return await compose(plan, tmp_path / "n.mp3", tmp_path / "work", tmp_path / "out.mp4", W, H, FPS, **kwargs)


@pytest.mark.parametrize("video_delta,audio_delta", [(0.0, 0.5), (0.0, -0.2), (-0.2, -0.2), (0.1, 0.0)],
                         ids=["audio-longer", "audio-shorter", "both-short-of-plan", "video-longer"])
async def test_render_verification_rejects_out_of_sync_streams(no_ffmpeg, monkeypatch, tmp_path, media,
                                                               video_delta, audio_delta):
    plan = await _plan(media, 5.0)
    total = plan.total_duration
    _fake_probe(monkeypatch, video=total + video_delta, audio=total + audio_delta)
    with pytest.raises(MediaError, match=r"duration sync check failed: video [\d.]+s, audio [\d.]+s, planned "
                                         rf"{total:.3f}s"):
        await _compose(plan, tmp_path)


async def test_render_verification_accepts_a_frame_of_jitter(no_ffmpeg, monkeypatch, tmp_path, media):
    plan = await _plan(media, 5.0)
    _fake_probe(monkeypatch, video=plan.total_duration + 0.04, audio=plan.total_duration - 0.005)
    result = await _compose(plan, tmp_path)
    assert result.video_duration == pytest.approx(plan.total_duration + 0.04)


@pytest.mark.parametrize("has_video,has_audio", [(True, False), (False, True)])
async def test_render_verification_requires_both_streams(no_ffmpeg, monkeypatch, tmp_path, media,
                                                         has_video, has_audio):
    plan = await _plan(media, 5.0)
    _fake_probe(monkeypatch, video=plan.total_duration, audio=plan.total_duration, has_video=has_video,
                has_audio=has_audio)
    with pytest.raises(MediaError, match="missing its video or audio stream"):
        await _compose(plan, tmp_path)


async def test_compose_refuses_a_plan_made_for_another_frame_rate(no_ffmpeg, tmp_path, media):
    plan = await _plan(media, 5.0)
    with pytest.raises(MediaError, match="plan was made for 30 fps but rendering at 25 fps"):
        await compose(plan, tmp_path / "n.mp3", tmp_path / "work", tmp_path / "o.mp4", W, H, 25)
    assert no_ffmpeg == []


async def test_filter_graph_chains_transitions_and_loops_the_bed(no_ffmpeg, monkeypatch, tmp_path, media):
    clip = media.clip(3.0)
    items = [TimelineItem("video", clip, natural_duration=3.0), TimelineItem("photo", media.gradient(1)),
             TimelineItem("video", clip, natural_duration=3.0, transition="radial")]
    plan = plan_timeline(items, 9.0, 0.5, tail_seconds=0.6, fps=FPS)
    _fake_probe(monkeypatch, video=plan.total_duration, audio=plan.total_duration)
    music = tmp_path / "bed.mp3"
    await _compose(plan, tmp_path, music=MusicBed(music, 0.1))

    renders, final = no_ffmpeg[:-1], no_ffmpeg[-1]
    assert [Path(cmd[-1]).name for cmd in renders] == ["part_00.mp4", "part_01.mp4", "part_02.mp4"]
    loop_at = final.index("-stream_loop")
    assert final[loop_at:loop_at + 4] == ["-stream_loop", "-1", "-i", str(music)]
    graph = final[final.index("-filter_complex") + 1]
    xfades = re.findall(r"xfade=transition=(\w+):duration=([\d.]+):offset=([\d.]+)", graph)
    assert [name for name, _, _ in xfades] == ["fade", "radial"]
    starts = [0.0]
    for it in plan.items[:-1]:
        starts.append(starts[-1] + it.planned_duration - plan.transition_seconds)
    assert [float(offset) for _, _, offset in xfades] == pytest.approx(starts[1:], abs=1e-6)
    assert all(float(d) == pytest.approx(0.5) for _, d, _ in xfades)
    assert f"trim=end_frame={plan.total_frames}" in graph
    assert "volume=0.1000" in graph and "afade=t=in:st=0:d=1.0[bed]" in graph
    assert "amix=inputs=2:duration=first:dropout_transition=0:normalize=0" in graph
    assert final[final.index("-t") + 1] == f"{plan.total_duration:.6f}"


# --------------------------------------------------------------------------------------------
# probe, MusicBed
# --------------------------------------------------------------------------------------------
async def test_probe_ignores_mp3_cover_art(media):
    path = media.cover_art_mp3()
    raw = media.streams(path)
    assert any(s["codec_type"] == "video" and s["disposition"]["attached_pic"] == 1 for s in raw)  # the trap is real

    info = await probe(path)
    assert (info.has_video, info.has_audio) == (False, True)
    assert (info.width, info.height, info.video_duration) == (None, None, None)
    assert info.duration == pytest.approx(2.0, abs=0.1)


async def test_probe_reads_streams_and_durations(media):
    clip = await probe(media.clip(2.5, size="640x360", rate=30))
    assert (clip.has_video, clip.has_audio, clip.width, clip.height) == (True, False, 640, 360)
    assert clip.video_duration == pytest.approx(2.5) and clip.audio_duration is None
    tone = await probe(media.tone(3.0, ext="wav"))
    assert (tone.has_video, tone.has_audio, tone.duration) == (False, True, pytest.approx(3.0))


async def test_probe_fails_on_unreadable_files(media, tmp_path):
    with pytest.raises(MediaError, match="ffprobe failed"):
        await probe(media.garbage())
    with pytest.raises(MediaError, match="ffprobe failed"):
        await probe(tmp_path / "missing.mp4")


@pytest.mark.parametrize("seconds,loops", [(0.0, 1), (0.5, 1), (3.0, 1), (3.01, 2), (7.0, 3), (60.0, 20)])
async def test_music_bed_loops_needed(media, seconds, loops):
    assert await MusicBed(media.tone(3.0, 440, ext="wav"), 0.1).loops_needed(seconds) == loops


async def test_music_bed_with_unknown_length_counts_one_loop(monkeypatch, tmp_path):
    async def zero_length(path):
        return ProbeResult(duration=0.0, width=None, height=None, has_video=False, has_audio=True)

    monkeypatch.setattr(media_mod, "probe", zero_length)
    assert await MusicBed(tmp_path / "bed.mp3", 0.1).loops_needed(42.0) == 1


# --------------------------------------------------------------------------------------------
# extract_frames, concat_audio
# --------------------------------------------------------------------------------------------
async def test_extract_frames_grabs_distinct_scaled_jpegs(media, tmp_path):
    frames = await extract_frames(media.clip(3.0), tmp_path / "frames", count=4, width=160)
    assert [f.name for f in frames] == [f"frame_{i:02d}.jpg" for i in range(4)]
    for frame in frames:
        (stream,) = media.streams(frame)
        assert (stream["codec_name"], stream["width"], stream["height"]) == ("mjpeg", 160, 90)
    assert len({f.read_bytes() for f in frames}) == 4  # four different moments of the clip


async def test_extract_frames_handles_very_short_clips(media, tmp_path):
    frames = await extract_frames(media.clip(0.4), tmp_path / "short", count=3)
    assert len(frames) == 3 and all(f.stat().st_size > 0 for f in frames)
    assert media.streams(frames[0])[0]["width"] == 640  # default judge width


async def test_concat_audio_puts_a_gap_between_parts(media, tmp_path):
    first, second = media.tone(1.0, 300), media.tone(1.0, 500)
    out = await concat_audio([first, second], tmp_path / "joined.mp3", gap_seconds=0.5)
    a, b = (await probe(first)).duration, (await probe(second)).duration
    assert (await probe(out)).duration == pytest.approx(a + 0.5 + b, abs=0.08)
    stream = media.stream(out, "audio")
    assert (stream["codec_name"], stream["sample_rate"], stream["channels"]) == ("mp3", "44100", 1)
    assert media.volume(out, start=0.2, duration=0.6)[1] > -30       # first part
    assert media.volume(out, start=a + 0.1, duration=0.3)[1] < -60   # the gap is silent
    assert media.volume(out, start=a + 0.7, duration=0.6)[1] > -30   # second part


async def test_concat_audio_three_parts_use_the_default_gap(media, tmp_path):
    parts = [media.tone(1.0, 300), media.tone(1.0, 400), media.tone(1.0, 500)]
    out = await concat_audio(parts, tmp_path / "three.mp3")
    durations = [(await probe(p)).duration for p in parts]
    assert (await probe(out)).duration == pytest.approx(sum(durations) + 2 * 0.25, abs=0.1)


async def test_concat_audio_copies_a_single_part(media, tmp_path):
    out = await concat_audio([media.tone(1.0, 300)], tmp_path / "one.mp3", gap_seconds=0.5)
    assert out.read_bytes() == media.tone(1.0, 300).read_bytes()


# --------------------------------------------------------------------------------------------
# render_item: exact frame counts
# --------------------------------------------------------------------------------------------
async def test_render_item_video_stretch_and_hold_are_frame_exact(media, tmp_path):
    clip = media.clip(2.0, size="320x240", rate=24)  # 4:3 source, cropped to fill 16:9
    item = TimelineItem("video", clip, natural_duration=2.0, stretch=1.1, freeze_seconds=0.7, frames=87)
    out = await render_item(item, 0, tmp_path / "v.mp4", W, H, FPS)

    stream = media.stream(out, "video", count_frames=True)
    assert (int(stream["nb_read_frames"]), stream["width"], stream["height"]) == (87, W, H)
    assert stream["r_frame_rate"] == "30/1"
    assert not any(s["codec_type"] == "audio" for s in media.streams(out))
    # the clip plays 10 % slower (2.0 s -> 2.2 s), then its last frame is held to the end
    # (unstretched, the hold would start at about 1.97 s)
    (held_from,) = media.freeze_starts(out)
    assert 2.1 <= held_from <= 2.25


async def test_render_item_video_is_cut_to_its_frames(media, tmp_path):
    item = TimelineItem("video", media.clip(3.0), natural_duration=3.0, frames=40)
    out = await render_item(item, 1, tmp_path / "cut.mp4", W, H, FPS)
    assert media.frame_count(out) == 40
    assert media.freeze_starts(out) == []


@pytest.mark.parametrize("index", [0, 1, 3], ids=["zoom-in", "zoom-out", "pan"])
async def test_render_item_photo_yields_exactly_its_frames(media, tmp_path, index):
    item = TimelineItem("photo", media.gradient(4, size="1536x864"), frames=47)
    out = await render_item(item, index, tmp_path / f"p{index}.mp4", W, H, FPS)
    stream = media.stream(out, "video", count_frames=True)
    assert (int(stream["nb_read_frames"]), stream["width"], stream["height"]) == (47, W, H)
    md5s = media.frame_md5s(out)
    assert md5s[0] != md5s[-1]  # Ken Burns: the still is never static


async def test_render_item_falls_back_to_planned_duration(media, tmp_path):
    item = TimelineItem("photo", media.gradient(5), planned_duration=1.0)  # frames not set
    out = await render_item(item, 2, tmp_path / "p.mp4", W, H, FPS)
    assert media.frame_count(out) == 30

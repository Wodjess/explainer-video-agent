"""ffmpeg/ffprobe helpers: probing, frame extraction, timeline sync and the final composition.

Duration sync
-------------
The final video always has exactly the narration's length (plus a short tail so
the last word is not clipped by the fade-out), and its video and audio streams
end on the same frame. ``plan_timeline`` solves the visual timeline for that
length before anything is rendered:

* with ``n`` items and transition length ``T`` the cut lasts ``sum(d_i) - (n-1)*T``;
* video clips keep their natural length; photos absorb the difference (explicit
  photo durations are honoured proportionally, within 1.5-12 s per photo);
* when the material is short, clips play up to 10 % slower, then hold their last
  frame for up to 1.5 s each; when it is long, clips are trimmed;
* if the timeline still cannot match the narration, the plan is rejected with a
  message that tells the agent what to generate or remove;
* every duration is quantised to whole frames, so the planned total is exact.

``compose`` then renders and verifies the result with ffprobe: the video stream,
the audio stream and the planned total must agree within one frame.

Composition
-----------
1. every item is rendered to a silent intermediate clip of exactly its planned
   frame count (clips are cropped to fill the frame; photos get a slow Ken Burns
   zoom/pan so they never look static);
2. the intermediates are chained with ``xfade`` transitions;
3. the narration is laid underneath together with the looped background music
   at a low level, and the result is encoded as H.264/AAC MP4 with fades.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

TRANSITIONS = (
    "fade",
    "smoothleft",
    "circleopen",
    "dissolve",
    "slideleft",
    "radial",
    "smoothup",
    "fadeblack",
    "wipeleft",
    "circlecrop",
)
MIN_ITEM_SECONDS = 1.5
MAX_PHOTO_SECONDS = 12.0
MAX_FREEZE_SECONDS = 1.5
MAX_STRETCH = 1.10  # clips may play up to 10 % slower to close a gap
DEFAULT_TAIL_SECONDS = 0.6
DEFAULT_PHOTO_WEIGHT = 4.0
EPS = 1e-6


class MediaError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(f"{tool} is not installed or not on PATH")


async def _run(args: list[str], timeout: float = 600.0) -> str:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise MediaError(f"{args[0]} timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        tail = stderr.decode(errors="replace")[-2000:]
        raise MediaError(f"{args[0]} failed (exit {proc.returncode}): {tail}")
    return stdout.decode(errors="replace")


@dataclass(slots=True)
class ProbeResult:
    duration: float
    width: int | None
    height: int | None
    has_video: bool
    has_audio: bool
    video_duration: float | None = None
    audio_duration: float | None = None


async def probe(path: Path) -> ProbeResult:
    out = await _run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height,duration:stream_disposition=attached_pic",
        "-of", "json", str(path),
    ], timeout=60)
    data = json.loads(out)
    streams = data.get("streams", [])
    # Cover art in MP3s shows up as a video stream; it is not footage.
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def _dur(stream: dict | None) -> float | None:
        try:
            return float(stream["duration"]) if stream and stream.get("duration") not in (None, "N/A") else None
        except (TypeError, ValueError):
            return None

    duration = data.get("format", {}).get("duration") or _dur(video) or _dur(audio) or 0
    return ProbeResult(
        duration=float(duration),
        width=int(video["width"]) if video and video.get("width") else None,
        height=int(video["height"]) if video and video.get("height") else None,
        has_video=video is not None,
        has_audio=audio is not None,
        video_duration=_dur(video),
        audio_duration=_dur(audio),
    )


async def extract_frames(path: Path, out_dir: Path, count: int = 6, width: int = 640) -> list[Path]:
    """Grab ``count`` evenly spaced JPEG frames (used by the clip judge)."""
    info = await probe(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    span = max(info.duration - 0.2, 0.1)
    for i in range(count):
        t = 0.1 + span * (i + 0.5) / count
        frame = out_dir / f"frame_{i:02d}.jpg"
        await _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                    "-vf", f"scale={width}:-2", "-q:v", "3", str(frame)], timeout=60)
        if frame.exists():
            frames.append(frame)
    return frames


async def concat_audio(parts: list[Path], dst: Path, gap_seconds: float = 0.25) -> Path:
    """Join TTS chunks with a short pause between them, re-encoded as one MP3."""
    if len(parts) == 1:
        shutil.copyfile(parts[0], dst)
        return dst
    inputs: list[str] = []
    labels = []
    for i, part in enumerate(parts):
        inputs += ["-i", str(part)]
        pad = f",apad=pad_dur={gap_seconds}" if i < len(parts) - 1 else ""
        labels.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=mono{pad}[a{i}]")
    graph = ";".join(labels) + ";" + "".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[out]"
    await _run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[out]",
                "-c:a", "libmp3lame", "-b:a", "192k", str(dst)])
    return dst


# --------------------------------------------------------------------------
# Timeline planning (duration sync)
# --------------------------------------------------------------------------
@dataclass(slots=True)
class TimelineItem:
    kind: str  # "video" | "photo"
    path: Path
    natural_duration: float | None = None  # clips only
    requested_duration: float | None = None  # photos (optional)
    transition: str | None = None  # transition INTO this item
    planned_duration: float = 0.0
    stretch: float = 1.0  # clips: playback slow-down factor (1.0 = natural speed)
    freeze_seconds: float = 0.0  # clips: last frame held this long
    frames: int = 0


@dataclass(slots=True)
class Plan:
    items: list[TimelineItem]
    narration_seconds: float
    tail_seconds: float
    transition_seconds: float
    fps: int
    total_duration: float  # exact, frame-aligned length of the cut
    visual_seconds_before_sync: float  # what the raw material would have lasted
    notes: list[str] = field(default_factory=list)

    @property
    def total_frames(self) -> int:
        return round(self.total_duration * self.fps)


class PlanRejected(ValueError):
    """The timeline cannot be synced to the narration; the message tells the agent what to fix."""


def _fit_photos(photos: list[TimelineItem], total: float) -> None:
    """Share exactly ``total`` seconds among photos in proportion to their weights, each kept within
    [MIN_ITEM_SECONDS, MAX_PHOTO_SECONDS]; callers guarantee ``MIN*n <= total <= MAX*n``.

    ``sum(clamp(w_i * s))`` is continuous and non-decreasing in the scale ``s``, so bisection finds the
    scale that fills the budget exactly, however skewed the requested durations are.
    """
    explicit = [p.requested_duration for p in photos if p.requested_duration]
    default = sum(explicit) / len(explicit) if explicit else DEFAULT_PHOTO_WEIGHT
    weights = [p.requested_duration or default for p in photos]

    def clamp(value: float) -> float:
        return min(max(value, MIN_ITEM_SECONDS), MAX_PHOTO_SECONDS)

    lo, hi = 0.0, MAX_PHOTO_SECONDS / min(weights)
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(clamp(w * mid) for w in weights) < total:
            lo = mid
        else:
            hi = mid
    for photo, weight in zip(photos, weights, strict=True):
        photo.planned_duration = clamp(weight * hi)


def _spread_drift(items: list[TimelineItem], drift: int, fps: int) -> None:
    """Absorb frame-rounding drift on items that have room, never pushing one below the minimum.

    Photos absorb drift first in both directions (they have no natural length); only when no photo
    has room does a clip gain a frame (rendered as a held last frame) or lose one.
    """
    min_frames = math.ceil(MIN_ITEM_SECONDS * fps - EPS)
    max_photo_frames = round(MAX_PHOTO_SECONDS * fps)
    photos = [it for it in items if it.kind == "photo"]
    clips = [it for it in items if it.kind == "video"]
    while drift > 0:
        room = [it for it in photos if it.frames < max_photo_frames] or clips or items
        min(room, key=lambda it: it.frames).frames += 1
        drift -= 1
    while drift < 0:
        room = ([it for it in photos if it.frames > min_frames] or [it for it in clips if it.frames > min_frames]
                or items)
        max(room, key=lambda it: it.frames).frames -= 1
        drift += 1


def _extend_videos(videos: list[TimelineItem], gap: float) -> float:
    """Close a gap by slowing clips (up to MAX_STRETCH), then holding last frames. Returns the gap left."""
    if gap <= EPS or not videos:
        return max(gap, 0.0)
    natural = sum(v.natural_duration or 0.0 for v in videos)
    stretch_cap = natural * (MAX_STRETCH - 1.0)
    factor = 1.0 + min(gap, stretch_cap) / natural if natural > 0 else 1.0
    for v in videos:
        v.stretch = factor
        v.planned_duration = (v.natural_duration or 0.0) * factor
    gap -= min(gap, stretch_cap)
    if gap <= EPS:
        return 0.0
    per = min(gap / len(videos), MAX_FREEZE_SECONDS)
    for v in videos:
        v.freeze_seconds = per
        v.planned_duration += per
    return max(gap - per * len(videos), 0.0)


def _trim_videos(videos: list[TimelineItem], excess: float) -> float:
    """Shorten clips proportionally (never below MIN_ITEM_SECONDS). Returns the excess left."""
    if excess <= EPS or not videos:
        return max(excess, 0.0)
    trimmable = sum(max(v.planned_duration - MIN_ITEM_SECONDS, 0.0) for v in videos)
    if trimmable <= EPS:
        return excess
    ratio = min(excess / trimmable, 1.0)
    for v in videos:
        v.planned_duration -= max(v.planned_duration - MIN_ITEM_SECONDS, 0.0) * ratio
    return max(excess - trimmable, 0.0)


def plan_timeline(items: list[TimelineItem], narration_seconds: float, transition_seconds: float, *,
                  tail_seconds: float = DEFAULT_TAIL_SECONDS, fps: int = 30) -> Plan:
    """Give every item a duration so the cut lasts exactly narration + tail (see module docs)."""
    if not items:
        raise PlanRejected("The timeline is empty.")
    if narration_seconds <= 0:
        raise PlanRejected("The narration has no duration.")
    n = len(items)
    t_frames = round(transition_seconds * fps) if n > 1 else 0
    t = t_frames / fps
    target_frames = round((narration_seconds + tail_seconds) * fps)
    target = target_frames / fps
    needed = target + (n - 1) * t
    notes: list[str] = []

    videos = [it for it in items if it.kind == "video"]
    photos = [it for it in items if it.kind == "photo"]
    for v in videos:
        v.planned_duration, v.stretch, v.freeze_seconds = float(v.natural_duration or 0.0), 1.0, 0.0
    video_total = sum(v.planned_duration for v in videos)
    before_sync = video_total + sum(p.requested_duration or DEFAULT_PHOTO_WEIGHT for p in photos) - (n - 1) * t
    remaining = needed - video_total

    def not_enough(left: float) -> PlanRejected:
        return PlanRejected(
            f"The narration lasts {narration_seconds:.1f}s but the timeline can only cover "
            f"{target - left:.1f}s even with photos at {MAX_PHOTO_SECONDS:.0f}s each, clips slowed by "
            f"{(MAX_STRETCH - 1) * 100:.0f}% and {MAX_FREEZE_SECONDS:.1f}s holds. Generate about {left + 2:.0f}s more "
            "material (video segments or photos) and call finalize_video again.")

    def too_much(left: float) -> PlanRejected:
        return PlanRejected(
            f"The timeline is {left:.1f}s longer than the {narration_seconds:.1f}s narration even after trimming "
            f"every clip to {MIN_ITEM_SECONDS}s and every photo to {MIN_ITEM_SECONDS}s. Remove some items "
            "(or write a longer narration) and call finalize_video again.")

    if photos:
        min_p, max_p = MIN_ITEM_SECONDS * len(photos), MAX_PHOTO_SECONDS * len(photos)
        if remaining > max_p + EPS:
            left = _extend_videos(videos, remaining - max_p)
            if left > EPS:
                raise not_enough(left)
            for p in photos:
                p.planned_duration = MAX_PHOTO_SECONDS
        elif remaining >= min_p - EPS:
            _fit_photos(photos, remaining)
        else:
            for p in photos:
                p.planned_duration = MIN_ITEM_SECONDS
            left = _trim_videos(videos, min_p - remaining)
            if left > EPS:
                raise too_much(left)
    elif remaining > EPS:
        left = _extend_videos(videos, remaining)
        if left > EPS:
            raise not_enough(left)
    elif remaining < -EPS:
        left = _trim_videos(videos, -remaining)
        if left > EPS:
            raise too_much(left)

    # Quantise to whole frames and spread the rounding drift, so the total is exact.
    for it in items:
        it.frames = max(round(it.planned_duration * fps), 1)
    drift = target_frames + (n - 1) * t_frames - sum(it.frames for it in items)
    if abs(drift) > n + 1:  # rounding alone moves at most half a frame per item
        raise MediaError(f"internal timeline error: {drift} frames of drift after planning")
    _spread_drift(items, drift, fps)
    for it in items:
        it.planned_duration = it.frames / fps
        if it.kind == "video":
            it.freeze_seconds = min(it.freeze_seconds, it.planned_duration)

    for i, it in enumerate(items):
        if it.planned_duration < max(MIN_ITEM_SECONDS - 1.0 / fps, t + 0.2):
            raise PlanRejected(f"Timeline item {i} ({it.kind}) would only be on screen for {it.planned_duration:.2f}s. "
                               "Use fewer items or longer clips.")
        if i > 0 and not it.transition:
            it.transition = TRANSITIONS[(i - 1) % len(TRANSITIONS)]

    total_frames = sum(it.frames for it in items) - (n - 1) * t_frames
    if total_frames != target_frames:  # invariant: the plan is exact
        raise PlanRejected(f"internal sync error: planned {total_frames} frames, expected {target_frames}")

    if videos and videos[0].stretch > 1.0 + EPS:
        notes.append(f"Clips play {(videos[0].stretch - 1) * 100:.1f}% slower to match the narration.")
    if any(v.freeze_seconds > EPS for v in videos):
        notes.append(f"Clips hold their last frame for {max(v.freeze_seconds for v in videos):.2f}s to match the narration.")
    if any(v.planned_duration + 1.0 / fps < (v.natural_duration or 0) * v.stretch for v in videos):
        notes.append("Some clips were trimmed to match the narration.")
    if photos and any(p.requested_duration and abs(p.planned_duration - p.requested_duration) > 0.25 for p in photos):
        notes.append("Photo durations were rescaled to match the narration.")
    return Plan(items=items, narration_seconds=narration_seconds, tail_seconds=tail_seconds, transition_seconds=t,
                fps=fps, total_duration=target, visual_seconds_before_sync=before_sync, notes=notes)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
_ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]


async def render_item(item: TimelineItem, index: int, out: Path, width: int, height: int, fps: int) -> Path:
    frames = item.frames or max(round(item.planned_duration * fps), 1)
    fill = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"
    if item.kind == "video":
        # Slow down if planned, pad generously with the last frame, then cut to the exact frame count.
        vf = (f"{fill},setpts=(PTS-STARTPTS)*{item.stretch:.6f},fps={fps},"
              f"tpad=stop_mode=clone:stop_duration={item.freeze_seconds + 2:.3f},"
              f"trim=end_frame={frames},setpts=PTS-STARTPTS,format=yuv420p")
        args = ["ffmpeg", "-y", "-v", "error", "-i", str(item.path), "-an", "-vf", vf,
                "-frames:v", str(frames), "-r", str(fps), *_ENCODE, str(out)]
    else:
        # Upscale first so zoompan moves smoothly instead of jittering on integer pixels.
        big_w, big_h = width * 2, height * 2
        zoom = "min(zoom+0.0009,1.15)" if index % 2 == 0 else "if(eq(on,0),1.15,max(zoom-0.0009,1.0))"
        pan_x = "iw/2-(iw/zoom/2)" if index % 3 else f"(iw-iw/zoom)*on/{frames}"
        vf = (
            f"scale={big_w}:{big_h}:force_original_aspect_ratio=increase,crop={big_w}:{big_h},setsar=1,"
            f"zoompan=z='{zoom}':x='{pan_x}':y='ih/2-(ih/zoom/2)':d={frames}:s={width}x{height}:fps={fps},"
            "format=yuv420p"
        )
        args = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(item.path), "-vf", vf,
                "-frames:v", str(frames), "-r", str(fps), *_ENCODE, str(out)]
    await _run(args, timeout=900)
    return out


@dataclass(slots=True)
class MusicBed:
    path: Path
    volume: float  # linear gain: 0.10 = 10 % of the original level

    async def loops_needed(self, seconds: float) -> int:
        length = (await probe(self.path)).duration
        return max(math.ceil(seconds / length), 1) if length > 0 else 1


async def compose(plan: Plan, narration: Path, work_dir: Path, output: Path,
                  width: int, height: int, fps: int, music: MusicBed | None = None) -> ProbeResult:
    """Render the plan over the narration (+ looped music) and verify the streams are in sync."""
    require_ffmpeg()
    if fps != plan.fps:
        raise MediaError(f"plan was made for {plan.fps} fps but rendering at {fps} fps")
    work_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for i, item in enumerate(plan.items):
        parts.append(await render_item(item, i, work_dir / f"part_{i:02d}.mp4", width, height, fps))

    inputs: list[str] = []
    for part in parts:
        inputs += ["-i", str(part)]
    narration_index = len(parts)
    inputs += ["-i", str(narration)]
    if music is not None:
        inputs += ["-stream_loop", "-1", "-i", str(music.path)]  # repeat the track until the video ends
    music_index = narration_index + 1

    t = plan.transition_seconds
    total = plan.total_duration
    filters: list[str] = []
    label = "[0:v]"
    elapsed = plan.items[0].planned_duration
    for i in range(1, len(parts)):
        offset = elapsed - t
        out_label = f"[x{i}]"
        filters.append(
            f"{label}[{i}:v]xfade=transition={plan.items[i].transition}:duration={t:.6f}:offset={offset:.6f}{out_label}"
        )
        label = out_label
        elapsed = offset + plan.items[i].planned_duration
    fade_out_at = max(total - 0.8, 0.0)
    filters.append(f"{label}fade=t=in:st=0:d=0.5,fade=t=out:st={fade_out_at:.3f}:d=0.8,"
                   f"trim=end_frame={plan.total_frames},format=yuv420p[vout]")
    narr = (f"[{narration_index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad,atrim=0:{total:.6f}")
    end_fade = f"afade=t=out:st={max(total - 0.8, 0):.3f}:d=0.8"
    if music is None:
        filters.append(f"{narr},{end_fade}[aout]")
    else:
        filters.append(f"{narr}[narr]")
        filters.append(f"[{music_index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                       f"volume={music.volume:.4f},atrim=0:{total:.6f},afade=t=in:st=0:d=1.0[bed]")
        # normalize=0 keeps the narration at full level and the bed at exactly the requested gain.
        filters.append(f"[narr][bed]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,{end_fade}[aout]")

    output.parent.mkdir(parents=True, exist_ok=True)
    await _run([
        "ffmpeg", "-y", "-v", "error", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        *_ENCODE, "-r", str(fps), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{total:.6f}", "-movflags", "+faststart", str(output),
    ], timeout=1800)

    result = await probe(output)
    if not (result.has_video and result.has_audio):
        raise MediaError("The rendered file is missing its video or audio stream")
    tolerance = max(1.5 / fps, 0.05)
    v_dur = result.video_duration if result.video_duration is not None else result.duration
    a_dur = result.audio_duration if result.audio_duration is not None else result.duration
    if abs(v_dur - a_dur) > tolerance or abs(v_dur - total) > tolerance:
        raise MediaError(f"duration sync check failed: video {v_dur:.3f}s, audio {a_dur:.3f}s, planned {total:.3f}s")
    return result

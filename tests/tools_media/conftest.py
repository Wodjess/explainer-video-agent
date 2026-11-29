"""Fixtures for the tool-server (app/mcp_server.py) and media-pipeline (app/media.py) tests.

Isolation: these tests never reach a real Redis, OpenRouter or the network, and never write
outside pytest's tmp directories.

* An autouse guard empties ``mcp_server.JOB`` and makes ``get_settings``, ``JobStore``,
  ``OpenRouterClient`` and ``read_web_page`` raise, so a test that forgets the ``job`` fixture
  fails loudly instead of falling back to env.env, the live Redis or the web.
* The ``job`` fixture points ``JOB`` at the fakeredis ``store`` (tests/conftest.py), temp
  settings (``data_dir=tmp_path``, synthetic voice sample and music bed, small output size) and a
  ``FakeClient`` that writes small synthetic media made with ffmpeg and records every call.
  ``judge_video``/``judge_photo`` are replaced by a ``ScriptedJudge``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

from app import mcp_server
from app.config import Settings
from app.judge import Verdict
from app.store import job_key

JOB_ID = "tm-job"
# Never used for I/O (JOB.store is always fakeredis). It names a closed port on purpose, so an
# accidental real connection would fail fast instead of touching the live Redis on :6379.
UNUSED_REDIS_URL = "redis://127.0.0.1:1/15"


# --------------------------------------------------------------------------------------------
# ffmpeg helpers and synthetic media
# --------------------------------------------------------------------------------------------
def run_ffmpeg(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", *args], check=True, capture_output=True)


def ffprobe_json(path: Path, *args: str) -> dict[str, Any]:
    out = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


class Media:
    """Small synthetic media files, generated once per session and shared read-only."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _make(self, name: str, *args: str) -> Path:
        path = self.root / name
        if not path.exists():
            tmp = path.with_name(f"partial_{path.name}")
            run_ffmpeg(*args, str(tmp))
            tmp.replace(path)
        return path

    # -- generators ----------------------------------------------------------------------------
    def clip(self, seconds: float = 3.0, size: str = "320x180", rate: int = 24) -> Path:
        """A moving testsrc2 clip (every frame differs), H.264, no audio."""
        return self._make(f"clip_{seconds}s_{size}_{rate}fps.mp4", "-f", "lavfi",
                          "-i", f"testsrc2=size={size}:rate={rate}:duration={seconds}",
                          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p")

    def photo(self, color: str = "orange", size: str = "640x360") -> Path:
        return self._make(f"photo_{color}_{size}.png", "-f", "lavfi", "-i", f"color=c={color}:size={size}",
                          "-frames:v", "1")

    def gradient(self, seed: int = 1, size: str = "640x360") -> Path:
        """A gradient still, so zoom/pan movement is visible frame to frame."""
        return self._make(f"gradient_{seed}_{size}.png", "-f", "lavfi",
                          "-i", f"gradients=size={size}:seed={seed}", "-frames:v", "1")

    def tone(self, seconds: float = 3.0, freq: int = 300, *, stereo: bool = False, ext: str = "mp3") -> Path:
        """A sine tone (mean level about -21.5 dBFS). ``stereo`` duplicates the channel at full level."""
        pan = ["-af", "pan=stereo|c0=c0|c1=c0"] if stereo else []
        codec = ["-c:a", "libmp3lame", "-b:a", "128k"] if ext == "mp3" else ["-c:a", "pcm_s16le"]
        return self._make(f"tone_{seconds}s_{freq}hz_{'stereo' if stereo else 'mono'}.{ext}", "-f", "lavfi",
                          "-i", f"sine=frequency={freq}:duration={seconds}:sample_rate=44100", *pan, *codec)

    def silence(self, seconds: float = 3.0) -> Path:
        return self._make(f"silence_{seconds}s.mp3", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                          "-t", str(seconds), "-c:a", "libmp3lame", "-b:a", "128k")

    def cover_art_mp3(self) -> Path:
        """A 2 s MP3 with an embedded PNG cover (shows up in ffprobe as an attached_pic video stream)."""
        cover = self.photo("red", "64x64")
        return self._make("tone_with_cover.mp3", "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
                          "-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame", "-c:v", "png",
                          "-disposition:v:0", "attached_pic", "-id3v2_version", "3")

    def garbage(self) -> Path:
        path = self.root / "garbage.bin"
        if not path.exists():
            path.write_bytes(b"this is not a media file\x00\x01" * 64)
        return path

    # -- analysis --------------------------------------------------------------------------------
    @staticmethod
    def streams(path: Path, *, count_frames: bool = False) -> list[dict[str, Any]]:
        args = ["-show_entries",
                "stream=codec_type,codec_name,width,height,duration,nb_read_frames,r_frame_rate,sample_rate,"
                "channels:stream_disposition=attached_pic"]
        if count_frames:
            args.insert(0, "-count_frames")
        return ffprobe_json(path, *args)["streams"]

    def stream(self, path: Path, kind: str, *, count_frames: bool = False) -> dict[str, Any]:
        (only,) = [s for s in self.streams(path, count_frames=count_frames) if s["codec_type"] == kind]
        return only

    def frame_count(self, path: Path) -> int:
        return int(self.stream(path, "video", count_frames=True)["nb_read_frames"])

    @staticmethod
    def volume(path: Path, start: float | None = None, duration: float | None = None) -> tuple[float, float]:
        """(mean_volume, max_volume) in dB from ffmpeg's volumedetect, optionally for a window."""
        args = ["ffmpeg", "-nostdin", "-v", "info"]
        if start is not None:
            args += ["-ss", f"{start:.3f}"]
        if duration is not None:
            args += ["-t", f"{duration:.3f}"]
        args += ["-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"]
        err = subprocess.run(args, check=True, capture_output=True, text=True).stderr
        found = dict(re.findall(r"(mean|max)_volume: (-?inf|-?[\d.]+) dB", err))
        return float(found["mean"]), float(found["max"])

    @staticmethod
    def freeze_starts(path: Path, *, min_seconds: float = 0.3) -> list[float]:
        """Start times of frozen stretches (ffmpeg freezedetect)."""
        err = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-map", "0:v:0",
                              "-vf", f"freezedetect=n=-50dB:d={min_seconds}", "-f", "null", "-"],
                             check=True, capture_output=True, text=True).stderr
        return [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]

    @staticmethod
    def frame_md5s(path: Path) -> list[str]:
        out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
                              "-f", "framemd5", "-"], check=True, capture_output=True, text=True).stdout
        return [line.rsplit(",", 1)[-1].strip() for line in out.splitlines() if line and not line.startswith("#")]


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> Media:
    return Media(tmp_path_factory.mktemp("tm_media"))


# --------------------------------------------------------------------------------------------
# isolation guard
# --------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolate_from_live_resources(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("tests/tools_media must never use real settings, Redis, OpenRouter or the web")

    monkeypatch.setattr(mcp_server.JOB, "__dict__", {})
    for name in ("get_settings", "JobStore", "OpenRouterClient", "read_web_page", "judge_video", "judge_photo"):
        monkeypatch.setattr(mcp_server, name, refuse)
    for var in ("VIDEO_AGENT_SETTINGS", "VIDEO_AGENT_ENV_FILE", "VIDEO_JOB_ID"):
        monkeypatch.delenv(var, raising=False)


# --------------------------------------------------------------------------------------------
# fake OpenRouter client and scripted judge
# --------------------------------------------------------------------------------------------
@dataclass
class Call:
    name: str
    args: dict[str, Any]
    stage: str | None = None  # the job's stage when the call started
    detail: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _pop(script: list, default: Any) -> Any:
    return script.pop(0) if script else default


class FakeClient:
    """Stands in for OpenRouterClient (same method signatures).

    Media methods copy small synthetic files to ``out``. The ``*_errors`` / ``*_sources`` /
    ``*_costs`` lists script the i-th call of a method (``None`` in ``*_errors`` = success); when a
    list runs out the defaults apply. Each call records the job's stage at the time it started.
    """

    def __init__(self, media: Media, store, job_id: str) -> None:
        self.media, self.store, self.job_id = media, store, job_id
        self.calls: list[Call] = []
        self.delay = 0.0
        self.in_flight = 0
        self.max_in_flight = 0
        # research
        self.search_result: dict[str, Any] | None = None
        self.search_error: Exception | None = None
        self.fetch_text = "Fetched text. " * 40
        # narration
        self.speech_source: Path = media.tone(4.0, 220)
        self.speech_error: Exception | None = None
        # video
        self.video_source: Path = media.clip(3.0)
        self.video_sources: list[Path] = []
        self.video_errors: list[Exception | None] = []
        self.video_costs: list[float | None] = []
        self.video_cost: float | None = 0.1
        self.video_hook: Callable[[Call], Awaitable[None]] | None = None
        # images
        self.image_source: Path = media.gradient(1)
        self.image_sources: list[Path] = []
        self.image_errors: list[Exception | None] = []
        self.image_costs: list[float | None] = []
        self.image_cost: float | None = 0.04
        self.image_url: str | None = "https://images.test/generated.png"
        self.image_expires_at: float | None = None
        self.image_hook: Callable[[Call], Awaitable[None]] | None = None
        # chat (judge)
        self.chat_responses: list[dict[str, Any] | Exception] = []

    def called(self, name: str) -> list[Call]:
        return [c for c in self.calls if c.name == name]

    async def _enter(self, name: str, **args: Any) -> Call:
        record = await self.store.redis.hgetall(job_key(self.job_id))
        call = Call(name, args, record.get("stage"), record.get("stage_detail"))
        self.calls.append(call)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(self.delay)  # also lets parallel tool calls interleave
        return call

    def _leave(self) -> None:
        self.in_flight -= 1

    async def aclose(self) -> None:
        pass

    async def web_search(self, query: str, *, max_results: int = 5) -> dict[str, Any]:
        await self._enter("web_search", query=query, max_results=max_results)
        try:
            if self.search_error is not None:
                raise self.search_error
            return self.search_result or {
                "query": query, "digest": "- Fact one (2024).\n- Fact two.",
                "sources": [{"title": "Source A", "url": "https://a.test/1"},
                            {"title": "Source B", "url": "https://b.test/2"}]}
        finally:
            self._leave()

    async def web_fetch(self, url: str, *, max_words: int = 3000) -> str:
        await self._enter("web_fetch", url=url, max_words=max_words)
        self._leave()
        return self.fetch_text

    async def speech(self, text: str, out: Path, *, reference_audio: Path, reference_text: str) -> Path:
        await self._enter("speech", text=text, out=out, reference_audio=reference_audio, reference_text=reference_text)
        try:
            if self.speech_error is not None:
                raise self.speech_error
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.speech_source, out)
            return out
        finally:
            self._leave()

    async def generate_video(self, prompt: str, out: Path, *, duration: int, resolution: str, aspect_ratio: str,
                             seed: int | None = None, start_image_url: str | None = None,
                             on_progress: Callable[[str], Awaitable[None]] | None = None,
                             poll_seconds: float = 10.0, timeout_seconds: float = 1500.0) -> dict[str, Any]:
        call = await self._enter("generate_video", prompt=prompt, out=out, duration=duration, resolution=resolution,
                                 aspect_ratio=aspect_ratio, seed=seed, start_image_url=start_image_url,
                                 on_progress=on_progress)
        try:
            error = _pop(self.video_errors, None)
            source = _pop(self.video_sources, self.video_source)
            cost = _pop(self.video_costs, self.video_cost)
            if self.video_hook is not None:
                await self.video_hook(call)
            if error is not None:
                raise error
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out)
            return {"job_id": f"fake-video-{len(self.calls)}", "cost": cost}
        finally:
            self._leave()

    async def generate_image(self, prompt: str, out: Path, *, aspect_ratio: str = "16:9",
                             quality: str = "high") -> dict[str, Any]:
        call = await self._enter("generate_image", prompt=prompt, out=out, aspect_ratio=aspect_ratio, quality=quality)
        try:
            error = _pop(self.image_errors, None)
            source = _pop(self.image_sources, self.image_source)
            cost = _pop(self.image_costs, self.image_cost)
            if self.image_hook is not None:
                await self.image_hook(call)
            if error is not None:
                raise error
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out)
            return {"url": self.image_url, "expires_at": self.image_expires_at, "cost": cost}
        finally:
            self._leave()

    async def chat_json(self, **kwargs: Any) -> dict[str, Any]:
        await self._enter("chat_json", **kwargs)
        self._leave()
        item = _pop(self.chat_responses, {"accept": True, "score": 8, "issues": [], "prompt_advice": ""})
        if isinstance(item, Exception):
            raise item
        return item


class ScriptedJudge:
    """Replaces judge_video / judge_photo with verdicts taken from ``script`` (one per call).

    Items may be Verdicts or exceptions (raised). When the script is empty, ``default`` is used;
    with no default every take is accepted with score 8.
    """

    def __init__(self, store, job_id: str) -> None:
        self.store, self.job_id = store, job_id
        self.script: list[Verdict | Exception] = []
        self.default: Verdict | None = None
        self.calls: list[Call] = []
        self.hook: Callable[[Call], Awaitable[None]] | None = None

    def queue(self, *items: Verdict | Exception) -> None:
        self.script.extend(items)

    async def _run(self, kind: str, path: Path, prompt: str) -> Verdict:
        record = await self.store.redis.hgetall(job_key(self.job_id))
        call = Call(kind, {"path": Path(path), "prompt": prompt}, record.get("stage"), record.get("stage_detail"))
        self.calls.append(call)
        if self.hook is not None:
            await self.hook(call)
        item = _pop(self.script, self.default or Verdict(True, 8, method="video" if kind == "video" else "image"))
        if isinstance(item, Exception):
            raise item
        return dataclasses.replace(item, issues=list(item.issues))

    async def video(self, client, settings, clip: Path, prompt: str) -> Verdict:
        return await self._run("video", clip, prompt)

    async def photo(self, client, settings, image: Path, prompt: str) -> Verdict:
        return await self._run("photo", image, prompt)


# --------------------------------------------------------------------------------------------
# the isolated job
# --------------------------------------------------------------------------------------------
class JobEnv:
    """Handle on the isolated job: settings, fakes and readers for the job's Redis state."""

    def __init__(self, store, client: FakeClient, judge: ScriptedJudge, make_settings) -> None:
        self.id = JOB_ID
        self.store = store
        self.client = client
        self.judge = judge
        self._make_settings = make_settings
        self.settings: Settings = make_settings()
        self._created = 0

    def configure(self, **overrides: Any) -> Settings:
        """Swap JOB.settings for the temp defaults plus ``overrides``."""
        self.settings = self._make_settings(**overrides)
        mcp_server.JOB.__dict__["settings"] = self.settings
        return self.settings

    @property
    def dir(self) -> Path:
        return self.settings.job_dir(self.id)

    async def record(self) -> dict[str, str]:
        return await self.store.redis.hgetall(job_key(self.id))

    async def stage(self) -> tuple[str | None, str | None]:
        record = await self.record()
        return record.get("stage"), record.get("stage_detail")

    async def events(self) -> list[tuple[str | None, str]]:
        return [(e["stage"], e["message"]) for e in await self.store.events(self.id, limit=200)]

    async def active(self) -> dict[str, dict[str, Any]]:
        raw = await self.store.redis.hgetall(f"{job_key(self.id)}:active")
        return {token: json.loads(value) for token, value in raw.items()}

    async def counter(self, name: str) -> int | None:
        value = await self.store.redis.hget(job_key(self.id), name)
        return int(value) if value is not None else None

    async def add_asset(self, asset_id: str, kind: str, path: Path, **meta: Any) -> None:
        self._created += 1
        meta.setdefault("created_at", f"2026-01-01T00:00:{self._created:02d}+00:00")
        await self.store.put_asset(self.id, asset_id, {"kind": kind, "path": str(path), **meta})

    async def asset(self, asset_id: str) -> dict[str, Any] | None:
        return await self.store.asset(self.id, asset_id)

    async def cancel(self) -> None:
        await self.store.request_cancel(self.id)


@pytest.fixture
async def job(store, tmp_path: Path, media: Media, monkeypatch) -> JobEnv:
    def make_settings(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "openrouter_api_key": "test",
            "redis_url": UNUSED_REDIS_URL,
            "data_dir": tmp_path,
            "voice_sample_path": media.tone(2.0, 180),
            "voice_sample_text": "Hi! This is the reference voice used by the tests.",
            "background_music_enabled": False,
            "background_music_path": media.tone(2.0, 440, stereo=True),
            "output_width": 320,
            "output_height": 180,
            "output_fps": 30,
        }
        values.update(overrides)
        return Settings(**values)

    client = FakeClient(media, store, JOB_ID)
    judge = ScriptedJudge(store, JOB_ID)
    env = JobEnv(store, client, judge, make_settings)
    monkeypatch.setattr(mcp_server.JOB, "__dict__", {})
    mcp_server.JOB.__dict__.update({"id": JOB_ID, "settings": env.settings, "store": store, "client": client})
    monkeypatch.setattr(mcp_server, "judge_video", judge.video)
    monkeypatch.setattr(mcp_server, "judge_photo", judge.photo)
    mcp_server._ACTIVITY.set(None)
    await store.redis.hset(job_key(JOB_ID), mapping={
        "id": JOB_ID, "prompt": "Explain rainbows", "status": "Generating", "stage": "TextNarrating",
        "stage_detail": "Agent is planning the video and writing the narration",
        "created_at": "2026-01-01T00:00:00+00:00", "updated_at": "2026-01-01T00:00:00+00:00"})
    return env

"""A local stand-in for the OpenRouter API, used by the offline end-to-end suite.

It listens on a random 127.0.0.1 port (uvicorn in a background thread) and serves
every OpenRouter endpoint the pipeline calls:

* ``POST /api/v1/chat/completions``, told apart by content:
  - agent requests (the harness pi-ai adapter: OpenAI Chat Completions with the
    ``mcp__video__*`` function tools, streamed as SSE) get a scripted agent that
    decides its next step from the tool results already in the conversation;
  - judge requests (``response_format`` json_schema + ``video_url``/``image_url``
    parts) get a verdict, optionally rejecting the first video take once;
  - ``openrouter:web_search`` requests get a digest plus ``url_citation`` annotations;
  - ``openrouter:web_fetch`` requests get page text;
* ``POST /api/v1/audio/speech``: an MP3 made with ffmpeg (quiet tone, then digital silence);
* ``POST /api/v1/videos`` + ``GET /api/v1/videos/{id}`` (+ ``/content``): Wan-style
  asynchronous jobs that report ``in_progress`` once (or until released) and then
  ``completed``, with an ffmpeg ``testsrc2`` 480p clip of the requested duration;
* ``POST /api/v1/images``: a PNG as ``b64_json``.

Every request is recorded in a thread-safe log (``requests()``) for assertions.
The ``Authorization`` header is never stored, only whether it was ``Bearer test-key``.

A ``TrapProxy`` is also provided: the suite points ``HTTP(S)_PROXY`` at it (with
``NO_PROXY`` for loopback), so any proxy-aware client that tries to reach a
non-local host such as openrouter.ai is recorded and refused instead of leaving
the machine.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import re
import secrets
import socket
import socketserver
import string
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

TEST_API_KEY = "test-key"
SECRET_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization", "x-api-key"})
TOOL_PREFIX = "mcp__video__"
SCENARIO_RE = re.compile(r"\[e2e-scenario:([a-z0-9_-]+)\]")
FAKE_SOURCE_URL = "https://example.org/fake-sources/rayleigh-scattering"
REJECT_ADVICE = "Keep the camera locked off and the horizon perfectly steady."
# About 26 KB, the size of one GLM "max" reasoning block in a real run.
LONG_REASONING = "Let me think this through carefully before choosing the shots. " * 400
NARRATION_SCRIPT = (
    "Sunlight looks white, but it is a mix of every colour. When it enters the atmosphere, tiny gas "
    "molecules scatter the short blue waves far more strongly than the long red ones, so blue light reaches "
    "our eyes from every direction of the sky."
)


# ----------------------------------------------------------------------------
# media made with ffmpeg
# ----------------------------------------------------------------------------
def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, capture_output=True, timeout=120)


class MediaFactory:
    """Creates (once) and caches the media files the fake endpoints return."""

    def __init__(self, root: Path, tone_seconds: float, silence_seconds: float) -> None:
        self.root = root
        self.tone_seconds = tone_seconds
        self.silence_seconds = silence_seconds
        self._lock = threading.Lock()
        self._cache: dict[str, bytes] = {}
        root.mkdir(parents=True, exist_ok=True)

    def _cached(self, key: str, make) -> bytes:
        with self._lock:
            if key not in self._cache:
                path = self.root / key
                make(path)
                self._cache[key] = path.read_bytes()
            return self._cache[key]

    def narration_mp3(self) -> bytes:
        """A quiet 330 Hz tone followed by digital silence (so the music bed can be measured there)."""
        def make(path: Path) -> None:
            _ffmpeg("-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={self.tone_seconds}",
                    "-af", f"volume=0.25,apad=pad_dur={self.silence_seconds}", "-ac", "1",
                    "-c:a", "libmp3lame", "-b:a", "96k", str(path))
        return self._cached(f"narration_{self.tone_seconds}_{self.silence_seconds}.mp3", make)

    def clip_mp4(self, seconds: int) -> bytes:
        """A 480p (854x480) H.264 test-pattern clip of exactly ``seconds`` seconds."""
        def make(path: Path) -> None:
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=854x480:rate=24:duration={seconds}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(path))
        return self._cached(f"clip_{seconds}s.mp4", make)

    def photo_png(self) -> bytes:
        def make(path: Path) -> None:
            _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=1024x576:rate=1:duration=1", "-frames:v", "1", str(path))
        return self._cached("photo.png", make)


# ----------------------------------------------------------------------------
# request log
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class LoggedRequest:
    seq: int
    at: float
    method: str
    path: str
    query: str
    host: str
    authorized: bool  # carried exactly "Bearer test-key" (the header itself is never stored)
    kind: str
    body: Any  # JSON body with long strings shortened (see _compact)
    note: str = ""
    headers: dict[str, str] = field(default_factory=dict)  # without authorization/cookies

    def short(self) -> str:
        return f"#{self.seq} {self.method} {self.path}{'?' + self.query if self.query else ''} [{self.kind}] {self.note}"


def _compact(value: Any, limit: int = 600) -> Any:
    """Shorten long strings (base64 media, system prompts) so the log stays small."""
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return f"{value[:120]}...<truncated, {len(value)} chars>"
    if isinstance(value, list):
        return [_compact(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _compact(v, limit) for k, v in value.items()}
    return value


def text_of(content: Any) -> str:
    """Plain text of an OpenAI message ``content`` (string or list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def media_part_types(body: dict[str, Any]) -> set[str]:
    types: set[str] = set()
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            types.update(p.get("type") for p in content if isinstance(p, dict) and p.get("type"))
    return types - {"text"}


def classify_chat(body: dict[str, Any]) -> str:
    tool_types = {t.get("type") for t in body.get("tools") or [] if isinstance(t, dict)}
    if "openrouter:web_search" in tool_types:
        return "web_search"
    if "openrouter:web_fetch" in tool_types:
        return "web_fetch"
    if any(isinstance(p, dict) and p.get("id") == "web" for p in body.get("plugins") or []):
        return "web_plugin"
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema" or media_part_types(body) & {"video_url", "image_url"}:
        return "judge"
    return "agent"


# ----------------------------------------------------------------------------
# the scripted agent
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class ToolCall:
    id: str
    name: str  # full tool name, e.g. mcp__video__web_search
    arguments: dict[str, Any]


@dataclass(slots=True)
class AgentTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    step: str = ""

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self.tool_calls else "stop"


class History:
    """Tool calls and results found in one agent request's ``messages``."""

    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.calls: dict[str, tuple[str, Any]] = {}
        self.order: list[str] = []
        self.results: dict[str, str] = {}
        self.user_text = ""
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role == "user":
                self.user_text += text_of(message.get("content")) + "\n"
            elif role == "assistant":
                for call in message.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or "").removeprefix(TOOL_PREFIX)
                    self.calls[str(call.get("id"))] = (name, fn.get("arguments"))
                    self.order.append(str(call.get("id")))
            elif role == "tool":
                self.results[str(message.get("tool_call_id"))] = text_of(message.get("content"))

    @property
    def scenario(self) -> str:
        match = SCENARIO_RE.search(self.user_text)
        return match.group(1) if match else "full"

    def results_for(self, name: str) -> list[str]:
        return [self.results[i] for i in self.order if self.calls[i][0] == name and i in self.results]

    def attempts(self, name: str) -> int:
        return sum(1 for i in self.order if self.calls[i][0] == name)

    def ids(self, key: str) -> list[str]:
        found: list[str] = []
        for call_id in self.order:
            for value in json_fields(self.results.get(call_id, ""), key):
                if value not in found:
                    found.append(value)
        return found


def json_fields(text: str, key: str) -> list[str]:
    """Values of ``"key": "value"`` in tool-result text (tolerates one level of JSON escaping)."""
    return re.findall(r'\\?"' + re.escape(key) + r'\\?"\s*:\s*\\?"([A-Za-z0-9_.\-]+)', text)


def finalize_succeeded(text: str) -> bool:
    return bool(re.search(r'\\?"status\\?"\s*:\s*\\?"complete', text))


class ScriptedAgent:
    """Plays the GLM agent: picks the next step from the conversation so far."""

    def __init__(self) -> None:
        self._ids = itertools.count(1)

    def _call(self, name: str, **arguments: Any) -> ToolCall:
        return ToolCall(id=f"call_{next(self._ids):03d}_{secrets.token_hex(4)}", name=TOOL_PREFIX + name,
                        arguments=arguments)

    def next_turn(self, messages: list[dict[str, Any]]) -> AgentTurn:
        history = History(messages)
        if history.scenario == "finalize-declines":
            return self._finalize_declines(history)
        if history.scenario == "long-reasoning":  # one long thinking block, then a plain answer
            return AgentTurn(text="I will not make a video for this request.", reasoning=LONG_REASONING,
                             step="long-reasoning")
        return self._full(history)

    # -- shared steps --------------------------------------------------------------
    def _narration(self, h: History) -> AgentTurn | None:
        """None when a narration exists; otherwise the turn that (re)creates it or gives up."""
        if any(json_fields(r, "audio_id") for r in h.results_for("generate_narration_audio")):
            return None
        if h.attempts("generate_narration_audio") >= 2:
            return AgentTurn(text="I could not voice the narration, so the video cannot be finished.",
                             step="give-up:narration")
        return AgentTurn(reasoning="Research done; now I voice the narration.",
                         tool_calls=[self._call("generate_narration_audio", script=NARRATION_SCRIPT)],
                         step="narration")

    def _finalize(self, h: History, timeline: list[dict[str, Any]], step: str) -> AgentTurn:
        audio_id = h.ids("audio_id")[-1]
        return AgentTurn(reasoning="All material is ready; assembling the final cut.",
                         tool_calls=[self._call("finalize_video", audio_id=audio_id, timeline=timeline)], step=step)

    # -- scenario "full": search, narrate, parallel visuals, finalize ------------------------
    def _full(self, h: History) -> AgentTurn:
        searched = any(json_fields(r, "query") and "digest" in r for r in h.results_for("web_search"))
        if not searched and h.attempts("web_search") < 2:
            return AgentTurn(reasoning="I should check the facts first.",
                             tool_calls=[self._call("web_search", query="why is the sky blue rayleigh scattering",
                                                    max_results=3)],
                             step="web_search")
        narration = self._narration(h)
        if narration is not None:
            return narration
        if not h.ids("segment_id") and h.attempts("generate_video_segment") >= 4:
            return AgentTurn(text="Video generation keeps failing; stopping.", step="give-up:video")
        if not h.results_for("generate_video_segment"):
            return AgentTurn(
                reasoning="The narration is short: two clips and one photo cover it.",
                tool_calls=[
                    self._call("generate_video_segment", duration_seconds=3,
                               prompt="Wide shot of a clear blue sky over calm sea, slow pan right, soft daylight"),
                    self._call("generate_video_segment", duration_seconds=4,
                               prompt="Sunlight beam passing through a glass prism in a dark lab, slow push-in"),
                    self._call("generate_photo",
                               prompt="Diagram-like illustration of sunlight scattering on air molecules, clean style"),
                ],
                step="visuals")
        finals = h.results_for("finalize_video")
        if any(finalize_succeeded(r) for r in finals):
            return AgentTurn(text="The video explains why the sky is blue: air molecules scatter short blue "
                                  "wavelengths of sunlight much more than red ones.", step="final-answer")
        if len(finals) >= 2:
            return AgentTurn(text="finalize_video keeps failing; stopping.", step="give-up:finalize")
        segments, photos = h.ids("segment_id"), h.ids("photo_id")
        if not segments:  # every clip failed: try the visuals once more
            return AgentTurn(tool_calls=[self._call("generate_video_segment", duration_seconds=4,
                                                    prompt="Wide shot of a clear blue sky over calm sea, static")],
                             step="visuals-retry")
        timeline: list[dict[str, Any]] = [{"asset_id": segments[0]}]
        timeline += [{"asset_id": p, "transition": "circleopen"} for p in photos[:1]]
        timeline += [{"asset_id": s, "transition": "smoothleft"} for s in segments[1:]]
        return self._finalize(h, timeline, "finalize")

    # -- scenario "finalize-declines": finalize with only a photo, then recover ---------------
    def _finalize_declines(self, h: History) -> AgentTurn:
        narration = self._narration(h)
        if narration is not None:
            if narration.tool_calls and not h.results_for("generate_photo"):
                narration.tool_calls.append(self._call(
                    "generate_photo", prompt="A red balloon floating over a green park, soft morning light"))
            return narration
        if not h.ids("photo_id"):
            if h.attempts("generate_photo") >= 3:
                return AgentTurn(text="Photo generation keeps failing; stopping.", step="give-up:photo")
            return AgentTurn(tool_calls=[self._call(
                "generate_photo", prompt="A red balloon floating over a green park, soft morning light")],
                step="photo")
        finals = h.results_for("finalize_video")
        if any(finalize_succeeded(r) for r in finals):
            return AgentTurn(text="A short video of a red balloon drifting over a park is ready.", step="final-answer")
        if not finals:
            return self._finalize(h, [{"asset_id": h.ids("photo_id")[0]}], "finalize-photo-only")
        if not h.ids("segment_id"):
            if h.attempts("generate_video_segment") >= 2:
                return AgentTurn(text="Video generation keeps failing; stopping.", step="give-up:video")
            return AgentTurn(reasoning="finalize_video declined: it needs a video segment.",
                             tool_calls=[self._call("generate_video_segment", duration_seconds=4,
                                                    prompt="A red balloon rising slowly over a green park, "
                                                           "static camera, soft morning light")],
                             step="video-after-decline")
        if len(finals) >= 3:
            return AgentTurn(text="finalize_video keeps failing; stopping.", step="give-up:finalize")
        return self._finalize(h, [{"asset_id": h.ids("segment_id")[0]},
                                  {"asset_id": h.ids("photo_id")[0], "transition": "dissolve"}], "finalize")


# ----------------------------------------------------------------------------
# OpenAI wire formats
# ----------------------------------------------------------------------------
def _usage(body: dict[str, Any], completion_tokens: int) -> dict[str, Any]:
    prompt_tokens = max(len(json.dumps(body.get("messages") or [])) // 4, 1)
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens, "cost": 0,
            "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}


def _gen_id() -> str:
    return "gen-" + "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(24))


def completion_json(body: dict[str, Any], message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    return {"id": _gen_id(), "object": "chat.completion", "created": int(time.time()), "provider": "FakeRouter",
            "model": body.get("model") or "fake", "choices": [{"index": 0, "logprobs": None,
                                                                "finish_reason": finish_reason,
                                                                "native_finish_reason": finish_reason,
                                                                "message": message}],
            "usage": _usage(body, 40)}


def agent_message(turn: AgentTurn) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
    if turn.reasoning:
        message["reasoning"] = turn.reasoning
    if turn.tool_calls:
        message["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                                 for c in turn.tool_calls]
    return message


def sse_events(body: dict[str, Any], turn: AgentTurn, with_reasoning: bool) -> list[str]:
    """The OpenAI streaming chunks for one assistant turn (OpenRouter flavour)."""
    base = {"id": _gen_id(), "object": "chat.completion.chunk", "created": int(time.time()),
            "model": body.get("model") or "fake", "provider": "FakeRouter"}

    def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
        payload = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish,
                                        "native_finish_reason": finish}], **extra}
        return f"data: {json.dumps(payload)}\n\n"

    events = [": OPENROUTER PROCESSING\n\n", chunk({"role": "assistant", "content": ""})]
    if with_reasoning and turn.reasoning:
        events.append(chunk({"role": "assistant", "content": "", "reasoning": turn.reasoning}))
    if turn.text:
        half = len(turn.text) // 2
        events += [chunk({"role": "assistant", "content": turn.text[:half]}),
                   chunk({"role": "assistant", "content": turn.text[half:]})]
    for index, call in enumerate(turn.tool_calls):
        arguments = json.dumps(call.arguments)
        half = len(arguments) // 2
        events.append(chunk({"role": "assistant", "content": None, "tool_calls": [
            {"index": index, "id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": arguments[:half]}}]}))
        events.append(chunk({"role": "assistant", "content": None, "tool_calls": [
            {"index": index, "function": {"arguments": arguments[half:]}}]}))
    events.append(chunk({"role": "assistant", "content": ""}, turn.finish_reason, usage=_usage(body, 60)))
    events.append("data: [DONE]\n\n")
    return events


# ----------------------------------------------------------------------------
# the server
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class FakeConfig:
    reject_first_video_take: bool = False  # the first judged video take is rejected once
    hold_videos: bool = False  # video jobs stay in_progress until released
    speech_latency: float = 1.0  # seconds, so the AudioGenerating stage is observable
    image_latency: float = 1.0
    stream_reasoning: bool = True
    narration_tone_seconds: float = 5.0
    narration_silence_seconds: float = 1.0


class FakeOpenRouter:
    def __init__(self, media_dir: Path, debug_dir: Path | None = None) -> None:
        self.config = FakeConfig()
        self.media = MediaFactory(media_dir, self.config.narration_tone_seconds, self.config.narration_silence_seconds)
        self.debug_dir = debug_dir
        self.agent = ScriptedAgent()
        self.port = 0
        self._lock = threading.Lock()
        self._log: list[LoggedRequest] = []
        self._agent_bodies: list[dict[str, Any]] = []
        self._seq = itertools.count(1)
        self._video_seq = itertools.count(1)
        self._videos: dict[str, dict[str, Any]] = {}
        self._judged: list[dict[str, Any]] = []
        self._rejected_once = False
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.app = self._build_app()

    # -- lifecycle -----------------------------------------------------------------
    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def base_url(self) -> str:
        return f"{self.origin}/api/v1"

    @property
    def netloc(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> None:
        # Warm the media cache so request latency stays predictable.
        self.media.narration_mp3()
        self.media.photo_png()
        for seconds in (3, 4):
            self.media.clip_mp4(seconds)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        config = uvicorn.Config(self.app, log_level="warning", access_log=False, lifespan="off", loop="asyncio",
                                http="h11", timeout_keep_alive=300)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [sock]},
                                        name="fake-openrouter", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("the fake OpenRouter server did not start")
            time.sleep(0.02)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)

    def reset(self) -> None:
        """Forget requests and video jobs and restore the default behaviour (between tests)."""
        with self._lock:
            self._log.clear()
            self._agent_bodies.clear()
            self._videos.clear()
            self._judged.clear()
            self._rejected_once = False
            self.config.reject_first_video_take = False
            self.config.hold_videos = False

    # -- inspection ----------------------------------------------------------------
    def requests(self, kind: str | None = None) -> list[LoggedRequest]:
        with self._lock:
            return [r for r in self._log if kind is None or r.kind == kind]

    def agent_bodies(self) -> list[dict[str, Any]]:
        """Full (uncompacted) bodies of every agent chat request, in arrival order."""
        with self._lock:
            return list(self._agent_bodies)

    def judged(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._judged)

    def video_jobs(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._videos.items()}

    def log_tail(self, n: int = 40) -> str:
        return "\n".join(r.short() for r in self.requests()[-n:]) or "(no requests)"

    # -- internals -----------------------------------------------------------------
    def _record(self, request: Request, kind: str, body: Any, note: str = "") -> LoggedRequest:
        headers = {k: v for k, v in request.headers.items() if k not in SECRET_HEADERS}
        entry = LoggedRequest(
            seq=next(self._seq), at=time.time(), method=request.method, path=request.url.path,
            query=request.url.query, host=request.headers.get("host", ""),
            authorized=request.headers.get("authorization") == f"Bearer {TEST_API_KEY}",
            kind=kind, body=_compact(body), note=note, headers=headers)
        with self._lock:
            self._log.append(entry)
        return entry

    def dump(self, path: Path) -> None:
        """Write the request log and the full agent conversations to ``path`` (debugging aid)."""
        with self._lock:
            payload = {"requests": [{"seq": r.seq, "at": r.at, "method": r.method, "path": r.path, "query": r.query,
                                     "host": r.host, "authorized": r.authorized, "kind": r.kind, "note": r.note,
                                     "headers": r.headers, "body": r.body} for r in self._log],
                       "agent_requests": list(self._agent_bodies)}
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str))

    def _dump_debug(self, name: str, payload: Any) -> None:
        if self.debug_dir is None:
            return
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        (self.debug_dir / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Fake OpenRouter")

        @app.post("/api/v1/chat/completions")
        async def chat(request: Request):
            body = await request.json()
            kind = classify_chat(body)
            if kind == "agent":
                return self._agent(request, body)
            if kind == "judge":
                return self._judge(request, body)
            if kind in ("web_search", "web_plugin"):
                self._record(request, kind, body)
                message = {
                    "role": "assistant",
                    "content": ("- Sunlight is scattered by the gas molecules of the air (Rayleigh scattering).\n"
                                "- Scattering grows with 1/wavelength^4, so blue light scatters about 5x more "
                                f"than red.\nSources: {FAKE_SOURCE_URL}"),
                    "annotations": [{"type": "url_citation", "url_citation": {
                        "url": FAKE_SOURCE_URL, "title": "Rayleigh scattering (fake source)",
                        "content": "Why the sky is blue.", "start_index": 0, "end_index": 40}}],
                }
                return completion_json(body, message, "stop")
            self._record(request, kind, body)  # web_fetch
            page = ("Rayleigh scattering. " + "The sky looks blue because short wavelengths of sunlight are "
                    "scattered much more strongly by air molecules than long wavelengths. " * 4).strip()
            return completion_json(body, {"role": "assistant", "content": page}, "stop")

        @app.post("/api/v1/audio/speech")
        async def speech(request: Request):
            body = await request.json()
            self._record(request, "speech", body, note=f"input={len(str(body.get('input', '')))} chars")
            await asyncio.sleep(self.config.speech_latency)
            return Response(content=self.media.narration_mp3(), media_type="audio/mpeg")

        @app.post("/api/v1/videos")
        async def submit_video(request: Request):
            body = await request.json()
            job_id = f"gen-vid-{next(self._video_seq)}-" + "".join(
                secrets.choice(string.ascii_letters + string.digits) for _ in range(20))
            duration = max(1, min(int(body.get("duration") or 4), 30))
            with self._lock:
                self._videos[job_id] = {"duration": duration, "polls": 0, "prompt": body.get("prompt"),
                                        "status": "pending"}
            self._record(request, "video_submit", body, note=f"id={job_id} duration={duration}")
            return {"id": job_id, "polling_url": f"{self.base_url}/videos/{job_id}", "status": "pending"}

        @app.get("/api/v1/videos/{job_id}")
        async def poll_video(job_id: str, request: Request):
            with self._lock:
                job = self._videos.get(job_id)
                if job is not None:
                    job["polls"] += 1
                    done = job["polls"] > 1 and not self.config.hold_videos
                    job["status"] = "completed" if done else "in_progress"
                    polls = job["polls"]
            if job is None:
                self._record(request, "video_poll", None, note=f"unknown id {job_id}")
                return JSONResponse({"error": {"code": 404, "message": "video job not found"}}, status_code=404)
            self._record(request, "video_poll", None, note=f"id={job_id} -> {job['status']}")
            if job["status"] != "completed":
                return {"id": job_id, "status": "in_progress", "progress": min(10 * polls, 90)}
            return {"id": job_id, "status": "completed",
                    "unsigned_urls": [f"/api/v1/videos/{job_id}/content?index=0"], "usage": {"cost": 0.1}}

        @app.get("/api/v1/videos/{job_id}/content")
        async def video_content(job_id: str, request: Request):
            with self._lock:
                job = self._videos.get(job_id)
            self._record(request, "video_content", None, note=f"id={job_id}")
            if job is None or job["status"] != "completed":
                return JSONResponse({"error": {"code": 404, "message": "no content"}}, status_code=404)
            data = await asyncio.to_thread(self.media.clip_mp4, job["duration"])
            return Response(content=data, media_type="video/mp4")

        @app.post("/api/v1/images")
        async def images(request: Request):
            body = await request.json()
            self._record(request, "images", body)
            await asyncio.sleep(self.config.image_latency)
            return {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(self.media.photo_png()).decode(),
                                                           "media_type": "image/png"}], "usage": {"cost": 0.01}}

        @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
        async def unexpected(path: str, request: Request):
            raw = await request.body()
            try:
                body: Any = json.loads(raw) if raw else None
            except ValueError:
                body = raw[:500].decode(errors="replace")
            self._record(request, "unexpected", body)
            return JSONResponse({"error": {"code": 404, "message": f"fake OpenRouter has no route /{path}"}},
                                status_code=404)

        return app

    def _agent(self, request: Request, body: dict[str, Any]):
        turn = self.agent.next_turn(body.get("messages") or [])
        summary = turn.step + ": " + (", ".join(c.name.removeprefix(TOOL_PREFIX) for c in turn.tool_calls)
                                      or "text answer")
        self._record(request, "agent", body, note=f"stream={bool(body.get('stream'))} -> {summary}")
        with self._lock:
            self._agent_bodies.append(body)
            first = len(self._agent_bodies) == 1
        if first:
            self._dump_debug("first_agent_request.json", body)
        if body.get("stream"):
            events = sse_events(body, turn, self.config.stream_reasoning)

            async def stream():
                for event in events:
                    yield event
                    await asyncio.sleep(0.005)

            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return completion_json(body, agent_message(turn), turn.finish_reason)

    def _judge(self, request: Request, body: dict[str, Any]):
        parts = media_part_types(body)
        with self._lock:
            reject = "video_url" in parts and self.config.reject_first_video_take and not self._rejected_once
            if reject:
                self._rejected_once = True
            verdict = ({"accept": False, "score": 3, "issues": ["the horizon flickers between frames"],
                        "prompt_advice": REJECT_ADVICE} if reject else
                       {"accept": True, "score": 8, "issues": [], "prompt_advice": ""})
            self._judged.append({"parts": sorted(parts), "verdict": verdict})
        self._record(request, "judge", body, note=f"parts={sorted(parts)} accept={verdict['accept']}")
        return completion_json(body, {"role": "assistant", "content": json.dumps(verdict)}, "stop")


# ----------------------------------------------------------------------------
# trap proxy: catches proxy-aware clients that try to leave the machine
# ----------------------------------------------------------------------------
class TrapProxy:
    """A forward proxy that records every request it receives and refuses all of them."""

    def __init__(self) -> None:
        self.port = 0
        self._lock = threading.Lock()
        self._hits: list[str] = []
        self._server: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def hits(self) -> list[str]:
        with self._lock:
            return list(self._hits)

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()

    def start(self) -> None:
        trap = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(5)
                try:
                    line = self.rfile.readline(8192).decode("latin-1").strip()
                except OSError:
                    line = "<unreadable request>"
                with trap._lock:
                    trap._hits.append(line or "<empty request>")
                try:
                    self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass

        socketserver.ThreadingTCPServer.allow_reuse_address = True
        self._server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="trap-proxy", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

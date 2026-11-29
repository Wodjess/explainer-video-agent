"""Shared fixtures for the HTTP-client tests (OpenRouterClient, GLM judges, web page reader).

Nothing in this folder may touch the network or the live pipeline:

* ``no_real_network`` (autouse) makes any real DNS lookup or socket connect fail the test, so an
  unmocked request can never reach OpenRouter, the local API or Redis;
* OpenRouter traffic goes to ``Router``, a scripted ``httpx.MockTransport`` handler;
* ``app.openrouter.asyncio`` is replaced by ``VirtualClock`` so retries and polling never really
  sleep (and poll deadlines are deterministic);
* temporary files (the judge's frame folder) are created under ``tmp_path`` and ``env.env`` is
  never read (``Settings`` is built from code defaults plus explicit test values).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import tempfile
import types
from pathlib import Path
from typing import Any, Callable, Union

import httpx
import pytest

import app.openrouter as openrouter_module
import app.webpage as webpage_module
from app.config import Settings
from app.openrouter import OpenRouterClient

REAL_ASYNC_CLIENT = httpx.AsyncClient
REAL_SLEEP = asyncio.sleep
OPENROUTER_ORIGIN = "https://openrouter.ai"

Responder = Union[Callable[[httpx.Request], httpx.Response], BaseException]


# --------------------------------------------------------------------------- isolation
@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """Fail loudly if anything tries a real DNS lookup or TCP connection."""

    def refuse(*args: Any, **kwargs: Any):
        raise AssertionError(f"real network access attempted in a client test: {args[:3]!r}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "gethostbyname", refuse)
    monkeypatch.setattr(socket, "gethostbyname_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture(autouse=True)
def isolated_files(monkeypatch, tmp_path):
    """Keep temp files under tmp_path and make an accidental get_settings() read a missing env file."""
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.setenv("VIDEO_AGENT_ENV_FILE", str(tmp_path / "missing-env.env"))


@pytest.fixture
def settings(monkeypatch, tmp_path) -> Settings:
    """Code defaults (environment overrides removed) with a fake key and a throwaway data dir."""
    fields = {name.lower() for name in Settings.model_fields}
    for key in list(os.environ):
        if key.lower() in fields:
            monkeypatch.delenv(key)
    return Settings(openrouter_api_key="test-key", data_dir=tmp_path / "data")


# --------------------------------------------------------------------------- virtual time
class VirtualClock:
    """Replaces the ``asyncio`` module inside app.openrouter.

    ``sleep`` returns at once but records the delay and advances a virtual clock, which is what
    ``get_running_loop().time()`` reports, so poll deadlines are exact. Everything else is the
    real asyncio.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    async def sleep(self, delay: float, result: Any = None) -> Any:
        self.sleeps.append(delay)
        self.now += delay
        await REAL_SLEEP(0)
        return result

    def get_running_loop(self) -> Any:
        return types.SimpleNamespace(time=lambda: self.now)

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)


@pytest.fixture
def clock(monkeypatch) -> VirtualClock:
    fake = VirtualClock()
    monkeypatch.setattr(openrouter_module, "asyncio", fake)
    return fake


# --------------------------------------------------------------------------- scripted HTTP
def _route_key(url: httpx.URL) -> str:
    return f"{url.scheme}://{url.netloc.decode('ascii')}{url.path}"


def _full_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else OPENROUTER_ORIGIN + url


class Router:
    """``httpx.MockTransport`` handler with scripted replies.

    ``on(method, url, *responders)`` queues replies for a route. ``url`` is a path on the
    OpenRouter host (``/api/v1/videos``) or a full URL; the query string is ignored when
    matching. Responders are used in order and the last one keeps answering. A responder is a
    function ``request -> httpx.Response`` or an exception instance to raise (transport errors).
    Unscripted requests fail the test.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.clients: list[httpx.AsyncClient] = []  # extra clients the code under test created
        self._routes: dict[tuple[str, str], list[Responder]] = {}

    def on(self, method: str, url: str, *responders: Responder) -> "Router":
        assert responders, "give at least one responder"
        self._routes.setdefault((method.upper(), _full_url(url)), []).extend(responders)
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self._routes.get((request.method, _route_key(request.url)))
        if not queue:
            raise AssertionError(f"unexpected request: {request.method} {request.url}")
        responder = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(responder, BaseException):
            raise responder
        return responder(request)

    # -- inspection
    def sent(self, method: str, url: str) -> list[httpx.Request]:
        key = (method.upper(), _full_url(url))
        return [r for r in self.requests if (r.method, _route_key(r.url)) == key]

    def bodies(self, method: str, url: str) -> list[Any]:
        return [json.loads(r.content) for r in self.sent(method, url)]

    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]

    # -- reply builders
    @staticmethod
    def json_reply(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> Responder:
        def responder(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json=body, headers=headers)

        return responder

    @staticmethod
    def bytes_reply(content: Any = b"", status: int = 200, content_type: str | None = "application/octet-stream",
                    headers: dict[str, str] | None = None) -> Responder:
        """``content`` may be bytes or a zero-argument factory of an async iterator (streamed body)."""

        def responder(request: httpx.Request) -> httpx.Response:
            all_headers = dict(headers or {})
            if content_type is not None:
                all_headers["content-type"] = content_type
            body = content() if callable(content) else content
            return httpx.Response(status, content=body, headers=all_headers)

        return responder

    @staticmethod
    def chat_reply(content: Any, annotations: list[Any] | None = None, **extra: Any) -> Responder:
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if annotations is not None:
            message["annotations"] = annotations
        return Router.json_reply({"id": "gen-test", "choices": [{"index": 0, "message": message,
                                                                 "finish_reason": "stop"}], **extra})


def _client_factory(router: Router) -> Callable[..., httpx.AsyncClient]:
    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(router)
        client = REAL_ASYNC_CLIENT(*args, **kwargs)
        router.clients.append(client)
        return client

    return factory


@pytest.fixture
def router() -> Router:
    return Router()


@pytest.fixture
async def orc(settings, router, clock, monkeypatch):
    """OpenRouterClient whose traffic all goes to ``router`` (and whose sleeps go to ``clock``)."""
    client = OpenRouterClient(settings)
    original = client._http
    client._http = REAL_ASYNC_CLIENT(
        transport=httpx.MockTransport(router),
        base_url=original.base_url,
        headers=original.headers,
        timeout=original.timeout,
        follow_redirects=original.follow_redirects,
    )
    await original.aclose()
    # download() opens a separate client for non-OpenRouter hosts: route it to the same mock.
    monkeypatch.setattr(openrouter_module.httpx, "AsyncClient", _client_factory(router))
    yield client
    await client.aclose()


# --------------------------------------------------------------------------- web page reader
class FakeDNS:
    """Stands in for socket.getaddrinfo: IP literals resolve to themselves, names via ``add``."""

    def __init__(self) -> None:
        self.records: dict[str, list[str]] = {}
        self.lookups: list[tuple[str, int]] = []

    def add(self, host: str, *ips: str) -> "FakeDNS":
        self.records[host] = list(ips)
        return self

    def getaddrinfo(self, host: str, port: int, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0):
        self.lookups.append((host, port))
        try:
            ips = [str(ipaddress.ip_address(host))]
        except ValueError:
            if host not in self.records:
                raise socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided, or not known") from None
            ips = self.records[host]
        infos = []
        for ip in ips:
            if ":" in ip:
                infos.append((socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port, 0, 0)))
            else:
                infos.append((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port)))
        return infos

    @property
    def hosts(self) -> list[str]:
        return [host for host, _ in self.lookups]


@pytest.fixture
def dns(monkeypatch) -> FakeDNS:
    zone = FakeDNS()
    monkeypatch.setattr(webpage_module.socket, "getaddrinfo", zone.getaddrinfo)
    return zone


@pytest.fixture
def site(monkeypatch) -> Router:
    """Router behind the web page reader's own httpx client."""
    web = Router()
    monkeypatch.setattr(webpage_module.httpx, "AsyncClient", _client_factory(web))
    return web


class FakeFetcher:
    """The only part of OpenRouterClient that read_web_page uses: ``web_fetch``."""

    def __init__(self, text: str = "Text fetched through OpenRouter web_fetch.", error: Exception | None = None):
        self.text = text
        self.error = error
        self.calls: list[str] = []

    async def web_fetch(self, url: str) -> str:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return self.text


@pytest.fixture
def fetcher() -> type[FakeFetcher]:
    return FakeFetcher


# --------------------------------------------------------------------------- media
class Media:
    """Tiny real media files made with ffmpeg (all under tmp_path)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _ffmpeg(self, *args: str) -> None:
        subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, capture_output=True)

    def mp3(self, name: str, seconds: float, freq: int = 440) -> Path:
        out = self.root / name
        self._ffmpeg("-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}", "-ac", "1", "-ar", "22050",
                     "-c:a", "libmp3lame", "-b:a", "32k", str(out))
        return out

    def mp4(self, name: str, seconds: float = 2.0, size: str = "160x90") -> Path:
        out = self.root / name
        self._ffmpeg("-f", "lavfi", "-i", f"testsrc2=size={size}:rate=10:duration={seconds}", "-pix_fmt", "yuv420p",
                     "-c:v", "libx264", "-preset", "ultrafast", str(out))
        return out


@pytest.fixture
def media(tmp_path) -> Media:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe are not installed")
    return Media(tmp_path / "media")

"""OpenRouterClient core: configuration, chat bodies, response parsing, retry policy and downloads."""

from __future__ import annotations

import base64
import socket

import httpx
import pytest

from app.config import Settings
from app.openrouter import OpenRouterClient, OpenRouterError, _error_text

CHAT = "/api/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "Is the sky blue?"}]
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


# ----------------------------------------------------------------------------- isolation
def test_network_guard_is_active():
    # Both calls are harmless even without the guard (TypeError / gaierror, no traffic); with it they must trip.
    with pytest.raises(AssertionError, match="real network access attempted"):
        socket.socket.connect(None, ("192.0.2.1", 9))
    with pytest.raises(AssertionError, match="real network access attempted"):
        socket.getaddrinfo(None, None)


# ----------------------------------------------------------------------------- configuration
async def test_settings_defaults_used_by_the_clients(settings):
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_app_title == "Video Agent"
    assert settings.http_timeout_seconds == 180.0
    assert settings.video_model == "alibaba/wan-3.0"
    assert settings.tts_model == "fish-audio/s2.1-pro"
    assert settings.image_model == "openai/gpt-image-2.5-sunburst"
    assert settings.search_model == settings.judge_model == "z-ai/glm-5.3-flash"
    assert settings.judge_reasoning_effort == "high"
    assert settings.web_page_max_bytes == 5_000_000


async def test_api_key_is_kept_secret_in_settings_repr(settings):
    assert settings.openrouter_api_key.get_secret_value() == "test-key"
    assert "test-key" not in repr(settings)
    assert "test-key" not in str(settings.model_dump())


async def test_missing_api_key_is_refused(settings, tmp_path):
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY is not configured"):
        OpenRouterClient(Settings(openrouter_api_key="", data_dir=tmp_path))


async def test_http_client_is_configured_for_openrouter(settings):
    client = OpenRouterClient(settings)
    try:
        http = client._http
        assert str(http.base_url) == "https://openrouter.ai/api/v1/"
        assert http.headers["Authorization"] == "Bearer test-key"
        assert http.headers["X-Title"] == "Video Agent"
        assert http.headers["HTTP-Referer"] == "http://localhost"
        assert http.follow_redirects is True
        assert http.timeout.read == 180.0
        assert http.timeout.connect == 30.0
    finally:
        await client.aclose()


async def test_custom_title_and_base_url_with_trailing_slashes(settings, tmp_path):
    client = OpenRouterClient(Settings(openrouter_api_key="other-key", openrouter_app_title="Docs Bot",
                                       openrouter_base_url="https://gateway.test/api/v1//", data_dir=tmp_path))
    try:
        assert str(client._http.base_url) == "https://gateway.test/api/v1/"
        assert client._http.headers["Authorization"] == "Bearer other-key"
        assert client._http.headers["X-Title"] == "Docs Bot"
    finally:
        await client.aclose()


async def test_requests_carry_auth_and_title_headers(orc, router):
    router.on("POST", CHAT, router.chat_reply("yes"))
    await orc.chat(model="z-ai/glm-5.3-flash", messages=MESSAGES)
    (request,) = router.requests
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["x-title"] == "Video Agent"
    assert request.headers["content-type"] == "application/json"


# ----------------------------------------------------------------------------- chat body
async def test_chat_body_with_every_option(orc, router):
    router.on("POST", CHAT, router.chat_reply("yes"))
    tools = [{"type": "openrouter:web_search", "parameters": {"engine": "exa", "max_results": 3}}]
    plugins = [{"id": "web", "engine": "exa"}]
    data = await orc.chat(model="z-ai/glm-5.3-flash", messages=MESSAGES, reasoning_effort="high",
                          response_schema=SCHEMA, plugins=plugins, tools=tools, max_tokens=512, temperature=0.0)
    assert router.bodies("POST", CHAT) == [{
        "model": "z-ai/glm-5.3-flash",
        "messages": MESSAGES,
        "reasoning": {"effort": "high", "exclude": True},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}},
        "plugins": plugins,
        "tools": tools,
        "max_tokens": 512,
        "temperature": 0.0,
    }]
    assert data["choices"][0]["message"]["content"] == "yes"


async def test_chat_body_without_options_is_minimal(orc, router):
    router.on("POST", CHAT, router.chat_reply("yes"))
    await orc.chat(model="m", messages=MESSAGES, reasoning_effort=None, plugins=[], tools=[], max_tokens=0)
    assert router.bodies("POST", CHAT) == [{"model": "m", "messages": MESSAGES}]


async def test_chat_error_payload_in_a_200_response_raises(orc, router):
    payload = {"error": {"message": "Provider returned error", "code": 502,
                         "metadata": {"raw": "upstream overloaded"}}}
    router.on("POST", CHAT, router.json_reply(payload))
    with pytest.raises(OpenRouterError, match=r"chat error: Provider returned error \(upstream overloaded\)") as info:
        await orc.chat(model="m", messages=MESSAGES)
    assert info.value.body == payload


# ----------------------------------------------------------------------------- message_text / chat_json
def _completion(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def test_message_text_plain_string():
    assert OpenRouterClient.message_text(_completion("Plain answer.")) == "Plain answer."


def test_message_text_joins_content_parts():
    parts = [{"type": "text", "text": "Hello, "}, "not-a-part", {"type": "image_url", "image_url": {"url": "x"}},
             {"type": "text", "text": "world"}]
    assert OpenRouterClient.message_text(_completion(parts)) == "Hello, world"


def test_message_text_missing_content_is_empty():
    assert OpenRouterClient.message_text(_completion(None)) == ""
    assert OpenRouterClient.message_text({"choices": [{"finish_reason": "length"}]}) == ""


def test_message_text_without_choices_raises_with_the_error():
    with pytest.raises(OpenRouterError, match="chat returned no choices: rate limited"):
        OpenRouterClient.message_text({"choices": [], "error": {"message": "rate limited"}})


@pytest.mark.parametrize("content", [
    '```json\n{"accept": true, "score": 8}\n```',
    '```\n{"accept": true, "score": 8}\n```',
    'Sure! Here is my verdict:\n{"accept": true, "score": 8}\nHope this helps.',
    '   {"accept": true, "score": 8}   ',
], ids=["fenced-json", "fenced-bare", "noisy", "padded"])
async def test_chat_json_extracts_the_object(orc, router, content):
    router.on("POST", CHAT, router.chat_reply(content))
    assert await orc.chat_json(model="m", messages=MESSAGES) == {"accept": True, "score": 8}


async def test_chat_json_keeps_nested_braces_and_passes_options(orc, router):
    router.on("POST", CHAT, router.chat_reply('```json\n{"issues": ["a {b} c"], "meta": {"n": 1}}\n```'))
    assert await orc.chat_json(model="m", messages=MESSAGES, response_schema=SCHEMA, reasoning_effort="low") == {
        "issues": ["a {b} c"], "meta": {"n": 1}}
    body = router.bodies("POST", CHAT)[0]
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["reasoning"] == {"effort": "low", "exclude": True}


@pytest.mark.parametrize("content", ["I cannot evaluate this clip.", "```\nno json here\n```", ""])
async def test_chat_json_without_json_raises(orc, router, content):
    router.on("POST", CHAT, router.chat_reply(content))
    with pytest.raises(OpenRouterError, match="expected JSON from judge-model"):
        await orc.chat_json(model="judge-model", messages=MESSAGES)


# ----------------------------------------------------------------------------- retry policy
@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
async def test_transient_statuses_are_retried(orc, router, clock, status):
    router.on("POST", CHAT, router.json_reply({"error": {"message": "busy"}}, status=status), router.chat_reply("ok"))
    data = await orc.chat(model="m", messages=MESSAGES)
    assert OpenRouterClient.message_text(data) == "ok"
    assert len(router.requests) == 2
    assert clock.sleeps == [2.0]


async def test_backoff_doubles_between_retries(orc, router, clock):
    busy = router.json_reply({"error": {"message": "busy"}}, status=503)
    router.on("POST", CHAT, busy, busy, router.chat_reply("ok"))
    await orc.chat(model="m", messages=MESSAGES)
    assert clock.sleeps == [2.0, 4.0]


async def test_gives_up_after_the_last_attempt(orc, router, clock):
    router.on("POST", CHAT, router.json_reply({"error": {"message": "Internal Server Error"}}, status=500))
    with pytest.raises(OpenRouterError, match=r"POST chat/completions -> HTTP 500: Internal Server Error") as info:
        await orc.chat(model="m", messages=MESSAGES)
    assert info.value.status == 500
    assert len(router.requests) == 3  # chat() allows 3 attempts
    assert clock.sleeps == [2.0, 4.0]  # no sleep after the final attempt


async def test_retry_after_is_honoured_then_backoff_continues(orc, router, clock):
    limited = router.json_reply({"error": {"message": "slow down"}}, status=429, headers={"Retry-After": "7"})
    plain = router.json_reply({"error": {"message": "slow down"}}, status=429)
    router.on("POST", CHAT, limited, plain, router.chat_reply("ok"))
    await orc.chat(model="m", messages=MESSAGES)
    assert clock.sleeps == [7.0, 14.0]


async def test_retry_after_is_capped_at_60_seconds(orc, router, clock):
    router.on("POST", CHAT, router.json_reply({}, status=429, headers={"Retry-After": "3600"}), router.chat_reply("ok"))
    await orc.chat(model="m", messages=MESSAGES)
    assert clock.sleeps == [60.0]


@pytest.mark.parametrize("retry_after", ["1", "0", "Wed, 21 Oct 2026 07:28:00 GMT", "1.5"])
async def test_short_or_non_integer_retry_after_keeps_the_backoff(orc, router, clock, retry_after):
    router.on("POST", CHAT, router.json_reply({}, status=429, headers={"Retry-After": retry_after}),
              router.chat_reply("ok"))
    await orc.chat(model="m", messages=MESSAGES)
    assert clock.sleeps == [2.0]


async def test_400_fails_at_once_with_message_and_raw_metadata(orc, router, clock):
    payload = {"error": {"message": "Provider returned error", "code": 400,
                         "metadata": {"raw": "messages[0].content[1]: unsupported part type video_url",
                                      "provider_name": "Z.AI"}}}
    router.on("POST", CHAT, router.json_reply(payload, status=400))
    with pytest.raises(OpenRouterError) as info:
        await orc.chat(model="m", messages=MESSAGES)
    assert str(info.value) == ("POST chat/completions -> HTTP 400: Provider returned error "
                               "(messages[0].content[1]: unsupported part type video_url)")
    assert info.value.status == 400
    assert info.value.body == payload
    assert len(router.requests) == 1
    assert clock.sleeps == []


@pytest.mark.parametrize("status", [401, 403, 404, 413, 422])
async def test_other_client_errors_are_not_retried(orc, router, clock, status):
    router.on("POST", CHAT, router.json_reply({"error": {"message": "nope"}}, status=status))
    with pytest.raises(OpenRouterError, match=f"HTTP {status}: nope"):
        await orc.chat(model="m", messages=MESSAGES)
    assert len(router.requests) == 1
    assert clock.sleeps == []


async def test_non_json_error_body_is_quoted_as_text(orc, router):
    router.on("POST", CHAT, router.bytes_reply(b"<html>Bad Request</html>", status=400, content_type="text/html"))
    with pytest.raises(OpenRouterError, match=r"HTTP 400: <html>Bad Request</html>") as info:
        await orc.chat(model="m", messages=MESSAGES)
    assert info.value.body == "<html>Bad Request</html>"


async def test_402_is_not_retried_unless_the_caller_opts_in(orc, router, clock):
    router.on("POST", CHAT, router.json_reply({"error": {"message": "budget"}}, status=402,
                                              headers={"Retry-After": "5"}))
    with pytest.raises(OpenRouterError, match="HTTP 402"):
        await orc.chat(model="m", messages=MESSAGES)
    assert len(router.requests) == 1


async def test_402_with_retry_after_is_retried_when_allowed(orc, router, clock):
    router.on("POST", "/api/v1/videos",
              router.json_reply({"error": {"message": "in-flight budget full"}}, status=402,
                                headers={"Retry-After": "3"}),
              router.json_reply({"id": "job-1"}))
    resp = await orc._request("POST", "videos", json={}, retries=5, retry_statuses=(402, 408, 429))
    assert resp.json() == {"id": "job-1"}
    assert len(router.requests) == 2
    assert clock.sleeps == [3.0]


async def test_402_without_retry_after_fails_at_once(orc, router, clock):
    router.on("POST", "/api/v1/videos",
              router.json_reply({"error": {"message": "Insufficient credits"}}, status=402))
    with pytest.raises(OpenRouterError, match="HTTP 402: Insufficient credits") as info:
        await orc._request("POST", "videos", json={}, retries=5, retry_statuses=(402, 408, 429))
    assert info.value.status == 402
    assert len(router.requests) == 1
    assert clock.sleeps == []


async def test_transport_errors_are_retried(orc, router, clock):
    router.on("POST", CHAT, httpx.ConnectError("connection refused"), httpx.ReadTimeout("read timed out"),
              router.chat_reply("ok"))
    data = await orc.chat(model="m", messages=MESSAGES)
    assert OpenRouterClient.message_text(data) == "ok"
    assert len(router.requests) == 3
    assert clock.sleeps == [2.0, 4.0]


async def test_persistent_transport_error_becomes_openrouter_error(orc, router, clock):
    router.on("POST", CHAT, httpx.ConnectError("connection refused"))
    with pytest.raises(OpenRouterError, match="POST chat/completions failed: ConnectError: connection refused") as info:
        await orc.chat(model="m", messages=MESSAGES)
    assert info.value.status is None
    assert isinstance(info.value.__cause__, httpx.ConnectError)
    assert len(router.requests) == 3


async def test_transport_error_is_not_retried_when_disabled(orc, router, clock):
    router.on("POST", "/api/v1/videos", httpx.ReadTimeout("read timed out"))
    with pytest.raises(OpenRouterError, match="POST videos failed: ReadTimeout"):
        await orc._request("POST", "videos", json={}, retries=5, retry_transport=False)
    assert len(router.requests) == 1
    assert clock.sleeps == []


async def test_json_helper_rejects_a_non_json_success_body(orc, router):
    router.on("GET", "/api/v1/videos/job-1", router.bytes_reply(b"<html>maintenance</html>", content_type="text/html"))
    with pytest.raises(OpenRouterError, match="response is not JSON: <html>maintenance</html>"):
        await orc._json("GET", "videos/job-1")


# ----------------------------------------------------------------------------- error text
@pytest.mark.parametrize(("body", "expected"), [
    ({"error": {"message": "m", "metadata": {"raw": "r"}}}, "m (r)"),
    ({"error": {"message": "m", "metadata": {"raw": "x" * 1000}}}, "m (" + "x" * 300 + ")"),
    ({"error": {"message": "m", "metadata": {"provider_name": "p"}}}, "m"),
    ({"error": {"code": 500}}, '{"code": 500}'),
    ({"error": "plain error"}, "plain error"),
    ({"detail": "nope"}, '{"detail": "nope"}'),
    ("text body", "text body"),
    ("y" * 900, "y" * 500),
])
def test_error_text(body, expected):
    assert _error_text(body) == expected


# ----------------------------------------------------------------------------- download
async def test_download_data_url_needs_no_request(orc, router, tmp_path):
    payload = b"\x00\x01binary video"
    dest = tmp_path / "nested" / "dir" / "clip.mp4"
    url = "data:video/mp4;base64," + base64.b64encode(payload).decode()
    assert await orc.download(url, dest) == dest
    assert dest.read_bytes() == payload
    assert router.requests == []


async def test_download_from_openrouter_sends_the_bearer_token(orc, router, tmp_path):
    router.on("GET", "/api/v1/videos/job-1/content", router.bytes_reply(b"MP4", content_type="video/mp4"))
    dest = await orc.download("https://openrouter.ai/api/v1/videos/job-1/content?index=0", tmp_path / "a.mp4")
    assert dest.read_bytes() == b"MP4"
    (request,) = router.requests
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.url.params["index"] == "0"
    assert router.clients == []  # the shared OpenRouter client was used


async def test_download_from_another_host_never_gets_the_key(orc, router, tmp_path):
    async def chunks():
        for piece in (b"part-1|", b"part-2|", b"part-3"):
            yield piece

    router.on("GET", "https://cdn.example/clip.mp4", router.bytes_reply(chunks, content_type="video/mp4"))
    dest = await orc.download("https://cdn.example/clip.mp4?sig=abc", tmp_path / "b.mp4")
    assert dest.read_bytes() == b"part-1|part-2|part-3"
    (request,) = router.requests
    assert "authorization" not in request.headers
    assert "x-title" not in request.headers
    (external,) = router.clients
    assert external.follow_redirects is True
    assert external.timeout == orc._http.timeout
    assert external.is_closed


async def test_download_http_error_raises_with_status(orc, router, tmp_path):
    router.on("GET", "https://cdn.example/expired.mp4", router.bytes_reply(b"expired", status=403))
    dest = tmp_path / "c.mp4"
    with pytest.raises(OpenRouterError, match=r"download https://cdn.example/expired.mp4 -> HTTP 403") as info:
        await orc.download("https://cdn.example/expired.mp4", dest)
    assert info.value.status == 403
    assert not dest.exists()
    assert all(client.is_closed for client in router.clients)


async def test_download_does_not_send_the_key_to_a_lookalike_host(orc, router, tmp_path):
    router.on("GET", "https://openrouter.ai.evil.example/clip.mp4", router.bytes_reply(b"x", content_type="video/mp4"))
    await orc.download("https://openrouter.ai.evil.example/clip.mp4", tmp_path / "d.mp4")
    (request,) = router.requests
    assert request.url.host == "openrouter.ai.evil.example"
    assert "authorization" not in request.headers, "the OpenRouter API key was sent to a foreign host"

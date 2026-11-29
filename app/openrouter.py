"""Async OpenRouter client for everything the tools need.

* chat completions (GLM-5.3 Flash judge + Exa web search through the web plugin)
* text-to-speech (Fish Audio S2.1 Pro, voice cloned from the reference sample)
* video generation (Wan 3.0, asynchronous jobs that are polled)
* image generation (GPT Image 2.5 Sunburst)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import Settings, sanitize_no_proxy_env

log = logging.getLogger("video_agent.openrouter")

MAX_RETRY_DELAY_SECONDS = 60.0


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


def data_url(path: Path, mime: str | None = None) -> str:
    mime = mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


class OpenRouterClient:
    def __init__(self, settings: Settings) -> None:
        key = settings.openrouter_api_key.get_secret_value()
        if not key:
            raise OpenRouterError("OPENROUTER_API_KEY is not configured (env.env)")
        self.settings = settings
        sanitize_no_proxy_env()  # httpx reads proxy settings from the environment when the client is built
        self._http = httpx.AsyncClient(
            base_url=settings.openrouter_base_url.rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {key}",
                "X-Title": settings.openrouter_app_title,
                "HTTP-Referer": "http://localhost",
            },
            timeout=httpx.Timeout(settings.http_timeout_seconds, connect=30.0),
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------ core
    async def _request(self, method: str, path: str, *, retries: int = 3,
                       retry_statuses: tuple[int, ...] = (408, 429, 500, 502, 503, 504),
                       retry_transport: bool = True, **kwargs: Any) -> httpx.Response:
        delay = 2.0
        for attempt in range(1, retries + 1):
            try:
                resp = await self._http.request(method, path.lstrip("/"), **kwargs)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == retries or not retry_transport:
                    raise OpenRouterError(f"{method} {path} failed: {type(exc).__name__}: {exc}") from exc
                log.warning("%s %s transport error (%s), retrying", method, path, exc)
            else:
                if resp.status_code < 400:
                    return resp
                body: Any
                try:
                    body = resp.json()
                except ValueError:
                    body = resp.text[:2000]
                retry_after = resp.headers.get("retry-after", "")
                # 402 is only transient when OpenRouter says when to retry (in-flight budget full);
                # without Retry-After it means the account is out of credits.
                transient = resp.status_code in retry_statuses and (resp.status_code != 402 or retry_after)
                if not transient or attempt == retries:
                    raise OpenRouterError(f"{method} {path} -> HTTP {resp.status_code}: {_error_text(body)}",
                                          resp.status_code, body)
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
                delay = min(delay, MAX_RETRY_DELAY_SECONDS)
                log.warning("%s %s -> HTTP %s, retrying in %.0fs", method, path, resp.status_code, delay)
            await asyncio.sleep(delay)
            # Every wait is capped, including the ones after an honoured Retry-After.
            delay = min(delay * 2, MAX_RETRY_DELAY_SECONDS)
        raise AssertionError("unreachable")

    async def _json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        resp = await self._request(method, path, **kwargs)
        try:
            return resp.json()
        except ValueError as exc:
            raise OpenRouterError(f"{method} {path}: response is not JSON: {resp.text[:500]}") from exc

    def _is_openrouter_url(self, url: str) -> bool:
        """True only for the exact OpenRouter origin (scheme, host and port), never a look-alike host."""
        try:
            target, base = urlsplit(url), urlsplit(self.settings.openrouter_base_url)
            return (target.scheme == base.scheme and target.hostname is not None
                    and target.hostname == base.hostname and target.port == base.port)
        except ValueError:
            return False

    async def download(self, url: str, dest: Path) -> Path:
        """Download a result file. OpenRouter-hosted URLs need the bearer header; others must not get it.

        Every failure (HTTP status, timeout, connection error) is raised as OpenRouterError so
        callers can fall back to another URL instead of losing an already-billed result.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.startswith("data:"):
            try:
                dest.write_bytes(base64.b64decode(url.split(",", 1)[1]))
            except (IndexError, ValueError) as exc:
                raise OpenRouterError(f"malformed data URL: {exc}") from exc
            return dest
        own = self._is_openrouter_url(url)
        client = self._http if own else httpx.AsyncClient(timeout=self._http.timeout, follow_redirects=True)
        try:
            async with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    raise OpenRouterError(f"download {_safe_url(url)} -> HTTP {resp.status_code}", resp.status_code)
                with dest.open("wb") as fh:
                    async for chunk in resp.aiter_bytes():
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            dest.unlink(missing_ok=True)
            raise OpenRouterError(f"download {_safe_url(url)} failed: {type(exc).__name__}: {exc}") from exc
        except OpenRouterError:
            dest.unlink(missing_ok=True)
            raise
        finally:
            if client is not self._http:
                await client.aclose()
        return dest

    # ------------------------------------------------------------------ chat
    async def chat(self, *, model: str, messages: list[dict[str, Any]], reasoning_effort: str | None = None,
                   response_schema: dict[str, Any] | None = None, plugins: list[dict[str, Any]] | None = None,
                   tools: list[dict[str, Any]] | None = None, max_tokens: int | None = None,
                   temperature: float | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages}
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort, "exclude": True}
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "strict": True, "schema": response_schema},
            }
        if plugins:
            body["plugins"] = plugins
        if tools:
            body["tools"] = tools
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        data = await self._json("POST", "chat/completions", json=body, retries=3)
        if data.get("error"):
            raise OpenRouterError(f"chat error: {_error_text(data)}", body=data)
        return data

    @staticmethod
    def message_text(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise OpenRouterError(f"chat returned no choices: {_error_text(data)}", body=data)
        content = choices[0].get("message", {}).get("content")
        if isinstance(content, list):  # some providers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return content or ""

    async def chat_json(self, **kwargs: Any) -> dict[str, Any]:
        data = await self.chat(**kwargs)
        text = self.message_text(data).strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("{"):]
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise OpenRouterError(f"expected JSON from {kwargs.get('model')}, got: {text[:300]}")
        return json.loads(text[start:end + 1])

    # ------------------------------------------------------------ web search
    async def web_search(self, query: str, *, max_results: int = 5) -> dict[str, Any]:
        """Exa search through OpenRouter's ``openrouter:web_search`` server tool.

        Falls back to the (deprecated) ``web`` plugin with the Exa engine when the
        server tool is refused or did not search.
        """
        from .prompts import SEARCH_SYSTEM_PROMPT

        messages = [
            {"role": "system", "content": SEARCH_SYSTEM_PROMPT + " Always run a web search before answering."},
            {"role": "user", "content": query},
        ]
        model, effort = self.settings.search_model, "low"
        data: dict[str, Any] | None = None
        try:
            data = await self.chat(model=model, messages=messages, reasoning_effort=effort, tools=[{
                "type": "openrouter:web_search",
                "parameters": {"engine": "exa", "max_results": max_results},
            }])
        except OpenRouterError as exc:
            log.warning("web_search server tool failed (%s); using the Exa web plugin", exc)
        sources = _citations(data) if data else []
        if not sources:
            data = await self.chat(model=model, messages=messages, reasoning_effort=effort,
                                   plugins=[{"id": "web", "engine": "exa", "max_results": max_results}])
            sources = _citations(data)
        return {"query": query, "digest": self.message_text(data).strip(), "sources": sources[:max_results * 2]}

    async def web_fetch(self, url: str, *, max_words: int = 3000) -> str:
        """Fetch and extract a page through OpenRouter's ``openrouter:web_fetch`` server tool (Exa engine).

        Used when a direct fetch is blocked, needs JavaScript, or the URL is a PDF.
        """
        messages = [
            {"role": "system", "content": (
                "Fetch the given URL with the web fetch tool and return the page's main textual content as plain "
                f"text, as close to verbatim as possible, up to about {max_words} words. Keep headings, numbers and "
                "lists; drop navigation, ads and cookie banners. Do not summarise or add commentary. If the page "
                "cannot be fetched, reply exactly: FETCH_FAILED")},
            {"role": "user", "content": url},
        ]
        data = await self.chat(model=self.settings.search_model, messages=messages, reasoning_effort="low", tools=[{
            "type": "openrouter:web_fetch",
            "parameters": {"engine": "exa", "max_uses": 2, "max_content_tokens": 30000},
        }])
        text = self.message_text(data).strip()
        if text == "FETCH_FAILED":
            raise OpenRouterError(f"web_fetch could not retrieve {url}")
        return text

    # ------------------------------------------------------------------- TTS
    async def speech(self, text: str, out: Path, *, reference_audio: Path, reference_text: str) -> Path:
        """Fish Audio S2.1 Pro TTS, cloning the voice from one reference clip and its transcript.

        Long scripts are synthesised in sentence-aligned chunks with the same
        reference and joined, so the voice stays identical across chunks.
        """
        from .media import concat_audio

        chunks = _split_for_tts(text, 1200)
        if len(chunks) == 1:
            return await self._speech_chunk(chunks[0], out, reference_audio, reference_text)
        parts = []
        for i, chunk in enumerate(chunks):
            parts.append(await self._speech_chunk(chunk, out.with_name(f"{out.stem}.part{i}.mp3"),
                                                  reference_audio, reference_text))
        await concat_audio(parts, out)
        for part in parts:
            part.unlink(missing_ok=True)
        return out

    async def _speech_chunk(self, text: str, out: Path, reference_audio: Path, reference_text: str) -> Path:
        ext = reference_audio.suffix.lower().lstrip(".") or "mp3"
        mime = {"mp3": "audio/mpeg", "wav": "audio/wav"}.get(ext, mimetypes.guess_type(reference_audio.name)[0] or "audio/mpeg")
        body = {
            "model": self.settings.tts_model,
            "input": text,
            "response_format": "mp3",
            "input_references": [
                {"type": "input_audio", "input_audio": {"data": data_url(reference_audio, mime), "format": ext}},
                {"type": "text", "text": reference_text},
            ],
        }
        resp = await self._request("POST", "audio/speech", json=body, retries=3)
        ctype = resp.headers.get("content-type", "")
        out.parent.mkdir(parents=True, exist_ok=True)
        if ctype.startswith("application/json"):
            payload = resp.json()
            if not payload.get("url"):
                raise OpenRouterError(f"speech returned JSON without audio: {_error_text(payload)}", body=payload)
            return await self.download(payload["url"], out)
        if not resp.content:
            raise OpenRouterError("speech returned an empty body")
        out.write_bytes(resp.content)
        return out

    # ----------------------------------------------------------------- video
    async def generate_video(self, prompt: str, out: Path, *, duration: int, resolution: str, aspect_ratio: str,
                             seed: int | None = None, start_image_url: str | None = None,
                             on_progress: ProgressCallback | None = None,
                             poll_seconds: float = 10.0, timeout_seconds: float = 1500.0) -> dict[str, Any]:
        """Submit a Wan 3.0 job, poll it to completion and download the MP4."""
        body: dict[str, Any] = {
            "model": self.settings.video_model,
            "prompt": prompt,
            "duration": int(duration),
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "generate_audio": False,  # the narration is the soundtrack; clip audio is stripped anyway
        }
        if seed is not None:
            body["seed"] = seed
        if start_image_url:
            body["frame_images"] = [{"type": "image_url", "image_url": {"url": start_image_url},
                                     "frame_type": "first_frame"}]
        # A 5xx after submit may still create (and bill) a job, so only rate limits and a full
        # in-flight spending budget (402 + Retry-After) are retried.
        job = await self._json("POST", "videos", json=body, retries=5, retry_statuses=(402, 408, 429),
                               retry_transport=False)
        job_id = job.get("id")
        if not job_id:
            raise OpenRouterError(f"video submit returned no job id: {_error_text(job)}", body=job)
        log.info("video job %s submitted (%ss, %s)", job_id, duration, resolution)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        last_detail = None
        await asyncio.sleep(min(poll_seconds, 5.0))
        while True:
            job = await self._json("GET", f"videos/{job_id}", retries=5)
            status = job.get("status")
            if status == "completed":
                break
            if status in ("failed", "cancelled", "expired"):
                raise OpenRouterError(f"video job {job_id} {status}: {job.get('error') or job.get('status_detail')}",
                                      body=job)
            detail = job.get("status_detail") or status
            if job.get("progress") is not None:
                detail = f"{detail} {job['progress']}%"
            if on_progress and detail != last_detail:
                await on_progress(f"provider status: {detail}")
                last_detail = detail
            if loop.time() > deadline:
                raise OpenRouterError(f"video job {job_id} did not finish within {timeout_seconds:.0f}s")
            await asyncio.sleep(poll_seconds)

        candidates = list(job.get("urls") or [])
        candidates += [_absolute(u, self.settings.openrouter_base_url) for u in (job.get("unsigned_urls") or [])]
        if not candidates:
            candidates = [_absolute(f"/api/v1/videos/{job_id}/content?index=0", self.settings.openrouter_base_url)]
        last_error: Exception | None = None
        for url in candidates:
            for _ in range(3):
                try:
                    await self.download(url, out)
                    return {"job_id": job_id, "cost": (job.get("usage") or {}).get("cost")}
                except OpenRouterError as exc:  # 409 = provider not ready yet
                    last_error = exc
                    if exc.status != 409:
                        break
                    await asyncio.sleep(5)
        raise OpenRouterError(f"could not download video {job_id}: {last_error}")

    # ----------------------------------------------------------------- image
    async def generate_image(self, prompt: str, out: Path, *, aspect_ratio: str = "16:9",
                             quality: str = "high") -> dict[str, Any]:
        body = {
            "model": self.settings.image_model,
            "prompt": prompt,
            "n": 1,
            "aspect_ratio": aspect_ratio,
            "quality": quality,
            "output_format": "png",
            "response_format": "url",  # a hosted URL can also seed image-to-video; b64 is the fallback
        }
        data = await self._json("POST", "images", json=body, retries=3, retry_statuses=(408, 429, 502, 503))
        items = data.get("data") or []
        if not items:
            raise OpenRouterError(f"image generation returned no image: {_error_text(data)}", body=data)
        item = items[0]
        out.parent.mkdir(parents=True, exist_ok=True)
        if item.get("b64_json"):
            out.write_bytes(base64.b64decode(item["b64_json"]))
        elif item.get("url"):
            await self.download(item["url"], out)
        else:
            raise OpenRouterError("image generation returned neither url nor b64_json", body=data)
        return {"url": item.get("url"), "expires_at": data.get("expires_at"),
                "cost": (data.get("usage") or {}).get("cost")}


def _absolute(url: str, base_url: str) -> str:
    if url.startswith(("http://", "https://")):
        return url
    if url.startswith("//"):  # protocol-relative: keep its own host
        return "https:" + url
    origin = base_url.split("/api/")[0].rstrip("/")
    return origin + "/" + url.lstrip("/")


def _safe_url(url: str) -> str:
    """URL without query/fragment, so presigned tokens never reach logs or tool results."""
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    except ValueError:
        return "<unparseable url>"


def _citations(data: dict[str, Any] | None) -> list[dict[str, str]]:
    """Collect url_citation annotations (chat-completions shape and flat shape)."""
    if not data:
        return []
    seen: dict[str, dict[str, str]] = {}
    for choice in data.get("choices") or []:
        for ann in (choice.get("message") or {}).get("annotations") or []:
            if not isinstance(ann, dict) or ann.get("type") != "url_citation":
                continue
            cite = ann.get("url_citation") if isinstance(ann.get("url_citation"), dict) else ann
            url = cite.get("url")
            if url and url not in seen:
                seen[url] = {"title": (cite.get("title") or "").strip(), "url": url}
    return list(seen.values())


def _split_for_tts(text: str, limit: int) -> list[str]:
    import re

    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?…。！？])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > limit:  # pathological sentence: hard split on a space
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _error_text(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or json.dumps(err)[:500]
            meta = err.get("metadata")
            if isinstance(meta, dict) and meta.get("raw"):
                msg += f" ({str(meta['raw'])[:300]})"
            return msg
        if err:
            return str(err)[:500]
        return json.dumps(body)[:500]
    return str(body)[:500]


ProgressCallback = Callable[[str], Awaitable[None]]

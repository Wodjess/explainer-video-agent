"""MCP tool server that gives the harness agent its video-production tools.

The DeepSeek Harness runtime launches this module (``python -m app.mcp_server``)
over stdio for one job; ``VIDEO_JOB_ID`` tells it which job it serves. Every
tool updates the job's stage in Redis so ``/GetAStatus`` can show what is
being generated, stores its outputs under ``data/jobs/<id>/assets`` and
registers them in Redis so ``finalize_video`` can validate the timeline.

stdout belongs to the MCP protocol: log to stderr only.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from collections import OrderedDict
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from .config import Settings, env_file_path, get_settings, sanitize_no_proxy_env
from .judge import Verdict, judge_photo, judge_video, refine_prompt
from .media import TRANSITIONS, MediaError, MusicBed, PlanRejected, TimelineItem, compose, plan_timeline, probe
from .openrouter import OpenRouterClient, OpenRouterError, data_url
from .schemas import JobStage
from .store import JobStore, job_key
from .webpage import WebPage, WebPageError, read_web_page

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s mcp: %(message)s")
log = logging.getLogger("video_agent.mcp")
sanitize_no_proxy_env()  # the harness launches this process with "[::1]" in NO_PROXY when a proxy is set

INSTRUCTIONS = """Video production tools for one job. Generate narration audio, video segments and photos, then \
call finalize_video with the narration audio_id and an ordered timeline. finalize_video refuses to finish \
without narration audio and at least one video segment."""

server = MCPServer("video", instructions=INSTRUCTIONS)

PAGE_CACHE_SIZE = 16


class _Job:
    """Lazily created per-process resources for the job this server serves."""

    @cached_property
    def id(self) -> str:
        job_id = os.environ.get("VIDEO_JOB_ID", "").strip()
        if not job_id:
            raise ToolError("VIDEO_JOB_ID is not set; the tool server must be launched by the worker")
        return job_id

    @cached_property
    def settings(self) -> Settings:
        # The worker passes its resolved (non-secret) settings so both processes agree on
        # budgets, models and paths; the API key still comes from the env file.
        overrides = os.environ.get("VIDEO_AGENT_SETTINGS", "").strip()
        if overrides:
            return Settings(_env_file=env_file_path(), **json.loads(overrides))
        return get_settings()

    @cached_property
    def store(self) -> JobStore:
        return JobStore(self.settings.redis_url)

    @cached_property
    def client(self) -> OpenRouterClient:
        return OpenRouterClient(self.settings)

    @property
    def dir(self) -> Path:
        return self.settings.job_dir(self.id)

    @cached_property
    def page_cache(self) -> OrderedDict[str, WebPage]:
        """Pages already read in this job (LRU), so paging with offset does not re-download them."""
        return OrderedDict()

    def asset_path(self, kind: str, asset_id: str, ext: str) -> Path:
        path = self.dir / "assets" / kind / f"{asset_id}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


JOB = _Job()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _short(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# The agent may run several tools in parallel (e.g. three video segments at once). Each tool call
# registers its current activity under its own token so the job's stage always reflects something
# that is really running, and only falls back to TextNarrating when nothing is.
_ACTIVITY: ContextVar[str | None] = ContextVar("activity", default=None)


def _active_key() -> str:
    return f"{job_key(JOB.id)}:active"


async def _begin(stage: JobStage, detail: str, *, log_event: bool = True) -> None:
    if await JOB.store.is_cancelled(JOB.id):
        raise ToolError("The job was cancelled by the user. Stop working.")
    token = _ACTIVITY.get()
    if token is None:
        token = uuid.uuid4().hex
        _ACTIVITY.set(token)
    await JOB.store.redis.hset(_active_key(), token, json.dumps({"stage": stage.value, "detail": detail, "at": _now()}))
    if log_event:
        await JOB.store.set_stage(JOB.id, stage, detail)
    else:
        await JOB.store.update(JOB.id, stage=stage, stage_detail=detail)


async def _end() -> None:
    token = _ACTIVITY.get()
    _ACTIVITY.set(None)
    try:
        if token:
            await JOB.store.redis.hdel(_active_key(), token)
        remaining = [json.loads(v) for v in (await JOB.store.redis.hgetall(_active_key())).values()]
        if remaining:
            latest = max(remaining, key=lambda a: a["at"])
            await JOB.store.update(JOB.id, stage=JobStage(latest["stage"]), stage_detail=latest["detail"])
        else:
            await JOB.store.update(JOB.id, stage=JobStage.TEXT_NARRATING,
                                   stage_detail="Agent is reviewing results and planning the next step")
    except Exception as exc:  # status cosmetics must never fail a tool
        log.warning("could not reset stage: %s", exc)


async def _next_asset_id(kind: str, budget: int | None = None) -> str:
    """Reserve the next id; incrementing before checking keeps parallel calls within the budget."""
    n = await JOB.store.redis.hincrby(job_key(JOB.id), f"n_{kind}", 1)
    if budget is not None and n > budget:
        raise ToolError(f"The {kind} budget for this job ({budget}) is used up. Finalize with the existing assets "
                        "(use list_assets to see them)" + (" or use photos instead." if kind == "video" else "."))
    return f"{kind}_{n}"


async def _count_tool_call(tool: str) -> None:
    """Enforce the per-job cap on generating/research tool calls (loop protection)."""
    limit = JOB.settings.max_tool_calls_per_job
    n = await JOB.store.redis.hincrby(job_key(JOB.id), "tool_calls", 1)
    if n > limit:
        await JOB.store.add_event(JOB.id, f"Tool-call limit reached ({limit}); refused {tool}", None)
        raise ToolError(f"Tool-call limit for this job reached ({limit} calls). Do not generate or research anything "
                        "else: call finalize_video now with the assets that exist (see list_assets).")


async def _judge(kind: str, path: Path, prompt: str) -> Verdict:
    """Run the GLM judge within the job's judge-cycle budget.

    When the budget is spent the asset is accepted without review (so callers stop regenerating);
    when the judge call itself fails, the already-paid asset is kept as unjudged.
    """
    limit = JOB.settings.max_judge_cycles_per_job
    cycle = await JOB.store.redis.hincrby(job_key(JOB.id), "judge_cycles", 1)
    if cycle > limit:
        return Verdict(accept=True, score=0, method="skipped",
                       issues=[f"not reviewed: the job's judge budget ({limit} reviews) is used up"])
    try:
        if kind == "video":
            return await judge_video(JOB.client, JOB.settings, path, prompt)
        return await judge_photo(JOB.client, JOB.settings, path, prompt)
    except Exception as exc:
        log.warning("judge failed for %s: %s", path.name, exc)
        return Verdict(accept=True, score=0, issues=[f"not judged (judge error: {str(exc)[:150]})"], method="unjudged")


def _fail(action: str, exc: Exception) -> ToolError:
    log.warning("%s failed: %s", action, exc)
    known = isinstance(exc, (OpenRouterError, MediaError, WebPageError))
    return ToolError(f"{action} failed: {exc}" if known else f"{action} failed: {type(exc).__name__}: {exc}")


# ----------------------------------------------------------------------------
# web search
# ----------------------------------------------------------------------------
@server.tool()
async def web_search(
    query: Annotated[str, Field(description="A focused search query (any language).", min_length=2, max_length=400)],
    max_results: Annotated[int, Field(ge=1, le=10, description="How many web results to use.")] = 5,
) -> str:
    """Search the web with Exa and get a short factual digest plus source URLs.

    Use it before writing the narration whenever the request depends on facts, figures, dates or
    recent events.
    """
    await _count_tool_call("web_search")
    await _begin(JobStage.TEXT_NARRATING, f"Researching the web: {_short(query)}")
    try:
        result = await JOB.client.web_search(query, max_results=max_results)
    except ToolError:
        raise
    except Exception as exc:
        raise _fail("web_search", exc) from exc
    finally:
        await _end()
    await JOB.store.add_event(JOB.id, f"Web search returned {len(result['sources'])} source(s)", JobStage.TEXT_NARRATING)
    return json.dumps(result, ensure_ascii=False)


@server.tool()
async def open_web_page(
    url: Annotated[str, Field(description="Full http(s) URL of the page to read, e.g. a source from web_search.",
                              min_length=8, max_length=2048)],
    max_chars: Annotated[int, Field(ge=500, le=30000, description="How many characters of text to return.")] = 8000,
    offset: Annotated[int, Field(ge=0, description="Character offset to continue reading a long page "
                                                   "(use next_offset from the previous call).")] = 0,
) -> str:
    """Open a web page (or PDF) and read its main text content.

    Use it after web_search to read a source in full, or to read a URL the user gave. Returns the
    page title, the readable text (boilerplate such as menus and ads removed) and, for long pages,
    next_offset to read the following part.
    """
    await _count_tool_call("open_web_page")
    url = url.strip()
    cache = JOB.page_cache
    page = cache.get(url)
    from_cache = page is not None
    if from_cache:
        cache.move_to_end(url)
    else:
        await _begin(JobStage.TEXT_NARRATING, f"Reading web page: {_short(url, 120)}")
        try:
            page = await read_web_page(url, JOB.settings, client=JOB.client)
        except WebPageError as exc:
            raise ToolError(f"open_web_page failed: {exc}") from exc
        except ToolError:
            raise
        except Exception as exc:  # never hide the reason behind a generic tool error
            raise _fail("open_web_page", exc) from exc
        finally:
            await _end()
        cache[url] = page
        while len(cache) > PAGE_CACHE_SIZE:
            cache.popitem(last=False)
    chunk = page.text[offset:offset + max_chars]
    next_offset = offset + max_chars if offset + max_chars < len(page.text) else None
    via = "cache" if from_cache else page.source
    await JOB.store.add_event(JOB.id, f"Read web page ({len(page.text)} chars from {offset}, via {via}): "
                                      f"{_short(url, 120)}", JobStage.TEXT_NARRATING)
    return json.dumps({"url": url, "final_url": page.final_url, "title": page.title, "content_type": page.content_type,
                       "source": page.source, "total_chars": len(page.text), "offset": offset,
                       "next_offset": next_offset, "text": chunk}, ensure_ascii=False)


# ----------------------------------------------------------------------------
# narration audio
# ----------------------------------------------------------------------------
@server.tool()
async def generate_narration_audio(
    script: Annotated[str, Field(description="The complete narration text, exactly as it should be spoken.",
                                 min_length=20)],
) -> str:
    """Voice the narration with the project's reference voice (Fish Audio S2.1 Pro voice cloning).

    Returns the audio_id to pass to finalize_video and the exact duration in seconds, which is
    the length the visuals must cover. Call it again with a new script to replace the narration.
    """
    s = JOB.settings
    script = " ".join(script.split())
    if len(script) > s.max_narration_chars:
        raise ToolError(f"The script has {len(script)} characters; the limit is {s.max_narration_chars}. Shorten it.")
    if not s.voice_sample_path.is_file():
        raise ToolError(f"The reference voice sample is missing: {s.voice_sample_path}")
    await _count_tool_call("generate_narration_audio")
    asset_id = await _next_asset_id("audio")
    await _begin(JobStage.AUDIO_GENERATING, f"Voicing the narration ({len(script.split())} words)")
    try:
        out = JOB.asset_path("audio", asset_id, "mp3")
        await JOB.client.speech(script, out, reference_audio=s.voice_sample_path, reference_text=s.voice_sample_text)
        info = await probe(out)
        if not info.has_audio or info.duration < 1.0:
            raise ToolError("The speech model returned an empty or unreadable audio file. Try again.")
    except ToolError:
        raise
    except Exception as exc:
        raise _fail("generate_narration_audio", exc) from exc
    finally:
        await _end()
    meta = {"kind": "audio", "path": str(out), "duration_seconds": round(info.duration, 2),
            "description": _short(script, 200), "script": script, "accepted": True, "created_at": _now()}
    await JOB.store.put_asset(JOB.id, asset_id, meta)
    await JOB.store.add_event(JOB.id, f"Narration ready: {asset_id} ({info.duration:.1f}s)", JobStage.AUDIO_GENERATING)
    return json.dumps({"audio_id": asset_id, "duration_seconds": round(info.duration, 2),
                       "words": len(script.split())})


# ----------------------------------------------------------------------------
# video segments
# ----------------------------------------------------------------------------
@server.tool()
async def generate_video_segment(
    prompt: Annotated[str, Field(description="Concrete English description of the shot: subject, action, setting, "
                                             "camera movement, lighting, style.", min_length=10, max_length=2000)],
    duration_seconds: Annotated[int, Field(ge=2, le=30, description="Clip length in seconds (4-10 works best).")] = 6,
    start_from_photo_id: Annotated[str | None, Field(description="Optional photo_id to animate (image-to-video) for "
                                                                 "visual continuity.")] = None,
) -> str:
    """Generate one video clip with Wan 3.0. A GLM-5.3 Flash judge checks every take for artifacts
    (deformations, morphing, flicker, garbled text) and rejected takes are regenerated automatically
    with the judge's advice. Returns a segment_id for the finalize_video timeline.
    """
    s = JOB.settings
    await _count_tool_call("generate_video_segment")
    duration = min(duration_seconds, s.max_segment_seconds)
    start_image_url = None
    if start_from_photo_id:
        photo = await JOB.store.asset(JOB.id, start_from_photo_id)
        if not photo or photo.get("kind") != "photo":
            raise ToolError(f"Unknown photo_id {start_from_photo_id!r}. Use list_assets to see valid ids.")
        # Wan needs a downloadable image URL; the hosted URL from image generation lasts ~24 h.
        expires = photo.get("url_expires_at") or 0
        if photo.get("url") and (not expires or expires > datetime.now(UTC).timestamp() + 600):
            start_image_url = photo["url"]
        else:
            start_image_url = data_url(Path(photo["path"]))

    segment_id = await _next_asset_id("video", budget=s.max_video_segments)
    attempts: list[dict[str, Any]] = []
    current_prompt = prompt
    chosen: dict[str, Any] | None = None
    cost = 0.0
    try:
        for attempt in range(1, s.max_judge_attempts_per_asset + 1):
            await _begin(JobStage.VIDEO_GENERATING,
                         f"Generating {segment_id} ({duration}s, take {attempt}/{s.max_judge_attempts_per_asset}): "
                         f"{_short(prompt)}")
            out = JOB.asset_path("video", f"{segment_id}_take{attempt}", "mp4")

            async def progress(message: str, _attempt: int = attempt) -> None:
                await _begin(JobStage.VIDEO_GENERATING, f"Generating {segment_id} (take {_attempt}): {message}",
                             log_event=False)

            try:
                generated = await JOB.client.generate_video(
                    current_prompt, out, duration=duration, resolution=s.video_resolution,
                    aspect_ratio=s.video_aspect_ratio, seed=1000 + attempt * 7919,
                    start_image_url=start_image_url, on_progress=progress,
                )
            except OpenRouterError as exc:
                if not (start_image_url and exc.status == 400):
                    raise
                log.warning("image-to-video refused (%s); falling back to text-to-video", exc)
                start_image_url = None
                generated = await JOB.client.generate_video(
                    current_prompt, out, duration=duration, resolution=s.video_resolution,
                    aspect_ratio=s.video_aspect_ratio, seed=1000 + attempt * 7919, on_progress=progress,
                )
            cost += float(generated.get("cost") or 0)
            info = await probe(out)
            if not info.has_video or info.duration < 1.0:
                attempts.append({"take": attempt, "accepted": False, "issues": ["empty or unreadable video file"]})
                continue
            await _begin(JobStage.VIDEO_GENERATING, f"Checking {segment_id} take {attempt} for artifacts (GLM-5.3 Flash)")
            verdict = await _judge("video", out, prompt)
            take = {"take": attempt, "path": str(out), "duration_seconds": round(info.duration, 2),
                    "accepted": verdict.accept, "score": verdict.score, "issues": verdict.issues,
                    "judge_input": verdict.method}
            attempts.append(take)
            await JOB.store.add_event(
                JOB.id, f"Judge {'accepted' if verdict.accept else 'rejected'} {segment_id} take {attempt} "
                        f"(score {verdict.score}){': ' + '; '.join(verdict.issues) if verdict.issues else ''}",
                JobStage.VIDEO_GENERATING)
            if chosen is None or take["score"] > chosen["score"]:
                chosen = take
            if verdict.accept:
                break
            current_prompt = refine_prompt(prompt, verdict)
    except ToolError:
        raise
    except Exception as exc:  # a later take failing must not throw away an earlier (paid) good take
        if chosen is None:
            raise _fail("generate_video_segment", exc) from exc
        log.warning("later take failed (%s); keeping the best earlier take", exc)
    finally:
        await _end()

    if chosen is None:
        raise ToolError(f"No usable clip was produced for {segment_id} after {len(attempts)} take(s): "
                        f"{json.dumps(attempts)[:500]}. Simplify the prompt and try again.")
    meta = {"kind": "video", "path": chosen["path"], "duration_seconds": chosen["duration_seconds"],
            "prompt": prompt, "accepted": chosen["accepted"], "score": chosen["score"],
            "issues": chosen["issues"], "takes": len(attempts), "cost_usd": round(cost, 4), "created_at": _now()}
    await JOB.store.put_asset(JOB.id, segment_id, meta)
    result = {"segment_id": segment_id, "duration_seconds": chosen["duration_seconds"],
              "accepted_by_judge": chosen["accepted"], "score": chosen["score"], "issues": chosen["issues"],
              "takes": len(attempts)}
    if not chosen["accepted"]:
        result["note"] = ("Every take was rejected; this is the best one. Prefer replacing it (simpler prompt) or "
                          "covering this moment with a photo.")
    return json.dumps(result)


# ----------------------------------------------------------------------------
# photos
# ----------------------------------------------------------------------------
@server.tool()
async def generate_photo(
    prompt: Annotated[str, Field(description="Concrete English description of the image: subject, composition, "
                                             "lighting, style. Avoid text and logos.", min_length=10, max_length=2000)],
) -> str:
    """Generate one still image with GPT Image 2.5 Sunburst (16:9-friendly landscape). A GLM-5.3 Flash
    judge checks it and rejected images are regenerated automatically. In the final cut photos get a
    slow zoom/pan and animated transitions. Returns a photo_id for the finalize_video timeline.
    """
    s = JOB.settings
    await _count_tool_call("generate_photo")
    photo_id = await _next_asset_id("photo", budget=s.max_photos)
    attempts: list[dict[str, Any]] = []
    current_prompt = prompt
    chosen: dict[str, Any] | None = None
    cost = 0.0
    try:
        for attempt in range(1, s.max_judge_attempts_per_asset + 1):
            await _begin(JobStage.PHOTO_GENERATING,
                         f"Generating {photo_id} (take {attempt}/{s.max_judge_attempts_per_asset}): {_short(prompt)}")
            out = JOB.asset_path("photo", f"{photo_id}_take{attempt}", "png")
            generated = await JOB.client.generate_image(current_prompt, out, aspect_ratio="16:9",
                                                        quality=s.image_quality)
            cost += float(generated.get("cost") or 0)
            await _begin(JobStage.PHOTO_GENERATING, f"Checking {photo_id} take {attempt} (GLM-5.3 Flash)")
            verdict = await _judge("photo", out, prompt)
            take = {"take": attempt, "path": str(out), "accepted": verdict.accept, "score": verdict.score,
                    "issues": verdict.issues, "url": generated.get("url"),
                    "url_expires_at": generated.get("expires_at")}
            attempts.append(take)
            await JOB.store.add_event(
                JOB.id, f"Judge {'accepted' if verdict.accept else 'rejected'} {photo_id} take {attempt} "
                        f"(score {verdict.score}){': ' + '; '.join(verdict.issues) if verdict.issues else ''}",
                JobStage.PHOTO_GENERATING)
            if chosen is None or take["score"] > chosen["score"]:
                chosen = take
            if verdict.accept:
                break
            current_prompt = refine_prompt(prompt, verdict)
    except ToolError:
        raise
    except Exception as exc:
        if chosen is None:
            raise _fail("generate_photo", exc) from exc
        log.warning("later take failed (%s); keeping the best earlier take", exc)
    finally:
        await _end()

    if chosen is None:
        raise ToolError(f"No usable image was produced for {photo_id}. Simplify the prompt and try again.")
    meta = {"kind": "photo", "path": chosen["path"], "prompt": prompt, "accepted": chosen["accepted"],
            "score": chosen["score"], "issues": chosen["issues"], "takes": len(attempts), "cost_usd": round(cost, 4),
            "url": chosen.get("url"), "url_expires_at": chosen.get("url_expires_at"), "created_at": _now()}
    await JOB.store.put_asset(JOB.id, photo_id, meta)
    result = {"photo_id": photo_id, "accepted_by_judge": chosen["accepted"], "score": chosen["score"],
              "issues": chosen["issues"], "takes": len(attempts)}
    if not chosen["accepted"]:
        result["note"] = "Every take was rejected; this is the best one. Consider a simpler prompt."
    return json.dumps(result)


# ----------------------------------------------------------------------------
# inventory
# ----------------------------------------------------------------------------
@server.tool()
async def list_assets() -> str:
    """List every asset generated for this job (narrations, video segments, photos) with ids,
    durations and judge results."""
    assets = await JOB.store.assets(JOB.id)
    items = []
    for asset_id, meta in sorted(assets.items(), key=lambda kv: kv[1].get("created_at", "")):
        items.append({"id": asset_id, "kind": meta.get("kind"), "duration_seconds": meta.get("duration_seconds"),
                      "accepted_by_judge": meta.get("accepted"), "score": meta.get("score"),
                      "description": meta.get("prompt") or meta.get("description")})
    return json.dumps({"assets": items}, ensure_ascii=False)


# ----------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------
class TimelineEntry(BaseModel):
    asset_id: str = Field(description="A segment_id (video_N) or photo_id (photo_N).")
    duration_seconds: float | None = Field(default=None, gt=0, le=30,
                                           description="Photos only: preferred on-screen time. Omit to auto-fit.")
    transition: Literal[TRANSITIONS] | None = Field(default=None,  # type: ignore[valid-type]
                                                    description="Animated transition INTO this item.")


@server.tool()
async def finalize_video(
    audio_id: Annotated[str, Field(description="The narration audio_id from generate_narration_audio.")],
    timeline: Annotated[list[TimelineEntry], Field(min_length=1, description="Ordered clips and photos, in the order "
                                                                             "the narration talks about them.")],
) -> str:
    """Assemble the final MP4: the ordered clips and photos with animated transitions (photos get a
    slow zoom/pan), with the narration plus a quiet looped lo-fi music bed as the soundtrack.

    Duration sync: the visuals are fitted to the narration's exact length (photos absorb the
    difference; clips are trimmed, or slowed/held slightly), and the video and audio streams end
    together. If the material cannot cover the narration, it declines and says how much is missing.

    Refuses to finish when the narration audio is missing or when the timeline has no video
    segment: a finished video must contain both audio and video.
    """
    s = JOB.settings
    assets = await JOB.store.assets(JOB.id)
    music = None
    if s.background_music_enabled:
        if not s.background_music_path.is_file():
            raise ToolError(f"Background music file is missing on the server: {s.background_music_path.name}. "
                            "This is a server configuration problem; report it in your final answer.")
        music = MusicBed(s.background_music_path, s.background_music_volume)

    # --- the mandatory audio + video check ---------------------------------
    audio = assets.get(audio_id)
    if not audio or audio.get("kind") != "audio" or not Path(audio.get("path", "")).is_file():
        raise ToolError("Declined: the video has no narration audio. Call generate_narration_audio first and pass "
                        "its audio_id.")
    unknown = [e.asset_id for e in timeline if e.asset_id not in assets]
    if unknown:
        raise ToolError(f"Declined: unknown asset ids {unknown}. Use list_assets to see valid ids.")
    wrong = [e.asset_id for e in timeline if assets[e.asset_id].get("kind") not in ("video", "photo")]
    if wrong:
        raise ToolError(f"Declined: timeline items must be video segments or photos, not {wrong}.")
    if not any(assets[e.asset_id]["kind"] == "video" for e in timeline):
        raise ToolError("Declined: the timeline has no video segment. A finished video needs video footage, not only "
                        "photos. Generate at least one segment with generate_video_segment.")

    await _begin(JobStage.CREATE_A_FULL_VIDEO, f"Assembling {len(timeline)} items with transitions over the narration")
    try:
        narration = Path(audio["path"])
        narration_info = await probe(narration)
        if not narration_info.has_audio:
            raise ToolError("Declined: the narration file has no audio stream. Regenerate the narration.")
        items: list[TimelineItem] = []
        for entry in timeline:
            meta = assets[entry.asset_id]
            path = Path(meta["path"])
            if not path.is_file():
                raise ToolError(f"Declined: the file for {entry.asset_id} is missing; regenerate it.")
            if meta["kind"] == "video":
                info = await probe(path)
                if not info.has_video:
                    raise ToolError(f"Declined: {entry.asset_id} has no video stream; regenerate it.")
                items.append(TimelineItem("video", path, natural_duration=info.duration, transition=entry.transition))
            else:
                items.append(TimelineItem("photo", path, requested_duration=entry.duration_seconds,
                                          transition=entry.transition))
        narration_seconds = narration_info.audio_duration or narration_info.duration
        try:
            plan = plan_timeline(items, narration_seconds, s.transition_seconds,
                                 tail_seconds=s.narration_tail_seconds, fps=s.output_fps)
        except PlanRejected as exc:
            raise ToolError(f"Declined: {exc}") from exc

        output = JOB.dir / "final.mp4"
        result = await compose(plan, narration, JOB.dir / "render", output, s.output_width, s.output_height,
                               s.output_fps, music=music)
        music_loops = await music.loops_needed(plan.total_duration) if music else 0
    except ToolError:
        raise
    except Exception as exc:
        raise _fail("finalize_video", exc) from exc
    finally:
        await _end()

    sync = {
        "narration_seconds": round(narration_seconds, 3),
        "tail_seconds": s.narration_tail_seconds,
        "visual_seconds_before_sync": round(plan.visual_seconds_before_sync, 3),
        "visual_seconds_after_sync": round(plan.total_duration, 3),
        "video_stream_seconds": round(result.video_duration or result.duration, 3),
        "audio_stream_seconds": round(result.audio_duration or result.duration, 3),
    }
    await JOB.store.update(JOB.id, video_path=str(output), video_duration=round(result.duration, 2),
                           stage=JobStage.CREATE_A_FULL_VIDEO, stage_detail="Final video rendered")
    await JOB.store.add_event(
        JOB.id, f"Final video rendered ({result.duration:.1f}s; narration {narration_seconds:.1f}s, video and audio "
                f"streams {sync['video_stream_seconds']:.2f}s / {sync['audio_stream_seconds']:.2f}s)",
        JobStage.CREATE_A_FULL_VIDEO)
    layout = [{"asset_id": e.asset_id, "kind": it.kind, "seconds_on_screen": round(it.planned_duration, 2),
               "transition_in": it.transition if i else None}
              for i, (e, it) in enumerate(zip(timeline, plan.items, strict=True))]
    return json.dumps({
        "status": "complete", "duration_seconds": round(result.duration, 2),
        "resolution": f"{result.width}x{result.height}", "timeline": layout, "sync": sync,
        "background_music": ({"file": s.background_music_path.name, "volume": s.background_music_volume,
                              "loops": music_loops} if music else None),
        "notes": plan.notes,
    })


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()

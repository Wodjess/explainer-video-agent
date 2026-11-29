"""GLM-5.3 Flash quality judges for generated clips and photos."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .media import extract_frames
from .openrouter import OpenRouterClient, OpenRouterError, data_url
from .prompts import JUDGE_SCHEMA, photo_judge_prompt, video_judge_prompt

log = logging.getLogger("video_agent.judge")

MAX_INLINE_VIDEO_BYTES = 20 * 1024 * 1024


@dataclass(slots=True)
class Verdict:
    accept: bool
    score: int
    issues: list[str] = field(default_factory=list)
    prompt_advice: str = ""
    method: str = ""

    @classmethod
    def parse(cls, data: dict, method: str) -> "Verdict":
        score = int(data.get("score") or 0)
        accept = bool(data.get("accept")) and score >= 6
        issues = [str(i) for i in (data.get("issues") or [])][:8]
        return cls(accept=accept, score=score, issues=issues, prompt_advice=str(data.get("prompt_advice") or ""),
                   method=method)


async def judge_video(client: OpenRouterClient, settings: Settings, clip: Path, prompt: str) -> Verdict:
    """Send the clip itself to GLM-5.3 Flash; fall back to sampled frames if video input is refused."""
    if clip.stat().st_size <= MAX_INLINE_VIDEO_BYTES:
        try:
            data = await client.chat_json(
                model=settings.judge_model,
                reasoning_effort=settings.judge_reasoning_effort,
                response_schema=JUDGE_SCHEMA,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": video_judge_prompt(prompt, frames_only=False)},
                        {"type": "video_url", "video_url": {"url": data_url(clip, "video/mp4")}},
                    ],
                }],
            )
            return Verdict.parse(data, "video")
        except (OpenRouterError, ValueError) as exc:
            log.warning("video-input judge failed for %s (%s); falling back to frames", clip.name, exc)

    with tempfile.TemporaryDirectory(prefix="judge-") as tmp:
        frames = await extract_frames(clip, Path(tmp), count=6)
        content: list[dict] = [{"type": "text", "text": video_judge_prompt(prompt, frames_only=True)}]
        content += [{"type": "image_url", "image_url": {"url": data_url(f, "image/jpeg")}} for f in frames]
        data = await client.chat_json(
            model=settings.judge_model,
            reasoning_effort=settings.judge_reasoning_effort,
            response_schema=JUDGE_SCHEMA,
            messages=[{"role": "user", "content": content}],
        )
    return Verdict.parse(data, "frames")


async def judge_photo(client: OpenRouterClient, settings: Settings, image: Path, prompt: str) -> Verdict:
    data = await client.chat_json(
        model=settings.judge_model,
        reasoning_effort=settings.judge_reasoning_effort,
        response_schema=JUDGE_SCHEMA,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": photo_judge_prompt(prompt)},
                {"type": "image_url", "image_url": {"url": data_url(image)}},
            ],
        }],
    )
    return Verdict.parse(data, "image")


def refine_prompt(original: str, verdict: Verdict) -> str:
    """Fold the judge's feedback into the next attempt's prompt."""
    parts = [original.strip()]
    if verdict.prompt_advice:
        parts.append(verdict.prompt_advice.strip())
    if verdict.issues:
        parts.append("Avoid: " + "; ".join(verdict.issues) + ".")
    return " ".join(parts)

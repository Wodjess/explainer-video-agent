"""Application settings.

Values come from process environment variables first, then from the project's
``env.env`` file (override its location with ``VIDEO_AGENT_ENV_FILE``). The
OpenRouter key is only ever read from there; it is never written anywhere else.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / "env.env"


def env_file_path() -> Path:
    return Path(os.environ.get("VIDEO_AGENT_ENV_FILE") or DEFAULT_ENV_FILE)


def sanitize_no_proxy_env(environ: dict[str, str] | None = None) -> None:
    """Make NO_PROXY parseable by httpx.

    When a proxy is configured, the harness runtime starts the tool server with ``[::1]`` appended to
    NO_PROXY; httpx cannot parse bracketed IPv6 entries ("Invalid port: ':1]'") and every client would
    fail to start. Bracketed hosts become bare addresses and bracketed host:port entries become URL
    patterns, which httpx understands. Idempotent.
    """
    env = os.environ if environ is None else environ
    for name in ("NO_PROXY", "no_proxy"):
        value = env.get(name)
        if not value:
            continue
        entries: list[str] = []
        for entry in (part.strip() for part in value.split(",")):
            if entry.startswith("["):
                if entry.endswith("]"):
                    entry = entry[1:-1]
                elif "]:" in entry:
                    entry = f"all://{entry}"
            if entry and entry not in entries:
                entries.append(entry)
        env[name] = ",".join(entries)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", env_file_encoding="utf-8")

    # --- infrastructure ---------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    data_dir: Path = PROJECT_ROOT / "data"
    worker_concurrency: int = Field(default=2, ge=1, le=16)
    job_timeout_seconds: int = Field(default=3600, ge=60)

    # --- OpenRouter ---------------------------------------------------------
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_title: str = "Video Agent"
    http_timeout_seconds: float = 180.0

    # --- models -------------------------------------------------------------
    agent_provider: str = "openrouter"
    agent_model: str = "z-ai/glm-5.3-flash"
    agent_reasoning_effort: str = "max"
    judge_model: str = "z-ai/glm-5.3-flash"
    judge_reasoning_effort: str = "high"
    search_model: str = "z-ai/glm-5.3-flash"
    tts_model: str = "fish-audio/s2.1-pro"
    video_model: str = "alibaba/wan-3.0"
    image_model: str = "openai/gpt-image-2.5-sunburst"

    # --- media defaults -----------------------------------------------------
    voice_sample_path: Path = PROJECT_ROOT / "Sarah-2026-11-29-14-21-Hi!-That's-a-sample-of-the-voice-for-voice-gener.mp3"
    voice_sample_text: str = "Hi! That's a sample of the voice for voice generating pipeline. How are you?"
    video_resolution: str = "720p"  # Wan 3.0: 480p ($0.05/s), 720p ($0.10/s), 1080p ($0.20/s)
    video_aspect_ratio: str = "16:9"
    image_quality: str = "high"  # GPT Image 2.5: low | medium | high | xhigh | max
    output_width: int = 1280
    output_height: int = 720
    output_fps: int = 30
    transition_seconds: float = Field(default=0.6, ge=0.1, le=2.0)
    # The final cut is narration + this tail (so the last word is never clipped by the fade-out);
    # video and audio streams always end together.
    narration_tail_seconds: float = Field(default=0.6, ge=0.0, le=3.0)

    # --- background music ---------------------------------------------------
    background_music_enabled: bool = True
    background_music_path: Path = PROJECT_ROOT / "Cozy Study Beat.mp3"
    background_music_volume: float = Field(default=0.10, ge=0.0, le=1.0)  # 0.10 = 10% of the original level

    # --- web page reading ---------------------------------------------------
    web_page_max_bytes: int = Field(default=5_000_000, ge=10_000)
    web_page_timeout_seconds: float = Field(default=20.0, ge=1.0)

    # --- agent budget guards (protect the OpenRouter balance) ----------------
    max_video_segments: int = Field(default=6, ge=1)
    max_photos: int = Field(default=8, ge=0)
    # LLM-as-a-judge loop limits: generate -> judge -> regenerate cycles for ONE asset, and the total
    # number of judge evaluations in a job. Once the job budget is spent, new assets are accepted
    # without review instead of being regenerated, so the loop always terminates.
    max_judge_attempts_per_asset: int = Field(default=3, ge=1, le=6)
    max_judge_cycles_per_job: int = Field(default=20, ge=1)
    # Hard cap on generating/research tool calls per job (finalize_video and list_assets are exempt),
    # so an agent that keeps looping is forced to finalize.
    max_tool_calls_per_job: int = Field(default=40, ge=5)
    max_segment_seconds: int = Field(default=10, ge=2, le=30)
    max_narration_chars: int = Field(default=2500, ge=100)
    max_agent_nudges: int = Field(default=2, ge=0, le=5)

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def dsh_home(self) -> Path:
        return self.data_dir / "dsh_home"

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id


@lru_cache
def get_settings() -> Settings:
    return Settings(_env_file=env_file_path())

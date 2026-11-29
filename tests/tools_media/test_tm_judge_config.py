"""app/judge.py (Verdict, refine_prompt, the clip/photo judges with a stub chat client) and
app/config.py (defaults, bounds, env loading), plus the tool server's lazily built job resources.

No env.env is ever read: settings come from init arguments or temp env files only."""

from __future__ import annotations

import base64
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from app import judge as judge_mod
from app import mcp_server
from app.config import DEFAULT_ENV_FILE, Settings, env_file_path
from app.judge import Verdict, judge_photo, judge_video, refine_prompt
from app.openrouter import OpenRouterError
from app.prompts import JUDGE_SCHEMA

UNUSED_REDIS_URL = "redis://127.0.0.1:1/15"
GOOD = {"accept": True, "score": 8, "issues": [], "prompt_advice": ""}


@pytest.fixture
def clean_env(monkeypatch):
    """Drop any process environment variable that would override a Settings field."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------------------
# Verdict and refine_prompt
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("data,accept,score", [
    ({"accept": True, "score": 6}, True, 6),
    ({"accept": True, "score": 10}, True, 10),
    ({"accept": True, "score": 5}, False, 5),     # accepting needs a score of at least 6
    ({"accept": False, "score": 9}, False, 9),
    ({"accept": True, "score": None}, False, 0),
    ({"accept": True, "score": "7"}, True, 7),
    ({"accept": 1, "score": 7.9}, True, 7),
    ({}, False, 0),
])
def test_verdict_accepts_only_with_a_score_of_six_or_more(data, accept, score):
    verdict = Verdict.parse(data, "video")
    assert (verdict.accept, verdict.score, verdict.method) == (accept, score, "video")


def test_verdict_keeps_eight_issues_as_text_and_tolerates_missing_advice():
    verdict = Verdict.parse({"accept": False, "score": 2, "issues": [f"issue {i}" for i in range(9)] + [42],
                             "prompt_advice": None}, "frames")
    assert verdict.issues == [f"issue {i}" for i in range(8)]
    assert (verdict.prompt_advice, verdict.method) == ("", "frames")
    assert Verdict.parse({"issues": [3, 4.5]}, "image").issues == ["3", "4.5"]


def test_verdict_rejects_a_non_numeric_score():
    with pytest.raises(ValueError):
        Verdict.parse({"accept": True, "score": "high"}, "video")


@pytest.mark.parametrize("verdict,expected", [
    (Verdict(False, 3, ["blurry", "extra paw"], " Use a static camera. "),
     "A cat. Use a static camera. Avoid: blurry; extra paw."),
    (Verdict(False, 3, [], "Brighter light."), "A cat. Brighter light."),
    (Verdict(False, 3, ["flicker"]), "A cat. Avoid: flicker."),
    (Verdict(False, 3), "A cat."),
])
def test_refine_prompt_folds_the_feedback_into_the_prompt(verdict, expected):
    assert refine_prompt("  A cat.  ", verdict) == expected


# --------------------------------------------------------------------------------------------
# judge_video / judge_photo with a stub client
# --------------------------------------------------------------------------------------------
class ChatStub:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def chat_json(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def judge_settings(clean_env, tmp_path) -> Settings:
    return Settings(openrouter_api_key="test", data_dir=tmp_path, redis_url=UNUSED_REDIS_URL,
                    judge_model="z-ai/test-judge", judge_reasoning_effort="low")


async def test_judge_video_sends_the_clip_itself(media, judge_settings):
    clip = media.clip(3.0)
    stub = ChatStub(GOOD)
    verdict = await judge_video(stub, judge_settings, clip, "A cat on a sofa")

    assert (verdict.accept, verdict.score, verdict.method) == (True, 8, "video")
    (call,) = stub.calls
    assert (call["model"], call["reasoning_effort"]) == ("z-ai/test-judge", "low")
    assert call["response_schema"] is JUDGE_SCHEMA
    text, video = call["messages"][0]["content"]
    assert "This is a generated video clip." in text["text"] and "<prompt>A cat on a sofa</prompt>" in text["text"]
    assert video["type"] == "video_url"
    url = video["video_url"]["url"]
    assert url.startswith("data:video/mp4;base64,") and base64.b64decode(url.split(",", 1)[1]) == clip.read_bytes()


@pytest.mark.parametrize("first", [OpenRouterError("video input is not supported", status=400),
                                   {"accept": True, "score": "high"}], ids=["refused", "malformed-verdict"])
async def test_judge_video_falls_back_to_sampled_frames(media, judge_settings, first):
    stub = ChatStub(first, {"accept": False, "score": 3, "issues": ["flicker"], "prompt_advice": "steady camera"})
    verdict = await judge_video(stub, judge_settings, media.clip(3.0), "A cat")

    assert (verdict.accept, verdict.score, verdict.issues, verdict.method) == (False, 3, ["flicker"], "frames")
    content = stub.calls[1]["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text"] + ["image_url"] * 6
    assert "frames sampled in order" in content[0]["text"]
    assert all(part["image_url"]["url"].startswith("data:image/jpeg;base64,") for part in content[1:])


async def test_judge_video_sends_frames_for_clips_too_large_to_inline(media, judge_settings, monkeypatch):
    monkeypatch.setattr(judge_mod, "MAX_INLINE_VIDEO_BYTES", 10)
    stub = ChatStub(GOOD)
    verdict = await judge_video(stub, judge_settings, media.clip(3.0), "A cat")
    assert verdict.method == "frames" and len(stub.calls) == 1


async def test_judge_video_errors_in_the_fallback_propagate(media, judge_settings):
    # mcp_server._judge turns this into an "unjudged" accept (see test_tm_limits.py)
    stub = ChatStub(OpenRouterError("no video input"), OpenRouterError("judge is down"))
    with pytest.raises(OpenRouterError, match="judge is down"):
        await judge_video(stub, judge_settings, media.clip(3.0), "A cat")


async def test_judge_photo_sends_the_image(media, judge_settings):
    stub = ChatStub({"accept": True, "score": 5, "issues": ["soft focus"], "prompt_advice": ""})
    verdict = await judge_photo(stub, judge_settings, media.gradient(1), "A lighthouse at dusk")
    assert (verdict.accept, verdict.score, verdict.method) == (False, 5, "image")
    text, image = stub.calls[0]["messages"][0]["content"]
    assert "<prompt>A lighthouse at dusk</prompt>" in text["text"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


# --------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------
def test_settings_defaults_are_the_documented_limits(clean_env, tmp_path):
    s = Settings(openrouter_api_key="test", data_dir=tmp_path)
    assert (s.max_video_segments, s.max_photos) == (6, 8)
    assert (s.max_judge_attempts_per_asset, s.max_judge_cycles_per_job, s.max_tool_calls_per_job) == (3, 20, 40)
    assert (s.max_segment_seconds, s.max_narration_chars, s.max_agent_nudges) == (10, 2500, 2)
    assert (s.output_width, s.output_height, s.output_fps) == (1280, 720, 30)
    assert (s.transition_seconds, s.narration_tail_seconds) == (0.6, 0.6)
    assert (s.background_music_enabled, s.background_music_volume) == (True, 0.10)
    assert s.background_music_path.name == "Cozy Study Beat.mp3"
    assert (s.jobs_dir, s.dsh_home, s.job_dir("abc")) == (tmp_path / "jobs", tmp_path / "dsh_home",
                                                          tmp_path / "jobs" / "abc")


@pytest.mark.parametrize("field,value", [
    ("max_tool_calls_per_job", 4), ("max_judge_attempts_per_asset", 0), ("max_judge_attempts_per_asset", 7),
    ("max_judge_cycles_per_job", 0), ("max_video_segments", 0), ("max_photos", -1), ("max_segment_seconds", 1),
    ("max_segment_seconds", 31), ("max_narration_chars", 99), ("max_agent_nudges", 6),
    ("transition_seconds", 0.05), ("transition_seconds", 2.5), ("narration_tail_seconds", -0.1),
    ("narration_tail_seconds", 3.5), ("background_music_volume", -0.1), ("background_music_volume", 1.5),
    ("worker_concurrency", 0), ("job_timeout_seconds", 59), ("web_page_max_bytes", 9_999),
])
def test_settings_reject_out_of_range_limits(clean_env, field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(openrouter_api_key="test", **{field: value})


@pytest.mark.parametrize("field,value", [
    ("max_tool_calls_per_job", 5), ("max_photos", 0), ("max_judge_attempts_per_asset", 6),
    ("max_judge_cycles_per_job", 1), ("narration_tail_seconds", 0.0), ("narration_tail_seconds", 3.0),
    ("background_music_volume", 0.0), ("background_music_volume", 1.0), ("transition_seconds", 2.0),
])
def test_settings_accept_boundary_values(clean_env, field, value):
    assert getattr(Settings(openrouter_api_key="test", **{field: value}), field) == value


def test_settings_read_an_env_file_and_the_environment_wins(clean_env, monkeypatch, tmp_path):
    env = tmp_path / "test.env"
    env.write_text("OPENROUTER_API_KEY=file-key\nMAX_PHOTOS=3\nOUTPUT_FPS=24\nBACKGROUND_MUSIC_ENABLED=false\n")
    monkeypatch.setenv("MAX_PHOTOS", "5")
    s = Settings(_env_file=env, data_dir=tmp_path)
    assert s.openrouter_api_key.get_secret_value() == "file-key"
    assert (s.max_photos, s.output_fps, s.background_music_enabled) == (5, 24, False)
    assert "file-key" not in repr(s)


def test_env_file_location_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEO_AGENT_ENV_FILE", str(tmp_path / "other.env"))
    assert env_file_path() == tmp_path / "other.env"
    monkeypatch.delenv("VIDEO_AGENT_ENV_FILE")
    assert env_file_path() == DEFAULT_ENV_FILE  # only the path is compared; the file is never read here


# --------------------------------------------------------------------------------------------
# the tool server's per-process job resources (_Job)
# --------------------------------------------------------------------------------------------
def test_job_settings_come_from_the_worker_overrides(clean_env, monkeypatch, tmp_path):
    env = tmp_path / "worker.env"
    env.write_text("OPENROUTER_API_KEY=from-env-file\nMAX_PHOTOS=7\n")
    monkeypatch.setenv("VIDEO_AGENT_ENV_FILE", str(env))
    monkeypatch.setenv("VIDEO_AGENT_SETTINGS", json.dumps({"data_dir": str(tmp_path), "max_photos": 2,
                                                           "redis_url": UNUSED_REDIS_URL}))
    monkeypatch.setenv("VIDEO_JOB_ID", "  job-42 ")

    job = mcp_server._Job()
    assert job.settings.max_photos == 2  # the worker's resolved value wins over the env file
    assert job.settings.openrouter_api_key.get_secret_value() == "from-env-file"
    assert job.settings is job.settings
    assert job.id == "job-42"
    assert job.dir == tmp_path / "jobs" / "job-42"
    path = job.asset_path("video", "video_1_take1", "mp4")
    assert path == tmp_path / "jobs" / "job-42" / "assets" / "video" / "video_1_take1.mp4"
    assert path.parent.is_dir() and not path.exists()


def test_job_without_overrides_uses_the_process_settings(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(mcp_server, "get_settings", lambda: sentinel)
    assert mcp_server._Job().settings is sentinel


@pytest.mark.parametrize("value", [None, "", "   "])
def test_job_id_is_required(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("VIDEO_JOB_ID", value)
    with pytest.raises(ToolError, match="VIDEO_JOB_ID is not set; the tool server must be launched by the worker"):
        _ = mcp_server._Job().id


def test_job_builds_its_store_and_client_once_from_its_settings(clean_env, monkeypatch, tmp_path):
    class Recorder:
        def __init__(self, arg) -> None:
            self.arg = arg

    monkeypatch.setattr(mcp_server, "JobStore", Recorder)
    monkeypatch.setattr(mcp_server, "OpenRouterClient", Recorder)
    settings = Settings(openrouter_api_key="test", data_dir=tmp_path, redis_url=UNUSED_REDIS_URL)
    job = mcp_server._Job()
    job.__dict__["settings"] = settings
    assert job.store.arg == UNUSED_REDIS_URL and job.store is job.store
    assert job.client.arg is settings and job.client is job.client

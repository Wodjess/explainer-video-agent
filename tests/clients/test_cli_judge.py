"""GLM judges: native video input, frame fallback, photo judging, verdict parsing and prompt refinement."""

from __future__ import annotations

import base64
import json

import pytest

from app import judge
from app.judge import Verdict, judge_photo, judge_video, refine_prompt
from app.openrouter import OpenRouterError
from app.prompts import JUDGE_SCHEMA, photo_judge_prompt, video_judge_prompt

CHAT = "/api/v1/chat/completions"
PROMPT = "A red fox runs through fresh snow, tracking shot, golden hour."
GOOD = json.dumps({"accept": True, "score": 8, "issues": [], "prompt_advice": ""})
BAD = json.dumps({"accept": False, "score": 4, "issues": ["fur flickers"], "prompt_advice": "slower camera move"})
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": JUDGE_SCHEMA}}


def assert_judge_request(body: dict) -> list[dict]:
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["reasoning"] == {"effort": "high", "exclude": True}
    assert body["response_format"] == RESPONSE_FORMAT
    (message,) = body["messages"]
    assert message["role"] == "user"
    return message["content"]


def assert_frame_parts(content: list[dict]) -> None:
    assert content[0] == {"type": "text", "text": video_judge_prompt(PROMPT, frames_only=True)}
    frames = content[1:]
    assert len(frames) == 6
    for part in frames:
        assert part["type"] == "image_url"
        url = part["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(url.split(",", 1)[1])[:2] == b"\xff\xd8"  # a real JPEG
    assert all(part["type"] != "video_url" for part in content)


# ----------------------------------------------------------------------------- judge_video
async def test_judge_video_sends_the_clip_inline(orc, router, settings, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42 tiny fake clip")
    router.on("POST", CHAT, router.chat_reply(GOOD))
    verdict = await judge_video(orc, settings, clip, PROMPT)
    assert verdict == Verdict(accept=True, score=8, issues=[], prompt_advice="", method="video")
    (body,) = router.bodies("POST", CHAT)
    assert assert_judge_request(body) == [
        {"type": "text", "text": video_judge_prompt(PROMPT, frames_only=False)},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,"
                                                   + base64.b64encode(clip.read_bytes()).decode()}},
    ]


async def test_judge_video_falls_back_to_frames_when_video_input_fails(orc, router, settings, media):
    clip = media.mp4("clip.mp4", seconds=2)
    router.on("POST", CHAT,
              router.json_reply({"error": {"message": "video input is not supported by this provider"}}, status=400),
              router.chat_reply(BAD))
    verdict = await judge_video(orc, settings, clip, PROMPT)
    assert verdict == Verdict(accept=False, score=4, issues=["fur flickers"], prompt_advice="slower camera move",
                              method="frames")
    first, second = router.bodies("POST", CHAT)
    assert assert_judge_request(first)[1]["type"] == "video_url"
    assert_frame_parts(assert_judge_request(second))


@pytest.mark.parametrize("reply", [
    "Sorry, I can't watch videos.",            # no JSON at all -> OpenRouterError
    '{"accept": yes, "score": 7}',             # broken JSON -> ValueError
    '{"accept": true, "score": "great"}',      # unparsable score -> ValueError
], ids=["no-json", "broken-json", "bad-score"])
async def test_judge_video_falls_back_to_frames_on_bad_json(orc, router, settings, media, reply):
    clip = media.mp4("clip.mp4", seconds=2)
    router.on("POST", CHAT, router.chat_reply(reply), router.chat_reply(GOOD))
    verdict = await judge_video(orc, settings, clip, PROMPT)
    assert (verdict.accept, verdict.score, verdict.method) == (True, 8, "frames")
    assert len(router.requests) == 2
    assert_frame_parts(assert_judge_request(router.bodies("POST", CHAT)[1]))


async def test_clip_over_the_inline_limit_goes_straight_to_frames(orc, router, settings, media, monkeypatch):
    clip = media.mp4("clip.mp4", seconds=2)
    monkeypatch.setattr(judge, "MAX_INLINE_VIDEO_BYTES", clip.stat().st_size - 1)
    router.on("POST", CHAT, router.chat_reply(GOOD))
    verdict = await judge_video(orc, settings, clip, PROMPT)
    assert verdict.method == "frames"
    (body,) = router.bodies("POST", CHAT)
    assert_frame_parts(assert_judge_request(body))


async def test_clip_exactly_at_the_inline_limit_is_sent_inline(orc, router, settings, tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x" * 64)
    monkeypatch.setattr(judge, "MAX_INLINE_VIDEO_BYTES", 64)
    router.on("POST", CHAT, router.chat_reply(GOOD))
    assert (await judge_video(orc, settings, clip, PROMPT)).method == "video"


async def test_frame_judge_errors_propagate(orc, router, settings, media):
    clip = media.mp4("clip.mp4", seconds=2)
    router.on("POST", CHAT, router.json_reply({"error": {"message": "model overloaded"}}, status=400))
    with pytest.raises(OpenRouterError, match="model overloaded"):
        await judge_video(orc, settings, clip, PROMPT)
    assert len(router.requests) == 2  # video attempt + frames attempt


async def test_frame_folder_is_temporary(orc, router, settings, media, tmp_path):
    clip = media.mp4("clip.mp4", seconds=2)
    router.on("POST", CHAT, router.chat_reply("not json"), router.chat_reply(GOOD))
    await judge_video(orc, settings, clip, PROMPT)
    assert list((tmp_path / "tmp").iterdir()) == []  # the judge-* temp dir was removed


# ----------------------------------------------------------------------------- judge_photo
async def test_judge_photo_sends_an_image_part(orc, router, settings, tmp_path):
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    router.on("POST", CHAT, router.chat_reply(f"```json\n{BAD}\n```"))
    verdict = await judge_photo(orc, settings, photo, PROMPT)
    assert verdict == Verdict(accept=False, score=4, issues=["fur flickers"], prompt_advice="slower camera move",
                              method="image")
    (body,) = router.bodies("POST", CHAT)
    assert assert_judge_request(body) == [
        {"type": "text", "text": photo_judge_prompt(PROMPT)},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                   + base64.b64encode(photo.read_bytes()).decode()}},
    ]


# ----------------------------------------------------------------------------- Verdict.parse
@pytest.mark.parametrize(("data", "accept", "score"), [
    ({"accept": True, "score": 6}, True, 6),
    ({"accept": True, "score": 10}, True, 10),
    ({"accept": True, "score": 5}, False, 5),
    ({"accept": False, "score": 9}, False, 9),
    ({"accept": True}, False, 0),
    ({"accept": True, "score": None}, False, 0),
    ({"accept": True, "score": "7"}, True, 7),
    ({"score": 8}, False, 8),
])
def test_verdict_accepts_only_with_score_of_six_or_more(data, accept, score):
    verdict = Verdict.parse(data, "video")
    assert (verdict.accept, verdict.score) == (accept, score)


def test_verdict_truncates_issues_to_eight_and_normalises_fields():
    verdict = Verdict.parse({"accept": False, "score": 2, "issues": [f"issue {i}" for i in range(12)],
                             "prompt_advice": None}, "frames")
    assert verdict.issues == [f"issue {i}" for i in range(8)]
    assert verdict.prompt_advice == ""
    assert verdict.method == "frames"
    assert Verdict.parse({"issues": None, "score": 1}, "image").issues == []
    assert Verdict.parse({"issues": [3, 4.5], "score": 1}, "image").issues == ["3", "4.5"]


# ----------------------------------------------------------------------------- refine_prompt
def test_refine_prompt_folds_in_advice_and_issues():
    verdict = Verdict(accept=False, score=3, issues=["blurry fur", "extra legs"],
                      prompt_advice="  Use a slower, steadier camera move.  ")
    assert refine_prompt(f"  {PROMPT}  ", verdict) == (
        f"{PROMPT} Use a slower, steadier camera move. Avoid: blurry fur; extra legs.")


def test_refine_prompt_with_only_issues_or_nothing():
    assert refine_prompt(PROMPT, Verdict(accept=False, score=5, issues=["flicker"])) == f"{PROMPT} Avoid: flicker."
    assert refine_prompt(f" {PROMPT} ", Verdict(accept=False, score=5)) == PROMPT

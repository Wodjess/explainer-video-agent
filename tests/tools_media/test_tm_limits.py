"""Loop protection and budgets of the MCP tools: the per-job tool-call cap, the video/photo
budgets (also under parallel calls), the judge take loop and the job-wide judge budget, prompt
refinement, seeds and cost accounting."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from app import mcp_server
from app.judge import Verdict, refine_prompt
from app.mcp_server import TimelineEntry
from app.openrouter import OpenRouterError
from app.webpage import WebPage


def reject(score: int, *issues: str, advice: str = "") -> Verdict:
    return Verdict(False, score, list(issues), advice, method="video")


def accept(score: int = 8) -> Verdict:
    return Verdict(True, score, [], "", method="video")


async def _video(prompt: str = "A paper boat drifting down a rainy street", seconds: int = 4) -> dict:
    return json.loads(await mcp_server.generate_video_segment(prompt, seconds))


async def _photo(prompt: str = "A paper boat on a puddle, macro photo") -> dict:
    return json.loads(await mcp_server.generate_photo(prompt))


# --------------------------------------------------------------------------------------------
# per-job tool-call cap
# --------------------------------------------------------------------------------------------
REFUSED = {
    "web_search": lambda: mcp_server.web_search("more research"),
    "open_web_page": lambda: mcp_server.open_web_page("https://example.org/more"),
    "generate_narration_audio": lambda: mcp_server.generate_narration_audio("Another take on the narration."),
    "generate_video_segment": lambda: mcp_server.generate_video_segment("One more clip of the rain", 4),
    "generate_photo": lambda: mcp_server.generate_photo("One more photo of the rain"),
}


async def test_tool_call_cap_refuses_research_and_generation_but_not_finalize(job, monkeypatch):
    job.configure(max_tool_calls_per_job=5)
    pages = []

    async def fake_read(url, settings, client=None):
        pages.append(url)
        return WebPage(url, url, "Rain", "Rain falls when droplets grow heavy. " * 20, "text/html", "direct")

    monkeypatch.setattr(mcp_server, "read_web_page", fake_read)
    # five allowed calls that leave a finalizable job behind
    await mcp_server.web_search("how rain forms")
    await mcp_server.open_web_page("https://example.org/rain")
    await mcp_server.generate_narration_audio("Rain forms when droplets in clouds grow heavy and fall.")
    await _video()
    await _photo()
    calls_before, pages_before = len(job.client.calls), len(pages)

    for name, call in REFUSED.items():
        with pytest.raises(ToolError, match=r"Tool-call limit for this job reached \(5 calls\)\. "
                                            r"Do not generate or research anything else: call finalize_video now"):
            await call()
        assert (None, f"Tool-call limit reached (5); refused {name}") in await job.events()
    assert len(job.client.calls) == calls_before and len(pages) == pages_before
    assert await job.counter("tool_calls") == 10  # refused calls are counted too

    listing = json.loads(await mcp_server.list_assets())["assets"]
    assert [a["id"] for a in listing] == ["audio_1", "video_1", "photo_1"]
    result = json.loads(await mcp_server.finalize_video(
        "audio_1", [TimelineEntry(asset_id="video_1"), TimelineEntry(asset_id="photo_1")]))
    assert result["status"] == "complete"


async def test_tool_calls_rejected_by_input_checks_do_not_count(job, tmp_path):
    job.configure(max_tool_calls_per_job=5, max_narration_chars=100)
    with pytest.raises(ToolError, match="the limit is 100"):
        await mcp_server.generate_narration_audio("word " * 30)
    job.configure(max_tool_calls_per_job=5, voice_sample_path=tmp_path / "missing.mp3")
    with pytest.raises(ToolError, match="reference voice sample is missing"):
        await mcp_server.generate_narration_audio("A perfectly fine narration script.")
    assert await job.counter("tool_calls") is None


# --------------------------------------------------------------------------------------------
# video / photo budgets
# --------------------------------------------------------------------------------------------
async def test_video_budget_refuses_the_next_segment(job):
    job.configure(max_video_segments=2)
    assert [(await _video())["segment_id"] for _ in range(2)] == ["video_1", "video_2"]
    with pytest.raises(ToolError, match=r"The video budget for this job \(2\) is used up\. Finalize with the "
                                        r"existing assets \(use list_assets to see them\) or use photos instead\."):
        await _video()
    assert len(job.client.called("generate_video")) == 2


async def test_photo_budget_refuses_the_next_photo(job):
    job.configure(max_photos=1)
    assert (await _photo())["photo_id"] == "photo_1"
    with pytest.raises(ToolError, match=r"The photo budget for this job \(1\) is used up\. Finalize with the "
                                        r"existing assets \(use list_assets to see them\)\.$"):
        await _photo()
    assert len(job.client.called("generate_image")) == 1


async def test_zero_photo_budget_refuses_every_photo(job):
    job.configure(max_photos=0)
    with pytest.raises(ToolError, match=r"photo budget for this job \(0\)"):
        await _photo()
    assert job.client.calls == []


@pytest.mark.parametrize("budget,requested", [(3, 6), (2, 2)])
async def test_parallel_video_calls_never_exceed_the_budget(job, budget, requested):
    job.configure(max_video_segments=budget)
    job.client.delay = 0.02  # keep the provider calls in flight together
    results = await asyncio.gather(*(mcp_server.generate_video_segment(f"Shot {i}: a neon city street at night", 4)
                                     for i in range(requested)), return_exceptions=True)

    done = [json.loads(r) for r in results if isinstance(r, str)]
    refused = [r for r in results if not isinstance(r, str)]
    assert sorted(r["segment_id"] for r in done) == [f"video_{i}" for i in range(1, budget + 1)]
    assert len(refused) == requested - budget
    assert all(isinstance(e, ToolError) and "video budget" in str(e) for e in refused)
    assert len(job.client.called("generate_video")) == budget
    assert job.client.max_in_flight == budget  # they really ran concurrently
    videos = {k for k, v in (await job.store.assets(job.id)).items() if v["kind"] == "video"}
    assert videos == {f"video_{i}" for i in range(1, budget + 1)}


async def test_parallel_photo_calls_never_exceed_the_budget(job):
    job.configure(max_photos=2)
    job.client.delay = 0.02
    results = await asyncio.gather(*(mcp_server.generate_photo(f"Photo {i}: a foggy harbour at dawn")
                                     for i in range(5)), return_exceptions=True)
    done = sorted(json.loads(r)["photo_id"] for r in results if isinstance(r, str))
    assert done == ["photo_1", "photo_2"]
    assert sum(isinstance(r, ToolError) and "photo budget" in str(r) for r in results) == 3
    assert len(job.client.called("generate_image")) == 2


async def test_mixed_parallel_calls_keep_separate_budgets(job):
    job.configure(max_video_segments=1, max_photos=1)
    results = await asyncio.gather(_video(), _video("A second clip of the rain"), _photo(), _photo("Second photo"),
                                   return_exceptions=True)
    ids = sorted(r.get("segment_id") or r.get("photo_id") for r in results if isinstance(r, dict))
    assert ids == ["photo_1", "video_1"]
    assert sum(isinstance(r, ToolError) for r in results) == 2


# --------------------------------------------------------------------------------------------
# judge take loop
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("attempts", [1, 2, 4])
async def test_takes_per_asset_are_bounded_when_every_take_is_rejected(job, attempts):
    job.configure(max_judge_attempts_per_asset=attempts)
    job.judge.default = reject(3, "flicker")
    result = await _video()
    assert result["takes"] == attempts
    assert len(job.client.called("generate_video")) == attempts
    assert len(job.judge.calls) == attempts
    assert result["accepted_by_judge"] is False


async def test_best_scoring_rejected_take_is_kept_with_a_note(job):
    job.judge.queue(reject(3, "flicker"), reject(5, "warped hands"), reject(4, "blurry"))
    result = await _video()

    assert (result["takes"], result["score"], result["issues"]) == (3, 5, ["warped hands"])
    assert result["accepted_by_judge"] is False
    assert result["note"].startswith("Every take was rejected; this is the best one.")
    meta = await job.asset("video_1")
    assert Path(meta["path"]).name == "video_1_take2.mp4" and Path(meta["path"]).is_file()
    assert (meta["accepted"], meta["score"], meta["takes"]) == (False, 5, 3)


async def test_equal_scores_keep_the_earliest_take(job):
    job.configure(max_judge_attempts_per_asset=2)
    job.judge.queue(reject(4, "a"), reject(4, "b"))
    result = await _video()
    assert result["issues"] == ["a"]
    assert Path((await job.asset("video_1"))["path"]).name == "video_1_take1.mp4"


async def test_an_accepted_retake_ends_the_loop(job):
    job.judge.queue(reject(3, "flicker"), accept(7))
    result = await _video()
    assert (result["takes"], result["accepted_by_judge"], result["score"]) == (2, True, 7)
    assert "note" not in result
    assert Path((await job.asset("video_1"))["path"]).name == "video_1_take2.mp4"
    assert len(job.client.called("generate_video")) == 2


async def test_photos_keep_their_best_rejected_take(job):
    job.judge.queue(Verdict(False, 2, ["extra fingers"]), Verdict(False, 4, ["garbled sign"]),
                    Verdict(False, 1, ["melted"]))
    result = await _photo()
    assert (result["takes"], result["score"], result["accepted_by_judge"]) == (3, 4, False)
    assert result["note"] == "Every take was rejected; this is the best one. Consider a simpler prompt."
    assert Path((await job.asset("photo_1"))["path"]).name == "photo_1_take2.png"


async def test_job_judge_budget_accepts_new_assets_without_review(job):
    job.configure(max_judge_attempts_per_asset=3, max_judge_cycles_per_job=2)
    job.judge.default = reject(4, "flicker")

    first = await _video()  # takes 1-2 are judged (and rejected); take 3 is no longer reviewed
    assert first["takes"] == 3
    second = await _video("A lantern festival over a river")
    photo = await _photo()

    for result in (second, photo):
        assert (result["takes"], result["accepted_by_judge"], result["score"]) == (1, True, 0)
        assert result["issues"] == ["not reviewed: the job's judge budget (2 reviews) is used up"]
        assert "note" not in result
    assert len(job.judge.calls) == 2
    assert len(job.client.called("generate_video")) == 4 and len(job.client.called("generate_image")) == 1
    assert await job.counter("judge_cycles") == 5


async def test_judge_helper_reports_skipped_once_the_budget_is_spent(job, media):
    job.configure(max_judge_cycles_per_job=1)
    reviewed = await mcp_server._judge("video", media.clip(3.0), "a clip")
    skipped = await mcp_server._judge("photo", media.gradient(1), "a photo")
    assert reviewed.method == "video" and len(job.judge.calls) == 1
    assert (skipped.accept, skipped.score, skipped.method) == (True, 0, "skipped")
    assert skipped.issues == ["not reviewed: the job's judge budget (1 reviews) is used up"]


async def test_a_judge_error_keeps_the_take_as_unjudged(job, media):
    job.judge.queue(RuntimeError("judge model overloaded"))
    result = await _video()
    assert (result["takes"], result["accepted_by_judge"], result["score"]) == (1, True, 0)
    assert result["issues"] == ["not judged (judge error: judge model overloaded)"]

    job.judge.queue(RuntimeError("x" * 400))
    verdict = await mcp_server._judge("photo", media.gradient(1), "p")
    assert (verdict.accept, verdict.method) == (True, "unjudged")
    assert verdict.issues == [f"not judged (judge error: {'x' * 150})"]
    assert await job.counter("judge_cycles") == 2  # failed reviews still use the job budget


# --------------------------------------------------------------------------------------------
# retries: prompt refinement and seeds
# --------------------------------------------------------------------------------------------
async def test_video_retries_refine_the_original_prompt_and_change_the_seed(job):
    original = "A hummingbird hovering next to a red flower, macro lens"
    first = reject(4, "wing morphing", advice="Use a faster shutter look.")
    second = reject(5, "flower flickers", advice="Keep the flower static.")
    job.judge.queue(first, second, accept(8))
    await _video(original)

    calls = job.client.called("generate_video")
    assert [c.args["prompt"] for c in calls] == [original, refine_prompt(original, first),
                                                refine_prompt(original, second)]
    assert calls[1].args["prompt"] == original + " Use a faster shutter look. Avoid: wing morphing."
    seeds = [c.args["seed"] for c in calls]
    assert all(isinstance(s, int) for s in seeds) and len(set(seeds)) == 3
    # every take is judged against the original intent, not the refined prompt
    assert [j.args["prompt"] for j in job.judge.calls] == [original] * 3


async def test_photo_retries_refine_the_prompt(job):
    original = "A lighthouse on a cliff during a storm"
    first = Verdict(False, 3, ["text on the tower"], "Remove any lettering.")
    job.judge.queue(first, Verdict(True, 9))
    await _photo(original)
    prompts = [c.args["prompt"] for c in job.client.called("generate_image")]
    assert prompts == [original, f"{original} Remove any lettering. Avoid: text on the tower."]
    assert all(c.args["aspect_ratio"] == "16:9" and c.args["quality"] == job.settings.image_quality
               for c in job.client.called("generate_image"))


# --------------------------------------------------------------------------------------------
# cost accounting, empty and failed takes
# --------------------------------------------------------------------------------------------
async def test_video_cost_is_summed_across_takes(job):
    job.client.video_costs = [0.25, None, 0.5]
    job.judge.queue(reject(3), reject(4), accept(7))
    await _video()
    assert (await job.asset("video_1"))["cost_usd"] == pytest.approx(0.75)


async def test_photo_cost_is_summed_across_takes(job):
    job.client.image_costs = [0.04, 0.035]
    job.judge.queue(Verdict(False, 3), Verdict(True, 8))
    await _photo()
    assert (await job.asset("photo_1"))["cost_usd"] == pytest.approx(0.075)


async def test_empty_takes_are_paid_for_but_not_judged(job, media):
    job.client.video_sources = [media.clip(0.5), media.clip(3.0)]
    job.client.video_costs = [0.3, 0.2]
    result = await _video()
    assert result["takes"] == 2 and len(job.judge.calls) == 1
    meta = await job.asset("video_1")
    assert meta["cost_usd"] == pytest.approx(0.5)
    assert Path(meta["path"]).name == "video_1_take2.mp4"


async def test_only_empty_takes_raise(job, media):
    job.client.video_sources = [media.clip(0.5)] * 3
    with pytest.raises(ToolError, match=r"No usable clip was produced for video_1 after 3 take\(s\)"):
        await _video()
    assert job.judge.calls == [] and await job.asset("video_1") is None


async def test_a_failed_later_take_keeps_the_best_earlier_take(job):
    job.judge.queue(reject(4, "jitter"))
    job.client.video_errors = [None, OpenRouterError("video job x failed: provider error")]
    result = await _video()
    assert (result["accepted_by_judge"], result["score"], result["issues"]) == (False, 4, ["jitter"])
    assert "note" in result
    assert Path((await job.asset("video_1"))["path"]).name == "video_1_take1.mp4"


async def test_a_failed_first_take_raises(job):
    job.client.video_errors = [OpenRouterError("POST videos -> HTTP 402: insufficient credits", status=402)]
    with pytest.raises(ToolError, match="generate_video_segment failed: POST videos -> HTTP 402: insufficient credits"):
        await _video()
    assert await job.asset("video_1") is None


async def test_a_failed_first_photo_raises_and_a_later_failure_keeps_the_best(job):
    job.client.image_errors = [OpenRouterError("image generation returned no image")]
    with pytest.raises(ToolError, match="generate_photo failed: image generation returned no image"):
        await _photo()

    job.judge.queue(Verdict(False, 5, ["blurry"]))
    job.client.image_errors = [None, OpenRouterError("POST images -> HTTP 503", status=503)]
    result = await _photo("A second attempt at a photo")
    assert (result["photo_id"], result["score"], result["accepted_by_judge"]) == ("photo_2", 5, False)

"""Offline end-to-end tests of the whole pipeline.

POST /CreateAVideo -> Redis queue -> Worker -> DeepSeek Harness runtime (real binary, pi-ai OpenRouter
route) -> app.mcp_server tools -> OpenRouter (local fake) -> ffmpeg finalize -> Complete -> GET /GetAVideo.

The fake OpenRouter scripts the agent (the user prompt's ``[e2e-scenario:<name>]`` tag picks the script);
everything else is the project's real code. Each test gets its own redis-server, DATA_DIR and harness
home (see conftest.py for the isolation guarantees). No API key and no network access are needed.

Run:   .venv/bin/python -m pytest tests/e2e -v        (about 95 s; skip with -m "not e2e")
Debug: every test leaves fake_openrouter_log.json, harness_stderr.log and jobs/<id>/harness_events.jsonl
       in its tmp_path; on failure the fixture prints a diagnostics block with their tails.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from .conftest import TERMINAL_STATUSES, E2EEnv
from .fake_openrouter import FAKE_SOURCE_URL, NARRATION_SCRIPT, REJECT_ADVICE, FakeOpenRouter, History

pytestmark = pytest.mark.e2e

PIPELINE_TIMEOUT = 240
EXPECTED_STAGES = {"AudioGenerating", "VideoGenerating", "PhotoGenerating", "CreateAFullVideo"}


# ----------------------------------------------------------------------------
# media inspection
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class MediaInfo:
    duration: float
    video_duration: float | None
    audio_duration: float | None
    width: int | None
    height: int | None


def ffprobe(path: Path) -> MediaInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=60).stdout
    data = json.loads(out)
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def dur(stream):
        return float(stream["duration"]) if stream and stream.get("duration") not in (None, "N/A") else None

    return MediaInfo(duration=float(data["format"]["duration"]), video_duration=dur(video), audio_duration=dur(audio),
                     width=video.get("width") if video else None, height=video.get("height") if video else None)


def loudness(path: Path, start: float, length: float) -> tuple[float, float]:
    """(mean, max) volume in dB of the first audio stream in [start, start + length); -91 dB is digital silence."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(path),
         "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True, timeout=60)
    mean = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", proc.stderr)
    peak = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", proc.stderr)
    assert mean and peak, f"volumedetect gave no result for {path}:\n{proc.stderr[-1500:]}"
    return float(mean.group(1)), float(peak.group(1))


def truncated_length(value: str) -> int:
    """Length of a string the fake shortened in its log ("...<truncated, N chars>")."""
    match = re.search(r"<truncated, (\d+) chars>$", value)
    return int(match.group(1)) if match else len(value)


def tool_messages(body: dict) -> list[str]:
    return [m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
            for m in body.get("messages") or [] if m.get("role") == "tool"]


# ----------------------------------------------------------------------------
# 0. the fake itself speaks the OpenAI / OpenRouter wire formats
# ----------------------------------------------------------------------------
def test_fake_openrouter_wire_formats(fake_openrouter: FakeOpenRouter) -> None:
    fake = fake_openrouter
    fake.reset()
    tools = [{"type": "function", "function": {"name": "mcp__video__web_search", "description": "search",
                                               "parameters": {"type": "object", "properties": {}}}}]
    agent = {"model": "z-ai/glm-5.3-flash", "tools": tools, "stream": True,
             "messages": [{"role": "user", "content": "Why is the sky blue? [e2e-scenario:full]"}]}
    try:
        with httpx.Client(base_url=fake.base_url + "/", headers={"Authorization": "Bearer test-key"}, timeout=30,
                          trust_env=False) as client:
            with client.stream("POST", "chat/completions", json=agent) as resp:
                assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
                data = [line[len("data: "):] for line in resp.iter_lines() if line.startswith("data: ")]
            assert data[-1] == "[DONE]"
            chunks = [json.loads(item) for item in data[:-1]]
            assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
            deltas = [tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls") or []]
            assert deltas[0]["id"] and deltas[0]["function"]["name"] == "mcp__video__web_search"
            arguments = "".join(d["function"].get("arguments", "") for d in deltas if d["index"] == 0)
            assert json.loads(arguments)["query"]
            assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
            assert chunks[-1]["usage"]["total_tokens"] > 0

            plain = client.post("chat/completions", json={**agent, "stream": False}).json()
            assert plain["choices"][0]["finish_reason"] == "tool_calls"
            call = plain["choices"][0]["message"]["tool_calls"][0]
            assert call["type"] == "function" and json.loads(call["function"]["arguments"])["query"]

            judge = client.post("chat/completions", json={
                "model": "m", "response_format": {"type": "json_schema", "json_schema": {"name": "verdict"}},
                "messages": [{"role": "user", "content": [{"type": "text", "text": "judge"},
                                                          {"type": "video_url", "video_url": {"url": "data:,"}}]}],
            }).json()
            assert json.loads(judge["choices"][0]["message"]["content"])["accept"] is True

            search = client.post("chat/completions", json={
                "model": "m", "messages": [{"role": "user", "content": "q"}],
                "tools": [{"type": "openrouter:web_search", "parameters": {"engine": "exa"}}]}).json()
            annotation = search["choices"][0]["message"]["annotations"][0]
            assert annotation["type"] == "url_citation" and annotation["url_citation"]["url"] == FAKE_SOURCE_URL

            fetch = client.post("chat/completions", json={
                "model": "m", "messages": [{"role": "user", "content": FAKE_SOURCE_URL}],
                "tools": [{"type": "openrouter:web_fetch", "parameters": {"engine": "exa"}}]}).json()
            assert "Rayleigh" in fetch["choices"][0]["message"]["content"]

        assert [r.kind for r in fake.requests()] == ["agent", "agent", "judge", "web_search", "web_fetch"]
        assert all(r.authorized for r in fake.requests())
    finally:
        fake.reset()


# ----------------------------------------------------------------------------
# 1. the happy path
# ----------------------------------------------------------------------------
async def test_full_pipeline_completes(e2e: E2EEnv) -> None:
    fake = e2e.fake
    fake.config.reject_first_video_take = True  # exercise the judge -> regenerate loop once
    started = time.monotonic()

    created = await e2e.create("Why is the sky blue? Explain it simply. [e2e-scenario:full]")
    video_id = created["video_id"]
    assert created["status"] == "InQueue" and created["queue_position"] == 1
    queued = await e2e.status(video_id)
    assert queued["status"] == "InQueue" and queued["stage"] is None and queued["queue_position"] == 1

    await e2e.start_worker()
    final = await e2e.wait_for(video_id, lambda s: s["status"] in TERMINAL_STATUSES, timeout=PIPELINE_TIMEOUT,
                               what="the job to finish")
    elapsed = time.monotonic() - started
    assert final["status"] == "Complete", f"job ended {final['status']}: {final.get('error')}"
    print(f"\nfull pipeline: Complete after {elapsed:.1f}s")

    # --- status / stage progression seen by polling /GetAStatus ------------------------------
    assert e2e.statuses_seen(video_id) == ["InQueue", "Generating", "Complete"]
    stages = e2e.stages_seen(video_id)
    assert EXPECTED_STAGES <= stages, f"stages never observed by polling: {EXPECTED_STAGES - stages}"
    assert final["video_url"] and final["video_url"].endswith(f"/GetAVideo?video_id={video_id}")
    kinds = sorted(a["kind"] for a in final["assets"])
    assert kinds == ["audio", "photo", "video", "video"], final["assets"]

    # --- the downloaded MP4 --------------------------------------------------------------------
    resp = await e2e.client.get("/GetAVideo", params={"video_id": video_id})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "video/mp4"
    downloaded = e2e.tmp_path / "downloaded.mp4"
    downloaded.write_bytes(resp.content)
    info = ffprobe(downloaded)
    assert info.video_duration is not None and info.audio_duration is not None, "missing a video or audio stream"
    assert (info.width, info.height) == (640, 360)
    assert abs(info.video_duration - info.audio_duration) <= 0.05, info

    narration = e2e.job_dir(video_id) / "assets" / "audio" / "audio_1.mp3"
    narration_seconds = ffprobe(narration).audio_duration
    expected = narration_seconds + e2e.settings.narration_tail_seconds
    assert abs(info.duration - expected) <= 0.1, f"duration {info.duration:.3f}s, expected ~{expected:.3f}s"
    assert abs(info.video_duration - expected) <= 0.1, info
    assert final["video_duration_seconds"] == pytest.approx(expected, abs=0.1)

    # --- background music: audible where the narration itself is digitally silent -------------
    window_start = narration_seconds - fake.config.narration_silence_seconds + 0.15
    narration_mean, narration_peak = loudness(narration, window_start, 0.6)
    final_mean, final_peak = loudness(downloaded, window_start, 0.6)
    assert narration_peak <= -80, f"the fake narration is not silent there ({narration_peak} dB)"
    assert final_mean >= -60, f"no music bed under the narration's silent second ({final_mean} dB mean)"
    print(f"silent second: narration {narration_mean:.1f} dB, final cut {final_mean:.1f} dB mean / {final_peak:.1f} dB peak")

    # --- what the fake OpenRouter received -------------------------------------------------------
    speech = fake.requests("speech")
    assert len(speech) == 1
    tts = speech[0].body
    assert tts["model"] == e2e.settings.tts_model and tts["input"] == NARRATION_SCRIPT
    refs = tts["input_references"]
    voice = [r for r in refs if r.get("type") == "input_audio"]
    transcript = [r for r in refs if r.get("type") == "text"]
    assert len(voice) == 1 and voice[0]["input_audio"]["data"].startswith("data:audio/mpeg;base64,")
    assert truncated_length(voice[0]["input_audio"]["data"]) > 50_000, "the voice sample was not inlined"
    assert voice[0]["input_audio"]["format"] == "mp3"
    assert len(transcript) == 1 and transcript[0]["text"] == e2e.settings.voice_sample_text

    submits = fake.requests("video_submit")
    assert len(submits) == 3, [s.note for s in submits]  # two segments + one take regenerated after the reject
    assert sorted(s.body["duration"] for s in submits) in ([3, 3, 4], [3, 4, 4])
    assert all(s.body["resolution"] == "480p" and s.body["model"] == e2e.settings.video_model for s in submits)
    assert sum(REJECT_ADVICE in s.body["prompt"] for s in submits) == 1, "the retake prompt lacks the judge's advice"

    judged = fake.judged()
    video_verdicts = [j["verdict"] for j in judged if "video_url" in j["parts"]]
    assert len(video_verdicts) == 3 and sum(not v["accept"] for v in video_verdicts) == 1, judged
    judge_requests = fake.requests("judge")
    assert any(r.body.get("response_format", {}).get("type") == "json_schema" for r in judge_requests)
    assert any("image_url" in j["parts"] for j in judged), "the photo was not judged"

    assert len(fake.requests("images")) == 1
    searches = fake.requests("web_search")
    assert len(searches) == 1
    assert any(t.get("type") == "openrouter:web_search" for t in searches[0].body["tools"])
    assert not fake.requests("web_plugin"), "web_search fell back to the plugin although citations were returned"

    agent_bodies = fake.agent_bodies()
    assert len(agent_bodies) >= 5
    assert all(b.get("model") == e2e.settings.agent_model for b in agent_bodies)
    assert any(FAKE_SOURCE_URL in msg for b in agent_bodies for msg in tool_messages(b)), \
        "the web_search result never reached the agent"
    steps = [r.note.split("-> ", 1)[-1] for r in fake.requests("agent")]
    assert steps == ["web_search: web_search", "narration: generate_narration_audio",
                     "visuals: generate_video_segment, generate_video_segment, generate_photo",
                     "finalize: finalize_video", "final-answer: text answer"], steps

    # --- every request landed on the fake, with the test key; nothing tried the real host -------
    assert_only_fake_openrouter_was_used(e2e)
    log = fake.requests()
    print(f"fake OpenRouter served {len(log)} requests: "
          + ", ".join(f"{k}={sum(r.kind == k for r in log)}" for k in sorted({r.kind for r in log})))


def assert_only_fake_openrouter_was_used(e2e: E2EEnv) -> None:
    log = e2e.fake.requests()
    assert log, "the fake OpenRouter received nothing"
    assert {r.host for r in log} == {e2e.fake.netloc}, {r.host for r in log}
    assert all(r.authorized for r in log), [r.short() for r in log if not r.authorized]
    assert not e2e.fake.requests("unexpected"), [r.short() for r in e2e.fake.requests("unexpected")]
    assert not e2e.openrouter_ai_mentions(), e2e.openrouter_ai_mentions()


# ----------------------------------------------------------------------------
# 2. /StopGenerating while a video segment is generating
# ----------------------------------------------------------------------------
async def test_stop_generating_mid_run(e2e: E2EEnv) -> None:
    fake = e2e.fake
    fake.config.hold_videos = True  # Wan jobs stay in_progress until released

    created = await e2e.create("Explain how ocean tides work. [e2e-scenario:full]")
    video_id = created["video_id"]
    await e2e.start_worker()
    running = await e2e.wait_for(
        video_id, lambda s: s["status"] in TERMINAL_STATUSES or s["stage"] == "VideoGenerating",
        timeout=PIPELINE_TIMEOUT, what="the VideoGenerating stage")
    assert running["status"] == "Generating" and running["stage"] == "VideoGenerating", running
    deadline = time.monotonic() + 30
    while not fake.requests("video_poll") and time.monotonic() < deadline:  # the tool is really polling
        await asyncio.sleep(0.2)
    assert fake.requests("video_poll"), "the tool never polled the held video job"

    before = e2e.own_processes()
    print(f"\nharness processes before stop: {before}")
    assert len(before["runtime"]) == 1, before
    assert len(before["tool_server"]) == 1, before

    stopped_at = time.monotonic()
    resp = await e2e.client.post("/StopGenerating", json={"video_id": video_id})
    assert resp.status_code == 200
    assert resp.json()["status"] == "Generating", resp.json()  # a worker owns the job: stop is asynchronous
    final = await e2e.wait_for(video_id, lambda s: s["status"] in TERMINAL_STATUSES, timeout=30,
                               what="the Stopped status")
    stop_seconds = time.monotonic() - stopped_at
    assert final["status"] == "Stopped", final
    assert stop_seconds <= 20, f"stopping took {stop_seconds:.1f}s"
    print(f"Stopped {stop_seconds:.1f}s after /StopGenerating")

    runtime_left = await e2e.wait_for_exit(before["runtime"], timeout=15)
    tool_server_left = await e2e.wait_for_exit(before["tool_server"], timeout=15)
    assert not runtime_left, f"harness runtime still running: {runtime_left}"
    assert not tool_server_left, f"app.mcp_server still running after its runtime was closed: {tool_server_left}"
    assert e2e.own_processes() == {"runtime": [], "tool_server": []}

    polls_at_exit = len(fake.requests("video_poll"))
    resp = await e2e.client.get("/GetAVideo", params={"video_id": video_id})
    assert resp.status_code == 409
    again = await e2e.client.post("/StopGenerating", json={"video_id": video_id})
    assert again.json()["status"] == "Stopped"
    assert len(fake.requests("video_poll")) == polls_at_exit
    assert not e2e.openrouter_ai_mentions(), e2e.openrouter_ai_mentions()


# ----------------------------------------------------------------------------
# 3. finalize_video declines a photo-only timeline, the agent recovers
# ----------------------------------------------------------------------------
async def test_finalize_declines_then_recovers(e2e: E2EEnv) -> None:
    fake = e2e.fake
    created = await e2e.create("Show a red balloon drifting over a park. [e2e-scenario:finalize-declines]")
    video_id = created["video_id"]
    await e2e.start_worker()
    final = await e2e.wait_for(video_id, lambda s: s["status"] in TERMINAL_STATUSES, timeout=PIPELINE_TIMEOUT,
                               what="the job to finish")
    assert final["status"] == "Complete", f"job ended {final['status']}: {final.get('error')}"

    steps = [r.note.split("-> ", 1)[-1] for r in fake.requests("agent")]
    assert steps == ["narration: generate_narration_audio, generate_photo",
                     "finalize-photo-only: finalize_video",
                     "video-after-decline: generate_video_segment",
                     "finalize: finalize_video",
                     "final-answer: text answer"], steps

    # The agent request right after the photo-only finalize carries the tool's refusal.
    histories = [History(b.get("messages") or []) for b in fake.agent_bodies()]
    after_decline = histories[steps.index("finalize-photo-only: finalize_video") + 1]
    finalize_results = after_decline.results_for("finalize_video")
    assert len(finalize_results) == 1
    declined = finalize_results[0]
    assert "Declined" in declined and "no video segment" in declined, declined
    print(f"\ntool error as the agent sees it: {declined!r}")
    finalize_args = [json.loads(after_decline.calls[i][1]) for i in after_decline.order
                     if after_decline.calls[i][0] == "finalize_video"]
    assert [e["asset_id"] for e in finalize_args[0]["timeline"]] == ["photo_1"]
    assert len(fake.requests("video_submit")) == 1
    last = histories[-1].results_for("finalize_video")
    assert len(last) == 2 and '"status": "complete"' in last[1], last

    resp = await e2e.client.get("/GetAVideo", params={"video_id": video_id})
    assert resp.status_code == 200 and resp.headers["content-type"] == "video/mp4"
    events = [e["message"] for e in final["recent_events"]]
    assert any(m.startswith("Final video rendered") for m in events), events
    assert_only_fake_openrouter_was_used(e2e)


# ----------------------------------------------------------------------------
# 4. the same pipeline on a machine that has an HTTP(S) proxy configured
# ----------------------------------------------------------------------------
PROXY_BUG_SIGNATURE = "Invalid port: ':1]'"


async def test_pipeline_behind_http_proxy(e2e: E2EEnv) -> None:
    # External traffic goes to the recording trap proxy; loopback (the fake OpenRouter) stays direct.
    e2e.route_external_traffic_to_trap()
    created = await e2e.create("Why is the sky blue? [e2e-scenario:full]")
    await e2e.start_worker()
    final = await e2e.wait_for(created["video_id"], lambda s: s["status"] in TERMINAL_STATUSES,
                               timeout=PIPELINE_TIMEOUT, what="the job to finish")
    if e2e.trap.hits():
        pytest.fail(f"something tried to reach a non-local host: {e2e.trap.hits()}")
    # The error shows up in the tool server's stderr (forwarded by the runtime) and/or in the tool results.
    seen = e2e.stderr_log.read_text(errors="replace") + "".join(
        msg for body in e2e.fake.agent_bodies() for msg in tool_messages(body))
    if final["status"] != "Complete" and PROXY_BUG_SIGNATURE not in seen:
        pytest.fail(f"job ended {final['status']} for a reason other than the known proxy bug: {final.get('error')}")
    # Only this assertion is expected to fail (xfail raises=AssertionError); pytest.fail above is not covered.
    assert final["status"] == "Complete", f"job ended {final['status']}: {final.get('error')}"
    assert fake_saw_every_service(e2e)


def fake_saw_every_service(e2e: E2EEnv) -> bool:
    kinds = {r.kind for r in e2e.fake.requests()}
    return {"agent", "web_search", "speech", "video_submit", "judge", "images"} <= kinds


# ----------------------------------------------------------------------------
# 5. the per-job harness event log stays valid JSONL with a long reasoning step
# ----------------------------------------------------------------------------
async def test_harness_event_log_is_valid_jsonl(e2e: E2EEnv) -> None:
    created = await e2e.create("Explain photosynthesis. [e2e-scenario:long-reasoning]")
    video_id = created["video_id"]
    await e2e.start_worker()
    final = await e2e.wait_for(video_id, lambda s: s["status"] in TERMINAL_STATUSES, timeout=PIPELINE_TIMEOUT,
                               what="the job to finish")
    if final["status"] != "Failed":  # this scenario never finalizes; the worker gives up after its nudges
        pytest.fail(f"unexpected status {final['status']}")
    lines = (e2e.job_dir(video_id) / "harness_events.jsonl").read_text(encoding="utf-8").splitlines()
    if not lines:
        pytest.fail("harness_events.jsonl is empty")
    broken = []
    for number, line in enumerate(lines, 1):
        try:
            json.loads(line)
        except ValueError:
            broken.append(number)
    assert not broken, f"{len(broken)} of {len(lines)} lines in harness_events.jsonl are not valid JSON: {broken}"

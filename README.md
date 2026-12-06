<h1 align="center">Explainer Video Agent</h1>

<p align="center">
  <b>A learner asks a question. An AI agent researches it, writes and voices the narration,<br>
  generates and reviews the visuals, and edits a short educational video.</b>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white">
  <img alt="Redis job queue" src="https://img.shields.io/badge/Redis-job%20queue-DC382D?logo=redis&logoColor=white">
  <img alt="DeepSeek Harness agent" src="https://img.shields.io/badge/agent-DeepSeek%20Harness-4D6BFE">
  <img alt="MCP tools" src="https://img.shields.io/badge/tools-MCP-8A63D2">
  <img alt="ffmpeg render" src="https://img.shields.io/badge/render-ffmpeg-007808?logo=ffmpeg&logoColor=white">
  <img alt="about 640 offline tests" src="https://img.shields.io/badge/tests-~640%20offline-2EA44F">
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <a href="samples/01_ph_scale.mp4"><img src="docs/media/01_ph_scale.gif" alt="Preview of the pH scale explainer"></a><br>
      <sub><i>"How does the pH scale work?"</i><br>53 s, <a href="samples/01_ph_scale.mp4">watch with sound</a></sub>
    </td>
    <td align="center" width="33%">
      <a href="samples/02_covalent_bonds.mp4"><img src="docs/media/02_covalent_bonds.gif" alt="Preview of the covalent bonds explainer"></a><br>
      <sub><i>"Why do atoms form covalent bonds?"</i><br>55 s, <a href="samples/02_covalent_bonds.mp4">watch with sound</a></sub>
    </td>
    <td align="center" width="33%">
      <a href="samples/03_ionic_vs_covalent.mp4"><img src="docs/media/03_ionic_vs_covalent.gif" alt="Preview of the ionic vs covalent bonding explainer"></a><br>
      <sub><i>"What is the difference between ionic and covalent bonding?"</i><br>58 s, <a href="samples/03_ionic_vs_covalent.mp4">watch with sound</a></sub>
    </td>
  </tr>
</table>

## Highlights

- **A real agent, safely boxed in.** The agent (GLM-5.3 Flash running on [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)) decides what to research, writes the script, plans the shots and reacts to feedback, but it can act only through MCP tools: no shell, no filesystem and no direct model access.
- **Reliable output from non-deterministic models.** Every clip and photo is reviewed by a GLM judge and regenerated with the judge's advice when rejected. Every loop has a budget (takes per asset, judge cycles, tool calls, nudges, a hard timeout). `finalize_video` refuses to render without narration and footage, solves the timeline so the visuals match the narration to the frame, and checks the result with ffprobe.
- **A backend built like a service.** FastAPI and a Redis queue with atomic claims, heartbeats, crash recovery, a graceful shutdown that re-queues running jobs, a stop endpoint, per-asset cost tracking and a clear line between job state (Redis) and artifacts (disk).
- **Tested without the network.** About 640 tests, including end-to-end runs of the real harness runtime against a fake OpenRouter server.
- **Measured, not guessed.** A 49 s video at 480p took about 12 minutes and $1.19 in media generation; every asset records its own cost.

**Stack:** Python 3.12, FastAPI, Redis, DeepSeek Harness (Python SDK), MCP, OpenRouter (GLM-5.3 Flash, Wan 3.0, GPT Image 2.5, Fish Audio S2.1 Pro, Exa search), ffmpeg, uv, pytest.

The reference videos are chemistry explainers; the pipeline itself is topic-agnostic, and other STEM subjects need only a new question.

## How it works

A backend-only pipeline: **FastAPI** (with Swagger UI) puts requests on a **Redis queue**; a worker hands each
one to a **DeepSeek Harness** agent (GLM-5.3 Flash, max reasoning, via OpenRouter). The agent researches the
topic (web search + reading pages), writes and voices a narration in the reference voice, generates video
segments and photos, gets them checked by a GLM judge, and assembles the final MP4 with animated transitions,
a quiet looped lo-fi music bed and video/audio synced to the narration.

```
client ──► FastAPI ──► Redis (video:queue) ──► worker ──► DeepSeek Harness runtime (profile "video-agent")
  ▲           │                                   │             │  LLM: z-ai/glm-5.3-flash, reasoning=max
  │           └── GET /GetAStatus reads Redis ◄───┤             │  MCP client ─► app/mcp_server.py (tools)
  └────────── GET /GetAVideo  ◄── data/jobs/<id>/final.mp4 ◄─────┘                   │
                                                                                     ├─ web_search ............ Exa via OpenRouter
                                                                                     ├─ open_web_page ......... direct fetch (+ OpenRouter web_fetch)
                                                                                     ├─ generate_narration_audio  Fish Audio S2.1 Pro (voice clone)
                                                                                     ├─ generate_video_segment .. Wan 3.0  + GLM-5.3 Flash judge
                                                                                     ├─ generate_photo .......... GPT Image 2.5 Sunburst + GLM judge
                                                                                     ├─ list_assets
                                                                                     └─ finalize_video .......... ffmpeg: sync, transitions, Ken Burns,
                                                                                                                  narration + lo-fi bed (10%)
```

## 1. Setup

**Requirements**: macOS or Linux, Python 3.12+, [uv](https://docs.astral.sh/uv/), ffmpeg (with the `xfade` and
`zoompan` filters, any recent build), Redis 7+, and an OpenRouter API key with credit. Node.js is **not**
needed: the DeepSeek Harness runtime ships as a native binary inside the `deepseek-harness-runtime-bin` wheel.

1. Install the Python dependencies (creates `.venv/`, including the harness SDK and runtime):

   ```bash
   uv sync
   ```

2. Install ffmpeg and Redis (macOS shown; on Debian/Ubuntu use `apt install ffmpeg redis-server`):

   ```bash
   brew install ffmpeg redis
   ```

3. Create `env.env` from the template and put your OpenRouter key in it (the file is git-ignored and not part of
   the archive; real environment variables override it). Any setting from [Configuration](#8-configuration) can go
   there too:

   ```bash
   cp env.example env.env
   ```

4. Keep the two media inputs in the project root: the voice sample
   (`Sarah-2026-11-29-14-21-Hi!-That's-a-sample-of-the-voice-for-voice-gener.mp3`, transcript in
   `VOICE_SAMPLE_TEXT`) and the music bed `Cozy Study Beat.mp3`. The worker refuses to start without them.

## 2. Run

Start Redis (or `docker compose up -d redis`):

```bash
redis-server --daemonize yes
```

Start the API (terminal 1):

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start a worker (terminal 2):

```bash
uv run python -m app.worker
```

Open **http://127.0.0.1:8000/docs** (Swagger UI). `Ctrl+C` (or SIGTERM) stops the worker gracefully, even when
every slot is busy: running agents are shut down and their jobs go straight back to the front of the queue for
the next worker. For more throughput run several workers (on any host that shares Redis and the `data/`
directory) or raise `WORKER_CONCURRENCY`.

For a cheaper trial run, start the worker with lower-cost settings:

```bash
VIDEO_RESOLUTION=480p IMAGE_QUALITY=medium MAX_VIDEO_SEGMENTS=4 uv run python -m app.worker
```

Measured runs at 480p: a 54 s video (web research, 4 clips, 3 photos) took about 14 minutes; a 49 s video (read
a Wikipedia article, 4 clips plus one regenerated take, 2 photos) took about 12 minutes and $1.19 in media
generation. The clips dominate both time (~1.5–5 min each, generated one after another) and cost: OpenRouter
lists Wan 3.0 at $0.05/s for 480p, $0.10/s for 720p and $0.20/s for 1080p, and actually billed about $0.03/s at
480p in these runs. Each asset's cost is recorded (`cost_usd` in the asset registry).

## 3. API guide

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/CreateAVideo` | POST | JSON `{"prompt": "..."}` (3–4000 chars after trimming whitespace; otherwise `422`) | `202` `{"video_id", "status": "InQueue", "queue_position"}` |
| `/GetAStatus` | GET | `?video_id=...&events=10` | status, stage + detail, queue position, assets, recent events, `video_url` when ready |
| `/GetAVideo` | GET | `?video_id=...` | `200 video/mp4` when `Complete`; `409` while not ready; `404` unknown id |
| `/StopGenerating` | POST | JSON `{"video_id": "..."}` | removes a queued job, or stops the running agent |

The `video_id` returned by `/CreateAVideo` is the queue/job id used by every other endpoint.

**Status** — `InQueue` → `Generating` → `Complete`, plus two terminal states: `Stopped` (after
`/StopGenerating`) and `Failed` (with an `error` message).

**Stage** (while `Generating`) — what is being produced right now; `stage_detail` gives the specifics, e.g.
`Generating video_2 (take 1): provider status: generating`. Finished jobs keep the last stage they reached:

| Stage | Set when |
|---|---|
| `TextNarrating` | the agent researches (web search, reading pages), writes the narration or plans the next step |
| `AudioGenerating` | the narration is being voiced |
| `VideoGenerating` | a Wan 3.0 clip is generating or being judged |
| `PhotoGenerating` | an image is generating or being judged |
| `CreateAFullVideo` | the final cut is being rendered |

Create a job:

```bash
curl -s -X POST http://127.0.0.1:8000/CreateAVideo -H 'Content-Type: application/json' -d '{"prompt": "Why is the sky blue?"}'
```

Check it (`events` = how many recent progress events to include):

```bash
curl -s "http://127.0.0.1:8000/GetAStatus?video_id=<id>&events=5"
```

```json
{"video_id": "0c01e17c…", "status": "Generating", "stage": "VideoGenerating",
 "stage_detail": "Generating video_1 (take 1): provider status: generating",
 "queue_position": null, "prompt": "…", "created_at": "…", "started_at": "…", "finished_at": null,
 "error": null, "video_url": null, "video_duration_seconds": null,
 "assets": [{"asset_id": "audio_1", "kind": "audio", "duration_seconds": 53.63, "description": "…", "accepted": true}],
 "recent_events": [{"at": "…", "stage": "AudioGenerating", "message": "Narration ready: audio_1 (53.6s)"}]}
```

Download when `status` is `Complete` (the status response also carries this URL as `video_url`):

```bash
curl -s -o video.mp4 "http://127.0.0.1:8000/GetAVideo?video_id=<id>"
```

Stop a queued or running job:

```bash
curl -s -X POST http://127.0.0.1:8000/StopGenerating -H 'Content-Type: application/json' -d '{"video_id": "<id>"}'
```

A queued job becomes `Stopped` immediately; for a running job the response says `Generating` ("stop requested")
and the status turns `Stopped` within a few seconds, once the worker has shut the agent down.

### Sample videos

[`samples/`](samples/README.md) holds three chemistry explainers exactly as this service produced them
(re-encoded only to keep the repository small), each next to the learner query that produced it and a JSON
record of the job: narration script, every clip/photo with its judge verdict and cost, and the event timeline.

## 4. Tests

No test touches the network, OpenRouter or the real API key (`env.env` is never read by tests). The whole suite
(about 640 tests) takes about 2 minutes, almost all of it in the end-to-end tests; the unit suites take about 12 s.

Run everything:

```bash
uv run pytest
```

Run only the fast unit suites, or only the offline end-to-end suite:

```bash
uv run pytest -m "not e2e"
```

```bash
uv run pytest -m e2e
```

| Suite | What it covers |
|---|---|
| `tests/test_*.py` | core API flow, queue, timeline planning, finalize declines/render, NO_PROXY/event-log/stderr helpers |
| `tests/api_store_worker/` | every endpoint and error code, Redis store and queue, worker outcomes, heartbeats and orphan recovery |
| `tests/clients/` | OpenRouter client request bodies, retries and polling (mocked HTTP), GLM judges, web page reader and its SSRF guards |
| `tests/tools_media/` | each MCP tool (stages, budgets, judge-loop limits, cancellation), finalize declines, duration sync, music bed level and looping, rendering |
| `tests/e2e/` | the whole pipeline offline: API → private Redis → worker → real DeepSeek Harness runtime → MCP tools → a fake OpenRouter server (`tests/e2e/fake_openrouter.py`) → ffmpeg → `Complete` → download; also stopping a running job, a `finalize_video` decline the agent recovers from, running behind an HTTP proxy, and a valid event log |

The e2e suite needs `redis-server` and ffmpeg on `PATH` (it skips without Redis).

## 5. Architecture note

### Job lifecycle

1. **Queued** — `POST /CreateAVideo` writes the job hash (`InQueue`) and pushes the id onto `video:queue` in one
   Redis transaction.
2. **Claimed** — a worker atomically moves the id to `video:processing` (`BLMOVE`), stamps its heartbeat right
   away, keeps it fresh every 15 s, and marks the job `Generating`.
3. **Agent run** — the worker launches one DeepSeek Harness runtime for the job (profile `video-agent`), which
   launches the MCP tool server for the same job. The agent researches, writes and voices the narration,
   generates and judges clips and photos, and calls `finalize_video`. Every tool call updates the job's stage,
   events and asset registry in Redis.
4. **Done** — when the agent's turn ends the worker checks that `final.mp4` exists and marks the job `Complete`,
   then releases it from `video:processing`. If the agent stopped early it is nudged (`MAX_AGENT_NUDGES`); if it
   still has no video, or the job hits `JOB_TIMEOUT_SECONDS`, the job is `Failed` with the reason.
5. **Stop** — a queued job is removed from the queue and marked `Stopped`. A running job gets a cancel flag; the
   worker notices it within a second and closes the harness runtime, which ends the tool server and any
   in-flight call, then marks the job `Stopped`.
6. **Worker shutdown** — `Ctrl+C`/SIGTERM stops the running agents and puts their jobs back at the front of the
   queue immediately (status `InQueue`); a job claimed at that very moment is put back without being started.
7. **Crash recovery** — every worker sweeps `video:processing` once a minute. A job whose heartbeat is older than
   90 s is re-queued at once; a job that has no heartbeat yet (claimed a moment ago) is only re-queued if it
   still has none 90 s later, so a fresh claim is never taken away from a live worker. The retry starts a new
   agent session and can reuse the assets already generated.

### Persistence / artifact boundary

| Store | Holds | Written by |
|---|---|---|
| **Redis** (state, no binaries) | job record (status, stage, timestamps, error, final video path), progress events (capped), asset registry (kind, file path, duration, judge verdict, cost), queue + processing lists, heartbeats, cancel flags, per-job counters for budgets and limits | API (create/stop), worker (lifecycle), tool server (stages, events, assets) |
| **`data/jobs/<id>/`** (artifacts) | `assets/{audio,video,photo}/…` (every take), `render/` intermediates, `final.mp4`, `harness_events.jsonl` (agent events), `harness_stderr.log` (last 400 lines of runtime + tool-server stderr) | tool server (all media), worker (logs) |
| **`data/dsh_home/`** (harness runtime home) | installed `video-agent` profile, agent session logs (JSONL), runtime startup logs | harness runtime |

The API reads files only through the final-video path recorded in Redis; it never touches assets. Provider
outputs are downloaded right away because their URLs expire (about 24 h). Secrets stay in `env.env`: the key is
passed to the harness runtime's environment and read by the tool server itself, and is never written to Redis,
`data/` or logs. Durability of job state depends on Redis persistence (AOF in `docker-compose.yml`); scaling to
several hosts requires `data/` to be a shared volume.

### AI / video-generation boundary

- **Deterministic code (no model decides)**: API, queue and worker lifecycle, budgets and loop limits, input
  validation, the web page fetcher and its SSRF guard, duration sync, transitions, Ken Burns motion, music
  mixing and the ffmpeg render, plus the final audio/video stream check.
- **The agent (GLM-5.3 Flash inside the harness) decides** what to research and read, the narration script,
  the shot list and every visual prompt, clip vs photo, order and transitions, and how to react to judge
  feedback and to `finalize_video` declines. Its only way to act is the MCP tools: it has no filesystem, shell
  or direct model access, and `finalize_video` enforces the "audio and video required" rule and the sync.
- **Generation services** are called only from the tool server, through OpenRouter: Fish Audio S2.1 Pro (voice-
  cloned narration), Wan 3.0 (clips), GPT Image 2.5 Sunburst (photos), GLM-5.3 Flash (clip/photo judge and the
  search/fetch digests) and Exa (search/fetch engine).

### Known limitations

- **Clips are generated one after another.** The harness runs MCP tool calls exclusively, so a 4-clip video
  spends most of its 10–15 minutes waiting on Wan.
- **DNS rebinding.** `open_web_page` checks every resolved address (and every redirect hop) before fetching, but
  the HTTP client resolves the host again when it connects. A hostile DNS server could answer differently in
  between, so run workers where internal services are not reachable, or behind an egress proxy, if that matters.
- **Stopping cannot cancel a clip at the provider.** OpenRouter has no cancel endpoint for video jobs, so a Wan
  clip that is rendering when a job is stopped finishes at the provider and is billed if it completes.
- **Ownership is heartbeat-based.** A worker that loses Redis for more than 90 s may see its job re-queued while
  its agent is still running.
- **Multi-host deployments** need `data/` on a shared volume; job state is only as durable as Redis persistence.

## 6. How a video is made

1. **Research** — `web_search` asks GLM-5.3 Flash with OpenRouter's `openrouter:web_search` server tool (engine
   `exa`) and returns a fact digest plus source URLs. If the server tool is refused or does not search, it falls
   back to the Exa `web` plugin. `open_web_page(url, max_chars, offset)` then reads a source (or a link from the
   user's prompt) in full: the page is fetched directly and its main text extracted with trafilatura; sites that
   block bots, JavaScript-only pages and PDFs go through OpenRouter's `openrouter:web_fetch` instead. Only public
   http(s) hosts can be opened (private, loopback, link-local and metadata addresses are refused, also after
   redirects), downloads are size- and time-limited, and long pages are read in parts via `next_offset`.
2. **Narration** — the agent writes a 60–140-word script in the user's language;
   `generate_narration_audio` voices it with **Fish Audio S2.1 Pro**, cloning the voice from the sample in this
   folder (transcript "Hi! That's a sample of the voice for voice generating pipeline. How are you?") passed
   inline as `input_references`. The returned duration is what the visuals must cover.
3. **Video segments** — `generate_video_segment` submits a **Wan 3.0** job (`/api/v1/videos`), polls it and
   downloads the MP4. **GLM-5.3 Flash** watches the clip (native video input; sampled frames as a fallback) and
   rejects deformations, morphing, flicker, garbled text, etc. Rejected takes are regenerated automatically with
   the judge's advice folded into the prompt. A segment can also start from a generated photo (image-to-video).
4. **Photos** — `generate_photo` uses **GPT Image 2.5 Sunburst** (16:9) with the same judge-and-retry loop.
5. **Final cut** — `finalize_video(audio_id, timeline)`:
   - **declines** unless there is narration audio *and* at least one video segment (the agent is told why and
     what to fix);
   - **duration sync**: the visual timeline is solved so that `sum(item durations) − transitions` equals the
     narration length plus a 0.6 s tail (`NARRATION_TAIL_SECONDS`, so the last word is not clipped by the fade).
     Clips keep their natural length; photos absorb the difference (explicit photo durations keep their
     proportions, 1.5–12 s each); if material is short, clips play up to 10 % slower and then hold their last
     frame up to 1.5 s; if it is long, clips are trimmed. Every duration is quantised to whole frames, so the plan
     is exact; if it cannot be met, the tool declines and says how many seconds of material to add (or which
     items to remove). After rendering, ffprobe must confirm that the video stream, the audio stream and the plan
     agree within one frame, and the tool returns a `sync` report (narration, visuals before/after, stream
     lengths);
   - renders photos with a slow **Ken Burns** zoom/pan, joins everything with animated **xfade transitions**
     (fade, smoothleft, circleopen, dissolve, radial, …; the agent may pick one per item);
   - **music bed**: mixes `Cozy Study Beat.mp3` from this folder under the narration at **10 %** of its original
     level (−20 dB, `BACKGROUND_MUSIC_VOLUME=0.10`), looped for as long as the video lasts, with a short fade-in;
   - fades in/out and encodes H.264/AAC MP4 (1280×720, 30 fps).
6. **Loop limits** — every generate→judge loop is bounded: at most `MAX_JUDGE_ATTEMPTS_PER_ASSET` takes per
   clip/photo (the best take is kept if all are rejected), at most `MAX_JUDGE_CYCLES_PER_JOB` judge reviews per
   job (after that, assets are accepted without review instead of being regenerated), at most
   `MAX_TOOL_CALLS_PER_JOB` research/generation tool calls per job (then only `finalize_video` and `list_assets`
   work), per-job asset budgets, `MAX_AGENT_NUDGES`, and the `JOB_TIMEOUT_SECONDS` hard stop.

## 7. The DeepSeek Harness part

The agent loop is the [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`), used through
its Python SDK (`deepseek-harness-sdk`). Harness is "everything is a plugin"; this project boots it with its own
profile, [`harness/profiles/video-agent`](harness/profiles/video-agent/cordis.patch.yml), whose manifest layers
**no** shipped bundle, so the plugin tree contains only what the pipeline uses:

- **kept**: SDK JSON-RPC server, agent kernel (agent, agent-loop, tools, tool executor, system prompt, session +
  JSONL persistence, compaction, token meter, retry), the pi-ai LLM adapter with one OpenRouter route
  (`z-ai/glm-5.3-flash`, reasoning efforts `low|high|max`), local credentials (reads `OPENROUTER_API_KEY`), and
  one MCP client that mounts `app/mcp_server.py` as the `video` tool server.
- **removed**: DeepSeek LLM/account/API extensions, sandbox, file tools, terminals and persistent bash/pwsh,
  image offload, subprocess/PTY, session titles, and everything from the full product profile: Web UI/frontend,
  web server, plugin manager, settings, skills, subagents/teams, PTC runtime, workflows, todo/goal/plan/schedule,
  built-in web tools, office kit and telemetry.
- `dsh-fs-local` and `dsh-working-directory` stay only because the SDK server hard-requires them; with no file
  tool mounted the model has no filesystem access.

The worker starts **one harness runtime per job** (`app/harness_runner.py`). The SDK has no per-session cancel,
so `/StopGenerating` and the job timeout close that runtime. The harness runs MCP tool calls one after another
(only tools it classifies as concurrency-safe run in parallel), which is why clips are generated sequentially.

## 8. Configuration

Environment variables (or entries in `env.env`) override the defaults in [`app/config.py`](app/config.py):

| Variable | Default | Meaning |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | queue + job store |
| `WORKER_CONCURRENCY` | `2` | jobs per worker process |
| `JOB_TIMEOUT_SECONDS` | `3600` | hard limit per job |
| `AGENT_MODEL` / `AGENT_REASONING_EFFORT` | `z-ai/glm-5.3-flash` / `max` | harness agent |
| `JUDGE_MODEL` / `JUDGE_REASONING_EFFORT` | `z-ai/glm-5.3-flash` / `high` | clip & photo judge |
| `VIDEO_MODEL` / `VIDEO_RESOLUTION` | `alibaba/wan-3.0` / `720p` | `480p` $0.05/s, `720p` $0.10/s, `1080p` $0.20/s |
| `IMAGE_MODEL` / `IMAGE_QUALITY` | `openai/gpt-image-2.5-sunburst` / `high` | `low`…`max` |
| `TTS_MODEL` | `fish-audio/s2.1-pro` | narration voice |
| `VOICE_SAMPLE_PATH` / `VOICE_SAMPLE_TEXT` | the sample in this folder | voice to clone + its transcript |
| `MAX_VIDEO_SEGMENTS` / `MAX_PHOTOS` | `6` / `8` | per-job asset budgets |
| `MAX_JUDGE_ATTEMPTS_PER_ASSET` | `3` | generate→judge takes per clip/photo |
| `MAX_JUDGE_CYCLES_PER_JOB` | `20` | judge reviews per job; afterwards assets are accepted unreviewed |
| `MAX_TOOL_CALLS_PER_JOB` | `40` | research/generation tool calls per job (loop protection) |
| `MAX_AGENT_NUDGES` | `2` | follow-up prompts when the agent stops before finalizing |
| `MAX_SEGMENT_SECONDS` | `10` | longest clip the agent may request |
| `OUTPUT_WIDTH` / `OUTPUT_HEIGHT` / `OUTPUT_FPS` | `1280` / `720` / `30` | final render |
| `TRANSITION_SECONDS` | `0.6` | xfade length |
| `NARRATION_TAIL_SECONDS` | `0.6` | video length = narration + tail (both streams end together) |
| `BACKGROUND_MUSIC_ENABLED` / `BACKGROUND_MUSIC_PATH` | `true` / `Cozy Study Beat.mp3` | music bed, looped to the video length |
| `BACKGROUND_MUSIC_VOLUME` | `0.10` | linear gain of the bed (0.10 = 10 % of the original level) |
| `WEB_PAGE_MAX_BYTES` / `WEB_PAGE_TIMEOUT_SECONDS` | `5000000` / `20` | limits for `open_web_page` direct fetches |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | used by the tools and the harness LLM route (tests point it at a fake server) |
| `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY` | unset | standard proxy variables are honoured by every HTTP client |

## 9. Layout

```
app/
  main.py            FastAPI app (4 endpoints + /health, Swagger at /docs)
  store.py           Redis job store + queue (BLMOVE claim, processing list, heartbeats, cancel flags, events, assets)
  worker.py          queue consumer; heartbeats; re-queues jobs whose worker died
  harness_runner.py  one DeepSeek Harness runtime per job; stop/timeout/nudge handling
  mcp_server.py      the agent's tools (MCP over stdio)
  openrouter.py      OpenRouter client: chat, Exa search, web_fetch, TTS, video jobs, images
  webpage.py         open_web_page: SSRF-safe direct fetch + text extraction, web_fetch fallback
  judge.py           GLM-5.3 Flash judges for clips and photos
  media.py           ffprobe/ffmpeg: duration sync, Ken Burns, xfade transitions, music bed, mux
  prompts.py         agent system prompt + judge prompts
harness/profiles/video-agent/   the stripped-down harness plugin tree
tests/               unit suites + offline end-to-end suite (see Tests)
samples/             three reference chemistry videos + their queries and job records
env.example          template for env.env (the OpenRouter key; env.env itself is never packaged)
data/                runtime output: jobs/<id>/ (assets, final.mp4, harness_events.jsonl, harness_stderr.log), dsh_home/
```

## Credits

The background music (`Cozy Study Beat.mp3`) was generated with [Suno](https://suno.com) and the narration voice sample with
[Fish Audio](https://fish.audio), both made for this project.

## License

The code is released under the MIT license, see [LICENSE](LICENSE). The music and voice files listed in Credits are not covered by it.

<!-- mcp-name: io.github.BryceOB13/cutscene -->
# cutscene

**Video editing for Claude Code, Codex and any MCP client.**

[Quickstart](#quickstart) · [Use it from your agent](#use-it-from-your-agent) · [Gallery](#gallery) · [Cost](#what-an-edit-costs-tokens-dollars-and-minutes) · [Exports](#exports) · [Limits](#limits-and-where-agents-fail) · [Docs](docs/README.md)

[![CI](https://github.com/BryceOB13/cutscene/actions/workflows/ci.yml/badge.svg)](https://github.com/BryceOB13/cutscene/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Platform: macOS and Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey)](.github/workflows/ci.yml)
[![Tests need no API keys](https://img.shields.io/badge/tests-no%20API%20keys-brightgreen)](.github/workflows/ci.yml)
[![MCP tools: 9 core, 12 in all](https://img.shields.io/badge/MCP%20tools-9%20core%2C%2012%20in%20all-blue)](#mcp-server-and-tools)

<p align="center">
  <img src="docs/assets/hero.gif" width="740"
       alt="Left: a contact sheet of fifteen labeled frames from seven studio clips and eight photos of people in printed sweatshirts and tees. Right: a seven-second vertical reel cut from six of them, one look every two beats, ending on a text card.">
</p>
<p align="center"><sub>
Left: the overview contact sheet the agent looked at instead of playing the footage, one of seven images it was handed. Right: the reel cutscene rendered from the edit list the agent wrote,
<a href="docs/assets/hero_edl.json">docs/assets/hero_edl.json</a>.<br>
GPT-6 Astra in Codex CLI 0.163.0, through the MCP server: 1,068,587 tokens (109,153 fresh input, 956,160 cached input, 3,274 output), $2.21 at list price, 2.7 minutes, 10 tool calls, every check passed.<br>
Changed by hand afterwards: the title, the two lines of text on the end card, and the path prefix. The full record is in <a href="docs/assets/agent_runs.json">docs/assets/agent_runs.json</a>, and the clips are in <a href="examples/media/">examples/media</a>.
</sub></p>

cutscene is an open-source, non-generative video and photo editor for coding agents. Your agent writes the edit as a JSON file, an edit decision list. cutscene checks that file before anything renders, renders it from your own footage with FFmpeg, measures the finished video, and reports what the edit cost in tokens, dollars and minutes.

Point your agent at a folder of clips and get back a vertical cut with music, captions, a logo and an end card, in every size you asked for. No frame, voice or music is generated, and cutscene uploads nothing.

| | |
|---|---|
| **What it does** | Probes your footage, transcribes it on your machine and makes contact sheets, so the agent reads small text and a few images instead of video. Validates the agent's `edl.json`. Renders it with FFmpeg. Runs 30 checks on the rendered files. Exports to OpenTimelineIO, Final Cut Pro 7 XML, SRT, VTT, Remotion and a CapCut handoff. |
| **Why not let the agent drive ffmpeg by hand** | The edit is a file you can read, diff and render again to the same frames. One call returns every problem in it, each with a value that would pass. Every output frame has a row naming the source frame it came from. The checks are code that measures the file. They do not take the agent's word. |
| **What it costs** | cutscene spends no tokens and has no account, credits or paid tier. Your agent is the paid part. cutscene's tool list is 1,692 tokens as a client receives it, and the run above handed the agent 2,154 tokens of results and 7 images in 10 calls. [What an edit costs](#what-an-edit-costs-tokens-dollars-and-minutes). |
| **Works with** | Claude Code and Codex: each finished a recorded edit through the MCP server on Nov 24, 2026 (Claude Code 2.1.331, Codex CLI 0.163.0). Any other MCP client over stdio. Every tool is also a CLI command, so an agent with a shell can use it without MCP. macOS and Linux. |
| **Will not do** | Generate or interpolate frames, voices or music. Drive Premiere, Resolve or CapCut. Judge taste. Upload anything. It is not a timeline app. [Limits](#limits-and-where-agents-fail). |

## Quickstart

No API key, no account, no tokens spent. You need [ffmpeg](https://ffmpeg.org) 6 or newer and [uv](https://docs.astral.sh/uv/) (`brew install ffmpeg uv`; on Debian or Ubuntu, `sudo apt-get install ffmpeg`, then install uv).

```sh
git clone https://github.com/BryceOB13/cutscene && cd cutscene
uv run cutscene demo
open out/demo/out/lineup_reel/lineup_reel_9x16.mp4        # Linux: xdg-open
```

The demo runs the calls an agent would make, on the sample media in [`examples/media`](examples/media/), with the edit lists in [`examples/demo`](examples/demo/). This is what it printed in a fresh copy of the repository on an Apple M4 Mac on Nov 24, 2026, after the install lines from uv and nine progress lines:

```text
probe               ok              0.18 s     537 tokens  16 media files (1 audio, 8 image, 7 video)
beat_grid           ok              0.84 s     217 tokens  125.0 BPM, 64 beats, first beat 0.004 s, bar 1.92 s
load_context        ok              0.06 s   1,489 tokens  example-studio@2026.11.23: brief of 1199 tokens, 13 style targets, 11 assets
contact_sheet       ok              0.44 s     179 tokens  7 tiles, 1564x448 px, about 896 image tokens
render lineup_reel  ok             26.29 s     222 tokens  1 file(s), 274 frames, 9.13 s, -14.0 LUFS, 7 of 7 cuts on the beat, provenance written, checks 27 of 31 passed
render ramp_reel    ok             25.28 s     219 tokens  1 file(s), 274 frames, 9.13 s, -14.0 LUFS, 5 of 5 cuts on the beat, provenance written, checks 23 of 31 passed
export srt          ok              0.06 s     149 tokens  1 file(s), 1 parts kept, 0 approximated, 2 dropped, reads back the same
export fcpxml       ok              0.39 s     196 tokens  3 file(s), 13 parts kept, 1 approximated, 4 dropped, reads back the same
estimate_cost       ok              0.04 s     123 tokens  range from 3 reference jobs (min, max), not a forecast: 2,245,000 to 10,951,000 tokens, $0.41 to $1.97
skipped: transcribe: no transcript fixture names a file of the set

tokens handed: 3,331
image tokens: 896
model tokens: 0 (no model runs in the demo)
profile: quality (quality_max)
elapsed: 32.0 s
result: ok
made:
  out/demo/out/.cache/sheets/4a25f7aaef6fca6a.png
  out/demo/out/lineup_reel/lineup_reel_9x16.mp4
  out/demo/out/.cache/sheets/b65ebd5c4d9d15ca.png
  out/demo/out/ramp_reel/ramp_reel_9x16.mp4
  out/demo/out/.cache/sheets/0fbc9ce304733b39.png
  out/demo/out/lineup_reel_export/srt/lineup_reel.srt
  out/demo/out/lineup_reel_export/fcpxml/lineup_reel.xml
  out/demo/out/lineup_reel_export/fcpxml/lineup_reel.srt
  out/demo/out/lineup_reel_export/fcpxml/lineup_reel_house.cube
  out/demo/calls.jsonl
call log: out/demo/calls.jsonl
```

A working run ends with `result: ok` and `model tokens: 0`, and the reel plays with its cuts on the beat. The checks that do not pass are soft style targets; all 18 hard checks pass on both reels. Each render folder also holds `provenance.csv`, `checks.json` and `receipt.json`. `uv run` installs the core packages only; `uv sync --all-extras` adds speech recognition, OpenTimelineIO, and the photo and reference extras. `cutscene doctor` reports what your machine can and cannot do. Python 3.10 or newer; macOS and Linux; Windows is untested. More in [docs/quickstart.md](docs/quickstart.md).

## Use it from your agent

cutscene is not on PyPI yet, so the server runs from your clone. `uv run --project` keeps your client's working folder, so relative paths in the agent's calls resolve inside your project.

### Edit video with Claude Code

```sh
claude mcp add cutscene -- uv run --project /path/to/cutscene cutscene mcp --root /path/to/footage --out /path/to/footage/out
```

### Edit video with Codex

In `~/.codex/config.toml`:

```toml
[mcp_servers.cutscene]
command = "uv"
args = ["run", "--project", "/path/to/cutscene", "cutscene", "mcp", "--root", "/path/to/footage", "--out", "/path/to/footage/out"]
startup_timeout_sec = 60
tool_timeout_sec = 900
```

By default Codex stops a server that takes more than 10 seconds to start and a call that takes more than 60. A final 1080x1920 render took 41 seconds over MCP in our measurements and the first `uv run` in a new clone installs packages, so raise both.

### Any other MCP client

Claude Desktop (`claude_desktop_config.json`), Cursor (`.cursor/mcp.json`) and other clients that read the standard block:

```json
{
  "mcpServers": {
    "cutscene": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/cutscene", "cutscene", "mcp",
               "--root", "/path/to/footage", "--out", "/path/to/footage/out"]
    }
  }
}
```

The server speaks MCP over stdio through the official Python SDK. We ran it with Claude Code, Codex and the SDK's own client. Other clients use the same block but were not run by us.

### A first prompt

```text
Use the cutscene tools. Cut a 15-second vertical reel from the clips in this folder to the
music in audio/, with every cut on the beat. Probe first, look at one contact sheet instead
of whole clips, write edl.json, render a draft, fix what the checks report, then render the
final. Tell me where the files are.
```

The agent should call `probe`, `beat_grid` and `contact_sheet`, write `edl.json`, call `render` once or twice, and finish with file paths. Two recorded sessions on the sample media, both to the brief "cut a short vertical reel on the beat":

| | Codex | Claude Code |
|---|---|---|
| Model | GPT-6 Astra | Claude Opus 5.5 |
| Client | Codex CLI 0.163.0 | Claude Code 2.1.331 |
| cutscene calls | 10: `probe`, `beat_grid`, `transcribe`, 5 `contact_sheet`, 2 `render` | 9: `probe`, `beat_grid`, `contact_sheet`, 2 `render`, `run_checks`, and 3 refused calls |
| Tokens | 1,068,587 | 1,258,359 |
| By type | 109,153 fresh input, 956,160 cached input, 3,274 output | 38 fresh input, 101,480 cache write, 1,146,430 cache read, 10,411 output |
| List price | $2.21 | $1.25 |
| Minutes | 2.7 | 2.3 |
| Result | 6.7 s, 6 of 6 cuts on the beat, 19 of 19 checks | 7.2 s, 6 of 6 cuts on the beat, 18 of 18 checks |

One run each, on different setups: the Codex run was started by `cutscene bench run` in a fenced folder, and the Claude Code run by `claude -p` with an MCP config file like the block above and the person's own plugins loaded. They show that both clients work and what a session costs. They do not compare the models. The three refused calls came from starting that server with `uv --directory`, which moves its working folder to the clone. `uv run --project` avoids that: a Codex CLI session with the block above resolved `footage/clips` inside the project on the first call. Details: [docs/assets/agent_runs.json](docs/assets/agent_runs.json) and [docs/mcp.md](docs/mcp.md).

### MCP server and tools

| Tool | What it does |
|---|---|
| `probe` | Read duration, frame rate, size, rotation and HDR tags of media files, as one table. |
| `transcribe` | Transcribe speech on this machine and return packed text with times. |
| `contact_sheet` | Make one image of labeled frames from one or more videos. |
| `beat_grid` | Find a music track's tempo and beat times. |
| `load_context` | Get a context pack's brief: house rules, style targets and licensed assets. |
| `validate_edl` | Check an edit list before rendering. Every error comes back at once, each with a fix. |
| `render` | Render an edit list to video files with a provenance row per frame. One call can validate, render, run the checks and return a review sheet. |
| `run_checks` | Run delivery, content and brief checks on rendered files and list what failed. |
| `export` | Export an edit list to another format and report what was approximated or dropped. |
| `estimate_cost` | With `--tools all`: estimate tokens, dollars and minutes for an edit before running it. |
| `reference_analyze` | With `--tools all`: measure a reference video's edit style. |
| `style_match` | With `--tools all`: score how closely a rendered edit matches a measured style. |

- The nine core tools are 1,692 tokens as a client receives them, and 2,560 with output schemas. All twelve are 2,950. A test fails the build if the core list passes 2,600 tokens or any one tool passes 450 ([tests/test_tool_budget.py](tests/test_tool_budget.py)).
- The edl/1 schema is a resource the agent reads once (`cutscene://schema/edl/1`), not part of every tool definition.
- Token counts use `o200k_base`. Claude's own count of the same text ran a median 1.34 times higher in our transcripts.
- The server reads only inside the `--root` folders, writes only inside `--out`, refuses links that point outside, and runs no shell commands. cutscene uploads nothing. Your agent sends what it reads (transcript text and contact-sheet images) to its model provider.

## What you get

- **The edit is a file.** `edl/1` is a JSON format with a published schema: `cutscene schema edl` prints it and [docs/edl.md](docs/edl.md) explains it. Every feature of the format is rendered, and a test fails if the schema gains one without a renderer.
- **Problems come back before the render, all at once.** The validator checks the schema, its own rules and the task's rules in one pass. An edit list with 18 planted mistakes came back with 17 errors in one call, each with a value that would pass; the 18th depended on one of them. The suite holds more than 60 invalid edit lists in [tests/fixtures/invalid](tests/fixtures/invalid/).
- **The same file gives the same frames.** Rendering the same edit list twice gives identical decoded frames, checked in CI on Linux and macOS. To see it, render twice and compare `ffmpeg -i FILE -f framemd5 -`.
- **Every output frame has a receipt.** `provenance.csv` has one row per frame. The render is decoded afterwards, and frame count, rows and plan must match.
- **Checks run on the files.** 30 checks, from container and loudness to caption sync and logo persistence, plus 14 for photo posts: [docs/checks.md](docs/checks.md).
- **Exports say what they drop.** Each export is read back after it is written and lists what was kept, approximated or dropped.
- **Cost is counted per edit.** Tokens by type, list-price dollars and minutes, read from Claude Code and Codex transcripts at a dated price snapshot in [prices/](prices/).

## Gallery

<table>
<tr>
<td align="center"><img src="docs/assets/gallery_lineup.gif" width="216" alt="A vertical reel that cuts on the beat between seven shots of people in printed sweatshirts and tees in a white studio, with a short caption on each shot and a text card at the end."></td>
<td align="center"><img src="docs/assets/gallery_ramp.gif" width="216" alt="A vertical reel in which studio shots slow down and speed up, each change landing on the beat, ending on a text card."></td>
<td align="center"><img src="docs/assets/gallery_grade.gif" width="420" alt="One wide shot split down the middle: the left half is flat grey camera log, the right half is the same frames graded, with a label on each half."></td>
</tr>
<tr>
<td valign="top"><b>Beat-cut reel.</b> Eight segments on a 125 BPM beat: five clips, a photo, a half-speed shot from 59.94 fps footage and an end card, with captions and a logo. 7 of 7 cuts on the beat, 18 of 18 hard checks. <a href="examples/demo/lineup_reel.json">examples/demo/lineup_reel.json</a></td>
<td valign="top"><b>Speed-ramp reel.</b> Speed curves scaled so each cut lands on the beat. Only the 59.94 fps clip goes below real time, so every slowed frame is a camera frame. 5 of 5 cuts on the beat, 18 of 18 hard checks. <a href="examples/demo/ramp_reel.json">examples/demo/ramp_reel.json</a></td>
<td valign="top"><b>Grade before and after.</b> One render: the camera-log clip on the left, the same frames through a log-to-Rec.709 LUT at +1 EV on the right. 18 of 18 checks. <a href="docs/assets/grade_match/edl.json">docs/assets/grade_match/edl.json</a></td>
</tr>
<tr>
<td colspan="3" align="center"><img src="docs/assets/gallery_carousel.jpg" width="820" alt="Six portrait photos in a row from one studio shoot, front and back views of printed sweatshirts, all cropped to the same shape and graded alike."></td>
</tr>
<tr>
<td colspan="3"><b>Photo carousel.</b> Six photos cropped to 4:5 at 1080x1350 under one grade, with alt text and a caption in the file. 11 of 13 checks; the other two are soft: the post has no written report, and the person-box check is skipped until a face model is installed. <a href="examples/demo/carousel.json">examples/demo/carousel.json</a></td>
</tr>
</table>

`cutscene demo` renders the two reels. Both also fail soft style targets (4 and 5 of 31 checks): the example pack's style was measured from a different kind of edit. How every picture on this page was made, command by command, is in [docs/assets/README.md](docs/assets/README.md). The media license is in [LICENSE-MEDIA.md](LICENSE-MEDIA.md).

## Measured on real footage

No model ran in these measurements. They are cutscene's own tools on real footage, with the method beside each number. Machine: an Apple M4 Mac with 24 GB, Nov 23 and 24, 2026.

| What | Result | How it was measured |
|---|---|---|
| A beat-cut fashion reel | 28 of 30 checks pass, and the two failures are true | A 14.7 s reel in two sizes. The instrumental is clipped at its source (18,009 full-scale samples), and 163 flattened crests survive mastering. |
| Cuts on the beat | 8 of 8 within 11 ms | Cut times in the render against the measured beat grid. |
| A talking-head cut from one phone clip | Three passes; the third passes all 38 hard checks | The first pass failed four hard checks, all from the edit: two cuts too close to words, a cut into a word that clicked at 18.4 dB, and captions off by 0.185 s. |
| Word timing | Median error 13.5 ms, against 252.5 ms for the recognizer's own times | An independent onset scan, 10 phrase starts. cutscene moves each word edge onto the audio. |
| Beat grids | 90.0 and 108.0 BPM, every beat within 2.26 ms | Two instrumentals against a hand reading. On 60 tracks whose names state their tempo, with the name ignored, the tempo step read 53 exactly, 3 at half and 4 at two thirds. |
| Clipping below full scale | 131 flattened crests on a clip a peak meter called clean at -4.9 dBFS | None found on three clean finished videos or on 12 limiter-mastered test files. |
| The audio master | -14 LUFS, true peak under -1 dBTP after AAC encoding, music a median 16.2 dB under the voice | A 26 s voice-and-music mix with 12 dB ducking, 89 speech regions (minimum 7.1 dB). On a music-only reel the default AAC coder overshot the ceiling by more than 4 dB; the renderer now measures the encoded audio and switches coder when it does. |
| Frame provenance | The named source frame was the closest match in 10 of 10 samples, by at least 1 dB | PSNR against the neighbouring source frames, on 4K HLG phone video and on a beat-cut reel. |
| A delivered cut with no edit list | Two of four reviewer complaints found, two missed | Found: 1.72 s of room sound before the first word (1.735 s by hand) and the logo missing from all 59 sampled frames. Missed: caption quality and room noise. |
| Reading footage | 43 camera files (65 minutes) in 2,599 tokens | Default `ffprobe` output for the same files is 40,682 tokens. A shell agent that scripts `ffprobe -show_entries -of csv` reads about as little; cutscene makes the compact form the default. |

Wall times in this repository's records were taken on a machine that was running other jobs, so they are upper bounds. The full method for each row is in [docs/benchmark.md](docs/benchmark.md) and [docs/checks.md](docs/checks.md).

## What an edit costs: tokens, dollars and minutes

cutscene itself spends nothing. The agent is the paid part. The figures below are list prices times token counts, not invoices; on a subscription they are the API-equivalent cost.

**A baseline, before cutscene.** One agent cutting a 30 s talking-head intro from five clips (Claude Opus 5.5 in Claude Code, with a shell and ffmpeg, before cutscene existed): 35.1M tokens, $12.61 at list price, 48 minutes, 120 turns.

| Token type | Tokens | List dollars |
|---|---|---|
| Cache reads | 34,520,454 | $6.90 |
| Cache writes (5-minute) | 435,237 | $2.18 |
| Fresh input | 256 | $0.001 |
| Output, 103,321 of it thinking | 176,597 | $3.53 |
| Total | 35,132,544 | $12.61 |

- Cache reads were 98.3% of the tokens and 55% of the dollars. Cost followed turns times the context re-read on each turn (about 291,000 tokens here), not the length of the answers.
- In that run the system prompt and tool definitions the client loaded were 37% of all tokens. cutscene's own tool list is 1,692 tokens.
- Four checking agents on that cut cost $11.62 more (92% of the edit's dollars, 71% of its tokens) and missed the problems a person saw on first viewing. Those standards are code checks in cutscene now.
- Cutting 22 short clips from one shoot in one job (Codex, three GPT-6 models, with a shell and ffmpeg, before cutscene): 37.8M tokens and $35.79 at list, about 1.7M tokens and $1.63 per clip. This is not a controlled comparison with the cut above.

**With cutscene.** The two recorded sessions in [Use it from your agent](#a-first-prompt) cost $2.21 and $1.25 for a 7-second beat-cut reel. That is a smaller task than the baseline, so the two are not a comparison, and this repository makes no claim that cutscene lowers cost. The experiment that would measure it is described in [docs/benchmark.md](docs/benchmark.md).

**Before you run.** `cutscene estimate` prints a labeled range, and says when it is not a forecast:

```console
$ uv run cutscene estimate --model gpt-6-astra --harness codex --task lineup_reel --variant mcp --compact -q
{"status":"ok","result":{"basis":"reference_range","label":"range from 3 reference jobs (min, max), not a forecast","runs":3,"total_tokens":{"low":1721000.0,"high":8393000.0},"list_usd":{"low":2.41,"high":11.66},"minutes":{"low":2.4,"high":11.5},"price_snapshot":"2026-11-24","notes":["minutes from one timed job: 35.1M tokens in 48.2 min","long-context surcharges not included"]},"elapsed_ms":218}
```

The recorded Codex run came in under that range: 1.07M tokens and $2.21.

**Profiles.** `--profile lean`, `quality` (the default) or `max` sets how much the agent is handed: the size of contact sheets, how much transcript, how much check detail, how many fix rounds. The agent guide is 427, 458 and 500 tokens under the three. [docs/profiles.md](docs/profiles.md).

**Counting.** Claude Code writes one response's usage on several rows: summing rows reported 62.2M cache reads for a run that had 34.5M, so cutscene deduplicates by message and request id. Codex runs are priced at the short-context tier. [docs/cost.md](docs/cost.md).

## How it works

```text
  footage, photos, music
          |
          v
  probe, transcribe, contact_sheet, beat_grid     small text and a few images for the agent
          |
          v
  the agent writes edl.json  <------------------+
          |                                     |
          v                                     |  every problem, each with a fix
  validate  ------------------------------------+
          |                                     |
          v                                     |
  render with FFmpeg                            |
     video files, provenance.csv, receipt.json  |
          |                                     |
          v                                     |
  checks measure the files  --------------------+
          |
          v
  export: OpenTimelineIO, FCP 7 XML, SRT, VTT, Remotion, CapCut handoff
```

The edit list behind the hero, shortened. The whole file is [docs/assets/hero_edl.json](docs/assets/hero_edl.json):

```jsonc
{
  "schema": "edl/1",
  "title": "Lineup reel",
  "timeline": { "fps": "30/1", "width": 360, "height": 640, "background": "#171916" },
  "renditions": [{ "id": "9x16", "width": 360, "height": 640 }],
  "sources": {
    "black": { "path": "examples/media/clips/hand_on_hip.mp4" },
    "white": { "path": "examples/media/photos/look_04.jpg" }
    // four more sources
  },
  "video": [
    { "id": "black", "kind": "clip", "source": "black", "in": 0.8, "out": 1.7667, "duration": 0.9666666666666667,
      "crop": [450, 0, 342, 608], "audio": "none",
      "reason": "Open on the confident hand-on-hip pose, black sweatshirt graphic clear and elbow inside crop." },
    { "id": "white", "kind": "still", "source": "white", "duration": 0.9666666666666667,
      "crop": [140, 0, 760, 1350],
      "reason": "White sweatshirt front: direct gaze and balanced pose, distinct light look." },
    // four more looks
    { "id": "endcard", "kind": "card", "duration": 0.9666666666666667, "text": "Six looks", "sub": "Cut on the beat",
      "ink": "#F5F3EC", "ground": "#252923",
      "reason": "Short brand sign-off after a six-frame dip, held for two beats." }
  ],
  "transitions": [{ "into": "endcard", "kind": "dip", "duration": 0.2, "color": "#000000" }],
  "audio": {
    "music": { "file": "examples/media/audio/beat_125bpm.m4a", "in": 3.364, "gain_db": 0, "fade_out": 0.15,
               "reason": "Start on the loud bar; half-bar changes every two beats." },
    "master": { "lufs": -14, "true_peak_db": -1.2 }
  }
}
```

A crop of a 16:9 clip is `[x, y, width, height]` in source pixels: 342 by 608 is the 9:16 window of a 1080x608 clip. Copy the file, change one crop to an odd number, and the validator answers before anything renders:

```console
$ uv run cutscene validate out/my_edl.json --spec lineup_reel > /dev/null
cutscene validate: ok (301 ms)
  ok: no
  errors: 1
  error /video/2/crop crop_even_for_420: crop [369, 0, 342, 608] is not all even whole numbers, which 4:2:0 video needs Fix: set crop to [368, 0, 342, 608]
```

Render the real file and every output frame gets a row. The first clip ends at frame 28, the photo starts at 29, and the card holds to frame 201:

```console
$ uv run cutscene render docs/assets/hero_edl.json --out-dir out/hero --no-draft
$ uv run cutscene check out/hero --task lineup_reel
$ sed -n '1p;2p;30p;31p;203p' out/hero/provenance.csv
out_frame,rendition,kind,source_id,source_frame,transform_id
0,9x16,clip,black,24,t18bf33e
28,9x16,clip,black,51,t18bf33e
29,9x16,still,white,0,t3af0a58
201,9x16,card,endcard,0,t7ab6fba
```

Three properties, each one you can test:

1. **The same file, the same frames.** Render twice and compare `framemd5` output.
2. **A row per frame.** `provenance.csv` has as many rows as the video has frames, and the render fails if it does not.
3. **Checks do not trust the edit list.** `cutscene check` decodes the files and measures them: loudness, true peak, black, freezes, cuts against the beat grid.

More: [docs/edl.md](docs/edl.md), [docs/architecture.md](docs/architecture.md), [examples/](examples/), [schema/edl-1.schema.json](schema/edl-1.schema.json).

## Exports

`cutscene export edl.json --target NAME --out-dir out/export`. Each export is read back after it is written.

| Target | `--target` | How it was checked |
|---|---|---|
| SRT and VTT captions | `srt`, `vtt` | Read back. 80 caption files written by another tool also parse, into 266 cues with no failures. |
| OpenTimelineIO | `otio` | Read back: 300 of 300 frames and 17 of 17 source ranges. Needs the `otio` extra (`uv sync --extra otio`). |
| Final Cut Pro 7 XML | `fcpxml` | Read back: 60 of 60 crops within 1 px. |
| Remotion project | `remotion` | Rendered in CI with node 20. Its frames match cutscene's own render at 39.5 dB mean PSNR (10 frames). |
| CapCut handoff | `capcut` | One file per segment, each with exactly the frame count in the plan, plus an SRT and a cut list. |

- OpenTimelineIO carries no crop, zoom or position. Use the Final Cut Pro 7 XML for those.
- Exports are one-way. cutscene does not read your changes back.
- These files were checked by reading them back with cutscene. No import into Premiere, Resolve or CapCut has been recorded yet.
- The CapCut draft writer is experimental and refuses until a CapCut version has a recorded manual import; today none has.
- Remotion has its own license, separate from cutscene's. Read it before you use the exported project.

Per target, what is kept, approximated and dropped: [docs/export.md](docs/export.md).

## How it differs

Each cell about another project is from that project's README as read on Nov 24, 2026.

| | cutscene | An agent with a shell and ffmpeg | [video-use](https://github.com/browser-use/video-use) | [HyperFrames](https://github.com/heygen-com/hyperframes) | [editly](https://github.com/mifi/editly) | [auto-editor](https://github.com/WyattBlue/auto-editor) |
|---|---|---|---|---|---|---|
| What it is | An MCP server and CLI that an agent calls | The agent's own commands | An agent skill | A composition renderer with agent skills | A command-line renderer | A command-line editor that cuts by analysis |
| What gets written | A typed edit list, validated before the render | Shell commands | A final MP4 | HTML, CSS and JavaScript compositions | A JSON5 or JSON spec | Flags on a command |
| Where pixels come from | Your footage | Your footage | Your footage | Composed graphics | Your footage | Your footage |
| Trace from output frame to source frame | A row per frame | None | Not in its README | Not in its README | Not in its README | Not in its README |
| Leaves in an editor format | OTIO, FCP 7 XML, SRT, VTT, Remotion, CapCut handoff | Whatever the agent scripts | Not in its README | Not in its README | Not in its README | Premiere, Resolve, Final Cut Pro, ShotCut, Kdenlive |
| Reports agent tokens and dollars per edit | Yes | No | Not in its README | Not in its README | No agent involved | No agent involved |
| Needs | An agent and ffmpeg | An agent and ffmpeg | An agent and a paid speech API key | Chrome and FFmpeg | Node and ffmpeg | No agent |
| Stronger than cutscene at | | No install, and anything ffmpeg can do | A self-check loop with retries, notes kept between sessions, far more users | Motion graphics, and a desktop app | A simple spec with years of use | Cutting silence with no agent at all, and more editor targets |

## Your footage, your style

```sh
uv sync --all-extras                                            # once: speech recognition and the other extras
uv run cutscene probe ~/Footage/shoot                           # one table for the whole folder
uv run cutscene transcribe ~/Footage/shoot                      # on your machine; nothing is uploaded
uv run cutscene sheet ~/Footage/shoot/a.mov ~/Footage/shoot/b.mov
uv run cutscene context example-studio --task talking_head      # the brief an agent would get
```

- **Context packs.** A pack is a folder with brand colors, a logo, caption styles, a grade, sound effects, end cards and house rules. cutscene turns it into a brief cut to the token budget you give it, and into checks. Copy [packs/example-studio](packs/example-studio/) to start your own. [docs/packs.md](docs/packs.md).
- **Style from finished edits.** Importing two finished edits gave a style with n = 2 per target, for example 21.75 +/- 4 characters per caption line. Importing the same file again changes nothing.
- **Reference edits.** `cutscene reference FILE` measures a finished video you have the right to use into style targets (shots, transitions, captions, color, loudness, tempo), and `cutscene style-match` scores a render against them. On a 30 s finished reel it found 39 shots and 130.1 BPM, and one demo edit moved from a score of 0.433 to 0.871 after it was recut toward the targets. Nothing is copied from the reference, and cutscene does not download videos. [docs/reference-edits.md](docs/reference-edits.md).
- **Photo carousels.** `cutscene photo validate`, `render` and `check` do the same loop for a `post/1` file. [docs/photo.md](docs/photo.md).
- **Run your own agents on your own footage.** `cutscene bench prep`, `run`, `review` and `report` freeze a footage set, run a task with a model, build a blind review page and write the tables. The `oracle`, `mock`, `broken` and `auto-editor` adapters need no key, so the whole loop runs offline. [docs/benchmark.md](docs/benchmark.md).

## Limits and where agents fail

Limits:

- No timeline app, no mobile app, no Windows build. A CLI and an MCP server for macOS and Linux.
- Does not generate or interpolate frames, voices or music.
- Does not drive Premiere, Resolve or CapCut. It writes files and does not read your changes back.
- Does not judge taste. The checks catch a broken file, not a dull cut.
- A language model plans the edit and reads your transcript, so a contract that bans AI at any step is not satisfied.
- Dollar figures are list prices times token counts.
- Samples are small. Read the counts. This release has no comparison between models.
- HDR sources are converted to SDR.
- Without an edit list, an intended still frame reads as a freeze. No check measures room noise yet, and burned-in captions are not read from files that have no edit list.
- A draft renders at half size, and the `size` check then fails on it by design. Both recorded agents read that correctly; a weaker one may not.
- The sample media has no speech, so the demo skips `transcribe`, and its captions are written by hand in the edit list.

Where agents fail. Each of these happened, and each changed the code:

- **A cut that passed every file check was rejected on first viewing.** It opened on 1.7 s of room sound, and the brief never stated the standard the reviewer applied. The standard is in the brief and in the checks now (`speech_at_start`).
- **The recognizer put a first word 0.48 s before the speech started.** Word edges come from the signal now.
- **A peak meter passed clipped audio.** The clip peaked at -4.9 dBFS with 131 flattened crests. `no_clipping` looks for flat tops, not only full-scale samples.
- **Four checking agents missed what a person caught.** They cost 92% of the edit's dollars. Those standards are code now.
- **An agent reported files that were not there.** It listed files as present that were cloud placeholders, and a progress log claimed a passing selftest that failed 10 of 16 checks on a stock ffmpeg. The harness reruns every check itself and trusts no agent's report.
- **Agents edited without seeing frames while a readiness ping said vision worked.** The ping now requires a real image-tool call.
- **The checks themselves had five bugs that only real footage showed**: `music_under_voice` read its windows 200 ms late, `joins_clean` failed every beat-cut reel, `logo_persistent` missed a small logo, `provenance` failed on a graded reel, and `caption_sync` read falsely late. Each has a regression test.
- **An agent patched cutscene to get its work done (Nov 24, 2026).** A fenced Claude Code run started with no MCP server connected, and inside the client's sandbox ffmpeg could not write to a file handed over as a descriptor. The agent wrote a launcher that replaced two of cutscene's functions at run time and rendered through it. The edit still passed 19 of 19 checks, because the harness renders and checks the edit list itself. Both causes are open defects, recorded in [docs/assets/agent_runs.json](docs/assets/agent_runs.json).
- **Agents put words on screen that nobody gave them.** Both agents in the bench runs read the print on the clothing and wrote it onto the end card. The hero's card text was replaced by hand. If the words matter, put them in the brief.
- **The recognizer heard words in music.** `transcribe` on the instrumental returned 15 words that nobody said. The result flagged them as low confidence, and the agent ignored them.

The long form is [docs/failures.md](docs/failures.md).

## FAQ

<details>
<summary>How is this different from giving Claude Code or Codex ffmpeg?</summary>

With ffmpeg alone the edit lives in shell history. With cutscene it is one file that is validated before the render, rendered to the same frames every time, traced frame by frame to its sources, and measured by checks that do not rely on the agent's report. An agent with a shell still works: every tool is a CLI command.
</details>

<details>
<summary>What does an edit cost, and will my plan cover it?</summary>

cutscene has no account, credits or paid tier, and spends no tokens. The agent's cost depends on the model, the client and how many turns it takes. Two recorded 7-second reels cost $2.21 and $1.25 at list price. `cutscene estimate` prints a range before a run, and each bench run records tokens by type. Whether a subscription covers a job depends on your plan's limits, which cutscene cannot see.
</details>

<details>
<summary>Does my footage leave my machine?</summary>

cutscene uploads nothing, and transcription runs locally. Your agent sends what it reads to its model provider: transcript text and contact-sheet images.
</details>

<details>
<summary>Which formats can I export?</summary>

OpenTimelineIO, Final Cut Pro 7 XML, SRT, VTT, a Remotion project and a CapCut handoff of one file per segment. Each is read back by cutscene after it is written. Imports into the editing apps have not been recorded yet.
</details>

<details>
<summary>Can the agent watch the video?</summary>

No. It reads a transcript and looks at contact sheets, and cutscene measures the render. A review sheet of the finished cut comes back with the render result.
</details>

<details>
<summary>If I run it twice, do I get the same video?</summary>

From the same edit file, the same frames. From the same prompt, no: the agent may write a different edit.
</details>

More in [docs/faq.md](docs/faq.md).

## Docs

| Page | What it answers |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | Install, `cutscene doctor`, the demo, a first edit on your own folder |
| [docs/mcp.md](docs/mcp.md) | Client setup, server flags, resources, every tool's inputs and outputs |
| [docs/edl.md](docs/edl.md) | The edl/1 reference: every field, the anchors, the validator's rules |
| [docs/checks.md](docs/checks.md) | Every check: what it measures, its threshold, hard or soft |
| [docs/export.md](docs/export.md) | Per target: what is kept, approximated and dropped |
| [docs/packs.md](docs/packs.md) | Context packs, caption styles, style targets |
| [docs/cost.md](docs/cost.md) and [docs/profiles.md](docs/profiles.md) | How cost is counted, and how results stay small |
| [docs/benchmark.md](docs/benchmark.md) | Tasks, adapters, blind review, running it on your footage |
| [docs/failures.md](docs/failures.md) | Where agents fail, in full |
| [docs/internals/contracts.md](docs/internals/contracts.md) | Every module's public functions, error codes and check names |

## Contributing

Add a task, an adapter or a check: [CONTRIBUTING.md](CONTRIBUTING.md) says how, and [AGENTS.md](AGENTS.md) is the guide for coding agents working in this repository. `make check` and `make test` must pass. A feature is absent from this README until it is built and measured. To report a security problem, see [SECURITY.md](SECURITY.md).

## License

The code is MIT: [LICENSE](LICENSE).

The sample media in `examples/media/` and the pictures in `docs/assets/` made from it are not MIT. They belong to Bryce Bailey and are licensed CC BY-NC-ND 4.0: [LICENSE-MEDIA.md](LICENSE-MEDIA.md). You may run the examples and edit the files on your own machine. You may not use them commercially or share edited versions.

## Acknowledgments

cutscene stands on [FFmpeg](https://ffmpeg.org), [OpenTimelineIO](https://github.com/AcademySoftwareFoundation/OpenTimelineIO), [mlx-whisper](https://github.com/ml-explore/mlx-examples) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper), the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), [Remotion](https://www.remotion.dev) for one export target, and [uv](https://docs.astral.sh/uv/). The idea of a JSON spec you can read beside its output is [editly](https://github.com/mifi/editly)'s. The benchmark can write its tasks as Harbor task folders, and auto-editor is one of its key-less adapters.

It was written with coding agents under human review, against the module contracts in [docs/internals/contracts.md](docs/internals/contracts.md).

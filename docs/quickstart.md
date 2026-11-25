# Quickstart

This page gets cutscene running from a clone, shows what the demo does, and walks through a first edit on a folder of your own clips with the CLI. To drive the same tools from Claude Code, Codex or another MCP client, read [mcp.md](mcp.md) next.

## Requirements

- macOS or Linux. Windows is untested.
- Python 3.10 or newer.
- ffmpeg and ffprobe on `PATH`, built with libx264, aac, ffv1, png, overlay, lut3d, loudnorm, ebur128 and sidechaincompress. Homebrew's and Ubuntu's builds have all of them; `cutscene doctor` checks.
- [uv](https://docs.astral.sh/uv/).

```
brew install ffmpeg uv                     # macOS
sudo apt-get install ffmpeg                # Debian or Ubuntu; then install uv from its site
```

## Install from a clone

cutscene has no PyPI release yet, so it runs from a checkout:

```
git clone https://github.com/BryceOB13/cutscene
cd cutscene
uv sync --extra mcp --extra otio
uv run cutscene doctor
```

`doctor` prints one line per capability and ends with `Ready.` when the required ones are present. Rows marked `--` are optional: speech recognition engines, Chrome for HTML card templates, node for the Remotion export, and the extras below. Its fix lines say `pip install 'cutscene[...]'`; from a clone, the same extra is `uv sync --extra ...`.

| Extra | Adds |
|---|---|
| `mcp` | the MCP server, `cutscene mcp` |
| `otio` | OpenTimelineIO export |
| `asr-mlx` | speech recognition with mlx-whisper on Apple silicon |
| `asr` | speech recognition with faster-whisper on any platform |
| `reference` | reference-edit analysis (OpenCV) |
| `photo` | HEIC and raw photos |
| `dev` | the test and lint tools |

`uv sync --all-extras` installs everything. Speech recognition downloads model weights the first time it runs; `cutscene doctor` says which weights are on disk.

## Run the demo

```
uv run cutscene demo
```

The demo runs the editing loop an agent would run, through the same tool registry an agent calls, on the sample set in `examples/media/` (7 clips, 8 photos and one 125 BPM instrumental from a staged studio shoot, under its own media license, `LICENSE-MEDIA.md`): probe, beat grid, the example context pack's brief, one contact sheet of every clip, then for each edit in `examples/demo/` a render that validates, renders and runs the checks in one call, then three exports and a cost estimate. No model runs and nothing goes over the network.

Output of one run, from a fresh clone on Nov 24, 2026 (Apple M4, macOS 26.5.1, ffmpeg 8.1, load average 8):

```
probe               ok              0.18 s     527 tokens  16 media files (1 audio, 8 image, 7 video)
beat_grid           ok              0.87 s     217 tokens  125.0 BPM, 64 beats, first beat 0.004 s, bar 1.92 s
load_context        ok              0.06 s   1,489 tokens  example-studio@2026.11.23: brief of 1190 tokens, 13 style targets, 9 assets
contact_sheet       ok              0.33 s     178 tokens  7 tiles, 1564x448 px, about 896 image tokens
render lineup_reel  ok             11.09 s     216 tokens  1 file(s), 230 frames, 7.67 s, -14.1 LUFS, 9 of 9 cuts on the beat, provenance written, checks 17 of 17 passed
render ramp_reel    ok             10.89 s     217 tokens  1 file(s), 230 frames, 7.67 s, -14.1 LUFS, 3 of 3 cuts on the beat, provenance written, checks 17 of 17 passed
export srt          ok              0.06 s     138 tokens  1 file(s), 1 parts kept, 0 approximated, 2 dropped, reads back the same
export fcpxml       ok              0.10 s     141 tokens  2 file(s), 6 parts kept, 0 approximated, 2 dropped, reads back the same
export otio         ok              0.66 s     182 tokens  2 file(s), 4 parts kept, 0 approximated, 4 dropped, reads back the same
estimate_cost       ok              0.04 s     123 tokens  range from 3 reference jobs (min, max), not a forecast: 1,885,000 to 9,193,000 tokens, $0.35 to $1.65
skipped: transcribe: no transcript fixture names a file of the set

tokens handed: 3,428
image tokens: 896
model tokens: 0 (no model runs in the demo)
profile: quality (quality_max)
elapsed: 14.1 s
result: ok
```

The token column is the size of each result as an agent would receive it, counted with `o200k_base`. The sample set has no speech, so the demo skips transcription. A working run ends with `result: ok`, and the `made:` list after it names every file. Open the renders:

```
open out/demo/out/lineup_reel        # Linux: xdg-open out/demo/out/lineup_reel
```

`out/demo/calls.jsonl` holds every tool call and its result. A second run reuses `out/demo`; `--out` picks another folder, and the demo refuses a folder that holds files it did not make.

## A first edit on your own footage

The CLI's default configuration makes the working directory the one footage folder cutscene may read and `./out` the one folder it may write. So the simplest setup is to run cutscene from inside your footage folder, pointing `uv` at the clone with `--project`:

```
cd ~/Footage/shoot
alias cutscene='uv run --project ~/cutscene cutscene'      # where you cloned it
```

Every command prints one JSON result on stdout. The outputs below are from a folder holding three clips and one instrumental from the sample set.

**1. Read the footage.** One `probe` call reads every file in a folder:

```
cutscene probe .
```

```json
{"status":"ok","result":{"count":4,"columns":["path","kind","duration_s","fps","width","height","rotation","hdr","audio"],"rows":[["back_print.mp4","video",4.004,"30000/1001",1080,608,0,null,false],["beat_125bpm.m4a","audio",30.72,null,null,null,null,null,true],["hold_front.mp4","video",3.203,"30000/1001",1080,608,0,null,false],["pair_hold.mp4","video",3.403,"30000/1001",1080,608,0,null,false]],"detail":"out/.cache/probe/b64680bb7dc5c59b.json"},"elapsed_ms":57}
```

**2. Look at it.** A contact sheet puts time-stamped frames of many clips in one image, with its cost in image tokens:

```
cutscene sheet *.mp4
```

```json
{"status":"ok","result":{"png":"out/.cache/sheets/c77372f8b7fbcba9.png","width":1564,"height":298,"cols":3,"times":[2.002,1.602,1.702],"files":["back_print.mp4","hold_front.mp4","pair_hold.mp4"],"file_of":[0,1,2],"image_tokens":{"anthropic":616,"openai":588}},"elapsed_ms":223}
```

For clips with speech, `cutscene transcribe *.mov` returns phrase lines with start and end times, recognized on this machine. Nothing is uploaded.

**3. Find the beat.**

```
cutscene beats beat_125bpm.m4a
```

```
125 BPM: one beat is 0.4800 s, 4 beats to the bar, one bar is 1.920 s.
The tempo is steady: beat k is at 0.004 + k * 0.48000 s, k from 0.
64 beats from 0.004 s to 30.244 s of a 30.72 s track.
```

(Those are the first lines of the result's `summary` field; the full beat list is in the file its `beats` field names.)

**4. Write the edit.** Three clips of four beats each (1.92 s at 125 BPM), cropped to a 9:16 window of the 16:9 frame, then an end card, over the music. Save it as `edl.json`:

```json
{
  "schema": "edl/1",
  "title": "First cut",
  "timeline": { "fps": "30/1", "width": 360, "height": 640 },
  "renditions": [{ "id": "9x16", "width": 360, "height": 640 }],
  "sources": {
    "front": { "path": "hold_front.mp4" },
    "pair": { "path": "pair_hold.mp4" },
    "back": { "path": "back_print.mp4" }
  },
  "video": [
    { "id": "v1", "kind": "clip", "source": "front", "in": 0.5, "out": 2.42,
      "crop": [358, 0, 342, 608], "audio": "none", "reason": "Opens square to the camera." },
    { "id": "v2", "kind": "clip", "source": "pair", "in": 0.6, "out": 2.52,
      "crop": [426, 0, 342, 608], "audio": "none", "reason": "Both faces inside the window." },
    { "id": "v3", "kind": "clip", "source": "back", "in": 1.0, "out": 2.92,
      "crop": [348, 0, 342, 608], "audio": "none", "reason": "The back of the garment." },
    { "id": "end", "kind": "card", "duration": 1.92, "text": "First cut" }
  ],
  "audio": {
    "music": { "file": "beat_125bpm.m4a", "fade_out": 0.4 },
    "master": { "lufs": -14.0, "true_peak_db": -1.0 }
  }
}
```

A 9:16 window of a 1080x608 frame is 342x608 source pixels; crops are `[x, y, w, h]` in source pixels and must be even. Every field is in [edl.md](edl.md), and `cutscene schema edl` prints the JSON Schema.

**5. Validate.**

```
cutscene validate edl.json
```

```json
{"status":"ok","result":{"ok":true,"errors":0,"frames":230,"duration_s":7.667},"elapsed_ms":368}
```

When something is wrong, every problem comes back in one call, each with a value that would pass. With `out` set past the end of a clip:

```json
{
  "status": "ok",
  "result": {
    "ok": false,
    "errors": 1,
    "issues": [
      {
        "path": "/video/2/out",
        "rule": "span_inside_source",
        "message": "out 4.6 is past the end of back (4.004 s, 120 frames)",
        "fix": "set out to 4.004"
      }
    ],
    "frames": 280,
    "duration_s": 9.333
  },
  "elapsed_ms": 340
}
```

**6. Render a draft, then the final.** A draft renders at half size from proxies. `--out-dir` must be inside the output root:

```
cutscene render edl.json --out-dir out/first
cutscene render edl.json --out-dir out/first --no-draft
```

```json
{"status":"ok","result":{"draft":false,"frames":230,"duration_s":7.667,"files":[{"rendition":"9x16","path":"out/first/first_cut_9x16.mp4","width":360,"height":640}],"lufs":-14.0,"true_peak_db":-2.5,"provenance":"out/first/provenance.csv","plan":"out/first/plan.json","cuts":3,"on_beat":3},"verified":{"decoded":true,"frames_match_provenance":true,"duration_delta_frames":0,"audio_matches_video":true},"receipt":"out/first/receipt.json","elapsed_ms":4265}
```

The file is named from the edit's `title` and the rendition id. `verified` says the output was decoded after the render and its frames match the plan and `provenance.csv`, which has one row per output frame naming the source frame it shows.

**7. Check it.**

```
cutscene check out/first --task lineup_reel
```

```json
{"status":"ok","result":{"ok":true,"passed":18,"total":18,"check_set":"house@1","report":"out/first/checks.json"},"elapsed_ms":3817}
```

`--task` takes the spec and check set of a task under `tasks/`; `--spec` takes your own. The list of checks is in [checks.md](checks.md). With `--task` on `render`, steps 5 to 7 happen in one call:

```
cutscene render edl.json --out-dir out/first_task --task lineup_reel --no-draft
```

**8. Export.**

```
cutscene export edl.json --target fcpxml --out-dir out/first_export
```

```json
{"status":"ok","result":{"target":"fcpxml","files":["first_cut.xml"],"kept":4,"approximated":["segments end: color mattes; text in a marker"],"dropped":["audio mix: gain, ducking, fades, voice chain, loudness target; in the render's stems"],"round_trip":true,"round_trip_detail":"read_fcpxml read back 4 of 4 segments, 4 with their frames and source ranges, and 6 of 6 crops within 1 px in 1 sequence(s).","report":"out/first_export/export.json"},"verified":{"files":1},"elapsed_ms":488}
```

Every export says what it kept, approximated and dropped, and reads its own files back. The targets are in [export.md](export.md).

The times above were measured at a load average of 8 to 13 on an Apple M4.

## When something goes wrong

| What you see | What it means |
|---|---|
| `path_outside_roots` | The path is outside the folders cutscene may read or write. Run from inside your footage folder, write under `out/`, or list folders in a `cutscene.toml` (see [architecture.md](architecture.md#paths-and-what-the-tools-may-touch)). |
| `exists` | The output is already there. Pass `--overwrite` or pick a new `--out-dir`. |
| `unavailable` | This machine lacks something the call needs. The message names it; `cutscene doctor` lists what is present. |
| `No module named cutscene.core` on a Mac whose Desktop or Documents syncs to iCloud | iCloud marks files in dot-folders hidden and Python skips hidden `.pth` files. Run `make sync` in the clone; `make nosync-venv` moves the environment into a folder iCloud leaves alone. |
| A command waits for minutes on a Mac with iCloud Desktop sync | iCloud is downloading an evicted file. Keep the clone and your footage outside synced folders. |

Every command takes `--help`, generated from its input model.

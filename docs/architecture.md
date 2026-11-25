# Architecture

This page answers how cutscene is put together: what happens between a folder of clips and a finished file, which module does each step, and what each step writes. The module-by-module interface, with every public function and every call between modules, is in [internals/contracts.md](internals/contracts.md).

## The loop

```
footage and music
      |
      v
probe, transcribe, contact_sheet, beat_grid, load_context      read the footage cheaply
      |
      v
the agent writes edl.json                                       the edit, as a file
      |
      v
validate_edl  -- every problem, each with a fix --> back to the agent
      |
      v
render        plan -> compose -> encode -> decode and verify    files, provenance.csv, receipt.json, stems
      |
      v
run_checks    delivery, content, brief and style checks         checks.json
      |
      v
export        SRT, VTT, OTIO, Final Cut Pro 7 XML, Remotion, CapCut handoff
```

The agent never runs ffmpeg and never sees a frame it did not ask for. It reads compact results: a probe table, packed transcript lines with times, one contact sheet image instead of whole clips, a beat grid, a brief from a context pack. It writes one JSON file in the [edl/1](edl.md) format. Everything after that is code: the validator, the renderer and the checks measure files and report numbers.

`render` can do the last three steps in one call. With `task` or `spec`, it validates, renders, runs the task's check set and attaches a review sheet (first frame, a frame after each cut, last frame), and returns one result that lists every problem.

## The pieces

| Folder | What it holds |
|---|---|
| `src/cutscene/core/` | The editing core: `edl.py` (the format and its time model), `probe.py` and `sheets.py`, `transcribe.py` and `asr/` (mlx-whisper, faster-whisper, whisper.cpp, and a fixture engine for tests), `beats.py` and `loudness.py`, `validate.py` and `rules/`, `render/` and `provenance.py`, `text.py`, `captions.py`, `overlays.py`, `looks.py`, `audio.py`, `checks/` |
| `src/cutscene/tools/` | `table.py`, the one list of tools with their summaries, flags and models, and `registry.py`, which runs a tool for the CLI, the MCP server and the benchmark alike |
| `src/cutscene/schemas/` | The shared Pydantic models: tool inputs and outputs, `pack/1`, `post/1`, `notes/1`, `results/1` and the rest |
| `src/cutscene/mcp/` | `cutscene mcp`, a stdio server built on the official MCP Python SDK |
| `src/cutscene/connectors/` | Exports: SRT and VTT, OpenTimelineIO, Final Cut Pro 7 XML, the CapCut handoff, the Remotion project |
| `src/cutscene/packs/` | Context packs: load, brief, import from finished edits, derive style targets |
| `src/cutscene/reference/` | Reference edits: measure a saved video's style, score an edit against it |
| `src/cutscene/photo/` | `post/1` photo carousels: validate, render, check |
| `src/cutscene/cost/` | Price snapshots, transcript parsers for Claude Code and Codex, the ledger and the estimate |
| `src/cutscene/bench/` | The benchmark: tasks, footage sets, adapters, runner, blind review, reports, statistics |
| `src/cutscene/profiles.py` | The three profiles and the result budgets |
| `src/cutscene/demo.py` | `cutscene demo` |
| `schema/` | JSON Schema files generated from the models; `make check` fails when they are stale |
| `packs/example-studio/` | The example context pack |
| `tasks/` | Benchmark tasks |
| `prices/` | Dated price snapshots |
| `examples/` | Edit lists and the sample media set |

## One envelope for every tool

Every tool, from the CLI, over MCP or in the benchmark, returns the same envelope:

```json
{"status": "ok", "result": {...}, "error": {"code": "...", "message": "...", "fix": "..."}, "warnings": [], "receipt": "...", "elapsed_ms": 57}
```

Empty keys are left out. `status` is one of `ok`, `error`, `refused` (outside policy, such as a path outside the roots or an overwrite without the flag), `unavailable` (this machine lacks something; the message names what provides it) and `contradiction` (the write finished but reading it back disagreed). A tool never returns a result that describes a failure; it raises a typed error and the registry builds the envelope. Every error carries a `fix` with a value that would pass.

Results are compact by rule: counts, paths and the few numbers the next decision needs, with the full detail in a file the result names. Each tool has a token budget that a test measures; see [profiles.md](profiles.md#result-budgets).

## Render

`render` (in `src/cutscene/core/render/`) works in five stages:

1. **Plan.** Every output frame is mapped to the source frame it shows, from the edit's time model: cumulative durations snapped to the frame grid, speed curves, transitions centered on cuts. The plan is written to `plan.json`.
2. **Compose.** Video segments are cut and cropped from the sources (drafts read 960 px proxies), looks are applied through an allowlist of ffmpeg filters and `.cube` LUTs, and text, captions, overlays and cards are drawn with Pillow (or headless Chrome for HTML templates) and composited.
3. **Audio.** The voice, ambience, music and sound-effect buses are mixed with crossfades at cuts and ducking keyed to the speech gate, then mastered with a two-pass linear loudnorm to the target. The encoder's own true peak is measured after AAC encoding, and the renderer switches AAC coder when the default one would pass the ceiling.
4. **Encode.** H.264 with BT.709 tags and `+faststart`, one file per rendition, named `<title>_<rendition>.mp4`. HDR sources are converted to SDR.
5. **Verify.** Each output is decoded. Its frame count must equal the plan and the provenance rows, and its audio must match its video in length. The result reports `verified`.

What a render folder holds:

| File | Contents |
|---|---|
| `<title>_<rendition>.mp4` | One file per rendition |
| `provenance.csv` | One row per output frame: `out_frame, rendition, kind, source_id, source_frame, transform_id` |
| `receipt.json` | The edit's sha256, the cutscene and ffmpeg versions, the machine, the encode settings and the route each choice took, every source and asset read, the transform behind each `transform_id`, the outputs and stems, wall time by stage, and what the readback found |
| `plan.json` | The frame plan |
| `edl.json` | The edit that was rendered |
| `stems/` | `voice.wav`, `ambience.wav`, `music.wav`, `sfx.wav` and `mix.wav`, written before the master gain |
| `checks.json` | Every check measurement, once `run_checks` has run |
| `draft/` | The same layout for a draft render, at half size |

Three rows of a real `provenance.csv`, from a 9:16 cut of a 16:9 clip:

```
out_frame,rendition,kind,source_id,source_frame,transform_id
0,9x16,clip,front,15,t192125b
1,9x16,clip,front,15,t192125b
```

`cutscene.core.render.reference_frame` rebuilds any listed frame from its source, which is how the `provenance` check confirms that the named source frame is the one that was used.

## Paths and what the tools may touch

Every path a tool receives goes through `Config.resolve_read` or `Config.resolve_write`. Both resolve symlinks and `..` first and then test the real path against the roots: reads are allowed inside the footage roots, the pack folders, the output root and the cache; writes only inside the output root and the cache. A link inside a root that points outside it is refused. No tool runs a shell: ffmpeg and ffprobe run through `cutscene.core.ffmpeg` with argument lists, and no ffmpeg argument comes from an edit list except through the look allowlist.

The CLI's default configuration makes the working directory the one footage root and `./out` the output root. A `cutscene.toml` changes that:

```toml
[roots]
footage = ["footage"]          # read-only; any number of folders
output = "out"                 # the one writable folder
packs = ["local/packs", "packs"]

[run]
profile = "quality"            # lean, quality or max
```

The MCP server reads only the roots given with `--root` and writes only into `--out` (see [mcp.md](mcp.md)).

## Caches

Probe results, contact sheets, beat grids, proxies and transcripts are cached under `<output root>/.cache`, keyed by a fingerprint of the file. A repeated call is answered from the cache and says `cached`. Cache file names are 16 hex characters, which keeps paths in results short.

## Tests

`tests/` runs offline with no API keys. Automated tests use generated media only (`cutscene.core.synth.build_set`, or ffmpeg's `lavfi` sources), never the sample set. `tests/test_end_to_end.py` runs every example edit through validate, a draft and a final render, the house check set and six export targets on a private copy of the generated set. `make check` runs ruff, mypy in strict mode, the schema check and the privacy scan; `make test` runs the suite. CI runs both on `ubuntu-latest` and `macos-latest`, plus a separate job that renders the Remotion export with node 20.

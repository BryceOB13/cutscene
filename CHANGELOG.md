# Changelog

All notable changes to cutscene are listed here, newest first. Versions follow [Semantic Versioning](https://semver.org/); until 0.1.0, any interface can change.

## 0.1.0.dev0 (pre-release, not published)

The first public state of the repository. What it contains:

**The edit format and the loop**

- `edl/1`: an edit decision list in JSON, with a published JSON Schema (`schema/edl-1.schema.json`, printed by `cutscene schema edl`). Clips, stills and cards; crops and crop keyframes; zoom; speed and speed curves; looks from LUTs and allowlisted ffmpeg filters; transitions; image, text and clip overlays; captions with emphasis; music, voice, ambience and sound effects with anchors such as `beat:N`, `cut:N` and `caption:N`; renditions in several sizes from one edit; a loudness master.
- `validate`: every problem in an edit list in one call, each with a value that would pass.
- `render`: an ffmpeg renderer that gives the same decoded frames for the same edit file, writes a `provenance.csv` row naming the source frame of every output frame, decodes the result to confirm frames and rows match, and writes a receipt. Draft renders at half size.
- `check`: delivery, content and brief checks measured on the rendered files, hard and soft, with check sets (`house@1`, `social@1`) and style targets from a context pack.
- `export`: OpenTimelineIO, Final Cut Pro 7 XML, SRT, VTT, a Remotion project and a CapCut handoff. Each export is read back after it is written and lists what it kept, approximated and dropped. The CapCut draft writer is behind `--experimental-capcut`.
- Footage tools for agents: `probe`, `transcribe` (on your machine, with mlx-whisper, faster-whisper or whisper.cpp), `sheet` (contact sheets in place of video) and `beats` (tempo and beat grid).

**Agents**

- `cutscene mcp`: an MCP server over stdio with 9 core tools, or 12 with `--tools all`. It reads only inside `--root` folders and writes only inside `--out`.
- Every tool is also a CLI command that prints the same JSON result envelope.
- Profiles `lean`, `quality` and `max`, which set token budgets, contact-sheet sizes and the agent guide (`cutscene guide`).
- `cutscene demo`: the whole loop on the sample media through the same tool registry an agent calls, with no API key and no network. Each render line counts hard checks apart from style targets.
- Runs from a clone with `uv run`, or without one with `uvx --from git+https://github.com/BryceOB13/cutscene cutscene`. There is no PyPI release; a fix line for a missing extra names the command that works for the install.

**Style and cost**

- Context packs (`pack/1`): brand colors, logo, caption styles, looks, sound effects, end-card templates, house rules and style targets, rendered into a brief cut to a token budget. `packs/example-studio/` is a complete example.
- Reference edits: `cutscene reference` measures a video you have the right to use into style targets, and `cutscene style-match` scores a render against them.
- Cost: `cutscene estimate`, dated price snapshots in `prices/`, and token, dollar and minute accounting read from Claude Code and Codex transcripts.

**Photos**

- `cutscene photo validate`, `render` and `check` for carousels in `post/1`: crops, one grade written as a `.cube` file, alt text, caption and storyboard.

**Benchmark**

- `cutscene bench`: six tasks (`talking_head`, `lineup_reel`, `ramp_reel`, `grade_match`, `carousel`, `revision`), adapters for Claude Code and Codex plus four that need no key, isolated run folders, run records, a blind review page, scoreboards, regrading and verification.

**Examples and media**

- `examples/demo/`: three complete edits on real footage with their commands and output. `examples/edl/`, `examples/notes/` and `examples/post/`: format examples on the generated test set.
- `examples/media/`: seven clips, eight photos and one instrumental under CC BY-NC-ND 4.0 ([`LICENSE-MEDIA.md`](LICENSE-MEDIA.md)).

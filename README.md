# cutscene

cutscene lets a coding agent (Claude Code, Codex, or any MCP client) edit real video and photos without generating pixels, and it measures the result.

The agent writes an edit decision list in `edl/1`, a JSON format with a published schema. cutscene validates the list and returns every problem with a value that would pass, renders it with ffmpeg into one file per output size, writes one provenance row per output frame, and runs checks on the rendered files (loudness, true peak, clipping, captions, cuts on the beat and more). The same list exports to OpenTimelineIO, Final Cut Pro 7 XML, SRT, Remotion and a CapCut handoff. A cost layer records tokens by type, list-price dollars and minutes for each finished edit.

Status: pre-release, version 0.1.0.dev0. The package is under construction, and its interfaces can change before 0.1.0.

Requirements: Python 3.10 or newer and ffmpeg on `PATH`. `cutscene doctor` reports what the local ffmpeg build can do.

For contributors: `AGENTS.md` says how to work in this repository, and `CONTRACTS.md` defines the module interfaces.

License: MIT.

# MCP server and tools

This page sets up `cutscene mcp` in an MCP client, lists its flags, tools, resources and prompt, and says what the server can and cannot touch. Every tool here is also a CLI command (see [quickstart.md](quickstart.md)), so an agent with a shell can use cutscene without MCP.

## What the server is

`cutscene mcp` is a stdio server built on the official MCP Python SDK (`mcp>=1.25,<2`). It serves the same tool registry the CLI and the benchmark use, so a tool returns the same envelope everywhere. `tests/mcp/` and the end-to-end MCP test drive it with the SDK's own stdio client in CI on Linux and macOS: `initialize`, `tools/list`, tool calls with progress and cancellation, resources and the prompt.

## Setup

cutscene has no PyPI release yet. A client starts the server one of two ways: from a clone with `uv run --project <clone>`, which is what the commands below show and what the two recorded sessions used, or with no clone through `uvx --from git+https://github.com/BryceOB13/cutscene cutscene mcp ...`, which builds the package from the repository on first use. The flags after `cutscene mcp` are the same either way. For the clone form, install the clone first ([quickstart.md](quickstart.md#install-from-a-clone)). `--project` keeps the client's working folder, which clients set to your project, so relative paths in the agent's calls resolve inside your project and results print short relative paths. (`uv --directory <clone> run` moves the working folder to the clone instead; in a recorded Claude Code session started that way, three calls with relative paths were refused with `path_outside_roots` before the agent switched to absolute paths.) Write the clone, root and output paths in full: clients start the server without a shell. `~` is expanded by the server itself.

Two flags matter for every client:

- `--root` is a folder the tools may read. Repeat it for more folders. Roots are read-only.
- `--out` is the one folder the tools may write into. An output folder inside your project keeps the paths in results short.

### Claude Code

```
claude mcp add cutscene -- uv run --project /path/to/cutscene cutscene mcp --root /path/to/footage --out /path/to/footage/out
```

With no clone, run this in the folder that holds your footage. `--root .` and `--out ./out` resolve against the folder the client starts the server in, which Claude Code sets to your project:

```
claude mcp add cutscene -- uvx --from git+https://github.com/BryceOB13/cutscene cutscene mcp --root . --out ./out
```

`claude mcp add --scope project` writes the same entry into the project's `.mcp.json` instead of your local settings.

### Codex

```
codex mcp add cutscene -- uv run --project /path/to/cutscene cutscene mcp --root /path/to/footage --out /path/to/footage/out
```

or, in `~/.codex/config.toml`:

```toml
[mcp_servers.cutscene]
command = "uv"
args = ["run", "--project", "/path/to/cutscene", "cutscene", "mcp", "--root", "/path/to/footage", "--out", "/path/to/footage/out"]
startup_timeout_sec = 60
tool_timeout_sec = 900
```

Codex stops a server that does not answer within `startup_timeout_sec` and a call that runs past `tool_timeout_sec`. A final 1080x1920 render took 41 s over MCP in one measured session, and the first `uv run` in a fresh clone installs packages, so raise both.

### Claude Desktop, Cursor and other clients

Clients that read an `mcpServers` JSON object (Claude Desktop's `claude_desktop_config.json`, Cursor's `.cursor/mcp.json`, and others) take:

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

### What has been run

- The MCP SDK's own stdio client, on Nov 25, 2026, started `uvx --from <a git URL of this repository> cutscene mcp --root . --out ./out` from inside a footage folder: `tools/list` returned the nine core tools, `probe` on `.` returned both clips with relative paths, and `contact_sheet` returned its text result and its image.
- The MCP SDK's own stdio client, from a fresh clone on Nov 24, 2026, started the command above from inside a footage folder: `initialize` answered in 0.8 s, `tools/list` returned the nine core tools, and `probe` on the relative path `hold_front.mp4` returned its row with a relative detail path.
- Codex CLI 0.163.0 (GPT-6 Astra), started by `cutscene bench run --variant mcp` on the sample media: 10 cutscene calls, one fix round, a 6.7 s reel with 6 of 6 cuts on the beat that passed 19 of 19 checks, in 2.7 minutes, 1,068,587 tokens and $2.21 at list price.
- Claude Code 2.1.331 (Claude Opus 5.5), started with `claude -p` and an MCP config file: 9 cutscene calls (3 of them the refusals described above), a 7.2 s reel with 6 of 6 cuts on the beat that passed 18 of 18 checks, in 2.3 minutes, 1,258,359 tokens and $1.25 at list price. The person's own Claude Code plugins were loaded too, so the context was larger than a bare client's.

One run each, on different setups: they show that both clients connect and complete an edit and what a session cost, not which model is better. The full records are in [assets/agent_runs.json](assets/agent_runs.json). Claude Desktop and Cursor take the same block but have not been run.

### A first prompt

Paste something like this into the agent, with your own folder and music:

> Use the cutscene tools. Cut a 15-second vertical reel from the clips in this folder to the music in audio/, with every cut on the beat. Probe first, look at one contact sheet instead of whole clips, write edl.json, render a draft, fix what the checks report, then render the final. Tell me where the files are.

The agent should call `probe`, `beat_grid` and `contact_sheet`, write `edl.json`, call `render` once or twice, and finish with file paths. The `edit_from_brief` prompt (below) hands it the same order of work.

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--root PATH` | none | A folder the tools may read. Repeat for more. With no root, every path is refused and the message names the flag. |
| `--out PATH` | none | The one folder the tools may write into, and where the cache lives (`<out>/.cache`). |
| `--tools core\|all` | `core` | `core` lists the nine tools an edit loop calls on every pass; `all` adds `estimate_cost`, `reference_analyze` and `style_match`. |
| `--profile lean\|quality\|max` | the configured profile, else `quality` | Fixed for the life of the process. See [profiles.md](profiles.md). |
| `--result-mode text\|structured` | `text` | `text`: each result is one text block holding the compact envelope as JSON, plus one image block per contact sheet, and `tools/list` carries no output schemas. `structured`: the envelope's one-line summary as text and the envelope as `structuredContent`. Either way the model receives each result once. |
| `--handed-budget N` | none | The most tokens of results and images the server hands the agent. From 80% of N each result carries a warning; past N, results keep only their verdict and paths and carry no image. |
| `--no-user-config` | off | Read no `cutscene.toml`: only `--root`, `--out` and `--profile` apply. |
| `--config PATH` | none | Read this config file. |

Without `--no-user-config`, the server reads `./cutscene.toml` in its working directory (or `CUTSCENE_CONFIG`) and then applies `--root` and `--out` on top.

## Tools

<!-- BEGIN GENERATED: tools -->
| Tool | CLI command | Listed by default | Writes files | Tokens in tools/list | What it does |
|---|---|---|---|---|---|
| `probe` | `cutscene probe` | yes | no | 248 | Read duration, frame rate, size, rotation and HDR tags of media files, as one table. |
| `transcribe` | `cutscene transcribe` | yes | no | 297 | Transcribe speech on this machine and return packed text with times. Pass every file in one call. |
| `contact_sheet` | `cutscene sheet` | yes | no | 383 | Make one image of labeled frames from one or more videos. Look at it instead of decoding video. |
| `beat_grid` | `cutscene beats` | yes | no | 172 | Find a music track's tempo and beat times. |
| `load_context` | `cutscene context` | yes | no | 213 | Get a context pack's brief: house rules, style targets and licensed assets. |
| `validate_edl` | `cutscene validate` | yes | no | 225 | Check an edit list before rendering. Every error comes back at once, each with a fix. |
| `estimate_cost` | `cutscene estimate` | with `--tools all` | no | 161 | Estimate tokens, dollars and minutes for an edit before running it. |
| `render` | `cutscene render` | yes | yes | 435 | Render an edit list to video files with a provenance row per frame. Draft unless draft is false. |
| `run_checks` | `cutscene check` | yes | yes | 277 | Run delivery, content and brief checks on rendered files and list what failed. |
| `export` | `cutscene export` | yes | yes | 306 | Export an edit list to another format and report what was approximated or dropped. |
| `reference_analyze` | `cutscene reference` | with `--tools all` | yes | 132 | Measure a reference video's edit style into style.json. |
| `style_match` | `cutscene style-match` | with `--tools all` | no | 97 | Score how closely a rendered edit matches a measured style. |

Size of the whole `tools/list` response, counted with `o200k_base` on compact JSON:

| Tools listed | `--result-mode text` (default) | `--result-mode structured` |
|---|---|---|
| core (9 tools, default) | 1,692 | 2,560 |
| all (12 tools, `--tools all`) | 2,082 | 2,950 |

`tests/test_tool_budget.py` fails the build when the core list passes 2,600 tokens or the full list passes 3,000. The per-tool column counts each entry with its output schema, as `--result-mode structured` serves it.
<!-- END GENERATED: tools -->

Each tool's inputs, from its input model:

<!-- BEGIN GENERATED: tool-inputs -->
#### `probe`

Read duration, frame rate, size, rotation and HDR tags of media files, as one table.

| Input | Type | Default | Description |
|---|---|---|---|
| `paths` | array of string | required | Files, folders or globs inside the allowed roots. |
| `hash` | boolean | `false` | Also hash each file. Slow on large files. |
| `loudness` | boolean | `false` | Also measure loudness, true peak and digital silence. |
| `limit` | integer | `60` | Most rows to return. |

#### `transcribe`

Transcribe speech on this machine and return packed text with times. Pass every file in one call.

| Input | Type | Default | Description |
|---|---|---|---|
| `paths` | array of string | required | Video or audio files, folders or globs. |
| `engine` | string or null | `null` | mlx-whisper, faster-whisper or whisper.cpp. Default: the best installed. |
| `model` | string or null | `null` | Engine model name. |
| `language` | string or null | `null` | Language code. Default: detected. |
| `budget_tokens` | integer or null | `null` | Most tokens of text to return. Default: the profile's value. |

#### `contact_sheet`

Make one image of labeled frames from one or more videos. Look at it instead of decoding video.

| Input | Type | Default | Description |
|---|---|---|---|
| `paths` | array of string | required | Video files. Several files share one sheet. |
| `times` | array of number or null | `null` | Source seconds to show. One file only. |
| `every_s` | number or null | `null` | Or a frame every N seconds. |
| `count` | integer or null | `null` | Or N evenly spaced frames per file. Default: 12 for one file, 1 each for several. |
| `start` | number or null | `null` | Skip the file before this second. |
| `end` | number or null | `null` | Skip the file after this second. |
| `cols` | integer | `4` | Tiles per row. |
| `tile_width` | integer or null | `null` | Tile width in pixels. Default: the profile's value. |

#### `beat_grid`

Find a music track's tempo and beat times.

| Input | Type | Default | Description |
|---|---|---|---|
| `track` | string | required | A music file. |

#### `load_context`

Get a context pack's brief: house rules, style targets and licensed assets.

| Input | Type | Default | Description |
|---|---|---|---|
| `pack` | string | required | Context pack name. |
| `task` | string or null | `null` | Task id, to tailor the brief. |
| `budget_tokens` | integer | `1500` | Most tokens of brief to return. |

#### `validate_edl`

Check an edit list before rendering. Every error comes back at once, each with a fix.

| Input | Type | Default | Description |
|---|---|---|---|
| `edl` | string or object | required | Path of an edl/1 file, or the document inline. Schema: cutscene://schema/edl/1. |
| `spec` | string or object or null | `null` | Task id, spec file or inline spec to validate against. |

#### `estimate_cost`

Estimate tokens, dollars and minutes for an edit before running it.

| Input | Type | Default | Description |
|---|---|---|---|
| `model` | string | required | Model id. |
| `harness` | string | `"claude-code"` | claude-code or codex. |
| `task` | string or null | `null` | Task id. Give this or edl. |
| `edl` | string or object or null | `null` | An edit list to size the job from. |
| `variant` | string | `"guided"` | lean, guided, tooled, mcp or raw. |

#### `render`

Render an edit list to video files with a provenance row per frame. Draft unless draft is false.

| Input | Type | Default | Description |
|---|---|---|---|
| `edl` | string or object | required | Path of an edl/1 file, or the document inline. |
| `out_dir` | string | required | Folder to write into, inside the output root. |
| `draft` | boolean | `true` | Half size from proxies, fast. Set false for the final. |
| `renditions` | array of string or null | `null` | Rendition ids. Default: all. |
| `overwrite` | boolean | `false` | Replace existing outputs. |
| `plan` | boolean | `false` | Only write the cut plan. |
| `task` | string or null | `null` | Task id: also validate, check and draw a review sheet. |
| `spec` | string or object or null | `null` | Or a spec file or inline spec. |

#### `run_checks`

Run delivery, content and brief checks on rendered files and list what failed.

| Input | Type | Default | Description |
|---|---|---|---|
| `out_dir` | string or null | `null` | A render's output folder. Give this or files. |
| `files` | array of string or null | `null` | Or the video files to check. |
| `spec` | string or object or null | `null` | Spec file or inline spec. Give this or task. |
| `task` | string or null | `null` | Task id whose spec and check set to use. |
| `pack` | string or null | `null` | Context pack whose style targets join the checks. |

#### `export`

Export an edit list to another format and report what was approximated or dropped.

| Input | Type | Default | Description |
|---|---|---|---|
| `edl` | string or object | required | Path of an edl/1 file, or the document inline. |
| `target` | `"otio"` or `"fcpxml"` or `"srt"` or `"vtt"` or `"capcut"` or `"remotion"` | required | Format to write. |
| `out_dir` | string | required | Folder to write into, inside the output root. |
| `overwrite` | boolean | `false` | Replace existing files. |
| `options` | object |  | Target options, such as template for capcut. |

#### `reference_analyze`

Measure a reference video's edit style into style.json.

| Input | Type | Default | Description |
|---|---|---|---|
| `video` | string | required | A reference video file you have the right to use. |
| `out_dir` | string or null | `null` | Folder for style.json. Default: the cache. |
| `pack` | string or null | `null` | Session pack to add the reference to, written under the output root's packs folder. |

#### `style_match`

Score how closely a rendered edit matches a measured style.

| Input | Type | Default | Description |
|---|---|---|---|
| `video` | string | required | The edit to score: a rendered video file. |
| `style` | string | required | A style.json path, a pack name, or a reference id. |
<!-- END GENERATED: tool-inputs -->

In a real session over stdio with the default text mode, the client received a core `tools/list` of 1,692 tokens. Counts here use tiktoken's `o200k_base`; Claude's own count of tool-result text ran a median 1.34 times higher in earlier transcripts (n = 156 results of 2,000 or more characters).

## Resources

| URI | What it returns |
|---|---|
| `cutscene://schema/edl/1` | The edl/1 JSON Schema. The agent reads it once instead of carrying it in every tool definition. |
| `cutscene://schema/style/1` | The style/1 JSON Schema of measured style targets. |
| `cutscene://packs/{name}/brief` | A context pack's brief, rendered at the session's profile, such as `cutscene://packs/example-studio/brief`. |
| `cutscene://runs/{id}/receipt` | A render's receipt, by its output folder relative to the output root, such as `cutscene://runs/edit/draft/receipt`. |

A resource outside the roots is refused like a tool path.

## Prompt

`edit_from_brief` takes two arguments, `brief` (the job, in words) and `footage` (the folder or paths), and returns the profile's agent guide, then the brief, then the footage line. `cutscene guide` prints the same guide in a terminal.

The server's instructions, sent once at `initialize`, under the default profile:

> cutscene edits real video and photos from an edit list (edl/1). Order of work: probe and transcribe the footage folder, one call each; contact_sheet only where the text cannot decide; write edl.json once; render with the task, which validates, renders and checks in one call; apply every fix it lists in one edit. Results are compact, and detail or report paths hold the rest. Every result is {status, result, error: {code, message, fix}, warnings, receipt, elapsed_ms}. Profile: quality (quality_max).

## What the server can touch

- It reads only inside the `--root` folders, the pack folders, `--out` and its cache, and writes only inside `--out` and the cache.
- Every path is resolved (symlinks and `..` first) before it is tested against the roots, so a link inside a root that points outside it is refused with `path_outside_roots`.
- A root that is replaced by a link after the server starts is refused with `link_in_the_way`.
- No tool runs a shell or takes an ffmpeg argument from the agent, except named look filters from an allowlist.
- No tool reaches the network. Fetching a reference video by URL is not a tool input; over MCP every URL is refused.
- cutscene uploads nothing. Your agent sends what it reads, such as transcript text and contact-sheet images, to its own model provider.

Calls sent in one turn run at the same time in worker threads. A call with a progress token gets `notifications/progress` at most once a second, and `notifications/cancelled` stops a long tool at its next check with the code `cancelled`. Nothing but protocol messages is written to stdout.

## Logging calls

Set `CUTSCENE_CALL_LOG=/path/to/calls.jsonl` in the server's environment to append every call and its envelope to a file. The first line records the size of the tool list the server serves.

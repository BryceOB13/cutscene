# Security

## Reporting a vulnerability

Report a vulnerability privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Please do not open a public issue for it. Include what you ran, what happened, and the smallest edit list, file or tool call that shows it.

The maintainer, Bryce Bailey, reads every report. A confirmed problem is fixed on `main` and noted in [`CHANGELOG.md`](CHANGELOG.md), with credit to you unless you ask otherwise.

## Supported versions

cutscene is pre-release (`0.1.0.dev0`). Fixes go to `main` only.

## What cutscene can and cannot touch

These are the boundaries a report would show broken.

**Files.** Every path a tool receives is resolved first (`~`, `..` and symlinks) and then tested against the allowed roots.

- The MCP server (`cutscene mcp --root DIR --out DIR`) reads only inside the `--root` folders, the pack folders and its cache, and writes only inside `--out`. With no roots given, every path is refused.
- The CLI reads from the footage roots in `cutscene.toml` (by default the working directory) and writes only inside the output root (by default `./out`).
- A symlink inside a root that points outside it is refused. A root that is later replaced by a link is refused with `link_in_the_way`.
- Files are handed to ffmpeg by descriptor, and a read of a hard-linked file is refused.
- A path an edit list names (`clips/a.mp4`, `pack:logos/bug.png`) goes through the same check.

**Processes.** Every program cutscene starts runs from an argument list, never through a shell, and no tool runs a command an agent supplies. ffmpeg and ffprobe do the media work, and no caller-supplied text becomes an ffmpeg argument except a filter on the look allowlist. Other programs start only for the step that needs them: Chrome for an HTML card template, a local speech engine for `transcribe`, Node for checking a Remotion export, `git` for the commit recorded in a render receipt, and the agent CLIs the benchmark drives.

**Network.** cutscene uploads nothing.

- `cutscene doctor --fetch-models` downloads speech recognition weights. It is the only command that downloads them.
- `cutscene doctor --ping` and the benchmark's `claude_code` and `codex` adapters start those agent CLIs, which talk to their own providers and spend tokens.
- A reference video given as a URL is fetched only at a terminal, by the person, with their own yt-dlp. It is off by default and never reachable over MCP.

**Your agent.** cutscene runs on your machine, but the agent that calls it sends what it reads to its model provider: transcript text, contact-sheet images and tool results. Point the server's `--root` only at footage you are willing to have an agent read.

## Out of scope

- What an agent does with its own shell or file tools outside cutscene.
- Footage or edit lists you write yourself that ask for something harmful but stay inside the roots.
- Vulnerabilities in ffmpeg, Chrome, yt-dlp or a speech engine; report those to their projects.

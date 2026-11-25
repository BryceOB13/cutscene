# FAQ

Short answers to the questions people ask before they try cutscene, each with a link to the page that has the detail.

### How is this different from giving Claude Code or Codex ffmpeg?

With a shell and ffmpeg, the agent writes commands and the edit lives in its scrollback. With cutscene, the agent writes the edit as a file (`edl.json`) that you can read, diff and render again to the same frames. The validator returns every problem in that file in one call, each with a value that would pass. The renderer writes a row per output frame naming the source frame it came from, and checks measure the delivered file instead of trusting the agent's report. The agent reads compact results: one `probe` call on 43 camera files returned 2,599 tokens, where default `ffprobe` output for the same files is 40,682 (a shell agent that scripts `ffprobe -show_entries -of csv` reads about as little). See [architecture.md](architecture.md) and [profiles.md](profiles.md).

### Does it generate video?

No. cutscene does not generate or interpolate frames, voices or music. Every frame of a render is a frame of your footage, a still you supplied, or text and graphics drawn from the edit and the pack. Slow motion repeats source frames; nothing is invented between them.

### What does an edit cost, and will my plan cover it?

cutscene spends no tokens and has no account, credits or paid tier. Your agent does the spending, and what it spends depends on its turns and the context it re-reads on each turn. Two recorded sessions that cut a 7-second reel through the MCP server cost $2.21 and $1.25 at list price and took 2.7 and 2.3 minutes. `cutscene estimate --model <id> --task <task>` prints a labeled range before a run. No session on speech footage has been recorded with cutscene; for scale, one agent cutting a 30 s talking-head intro with a shell and ffmpeg, before cutscene existed, used 35.1M tokens, $12.61 at list price and 48 minutes. Whether a plan covers your edits depends on that plan's limits, which cutscene cannot see. See [cost.md](cost.md).

### Does my footage leave my machine?

cutscene uploads nothing: probing, transcription, rendering and checks run locally. Your agent sends what it reads, such as transcript text and contact-sheet images, to its own model provider, under that provider's terms.

### Can the agent watch the video?

No. It reads a transcript with times, contact sheets (time-stamped frames in one image), a beat grid and a pack's brief, and cutscene measures the render. A review sheet of the render (first frame, a frame after each cut, last frame) is attached to `render` results according to the profile.

### If I run it twice, do I get the same video?

From the same edit file, yes: two final renders give identical decoded frames, which CI checks on Linux and macOS by comparing `ffmpeg -f framemd5` output. From the same prompt, no: the agent may write a different edit.

### Which formats can I export?

SRT, VTT, OpenTimelineIO, Final Cut Pro 7 XML, a Remotion project and a CapCut handoff (one rendered file per segment with a cut list). Each export lists what it kept, approximated and dropped, and reads its files back. No import into a specific editing app has been recorded yet. See [export.md](export.md).

### Which agents does it work with?

Any agent with a shell can run the CLI. `cutscene mcp` serves the same tools to any MCP client over stdio; setup for Claude Code, Codex, Claude Desktop and Cursor is in [mcp.md](mcp.md), and one recorded session each in Claude Code and Codex completed a beat-cut reel that passed its checks. The cost layer reads Claude Code and Codex transcripts.

### Does it run on Windows?

It is built and tested on macOS and Linux. Windows is untested.

### Do I need a GPU?

No. Rendering uses ffmpeg's software encoders. HDR sources are converted to SDR through whichever route this machine's ffmpeg offers, and `cutscene doctor` names it. Speech recognition runs on the CPU with faster-whisper or on Apple silicon's GPU with mlx-whisper.

### Can it follow my house style?

A context pack holds your colors, logo, fonts, caption styles, looks, sound effects, end cards and rules, plus numeric targets measured from your finished edits. The agent reads it as a brief, the validator enforces its limits, and the checks measure the render against it. See [packs.md](packs.md) and [reference-edits.md](reference-edits.md).

### Can I use it with a client contract that bans AI?

A language model plans the edit and reads your transcript, so a contract that bans AI at any step is not satisfied.

### Does it judge whether the cut is good?

No. The checks catch a broken file (wrong loudness, a cut through a word, a missing logo, captions out of sync), not a dull cut. The benchmark's blind review is where people judge taste. See [checks.md](checks.md#what-the-checks-cannot-see).

### How do I report a bug or contribute?

See `CONTRIBUTING.md` and `AGENTS.md` in the repository root. Security reports follow `SECURITY.md`.

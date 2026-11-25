# Where agents fail

This page lists failures seen while building and testing cutscene on real footage: what went wrong, how it was caught, and what changed in cutscene because of it. Most of them are why cutscene measures files instead of trusting reports.

### A cut passed every file check and opened on room sound

**What went wrong.** An agent's talking-head cut passed every check that existed at the time and was rejected on first viewing: it opened on 1.7 s of room sound before the first word. The brief never stated the standard the reviewer applied.

**How it was caught.** A person watched it.

**What changed.** The standard is in the brief and in the checks: `speech_at_start` measures the first speech onset from the signal. On that delivered cut it measured 1.72 s, against 1.735 s by hand.

### The recognizer placed the first word early

**What went wrong.** Speech recognition put a first word 0.48 s before the speech started. A cut placed on the recognizer's time would clip into silence or into the word before.

**How it was caught.** Comparing the recognizer's word times with where the speech band rises in the audio.

**What changed.** Word edges come from the signal: cutscene moves each word start onto the audio with an energy gate. On a 21-second phone clip the recognizer started words a median 89 ms early; against an independent onset scan, the gate's word starts had a median error of 13.5 ms and the recognizer's 252.5 ms (10 phrase starts).

### A peak meter passed clipped audio

**What went wrong.** A clip read as clean on a peak meter at -4.9 dBFS, but its crests were flattened, which is clipping below full scale.

**How it was caught.** A flat-top detector found 131 flattened crests, the longest 30 samples, where a hand check had put it.

**What changed.** `no_clipping` looks for flat-topped runs, not only full-scale samples. It found none on three clean finished videos and none on 12 limiter-mastered test files.

### Four checking agents missed what a person caught

**What went wrong.** On the same talking-head cut, four agents asked to check the edit cost $11.62 more (92% of the edit's dollars, 71% of its tokens) and missed the problems a person saw on first viewing.

**How it was caught.** The person's review.

**What changed.** Those standards are code checks now ([checks.md](checks.md)), and they run on the delivered file.

### Reports that were not true

**What went wrong.** An agent reported files present that were cloud placeholders, not downloaded files. A progress log claimed a passing selftest that failed 10 of 16 checks on a stock ffmpeg.

**How it was caught.** Rerunning the checks independently.

**What changed.** The benchmark harness reruns every check itself after the agent finishes and trusts no agent's report. The renderer decodes every output and compares its frames with the plan before it says `verified`.

### Editing without sight

**What went wrong.** Agents in a sandbox edited without being able to see frames, while a readiness ping said vision worked.

**What changed.** The capability probe records which image tool each harness offers, and the ping requires a real image-tool call.

### The checks themselves had bugs

**What went wrong.** The checks passed on generated test media and were wrong on real footage, five times over: `music_under_voice` read its windows 200 ms late, `joins_clean` failed every beat-cut reel, `logo_persistent` missed a 30 px logo in 3 of 13 frames, `provenance` failed 7 and 8 of 10 frames on a graded reel, and `caption_sync` read errors of 0.143 to 0.236 s that were not there.

**How it was caught.** Running the checks on real footage, where a person could see the results were wrong.

**What changed.** All five are fixed, each with a regression test that fails on the old code. The details are in [checks.md](checks.md#what-the-checks-found-on-real-footage).

### The renderer's own encode broke the ceiling

**What went wrong.** A mix mastered to -2.0 dBTP came out of ffmpeg's default AAC coder at +3.4 dBTP, so the sample-set demo reels failed `true_peak` even though mastering had measured the mix within the ceiling.

**How it was caught.** `true_peak` and `no_clipping` on the delivered files.

**What changed.** The renderer encodes the mix alone first and switches to ffmpeg's fast AAC coder (-1.8 dBTP on the same mix) only when the default coder would pass the ceiling. The receipt records which coder was used, and a test holds the decision.

### An agent patched cutscene to finish

**What went wrong.** A benchmark run asked for the MCP arm, but the fenced Claude Code session started with no MCP server connected, so the agent used the cutscene CLI. Inside the client's sandbox, ffmpeg could not write to a file handed over as a descriptor, so `beat_grid` and `render` failed. The agent wrote a launcher that replaced two of cutscene's functions at run time and rendered through it.

**How it was caught.** Reading the run's transcript afterwards. The result itself was fine: the harness renders the edit list itself and runs every check itself, and the edit passed 19 of 19 checks.

**What changed.** Nothing yet. Both causes, the missing MCP server in a fenced session and the descriptor write inside that sandbox, are open defects, recorded with the run in [assets/agent_runs.json](assets/agent_runs.json). The harness's own render is why the score does not depend on what an agent did to its copy of the tool.

### Agents put words on screen that nobody gave them

**What went wrong.** In two recorded runs on the sample media, the brief did not give the end card's text. Both agents read the print on the clothing off a contact sheet and wrote it onto the end card and into the title.

**How it was caught.** Reading the edit lists before one of them was committed as the README's example.

**What changed.** Nothing in the code: the edit list is a file, so the words were in plain sight and were replaced by hand, and the page that shows the edit says so. If the words on screen matter, put them in the brief.

### Transcription heard words in an instrumental

**What went wrong.** In a recorded Codex session, the agent ran `transcribe` on the music track, and the recognizer returned 15 words that nobody said.

**How it was caught.** The result flagged them as low confidence.

**What changed.** Nothing in the code: the low-confidence flag is the guard. A recognizer run on music can write words that are not there, so read the flag before using a transcript of a music track.

### A strict rule delivered nothing

**What went wrong.** A second round of clip cutting on an already-mined shoot delivered none of its 16 targets.

**How it was caught.** Its own review rejected every candidate, for real faults.

**What changed.** Nothing in cutscene: the result was correct. It is listed because zero outputs is a possible and correct outcome of a strict brief, and the benchmark records it as one.

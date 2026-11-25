# Design decisions

This page lists the decisions that shape cutscene, the alternative each one turned down, and the measurement that decided it. Every number here appears with its method in [measurements.md](measurements.md), [cost.md](cost.md) or [failures.md](failures.md).

### The edit is one file, not a tool call per cut

**Turned down:** tools such as "add clip" and "trim" that an agent calls once per change, and letting the agent write ffmpeg commands.

**Why:** an agent's cost follows its turns times the context it re-reads on each turn, not the length of its answers. In the baseline edit measured in [cost.md](cost.md), each turn re-read about 291,000 tokens and cache reads were 98.3% of all tokens. A file lets one call carry the whole edit and one call return every problem in it: an edit list with 18 planted mistakes came back with 17 errors in a single `validate` call, each with a value that would pass. A file can also be read, compared with the last one, and rendered again to the same frames, which CI checks on Linux and macOS.

### The checks are code that measures the file

**Turned down:** asking a second agent to review the cut.

**Why:** on one talking-head cut, four checking agents cost $11.62 on top of a $12.61 edit, 92% of the edit's dollars, and missed the problems a person saw on first viewing. The standards they missed are checks now, and a check costs no tokens. The checks decode the delivered files and do not read the agent's report. They do not judge taste; a person does that.

### Word edges come from the audio, not from the recognizer

**Turned down:** cutting on the word times a speech recognizer returns.

**Why:** against an independent onset scan of 10 phrase starts, the recognizer's own times were off by a median 252.5 ms, and it once placed a first word 0.48 s before the speech began. After cutscene moves each word edge onto the signal, the median error is 13.5 ms. A cut placed on the recognizer's time would clip a word or open on silence.

### Clipping is found by the shape of the wave, not by its peak

**Turned down:** a peak meter and a count of full-scale samples.

**Why:** one clip read clean on a peak meter at -4.9 dBFS and had 131 flattened crests. `no_clipping` looks for flat-topped runs. It found none on three clean finished videos or on 12 limiter-mastered test files.

### The agent looks at contact sheets, not at video

**Turned down:** handing the agent frames one by one, or a video file.

**Why:** across 15 earlier agent runs, images were 59% of the tokens that tool results added. One sheet of the sample set's seven clips costs about 896 image tokens, and `probe` reads 43 camera files (65 minutes) in 2,599 tokens where default `ffprobe` output for the same files is 40,682.

### The tool list has a token budget, held by a test

**Turned down:** one tool per feature, with the schema inside every tool definition.

**Why:** in the baseline run, the system prompt and tool definitions the client loaded were 37% of all tokens, because they are sent again on every turn. cutscene's nine core tools are 1,692 tokens as a client receives them, the edl/1 schema is a resource read once, and `tests/test_tool_budget.py` fails the build if the core list passes 2,600 tokens or one tool passes 450.

### Every output frame names its source frame

**Turned down:** trusting that the render matches the edit.

**Why:** an edit made by an agent needs a way to answer "where did this frame come from" without watching it. `provenance.csv` has one row per output frame; the render is decoded afterwards and fails if frames, rows and plan disagree. On 4K HLG phone video and on a beat-cut reel, the named source frame was the closest match in 10 of 10 samples.

### The benchmark renders and checks every result itself

**Turned down:** scoring what the agent says it made.

**Why:** an agent reported files as present that were cloud placeholders, and a progress log claimed a passing selftest that failed 10 of 16 checks. In a later run an agent replaced two of cutscene's functions in its own copy to finish. The harness renders the submitted edit list with its own copy and runs every check itself, so that run's result (19 of 19) did not depend on what the agent did.

### No generated pixels, voices or music

**Turned down:** filling gaps with generated or interpolated frames.

**Why:** this is a boundary, not a measurement. Every frame in a render is a frame of the footage, a still that was supplied, or text and graphics drawn from the edit and the pack. Slow motion below the camera's frame rate draws a warning (`real_fps_low`) and is never smoothed with invented frames.

# Reference edits

This page explains how cutscene measures the editing style of a video you like into numeric targets, how an agent edits your own footage toward them, and how close a render came. No frame, sound or word of a reference goes into an output: the analyzer writes numbers.

Reference analysis needs the `reference` extra (`uv sync --extra reference`, which installs OpenCV). The tools `reference_analyze` and `style_match` are listed over MCP with `cutscene mcp --tools all`.

## What you can use as a reference

A saved video file you have the right to use: your own export, or a video saved with a platform's own download button. cutscene analyzes it on your machine and keeps the measurements in its cache. Caption text from a reference is kept only when you say the video is your own work (`refs add --own`), and the evidence sheet (frames the analyzer used) reaches an agent only with `refs add --show-agent`. Both flags exist only on the terminal command, never as tool inputs.

## Measure a reference

```
cutscene reference my_reference.mp4
```

or, to keep it under an id and add it to a session pack:

```
cutscene refs add my_reference.mp4 --pack my-session
cutscene refs list
cutscene refs show <id>
cutscene refs merge <id> <id> --pack my-session
cutscene refs rm <id>
```

The analyzer measures up to 52 style targets, each with its method and a confidence: shots and transitions, cuts per minute and on the beat, punch-ins, captions (through Apple Vision on macOS), graphics, framing, color, loudness, tempo, opening and ending. A target it cannot measure is listed under `unmeasured` with the reason, not guessed.

Real output, from a 7.7 s, three-shot 9:16 render with no speech engine installed:

```json
{"status":"ok","result":{"style":"out/.cache/reference/4ef31f37a7d859a3/style.json","source":"out/first/first_cut_9x16.mp4","duration_s":7.667,"shots":3,"targets":32,"summary":"Style of reference 4ef31f37a7d859a3, from measurement:\nPacing: median shot 1.93 ± 0.48 s; 20.8 ± 5.2 cuts per minute; shots from 1.9 to 1.93 s.\nRhythm: music at 125 BPM.\nJump cuts: punch in at 1.3 ± 0.02x on 0.5 of jump cuts.\nTransitions: hard cuts only.\nGraphic: no persistent logo or label.\nFraming: face center y 0.24 ± 0.05, face height 0.11 ± 0.04 of the frame.\nLook: luma shadows 0.12 ± 0.03, middle 0.69 ± 0.04, highlights 0.85 ± 0.03 (0 to 1); chroma 3.5 ± 3 C*.\nSound: -14 ± 1 LUFS; range 1.9 ± 2 LU; music bed.\nCut: 1 more lines in style.json.","ref":"4ef31f37a7d859a3","unmeasured":["no speech engine: 16 targets (pacing, captions cadence, captions look, music, open and close)","no persistent graphic in the reference: 3 targets (graphics)","fewer than 4 cuts: 1 target (rhythm)","no gradual transition in the reference: 1 target (transitions)"]},"warnings":["No speech engine is installed; caption and word targets are unmeasured."],"elapsed_ms":12709}
```

That edit has no zoom at all, yet the analyzer reported punch-ins of 1.3x: the three shots are 9:16 windows of different 16:9 clips, and it read the change of framing between two of them as a punch-in. Read the targets before you use them.

## Edit toward it

Merge the reference into the pack the edit uses:

```
cutscene pack import my-studio --reference <id>
```

The brief then carries a style section, the validator adds `style.*` warnings where the edit's own numbers sit outside a target, and `cutscene check --pack my-studio` measures the render against the targets as soft checks.

## Score a render

```
cutscene style-match out/cut/cut_9x16.mp4 --style <id, pack name or style.json path>
```

```json
{"status":"ok","result":{"score":0.25,"measured":8,"total":13,"misses":[{"name":"punch_in_median","target":1.1,"measured":1.2998,"tolerance":0.03,"unit":"ratio"},{"name":"shot_length_median_s","target":1.083,"measured":1.9333,"tolerance":0.3,"unit":"seconds"}],"closeness":46.1,"worst_group":"punch-in","unmeasured":["no gradual transition in the reference: 1 target (transitions)","no speech engine: 2 targets (captions look, captions cadence)","not measured on the edit: 2 targets (other)"],"detail":"out/.cache/reference/match31767f5e9e4ebeaf.json"},"elapsed_ms":4324}
```

(Two of the six misses shown; the result lists all of them.) `score` is the share of applicable targets the render meets within tolerance, the same number the `style_<target>` checks agree with. `closeness` is a weighted closeness to the style from 0 to 100 over the groups that could be measured, and `worst_group` names the group furthest off. Closeness is unvalidated: no blind study has yet tested whether a higher number looks closer to people.

## Measured

- A 30-second finished reel analyzed in 59.5 s cold at a load average of 20, with a peak of 1,873 MB of memory with mlx-whisper loaded in the process: 39 shots, 80.9 cuts per minute, 130.1 BPM, -11.8 LUFS.
- Edited toward that reel's targets, a demo edit's `style_match` score went from 0.433 to 0.871.
- The 7.7 s analysis above took 12.7 s at a load average of 9 on an Apple M4.

## Limits

- Cuts closer together than 6 frames are not reliably found.
- Caption targets need English speech and macOS (Apple Vision reads the captions).
- With no speech engine installed, every caption, word and speech-timed target is unmeasured.
- Framing changes between different clips can read as punch-ins, as in the example above.
- Two of the analyzer's accuracy gates need hand-marked truth sets of real videos and have not been run. The tests check the analyzer on generated edits whose cuts are known.

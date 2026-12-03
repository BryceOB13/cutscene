# The files in docs/assets

The only video linked from the README is the talk, [Edit With Agents at Gen AI DC](https://youtu.be/tV86svTVzSg) (Dec 1, 2026), hosted on YouTube. This folder holds the two renders the README shows, the text files behind its examples and one image the grade example needs.

The renders (`grade_match.mp4`, `grade_match.webp`, `lineup_reel.mp4`, `lineup_reel.webp`) and `grade_match/divider.png` are not under the MIT license. It carries the media license: [LICENSE-MEDIA.md](../../LICENSE-MEDIA.md). The edit lists, the run record, the LUT and its script are text and are MIT.

| File | What it is |
|---|---|
| `grade_match.mp4`, `grade_match.webp` | The grade example as rendered, and the same frames as an animated WebP at 960 wide, 30 frames a second |
| `lineup_reel.mp4`, `lineup_reel.webp` | The beat-cut demo reel as `cutscene demo` renders it, and the same frames as an animated WebP |
| `hero_edl.json` | The edit list an agent wrote in a recorded run, with three changes by hand |
| `agent_runs.json` | The record of three agent runs: model, client, tokens by type, list dollars, minutes, calls, result |
| `grade_match/` | The grade example's edit list, its spec, the LUT, the script that computes the LUT and the 4 px divider image |

## The recorded run

The edit list came from one run of the benchmark's `lineup_reel` task on the sample media:

```sh
uv run cutscene bench prep sample_shoot footage/clips footage/photos footage/audio
uv run cutscene bench run --task lineup_reel --model codex:gpt-6-astra --variant mcp --set sample_shoot --reps 1
```

Those two commands ran in a folder outside the repository that held a copy of the sample media as `footage/` and a `cutscene.toml` naming it. The run needs a logged-in Codex CLI and spends tokens: this one used 1,068,587 and cost $2.21 at list price. `agent_runs.json` has the full record.

Three things in the agent's file were changed by hand before it was committed, and nothing else:

1. `title`. The agent had used wording it read off the clothing.
2. The end card's `text` and `sub`. The same wording.
3. Source and music paths: `footage/` became `examples/media/`, so the file renders from a clone.

The committed edit list renders and checks from a clone:

```sh
uv run cutscene render docs/assets/hero_edl.json --out-dir out/hero --no-draft
uv run cutscene check out/hero --task lineup_reel        # 18 of 18
```

## The grade example

The grade example is one edit list. Its base segment is the ungraded camera-log clip. A clip overlay of the same frames, cropped to the right half and graded, covers the right half of the frame:

```sh
uv run cutscene render docs/assets/grade_match/edl.json --out-dir out/grade_match --no-draft
uv run cutscene check out/grade_match --spec @docs/assets/grade_match/spec.json      # 18 of 18
```

`grade_match/slog3_to_rec709.cube` is written by `grade_match/make_lut.py` from the published S-Log3 curve and the S-Gamut3.Cine to BT.709 matrix, with no exposure step. No camera maker's LUT file is copied. The set's other clips were graded one stop brighter; at that step this clip's white wall clips, so the example leaves it out.

## The three agent runs

`agent_runs.json` records one Codex run and two Claude Code runs on the sample media, all on Nov 24, 2026. The numbers come from each run's own record: cutscene's run record for the Codex run, and the client's final result record for the two Claude Code runs. The raw transcripts hold local paths and are not in the repository.

One run per setup is enough to show that a client connects and what a session costs. It is not enough to compare models, and nothing here does.

## The two animated WebPs

Every frame of each render, converted with libwebp's `img2webp` (the ffmpeg on this Mac has no WebP encoder). Made Dec 3, 2026 on an Apple M4 Mac:

```sh
uv run cutscene render docs/assets/grade_match/edl.json --out-dir out/grade_match --no-draft
mkdir -p g && ffmpeg -i out/grade_match/grade_match_16x9.mp4 -vf "scale=960:-2:flags=lanczos" g/f%04d.png
img2webp -loop 0 -lossy -q 80 -m 6 -d 33 -o docs/assets/grade_match.webp g/f*.png

uv run cutscene demo
mkdir -p l && ffmpeg -i out/demo/out/lineup_reel/lineup_reel_9x16.mp4 l/f%04d.png
img2webp -loop 0 -lossy -q 82 -m 6 -d 33 -o docs/assets/lineup_reel.webp l/f*.png
```

# The pictures in the README, and how each was made

Every picture here was rendered by cutscene from the sample media in [`examples/media`](../../examples/media/). The only steps outside cutscene are scaling, placing two cutscene outputs side by side and converting to GIF, one ffmpeg command each. All commands run from the repository root. GIFs have no sound; render the edit lists to hear the cuts on the beat.

Made on Nov 24 and 25, 2026 on an Apple M4 Mac, with ffmpeg 8.1. The hero and the carousel are from Nov 24; the two reels and the grade example were rendered again on Nov 25 from the edit lists as they stand.

The pictures here (every `.gif`, `.jpg` and `.png` file, `grade_match/divider.png` included) are not under the MIT license. They are made from the sample media and carry its license: [LICENSE-MEDIA.md](../../LICENSE-MEDIA.md). The edit lists, the run record, the LUT and its script are text and are MIT.

| File | Shows | Made from |
|---|---|---|
| `hero.gif` | The contact sheet an agent looked at, beside the reel rendered from the edit list it wrote | `hero_edl.json` |
| `hero_edl.json` | The edit list an agent wrote in a recorded run, with three changes by hand | see below |
| `agent_runs.json` | The record of three agent runs: model, client, tokens by type, list dollars, minutes, calls, result | see below |
| `gallery_lineup.gif` | The beat-cut demo reel | [`examples/demo/lineup_reel.json`](../../examples/demo/lineup_reel.json) |
| `gallery_ramp.gif` | The speed-ramp demo reel | [`examples/demo/ramp_reel.json`](../../examples/demo/ramp_reel.json) |
| `gallery_carousel.jpg` | The six slides of the demo carousel | [`examples/demo/carousel.json`](../../examples/demo/carousel.json) |
| `gallery_grade.gif` | Camera log on the left, the same frames graded on the right, in one render | `grade_match/edl.json` |
| `grade_match/` | The grade example's edit list, its spec, the LUT, the script that computes the LUT and the 4 px divider image | see below |

## The hero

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

The left half of the hero is the overview contact sheet from that run: the image the `contact_sheet` tool returned when the agent asked for all seven clips and eight photos at once. To make one like it:

```sh
uv run cutscene sheet examples/media/clips/*.mp4 examples/media/photos/*.jpg
```

The right half is the committed edit list, rendered and checked:

```sh
uv run cutscene render docs/assets/hero_edl.json --out-dir out/hero --no-draft
uv run cutscene check out/hero --task lineup_reel        # 18 of 18
```

Assembly, with `SHEET` set to the sheet's PNG:

```sh
ffmpeg -loop 1 -framerate 15 -i "$SHEET" -i out/hero/lineup_reel_9x16.mp4 -filter_complex \
  "[0]scale=376:560:flags=lanczos,pad=408:592:16:16:color=0x111111[l];\
[1]hqdn3d=4:4:8:8,fps=15,scale=316:560:flags=lanczos,pad=332:592:0:16:color=0x111111[r];\
[l][r]hstack=inputs=2:shortest=1,split[a][b];\
[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  -shortest -loop 0 docs/assets/hero.gif
```

## The gallery

The two reels are what `cutscene demo` renders:

```sh
uv run cutscene demo
ffmpeg -i out/demo/out/lineup_reel/lineup_reel_9x16.mp4 -filter_complex \
  "hqdn3d=4:4:8:8,fps=12,scale=252:448:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 docs/assets/gallery_lineup.gif
ffmpeg -i out/demo/out/ramp_reel/ramp_reel_9x16.mp4 -filter_complex \
  "hqdn3d=4:4:8:8,fps=12,scale=252:448:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 docs/assets/gallery_ramp.gif
```

The carousel's paths are relative to the sample media folder, so it renders from there:

```sh
cd examples/media
uv run cutscene photo validate ../demo/carousel.json
uv run cutscene photo render ../demo/carousel.json --out-dir ../../out/carousel
uv run cutscene photo check ../../out/carousel           # 11 pass, 1 soft failure, 1 skipped, of 13
cd ../..
ffmpeg -framerate 1 -pattern_type glob -i 'out/carousel/0*_s*.jpg' \
  -vf "scale=216:270:flags=lanczos,tile=6x1:padding=6:color=0x111111" -frames:v 1 -q:v 3 docs/assets/gallery_carousel.jpg
```

The grade example is one edit list. Its base segment is the ungraded camera-log clip. A clip overlay of the same frames, cropped to the right half and graded, covers the right half of the frame:

```sh
uv run cutscene render docs/assets/grade_match/edl.json --out-dir out/grade_match --no-draft
uv run cutscene check out/grade_match --spec @docs/assets/grade_match/spec.json      # 18 of 18
ffmpeg -i out/grade_match/grade_match_16x9.mp4 -filter_complex \
  "hqdn3d=4:4:8:8,fps=12,scale=540:304:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 docs/assets/gallery_grade.gif
```

`grade_match/slog3_to_rec709.cube` is written by `grade_match/make_lut.py` from the published S-Log3 curve and the S-Gamut3.Cine to BT.709 matrix, with no exposure step. No camera maker's LUT file is copied. The set's other clips were graded one stop brighter; at that step this clip's white wall clips, so the example leaves it out.

## The three agent runs

`agent_runs.json` records one Codex run and two Claude Code runs on the sample media, all on Nov 24, 2026. The numbers come from each run's own record: cutscene's run record for the Codex run, and the client's final result record for the two Claude Code runs. The raw transcripts hold local paths and are not in the repository.

One run per setup is enough to show that a client connects and what a session costs. It is not enough to compare models, and nothing here does.

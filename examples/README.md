# Examples

Every file here is complete: an edit an agent could have written, with a `reason` on each choice, that validates and renders as it stands. A JSON file cannot hold comments, so each folder has a README that explains its files.

| Folder | What is in it | Runs on |
|---|---|---|
| [`demo/`](demo/) | Three edits on real footage: a reel cut to the beat, a reel of speed ramps and a photo carousel, with preview frames, the commands and their real output | the sample media in `media/` |
| [`media/`](media/) | The sample set: seven clips, eight photos and one instrumental, with a manifest and its own license (CC BY-NC-ND 4.0) | |
| [`edl/`](edl/) | The `edl/1` format examples that the test suite validates and renders; together they use every feature of the format | the generated test set |
| [`notes/`](notes/) | A `notes/1` review: four notes on the talking-head format example | the generated test set |
| [`post/`](post/) | A `post/1` carousel on generated photos | the generated test set |

## The demo edits

| | Edit | Shows | Hard checks |
|---|---|---|---|
| <img src="demo/previews/lineup_reel.jpg" width="320" alt="Frames from the lineup reel"> | [`demo/lineup_reel.json`](demo/lineup_reel.json) | Cuts on the beat, 9:16 crops of 16:9 clips, crop keyframes, a punch-in, a photo push-in, half speed from 59.94 fps, a LUT look, a dissolve and a dip, a logo, a beat-anchored title, captions, a sound effect on a cut | 18 of 18 |
| <img src="demo/previews/ramp_reel.jpg" width="320" alt="Frames from the ramp reel"> | [`demo/ramp_reel.json`](demo/ramp_reel.json) | Speed curves fitted to whole beats, slow motion only from 59.94 fps footage, a pan across a photo, music started at bar 9 | 18 of 18 |
| <img src="demo/previews/carousel.jpg" width="320" alt="Six carousel slides"> | [`demo/carousel.json`](demo/carousel.json) | Six 4:5 slides at 1080x1350, one grade, alt text, a cover, a caption and a storyboard | 11 of 11 |

Run the two reels, their checks and three exports in one command, with no API key:

```sh
uv run cutscene demo
```

[`demo/README.md`](demo/README.md) has each edit's commands, their output, what to look at in each file and changes to try.

## Two kinds of footage

`demo/` runs on `media/`, real footage its owner licensed for these examples. `edl/`, `notes/` and `post/` run on the generated test set that `cutscene.core.synth.build_set` draws from code: test patterns, a click-track song and a spoken line with a transcript. The test suite only ever uses the generated set, so it needs no media files; [`edl/README.md`](edl/README.md) shows how to build that set and run a format example on it.

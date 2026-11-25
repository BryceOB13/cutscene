# Format examples

Reference edit lists for `edl/1`. Each one runs on the generated test set that `cutscene.core.synth.build_set` makes: test-pattern clips, photos, a click-track song and a spoken line with a transcript fixture, drawn by code so the test suite can run anywhere without real footage. The pictures are generated shapes on purpose. For edits on real footage, see [`../demo/`](../demo/).

The test suite validates and renders every file here (`tests/test_examples.py`, `tests/test_end_to_end.py`), and `tests/test_freeze.py` fails if `edl/1` gains a feature that no file here uses, so together these files cover the whole format.

| File | What it exercises |
|---|---|
| [`lineup.json`](lineup.json) | Clips, stills and a card cut to the beat of the song; crops, three looks, a `spin` and a `dip` transition, and a text overlay timed with `beat:N` anchors. |
| [`ramp.json`](ramp.json) | Speed curves fitted to whole beats; a 120 fps clip slowed to a quarter by frame selection; a voice line with the music ducked under it; a square rendition made with `crop_master`. |
| [`talking_head.json`](talking_head.json) | Cuts placed between words of the transcript, captions with emphasis, a cutaway clip overlay, a lower third, music ducked under the voice, and a 4:5 rendition with `keep_crop_center` and a per-segment crop override. |
| [`talking_head_pack.json`](talking_head_pack.json) | The same edit with the `example-studio` pack: the pack's logo, caption style, LUT and end-card template, room tone under the voice, and two sound effects anchored to `cut:2` and `caption:1`. The fullest example of captions, sound and pack assets. |

Two more formats sit beside this folder:

- [`../notes/revision.json`](../notes/revision.json) is a `notes/1` file: four review notes on `talking_head.json` (trim, caption text, music level, reframe), the kind a producer gives after a first cut. The `revision` task starts from it.
- [`../post/carousel.json`](../post/carousel.json) is a `post/1` file: three generated photos cropped to 4:5 under one look, with alt text, a caption, hashtags and a storyboard.

## Run one

The paths in these files are relative to the generated set's folder. Build the set, copy an edit list into it, and run cutscene from there:

```sh
uv run python -c "from cutscene.core.synth import build_set; build_set('out/synth')"
cp examples/edl/lineup.json out/synth/
cd out/synth
uv run cutscene validate lineup.json
uv run cutscene render lineup.json --out-dir out/lineup
```

`validate` returns 0 errors, 210 frames and 7.0 s. `render` without `--no-draft` makes a half-size draft: `out/lineup/draft/lineup_on_the_generated_test_set_master.mp4` at 180x320, 7 of 7 cuts on the beat. Building the set took 5 s on the development machine.

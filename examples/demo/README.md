# Demo edits

Three complete edits on the sample media in [`../media/`](../media/): a reel cut to the beat, a reel of speed ramps and a photo carousel. `cutscene demo` renders the two reels, runs the checks on them and exports one of them, with no API key and no network. Every number on this page is pasted from a real run.

| File | What it makes | Format |
|---|---|---|
| [`lineup_reel.json`](lineup_reel.json) | An 8-second 9:16 reel cut to the beat from five clips and a photo | `edl/1` |
| [`ramp_reel.json`](ramp_reel.json) | An 8-second 9:16 reel of speed ramps that land on the beat | `edl/1` |
| [`carousel.json`](carousel.json) | Six 4:5 photo slides under one grade, with alt text and a caption | `post/1` |

The source paths in these files are relative to `../media/`, the layout `cutscene demo` builds in its project folder. To run a file by hand, work from `examples/media/`, where a `cutscene.toml` sets the read roots and puts every render in `out/` at the repository root.

## Run all of them

```sh
uv run cutscene demo
```

The demo copies the sample set into `out/demo/`, then runs probe, beat grid, the pack brief, a contact sheet, a render of each reel (validate, render and checks in one call), the exports this install can write (SRT and Final Cut Pro 7 XML, and OpenTimelineIO with the `otio` extra) and a cost estimate. Its last lines in a fresh clone with the core packages only, on Nov 25, 2026 (an Apple M4 Mac at a load average of 4, shared with other jobs, so the time is an upper bound):

```
tokens handed: 3,356
image tokens: 896
model tokens: 0 (no model runs in the demo)
profile: quality (quality_max)
elapsed: 19.8 s
result: ok
```

The carousel is a `post/1` file, which the demo does not render; the commands for it are below. The reels render at 288x512, a little under the 342x608 window they crop from each clip, and stay short, because CI runs the whole demo with a 60-second limit on a two-core runner.

## Lineup reel

![Frames from the lineup reel: a title over the first shot, a back view, a close detail of a printed back, a pair, a photo, the slow-motion shot and the end card](previews/lineup_reel.jpg)

Five clips and one photo cut to a 125 BPM instrumental, every cut on a beat, with the example pack's look, logo and caption style. It is the edit to read first: it uses most of what `edl/1` can say about picture.

What to look at in the file:

- `timeline`: 30 fps at 288x512. Each segment's `duration` is a whole number of 0.48 s beats, so the cuts land at 1.44, 2.40, 3.36, 4.32, 5.28 and 7.20 s.
- `crop` on every clip: a 342x608 window of the 1080x608 source, which is 9:16. On `l8` the crop has keyframes (`[position, [x, y, w, h]]`) so the window follows the subject.
- `zoom: 1.1` on `l4`, a punch-in inside the pack's range of 1.08 to 1.12.
- `l6` is a `still` with crop keyframes, which makes a slow push in on a photo.
- `speed: 0.5` on `l8`, the 59.94 fps clip. Half speed on a 30 fps timeline shows each camera frame once, so the validator accepts it. The same speed on a 29.97 fps clip draws a `real_fps_low` warning (see "Try changing it").
- `looks.house`: the pack's LUT (`pack:looks/warm.cube`) and then an `eq` filter, used by every segment.
- `transitions`: a 0.24 s `dissolve` into the slow shot and a 0.3 s `dip` into the end card.
- `overlays`: the pack's logo from 0 to `end` (the end card included, which the `logo_persistent` check asks for), and a title whose `from` and `to` are beat anchors (`beat:0`, `beat:4`). The pack measures positions on a 1080x1920 canvas, so the logo's x 60, y 350, 180 px wide becomes x 16, y 92, 48 px wide here.
- `captions`: five cues in the `plate` style that label each part of the reel.
- `audio`: the music from frame 0 with a fade out, the pack's whoosh anchored to `cut:5`, and a master at -14 LUFS with a -1 dBTP ceiling.
- `reason` on every segment and overlay: why the editor made that choice, in one sentence.

Commands, from the repository root:

```sh
cd examples/media
uv run cutscene validate ../demo/lineup_reel.json --spec '{"format": "lineup"}'
uv run cutscene render ../demo/lineup_reel.json --out-dir ../../out/lineup_reel --no-draft
uv run cutscene check ../../out/lineup_reel --spec '{"format": "lineup"}'
uv run cutscene export ../demo/lineup_reel.json --target fcpxml --out-dir ../../out/lineup_reel_export
```

What they returned (load average near 5, so times are upper bounds):

| Step | Result |
|---|---|
| validate | 0 errors, 245 frames, 8.167 s |
| render | `out/lineup_reel/lineup_reel_9x16.mp4`, 245 frames, -14.0 LUFS, true peak -2.4 dBTP, 6 of 6 cuts on the beat; every frame decoded and matched to its row in `provenance.csv`; 4.5 s |
| check | 18 of 18 hard checks pass. 9 of 13 soft style targets pass; the four that differ are the speed-change share, the slow-motion share and two caption measures, because the example pack's style targets were measured from talking-head edits. 8.6 s |
| export | `lineup_reel.xml` (Final Cut Pro 7 XML), `lineup_reel.srt` and `lineup_reel_house.cube`. Read back: 7 of 7 segments with their frames and source ranges, 12 of 12 crops within 1 px. The look, the title, the caption style and the audio mix are listed as dropped or approximated, with the reason for each |

## Ramp reel

![Frames from the ramp reel: a front view, a second front view, a printed back pulled tight, a full-length back view, a photo of a back with hands behind the head, and the end card](previews/ramp_reel.jpg)

Four clips with speed curves and one panned photo. Every ramp is fitted to a whole number of beats, and only the 59.94 fps clip ever plays slower than real time.

What to look at in the file:

- `speed` as a curve: a list of `[position, speed]` keyframes. The renderer scales the curve so the segment lasts exactly its `duration`, so a ramp that starts at four times speed (`r4`) still ends on the beat.
- `r1` slows to half speed on the 59.94 fps clip, so the slowed frames are camera frames. The 29.97 fps clips (`r2`, `r3`, `r4`) only ramp between real time and faster.
- `r5` pans across a photo with two crop keyframes.
- `audio.music.in: 15.36`: the music starts at bar 9 of the track.
- No `looks`: the clips keep the grade they were shot and graded with. The lineup reel shows a look.

Commands:

```sh
cd examples/media
uv run cutscene validate ../demo/ramp_reel.json --spec '{"format": "ramp"}'
uv run cutscene render ../demo/ramp_reel.json --out-dir ../../out/ramp_reel --no-draft
uv run cutscene check ../../out/ramp_reel --spec '{"format": "ramp"}'
```

| Step | Result |
|---|---|
| validate | 0 errors, 230 frames, 7.667 s |
| render | `out/ramp_reel/ramp_reel_9x16.mp4`, 230 frames, -14.1 LUFS, true peak -2.2 dBTP, 5 of 5 cuts on the beat; 3.7 s |
| check | 18 of 18 hard checks pass. 6 of 13 soft style targets pass, 3 cannot be measured on a reel with no captions or punch-ins, and 4 differ from the talking-head targets of the example pack (median shot length, speed changes, slow motion, dissolves). 5.0 s |

## Carousel

![Six carousel slides: front view, back view, waist-up front view, front view with hands at the hips, back view with hands behind the head, and two people turned toward each other](previews/carousel.jpg)

Six photos cropped to 4:5 at 1080x1350 under one grade, with alt text, a cover, a caption and a storyboard. Every crop is at least 1080 px wide, so no slide is enlarged.

What to look at in the file:

- `slides[].crop`: `[0, 150, 1200, 1500]` is the full width of a 1200x1800 photo at 4:5; `s3` uses a tighter `[60, 200, 1080, 1350]` for the waist-up frame.
- `looks.shoot`: one grade for every slide. The render writes it as a `.cube` file beside the slides.
- `alt` on every slide describes what is in the picture; `photo validate` reports a slide without it as an error.
- `storyboard`: one line per slide on why it sits where it does.

Commands:

```sh
cd examples/media
uv run cutscene photo validate ../demo/carousel.json
uv run cutscene photo render ../demo/carousel.json --out-dir ../../out/carousel
uv run cutscene photo check ../../out/carousel
```

| Step | Result |
|---|---|
| validate | 0 errors, 0 warnings |
| render | six JPEGs at 1080x1350 (`01_s1.jpg` to `06_s6.jpg`), `post.json` and `shoot.cube`; each slide verified for size, ICC profile and JPEG error |
| check | 11 of 11 hard checks pass. Of the two soft checks, `photo_report` fails because no agent wrote a `REPORT.md` for this run, and `photo_person_box` is skipped on OpenCV 5 without its face model |

## Try changing it

Each change below was made to a copy of `lineup_reel.json`; the output is what cutscene printed.

**Slow a 29.97 fps clip to half speed.** Set `"speed": 0.5` on `l3` (and `"out": 1.28`, so the source span fits):

```
warning /video/1/duration real_fps_low: clip l3 shows 15.0 real frames per second at its slowest (30 fps at 0.5x); the floor is 23.976
  fix: set duration to 0.6 or less
```

**Push a crop past the edge of the frame.** Set the crop of `l3` to `[800, 0, 342, 608]`:

```
error /video/1/crop crop_inside_source: crop [800, 0, 342, 608] runs 62 px past the right edge of the 1080x608 source
  fix: set crop to [738, 0, 342, 608]
```

**End the logo before the end card.** Set the logo overlay's `"to"` to `"cut:5"`. The edit validates, and the check on the render catches it:

```
logo_persistent (hard): The logo is found at x 16, y 93, 48 px wide (within 8 px) in 11 of 16 sampled frames; 99% are needed.
```

**Add a 4:5 version.** Append a rendition and render again; one edit gives both files:

```json
{"id": "4x5", "width": 288, "height": 360, "reframe": "keep_crop_center"}
```

The validator warns that the title at the top falls outside the 4:5 window, and gives the value that fixes it:

```
warning /overlays/1 overlay_on_canvas: text overlay title at [16, 32, 256, 22] is not visible in rendition 4x5
  fix: set y to 76
```

The demo reels have one rendition each to keep `cutscene demo` inside the 60-second limit its CI step enforces.

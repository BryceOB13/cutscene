# Exports

This page lists the formats `cutscene export` writes, what each keeps, approximates and drops, and how each export is checked. An export is one-way: cutscene writes the file and does not read your later changes back into the edit.

```
cutscene export edl.json --target <target> --out-dir out/<folder>
```

Every export validates the edit first, refuses to replace a file without `--overwrite`, writes `export.json` (`export/1`), and then reads back every file it wrote: each must exist with the sha256 recorded for it, and the target's own round trip must hold. The result names every part of the edit in exactly one of three lists, `kept`, `approximated` or `dropped`, so you know what the other format lost. Every export result is under 350 tokens, a budget held by tests.

## Targets

| Target | Files | Needs | Round trip |
|---|---|---|---|
| `srt`, `vtt` | `<name>.srt` or `<name>.vtt` | nothing | The file is parsed back; every cue's text matches, and its times within 1 ms |
| `otio` | `<name>.otio`, a `.cube` per look, an SRT sidecar | `uv sync --extra otio` | Read back with opentimelineio: track layout, every clip's source range, and the duration within one frame |
| `fcpxml` | `<name>.xml` (Final Cut Pro 7 XML, `xmeml` version 5), a `.cube` per look, an SRT sidecar | nothing | Parsed back: segment count, every segment's frames and source range, every rendition's crops within 1 px |
| `remotion` | `<name>_remotion/`, a Remotion project | node 20 to render it | `src/edit.json` is read back and compared with the edit, and every link in `public/` is followed |
| `capcut` | `capcut/`, one rendered file per segment, `captions.srt`, `cutlist.json`, `README.txt` | nothing | Every segment file is probed: frame count and duration match the plan within one frame; the SRT is parsed back |

`<name>` is the edit's `title` in lowercase letters, digits and underscores.

### SRT and VTT

One file from `captions.cues`. Each cue's times are snapped to the timeline's frame grid, the grid the burn-in uses, then written to the millisecond, so a player shows each cue on the frames the render does. Emphasis becomes plain text and styling is dropped. The parser also reads caption files other tools wrote (byte-order marks, CRLF, missing cue numbers, VTT settings and blocks, inline markup): 80 SRT and VTT files written by another tool parsed into 266 cues with no failures.

### OpenTimelineIO

- `V1` is the storyline. A clip's source range starts at its first source frame; a constant speed is a `LinearTimeWarp`; a speed ramp becomes constant-speed pieces cut at its keyframes, each starting on the source frame the render shows there. A still is an image clip, a card a `SolidColor` generator, a dissolve an `SMPTE_Dissolve`.
- `V2` and up hold image overlays and cutaways. `A1` to `A4` are the voice, ambience, music and sound-effect buses.
- Markers mark each cut whose segment has a `reason`, each dip and spin, each text overlay, and each clip's crop, zoom and look.

OTIO's core schema has no spatial transform, so crop, zoom and overlay position are stored in each clip's metadata under `cutscene` and listed as dropped. Use the Final Cut Pro 7 XML export when crops must survive.

### Final Cut Pro 7 XML

cutscene writes this format itself, because the OpenTimelineIO adapter does not carry crop. One sequence per rendition, at the rendition's size:

- Video track 1 is the storyline. Each clip item has a Basic Motion filter (scale and center), a Crop filter in percent of the source, and a Time Remap filter for a speed other than 1. The crop is the exact rectangle the render shows for that rendition; a moving crop gets a keyframe on every output frame. A ramp becomes constant-speed pieces. A card is a Color matte.
- A dissolve is a centered Cross Dissolve. A dip is an Opacity filter on the clips beside the cut.
- Tracks 2 and up hold image overlays and cutaways, placed with Basic Motion and Crop and faded with Opacity. Audio tracks 1 to 4 are the four buses.
- Sequence markers mark each cut with a `reason`, each spin and each text overlay.

Looks, caption styling and mix automation are dropped; each look is written beside the file as a `.cube`, and the captions as an SRT sidecar. Final Cut Pro 7 XML is not the FCPXML format of current Final Cut Pro releases.

### Remotion

A Remotion project that draws the same cut: the template that ships with cutscene (`package.json` with every version pinned, `package-lock.json`, TypeScript components), `src/edit.json` with every frame position, crop, transition weight and overlay box computed by cutscene, and `public/`, a link to the folder of every source (never a copy).

- Each segment is a `Sequence` at the frames cutscene's layout gives; a clip is `OffthreadVideo`, placed so the frame Remotion extracts is the frame cutscene's frame map names.
- Crops are drawn as CSS position and size. Dissolves, dips and spins use the renderer's own weights and angles.
- A look's color part is fitted: the look runs through ffmpeg on a calibration image and an SVG color matrix plus per-channel curves are fitted to the result, with the fit's error written into `edit.json`. Blur and vignette map to SVG and CSS; sharpening and grain are dropped.
- Mix automation (ducking, the voice chain, the loudness target) is dropped.

The export runs no `npm install`. To render, install the project's locked packages yourself (`npm ci` in the project folder) and use Remotion's CLI. A CI job renders an exported project with node 20 on every push: frames Remotion renders from it matched cutscene's own render at 39.5 dB mean PSNR over 10 frames, and each named the right source frame. Remotion has its own license, separate from cutscene's; read it before you use the project.

### CapCut handoff

`--target capcut` renders each storyline segment to its own file (`NN_<segment id>.mp4`) with crop, zoom, look and speed baked into the pixels, plus `captions.srt`, `cutlist.json` (every file in order with its duration, and the music, sound effects, transitions and overlays to place by hand) and `README.txt` with the same steps in sentences. It works with any CapCut version, because it writes ordinary video files. Each segment file decodes to exactly its planned frame count.

The experimental draft writer (`--experimental-capcut`, with `--options template=<a draft folder you saved in CapCut>`) refuses every template until a CapCut version has a recorded manual import, and none has. It also refuses while CapCut runs, and it zips the template before touching it.

## What survives where

| Part of the edit | SRT, VTT | OTIO | FCP 7 XML | Remotion | CapCut handoff |
|---|---|---|---|---|---|
| Cut points and source ranges | | kept | kept | kept | kept, as files |
| Constant speed | | kept | kept | kept | baked in |
| Speed ramps | | constant-speed pieces | constant-speed pieces | constant-speed pieces | baked in |
| Crop and zoom | | dropped (metadata and marker) | kept | kept | baked in |
| Looks | | `.cube` beside the file | `.cube` beside the file | fitted color matrix and curves | baked in |
| Dissolves | | kept | kept | kept | listed in `cutlist.json` |
| Dips and spins | | markers | dips as opacity; spins as markers | kept | listed in `cutlist.json` |
| Image overlays and cutaways | | kept, upper tracks | kept, upper tracks | kept | listed in `cutlist.json` |
| Cards | | color generators, text in markers | color mattes, text in markers | kept | baked in, as segment files |
| Text overlays | | markers | markers | kept | listed in `cutlist.json` |
| Captions | kept, as text | SRT sidecar | SRT sidecar | kept | `captions.srt` |
| Music, voice, sound effects | | kept, four buses | kept, four buses | kept | listed in `cutlist.json` |
| Ducking, voice chain, loudness target | | dropped | dropped | dropped | dropped |

An empty cell means the format does not carry that part. The exact lists for any one edit are in the result and in `export.json`. On a 9-segment reel and a 7-segment talking-head cut, all 8 of their SRT, VTT, OTIO and FCP 7 XML exports read back, and every part of each edit was listed as kept, approximated or dropped.

## Opening exports in an editing app

No import into a specific editing app has been recorded for this page. The round-trip checks above read the files back with cutscene's own readers and with opentimelineio; they show the files hold what the edit says, not how a given app version interprets them.

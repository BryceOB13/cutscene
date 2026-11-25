# edl/1 reference

This page is the reference for `edl/1`, the edit decision list an agent writes and cutscene renders: how time, position and crops work, the anchors, every field with its type, unit and default, the rendering features, and every rule the validator applies. The field tables, the feature list and the rule list are generated from `schema/edl-1.schema.json` and the code by `docs/internals/generate.py`, so they match the build.

`cutscene schema edl` prints the JSON Schema. Over MCP it is the resource `cutscene://schema/edl/1`. Complete edit lists to read are in `examples/demo/` (on the sample media) and `examples/edl/` (format examples that run on the generated test set).

## A worked example

The edit list behind the README's hero, written by an agent in a recorded run and shortened here. The whole file is [assets/hero_edl.json](assets/hero_edl.json):

```jsonc
{
  "schema": "edl/1",
  "title": "Lineup reel",
  "timeline": { "fps": "30/1", "width": 360, "height": 640, "background": "#171916" },
  "renditions": [{ "id": "9x16", "width": 360, "height": 640 }],
  "sources": {
    "black": { "path": "examples/media/clips/hand_on_hip.mp4" },
    "white": { "path": "examples/media/photos/look_04.jpg" }
    // four more sources
  },
  "video": [
    { "id": "black", "kind": "clip", "source": "black", "in": 0.8, "out": 1.7667, "duration": 0.9666666666666667,
      "crop": [450, 0, 342, 608], "audio": "none",
      "reason": "Open on the confident hand-on-hip pose, black sweatshirt graphic clear and elbow inside crop." },
    { "id": "white", "kind": "still", "source": "white", "duration": 0.9666666666666667,
      "crop": [140, 0, 760, 1350],
      "reason": "White sweatshirt front: direct gaze and balanced pose, distinct light look." },
    // four more looks
    { "id": "endcard", "kind": "card", "duration": 0.9666666666666667, "text": "Six looks", "sub": "Cut on the beat",
      "ink": "#F5F3EC", "ground": "#252923",
      "reason": "Short brand sign-off after a six-frame dip, held for two beats." }
  ],
  "transitions": [{ "into": "endcard", "kind": "dip", "duration": 0.2, "color": "#000000" }],
  "audio": {
    "music": { "file": "examples/media/audio/beat_125bpm.m4a", "in": 3.364, "gain_db": 0, "fade_out": 0.15,
               "reason": "Start on the loud bar; half-bar changes every two beats." },
    "master": { "lufs": -14, "true_peak_db": -1.2 }
  }
}
```

A crop of a 16:9 clip is `[x, y, width, height]` in source pixels: 342 by 608 is the 9:16 window of a 1080x608 clip. Copy the file, change one crop to an odd number, and the validator answers before anything renders:

```console
$ uv run cutscene validate out/my_edl.json --spec lineup_reel > /dev/null
cutscene validate: ok (301 ms)
  ok: no
  errors: 1
  error /video/2/crop crop_even_for_420: crop [369, 0, 342, 608] is not all even whole numbers, which 4:2:0 video needs Fix: set crop to [368, 0, 342, 608]
```

Render the real file and every output frame gets a row. The first clip ends at frame 28, the photo starts at 29, and the card holds to frame 201:

```console
$ uv run cutscene render docs/assets/hero_edl.json --out-dir out/hero --no-draft
$ uv run cutscene check out/hero --task lineup_reel
$ sed -n '1p;2p;30p;31p;203p' out/hero/provenance.csv
out_frame,rendition,kind,source_id,source_frame,transform_id
0,9x16,clip,black,24,t18bf33e
28,9x16,clip,black,51,t18bf33e
29,9x16,still,white,0,t3af0a58
201,9x16,card,endcard,0,t7ab6fba
```

Three properties, each one you can test:

1. **The same file, the same frames.** Render twice and compare `framemd5` output.
2. **A row per frame.** `provenance.csv` has as many rows as the video has frames, and the render fails if it does not.
3. **Checks do not trust the edit list.** `cutscene check` decodes the files and measures them: loudness, true peak, black, freezes, cuts against the beat grid.

The commands run from the repository root. `out/my_edl.json` is a copy of the hero's file with the third segment's crop moved one pixel.

## The shape of an edit

```json
{
  "schema": "edl/1",
  "title": "First cut",
  "pack": "example-studio",
  "timeline": { "fps": "30000/1001", "width": 1080, "height": 1920 },
  "renditions": [
    { "id": "9x16", "width": 1080, "height": 1920 },
    { "id": "4x5", "width": 1080, "height": 1350 }
  ],
  "sources": { "intro": { "path": "footage/intro.mov" } },
  "looks": { "warm": { "intent": "Warm skin, cool shadows.", "lut": "pack:looks/warm.cube" } },
  "video": [
    { "id": "v1", "kind": "clip", "source": "intro", "in": 3.412, "out": 7.98,
      "crop": [656, 0, 608, 1080], "look": "warm", "reason": "Opens on the first word." },
    { "id": "end", "kind": "card", "duration": 1.5, "text": "One sentence on what this was." }
  ],
  "transitions": [],
  "overlays": [],
  "captions": { "style": "plate", "cues": [] },
  "audio": { "master": { "lufs": -14.0, "true_peak_db": -1.0 } }
}
```

Only `schema`, `timeline` and `video` are required. Unknown keys are errors: a field that is not in the schema is not rendered, so the validator refuses it instead of ignoring it.

## Units and the time model

- **Times** are seconds as decimals. Each time is mapped to the output frame grid by rounding half to even on the decimal as written (`0.55` at 30 fps is frame 16). A segment's first and last frame come from the cumulative durations snapped to the grid, so rounding never accumulates from one segment to the next.
- **Frame rates** are rationals written as strings: `"30/1"`, `"30000/1001"`, `"24000/1001"`.
- **Positions** inside a clip run from 0 at `in` to 1 at `out`, a fraction of the source span whatever the speed. Inside a still, a card or an overlay a position is a fraction of the time on screen.
- **Crops** are `[x, y, w, h]` in source pixels in display orientation (after rotation metadata), each an even whole number because the pipeline is 4:2:0. A crop can be a list of `[position, [x, y, w, h]]` keyframes.
- **Overlay positions** are master pixels. **Gain** is dB. **Colors** are `#RRGGBB`.
- **Speed** is a number from 0.05 to 20, or `[position, speed]` keyframes, linear between keyframes and held outside them. Slow motion repeats source frames and fast motion drops them; nothing is interpolated. `duration` on a clip scales the whole speed curve by one factor so the segment lasts exactly that long, which is how a cut lands on a beat.
- **Paths** resolve against the project folder, not the folder of the edit list. `pack:<path>` resolves inside the pack named by the top-level `pack` key.

`reason`, `quote`, `title` and `notes` are notes for people. The renderer ignores them; the review page shows them.

## Anchors

An overlay's `from` and `to` and a sound effect's hit time accept an anchor in place of seconds: an event on the output timeline, with an optional offset in seconds. Caption cues take seconds.

| Anchor | Means |
|---|---|
| `start`, `end` | The start and end of the timeline |
| `cut:k` | Where the segment at zero-based index `k` starts. `cut:0` is the start, `cut:n` (n segments) the end |
| `segment:ID` | Where the segment with that id starts |
| `beat:N` | Beat N of the music on the output timeline, counted from 0. Needs `audio.music` |
| `caption:N` | Where caption cue N starts, counted from 0 |
| `...+s`, `...-s` | An offset: `segment:v4+0.5`, `caption:2-0.1`, `end-1.5` |

A beat anchor needs a beat grid; the validator reports `beat:N` past the music's last beat with the count it found.

## Transitions and renditions

A transition never changes the timeline's length or any segment's start. A dissolve or a spin of `duration` seconds is centered on its cut: the outgoing segment plays past its out point and the incoming one starts before its in point, each by half the duration, so both clips need that much extra source (a still or a card needs none). A dip fades to a color over the first half and up from it over the second half, and needs no extra source.

Graphics (overlays, captions, cards) are placed in master pixels. Each rendition shows a centered window of the master canvas with the rendition's shape, scaled to its size. The picture under the graphics follows the rendition's `reframe` rule: `keep_crop_center` keeps each segment's crop centered and reshapes it, `crop_master` crops the rendered master. A rendition's `crops` map overrides the crop for named segments.

## Looks

A look has an `intent` (one sentence, shown on the review page) and a `.cube` LUT, a list of filters, or both, applied in that order. Filters come from an allowlist; nothing else reaches ffmpeg:

<!-- BEGIN GENERATED: look-filters -->
`eq`, `curves`, `colorbalance`, `colortemperature`, `hue`, `vibrance`, `unsharp`, `vignette`, `noise`, `gblur` (10 filters).
<!-- END GENERATED: look-filters -->

## Fields

<!-- BEGIN GENERATED: edl-fields -->
### Top level

An edit decision list for cutscene. Times are seconds, positions run from 0 to 1, crops are [x, y, w, h] in source pixels in display orientation, gain is dB, colors are #RRGGBB and frame rates are rationals such as 30000/1001. The x-unit keyword gives each field's unit.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `schema` | `"edl/1"` | enum | required | Format name and major version. |
| `title` | string or null | text | `null` | A name for this edit. Used on the review page. |
| `notes` | string or null | text | `null` | Free text for people reading the file. The renderer ignores it. |
| `pack` | string or null | id | `null` | Name of the context pack that pack: paths resolve inside. Required when any pack: path is used. |
| `timeline` | [Timeline](#timeline) |  | required | Frame rate, master size and background. |
| `renditions` | array of [Rendition](#rendition) |  |  | Output sizes. Omitted or empty: one output named master at the timeline's size. |
| `sources` | object |  |  | Footage files by id. |
| `looks` | object |  |  | Named grades by id. |
| `video` | array of [ClipSegment](#clipsegment) or [StillSegment](#stillsegment) or [CardSegment](#cardsegment) |  | required | The storyline: segments played in order. |
| `transitions` | array of [CutTransition](#cuttransition) or [DissolveTransition](#dissolvetransition) or [DipTransition](#diptransition) or [SpinTransition](#spintransition) |  |  | Transitions at cuts. A cut with no entry here is a plain cut. |
| `overlays` | array of [ImageOverlay](#imageoverlay) or [ClipOverlay](#clipoverlay) or [TextOverlay](#textoverlay) |  |  | Images, cutaways and text over the storyline, drawn in order with later entries on top. Captions are drawn above all of them. |
| `captions` | [Captions](#captions) or null |  | `null` | Caption style and cues. |
| `audio` | [Audio](#audio) |  |  | Voice, ambience, music, sound effects and the master loudness. |

### AmbienceBed

Room tone or atmosphere under the edit.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `file` | string | path | required | The sound file. |
| `in` | number | seconds | `0.0` | Where playback starts, in seconds into the file. |
| `start` | number or string | seconds or anchor | `0.0` | When it starts on the output timeline. |
| `end` | number or string | seconds or anchor | `"end"` | When it stops on the output timeline. |
| `gain_db` | number | dB | `-24.0` | Gain on this bed. |
| `loop` | boolean | boolean | `true` | Repeat the file when it is shorter than the span it covers. |
| `fade_in` | number | seconds | `0.25` | Fade-in length in seconds. |
| `fade_out` | number | seconds | `0.25` | Fade-out length in seconds. |

### Audio

The audio buses. Everything is mixed as one continuous graph over the timeline.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `voice` | [VoiceBus](#voicebus) |  |  | The voice bus and its chain. |
| `ambience` | array of [AmbienceBed](#ambiencebed) |  |  | Room tone and atmosphere beds. |
| `music` | [MusicBed](#musicbed) or null |  | `null` | The music track. |
| `sfx` | array of [SfxEvent](#sfxevent) |  |  | Sound effects, each tied to a time or an event. |
| `master` | [Master](#master) |  |  | Loudness target and true-peak ceiling of the final mix. |

### Captions

Captions for the edit. One cue list feeds the burn-in and the SRT, so they match.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `style` | string or null | path | `null` | The caption style: a built-in name (plain, plate) or pack:captions/<name>, a style file in the pack. Omitted: the pack's caption style, else plain. |
| `burn_in` | boolean | boolean | `true` | Draw the cues into the picture. False keeps them for SRT and VTT export only. |
| `cues` | array of [Cue](#cue) |  |  | The cues in time order. caption:N anchors count them from 0. |

### CardSegment

A title card: text on a flat ground, or an HTML template from a pack.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string | id | required | Unique id of this segment. Anchors, rendition crop overrides and review notes refer to it. |
| `reason` | string or null | text | `null` | Why this segment is in the cut. The renderer ignores it; the review page shows it. |
| `quote` | string or null | text | `null` | The words spoken in this segment, copied from the transcript. The renderer ignores it. |
| `kind` | `"card"` | enum | required | Segment kind. |
| `duration` | number | seconds | required | Time on screen in seconds. |
| `text` | string or null | text | `null` | The card's main line. Omitted with no template: a plain card in the ground color. |
| `sub` | string or null | text | `null` | A smaller second line under the main line. |
| `template` | string or null | path | `null` | An HTML template from the pack that draws the card. text and sub fill its {{text}} and {{sub}} placeholders. Needs Chrome. |
| `ink` | string or null | hex color | `null` | Text color. Omitted: the pack's ink color, else white. |
| `ground` | string or null | hex color | `null` | Ground color. Omitted: the pack's ground color, else the timeline background. |

### ClipOverlay

A cutaway: a video source shown over the storyline while the storyline's sound continues.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string or null | id | `null` | Optional id, so review notes can name this overlay. |
| `from` | number or string | seconds or anchor | `0.0` | When it appears: seconds on the output timeline, or an anchor such as cut:3 or segment:v4+0.5. |
| `to` | number or string | seconds or anchor | `"end"` | When it disappears: seconds on the output timeline, or an anchor. end is the end of the timeline. |
| `x` | number | pixels | `0.0` | Left edge in master pixels. |
| `y` | number | pixels | `0.0` | Top edge in master pixels. |
| `w` | number or null | pixels | `null` | Width in master pixels. Omitted: the image's own width, the master width for a clip, or the width left of the right edge for text. |
| `h` | number or null | pixels | `null` | Height in master pixels. Omitted: follows from the width and the content's shape. |
| `opacity` | number | fraction | `1.0` | Opacity from 0 (invisible) to 1 (solid). |
| `fade_in` | number | seconds | `0.0` | Fade-in length in seconds, starting at from. |
| `fade_out` | number | seconds | `0.0` | Fade-out length in seconds, ending at to. |
| `reason` | string or null | text | `null` | Why this overlay is here. The renderer ignores it. |
| `kind` | `"clip"` | enum | required | Overlay kind. |
| `source` | string | id | required | Id of a video entry in sources. |
| `in` | number | seconds | `0.0` | Where the cutaway starts in its source, in seconds. It runs for the overlay's time on screen times speed. |
| `speed` | number | ratio | `1.0` | Constant playback rate of the cutaway. |
| `crop` | [integer, integer, integer, integer] or null | pixels | `null` | The part of the source to show, in source pixels in display orientation. Omitted: the largest centered rectangle of the overlay's shape. |
| `look` | string or null | id | `null` | Id of an entry in looks. |
| `audio` | `"none"` or `"ambience"` | enum | `"none"` | Where the cutaway's own sound goes. none drops it. |
| `gain_db` | number | dB | `0.0` | Gain on the cutaway's own sound when audio is ambience. |

### ClipSegment

A span of a video source.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string | id | required | Unique id of this segment. Anchors, rendition crop overrides and review notes refer to it. |
| `reason` | string or null | text | `null` | Why this segment is in the cut. The renderer ignores it; the review page shows it. |
| `quote` | string or null | text | `null` | The words spoken in this segment, copied from the transcript. The renderer ignores it. |
| `kind` | `"clip"` | enum | required | Segment kind. |
| `source` | string | id | required | Id of an entry in sources. |
| `in` | number | seconds | required | Where the span starts in the source, in seconds from the source's first frame. Snapped to the nearest source frame. |
| `out` | number | seconds | required | Where the span ends in the source, in seconds. Exclusive, and snapped to the nearest source frame. |
| `speed` | number or array of [number, number] | ratio, or [fraction, ratio] pairs | `1.0` | Playback rate from 0.05 to 20: one number, or [position, speed] keyframes where position runs from 0 at in to 1 at out. 0.5 is half speed. Linear between keyframes, held outside them. Frames are repeated or dropped, never interpolated. |
| `duration` | number or null | seconds | `null` | Exact length on the timeline in seconds. When set, the whole speed curve is scaled by one factor so the segment lasts this long, which is how a cut lands on a beat. |
| `crop` | [integer, integer, integer, integer] or array of [number, [integer, integer, integer, integer]] or null | pixels | `null` | The part of the source to show: [x, y, w, h] in source pixels in display orientation, each an even whole number, or [position, [x, y, w, h]] keyframes for a crop that moves. Omitted: the largest centered rectangle of the master's shape. |
| `zoom` | number | ratio | `1.0` | Punch-in factor about the crop's center. 1.1 shows the middle 1/1.1 of the crop. |
| `look` | string or null | id | `null` | Id of an entry in looks. |
| `audio` | `"voice"` or `"ambience"` or `"none"` or null | enum | `null` | Where this clip's own sound goes. Omitted: voice when speed is exactly 1, none otherwise. A clip with any other speed must not ask for voice. |
| `gain_db` | number | dB | `0.0` | Gain on this clip's own sound, before the bus chain. |

### Cue

One caption: its words and when they are on screen.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `from` | number | seconds | required | When the cue appears, in seconds on the output timeline. |
| `to` | number | seconds | required | When the cue disappears, in seconds on the output timeline. |
| `text` | string | text | required | The words on screen. A line break may be written as \n; otherwise lines are wrapped to the style's limit. |
| `emphasis` | array of string | text |  | Words or phrases of text to draw in the accent color. Each must occur in text. SRT export writes them as plain text. |

### CutTransition

A plain cut. Cuts are the default, so this entry is only ever a note to the reader.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `into` | string or `"end"` | id | required | The segment this transition leads into: it happens at that segment's start. "end" puts it at the end of the timeline (dip only). |
| `kind` | `"cut"` | enum | required | Transition kind. |

### DipTransition

A dip to a color: out to the color before the cut, up from it after. At the first segment or at end it is a fade in or a fade out.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `into` | string or `"end"` | id | required | The segment this transition leads into: it happens at that segment's start. "end" puts it at the end of the timeline (dip only). |
| `kind` | `"dip"` | enum | required | Transition kind. |
| `duration` | number | seconds | required | Total length in seconds, half before the cut and half after. At the first segment or at end the whole length is one fade. |
| `color` | string or null | hex color | `null` | The color to dip to. Omitted: the timeline background. |

### DissolveTransition

A cross dissolve centered on the cut. Both sides need duration/2 of extra source.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `into` | string or `"end"` | id | required | The segment this transition leads into: it happens at that segment's start. "end" puts it at the end of the timeline (dip only). |
| `kind` | `"dissolve"` | enum | required | Transition kind. |
| `duration` | number | seconds | required | Total length of the dissolve in seconds, half before the cut and half after. |

### Duck

Lower the music while another bus is active.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `under` | `"voice"` | enum | `"voice"` | The bus that pushes the music down. |
| `depth_db` | number | dB | `12.0` | How far the music sits under the voice while the voice is active. |
| `attack_ms` | number | milliseconds | `50.0` | How fast the music drops when the voice starts. |
| `release_ms` | number | milliseconds | `400.0` | How fast the music returns when the voice stops. |

### ImageOverlay

An image over the picture: a logo, a badge, a graphic.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string or null | id | `null` | Optional id, so review notes can name this overlay. |
| `from` | number or string | seconds or anchor | `0.0` | When it appears: seconds on the output timeline, or an anchor such as cut:3 or segment:v4+0.5. |
| `to` | number or string | seconds or anchor | `"end"` | When it disappears: seconds on the output timeline, or an anchor. end is the end of the timeline. |
| `x` | number | pixels | `0.0` | Left edge in master pixels. |
| `y` | number | pixels | `0.0` | Top edge in master pixels. |
| `w` | number or null | pixels | `null` | Width in master pixels. Omitted: the image's own width, the master width for a clip, or the width left of the right edge for text. |
| `h` | number or null | pixels | `null` | Height in master pixels. Omitted: follows from the width and the content's shape. |
| `opacity` | number | fraction | `1.0` | Opacity from 0 (invisible) to 1 (solid). |
| `fade_in` | number | seconds | `0.0` | Fade-in length in seconds, starting at from. |
| `fade_out` | number | seconds | `0.0` | Fade-out length in seconds, ending at to. |
| `reason` | string or null | text | `null` | Why this overlay is here. The renderer ignores it. |
| `kind` | `"image"` | enum | required | Overlay kind. |
| `image` | string | path | required | The image file. PNG with alpha for anything that is not a rectangle. |

### Look

A named grade: a LUT, a filter chain, or a LUT followed by filters.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `intent` | string | text | required | One sentence on what the grade is for. Shown on the review page. |
| `lut` | string or null | path | `null` | A .cube LUT file, applied before the filters. |
| `filters` | array of [LookFilter](#lookfilter) |  |  | Filters applied in order after the LUT. |

### LookFilter

One ffmpeg filter of a look, from the allowlist.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `name` | `"eq"` or `"curves"` or `"colorbalance"` or `"colortemperature"` or `"hue"` or `"vibrance"` or `"unsharp"` or `"vignette"` or `"noise"` or `"gblur"` | enum | required | Filter name. Only color and sharpness filters that read no files are allowed. |
| `args` | object |  |  | Filter options by name. Values are numbers, or short strings of letters, digits, spaces and . + - * / ( ). |

### Master

Loudness of the final mix.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `lufs` | number | LUFS | `-14.0` | Integrated loudness target. |
| `true_peak_db` | number | dBTP | `-1.0` | True-peak ceiling. |

### MusicBed

The music track. beat:N anchors count this track's beats on the output timeline.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `file` | string | path | required | The music file. |
| `in` | number | seconds | `0.0` | Where playback starts, in seconds into the track. |
| `start` | number or string | seconds or anchor | `0.0` | When the music starts on the output timeline. Beat anchors are not allowed here. |
| `end` | number or string | seconds or anchor | `"end"` | When the music stops on the output timeline. |
| `gain_db` | number | dB | `0.0` | Gain on the track before ducking. |
| `duck` | [Duck](#duck) or null |  | `null` | Ducking under the voice. Omitted: the music plays at one level. |
| `fade_in` | number | seconds | `0.0` | Fade-in length in seconds. |
| `fade_out` | number | seconds | `0.1` | Fade-out length in seconds. |
| `loop` | boolean | boolean | `false` | Repeat the track when it is shorter than the span it covers. |
| `reason` | string or null | text | `null` | Why this track and this in point. The renderer ignores it. |

### Rendition

One output size made from the same edit.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string | id | required | Name of this output, used in file names and in receipts. |
| `width` | integer | pixels | required | Output width in pixels. Even. |
| `height` | integer | pixels | required | Output height in pixels. Even. |
| `reframe` | `"keep_crop_center"` or `"crop_master"` | enum | `"keep_crop_center"` | How the picture is fitted when this shape differs from the master. keep_crop_center: each segment's crop keeps its center and is widened or tightened in the source to this shape, so the rendition shows more of the source where there is room. crop_master: a centered window of the master picture. Graphics always use the centered window of the master canvas. |
| `crops` | object | pixels |  | Crop overrides for this rendition, by segment id. Each replaces what the reframe rule would compute for that segment. Even whole numbers. |

### SfxEvent

One sound effect, placed so its hit point lands on an event.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `file` | string | path | required | The sound file. |
| `at` | number or string | seconds or anchor | required | When the sound's hit point lands: seconds on the output timeline, or an anchor such as cut:2, beat:8 or caption:3. |
| `gain_db` | number or null | dB | `null` | Gain on this sound. Omitted: the pack manifest's starting gain for the file, else -6. |
| `hit_s` | number or null | seconds | `null` | The hit point inside the file, in seconds from its start. Omitted: the pack manifest's value for the file, else 0. |
| `reason` | string or null | text | `null` | Why this sound is here. The renderer ignores it. |

### Source

One footage file, named so segments can refer to it by id.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `path` | string | path | required | Path of the file, relative to the project folder or absolute. Must be inside an allowed root. |
| `sha256` | string or null | sha256 hex | `null` | The file's sha256 as probe reported it. When present the renderer refuses a file whose hash differs. |

### SpinTransition

A spin: both sides rotate and push in around the cut, with blur over those frames.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `into` | string or `"end"` | id | required | The segment this transition leads into: it happens at that segment's start. "end" puts it at the end of the timeline (dip only). |
| `kind` | `"spin"` | enum | required | Transition kind. |
| `duration` | number | seconds | `0.4` | Total length in seconds, half before the cut and half after. |
| `degrees` | number | degrees | `40.0` | Peak rotation at the cut. |

### StillSegment

A photo held on screen, with an optional pan.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string | id | required | Unique id of this segment. Anchors, rendition crop overrides and review notes refer to it. |
| `reason` | string or null | text | `null` | Why this segment is in the cut. The renderer ignores it; the review page shows it. |
| `quote` | string or null | text | `null` | The words spoken in this segment, copied from the transcript. The renderer ignores it. |
| `kind` | `"still"` | enum | required | Segment kind. |
| `source` | string | id | required | Id of an image entry in sources. |
| `duration` | number | seconds | required | Time on screen in seconds. |
| `crop` | [integer, integer, integer, integer] or array of [number, [integer, integer, integer, integer]] or null | pixels | `null` | The part of the photo to show, as on a clip. Keyframe positions run from 0 to 1 over the time on screen, which makes a pan. |
| `zoom` | number | ratio | `1.0` | Punch-in factor about the crop's center. |
| `look` | string or null | id | `null` | Id of an entry in looks. |

### TextOverlay

Text that cutscene draws: a name, a lower third, a label.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string or null | id | `null` | Optional id, so review notes can name this overlay. |
| `from` | number or string | seconds or anchor | `0.0` | When it appears: seconds on the output timeline, or an anchor such as cut:3 or segment:v4+0.5. |
| `to` | number or string | seconds or anchor | `"end"` | When it disappears: seconds on the output timeline, or an anchor. end is the end of the timeline. |
| `x` | number | pixels | `0.0` | Left edge in master pixels. |
| `y` | number | pixels | `0.0` | Top edge in master pixels. |
| `w` | number or null | pixels | `null` | Width in master pixels. Omitted: the image's own width, the master width for a clip, or the width left of the right edge for text. |
| `h` | number or null | pixels | `null` | Height in master pixels. Omitted: follows from the width and the content's shape. |
| `opacity` | number | fraction | `1.0` | Opacity from 0 (invisible) to 1 (solid). |
| `fade_in` | number | seconds | `0.0` | Fade-in length in seconds, starting at from. |
| `fade_out` | number | seconds | `0.0` | Fade-out length in seconds, ending at to. |
| `reason` | string or null | text | `null` | Why this overlay is here. The renderer ignores it. |
| `kind` | `"text"` | enum | required | Overlay kind. |
| `text` | string | text | required | The words to draw. A line break may be written as \n. |
| `style` | string or null | path | `null` | A text style: a built-in name (plain, plate) or pack:captions/<name>, a style file in the pack. Omitted: the pack's caption style, else plain. The style sets font, size and color. |
| `align` | `"left"` or `"center"` or `"right"` | enum | `"left"` | How lines sit inside the box that x and w define. |

### Timeline

The master canvas and frame rate. Every time in the file is laid on this frame grid.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `fps` | string | frames per second | required | Frame rate as a rational, numerator/denominator. NTSC rates stay exact: 30000/1001, 24000/1001. |
| `width` | integer | pixels | required | Master width in pixels. Even, from 16 to 8192. |
| `height` | integer | pixels | required | Master height in pixels. Even, from 16 to 8192. |
| `background` | string | hex color | `"#000000"` | Color behind the picture: the ground of a plain card and the color a dip fades to by default. |

### VoiceBus

The voice bus. By default it carries the sound of the clips in the storyline.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `file` | string or null | path | `null` | A voice recording to use in place of the clips' own sound, such as a voiceover. |
| `in` | number | seconds | `0.0` | Where playback of file starts, in seconds into the file. |
| `start` | number or string | seconds or anchor | `0.0` | When file starts on the output timeline. |
| `gain_db` | number | dB | `0.0` | Gain on the whole bus, after its chain. |
| `declip` | boolean | boolean | `true` | Repair overloaded samples first, before any other processing. |
| `highpass_hz` | number | Hz | `80.0` | High-pass corner frequency. 0 turns the filter off. |
| `denoise_db` | number | dB | `12.0` | Noise reduction amount. 0 turns it off. |
| `compress` | boolean | boolean | `true` | Apply the voice compressor. |
| `match_levels` | boolean | boolean | `true` | Bring every clip's speech to one loudness before the bus chain, so speakers match. |
| `crossfade_ms` | number | milliseconds | `20.0` | Length of the crossfade at every cut, from 10 to 30. |
<!-- END GENERATED: edl-fields -->

## Rendering features

Every optional rendering feature of edl/1 has a name. `cutscene.core.edl.features_used` reports which ones an edit uses, and `tests/test_freeze.py` fails if the schema gains a feature that the renderer does not implement and a fixture does not render.

<!-- BEGIN GENERATED: edl-features -->
28 features; the renderer implements 28 of them.

| Feature | Used when the edit has | Rendered |
|---|---|---|
| `segment.still` | a video entry with kind still | yes |
| `segment.card` | a video entry with kind card | yes |
| `card.template` | template on a card | yes |
| `speed.ramp` | speed written as [position, speed] keyframes | yes |
| `clip.duration_fit` | duration on a clip | yes |
| `crop.keyframes` | crop written as [position, [x, y, w, h]] keyframes | yes |
| `segment.zoom` | zoom other than 1 on a clip or a still | yes |
| `look.lut` | lut on a look | yes |
| `look.filters` | filters on a look | yes |
| `transition.dissolve` | a transitions entry with kind dissolve | yes |
| `transition.dip` | a transitions entry with kind dip | yes |
| `transition.spin` | a transitions entry with kind spin | yes |
| `overlay.image` | an overlays entry with kind image | yes |
| `overlay.clip` | an overlays entry with kind clip | yes |
| `overlay.text` | an overlays entry with kind text | yes |
| `overlay.fades` | fade_in or fade_out above 0 on an overlay | yes |
| `captions.burn_in` | captions.cues with burn_in true | yes |
| `captions.emphasis` | emphasis on a caption cue | yes |
| `rendition.keep_crop_center` | a rendition of another shape with reframe keep_crop_center | yes |
| `rendition.crop_master` | a rendition of another shape with reframe crop_master | yes |
| `rendition.crop_overrides` | crops on a rendition | yes |
| `audio.voice_file` | audio.voice.file | yes |
| `audio.ambience` | an audio.ambience entry | yes |
| `audio.music` | audio.music | yes |
| `audio.duck` | audio.music.duck | yes |
| `audio.sfx` | an audio.sfx entry | yes |
| `anchor.beat` | a beat:N anchor | yes |
| `anchor.caption` | a caption:N anchor | yes |
<!-- END GENERATED: edl-features -->

## Validator rules

`cutscene validate edl.json` (the tool `validate_edl`) checks an edit in one pass and returns every problem at once, each with a JSON pointer, a rule id, a message and a `fix` holding a value that would pass. The schema stage runs first; when the document does not parse, the rules stage does not run. `--spec` adds the rules of a task's spec (a task id, a spec file or an inline spec). Errors make `ok` false; warnings do not.

<!-- BEGIN GENERATED: edl-rules -->
46 rule ids.

**Stage `schema`** (2)

| Rule | Severity | What it reports |
|---|---|---|
| `schema.*` | error | The document does not match edl/1; the rule names the kind of mismatch, such as schema.missing. |
| `crop_even_for_420` | error | A crop value is odd, fractional or negative; 4:2:0 needs even pixels. |

**Stage `rules`** (35)

| Rule | Severity | What it reports |
|---|---|---|
| `unique_ids` | error | Two segments, two renditions or two overlays share an id. |
| `source_exists` | error | A segment or cutaway names a source id that is not in sources. |
| `asset_inside_roots` | error | A file reference resolves outside the allowed roots. |
| `asset_exists` | error | A file reference or text style names something that is not there. |
| `pack_declared` | error | A pack: path is used and the edit names no pack, or the named pack is not found. |
| `pack_asset_licensed` | error | A pack: file is not listed with a license in the pack's assets.json. |
| `source_kind` | error | A clip or cutaway names an image or audio file, or a still names a video. |
| `sha256_matches` | error | A source's sha256 differs from the file's fingerprint. |
| `in_before_out` | error | A clip's in is not before its out. |
| `span_inside_source` | error | A clip's in or out, or a cutaway's span, lies outside the source. |
| `crop_inside_source` | error | A crop runs past the display frame. |
| `crop_aspect` | error | A crop is not at the master's or the rendition's shape within 1 px. |
| `keyframes_ordered` | error | Speed or crop keyframe positions go backwards. |
| `segment_zero_frames` | error | A segment snaps to zero frames. |
| `voice_needs_unit_speed` | error | A clip asks for the voice bus at a speed other than 1. |
| `real_fps_low` | warning | Source frame rate times slowest speed is under the spec's min_real_fps (23.976). |
| `look_exists` | error | A segment or cutaway names a look that is not in looks. |
| `look_options` | error | A look's filter has an option the filter does not take, or its LUT is not a .cube file. |
| `transition_target` | error | into names no segment, end is used by anything but a dip, a dissolve or spin leads into the first segment, or two transitions lead into one segment. |
| `transition_needs_source` | error | A dissolve or spin lacks duration/2 of source beyond an in or out point. |
| `transition_too_long` | error | A transition is longer than a segment it touches. |
| `anchor_resolves` | error | An anchor or a rendition crop names a cut, segment, beat or caption that does not exist. |
| `time_order` | error | An overlay's from is not before its to, a bed's start is not before its end, or a start falls outside the timeline. |
| `overlay_on_canvas` | warning | An overlay is cut off by the master canvas or by a rendition's window. |
| `caption_order` | error | Cues are out of order, overlap, end before they start, or run past the end of the timeline. |
| `caption_lines` | error | A cue needs more lines than the style allows. |
| `caption_chars` | error | A line is longer than the style's characters per line. |
| `caption_safe_area` | error | The caption block leaves the pack's safe area in some rendition. |
| `caption_emphasis` | error | An emphasis phrase does not occur in its cue's text, or a cue has more than the style allows. |
| `music_start_anchor` | error | audio.music.start is a beat anchor. |
| `banned_words` | error | Card, overlay or caption text holds a word from the pack's or the spec's banned list. |
| `feature_not_rendered` | error | The edit uses a feature outside the renderer's RENDERED_FEATURES. |
| `rule_skipped` | warning | A rule could not run because the module it needs is not installed or failed. |
| `style.source_is_reference` | error | A source file is a reference video, which is measured and never cut in. |
| `style.*` | warning | The edit is outside a measured style target of its pack; an error when the pack marks the target hard. |

**Stage `spec`** (9)

| Rule | Severity | What it reports |
|---|---|---|
| `spec_fps` | error | The timeline's frame rate is not one the spec allows. |
| `spec_renditions` | error | A rendition the spec asks for is missing or has another size. |
| `spec_duration` | error | The edit's length is outside the spec's window. |
| `spec_cuts_on_beat` | error | Too few cuts lie within the spec's tolerance of a beat. |
| `spec_no_repeat_look` | error | Two segments in a row use the same look. |
| `spec_min_sources` | error | The storyline uses fewer different sources than the spec asks for. |
| `spec_ramp_share` | error | Too few clips carry a speed ramp. |
| `spec_end_card` | error | The last segment is not a card. |
| `spec_loudness` | warning | audio.master differs from the spec's loudness target or peak ceiling. |
<!-- END GENERATED: edl-rules -->

`tests/fixtures/invalid/` holds the invalid edit lists the test suite uses: each must fail at its stated pointer with its stated rule.

## Stability

edl/1 changes only by adding optional fields until the v0.1.0 tag, when it freezes. A rendering field is in the schema only when the renderer implements it and a fixture renders it.

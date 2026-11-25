# Context packs

This page explains context packs: a folder that holds one house style (brand colors, logo, fonts, caption styles, looks, sound effects, end cards, house rules and numeric style targets), how cutscene turns it into a brief for the agent and into checks, and how to build one from finished edits. `packs/example-studio/` is a complete example to copy. The field tables are generated from `schema/pack-1.schema.json`.

## Using a pack

An edit names its pack with the top-level `pack` key, and refers to the pack's files with `pack:` paths:

```json
{
  "schema": "edl/1",
  "pack": "example-studio",
  "looks": { "warm": { "intent": "The house grade.", "lut": "pack:looks/warm.cube" } },
  "overlays": [{ "kind": "image", "image": "pack:logos/bug.png", "from": "start", "to": "end", "x": 60, "y": 350, "w": 180 }]
}
```

The agent reads the pack as a brief:

```
cutscene context example-studio                     # the tool load_context, as JSON
cutscene pack brief example-studio --task talking_head --budget 1500
```

The brief is plain text: the pack's rules in sentences (colors, the logo's place, the safe area, caption limits, the loudness target, banned words, spellings) followed by `rules.md`, then the style targets, the licensed assets with their `pack:` paths, the reference frames, and corrections drawn from past review notes. It is cut to the budget you give it (1,500 tokens by default) and says when it was cut. On the example pack the demo's brief measured 1,322 tokens. A result names the pack's reference frames by path, and those paths count toward the budget: when the pack sits outside your project they are absolute, so in a deep folder the brief is cut sooner, and it says so. Over MCP the brief is also the resource `cutscene://packs/<name>/brief`.

The validator uses the pack too: `pack:` paths must resolve inside it, captions must fit its limits and safe area, and banned words may not appear in cards, overlays or captions. The checks use its logo (`logo_persistent`), its caption limits (`caption_layout`) and its style targets (`cutscene check --pack <name>`).

Packs are looked up in `./local/packs`, then `./packs`, then `<output root>/packs`, or in the folders `[roots] packs` lists in `cutscene.toml`. A pack name can also be a path to a pack folder.

## The folder

```
packs/<name>/
  pack.toml        name, version, canvas, brand, captions, audio, edit and copy rules
  style.json       numeric style targets, each with a tolerance (style/1)
  rules.md         house rules in plain words
  assets.json      every file below with its sha256, role, license and source (assets/1)
  captions/        text styles: <name>.json, each overriding the [captions] table
  fonts/  logos/  looks/  templates/  music/  sfx/
  references/      reference frames and past timelines
  notes/           past review notes (notes/1)
```

Pixel values in a pack are measured on the pack's `canvas`, 1080 x 1920 by default. When an edit's master has another size, every pixel value scales by `timeline.width / canvas.width`.

`assets.json` lists every file with its license. The brief lists only those files, and the validator refuses a `pack:` path that `assets.json` does not list.

## Caption and text styles

`captions.style` and a text overlay's `style` name a style: `plain` and `plate` are built in, and `pack:captions/<name>` is the file `captions/<name>.json`, whose keys override the pack's `[captions]` table. A style can name an HTML `template` that draws the text with headless Chrome in place of the built-in renderer. A text overlay's `x`, `w` and `align` place it in the frame. The fields a style can set are those of `PackCaptions` below; a key that is not listed there is an error.

Cue times are not part of a style. They are in the edit's `captions.cues`, written from word times that cutscene measures on the audio, and the `caption_sync` check measures them on the render.

## Fields

<!-- BEGIN GENERATED: pack-fields -->
### pack.toml

A context pack's pack.toml, as JSON: brand, caption, audio, edit and copy rules. Pixel values are measured on the pack's canvas.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `schema` | `"pack/1"` | enum | required | Format name and major version. |
| `name` | string | id | required | The pack's name, which is its folder's name. |
| `version` | string | text | required | The pack's version. A date works. |
| `description` | string or null | text | `null` | One or two sentences on whose style this is. |
| `canvas` | [PackCanvas](#packcanvas) |  |  |  |
| `brand` | [PackBrand](#packbrand) |  |  | Colors, fonts, logo and safe area. |
| `captions` | [PackCaptions](#packcaptions) |  |  | The caption style. |
| `audio` | [PackAudio](#packaudio) |  |  |  |
| `edit` | [PackEdit](#packedit) |  |  |  |
| `copy` | [PackCopy](#packcopy) |  |  | Wording rules. |

### PackAudio

Loudness and mix rules.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `lufs` | number | LUFS | `-14.0` | Integrated loudness target. |
| `true_peak_db` | number | dBTP | `-1.0` | True-peak ceiling. |
| `music_under_voice_db` | number | dB | `12.0` | How far the music sits under the voice during speech. |
| `voice_highpass_hz` | number | Hz | `80.0` | High-pass corner on the voice. |

### PackBrand

Colors, fonts, the logo and the safe area.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `colors` | object of string | hex color |  | Named colors. accent, ink and ground are the names the caption and card code look for. |
| `fonts` | object of string | path |  | Named font files, relative to the pack folder. caption and card are the names the text code looks for. |
| `logo` | [PackLogo](#packlogo) or null |  | `null` | The logo bug. |
| `safe_area` | [PackSafeArea](#packsafearea) |  |  | Where text may sit. |

### PackCanvas

The frame the pack's pixel values are measured on.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `width` | integer | pixels | `1080` | Canvas width. |
| `height` | integer | pixels | `1920` | Canvas height. |

### PackCaptions

The caption style. Also the default style of text overlays.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `font` | string | path | `"caption"` | A name from brand.fonts, or a font file relative to the pack folder. |
| `size_px` | number | pixels | `46.0` | Text size on the canvas. |
| `center_y` | number | pixels | `1350.0` | Vertical center of the caption block on the canvas. |
| `max_chars_per_line` | integer | characters | `30` | Longest line allowed. |
| `max_lines` | integer | lines | `2` | Most lines one cue may take. |
| `case` | `"sentence"` or `"upper"` or `"lower"` or `"as_written"` | enum | `"sentence"` | How cue text is cased when drawn. |
| `ink` | string | hex color or brand color name | `"ink"` | Text color: a brand color name or a hex color. |
| `outline_px` | number | pixels | `0.0` | Width of an outline around each letter. 0: none. |
| `outline_color` | string | hex color or brand color name | `"ground"` | Color of the outline: a brand color name or a hex color. |
| `shadow` | [PackShadow](#packshadow) or `"auto"` or null |  | `"auto"` | A soft shadow under the text. "auto": a shadow in the ground color at 0.6 opacity, offset down by 0.04 of the text size and blurred by 0.10 of it, drawn only when the style has no plate. null: no shadow. An object: that shadow, with or without a plate. |
| `align` | `"center"` or `"left"` or `"right"` | enum | `"center"` | Captions: how lines sit against each other and where the block sits across the safe area (centered, against its left edge, or against its right edge). A text overlay sets its own align. |
| `line_height` | number | multiple of text size | `1.2` | Distance from one baseline to the next, as a multiple of the text size. Never less than the font's own ascent plus descent, so lines do not overlap. |
| `plate` | [PackPlate](#packplate) or null |  | `null` | A filled box behind the text. Omitted: no box. |
| `emphasis` | [PackEmphasis](#packemphasis) |  |  | How emphasized words are drawn. |
| `template` | string or null | path | `null` | An HTML file, relative to the pack folder, that draws the text in place of the built-in renderer. Its {{text}} placeholder receives the words; the outline, shadow and line height come from its own CSS, and it receives them as the {{outline_color}}, {{outline_px}}, {{shadow}} and {{line_height}} placeholders. Needs Chrome. |

### PackCopy

Wording rules. The longer voice rules live in rules.md.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `banned_words` | array of string | text |  | Words that may not appear in cards, overlays or captions. |
| `spelling` | array of string | text |  | Names and brand words in their correct spelling. Transcripts map what was heard onto these for display. |

### PackEdit

Editing rules.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `open_on_first_word` | boolean | boolean | `false` | A talking cut starts on the speaker's first word, with no silent look before it. |
| `jump_cut_punch_in` | [number, number] or null | ratio | `null` | The zoom range a jump cut on one source should use, as [least, most]. |

### PackEmphasis

How emphasized caption words are drawn.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `color` | string | hex color or brand color name | `"accent"` | A brand color name or a hex color. |
| `max_per_cue` | integer | count | `1` | Most emphasized words or phrases one cue may carry. |

### PackLogo

The logo bug and where it sits.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `file` | string | path | required | The logo image, relative to the pack folder. |
| `x` | number | pixels | required | Left edge on the canvas. |
| `y` | number | pixels | required | Top edge on the canvas. |
| `w` | number | pixels | required | Width on the canvas. Height follows the image's shape. |
| `on_screen` | `"always"` or `"never"` | enum | `"always"` | always: the logo must be on screen for the whole edit, and the logo check enforces it. |

### PackPlate

A filled box behind caption text.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `color` | string | hex color or brand color name | `"ground"` | A brand color name or a hex color. |
| `opacity` | number | fraction | `0.6` | Opacity of the box. |
| `pad_x` | number | pixels | `24.0` | Space left and right of the text. |
| `pad_y` | number | pixels | `14.0` | Space above and below the text. |
| `radius` | number | pixels | `12.0` | Corner radius. |

### PackSafeArea

The part of the canvas that platform controls do not cover. Captions and text stay inside it.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `top` | number | pixels | `0.0` | Top edge of the safe area on the canvas. |
| `bottom` | number or null | pixels | `null` | Bottom edge of the safe area. Omitted: the canvas bottom. |
| `left` | number | pixels | `0.0` | Left edge of the safe area. |
| `right` | number or null | pixels | `null` | Right edge of the safe area. Omitted: the canvas right edge. |

### PackShadow

A soft shadow under caption text. Offsets and blur are fractions of the text size, so the shadow scales with it.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `color` | string | hex color or brand color name | `"ground"` | A brand color name or a hex color. |
| `opacity` | number | fraction | `0.6` | Opacity of the shadow where the text is solid. |
| `dx` | number | fraction of text size | `0.0` | Offset to the right, as a fraction of the text size. Negative moves it left. |
| `dy` | number | fraction of text size | `0.04` | Offset downward, as a fraction of the text size. Negative moves it up. |
| `blur` | number | fraction of text size | `0.1` | Gaussian blur radius, as a fraction of the text size. 0: a hard shadow. |
<!-- END GENERATED: pack-fields -->

## Style targets

`style.json` holds numbers measured from finished edits: shot lengths, cuts per minute, the share of cuts on the beat, speed changes, transitions, end-card length, loudness, caption line length and cue length, and more (the full list is in [checks.md](checks.md#style-targets)). Each target has a value, a tolerance, a unit, `n` (how many edits it was measured from) and `hard` (false unless you set it). A target with `n = 2` is a description of two edits, not a rule; read `n` before you trust a target.

Measured targets come back from the checks as soft results, so an edit can be told how far it sits from the house rhythm without failing for it.

## Building a pack from finished edits

`cutscene pack import` measures a finished edit and merges what it measured into the pack's `style.json`:

```
cutscene pack import my-studio --fcpxml past_edit.xml --dry-run
cutscene pack import my-studio --otio past_edit.otio
cutscene pack import my-studio --srt past_edit.srt          # caption targets only
cutscene pack import my-studio --render past_edit.mp4       # loudness targets only
cutscene pack import my-studio --capcut path/to/draft_folder
cutscene pack import my-studio --reference <reference id or video file>
```

`--dry-run` measures and prints without changing `style.json`. The Final Cut Pro 7 XML reader takes the `xmeml` files that editing apps export; it keeps a speed ramp as constant-speed pieces, so an imported ramp edit reads as many short shots. Importing the same file twice changes nothing. Importing two finished talking-head edits with their SRT files gave targets with `n = 2`, for example 21.75 +/- 4 characters per caption line.

`--reference` merges a reference video's measured style; see [reference-edits.md](reference-edits.md).

## Making your own

1. Copy `packs/example-studio` to `local/packs/<name>` (git-ignored) or `packs/<name>`.
2. Set `name` in `pack.toml` to the folder's name, and change the colors, the logo, the safe area and the caption limits.
3. Replace the files under `logos/`, `looks/`, `fonts/`, `sfx/` and `templates/` with your own, and list each in `assets.json` with its license.
4. Write your house rules in `rules.md`, one line each.
5. Import two or three of your finished edits with `cutscene pack import`.
6. Read the brief with `cutscene pack brief <name>` and fix what reads wrong.

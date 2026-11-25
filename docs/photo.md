# Photo carousels

This page covers `post/1`, the format for a photo carousel (slides in order, each with a source, a crop, a look and alt text, plus a caption and hashtags), and the three commands that validate, render and check one. The field tables are generated from `schema/post-1.schema.json`.

The carousel pipeline shares the video pipeline's look engine: the same `.cube` LUTs and filter allowlist, the same pack `pack:` paths. HEIC and raw photos need the `photo` extra (`uv sync --extra photo`); JPEG, PNG, TIFF and WebP need nothing.

## Commands

```
cutscene photo validate post.json
cutscene photo render post.json --out-dir out/carousel
cutscene photo check out/carousel --task carousel
```

- `validate` checks the whole file in one pass, like `validate_edl`: every problem at once with a fix. It warns when a crop must be enlarged to fill a slide ("slide s1 is enlarged 1.20x from a 900x1124 crop to 1080x1350, so it will look soft").
- `render` decodes each photo upright (EXIF orientation applied), crops, resizes, then grades, and writes sRGB JPEG slides named `01_<id>.jpg`, `02_<id>.jpg` and so on, with `post.json` and a receipt. It verifies every slide's size, ICC profile and JPEG error after writing.
- `check` runs the carousel checks below.

An example carousel on the sample photos is `examples/demo/carousel.json`, with media paths relative to `examples/media/`, so run it from that folder:

```
cd examples/media
uv run cutscene photo validate ../demo/carousel.json
uv run cutscene photo render ../demo/carousel.json --out-dir ../../out/carousel
```

The `carousel` task's spec (`tasks/carousel/task.toml`) asks for the generated test set's slide size, so `--task carousel` on sample-set slides fails `photo_sizes`; pass your own `--spec` for real slides.

## Checks

<!-- BEGIN GENERATED: photo-checks -->
| Check | Layer |
|---|---|
| `photo_post_json` | delivery |
| `photo_slide_count` | brief |
| `photo_sizes` | delivery |
| `photo_sources_and_crops` | content |
| `photo_cover` | brief |
| `photo_caption` | brief |
| `photo_alt_text` | brief |
| `photo_grade_recipe` | brief |
| `photo_storyboard` | brief |
| `photo_brand_voice` | brief |
| `photo_report` | brief |
| `photo_originals_untouched` | content |
| `photo_delta_e_spread` | content |
| `photo_person_box` | content |
<!-- END GENERATED: photo-checks -->

`photo_delta_e_spread` measures how evenly one grade lands across slides in CIEDE2000. On six 20-megapixel shoot photos rendered into a 1080x1350 carousel, the grade spread was 0.47 and 12 of 13 checks passed; `photo_person_box` skipped. That check needs OpenCV's YuNet face model file, which OpenCV 5 does not bundle, and skips without it.

## Fields

<!-- BEGIN GENERATED: post-fields -->
### Top level

A photo carousel: slides in order, each with a source, a crop, a look and alt text, plus the caption and hashtags.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `schema` | `"post/1"` | enum | required | Format name and major version. |
| `title` | string or null | text | `null` | A name for this post. |
| `pack` | string or null | id | `null` | Name of the context pack that pack: paths resolve inside. |
| `width` | integer | pixels | `1080` | Width of every exported slide. |
| `height` | integer | pixels | `1350` | Height of every exported slide. |
| `sources` | object |  | required | Photo files by id. |
| `looks` | object |  |  | Named grades by id, as in edl/1. |
| `slides` | array of [Slide](#slide) |  | required | The slides in the order they are posted. |
| `cover` | string or null | id | `null` | Id of the slide used as the cover. Omitted: the first slide. |
| `caption` | string | text | `""` | The post's caption. |
| `hashtags` | array of string | text |  | Hashtags, with or without the leading #. |
| `storyboard` | array of string | text |  | The story of the sequence, one line per beat: why the slides are in this order. |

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

### Slide

One image of the carousel.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string | id | required | Unique id of the slide. |
| `source` | string | id | required | Id of an image entry in sources. |
| `crop` | [integer, integer, integer, integer] or null | pixels | `null` | The part of the photo to show: [x, y, w, h] in source pixels in display orientation. Omitted: the largest centered rectangle of the post's shape. |
| `look` | string or null | id | `null` | Id of an entry in looks. |
| `alt` | string | text | required | Alt text: what the image shows, for someone who cannot see it. |
| `reason` | string or null | text | `null` | Why this frame and why here. The renderer ignores it; the review page shows it. |

### Source

One footage file, named so segments can refer to it by id.

| Field | Type | Unit | Default | Description |
|---|---|---|---|---|
| `path` | string | path | required | Path of the file, relative to the project folder or absolute. Must be inside an allowed root. |
| `sha256` | string or null | sha256 hex | `null` | The file's sha256 as probe reported it. When present the renderer refuses a file whose hash differs. |
<!-- END GENERATED: post-fields -->

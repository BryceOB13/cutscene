"""Text as pictures: caption and overlay text, title cards and HTML templates.

Text never goes through ffmpeg's ``drawtext``. This module draws it with
Pillow into an RGBA PNG exactly as large as the text block, or, when a style
or a card names an HTML template from the pack, screenshots the template with
headless Chrome. The renderer (M5) then places the PNG with ffmpeg's
``overlay``.

Styles. A text style is a :class:`cutscene.schemas.pack.PackCaptions`.
:func:`resolve_style` turns a style reference from an edit list into one:
``plain`` and ``plate`` are built in, ``pack:captions/<name>`` is the file
``captions/<name>.json`` in the pack laid over the pack's ``[captions]``
table, and no reference means the pack's ``[captions]`` table, else
``plain``.

Units. A style's pixel values are measured on the pack's canvas (1080 x 1920
by default; the built-in styles use the same canvas). The caller passes
``scale``, which maps canvas pixels to output pixels: the rendition's
``GraphicsMap.scale`` times the canvas factor (:func:`canvas_factor`, which is
``PackBundle.scale_for(timeline.width)`` when a pack is loaded).

How the built-in renderer draws a block:

- case from the style (``sentence`` raises the first letter of the text and
  of each sentence and leaves the rest as written, so names keep their
  capitals; text written in all capitals is lowered first);
- lines from :func:`wrap_lines` at the style's characters per line, balanced
  so the lines of one cue have similar lengths, with explicit line breaks
  kept;
- the font from the style: a font file of the pack, else Pillow's built-in
  face (``ImageFont.load_default``);
- lines ``line_height`` times the text size apart (never closer than the
  font's ascent plus descent), aligned left, center or right;
- emphasis phrases in the emphasis color, other text in the ink color;
- an outline ``outline_px`` wide in ``outline_color`` when ``outline_px`` is
  set;
- a plate (a rounded box in the plate color at the plate's opacity) when the
  style has one;
- the style's ``shadow``: ``auto`` is a soft shadow in the ground color at
  60% opacity, offset down by 4% of the text size and blurred by 10% of it,
  drawn only when there is no plate, so light text stays readable on a light
  picture; ``null`` is none; an object sets color, opacity, offset and blur
  as fractions of the text size and is drawn with or without a plate;
- when the widest line does not fit ``box_width``, the size shrinks until it
  does and :attr:`RenderedText.shrunk` says so;
- a character the font has no glyph for is drawn as the font's empty box.
  Dashes and the minus sign are drawn as a hyphen when the font lacks them;
  every other such character is listed in
  :attr:`RenderedText.missing_glyphs`, and the caption and overlay code turn
  the list into a warning. Pillow's built-in face covers printable ASCII and
  curly quotes only, so accented letters need a pack font.

The same inputs give the same PNG bytes. Rendered PNGs are kept in the cache
namespace ``text``, keyed by everything they depend on.

Error codes: ``pack_missing`` (a ``pack:`` style without a pack), ``not_found``
(a style file or font file that is not there), ``invalid_input`` (an unknown
style name, a bad color, a style file that does not parse),
``template_failed`` (Chrome ran but the template drew nothing or Chrome
failed). Without Chrome, a template raises ``Unavailable(feature="chrome")``;
a Pillow built without FreeType raises ``Unavailable(feature="freetype")``.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import html
import io
import json
import math
import mimetypes
import os
import re
import select
import stat
import subprocess
import time
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError

from cutscene import safefs
from cutscene.config import cache_key
from cutscene.core import _files
from cutscene.errors import (
    CutsceneError,
    InvalidInput,
    NotFound,
    Refused,
    ToolError,
    Unavailable,
)
from cutscene.safefs import WriteLog
from cutscene.schemas.base import Model
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.pack import PackBundle, PackCaptions, PackPlate, PackShadow

if TYPE_CHECKING:
    from PIL import Image, ImageFont

    from cutscene.config import Config
    from cutscene.core.edl import CardSegment, Timeline

__all__ = [
    "AUTO_SHADOW",
    "BUILTIN_COLORS",
    "BUILTIN_STYLES",
    "CACHE_VERSION",
    "DEFAULT_CANVAS_WIDTH",
    "RenderedText",
    "apply_case",
    "canvas_factor",
    "chrome_session",
    "missing_glyphs_warning",
    "render_card",
    "render_html",
    "render_text",
    "resolve_color",
    "resolve_style",
    "style_shadow",
    "wrap_lines",
]

CACHE_VERSION = "m6-text-3"
"""Part of every cache key in namespace ``text``. Changing how text is drawn changes this."""

DEFAULT_CANVAS_WIDTH = 1080
"""Width of the canvas the built-in styles are measured on (the same as ``PackCanvas``)."""

BUILTIN_STYLES: dict[str, PackCaptions] = {
    "plain": PackCaptions(),
    "plate": PackCaptions(plate=PackPlate()),
}
"""The built-in text styles. ``plain``: the caption defaults with no box. ``plate``: the same with a box behind the text."""

BUILTIN_COLORS: dict[str, str] = {"ink": "#FFFFFF", "ground": "#000000", "accent": "#F2C14E"}
"""Colors the names ink, ground and accent mean when no pack defines them."""

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
_FONT_SUFFIXES = (".ttf", ".otf", ".ttc", ".otc")
AUTO_SHADOW = PackShadow()
"""The shadow a style's ``"auto"`` means when it has no plate: ground color, 0.6 opacity, 0.04 down, 0.10 blur."""
_LINE_ADVANCE = 1.2
_INK, _EMPHASIS = 0, 1
_MIN_FONT_PX = 6.0
_STAND_INS = {"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-"}
"""Characters drawn as a hyphen when the font has no glyph for them."""
_NO_GLYPH = "\U0010fffd"
"""A private-use code point no font maps, so its mask is the font's missing-glyph box."""
_MISSING_LIMIT = 8


class RenderedText(Model):
    """One block of text drawn as an RGBA PNG."""

    png: Path = Field(description="The PNG, exactly width by height pixels.")
    width: int = Field(gt=0, description="PNG width in pixels.")
    height: int = Field(gt=0, description="PNG height in pixels.")
    lines: list[str] = Field(description="The text, one entry per line, after casing and wrapping.")
    renderer: Literal["pillow", "chrome"] = Field(
        description="pillow for the built-in renderer, chrome for an HTML template."
    )
    text: str = Field(description="The drawn text after casing, lines joined by spaces.")
    font_px: float = Field(gt=0, description="Text size used, in output pixels.")
    shrunk: bool = Field(
        default=False, description="True when the size was reduced to fit box_width."
    )
    inset_x: int = Field(
        default=0,
        ge=0,
        description="Pixels from the PNG's left edge to the block's left edge (the plate, or the text when there is no plate).",
    )
    inset_y: int = Field(
        default=0, ge=0, description="Pixels from the PNG's top edge to the block's top edge."
    )
    sha256: str = Field(description="sha256 of the PNG file.")
    missing_glyphs: list[str] = Field(
        default_factory=list,
        description="Characters the font has no glyph for, drawn as its empty box; sorted, at most 8.",
    )


def missing_glyphs_warning(what: str, missing: Sequence[str]) -> str:
    """The warning for text that holds characters its font cannot draw."""
    chars = " ".join(missing)
    return (
        f"{what} has characters the font cannot draw ({chars}); they show as empty boxes. "
        "Give the style a font file from the pack that covers them, or rewrite the text"
    )


# ---------------------------------------------------------------- styles and colors


def resolve_style(ref: str | None, pack: PackBundle | None) -> PackCaptions:
    """The text style a reference names.

    ``None``: the pack's ``[captions]`` table when a pack is loaded, else
    ``plain``. ``plain`` and ``plate``: the built-in styles. ``pack:captions/<name>``
    (with or without ``.json``): the pack's file ``captions/<name>.json``, a
    partial :class:`PackCaptions` whose keys override the pack's
    ``[captions]`` table; nested ``plate`` and ``emphasis`` tables merge key
    by key.

    Raises :class:`InvalidInput` (code ``pack_missing``) for a ``pack:`` style
    without a pack, :class:`NotFound` when the style file is missing, and
    :class:`InvalidInput` for any other name or a style file that does not
    parse.
    """
    if ref is None:
        return pack.pack.captions if pack is not None else BUILTIN_STYLES["plain"]
    name = ref.strip()
    if name in BUILTIN_STYLES:
        return BUILTIN_STYLES[name]
    if not name.startswith("pack:"):
        raise InvalidInput(
            f"text style {ref!r} is not plain, plate or pack:captions/<name>",
            fix='use "plain", "plate", or "pack:captions/<name>" for a style file in the pack',
            details={"style": ref},
        )
    if pack is None:
        raise InvalidInput(
            f"{ref} needs a context pack and the document names none",
            code="pack_missing",
            fix='add "pack": "<pack name>" at the top of the document, or use "plain" or "plate"',
        )
    rel = name[len("pack:") :]
    if not rel.startswith("captions/") or rel.count("/") != 1:
        raise InvalidInput(
            f"text style {ref!r} must name a file directly inside the pack's captions folder",
            fix="write pack:captions/<name>, such as pack:captions/plate",
            details={"style": ref},
        )
    if not rel.endswith(".json"):
        rel += ".json"
    path = pack.resolve(rel)
    try:
        data = json.loads(_files.read_text(path, config=None))
    except (OSError, CutsceneError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidInput(
            f"style file {rel} in pack {pack.pack.name} is not JSON: {exc}",
            fix='make the file a JSON object of caption style keys, such as {"size_px": 46}',
        ) from None
    if not isinstance(data, dict):
        raise InvalidInput(
            f"style file {rel} in pack {pack.pack.name} is not a JSON object",
            fix='make the file a JSON object of caption style keys, such as {"size_px": 46}',
        )
    base = pack.pack.captions.model_dump(mode="json", by_alias=True)
    merged = dict(base)
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = {**base[key], **value}
        else:
            merged[key] = value
    try:
        return PackCaptions.model_validate(merged)
    except ValidationError as exc:
        issues = [issue.to_json_dict() for issue in issues_from_error(PackCaptions, merged, exc)]
        first = issues[0] if issues else {"message": str(exc), "fix": None}
        details: dict[str, Any] = {"issues": issues[:ISSUES_IN_ERROR]}
        if len(issues) > ISSUES_IN_ERROR:
            details["issues_left_out"] = len(issues) - ISSUES_IN_ERROR
        raise InvalidInput(
            f"style file {rel} in pack {pack.pack.name}: {first['message']}",
            fix=first.get("fix") or "correct the style file's values",
            details=details,
        ) from None


def resolve_color(name_or_hex: str, pack: PackBundle | None) -> str:
    """A brand color name or a hex color as ``#RRGGBB``.

    Names resolve through the pack's colors, then :data:`BUILTIN_COLORS`.
    Raises :class:`InvalidInput` for anything else.
    """
    value = name_or_hex.strip()
    if _HEX.match(value):
        return value.upper()
    if pack is not None and value in pack.pack.brand.colors:
        return pack.pack.brand.colors[value].upper()
    if value in BUILTIN_COLORS:
        return BUILTIN_COLORS[value]
    known = sorted(set(BUILTIN_COLORS) | set(pack.pack.brand.colors if pack else {}))
    raise InvalidInput(
        f"color {name_or_hex!r} is not #RRGGBB or a known color name",
        fix=f"use a hex color such as #FFFFFF or one of: {', '.join(known)}",
    )


def canvas_factor(master_width: int, pack: PackBundle | None) -> float:
    """Factor that maps a style's canvas pixels onto a master of the given width."""
    if pack is not None:
        return pack.scale_for(master_width)
    return master_width / float(DEFAULT_CANVAS_WIDTH)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    return int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)


# ---------------------------------------------------------------- casing and wrapping


def _split_breaks(text: str) -> list[str]:
    """Paragraphs separated by real line breaks or by a written ``\\n``."""
    return re.split(r"\r\n|\r|\n|\\n", text)


def apply_case(text: str, case: str) -> str:
    """Apply a style's case to text. Line breaks are kept."""
    if case == "upper":
        return text.upper()
    if case == "lower":
        return text.lower()
    if case != "sentence":
        return text
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 2 and all(c.isupper() for c in letters):
        text = text.lower()
    out: list[str] = []
    raise_next = True
    for i, ch in enumerate(text):
        if raise_next and ch.isalpha():
            out.append(ch.upper())
            raise_next = False
            continue
        out.append(ch)
        if ch.isalnum():
            raise_next = False
        elif ch in ".!?" and (i + 1 == len(text) or text[i + 1].isspace()):
            raise_next = True
    return "".join(out)


def _greedy_count(words: Sequence[str], max_chars: int) -> int:
    lines, current = 0, -1
    for word in words:
        if current < 0:
            current = len(word)
            lines += 1
        elif current + 1 + len(word) <= max_chars:
            current += 1 + len(word)
        else:
            current = len(word)
            lines += 1
    return lines


def _balanced(words: Sequence[str], count: int, max_chars: int) -> list[str]:
    """Split words into ``count`` lines, minimizing the longest line; ties keep earlier lines shorter."""
    n = len(words)
    prefix = [0]
    for word in words:
        prefix.append(prefix[-1] + len(word))

    def width(i: int, j: int) -> int:
        return prefix[j] - prefix[i] + (j - i - 1)

    def allowed(i: int, j: int) -> bool:
        return j - i == 1 or width(i, j) <= max_chars

    memo: dict[tuple[int, int], tuple[int, tuple[int, ...]] | None] = {}

    def best(i: int, k: int) -> tuple[int, tuple[int, ...]] | None:
        if (i, k) in memo:
            return memo[(i, k)]
        result: tuple[int, tuple[int, ...]] | None = None
        if k == 1:
            if allowed(i, n):
                w = width(i, n)
                result = (w, (w,))
        else:
            for j in range(i + 1, n - k + 2):
                if not allowed(i, j):
                    break
                rest = best(j, k - 1)
                if rest is None:
                    continue
                w = width(i, j)
                cand = (max(w, rest[0]), (w, *rest[1]))
                if result is None or cand < result:
                    result = cand
        memo[(i, k)] = result
        return result

    found = best(0, count)
    if found is None:
        return []
    lines, i = [], 0
    for length in found[1]:
        j = i
        while j < n and (j == i or width(i, j + 1) <= length):
            j += 1
        lines.append(" ".join(words[i:j]))
        i = j
    return lines


def wrap_lines(text: str, max_chars: int, max_lines: int) -> list[str]:
    """Wrap text into lines of at most ``max_chars`` characters.

    Explicit line breaks (a real newline or a written ``\\n``) always break.
    Each paragraph takes the fewest lines a greedy fill needs, and its words
    are then spread over those lines so the longest line is as short as it
    can be (ties keep earlier lines shorter). Runs of spaces become one
    space. A word longer than ``max_chars`` gets a line of its own and is
    not split. The result may hold more than ``max_lines`` lines; the
    validator and the checks compare its length with the style's limit.
    """
    if max_chars < 1:
        raise InvalidInput(
            f"max_chars is {max_chars}; it must be at least 1", fix="use a value such as 30"
        )
    del max_lines  # The count is the caller's to check; wrapping never drops words.
    out: list[str] = []
    for paragraph in _split_breaks(text):
        words = paragraph.split()
        if not words:
            continue
        count = _greedy_count(words, max_chars)
        if count == 1:
            out.append(" ".join(words))
            continue
        lines = _balanced(words, count, max_chars)
        out.extend(lines if lines else [" ".join(words)])
    return out


def _emphasis_marks(lines: Sequence[str], phrases: Sequence[str]) -> list[list[bool]]:
    """For each line, which characters belong to an emphasis phrase (matched without regard to case)."""
    joined = " ".join(lines)
    low = joined.lower()
    marks = [False] * len(joined)
    for phrase in phrases:
        wanted = " ".join(phrase.split()).lower()
        if not wanted:
            continue
        spans: list[tuple[int, int]] = []
        start = 0
        while True:
            i = low.find(wanted, start)
            if i < 0:
                break
            end = i + len(wanted)
            before_ok = i == 0 or not low[i - 1].isalnum()
            after_ok = end == len(low) or not low[end].isalnum()
            if before_ok and after_ok:
                spans.append((i, end))
            start = i + 1
        whole = spans
        if not whole:
            i = low.find(wanted)
            whole = [(i, i + len(wanted))] if i >= 0 else []
        for a, b in whole:
            for k in range(a, b):
                marks[k] = True
    out: list[list[bool]] = []
    pos = 0
    for line in lines:
        out.append(marks[pos : pos + len(line)])
        pos += len(line) + 1
    return out


def _classes(lines: Sequence[str], emphasis: Sequence[str]) -> list[list[int]]:
    """For each line, each character's color class: ink or emphasis."""
    return [
        [_EMPHASIS if mark else _INK for mark in marks]
        for marks in _emphasis_marks(lines, list(emphasis))
    ]


def _runs(line: str, marks: Sequence[int]) -> list[tuple[str, int]]:
    runs: list[tuple[str, int]] = []
    for ch, mark in zip(line, marks, strict=True):
        if runs and runs[-1][1] == mark:
            runs[-1] = (runs[-1][0] + ch, mark)
        else:
            runs.append((ch, mark))
    return runs


def style_shadow(style: PackCaptions) -> PackShadow | None:
    """The shadow a style draws: ``auto`` is :data:`AUTO_SHADOW` without a plate and none with one."""
    if style.shadow == "auto":
        return AUTO_SHADOW if style.plate is None else None
    return style.shadow


def _shadow_offset(fraction: float, size: float) -> int:
    """A shadow offset in whole pixels; a nonzero fraction moves at least one pixel."""
    if fraction == 0:
        return 0
    return int(math.copysign(max(1, round(abs(fraction) * size)), fraction))


# ---------------------------------------------------------------- fonts


def _font_file(font_ref: str, pack: PackBundle | None) -> Path | None:
    """The font file a style names, or ``None`` for Pillow's built-in face."""
    if pack is None:
        return None
    named = pack.pack.brand.fonts.get(font_ref)
    if named is not None:
        return pack.resolve(named)
    if font_ref.lower().endswith(_FONT_SUFFIXES):
        return pack.resolve(font_ref)
    return None


@dataclass(frozen=True)
class _FontData:
    """A font file's bytes, read once through the read roots, and the name to show in messages."""

    name: str
    data: bytes


_FONT_LIMIT = 64 << 20
"""The largest font file read (64 MB); real TrueType and OpenType files run well under it."""


def _read_font(path: Path | None, config: Config) -> _FontData | None:
    """The bytes of the font at ``path``, read through the configuration.

    The open follows no link and refuses a file with more than one hard link
    (``Config.open_read``), so a pack cannot draw with a font whose other name
    lies outside the roots, and the bytes drawn are the bytes that were
    checked: nothing opens the font by name later.
    """
    if path is None:
        return None
    data = config.read_bytes(path, limit=_FONT_LIMIT + 1, builtin_packs=True)
    if len(data) > _FONT_LIMIT:
        raise InvalidInput(
            f"font file {path.name} is over {_FONT_LIMIT >> 20} MB",
            fix="point the style's font at a TrueType or OpenType file in the pack",
        )
    return _FontData(name=path.name, data=data)


def _load_font(font_data: _FontData | None, size: float) -> ImageFont.FreeTypeFont:
    from PIL import ImageFont

    size = round(max(size, 1.0), 2)
    if font_data is None:
        font = ImageFont.load_default(size=size)
        if not isinstance(font, ImageFont.FreeTypeFont):
            raise Unavailable(
                "Pillow was built without FreeType, so it cannot draw scalable text",
                feature="freetype",
                fix="pip install --force-reinstall pillow (the published wheels include FreeType)",
            )
        return font
    try:
        return ImageFont.truetype(
            io.BytesIO(font_data.data), size=size, layout_engine=ImageFont.Layout.BASIC
        )
    except OSError as exc:
        raise InvalidInput(
            f"font file {font_data.name} could not be read: {exc}",
            fix="point the style's font at a TrueType or OpenType file in the pack",
        ) from None


def _drawable(lines: Sequence[str], font: ImageFont.FreeTypeFont) -> tuple[list[str], list[str]]:
    """Lines with stand-ins for missing dashes, and the characters still without a glyph.

    A stand-in replaces one character with one character, so positions (and
    emphasis marks) stay where they were.
    """
    blank = font.getmask(_NO_GLYPH)
    blank_key = (blank.size, bytes(blank))
    cache: dict[str, bool] = {}

    def missing(ch: str) -> bool:
        if ch not in cache:
            mask = font.getmask(ch)
            cache[ch] = (mask.size, bytes(mask)) == blank_key
        return cache[ch]

    drawn = []
    for line in lines:
        drawn.append(
            "".join(
                _STAND_INS[ch]
                if ch in _STAND_INS and missing(ch) and not missing(_STAND_INS[ch])
                else ch
                for ch in line
            )
        )
    left = sorted({ch for line in drawn for ch in line if not ch.isspace() and missing(ch)})
    return drawn, left[:_MISSING_LIMIT]


def _font_identity(font_data: _FontData | None) -> str:
    """The cache identity of a font: the sha256 of the bytes that were read and will be drawn."""
    if font_data is None:
        import PIL

        return f"pillow-default-{PIL.__version__}"
    return _sha256_bytes(font_data.data)


# ---------------------------------------------------------------- the cache


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache_get(
    config: Config, key: str, keyed_on: Mapping[str, Any]
) -> tuple[dict[str, Any], bytes] | None:
    """A cached PNG and its metadata, read through the cache root without following a link."""
    meta_path = config.cache_path("text", key, ".json")
    png_path = config.cache_path("text", key, ".png")
    try:
        meta = json.loads(config.read_bytes(meta_path, limit=1 << 20))
        png = config.read_bytes(png_path)
    except (OSError, CutsceneError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("keyed_on") != json.loads(json.dumps(keyed_on)):
        return None
    if meta.get("sha256") != _sha256_bytes(png):
        return None
    return meta, png


def _cache_put(
    config: Config, key: str, keyed_on: Mapping[str, Any], png: bytes, info: Mapping[str, Any]
) -> None:
    """Keep a PNG and its metadata in the ``text`` namespace; a cache that cannot be written is skipped."""
    png_path = config.cache_path("text", key, ".png")
    meta_path = config.cache_path("text", key, ".json")
    try:
        config.write_bytes(png_path, png)
        meta = {"keyed_on": dict(keyed_on), **info}
        config.write_text(meta_path, json.dumps(meta, sort_keys=True))
    except (OSError, CutsceneError):
        return


def _place(png: bytes, out: Path, config: Config) -> None:
    """Write PNG bytes to ``out`` inside the write roots, by temporary file and rename."""
    config.make_dirs(out.parent)
    config.write_bytes(out, png)


# ---------------------------------------------------------------- Pillow rendering


def _mask_layer(
    size: tuple[int, int], color: tuple[int, int, int], mask: Image.Image
) -> Image.Image:
    from PIL import Image as PILImage

    layer = PILImage.new("RGBA", size, (*color, 0))
    layer.putalpha(mask)
    return layer


def _measure(lines: Sequence[str], font: ImageFont.FreeTypeFont) -> float:
    return max((font.getlength(line) for line in lines), default=0.0)


def _draw_block(
    lines: Sequence[str],
    marks: Sequence[Sequence[int]],
    style: PackCaptions,
    *,
    font: ImageFont.FreeTypeFont,
    size: float,
    scale: float,
    align: str,
    pack: PackBundle | None,
) -> tuple[Image.Image, int, int]:
    """Draw the block; return the image and the inset of the block's edge."""
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFilter

    colors = {
        _INK: _rgb(resolve_color(style.ink, pack)),
        _EMPHASIS: _rgb(resolve_color(style.emphasis.color, pack)),
    }
    outline = _rgb(resolve_color(style.outline_color, pack))
    stroke = round(style.outline_px * scale) if style.outline_px > 0 else 0

    ascent, descent = font.getmetrics()
    advance = max(ascent + descent, round(size * style.line_height))
    text_w = math.ceil(_measure(lines, font))
    text_h = advance * (len(lines) - 1) + ascent + descent
    bleed = stroke + max(1, math.ceil(size * 0.06))

    look = style_shadow(style)
    shadow: tuple[int, int, float, float, tuple[int, int, int]] | None = None
    reach = 0
    if look is not None:
        dx = _shadow_offset(look.dx, size)
        dy = _shadow_offset(look.dy, size)
        blur = max(1.0, size * look.blur) if look.blur > 0 else 0.0
        reach = math.ceil(blur * 2.5) + max(abs(dx), abs(dy))
        shadow = (dx, dy, blur, look.opacity, _rgb(resolve_color(look.color, pack)))
    if style.plate is not None:
        pad_x = round(style.plate.pad_x * scale)
        pad_y = round(style.plate.pad_y * scale)
        extra_x, extra_y = max(0, reach - pad_x), max(0, reach - pad_y)
        margin_x, margin_y = pad_x + bleed + extra_x, pad_y + bleed + extra_y
    else:
        extra_x = extra_y = 0
        margin_x = margin_y = bleed + reach
    width = text_w + 2 * margin_x
    height = text_h + 2 * margin_y
    canvas_size = (max(width, 1), max(height, 1))

    fill_masks = {name: PILImage.new("L", canvas_size, 0) for name in colors}
    stroke_mask = PILImage.new("L", canvas_size, 0) if stroke else None
    for index, (line, line_marks) in enumerate(zip(lines, marks, strict=True)):
        line_w = font.getlength(line)
        if align == "left":
            x = float(margin_x)
        elif align == "right":
            x = margin_x + text_w - line_w
        else:
            x = margin_x + (text_w - line_w) / 2.0
        baseline = margin_y + ascent + index * advance
        for run, kind in _runs(line, line_marks):
            if run.strip():
                ImageDraw.Draw(fill_masks[kind]).text(
                    (x, baseline), run, font=font, fill=255, anchor="ls"
                )
                if stroke_mask is not None:
                    ImageDraw.Draw(stroke_mask).text(
                        (x, baseline),
                        run,
                        font=font,
                        fill=255,
                        anchor="ls",
                        stroke_width=stroke,
                        stroke_fill=255,
                    )
            x += font.getlength(run)

    image = PILImage.new("RGBA", canvas_size, (0, 0, 0, 0))
    inset_x = inset_y = 0
    if style.plate is not None:
        plate_color = _rgb(resolve_color(style.plate.color, pack))
        plate_mask = PILImage.new("L", canvas_size, 0)
        radius = round(style.plate.radius * scale)
        box = (
            extra_x + bleed,
            extra_y + bleed,
            width - extra_x - bleed - 1,
            height - extra_y - bleed - 1,
        )
        ImageDraw.Draw(plate_mask).rounded_rectangle(
            box, radius=radius, fill=round(255 * style.plate.opacity)
        )
        image = PILImage.alpha_composite(image, _mask_layer(canvas_size, plate_color, plate_mask))
        inset_x, inset_y = extra_x + bleed, extra_y + bleed
    else:
        inset_x, inset_y = margin_x, margin_y
    text_mask = PILImage.new("L", canvas_size, 0)
    for mask in (*fill_masks.values(), stroke_mask):
        if mask is not None:
            text_mask = PILImage.fromarray(_max_arrays(text_mask, mask))
    if shadow is not None:
        dx, dy, blur, opacity, shade = shadow
        moved = PILImage.new("L", canvas_size, 0)
        moved.paste(text_mask, (dx, dy))
        soft = moved.filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else moved
        soft = soft.point(lambda v: round(v * opacity))
        image = PILImage.alpha_composite(image, _mask_layer(canvas_size, shade, soft))
    if stroke_mask is not None:
        image = PILImage.alpha_composite(image, _mask_layer(canvas_size, outline, stroke_mask))
    for kind, color in colors.items():
        image = PILImage.alpha_composite(image, _mask_layer(canvas_size, color, fill_masks[kind]))
    return image, inset_x, inset_y


def _max_arrays(a: Image.Image, b: Image.Image) -> Any:
    import numpy as np

    return np.maximum(np.asarray(a), np.asarray(b))


def render_text(
    text: str,
    style: PackCaptions,
    *,
    pack: PackBundle | None,
    config: Config,
    scale: float,
    box_width: int,
    align: Literal["left", "center", "right"] = "center",
    emphasis: Sequence[str] = (),
    out: Path,
) -> RenderedText:
    """Draw a block of text into an RGBA PNG at ``out`` and describe it.

    ``scale`` maps the style's canvas pixels to output pixels. ``box_width``
    is the widest the block may be, in output pixels, plate included; a
    block that would be wider is drawn smaller. ``align`` sets how lines sit
    against each other. ``emphasis`` lists phrases of ``text`` to draw in the
    emphasis color. When the style names a ``template``, the text is drawn
    by :func:`render_html` instead and ``renderer`` is ``chrome``.
    """
    if scale <= 0 or not math.isfinite(scale):
        raise InvalidInput(f"scale is {scale}; it must be above 0", fix="pass a scale such as 1.0")
    if box_width < 1:
        raise InvalidInput(
            f"box_width is {box_width}; it must be at least 1 pixel",
            fix="pass the room the text has",
        )
    cased = apply_case(text, style.case)
    lines = wrap_lines(cased, style.max_chars_per_line, style.max_lines)
    if not lines:
        raise InvalidInput(
            "the text is empty after removing spaces", fix="give the text at least one word"
        )
    if style.template is not None:
        return _render_template_text(
            lines,
            style,
            pack=pack,
            config=config,
            scale=scale,
            box_width=box_width,
            align=align,
            emphasis=emphasis,
            out=out,
        )
    font_data = _read_font(_font_file(style.font, pack), config)
    keyed_on = {
        "v": CACHE_VERSION,
        "renderer": "pillow",
        "lines": lines,
        "style": style.model_dump(mode="json"),
        "colors": {name: resolve_color(name, pack) for name in ("ink", "ground", "accent")},
        "scale": round(scale, 6),
        "box_width": int(box_width),
        "align": align,
        "emphasis": list(emphasis),
        "font": _font_identity(font_data),
    }
    key = cache_key(json.dumps(keyed_on, sort_keys=True))
    cached = _cache_get(config, key, keyed_on)
    if cached is not None:
        hit, png = cached
        _place(png, out, config)
        return RenderedText(
            png=out,
            width=hit["width"],
            height=hit["height"],
            lines=lines,
            renderer="pillow",
            text=" ".join(lines),
            font_px=hit["font_px"],
            shrunk=hit["shrunk"],
            inset_x=hit["inset_x"],
            inset_y=hit["inset_y"],
            sha256=hit["sha256"],
            missing_glyphs=hit.get("missing_glyphs", []),
        )

    size = style.size_px * scale
    font = _load_font(font_data, size)
    marks = _classes(lines, emphasis)
    drawn_lines, missing = _drawable(lines, font)
    shrunk = False
    for _ in range(12):
        image, inset_x, inset_y = _draw_block(
            drawn_lines, marks, style, font=font, size=size, scale=scale, align=align, pack=pack
        )
        block_w = image.width - 2 * inset_x
        if block_w <= box_width or size <= _MIN_FONT_PX:
            break
        shrunk = True
        size = max(_MIN_FONT_PX, size * box_width / block_w * 0.995)
        font = _load_font(font_data, size)
    data = _files.image_bytes(image, "PNG", optimize=False)
    _place(data, out, config)
    digest = _sha256_bytes(data)
    info = {
        "width": image.width,
        "height": image.height,
        "font_px": round(size, 3),
        "shrunk": shrunk,
        "inset_x": inset_x,
        "inset_y": inset_y,
        "sha256": digest,
        "missing_glyphs": missing,
    }
    _cache_put(config, key, keyed_on, data, info)
    return RenderedText(
        png=out,
        width=image.width,
        height=image.height,
        lines=lines,
        renderer="pillow",
        text=" ".join(lines),
        font_px=round(size, 3),
        shrunk=shrunk,
        inset_x=inset_x,
        inset_y=inset_y,
        sha256=digest,
        missing_glyphs=missing,
    )


def _render_template_text(
    lines: Sequence[str],
    style: PackCaptions,
    *,
    pack: PackBundle | None,
    config: Config,
    scale: float,
    box_width: int,
    align: str,
    emphasis: Sequence[str],
    out: Path,
) -> RenderedText:
    from PIL import Image as PILImage

    if pack is None or style.template is None:
        raise InvalidInput(
            "a text style with a template needs the pack that holds the template",
            code="pack_missing",
            fix='add "pack": "<pack name>" at the top of the document',
        )
    template = pack.resolve(style.template)
    allowed = (template.parent, *((pack.root,) if pack.root is not None else ()))
    size = style.size_px * scale
    marks = _classes(lines, emphasis)
    markup_lines = []
    for line, line_marks in zip(lines, marks, strict=True):
        parts = []
        for run, kind in _runs(line, line_marks):
            escaped = html.escape(run, quote=True)
            if kind == _EMPHASIS:
                parts.append(f'<span class="emphasis">{escaped}</span>')
            else:
                parts.append(escaped)
        markup_lines.append("".join(parts))
    look = style_shadow(style)
    shadow_css = "none"
    if look is not None:
        shade = _rgb(resolve_color(look.color, pack))
        shadow_css = (
            f"{_px(look.dx * size)}px {_px(look.dy * size)}px {_px(look.blur * size)}px "
            f"rgba({shade[0]}, {shade[1]}, {shade[2]}, {_px(look.opacity)})"
        )
    values = {
        "text": " ".join(lines),
        "size_px": _px(size),
        "ink": resolve_color(style.ink, pack),
        "accent": resolve_color(style.emphasis.color, pack),
        "ground": resolve_color("ground", pack),
        "align": align,
        "max_width_px": str(int(box_width)),
        "outline_color": resolve_color(style.outline_color, pack),
        "outline_px": _px(style.outline_px * scale),
        "shadow": shadow_css,
        "line_height": _px(style.line_height),
    }
    raw = {"html": "<br>".join(markup_lines)}
    height = max(64, math.ceil(size * style.line_height * (len(lines) + 2)) + 2 * math.ceil(size))
    shot_png = _html_png(
        template,
        values,
        raw,
        width=int(box_width),
        height=height,
        config=config,
        transparent=True,
        allowed=allowed,
    )
    with PILImage.open(io.BytesIO(shot_png)) as shot:
        page = shot.convert("RGBA")
    bbox = page.getchannel("A").getbbox()
    if bbox is None:
        raise ToolError(
            f"template {style.template} drew nothing for {' '.join(lines)!r}",
            code="template_failed",
            fix="make the template draw its {{text}} or {{html}} placeholder on a transparent page",
        )
    block = page.crop(bbox)
    data = _files.image_bytes(block, "PNG", optimize=False)
    _place(data, out, config)
    return RenderedText(
        png=out,
        width=block.width,
        height=block.height,
        lines=list(lines),
        renderer="chrome",
        text=" ".join(lines),
        font_px=round(size, 3),
        shrunk=False,
        sha256=_sha256_bytes(data),
    )


def _px(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- cards


def render_card(
    seg: CardSegment,
    *,
    timeline: Timeline,
    pack: PackBundle | None,
    config: Config,
    out: Path,
) -> Path:
    """Draw a full-frame title card at the master's size and return ``out``.

    With a ``template``, the pack's HTML file draws the card through
    :func:`render_html`; its placeholders ``{{text}}``, ``{{sub}}``,
    ``{{ink}}``, ``{{ground}}``, ``{{accent}}``, ``{{width}}`` and
    ``{{height}}`` are filled, and anything the template leaves transparent
    shows the ground color. Without one, ``text`` and ``sub`` are drawn
    centered on the ground color: the main line at 1.5 times the caption
    size of the pack's style (69 px on a 1080 px canvas by default), the sub
    line at 0.85 times, each wrapped to fit 80% of the width. Colors: the
    card's own, else the pack's ``ink`` and ``ground``, else white on the
    timeline's background. The PNG is opaque RGB. ``out`` must be inside the
    write roots; it is written by temporary file and rename, never through a
    link.
    """
    from PIL import Image as PILImage

    width, height = int(timeline.width), int(timeline.height)
    ink = seg.ink or (
        resolve_color("ink", pack) if pack and "ink" in pack.pack.brand.colors else "#FFFFFF"
    )
    ground = seg.ground or (
        resolve_color("ground", pack)
        if pack and "ground" in pack.pack.brand.colors
        else timeline.background
    )
    ink, ground = ink.upper(), ground.upper()
    if seg.template is not None:
        from cutscene.schemas.pack import resolve_asset

        template = resolve_asset(seg.template, config, pack)
        allowed = (
            template.parent,
            *((pack.root,) if pack is not None and pack.root is not None else ()),
        )
        accent = resolve_color("accent", pack)
        values = {
            "text": seg.text or "",
            "sub": seg.sub or "",
            "ink": ink,
            "ground": ground,
            "accent": accent,
            "width": str(width),
            "height": str(height),
        }
        shot_png = _html_png(
            template,
            values,
            {},
            width=width,
            height=height,
            config=config,
            transparent=True,
            allowed=allowed,
        )
        with PILImage.open(io.BytesIO(shot_png)) as shot:
            page = shot.convert("RGBA")
        card = PILImage.new("RGBA", (width, height), (*_rgb(ground), 255))
        card = PILImage.alpha_composite(card, page)
        _place(_files.image_bytes(card.convert("RGB"), "PNG", optimize=False), out, config)
        return out

    base = resolve_style(None, pack)
    factor = canvas_factor(width, pack)
    card_font = pack.pack.brand.fonts.get("card") if pack is not None else None
    font_data = _read_font(
        pack.resolve(card_font) if pack is not None and card_font else _font_file(base.font, pack),
        config,
    )
    card = PILImage.new("RGB", (width, height), _rgb(ground))
    blocks: list[tuple[list[str], ImageFont.FreeTypeFont, float]] = []
    room = width * 0.8
    for value, ratio in ((seg.text, 1.5), (seg.sub, 0.85)):
        if not value or not value.strip():
            continue
        size = base.size_px * ratio * factor
        font = _load_font(font_data, size)
        lines, _ = _drawable(_fit_lines(value, font, room), font)
        widest = _measure(lines, font)
        if widest > room:
            size = max(_MIN_FONT_PX, size * room / widest)
            font = _load_font(font_data, size)
        blocks.append((lines, font, size))
    if blocks:
        from PIL import ImageDraw

        heights = []
        for lines, font, size in blocks:
            ascent, descent = font.getmetrics()
            advance = max(ascent + descent, round(size * _LINE_ADVANCE))
            heights.append((advance, ascent, advance * (len(lines) - 1) + ascent + descent))
        gap = round(blocks[0][2] * 0.5) if len(blocks) > 1 else 0
        total = sum(h for _, _, h in heights) + gap * (len(blocks) - 1)
        top = (height - total) / 2.0
        mask = PILImage.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for (lines, font, _), (advance, ascent, block_h) in zip(blocks, heights, strict=True):
            for i, line in enumerate(lines):
                x = (width - font.getlength(line)) / 2.0
                draw.text((x, top + ascent + i * advance), line, font=font, fill=255, anchor="ls")
            top += block_h + gap
        card.paste(PILImage.new("RGB", (width, height), _rgb(ink)), (0, 0), mask)
    _place(_files.image_bytes(card, "PNG", optimize=False), out, config)
    return out


def _fit_lines(text: str, font: ImageFont.FreeTypeFont, room: float) -> list[str]:
    """Wrap text by character count so that each line fits ``room`` pixels where it can."""
    sample = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLM"
    per_char = max(font.getlength(sample) / len(sample), 1.0)
    max_chars = max(6, int(room / per_char))
    lines = wrap_lines(text, max_chars, 4)
    while max_chars > 6 and _measure(lines, font) > room:
        max_chars -= 1
        lines = wrap_lines(text, max_chars, 4)
    return lines


# ---------------------------------------------------------------- HTML templates through Chrome

ISSUES_IN_ERROR = 3
"""Problems an error envelope lists at most; the rest are counted, so the envelope stays within
the 500 tokens docs/internals/contracts.md section 2 allows a result that is not ``ok``."""

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_CHROME_TIMEOUT_S = 60.0

_session_var: contextvars.ContextVar[_ChromeSession | None] = contextvars.ContextVar(
    "cutscene_chrome_session", default=None
)


def _fill_template(text: str, values: Mapping[str, str], raw: Mapping[str, str]) -> str:
    def sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in raw:
            return raw[name]
        if name in values:
            return html.escape(str(values[name]), quote=True)
        return ""

    return _PLACEHOLDER.sub(sub, text)


def _page_html(template: Path, values: Mapping[str, str], raw: Mapping[str, str]) -> str:
    try:
        text = _files.read_text(template, config=None)
    except (OSError, CutsceneError, UnicodeDecodeError) as exc:
        raise InvalidInput(
            f"template {template.name} could not be read as UTF-8 text: {exc}",
            fix="save the template as a UTF-8 HTML file",
        ) from None
    filled = _fill_template(text, values, raw)
    head = (
        f'<base href="{html.escape(template.parent.as_uri(), quote=True)}/">'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; img-src file: data:; font-src file: data:; "
        "style-src file: 'unsafe-inline'\">"
    )
    match = re.search(r"<head[^>]*>", filled, flags=re.IGNORECASE)
    if match:
        return filled[: match.end()] + head + filled[match.end() :]
    return "<head>" + head + "</head>" + filled


def render_html(
    template: Path,
    values: Mapping[str, str],
    *,
    width: int,
    height: int,
    out: Path,
    config: Config,
    transparent: bool = True,
) -> Path:
    """Screenshot an HTML file with headless Chrome into a ``width`` x ``height`` PNG at ``out``.

    Every ``{{name}}`` placeholder is replaced by ``values[name]``, HTML-escaped;
    a placeholder with no value becomes empty. Relative links in the template
    resolve against the template's folder, so a pack's fonts and images load.
    The page runs with a throwaway profile in a private temporary folder
    outside every folder a tool writes (:class:`cutscene.safefs.PrivateDir`),
    scripts and network requests blocked (a content
    security policy, a host resolver that resolves nothing, and blocked http,
    https and websocket URLs), and a device scale of 1. Every request the page
    makes is intercepted: only ``data:`` URLs and ``file:`` URLs whose real
    path is inside the template's folder, or inside the read roots, are
    answered; anything else fails, so a template cannot pull a file from
    outside the roots into the picture. With ``transparent`` the page's
    default background is transparent, so the PNG keeps an alpha channel.
    ``out`` must be inside the write roots. Raises
    ``Unavailable(feature="chrome")`` when no Chrome or Chromium binary is
    found.
    """
    png = _html_png(
        template,
        values,
        {},
        width=width,
        height=height,
        config=config,
        transparent=transparent,
        allowed=(template.parent,),
    )
    _place(png, out, config)
    return out


def _html_png(
    template: Path,
    values: Mapping[str, str],
    raw: Mapping[str, str],
    *,
    width: int,
    height: int,
    config: Config,
    transparent: bool,
    allowed: Sequence[Path],
) -> bytes:
    """The screenshot of a filled template as PNG bytes, from the ``text`` cache when it is there."""
    if width < 1 or height < 1 or width > 16384 or height > 16384:
        raise InvalidInput(
            f"page size {width}x{height} is outside 1 to 16384 pixels",
            fix="render at the master's size, such as 1080x1920",
        )
    if not template.is_file():
        raise NotFound(f"template {template} does not exist", details={"path": str(template)})
    page = _page_html(template, values, raw)
    keyed_on = {
        "v": CACHE_VERSION,
        "renderer": "chrome",
        "page_sha256": hashlib.sha256(page.encode("utf-8")).hexdigest(),
        "folder_files": _folder_identity(template.parent),
        "width": width,
        "height": height,
        "transparent": transparent,
    }
    key = cache_key(json.dumps(keyed_on, sort_keys=True))
    cached = _cache_get(config, key, keyed_on)
    if cached is not None:
        return cached[1]
    chrome = _require_chrome(config)
    session = _session_var.get()
    if session is not None and session.chrome == chrome and session.config is config:
        png = session.screenshot(
            page, width=width, height=height, transparent=transparent, allowed=allowed
        )
    else:
        with _ChromeSession(chrome, config) as fresh:
            png = fresh.screenshot(
                page, width=width, height=height, transparent=transparent, allowed=allowed
            )
    _cache_put(config, key, keyed_on, png, {"sha256": _sha256_bytes(png)})
    return png


def _folder_identity(folder: Path) -> list[str]:
    """Names, sizes and modification times of the files a template can load from its folder tree.

    Links are listed by their own size and time and never followed.
    """
    entries: list[str] = []
    try:
        for path in sorted(folder.rglob("*"))[:500]:
            st = path.lstat()
            if stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
                entries.append(f"{path.relative_to(folder)}|{st.st_size}|{st.st_mtime_ns}")
    except OSError:
        return entries
    return entries


def _require_chrome(config: Config) -> str:
    from cutscene.doctor import find_chrome

    chrome = find_chrome(config)
    if chrome is None:
        raise Unavailable(
            "rendering an HTML template needs Chrome or Chromium, and none was found",
            feature="chrome",
            fix="install Google Chrome, or set CUTSCENE_CHROME to a Chrome or Chromium binary",
        )
    if os.name != "posix":
        raise Unavailable(
            "rendering HTML templates drives Chrome through a pipe that needs a POSIX system",
            feature="chrome",
            fix="render templates on macOS or Linux, or use a style without a template",
        )
    return chrome


@contextlib.contextmanager
def chrome_session(config: Config) -> Iterator[None]:
    """Keep one headless Chrome open for every template drawn inside the ``with`` block.

    Drawing many captions with a template style starts Chrome once instead
    of once per cue. Without Chrome the block runs normally and the first
    template raises ``Unavailable`` as it would anyway.
    """
    from cutscene.doctor import find_chrome

    chrome = find_chrome(config)
    if chrome is None or os.name != "posix" or _session_var.get() is not None:
        yield
        return
    session = _ChromeSession(chrome, config)
    token = _session_var.set(session)
    try:
        yield
    finally:
        _session_var.reset(token)
        session.close()


class _ChromeSession:
    """Headless Chrome driven over the DevTools protocol on a pipe (file descriptors 3 and 4).

    Chrome opens its profile by name and keeps writing into it while it
    runs, so the profile and the pages live in a :class:`cutscene.safefs.PrivateDir`:
    a fresh 0700 folder in the system's temporary folder, outside every
    folder a tool writes, which no tool call can name or plant a link in.
    The ``profile`` folder is made before Chrome starts, checked to be the
    same folder after it exits, and the whole private folder is deleted when
    the session closes with a walk that follows no link.
    """

    def __init__(self, chrome: str, config: Config) -> None:
        self.chrome = chrome
        self.config = config
        self._log = WriteLog()
        self._private = safefs.PrivateDir("chrome", avoid=config.write_roots())
        self._dir = self._private.path
        os.mkdir(self._dir / "profile", 0o700)
        profile = os.lstat(self._dir / "profile")
        self._profile = (profile.st_dev, profile.st_ino)
        self._allowed: tuple[Path, ...] = ()
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_id = 0
        self._buffer = b""
        self._pages = 0

    def __enter__(self) -> _ChromeSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- process

    def _start(self) -> None:
        cmd_read, cmd_write = os.pipe()
        res_read, res_write = os.pipe()
        child_cmd = _high_fd(cmd_read)
        child_res = _high_fd(res_write)

        def setup() -> None:  # runs in the child before exec
            os.dup2(child_cmd, 3)
            os.dup2(child_res, 4)

        args = [
            self.chrome,
            "--headless=new",
            "--remote-debugging-pipe",
            f"--user-data-dir={self._dir / 'profile'}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-sync",
            "--hide-scrollbars",
            "--mute-audio",
            "--no-pings",
            "--metrics-recording-only",
            "--allow-file-access-from-files",
            "--force-device-scale-factor=1",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--proxy-server=127.0.0.1:9",
            "--proxy-bypass-list=<-loopback>",
            "about:blank",
        ]
        try:
            self._proc = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(3, 4),
                preexec_fn=setup,
                close_fds=True,
            )
        except OSError as exc:
            raise Unavailable(
                f"Chrome at {self.chrome} could not be started: {exc}",
                feature="chrome",
                fix="install Google Chrome, or set CUTSCENE_CHROME to a working binary",
            ) from None
        finally:
            for fd in (cmd_read, res_write, child_cmd, child_res):
                with contextlib.suppress(OSError):
                    os.close(fd)
        self._write = cmd_write
        self._read = res_read

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            self._next_id += 1
            message = {"id": self._next_id, "method": "Browser.close", "params": {}}
            with contextlib.suppress(OSError):
                os.write(self._write, json.dumps(message).encode("utf-8") + b"\0")
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
            for fd in (self._write, self._read):
                with contextlib.suppress(OSError):
                    os.close(fd)
        try:
            moved = self._profile_moved()
        finally:
            self._private.remove()
        if moved:
            raise Refused(
                "Chrome's private profile folder was replaced while it ran; the drawing is discarded",
                code="link_in_the_way",
                fix="run the render again; nothing else may write into cutscene's temporary folders",
            )

    def _profile_moved(self) -> bool:
        """True when ``profile`` is no longer the folder made before Chrome started."""
        try:
            st = os.lstat(self._dir / "profile")
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != self._profile

    # -- protocol

    def _send(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        session_id: str | None = None,
        timeout_s: float = _CHROME_TIMEOUT_S,
        wait_event: str | None = None,
    ) -> dict[str, Any]:
        if self._proc is None:
            self._start()
        self._next_id += 1
        msg_id = self._next_id
        message: dict[str, Any] = {"id": msg_id, "method": method, "params": dict(params)}
        if session_id is not None:
            message["sessionId"] = session_id
        data = json.dumps(message).encode("utf-8") + b"\0"
        view = memoryview(data)
        while view:
            written = os.write(self._write, view)
            view = view[written:]
        deadline = time.monotonic() + timeout_s
        result: dict[str, Any] | None = None
        event_seen = wait_event is None
        while result is None or not event_seen:
            reply = self._receive(deadline, method)
            if reply.get("method") == "Fetch.requestPaused":
                self._answer_request(reply)
                continue
            if reply.get("id") == msg_id:
                if "error" in reply:
                    raise ToolError(
                        f"Chrome refused {method}: {reply['error'].get('message', reply['error'])}",
                        code="template_failed",
                        fix="check that the template is a plain HTML page",
                    )
                result = reply.get("result", {})
            elif wait_event is not None and reply.get("method") == wait_event:
                event_seen = True
        return result

    def _receive(self, deadline: float, method: str) -> dict[str, Any]:
        while b"\0" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError(
                    f"Chrome did not answer {method} within {_CHROME_TIMEOUT_S:.0f} s",
                    code="template_failed",
                    fix="check the template for pages that never finish loading",
                )
            ready, _, _ = select.select([self._read], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(self._read, 1 << 20)
            if not chunk:
                raise ToolError(
                    f"Chrome exited while answering {method}",
                    code="template_failed",
                    fix="run cutscene doctor to check the Chrome install",
                )
            self._buffer += chunk
        raw, _, self._buffer = self._buffer.partition(b"\0")
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}

    def _post(self, method: str, params: Mapping[str, Any], session_id: str | None) -> None:
        """Send a command without waiting for its answer (the answer is read and dropped later)."""
        self._next_id += 1
        message: dict[str, Any] = {"id": self._next_id, "method": method, "params": dict(params)}
        if session_id is not None:
            message["sessionId"] = session_id
        view = memoryview(json.dumps(message).encode("utf-8") + b"\0")
        while view:
            written = os.write(self._write, view)
            view = view[written:]

    def _allowed_file(self, url: str) -> Path | None:
        """The real path of a ``file:`` URL inside an allowed folder or the read roots, else None."""
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            return None
        text = urllib.parse.unquote(parsed.path)
        if "\x00" in text:
            return None
        real = safefs.canonical(Path(os.path.realpath(text)))
        if any(safefs.inside(real, folder) for folder in self._allowed):
            return real
        return real if self.config.can_read(real) else None

    def _allows(self, url: str) -> bool:
        """True for a ``data:`` URL, or a ``file:`` URL whose real path is inside an allowed folder or the read roots."""
        if url.startswith("data:") or url == "about:blank":
            return True
        return self._allowed_file(url) is not None

    def _file_body(self, url: str) -> bytes | None:
        """The bytes a ``file:`` request is answered with, read by cutscene itself, or None to refuse it.

        Chrome never opens a file by name: the path is resolved and tested
        against the allowed folders and the read roots, then the file is
        opened without following a link at any step (a link or a hard link
        swapped in after the test is refused), and its bytes go back in the
        answer.
        """
        real = self._allowed_file(url)
        if real is None:
            return None
        try:
            with safefs.open_read(real) as handle:
                data = handle.read(_PAGE_FILE_LIMIT + 1)
        except (CutsceneError, OSError):
            return None
        return data if len(data) <= _PAGE_FILE_LIMIT else None

    def _answer_request(self, event: Mapping[str, Any]) -> None:
        params = event.get("params") or {}
        request_id = params.get("requestId")
        url = str((params.get("request") or {}).get("url", ""))
        session_id = event.get("sessionId")
        if not isinstance(request_id, str):
            return
        if url.startswith("data:") or url == "about:blank":
            self._post("Fetch.continueRequest", {"requestId": request_id}, session_id)
            return
        body = self._file_body(url)
        if body is None:
            self._post(
                "Fetch.failRequest",
                {"requestId": request_id, "errorReason": "AccessDenied"},
                session_id,
            )
            return
        kind = (
            mimetypes.guess_type(urllib.parse.urlsplit(url).path)[0] or "application/octet-stream"
        )
        self._post(
            "Fetch.fulfillRequest",
            {
                "requestId": request_id,
                "responseCode": 200,
                "responseHeaders": [{"name": "Content-Type", "value": kind}],
                "body": base64.b64encode(body).decode("ascii"),
            },
            session_id,
        )

    def screenshot(
        self,
        page: str,
        *,
        width: int,
        height: int,
        transparent: bool,
        allowed: Sequence[Path] = (),
    ) -> bytes:
        """Load one page at a fixed viewport and return its PNG bytes.

        Requests are paused and answered one by one: the page itself, ``data:``
        URLs and ``file:`` URLs inside ``allowed`` (the template's folder and
        pack) or inside the read roots continue; everything else fails.
        """
        self._pages += 1
        html_path = self._dir / f"page{self._pages}.html"
        with safefs.open_write(html_path, overwrite=False, log=self._log) as handle:
            handle.write(page.encode("utf-8"))
        folders = [self._dir]
        for folder in allowed:
            with contextlib.suppress(OSError, RuntimeError):
                folders.append(safefs.canonical(Path(os.path.realpath(folder))))
        self._allowed = tuple(folders)
        target = self._send("Target.createTarget", {"url": "about:blank"})["targetId"]
        session = self._send("Target.attachToTarget", {"targetId": target, "flatten": True})[
            "sessionId"
        ]
        try:
            self._send("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}, session_id=session)
            self._send("Page.enable", {}, session_id=session)
            self._send("Network.enable", {}, session_id=session)
            self._send(
                "Network.setBlockedURLs",
                {"urls": ["http://*", "https://*", "ws://*", "wss://*", "ftp://*"]},
                session_id=session,
            )
            self._send("Emulation.setScriptExecutionDisabled", {"value": True}, session_id=session)
            self._send(
                "Emulation.setDeviceMetricsOverride",
                {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
                session_id=session,
            )
            if transparent:
                self._send(
                    "Emulation.setDefaultBackgroundColorOverride",
                    {"color": {"r": 0, "g": 0, "b": 0, "a": 0}},
                    session_id=session,
                )
            self._send(
                "Page.navigate",
                {"url": html_path.as_uri()},
                session_id=session,
                wait_event="Page.loadEventFired",
            )
            self._send(
                "Runtime.evaluate",
                {"expression": "document.fonts.ready.then(() => true)", "awaitPromise": True},
                session_id=session,
            )
            shot = self._send(
                "Page.captureScreenshot",
                {
                    "format": "png",
                    "clip": {"x": 0, "y": 0, "width": width, "height": height, "scale": 1},
                    "fromSurface": True,
                    "captureBeyondViewport": False,
                },
                session_id=session,
            )
        finally:
            with contextlib.suppress(ToolError):
                self._send("Target.closeTarget", {"targetId": target})
            with contextlib.suppress(CutsceneError, OSError):
                safefs.remove_file(html_path, self._log)
        data = base64.b64decode(shot["data"])
        return _exact_size(data, width, height)


_PAGE_FILE_LIMIT = 64 * 1024 * 1024
"""Largest file a template page may load (a font, an image); larger requests fail."""


def _high_fd(fd: int) -> int:
    """A duplicate of ``fd`` numbered 10 or above, so moving it onto 3 or 4 in the child is safe."""
    import fcntl

    return fcntl.fcntl(fd, fcntl.F_DUPFD, 10)


def _exact_size(png: bytes, width: int, height: int) -> bytes:
    """Return PNG bytes of exactly ``width`` x ``height``, padding or cutting at the bottom right."""
    import io

    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(png)) as shot:
        if shot.size == (width, height):
            return png
        image = shot.convert("RGBA")
    canvas = PILImage.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.paste(image.crop((0, 0, min(width, image.width), min(height, image.height))), (0, 0))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()

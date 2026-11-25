"""Rules on captions: cue order, line count and length, the safe area, and emphasis.

Rules: ``caption_order``, ``caption_lines``, ``caption_chars``,
``caption_safe_area`` and ``caption_emphasis``. Lines are wrapped with
``cutscene.core.text.wrap_lines`` and the style comes from
``cutscene.core.text.resolve_style`` (M6), the same calls that draw the
captions, so a cue that passes here wraps the same way in the render.

The caption block is centered horizontally on the middle of the safe area each
rendition shows (as ``cutscene.core.captions`` places it for ``align:
center``; a left or right block fits exactly when a centered one does) and
vertically on the style's ``center_y``. Its height is the line count times
the text size times the style's ``line_height``, its width the longest line times the text size times
``CHAR_WIDTH``, plus the plate's padding on each side. Style values are in
the pack canvas's pixels and are scaled to the master. The block must sit
inside the pack's safe area (the whole canvas without a pack) and inside the
window every rendition shows of the master.
"""

from __future__ import annotations

import difflib
import math

from cutscene.core.edl import Rect, graphics_map
from cutscene.core.rules.base import CHAR_WIDTH, RuleContext, fmt_s, short
from cutscene.errors import CutsceneError
from cutscene.schemas.base import pointer
from cutscene.schemas.pack import PackCaptions

__all__ = ["run", "style_for"]

_EPS = 1e-6


def style_for(ctx: RuleContext, path: str, ref: str | None) -> PackCaptions | None:
    """The text style a reference names, or ``None`` when it cannot be resolved here.

    A built-in name that does not exist is reported as ``asset_exists`` at
    ``path``. A ``pack:`` style whose file did not resolve was already
    reported by the asset rules.
    """
    if ctx.resolve_style is None:
        return None
    if ref in ctx.styles:
        return ctx.styles[ref]
    style: PackCaptions | None = None
    pack_ref = ref is not None and ref.startswith("pack:")
    if pack_ref and (ctx.pack is None or path not in ctx.resolved):
        ctx.styles[ref] = None
        return None
    try:
        style = ctx.resolve_style(ref, ctx.pack)
    except CutsceneError as exc:
        if pack_ref:
            message = f"style {ref} cannot be read: {exc.message}"
        else:
            message = f"style {ref!r} is neither a built-in style (plain, plate) nor a pack:captions/<name> file"
        ctx.error(
            path,
            "asset_exists",
            message,
            'set style to "plain" or "plate", or to pack:captions/<name> for a style file in the pack',
        )
    ctx.styles[ref] = style
    return style


def _order(ctx: RuleContext) -> None:
    captions = ctx.edl.captions
    assert captions is not None
    end = ctx.lay.duration_s
    half = 0.5 / float(ctx.lay.fps)
    previous = None
    for k, cue in enumerate(captions.cues):
        base = ("captions", "cues", k)
        if cue.from_ >= cue.to - _EPS:
            ctx.error(
                pointer(*base, "to"),
                "caption_order",
                f"cue {k} ends at {fmt_s(cue.to)} s, not after its start at {fmt_s(cue.from_)} s",
                f"set to to {fmt_s(min(cue.from_ + 1.0, end))}",
            )
        elif cue.from_ >= end - _EPS:
            ctx.error(
                pointer(*base, "from"),
                "caption_order",
                f"cue {k} starts at {fmt_s(cue.from_)} s, after the timeline ends at {fmt_s(end)} s",
                "remove the cue, or lengthen the edit",
            )
        elif cue.to > end + half:
            ctx.error(
                pointer(*base, "to"),
                "caption_order",
                f"cue {k} ends at {fmt_s(cue.to)} s, past the end of the timeline at {fmt_s(end)} s",
                f"set to to {fmt_s(math.floor(end * 1000) / 1000)}",
            )
        if previous is not None:
            if cue.from_ < previous.from_ - _EPS:
                ctx.error(
                    pointer(*base, "from"),
                    "caption_order",
                    f"cue {k} starts at {fmt_s(cue.from_)} s, before cue {k - 1} at {fmt_s(previous.from_)} s",
                    f"list the cues in time order: move cue {k} before cue {k - 1}",
                )
            elif cue.from_ < previous.to - _EPS:
                fix = (
                    f"set from to {fmt_s(previous.to)}"
                    if previous.to < cue.to - _EPS
                    else f"set to of cue {k - 1} to {fmt_s(cue.from_)}"
                )
                ctx.error(
                    pointer(*base, "from"),
                    "caption_order",
                    f"cue {k} starts at {fmt_s(cue.from_)} s, while cue {k - 1} runs until {fmt_s(previous.to)} s",
                    fix,
                )
        previous = cue


def _split_fix(ctx: RuleContext, text: str, start: float, stop: float, style: PackCaptions) -> str:
    assert ctx.wrap_lines is not None
    lines = ctx.wrap_lines(text, style.max_chars_per_line, 1000)
    step = style.max_lines
    chunks = [" ".join(lines[n : n + step]) for n in range(0, len(lines), step)]
    total = sum(len(c) for c in chunks) or 1
    cuts = [start]
    used = 0
    for chunk in chunks[:-1]:
        used += len(chunk)
        cuts.append(round(start + (stop - start) * used / total, 3))
    cuts.append(stop)
    parts = [
        f"{fmt_s(cuts[n])}-{fmt_s(cuts[n + 1])} s {short(chunks[n], 32)}"
        for n in range(min(len(chunks), 2))
    ]
    more = f", and {len(chunks) - 2} more" if len(chunks) > 2 else ""
    return f"split it into {len(chunks)} cues: " + ", then ".join(parts) + more


def _windows(ctx: RuleContext) -> list[tuple[str, Rect]]:
    """Where the caption block may sit in each rendition, in master pixels."""
    edl = ctx.edl
    width, height = float(edl.timeline.width), float(edl.timeline.height)
    top, bottom, left, right = 0.0, height, 0.0, width
    if ctx.pack is not None:
        area = ctx.pack.pack.brand.safe_area
        scale = ctx.canvas_scale
        top = area.top * scale
        left = area.left * scale
        if area.bottom is not None:
            bottom = area.bottom * scale
        if area.right is not None:
            right = area.right * scale
    out: list[tuple[str, Rect]] = []
    for rend in edl.output_renditions():
        win = graphics_map(edl.timeline, rend).window
        x0, y0 = max(win.x, left), max(win.y, top)
        x1, y1 = min(win.x + win.w, right), min(win.y + win.h, bottom)
        out.append((rend.id, Rect(x0, y0, max(x1 - x0, 0.0), max(y1 - y0, 0.0))))
    return out


def _block(
    ctx: RuleContext, style: PackCaptions, lines: int, longest: int, cx: float | None = None
) -> Rect:
    """The estimated caption block, centered on ``cx`` (the master's middle when None)."""
    scale = ctx.canvas_scale
    size = style.size_px * scale
    w = longest * size * CHAR_WIDTH
    h = lines * size * style.line_height
    if style.plate is not None:
        w += 2 * style.plate.pad_x * scale
        h += 2 * style.plate.pad_y * scale
    if cx is None:
        cx = ctx.edl.timeline.width / 2.0
    cy = style.center_y * scale
    return Rect(cx - w / 2.0, cy - h / 2.0, w, h)


def _leaves(block: Rect, area: Rect) -> tuple[bool, bool]:
    """(leaves vertically, leaves horizontally)."""
    tol = 0.5
    vertical = block.y < area.y - tol or block.y + block.h > area.y + area.h + tol
    horizontal = block.x < area.x - tol or block.x + block.w > area.x + area.w + tol
    return vertical, horizontal


def _safe_area(ctx: RuleContext, style: PackCaptions, cue_lines: dict[int, list[str]]) -> None:
    captions = ctx.edl.captions
    assert captions is not None
    windows = _windows(ctx)
    one_line = _block(ctx, style, 1, 0)
    bad = [(name, area) for name, area in windows if _leaves(one_line, area)[0]]
    scale = ctx.canvas_scale
    if bad:
        name, area = bad[0]
        half = one_line.h / 2.0
        lo = max(a.y + half for _, a in windows) / scale
        hi = min(a.y + a.h - half for _, a in windows) / scale
        path = pointer("captions", "style") if captions.style is not None else pointer("captions")
        where = ", ".join(n for n, _ in bad)
        fix = (
            f"use a style whose center_y is from {math.ceil(lo)} to {math.floor(hi)} on the pack canvas, or drop rendition {name}"
            if hi >= lo
            else f"drop rendition {name}, whose window has no room for a caption line"
        )
        ctx.error(
            path,
            "caption_safe_area",
            f"a one-line caption at y {one_line.y:.0f}-{one_line.y + one_line.h:.0f} leaves the safe area of rendition {where} (y {area.y:.0f}-{area.y + area.h:.0f})",
            fix,
        )
        return
    for k, lines in cue_lines.items():
        longest = max((len(line) for line in lines), default=0)
        for name, area in windows:
            # The renderer centers the block on the middle of the safe area the rendition shows.
            block = _block(ctx, style, len(lines), longest, cx=area.x + area.w / 2.0)
            vertical, horizontal = _leaves(block, area)
            if not (vertical or horizontal):
                continue
            if vertical:
                line_h = style.size_px * scale * style.line_height
                pads = block.h - len(lines) * line_h
                cy = block.cy
                half = min(cy - area.y, area.y + area.h - cy)
                room = int((2 * half - pads) // line_h)
                fix = f"fit the cue on {max(room, 1)} line(s), or split it into two cues"
            else:
                pad = 2 * style.plate.pad_x * scale if style.plate is not None else 0.0
                chars = int((area.w - pad) // (style.size_px * scale * CHAR_WIDTH))
                fix = f"keep each line to {max(chars, 1)} characters, or split it into two cues"
            ctx.error(
                pointer("captions", "cues", k),
                "caption_safe_area",
                f"cue {k} ({len(lines)} lines, block {block.w:.0f}x{block.h:.0f} at y {block.y:.0f}) leaves the safe area of rendition {name}",
                fix,
            )
            break


def _emphasis(ctx: RuleContext, style: PackCaptions | None) -> None:
    captions = ctx.edl.captions
    assert captions is not None
    for k, cue in enumerate(captions.cues):
        text = " ".join(cue.text.replace("\\n", " ").split()).lower()
        words = sorted({w.strip(".,!?;:\"'") for w in text.split()} - {""})
        for j, phrase in enumerate(cue.emphasis):
            wanted = " ".join(phrase.split()).lower()
            if wanted in text:
                continue
            close = difflib.get_close_matches(wanted, words, n=1, cutoff=0.5)
            fix = (
                f'set it to "{close[0]}"'
                if close
                else "use a word or phrase that occurs in the cue's text"
            )
            ctx.error(
                pointer("captions", "cues", k, "emphasis", j),
                "caption_emphasis",
                f"emphasis {phrase!r} does not occur in cue {k} {short(cue.text)}",
                fix,
            )
        if style is not None and len(cue.emphasis) > style.emphasis.max_per_cue:
            most = style.emphasis.max_per_cue
            ctx.error(
                pointer("captions", "cues", k, "emphasis"),
                "caption_emphasis",
                f"cue {k} emphasizes {len(cue.emphasis)} phrases; the style allows {most}",
                "remove emphasis" if most == 0 else f"keep at most {most} phrase(s) in emphasis",
            )


def run(ctx: RuleContext) -> None:
    """Check the caption cues."""
    captions = ctx.edl.captions
    if captions is None or not captions.cues:
        return
    _order(ctx)
    style = style_for(ctx, pointer("captions", "style"), captions.style)
    _emphasis(ctx, style)
    if style is None or ctx.wrap_lines is None:
        return
    fitting: dict[int, list[str]] = {}
    for k, cue in enumerate(captions.cues):
        lines = ctx.wrap_lines(cue.text, style.max_chars_per_line, style.max_lines)
        path = pointer("captions", "cues", k, "text")
        ok = True
        if len(lines) > style.max_lines:
            ctx.error(
                path,
                "caption_lines",
                f"cue {k} needs {len(lines)} lines at {style.max_chars_per_line} characters; the style allows {style.max_lines}",
                _split_fix(ctx, cue.text, cue.from_, cue.to, style),
            )
            ok = False
        long = [line for line in lines if len(line) > style.max_chars_per_line]
        if long:
            ctx.error(
                path,
                "caption_chars",
                f"cue {k} has a {len(long[0])}-character line {short(long[0], 36)}; the style allows {style.max_chars_per_line}",
                f"break or shorten it to {style.max_chars_per_line} characters or fewer per line",
            )
            ok = False
        if ok:
            fitting[k] = lines
    if captions.burn_in:
        _safe_area(ctx, style, fitting)

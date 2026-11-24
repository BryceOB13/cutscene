"""Rules on overlays: where they sit on the canvas, and what a cutaway needs from its source.

Rules: ``overlay_on_canvas`` (a warning), and for cutaways ``source_kind``,
``span_inside_source`` and ``real_fps_low``.

An overlay is placed in master pixels. Each rendition shows the centered
window of the master canvas that has its shape (``edl.graphics_map``). An
overlay is reported when it is cut off by the master canvas or by a
rendition's window: partly outside it on an axis it does not cover from edge
to edge. A full-frame cutaway that covers a window is not cut off. An image
overlay's size comes from the image file when ``w`` or ``h`` is omitted; a
text overlay's height is its line count times the style's text size times
``LINE_HEIGHT``, plus the plate's padding.
"""

from __future__ import annotations

import math

from cutscene.core import _files
from cutscene.core.edl import (
    ClipOverlay,
    ImageOverlay,
    Rect,
    TextOverlay,
    graphics_map,
    snap_source_frame,
)
from cutscene.core.rules.base import LINE_HEIGHT, RuleContext, fmt_s
from cutscene.core.rules.captions import style_for
from cutscene.core.rules.sources import DEFAULT_MIN_REAL_FPS
from cutscene.errors import CutsceneError
from cutscene.schemas.base import pointer

__all__ = ["run"]

_EPS = 0.5


def _image_size(ctx: RuleContext, i: int) -> tuple[int, int] | None:
    real = ctx.resolved.get(pointer("overlays", i, "image"))
    if real is None:
        return None
    try:
        from PIL import Image

        with (
            # Already resolved by the asset rules (roots or the pack's folder); opened without
            # following a link at the name.
            _files.open_read(real, config=None) as handle,
            Image.open(handle) as img,
        ):
            return int(img.width), int(img.height)
    except (OSError, ValueError, CutsceneError):
        return None


def _rect(ctx: RuleContext, i: int) -> tuple[float, float, float, float | None] | None:
    edl = ctx.edl
    ov = edl.overlays[i]
    x, y = ov.x, ov.y
    if isinstance(ov, ImageOverlay):
        if ov.w is not None and ov.h is not None:
            return x, y, ov.w, ov.h
        size = _image_size(ctx, i)
        if size is None:
            return None
        iw, ih = size
        if ov.w is None and ov.h is None:
            return x, y, float(iw), float(ih)
        if ov.w is not None:
            return x, y, ov.w, ov.w * ih / iw
        assert ov.h is not None
        return x, y, ov.h * iw / ih, ov.h
    if isinstance(ov, ClipOverlay):
        w = ov.w if ov.w is not None else float(edl.timeline.width)
        if ov.h is not None:
            return x, y, w, ov.h
        if ov.crop is not None:
            return x, y, w, w * ov.crop[3] / ov.crop[2]
        facts = ctx.facts(ov.source)
        if facts is not None and facts.width and facts.height:
            return x, y, w, w * facts.height / facts.width
        return x, y, w, None
    assert isinstance(ov, TextOverlay)
    w = ov.w if ov.w is not None else float(edl.timeline.width) - x
    if ov.h is not None:
        return x, y, w, ov.h
    style = style_for(ctx, pointer("overlays", i, "style"), ov.style)
    if style is None or ctx.wrap_lines is None:
        return x, y, w, None
    lines = len(ctx.wrap_lines(ov.text, style.max_chars_per_line, style.max_lines))
    scale = ctx.canvas_scale
    h = lines * style.size_px * LINE_HEIGHT * scale
    if style.plate is not None:
        h += 2 * style.plate.pad_y * scale
    return x, y, w, h


def _axis(a0: float, a1: float, b0: float, b1: float) -> str | None:
    """None when the span sits inside the window or covers it; else "cut" or "outside"."""
    if a0 >= b0 - _EPS and a1 <= b1 + _EPS:
        return None
    if a0 <= b0 + _EPS and a1 >= b1 - _EPS:
        return None
    if a1 <= b0 + _EPS or a0 >= b1 - _EPS:
        return "outside"
    return "cut"


def _placement(ctx: RuleContext, i: int) -> None:
    found = _rect(ctx, i)
    if found is None:
        return
    x, y, w, h = found
    edl = ctx.edl
    windows: list[tuple[str, Rect]] = [
        ("the master canvas", Rect(0.0, 0.0, float(edl.timeline.width), float(edl.timeline.height)))
    ]
    for rend in edl.output_renditions():
        window = graphics_map(edl.timeline, rend).window
        known = any(
            all(abs(a - b) <= 0.5 for a, b in zip(window, seen, strict=True)) for _, seen in windows
        )
        if not known:
            windows.append((f"rendition {rend.id}", window))
    failing: list[tuple[str, Rect, str]] = []
    for name, win in windows:
        states = [_axis(x, x + w, win.x, win.x + win.w)]
        if h is not None:
            states.append(_axis(y, y + h, win.y, win.y + win.h))
        if "outside" in states:
            failing.append((name, win, "outside"))
        elif "cut" in states:
            failing.append((name, win, "cut"))
    if not failing:
        return
    ov = edl.overlays[i]
    label = ov.id or f"overlays/{i}"
    shown = f"[{x:g}, {y:g}, {w:g}, {h:.0f}]" if h is not None else f"x {x:g}, w {w:g}"
    gone = [name for name, _, state in failing if state == "outside"]
    cut = [name for name, _, state in failing if state == "cut"]
    parts = []
    if cut:
        parts.append("is cut off by " + ", ".join(cut))
    if gone:
        parts.append("is not visible in " + ", ".join(gone))
    bounds = [win for _, win, _ in failing] + [windows[0][1]]
    lo_x = max(win.x for win in bounds)
    hi_x = min(win.x + win.w for win in bounds)
    lo_y = max(win.y for win in bounds)
    hi_y = min(win.y + win.h for win in bounds)
    fixes = []
    if w <= hi_x - lo_x:
        nx = min(max(x, lo_x), hi_x - w)
        if abs(nx - x) > _EPS:
            fixes.append(f"x to {math.floor(nx) if nx > x else math.ceil(nx)}")
    else:
        fixes.append(f"w to {math.floor(hi_x - lo_x)}")
    if h is not None:
        if h <= hi_y - lo_y:
            ny = min(max(y, lo_y), hi_y - h)
            if abs(ny - y) > _EPS:
                fixes.append(f"y to {math.floor(ny) if ny > y else math.ceil(ny)}")
        else:
            fixes.append(f"h to {math.floor(hi_y - lo_y)}")
    fix = (
        "set " + " and ".join(fixes)
        if fixes
        else f"keep it inside x {lo_x:g} to {hi_x:g}, y {lo_y:g} to {hi_y:g}"
    )
    ctx.warn(
        pointer("overlays", i),
        "overlay_on_canvas",
        f"{ov.kind} overlay {label} at {shown} " + " and ".join(parts),
        fix,
    )


def _cutaway(ctx: RuleContext, i: int, ov: ClipOverlay) -> None:
    facts = ctx.facts(ov.source)
    if facts is None:
        return
    if facts.kind != "video":
        videos = sorted(
            s for s, f in ctx.media.items() if f.kind == "video" and s not in ctx.bad_sources
        )
        ctx.error(
            pointer("overlays", i, "source"),
            "source_kind",
            f"cutaway {ov.id or i} names {ov.source}, which is {'an image' if facts.kind == 'image' else 'an audio file'}",
            "set source to a video: " + (", ".join(videos[:8]) or "(none)")
            if facts.kind == "audio"
            else 'use an image overlay: set kind to "image" and image to its path, or set source to a video',
        )
        return
    if facts.fps is None or facts.frames is None:
        return
    least = ctx.spec.min_real_fps if ctx.spec is not None else DEFAULT_MIN_REAL_FPS
    real = float(facts.fps) * ov.speed
    if real < least - 1e-6:
        ctx.warn(
            pointer("overlays", i, "speed"),
            "real_fps_low",
            f"cutaway {ov.id or i} shows {real:.1f} real frames per second ({float(facts.fps):.3g} fps at {ov.speed:g}x); the floor is {least:g}",
            f"set speed to {math.ceil(least / float(facts.fps) * 1000) / 1000:g} or more",
        )
    times = ctx.overlay_times.get(i)
    if times is None:
        return
    on_screen = times[1] - times[0]
    used = on_screen * ov.speed
    end = float(facts.frames / facts.fps)
    if snap_source_frame(ov.in_ + used, facts.fps) <= facts.frames:
        return
    latest = end - used
    fix = (
        f"set in to {fmt_s(math.floor(latest * 1000) / 1000)} or earlier"
        if latest >= 0
        else f"show it for {fmt_s(math.floor(end / ov.speed * 1000) / 1000)} s or less, or raise speed"
    )
    ctx.error(
        pointer("overlays", i, "in"),
        "span_inside_source",
        f"cutaway {ov.id or i} plays {ov.source} from {fmt_s(ov.in_)} to {fmt_s(ov.in_ + used)} s; the source ends at {fmt_s(end)} s",
        fix,
    )


def run(ctx: RuleContext) -> None:
    """Check every overlay."""
    for i, ov in enumerate(ctx.edl.overlays):
        if isinstance(ov, ClipOverlay):
            _cutaway(ctx, i, ov)
        _placement(ctx, i)

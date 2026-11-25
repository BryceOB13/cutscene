"""Burned-in captions: one placed graphic per cue, on each rendition.

One cue list in ``edl.captions`` feeds both this module and the SRT and VTT
export (C1), so what is burned in and what is exported match by
construction.

Placement. Each cue is drawn by :func:`cutscene.core.text.render_text` in the
caption style (:func:`cutscene.core.text.resolve_style`) and placed with the
rendition's graphics map (:func:`cutscene.core.edl.graphics_map`): the
block's vertical center sits on the style's ``center_y`` and its horizontal
center on the middle of the pack's safe area, both measured on the pack's
canvas and scaled to the master with the canvas factor. The style's
``align`` moves the block: ``center`` as above, ``left`` puts the text's
left edge on the left edge of the safe area the rendition shows, ``right``
its right edge on the right edge, and the lines inside the block align the
same way. The block may be as wide as the safe area where the rendition
shows it. A block that would leave
the rendition is moved the shortest distance that keeps it inside, with a
warning; the validator's ``caption_safe_area`` rule normally catches that
first. A draft render is half size, and every position and size here scales
with it.

On screen: frames ``[start, end)`` from :func:`cue_frames`, which snaps the
cue's times to the output grid with ``edl.seconds_to_frame``.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from cutscene.core.edl import (
    Cue,
    Edl,
    GraphicsMap,
    Rect,
    Rendition,
    graphics_map,
    parse_fps,
    seconds_to_frame,
)
from cutscene.errors import InvalidInput
from cutscene.schemas.render import PlacedGraphic, PlannedRendition, RenderPlan

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "RenditionGeometry",
    "pixel",
    "caption_graphics",
    "cue_frames",
    "place_captions",
    "rendition_geometry",
]


def cue_frames(cue: Cue, fps: Fraction, total_frames: int) -> tuple[int, int]:
    """The output frames a cue is on, as ``[start, end)`` on the timeline's grid.

    Both times snap to the nearest frame (``edl.seconds_to_frame``, ties to
    even) and are clamped to ``0 .. total_frames``. A cue shorter than half a
    frame gives an empty range (``start == end``).
    """
    start = min(max(seconds_to_frame(cue.from_, fps), 0), total_frames)
    end = min(max(seconds_to_frame(cue.to, fps), 0), total_frames)
    return start, max(start, end)


@dataclass(frozen=True)
class RenditionGeometry:
    """How master pixels land on one planned output, draft scaling included."""

    rendition: Rendition
    """The edit list's rendition."""
    planned: PlannedRendition
    gmap: GraphicsMap
    sx: float
    """Output width over the rendition's width: 1.0 for a final, about 0.5 for a draft."""
    sy: float
    canvas_factor: float
    """Master pixels per pack canvas pixel."""
    canvas_width: float
    """The pack's canvas width (1080 when no pack is loaded)."""
    canvas_height: float

    @property
    def out_scale(self) -> float:
        """Output pixels per master pixel."""
        return self.gmap.scale * self.sx

    @property
    def width(self) -> int:
        return self.planned.width

    @property
    def height(self) -> int:
        return self.planned.height

    def point(self, x: float, y: float) -> tuple[float, float]:
        """A master point in output pixels."""
        px, py = self.gmap.point(x, y)
        return px * self.sx, py * self.sy

    def rect(self, x: float, y: float, w: float, h: float) -> Rect:
        """A master rectangle in output pixels."""
        r = self.gmap.rect(x, y, w, h)
        return Rect(r.x * self.sx, r.y * self.sy, r.w * self.sx, r.h * self.sy)


def rendition_geometry(
    edl: Edl, plan: RenderPlan, rendition: PlannedRendition, pack: PackBundle | None
) -> RenditionGeometry:
    """The geometry of one planned rendition: its graphics map, draft scale and the pack's canvas factor."""
    from cutscene.core.text import DEFAULT_CANVAS_WIDTH, canvas_factor

    try:
        source = edl.rendition(rendition.id)
    except KeyError:
        known = ", ".join(r.id for r in edl.output_renditions())
        raise InvalidInput(
            f"rendition {rendition.id!r} is in the plan but not in the edit list",
            fix=f"plan one of the edit's renditions: {known}",
        ) from None
    gmap = graphics_map(edl.timeline, source)
    if pack is not None:
        canvas_w = float(pack.pack.canvas.width)
        canvas_h = float(pack.pack.canvas.height)
    else:
        canvas_w = float(DEFAULT_CANVAS_WIDTH)
        canvas_h = canvas_w * 16.0 / 9.0
    return RenditionGeometry(
        rendition=source,
        planned=rendition,
        gmap=gmap,
        sx=rendition.width / float(source.width),
        sy=rendition.height / float(source.height),
        canvas_factor=canvas_factor(edl.timeline.width, pack),
        canvas_width=canvas_w,
        canvas_height=canvas_h,
    )


def pixel(value: float) -> int:
    """The whole pixel nearest a position; halves go up, so a shift of the window shifts every edge alike."""
    return math.floor(value + 0.5)


def _clamp(value: int, size: int, room: int) -> int:
    if size >= room:
        return (room - size) // 2
    return min(max(value, 0), room - size)


def place_captions(
    edl: Edl,
    plan: RenderPlan,
    rendition: PlannedRendition,
    *,
    config: Config,
    pack: PackBundle | None,
    work_dir: Path,
) -> tuple[list[PlacedGraphic], list[str]]:
    """:func:`caption_graphics` plus the warnings placing them raised."""
    from cutscene.core.text import (
        chrome_session,
        missing_glyphs_warning,
        render_text,
        resolve_style,
    )

    captions = edl.captions
    if captions is None or not captions.burn_in or not captions.cues:
        return [], []
    style = resolve_style(captions.style, pack)
    geo = rendition_geometry(edl, plan, rendition, pack)
    fps = parse_fps(plan.fps)
    factor = geo.canvas_factor
    safe = pack.pack.brand.safe_area if pack is not None else None
    left_c = safe.left if safe is not None else 0.0
    right_c = safe.right if safe is not None and safe.right is not None else geo.canvas_width
    window = geo.gmap.window
    room_left = max(left_c * factor, window.x)
    room_right = min(right_c * factor, window.x + window.w)
    if room_right <= room_left:
        room_left, room_right = window.x, window.x + window.w
    center_x, _ = geo.point((room_left + room_right) / 2.0, 0.0)
    left_x, _ = geo.point(room_left, 0.0)
    right_x, _ = geo.point(room_right, 0.0)
    _, center_y = geo.point(0.0, style.center_y * factor)
    box_width = max(1, round((room_right - room_left) * geo.out_scale))
    text_scale = factor * geo.out_scale

    work_dir = config.make_dirs(work_dir)
    graphics: list[PlacedGraphic] = []
    warnings: list[str] = []
    session = chrome_session(config) if style.template else contextlib.nullcontext()
    with session:
        for index, cue in enumerate(captions.cues):
            ref = f"/captions/cues/{index}"
            start, end = cue_frames(cue, fps, plan.total_frames)
            if end <= start:
                warnings.append(
                    f"caption {index} ({cue.from_:.3f} to {cue.to:.3f} s) covers no output frame and is not drawn"
                )
                continue
            out = work_dir / f"{rendition.id}_caption_{index:03d}.png"
            drawn = render_text(
                cue.text,
                style,
                pack=pack,
                config=config,
                scale=text_scale,
                box_width=box_width,
                align=style.align,
                emphasis=cue.emphasis,
                out=out,
            )
            if drawn.shrunk:
                warnings.append(
                    f"caption {index} was drawn at {drawn.font_px:.1f} px to fit {box_width} px on rendition {rendition.id}"
                )
            if drawn.missing_glyphs:
                warnings.append(missing_glyphs_warning(f"caption {index}", drawn.missing_glyphs))
            if style.align == "left":
                x = pixel(left_x - drawn.inset_x)
            elif style.align == "right":
                x = pixel(right_x - (drawn.width - drawn.inset_x))
            else:
                x = pixel(center_x - drawn.width / 2.0)
            y = pixel(center_y - drawn.height / 2.0)
            cx = _clamp(x, drawn.width, geo.width)
            cy = _clamp(y, drawn.height, geo.height)
            if (cx, cy) != (x, y):
                warnings.append(
                    f"caption {index} moved from ({x}, {y}) to ({cx}, {cy}) to stay inside rendition {rendition.id}"
                )
            graphics.append(
                PlacedGraphic(
                    ref=ref,
                    role="caption",
                    png=str(out),
                    sha256=drawn.sha256,
                    x=cx,
                    y=cy,
                    w=drawn.width,
                    h=drawn.height,
                    start_frame=start,
                    end_frame=end,
                    text=drawn.text,
                    lines=list(drawn.lines),
                )
            )
    return graphics, warnings


def caption_graphics(
    edl: Edl,
    plan: RenderPlan,
    rendition: PlannedRendition,
    *,
    config: Config,
    pack: PackBundle | None,
    work_dir: Path,
) -> list[PlacedGraphic]:
    """Each caption cue as one placed graphic (role ``caption``) on one rendition, in cue order.

    PNGs are written into ``work_dir`` as ``<rendition>_caption_<NNN>.png``.
    ``captions.burn_in: false``, no captions, or no cues give an empty list.
    A cue that covers no output frame is left out.
    """
    graphics, _ = place_captions(edl, plan, rendition, config=config, pack=pack, work_dir=work_dir)
    return graphics

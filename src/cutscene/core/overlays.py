"""Everything drawn over the storyline on one rendition: images, text, cutaways and captions.

:func:`build_layers` is the renderer's (M5) one call per rendition. It
resolves each overlay's ``from`` and ``to`` with ``edl.resolve_time`` (beats
from ``plan.beats_s``, cue starts from the captions), snaps them to output
frames, and returns:

- image and text overlays as :class:`PlacedGraphic` (roles ``overlay`` and
  ``text``), in the order the edit lists them;
- cutaways (clip overlays) as :class:`PlacedCutaway`, with the source crop
  reshaped to the placed shape;
- the captions from :func:`cutscene.core.captions.caption_graphics`, last, so
  they are drawn on top.

Geometry. Overlay positions are master pixels. The rendition's graphics map
(``edl.graphics_map``) takes them to the rendition, and a draft render scales
them by its size. Edges are rounded to whole output pixels, so an overlay's
width is the distance between its rounded edges. An image overlay keeps its
shape when only ``w`` (or only ``h``) is given, and uses its own size in
master pixels when neither is. A text overlay's box is ``x`` to ``x + w``
(``w`` omitted: to the master's right edge); ``align`` places the text in it,
and ``h``, when given, centers the text vertically in ``y`` to ``y + h``. A
cutaway is ``w`` wide (omitted: the master's width) and as tall as its
content's shape gives (the crop's, else the source's); its width and height
are even, and its crop is the given crop, or the largest centered rectangle
of the placed shape, reshaped to that shape about its center by the
``keep_crop_center`` rule and snapped with ``edl.snap_crop``.

Fades are whole frames (``fade_in`` and ``fade_out`` snapped to the grid);
when the two together are longer than the overlay they shrink in proportion.

Error codes: ``invalid_input`` (an anchor that does not resolve, with the
overlay's pointer in ``details["path"]``), ``not_found`` (a cutaway's source
has no media facts or no video).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from cutscene.core import _files
from cutscene.core.captions import RenditionGeometry, pixel, place_captions, rendition_geometry
from cutscene.core.edl import (
    AnchorError,
    ClipOverlay,
    Edl,
    ImageOverlay,
    Rect,
    TextOverlay,
    default_crop,
    even_round,
    layout,
    parse_fps,
    reframe_crop,
    resolve_time,
    seconds_to_frame,
    snap_crop,
)
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.render import OverlayLayers, PlacedCutaway, PlacedGraphic, PlannedRendition

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle
    from cutscene.schemas.render import RenderPlan

__all__ = ["build_layers"]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _edges(start: float, length: float) -> tuple[int, int]:
    """Round both edges of a span to whole pixels; the size is at least 1."""
    a = pixel(start)
    b = pixel(start + length)
    return a, max(b - a, 1)


def _fade_frames(fade_in: float, fade_out: float, fps: Fraction, length: int) -> tuple[int, int]:
    fi = seconds_to_frame(fade_in, fps) if fade_in > 0 else 0
    fo = seconds_to_frame(fade_out, fps) if fade_out > 0 else 0
    if fi + fo > length and fi + fo > 0:
        fi_new = math.floor(length * fi / (fi + fo))
        fo = length - fi_new if fo else 0
        fi = fi_new
    return fi, fo


def _outside(x: int, y: int, w: int, h: int, geo: RenditionGeometry) -> bool:
    return x + w <= 0 or y + h <= 0 or x >= geo.width or y >= geo.height


def build_layers(
    edl: Edl,
    plan: RenderPlan,
    rendition: PlannedRendition,
    *,
    config: Config,
    pack: PackBundle | None,
    media: Mapping[str, MediaInfo],
    work_dir: Path,
) -> OverlayLayers:
    """Every overlay and caption of one rendition, resolved to frames and output pixels.

    ``media`` holds the probe facts of every source by id (M1's
    ``media_for_edl``); cutaways need their sources' display sizes.
    ``work_dir`` receives the PNGs, named ``<rendition>_overlay_<NN>.png``,
    ``<rendition>_text_<NN>.png`` and ``<rendition>_caption_<NNN>.png``. An
    overlay that snaps to no frames is left out with a warning, and one that
    lies wholly outside the rendition is kept with a warning.
    """
    from cutscene.core.text import missing_glyphs_warning, render_text, resolve_style

    geo = rendition_geometry(edl, plan, rendition, pack)
    fps = parse_fps(plan.fps)
    lay = layout(edl)
    total = plan.total_frames
    beats = list(plan.beats_s) if plan.beats_s else None
    cue_starts = [cue.from_ for cue in edl.captions.cues] if edl.captions else None
    work_dir = config.make_dirs(work_dir)

    graphics: list[PlacedGraphic] = []
    cutaways: list[PlacedCutaway] = []
    warnings: list[str] = []
    rid = rendition.id

    for index, overlay in enumerate(edl.overlays):
        ref = f"/overlays/{index}"
        times: list[float] = []
        for field, value in (("from", overlay.from_), ("to", overlay.to)):
            try:
                times.append(resolve_time(value, lay, beats=beats, cue_starts=cue_starts))
            except AnchorError as exc:
                raise InvalidInput(
                    f"{ref}/{field}: {exc.message}",
                    fix=exc.fix,
                    details={"path": f"{ref}/{field}"},
                ) from None
        start = min(max(seconds_to_frame(times[0], fps), 0), total)
        end = min(max(seconds_to_frame(times[1], fps), 0), total)
        if end <= start:
            warnings.append(
                f"overlay {ref} runs from {times[0]:.3f} to {times[1]:.3f} s and covers no output frame; it is not drawn"
            )
            continue
        fade_in, fade_out = _fade_frames(overlay.fade_in, overlay.fade_out, fps, end - start)

        if isinstance(overlay, ImageOverlay):
            placed = _place_image(
                overlay, ref, index, geo, config=config, pack=pack, work_dir=work_dir
            )
            graphic = placed.model_copy(
                update={
                    "start_frame": start,
                    "end_frame": end,
                    "opacity": overlay.opacity,
                    "fade_in_frames": fade_in,
                    "fade_out_frames": fade_out,
                }
            )
            graphics.append(graphic)
            if _outside(graphic.x, graphic.y, graphic.w, graphic.h, geo):
                warnings.append(f"overlay {ref} lies outside rendition {rid}")
        elif isinstance(overlay, TextOverlay):
            style = resolve_style(overlay.style, pack)
            box_w_master = overlay.w if overlay.w is not None else edl.timeline.width - overlay.x
            box_w_master = max(box_w_master, 1.0)
            box = geo.rect(overlay.x, overlay.y, box_w_master, overlay.h or 1.0)
            out = work_dir / f"{rid}_text_{index:02d}.png"
            drawn = render_text(
                overlay.text,
                style,
                pack=pack,
                config=config,
                scale=geo.canvas_factor * geo.out_scale,
                box_width=max(1, round(box.w)),
                align=overlay.align,
                out=out,
            )
            if drawn.shrunk:
                warnings.append(
                    f"text {ref} was drawn at {drawn.font_px:.1f} px to fit its box on rendition {rid}"
                )
            if drawn.missing_glyphs:
                warnings.append(missing_glyphs_warning(f"text {ref}", drawn.missing_glyphs))
            if overlay.align == "left":
                x = box.x - drawn.inset_x
            elif overlay.align == "right":
                x = box.x + box.w - (drawn.width - drawn.inset_x)
            else:
                x = box.x + box.w / 2.0 - drawn.width / 2.0
            if overlay.h is not None:
                y = box.y + box.h / 2.0 - drawn.height / 2.0
            else:
                y = box.y - drawn.inset_y
            graphic = PlacedGraphic(
                ref=ref,
                role="text",
                png=str(out),
                sha256=drawn.sha256,
                x=pixel(x),
                y=pixel(y),
                w=drawn.width,
                h=drawn.height,
                start_frame=start,
                end_frame=end,
                opacity=overlay.opacity,
                fade_in_frames=fade_in,
                fade_out_frames=fade_out,
                text=drawn.text,
                lines=list(drawn.lines),
            )
            graphics.append(graphic)
            if _outside(graphic.x, graphic.y, graphic.w, graphic.h, geo):
                warnings.append(f"text {ref} lies outside rendition {rid}")
        elif isinstance(overlay, ClipOverlay):
            cutaway = _place_cutaway(overlay, ref, geo, edl=edl, media=media)
            cutaway = cutaway.model_copy(
                update={
                    "start_frame": start,
                    "end_frame": end,
                    "fade_in_frames": fade_in,
                    "fade_out_frames": fade_out,
                }
            )
            cutaways.append(cutaway)
            if _outside(cutaway.x, cutaway.y, cutaway.w, cutaway.h, geo):
                warnings.append(f"cutaway {ref} lies outside rendition {rid}")

    captions, caption_warnings = place_captions(
        edl, plan, rendition, config=config, pack=pack, work_dir=work_dir
    )
    graphics.extend(captions)
    warnings.extend(caption_warnings)
    return OverlayLayers(rendition=rid, graphics=graphics, cutaways=cutaways, warnings=warnings)


def _place_image(
    overlay: ImageOverlay,
    ref: str,
    index: int,
    geo: RenditionGeometry,
    *,
    config: Config,
    pack: PackBundle | None,
    work_dir: Path,
) -> PlacedGraphic:
    from PIL import Image, ImageOps

    from cutscene.schemas.pack import resolve_asset

    path = resolve_asset(overlay.image, config, pack)
    try:
        # resolve_asset has tested the path against the roots or the pack's folder.
        with _files.open_image(path, config=None) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
    except OSError as exc:
        raise InvalidInput(
            f"{ref}/image: {config.display_path(path)} is not an image Pillow can read: {exc}",
            fix="use a PNG (with alpha for anything that is not a rectangle) or a JPEG",
            details={"path": f"{ref}/image"},
        ) from None
    iw, ih = image.size
    if overlay.w is not None and overlay.h is not None:
        w_m, h_m = overlay.w, overlay.h
    elif overlay.w is not None:
        w_m, h_m = overlay.w, overlay.w * ih / iw
    elif overlay.h is not None:
        w_m, h_m = overlay.h * iw / ih, overlay.h
    else:
        w_m, h_m = float(iw), float(ih)
    rect = geo.rect(overlay.x, overlay.y, w_m, h_m)
    x, w = _edges(rect.x, rect.w)
    y, h = _edges(rect.y, rect.h)
    if (w, h) != (iw, ih):
        image = image.resize((w, h), Image.Resampling.LANCZOS)
    out = work_dir / f"{geo.planned.id}_overlay_{index:02d}.png"
    data = _files.image_bytes(image, "PNG", optimize=False)
    config.write_bytes(out, data)
    return PlacedGraphic(
        ref=ref,
        role="overlay",
        png=str(out),
        sha256=_sha256(data),
        x=x,
        y=y,
        w=w,
        h=h,
        start_frame=0,
        end_frame=0,
    )


def _place_cutaway(
    overlay: ClipOverlay,
    ref: str,
    geo: RenditionGeometry,
    *,
    edl: Edl,
    media: Mapping[str, MediaInfo],
) -> PlacedCutaway:
    info = media.get(overlay.source)
    if info is None or info.video is None:
        raise NotFound(
            f"{ref}/source: source {overlay.source!r} has no video facts; probe it first",
            details={"path": f"{ref}/source", "source": overlay.source},
        )
    sw, sh = info.video.width, info.video.height
    if overlay.crop is not None:
        content = Rect(*(float(v) for v in overlay.crop))
    else:
        content = Rect(0.0, 0.0, float(sw), float(sh))
    content_aspect = content.w / content.h
    w_m = overlay.w if overlay.w is not None else float(edl.timeline.width)
    h_m = overlay.h if overlay.h is not None else w_m / content_aspect
    rect = geo.rect(overlay.x, overlay.y, w_m, h_m)
    x = pixel(rect.x)
    y = pixel(rect.y)
    w = max(even_round(rect.w), 2)
    h = max(even_round(rect.h), 2)
    placed_aspect = w / h
    if overlay.crop is not None:
        source_rect = content
    else:
        source_rect = default_crop(sw, sh, placed_aspect)
    if abs(source_rect.w / source_rect.h - placed_aspect) > 0.5 / min(w, h):
        source_rect = reframe_crop(source_rect, sw, sh, placed_aspect)
    crop = snap_crop(source_rect, sw, sh)
    return PlacedCutaway(
        ref=ref,
        source_id=overlay.source,
        in_s=overlay.in_,
        speed=overlay.speed,
        crop=crop,
        look=overlay.look,
        x=x,
        y=y,
        w=w,
        h=h,
        start_frame=0,
        end_frame=0,
        opacity=overlay.opacity,
        audio=overlay.audio,
        gain_db=overlay.gain_db,
    )

"""Rules on crops: inside the source's display frame, and at the shape they must have.

Rules: ``crop_inside_source`` and ``crop_aspect``. A segment's crop must have
the master's shape; a rendition's crop override must have the rendition's
shape; a cutaway's crop must have the overlay's shape when the overlay gives
both ``w`` and ``h``. Within 1 px means the width or the height is within one
pixel of what the other implies, which every even crop near the shape meets.
Every crop a fix suggests is computed by ``base.fit_crop`` and snapped with
``edl.snap_crop``, so it is the crop the renderer would apply.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from cutscene.core.edl import CardSegment, ClipOverlay, ClipSegment, Rect, StillSegment
from cutscene.core.rules.base import RuleContext, SourceFacts, aspect_ok, fit_crop, fmt_crop
from cutscene.schemas.base import pointer

__all__ = ["run"]


def _overflow(rect: Rect, width: int, height: int) -> str:
    parts = []
    if rect.x + rect.w > width:
        parts.append(f"{int(rect.x + rect.w - width)} px past the right edge")
    if rect.y + rect.h > height:
        parts.append(f"{int(rect.y + rect.h - height)} px past the bottom")
    return " and ".join(parts)


def _check(
    ctx: RuleContext,
    path: str,
    crop: Sequence[Any],
    facts: SourceFacts | None,
    aspect: Fraction | None,
    shape_name: str,
) -> None:
    rect = Rect(*(float(v) for v in crop))
    width = facts.width if facts is not None else None
    height = facts.height if facts is not None else None
    inside = (
        width is None or height is None or (rect.x + rect.w <= width and rect.y + rect.h <= height)
    )
    shaped = aspect is None or aspect_ok(rect.w, rect.h, float(aspect))
    if inside and shaped:
        return
    fixed = fmt_crop(fit_crop(rect, width, height, float(aspect) if aspect is not None else None))
    shown = fmt_crop(crop)
    if not inside:
        assert width is not None and height is not None
        ctx.error(
            path,
            "crop_inside_source",
            f"crop {shown} runs {_overflow(rect, width, height)} of the {width}x{height} source",
            f"set crop to {fixed}",
        )
    if not shaped:
        assert aspect is not None
        ctx.error(
            path,
            "crop_aspect",
            f"crop {shown} is {rect.w / rect.h:.4f} wide per unit of height; {shape_name} is {float(aspect):.4f}",
            f"set crop to {fixed}",
        )


def _crop_values(base: str, crop: Any) -> list[tuple[str, Sequence[Any]]]:
    if crop is None:
        return []
    if isinstance(crop, list):
        return [(f"{base}/{k}/1", key[1]) for k, key in enumerate(crop)]
    return [(base, crop)]


def run(ctx: RuleContext) -> None:
    """Check every crop the edit writes."""
    edl = ctx.edl
    master = Fraction(edl.timeline.width, edl.timeline.height)
    master_name = f"the {edl.timeline.width}x{edl.timeline.height} master"
    for i, seg in enumerate(edl.video):
        if not isinstance(seg, (ClipSegment, StillSegment)) or i in ctx.broken_segments:
            continue
        facts = ctx.picture(seg)
        for path, crop in _crop_values(pointer("video", i, "crop"), seg.crop):
            _check(ctx, path, crop, facts, master, master_name)
    segments = {seg.id: (i, seg) for i, seg in enumerate(edl.video)}
    for r, rend in enumerate(edl.renditions):
        shape = Fraction(rend.width, rend.height)
        for seg_id, crop in rend.crops.items():
            found = segments.get(seg_id)
            if (
                found is None
                or isinstance(found[1], CardSegment)
                or found[0] in ctx.broken_segments
            ):
                continue
            target = found[1]
            assert isinstance(target, (ClipSegment, StillSegment))
            facts = ctx.picture(target)
            base = pointer("renditions", r, "crops", seg_id)
            for path, value in _crop_values(base, crop):
                _check(
                    ctx,
                    path,
                    value,
                    facts,
                    shape,
                    f"rendition {rend.id} ({rend.width}x{rend.height})",
                )
    for i, ov in enumerate(edl.overlays):
        if not isinstance(ov, ClipOverlay) or ov.crop is None:
            continue
        facts = ctx.facts(ov.source)
        if facts is not None and facts.kind != "video":
            facts = None
        aspect = (
            Fraction(ov.w).limit_denominator(10000) / Fraction(ov.h).limit_denominator(10000)
            if ov.w is not None and ov.h is not None
            else None
        )
        _check(ctx, pointer("overlays", i, "crop"), ov.crop, facts, aspect, "the overlay's w by h")

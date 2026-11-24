"""Rules on transitions: what they lead into, their length, and the source they need.

Rules: ``transition_target``, ``transition_too_long`` and
``transition_needs_source``. A dissolve or a spin is centered on its cut
(``edl.transition_frames``): the outgoing clip plays past its out point and
the incoming clip starts before its in point. Each side is held to the larger
half, so the check passes only when the renderer has the source it needs
whichever side gets the odd frame. A dip needs no extra source.
"""

from __future__ import annotations

import math

from cutscene.core.edl import (
    ClipSegment,
    CutTransition,
    DipTransition,
    DissolveTransition,
    SpinTransition,
    snap_source_frame,
    speed_keys,
    speed_scale,
    transition_frames,
)
from cutscene.core.rules.base import RuleContext, fmt_s
from cutscene.core.rules.refs import one_of
from cutscene.schemas.base import pointer

__all__ = ["run"]

Transition = CutTransition | DissolveTransition | DipTransition | SpinTransition


def _floor(value: float, places: int = 3) -> float:
    scale = 10.0**places
    return math.floor(value * scale + 1e-9) / scale


def _target(ctx: RuleContext, i: int, tr: Transition, seen: dict[str, int]) -> int | None:
    """``transition_target``. Returns the storyline index the transition leads into, or ``None`` for end or an error."""
    edl = ctx.edl
    path = pointer("transitions", i, "into")
    ids = [seg.id for seg in edl.video]
    if tr.into in seen:
        ctx.error(
            path,
            "transition_target",
            f"transitions/{seen[tr.into]} already leads into {tr.into}; the renderer would use only the last",
            f"remove transitions/{seen[tr.into]} or transitions/{i}",
        )
        return None
    seen[tr.into] = i
    if tr.into == "end":
        if not isinstance(tr, DipTransition):
            ctx.error(
                path,
                "transition_target",
                f'a {tr.kind} cannot lead into "end"; only a dip fades out at the end',
                'set kind to "dip", or set into to a segment id',
            )
        return None
    if tr.into not in ids:
        ctx.error(
            path,
            "transition_target",
            f"into names segment {tr.into!r}, which does not exist",
            f"set into to one of: {one_of(ids[1:] or ids)}",
        )
        return None
    index = ids.index(tr.into)
    if index == 0 and isinstance(tr, (DissolveTransition, SpinTransition)):
        fix = (
            f'set into to "{ids[1]}", or use kind "dip" for a fade in'
            if len(ids) > 1
            else 'use kind "dip" for a fade in'
        )
        ctx.error(
            path,
            "transition_target",
            f"a {tr.kind} into the first segment has nothing to come from",
            fix,
        )
        return None
    return index


def _too_long(
    ctx: RuleContext,
    i: int,
    tr: DissolveTransition | DipTransition | SpinTransition,
    index: int | None,
) -> None:
    lay = ctx.lay
    if tr.into == "end":
        touched = [len(lay.spans) - 1] if lay.spans else []
    elif index is None:
        return
    elif index == 0:
        touched = [0]
    else:
        touched = [index - 1, index]
    touched = [k for k in touched if k not in ctx.broken_segments and lay.spans[k].frames > 0]
    if not touched:
        return
    shortest = min(touched, key=lambda k: lay.spans[k].frames)
    span = lay.spans[shortest]
    length = span.end_s - span.start_s
    if tr.duration <= length + 1e-9:
        return
    ctx.error(
        pointer("transitions", i, "duration"),
        "transition_too_long",
        f"the {tr.kind} lasts {fmt_s(tr.duration)} s and segment {span.id} lasts {fmt_s(length)} s",
        f"set duration to {fmt_s(_floor(length, 2))} or less",
    )


def _edge_speed(seg: ClipSegment, at_end: bool) -> float:
    keys = speed_keys(seg.speed)
    return (keys[-1][1] if at_end else keys[0][1]) * speed_scale(seg)


def _needs_source(
    ctx: RuleContext, i: int, tr: DissolveTransition | SpinTransition, index: int
) -> None:
    edl = ctx.edl
    fps = ctx.lay.fps
    before, after = transition_frames(tr.duration, fps)
    side_frames = max(before, after)
    side_s = float(side_frames / fps)
    for k, at_end in ((index - 1, True), (index, False)):
        seg = edl.video[k]
        if not isinstance(seg, ClipSegment) or k in ctx.broken_segments:
            continue
        facts = ctx.facts(seg.source)
        if facts is None or facts.kind != "video" or facts.fps is None or facts.frames is None:
            continue
        speed = _edge_speed(seg, at_end)
        need_s = side_s * speed
        need = math.ceil(need_s * float(facts.fps) - 1e-6)
        if at_end:
            available = facts.frames - snap_source_frame(seg.out, facts.fps)
        else:
            available = snap_source_frame(seg.in_, facts.fps)
        if need <= available:
            continue
        available_s = max(available, 0) / float(facts.fps)
        short_by = need_s - available_s
        longest = 2.0 * math.floor(available_s / speed * float(fps) + 1e-9) / float(fps)
        if at_end:
            where = f"past out {fmt_s(seg.out)} of {seg.id}"
            move = f"set out of {seg.id} to {fmt_s(_floor(seg.out - short_by))} or earlier"
        else:
            where = f"before in {fmt_s(seg.in_)} of {seg.id}"
            move = f"set in of {seg.id} to {fmt_s(math.ceil((seg.in_ + short_by) * 1000 - 1e-9) / 1000)} or later"
        fix = (
            f"set duration to {fmt_s(_floor(longest, 2))} or less, or {move}"
            if longest >= 2.0 / float(fps)
            else f'{move}, or use kind "dip", which needs no extra source'
        )
        ctx.error(
            pointer("transitions", i),
            "transition_needs_source",
            f"the {tr.kind} needs {fmt_s(need_s)} s of {seg.source} {where}; there is {fmt_s(available_s)} s",
            fix,
        )


def run(ctx: RuleContext) -> None:
    """Check every transition."""
    seen: dict[str, int] = {}
    for i, tr in enumerate(ctx.edl.transitions):
        before = len(ctx.issues)
        index = _target(ctx, i, tr, seen)
        if isinstance(tr, CutTransition) or len(ctx.issues) > before:
            continue
        _too_long(ctx, i, tr, index)
        if isinstance(tr, (DissolveTransition, SpinTransition)) and index is not None and index > 0:
            _needs_source(ctx, i, tr, index)

"""Rules on storyline segments against their sources.

Rules: ``source_kind``, ``sha256_matches``, ``in_before_out``,
``span_inside_source``, ``keyframes_ordered``, ``segment_zero_frames``,
``voice_needs_unit_speed`` and ``real_fps_low``. In and out points are
compared on the source's own frame grid with ``edl.snap_source_frame``, the
way the renderer selects frames.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from cutscene.core.edl import (
    ClipSegment,
    StillSegment,
    slowest_speed,
    snap_source_frame,
)
from cutscene.core.rules.base import RuleContext, fmt_s
from cutscene.core.rules.refs import one_of
from cutscene.schemas.base import pointer

__all__ = ["DEFAULT_MIN_REAL_FPS", "check_keyframes", "run"]

DEFAULT_MIN_REAL_FPS = 23.976
"""The real frame rate under which a segment draws ``real_fps_low`` when no spec is given (``Spec.min_real_fps``)."""

_KIND_WORDS = {"video": "a video", "image": "an image", "audio": "an audio file"}


def _ceil(value: float, places: int = 3) -> float:
    scale = 10.0**places
    return math.ceil(value * scale - 1e-9) / scale


def _floor(value: float, places: int = 3) -> float:
    scale = 10.0**places
    return math.floor(value * scale + 1e-9) / scale


def check_keyframes(ctx: RuleContext, base: str, keys: Sequence[Any], what: str) -> None:
    """``keyframes_ordered``: positions of ``[position, value]`` keyframes never go backwards."""
    previous: float | None = None
    for k, key in enumerate(keys):
        position = float(key[0])
        if previous is not None and position < previous - 1e-12:
            ctx.error(
                f"{base}/{k}/0",
                "keyframes_ordered",
                f"{what} keyframe {k} is at position {position:g}, before keyframe {k - 1} at {previous:g}",
                f"set its position to {previous:g} or more, or list the keyframes in order of position",
            )
            continue
        previous = position


def _source_kind(ctx: RuleContext, i: int, seg: ClipSegment | StillSegment) -> bool:
    facts = ctx.facts(seg.source)
    if facts is None:
        return True
    wanted = "video" if isinstance(seg, ClipSegment) else "image"
    if facts.kind == wanted:
        return True
    fitting = sorted(
        sid
        for sid, other in ctx.media.items()
        if other.kind == wanted and sid not in ctx.bad_sources
    )
    if isinstance(seg, ClipSegment):
        if facts.kind == "image":
            fix = 'make it a still: set kind to "still", drop in, out and speed, and add a duration'
        else:
            fix = f"set source to a video: {one_of(fitting)}"
    else:
        fix = (
            'make it a clip: set kind to "clip" with in and out, or set source to an image: '
            + one_of(fitting)
        )
    ctx.error(
        pointer("video", i, "source"),
        "source_kind",
        f"{seg.kind} {seg.id} names {seg.source}, which is {_KIND_WORDS[facts.kind]}",
        fix,
    )
    return False


def _clip_span(ctx: RuleContext, i: int, seg: ClipSegment) -> bool:
    """``in_before_out`` and ``span_inside_source``. False when the span is unusable."""
    if seg.in_ >= seg.out:
        if seg.in_ > seg.out:
            fix = f"swap them: in {fmt_s(seg.out)}, out {fmt_s(seg.in_)}"
        else:
            facts = ctx.facts(seg.source)
            end = facts.end_s if facts is not None else None
            target = seg.in_ + 1.0 if end is None else min(seg.in_ + 1.0, end)
            fix = f"set out to {fmt_s(target)}"
        ctx.error(
            pointer("video", i, "out"),
            "in_before_out",
            f"clip {seg.id} has in {fmt_s(seg.in_)} and out {fmt_s(seg.out)}; in must come first",
            fix,
        )
        return False
    facts = ctx.facts(seg.source)
    if facts is None or facts.kind != "video" or facts.fps is None or facts.frames is None:
        return True
    fps, frames = facts.fps, facts.frames
    end = float(frames / fps)
    ok = True
    if snap_source_frame(seg.in_, fps) >= frames:
        ctx.error(
            pointer("video", i, "in"),
            "span_inside_source",
            f"in {fmt_s(seg.in_)} is past the end of {seg.source} ({fmt_s(end)} s, {frames} frames)",
            f"set in to less than {fmt_s(_floor(end - float(1 / fps)))}",
        )
        ok = False
    if snap_source_frame(seg.out, fps) > frames:
        ctx.error(
            pointer("video", i, "out"),
            "span_inside_source",
            f"out {fmt_s(seg.out)} is past the end of {seg.source} ({fmt_s(end)} s, {frames} frames)",
            f"set out to {fmt_s(_floor(end))}",
        )
        ok = False
    return ok


def _zero_frames(ctx: RuleContext, i: int) -> None:
    span = ctx.lay.spans[i]
    if span.frames > 0:
        return
    seg = ctx.edl.video[i]
    frame_s = float(1 / ctx.lay.fps)
    if (
        isinstance(seg, ClipSegment)
        and seg.duration is None
        and isinstance(seg.speed, (int, float))
    ):
        path = pointer("video", i, "out")
        fix = f"set out to {fmt_s(_ceil(seg.in_ + frame_s * float(seg.speed)))} or later"
    else:
        path = pointer("video", i, "duration")
        fix = f"set duration to {fmt_s(_ceil(frame_s, 4), 4)} or more"
    ctx.error(
        path,
        "segment_zero_frames",
        f"{seg.kind} {seg.id} lasts {fmt_s(span.natural_s, 4)} s, which snaps to 0 frames at {ctx.edl.timeline.fps} fps",
        fix,
    )


def _unit_speed(seg: ClipSegment) -> bool:
    return (
        isinstance(seg.speed, (int, float))
        and seg.speed == 1.0
        and (seg.duration is None or abs(seg.duration - (seg.out - seg.in_)) < 1e-9)
    )


def _voice(ctx: RuleContext, i: int, seg: ClipSegment) -> None:
    if seg.audio != "voice" or _unit_speed(seg):
        return
    rate = slowest_speed(seg)
    ctx.error(
        pointer("video", i, "audio"),
        "voice_needs_unit_speed",
        f"clip {seg.id} sends its sound to the voice bus while it plays at {rate:.3g}x",
        'set audio to "ambience" or "none", or play it at speed 1 with no duration',
    )


def _real_fps(ctx: RuleContext, i: int, seg: ClipSegment) -> None:
    facts = ctx.facts(seg.source)
    if facts is None or facts.kind != "video" or facts.fps is None:
        return
    least = ctx.spec.min_real_fps if ctx.spec is not None else DEFAULT_MIN_REAL_FPS
    fps = float(facts.fps)
    slowest = slowest_speed(seg)
    real = fps * slowest
    if real >= least - 1e-6:
        return
    need = least / fps
    if isinstance(seg.speed, (int, float)) and seg.duration is None:
        path = pointer("video", i, "speed")
        fix = f"set speed to {_ceil(need):g} or more, or use footage shot at {math.ceil(least / slowest)} fps or more"
    elif isinstance(seg.speed, (int, float)):
        path = pointer("video", i, "duration")
        fix = f"set duration to {fmt_s(_floor((seg.out - seg.in_) / need))} or less"
    else:
        path = pointer("video", i, "speed")
        fix = (
            f"raise the slowest keyframes so the slowest point plays at {_ceil(need):g}x or faster"
        )
    ctx.warn(
        path,
        "real_fps_low",
        f"clip {seg.id} shows {real:.1f} real frames per second at its slowest ({fps:.3g} fps at {slowest:.3g}x); the floor is {least:g}",
        fix,
    )


def _sha256(ctx: RuleContext) -> None:
    for sid, source in ctx.edl.sources.items():
        if source.sha256 is None:
            continue
        facts = ctx.facts(sid)
        if facts is None or facts.sha256 is None:
            continue
        if facts.sha256.lower() != source.sha256.lower():
            ctx.error(
                pointer("sources", sid, "sha256"),
                "sha256_matches",
                f"{source.path} has sha256 {facts.sha256[:12]}..., not the {source.sha256[:12]}... the edit pins",
                "restore the file that was hashed, or remove sha256 to accept the file as it is now",
            )


def run(ctx: RuleContext) -> None:
    """Run the segment rules."""
    edl = ctx.edl
    for i, seg in enumerate(edl.video):
        if isinstance(seg, (ClipSegment, StillSegment)):
            if not _source_kind(ctx, i, seg):
                ctx.broken_segments.add(i)
            if seg.crop is not None and isinstance(seg.crop, list):
                check_keyframes(ctx, pointer("video", i, "crop"), seg.crop, "crop")
        if isinstance(seg, ClipSegment):
            if not isinstance(seg.speed, (int, float)):
                check_keyframes(ctx, pointer("video", i, "speed"), seg.speed, "speed")
            if not _clip_span(ctx, i, seg):
                ctx.broken_segments.add(i)
                continue
            _voice(ctx, i, seg)
            if i not in ctx.broken_segments:
                _real_fps(ctx, i, seg)
        if i not in ctx.broken_segments:
            _zero_frames(ctx, i)
    for r, rend in enumerate(edl.renditions):
        for seg_id, crop in rend.crops.items():
            if isinstance(crop, list):
                check_keyframes(ctx, pointer("renditions", r, "crops", seg_id), crop, "crop")
    _sha256(ctx)

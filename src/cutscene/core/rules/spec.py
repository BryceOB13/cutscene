"""The spec stage: what the task asks of the deliverable, checked before a render.

Rules: ``spec_fps``, ``spec_renditions``, ``spec_duration``,
``spec_cuts_on_beat``, ``spec_no_repeat_look``, ``spec_min_sources``,
``spec_ramp_share`` and ``spec_end_card`` (errors), and ``spec_loudness``
(a warning). This stage runs only when a spec is given and the earlier
stages found no error.

For cuts on the beat, a cut counts when it lies within
``spec.beat_tolerance_s`` of a beat of the music on the timeline. When too
few do, every off-beat cut is moved to its nearest beat and each segment
whose length changes gets one issue with the length that puts both of its
cuts there.
"""

from __future__ import annotations

import bisect
import math

from cutscene.core.edl import CardSegment, ClipSegment, StillSegment, parse_fps
from cutscene.core.rules.base import RuleContext, fmt_s
from cutscene.schemas.base import pointer
from cutscene.schemas.task import Spec

__all__ = ["run"]


def _fps(ctx: RuleContext, spec: Spec) -> None:
    rate = ctx.lay.fps
    allowed = []
    for text in spec.fps_allowed:
        try:
            allowed.append(parse_fps(text))
        except ValueError:
            continue
    if not allowed or rate in allowed:
        return
    ctx.error(
        pointer("timeline", "fps"),
        "spec_fps",
        f"the timeline runs at {ctx.edl.timeline.fps}; the spec allows {', '.join(spec.fps_allowed)}",
        f"set fps to {spec.fps_allowed[0]}",
    )


def _renditions(ctx: RuleContext, spec: Spec) -> None:
    edl = ctx.edl
    listed = edl.renditions
    by_id = {r.id: (i, r) for i, r in enumerate(listed)}
    for want in spec.renditions:
        found = by_id.get(want.id)
        if found is not None:
            i, rend = found
            if (rend.width, rend.height) != (want.width, want.height):
                ctx.error(
                    pointer("renditions", i, "width"),
                    "spec_renditions",
                    f"rendition {want.id} is {rend.width}x{rend.height}; the spec asks for {want.width}x{want.height}",
                    f"set width to {want.width} and height to {want.height}",
                )
            continue
        same = [
            (i, r) for i, r in enumerate(listed) if (r.width, r.height) == (want.width, want.height)
        ]
        if same:
            i, rend = same[0]
            ctx.error(
                pointer("renditions", i, "id"),
                "spec_renditions",
                f"the spec asks for rendition {want.id}; the {want.width}x{want.height} output is named {rend.id}",
                f'set id to "{want.id}"',
            )
            continue
        ctx.error(
            pointer("renditions"),
            "spec_renditions",
            f"the spec asks for rendition {want.id} at {want.width}x{want.height} and the edit has none",
            f'add {{"id": "{want.id}", "width": {want.width}, "height": {want.height}}} to renditions',
        )


def _duration(ctx: RuleContext, spec: Spec) -> None:
    total = ctx.lay.duration_s
    half = 0.5 / float(ctx.lay.fps)
    if spec.duration_min_s is not None and total < spec.duration_min_s - half:
        short_by = spec.duration_min_s - total
        ctx.error(
            pointer("video"),
            "spec_duration",
            f"the edit lasts {fmt_s(total)} s; the spec needs at least {fmt_s(spec.duration_min_s)} s",
            f"add {fmt_s(math.ceil(short_by * 100) / 100, 2)} s or more: lengthen segments or add one",
        )
    if spec.duration_max_s is not None and total > spec.duration_max_s + half:
        over = total - spec.duration_max_s
        ctx.error(
            pointer("video"),
            "spec_duration",
            f"the edit lasts {fmt_s(total)} s; the spec allows at most {fmt_s(spec.duration_max_s)} s",
            f"cut {fmt_s(math.ceil(over * 100) / 100, 2)} s or more: shorten segments or drop one",
        )


def _nearest(beats: list[float], t: float) -> tuple[int, float]:
    k = bisect.bisect_left(beats, t)
    candidates = [j for j in (k - 1, k) if 0 <= j < len(beats)]
    best = min(candidates, key=lambda j: abs(beats[j] - t))
    return best, beats[best]


def _floor3(value: float) -> float:
    return math.floor(value * 1000 + 1e-9) / 1000


def _length_fix(
    ctx: RuleContext, seg: ClipSegment | StillSegment | CardSegment, length: float, i: int
) -> tuple[str, str]:
    """The pointer and fix that give a segment ``length`` seconds on the timeline.

    A clip at one speed keeps its speed: its out point moves, or, when the
    source ends too soon, its in point moves earlier as well. Only when the
    source is shorter than the span the length needs does the fix fall back
    to ``duration``, which changes the clip's speed.
    """
    if (
        isinstance(seg, ClipSegment)
        and seg.duration is None
        and isinstance(seg.speed, (int, float))
    ):
        span = length * float(seg.speed)
        out = seg.in_ + span
        facts = ctx.facts(seg.source)
        end = facts.end_s if facts is not None and facts.kind == "video" else None
        if end is None or out <= end + 1e-9:
            return pointer("video", i, "out"), f"set out to {fmt_s(out)}"
        new_out = _floor3(end)
        new_in = math.ceil((new_out - span) * 1000 - 1e-9) / 1000
        if new_in >= 0:
            return (
                pointer("video", i, "in"),
                f"set in to {fmt_s(new_in)} and out to {fmt_s(new_out)}; "
                f"{seg.source} ends at {fmt_s(end)} s",
            )
        if seg.audio == "voice":
            return (
                pointer("video", i, "source"),
                f"use a source with at least {fmt_s(span)} s of picture, "
                f"since {seg.source} ends at {fmt_s(end)} s and the voice bus needs speed 1",
            )
    return pointer("video", i, "duration"), f"set duration to {fmt_s(length)}"


def _cuts_on_beat(ctx: RuleContext, spec: Spec) -> None:
    least = spec.cuts_on_beat_min
    if least is None:
        return
    edl = ctx.edl
    if edl.audio.music is None:
        ctx.error(
            pointer("audio"),
            "spec_cuts_on_beat",
            f"the spec asks for {least:.0%} of cuts on a beat and the edit has no music",
            'add audio.music, for example {"file": "audio/music.wav"}, and cut on its beats',
        )
        return
    beats = sorted(ctx.beats) if ctx.beats is not None else None
    cuts = list(ctx.lay.cut_times)
    inner = cuts[1:-1]
    if beats is None or not inner:
        return
    if not beats:
        ctx.error(
            pointer("audio", "music"),
            "spec_cuts_on_beat",
            "no beat of the music is heard on the timeline",
            "set music in and start so the track plays under the edit",
        )
        return
    tol = spec.beat_tolerance_s
    nearest = [_nearest(beats, t) for t in inner]
    on = [abs(t - b) <= tol + 1e-9 for t, (_, b) in zip(inner, nearest, strict=True)]
    share = sum(on) / len(inner)
    if share >= least - 1e-9:
        return
    frame = 1.0 / float(ctx.lay.fps)
    targets = [cuts[0]]
    for t, (_, b), hit in zip(inner, nearest, on, strict=True):
        earliest = targets[-1] + frame - 1e-9
        if hit and t >= earliest:
            targets.append(t)
            continue
        if b >= earliest:
            targets.append(b)
            continue
        # The nearest beat is already taken by the cut before: use the next free beat.
        k = bisect.bisect_left(beats, earliest)
        targets.append(beats[k] if k < len(beats) else max(t, earliest))
    targets.append(targets[-1] + (cuts[-1] - cuts[-2]))
    half = 0.5 / float(ctx.lay.fps)
    summary = f"{sum(on)} of {len(inner)} cuts are on a beat; the spec asks for {least:.0%}"
    for j, seg in enumerate(edl.video):
        old = cuts[j + 1] - cuts[j]
        new = targets[j + 1] - targets[j]
        if abs(new - old) <= half or new <= 0:
            continue
        k = j + 1 if abs(targets[j + 1] - cuts[j + 1]) > 1e-9 else j
        index, beat = _nearest(beats, cuts[k])
        path, fix = _length_fix(ctx, seg, new, j)
        ctx.error(
            path,
            "spec_cuts_on_beat",
            f"cut:{k} at {fmt_s(cuts[k])} s is {abs(cuts[k] - beat) * 1000:.0f} ms from beat:{index} at {fmt_s(beat)} s; {summary}",
            fix,
        )


def _no_repeat_look(ctx: RuleContext, spec: Spec) -> None:
    if not spec.no_repeat_look:
        return
    edl = ctx.edl
    looks = [
        seg.look if isinstance(seg, (ClipSegment, StillSegment)) else None for seg in edl.video
    ]
    for k in range(1, len(looks)):
        if looks[k] is None or looks[k] != looks[k - 1]:
            continue
        nxt = looks[k + 1] if k + 1 < len(looks) else None
        others = [name for name in sorted(edl.looks) if name not in (looks[k - 1], nxt)]
        fix = (
            f'set look to "{others[0]}"' if others else "add another look to looks and use it here"
        )
        ctx.error(
            pointer("video", k, "look"),
            "spec_no_repeat_look",
            f"segment {edl.video[k].id} repeats look {looks[k]} from the segment before it",
            fix,
        )


def _min_sources(ctx: RuleContext, spec: Spec) -> None:
    least = spec.min_distinct_sources
    if least is None:
        return
    edl = ctx.edl
    used = {seg.source for seg in edl.video if isinstance(seg, (ClipSegment, StillSegment))}
    if len(used) >= least:
        return
    unused = sorted(set(edl.sources) - used)
    need = least - len(used)
    fix = (
        f"use {need} more source(s) in the storyline, for example {', '.join(unused[:need])}"
        if len(unused) >= need
        else f"add {need - len(unused)} more source(s) to sources and use them"
        + (f", and use {', '.join(unused)}" if unused else "")
    )
    ctx.error(
        pointer("video"),
        "spec_min_sources",
        f"the storyline uses {len(used)} different sources; the spec asks for {least}",
        fix,
    )


def _ramp_share(ctx: RuleContext, spec: Spec) -> None:
    least = spec.ramp_share_min
    if least is None:
        return
    clips = [seg for seg in ctx.edl.video if isinstance(seg, ClipSegment)]
    ramped = [seg for seg in clips if not isinstance(seg.speed, (int, float))]
    share = len(ramped) / len(clips) if clips else 0.0
    if share >= least - 1e-9:
        return
    need = max(math.ceil(least * len(clips) - 1e-9) - len(ramped), 1)
    flat = [seg.id for seg in clips if isinstance(seg.speed, (int, float))]
    ctx.error(
        pointer("video"),
        "spec_ramp_share",
        f"{len(ramped)} of {len(clips)} clips carry a speed ramp; the spec asks for {least:.0%}",
        f"give {', '.join(flat[:need])} speed keyframes, such as [[0, 1], [0.6, 0.4], [1, 0.4]]",
    )


def _end_card(ctx: RuleContext, spec: Spec) -> None:
    if not spec.end_card:
        return
    video = ctx.edl.video
    if isinstance(video[-1], CardSegment):
        return
    ctx.error(
        pointer("video", len(video) - 1),
        "spec_end_card",
        f"the last segment {video[-1].id} is a {video[-1].kind}; the spec asks for an end card",
        'add a card at the end, for example {"id": "end", "kind": "card", "duration": 1.5, "text": "..."}',
    )


def _loudness(ctx: RuleContext, spec: Spec) -> None:
    master = ctx.edl.audio.master
    if abs(master.lufs - spec.lufs) > 1e-6:
        ctx.warn(
            pointer("audio", "master", "lufs"),
            "spec_loudness",
            f"the master targets {master.lufs:g} LUFS; the spec asks for {spec.lufs:g}",
            f"set lufs to {spec.lufs:g}",
        )
    if master.true_peak_db > spec.true_peak_max_db + 1e-6:
        ctx.warn(
            pointer("audio", "master", "true_peak_db"),
            "spec_loudness",
            f"the master allows true peaks to {master.true_peak_db:g} dBTP; the spec caps them at {spec.true_peak_max_db:g}",
            f"set true_peak_db to {spec.true_peak_max_db:g}",
        )


def run(ctx: RuleContext) -> None:
    """Run the spec stage. Does nothing without a spec."""
    spec = ctx.spec
    if spec is None:
        return
    _fps(ctx, spec)
    _renditions(ctx, spec)
    _duration(ctx, spec)
    _cuts_on_beat(ctx, spec)
    _no_repeat_look(ctx, spec)
    _min_sources(ctx, spec)
    _ramp_share(ctx, spec)
    _end_card(ctx, spec)
    _loudness(ctx, spec)

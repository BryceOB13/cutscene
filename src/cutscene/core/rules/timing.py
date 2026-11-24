"""Rules on times: anchors that resolve, starts before ends, and the music's start.

Rules: ``anchor_resolves``, ``time_order`` and ``music_start_anchor``. Every
time an edit writes (overlay ``from`` and ``to``, the voice file's ``start``,
each bed's ``start`` and ``end``, the music's ``start`` and ``end``, each
sound effect's ``at``) is resolved with ``edl.resolve_time`` on the edit's
layout, with the music's beats on the timeline and the caption cue starts.
A start, an appearance or a hit that lands outside the timeline is a
``time_order`` error, because nothing of it would be seen or heard there.
"""

from __future__ import annotations

from cutscene.core.edl import AnchorError, resolve_time
from cutscene.core.rules.base import RuleContext, fmt_s
from cutscene.schemas.base import pointer

__all__ = ["run"]

_EPS = 1e-6


def _resolve(ctx: RuleContext, path: str, value: float | str) -> float | None:
    """Resolve a time, reporting ``anchor_resolves`` when it names something that does not exist."""
    if (
        isinstance(value, str)
        and value.startswith("beat:")
        and ctx.beats is None
        and ctx.beats_skipped
    ):
        return None
    try:
        return resolve_time(value, ctx.lay, beats=ctx.beats, cue_starts=ctx.cue_starts)
    except AnchorError as exc:
        ctx.error(path, "anchor_resolves", exc.message, exc.fix)
        return None


def _starts_inside(ctx: RuleContext, path: str, field: str, value: float | str, t: float) -> bool:
    """A start time must fall on the timeline: from 0 up to, not at, its end."""
    end = ctx.lay.duration_s
    half = 0.5 / float(ctx.lay.fps)
    if -half <= t < end - _EPS or (field == "at" and t <= end + half):
        return True
    shown = f"{value} ({fmt_s(t)} s)" if isinstance(value, str) else f"{fmt_s(t)} s"
    ctx.error(
        path,
        "time_order",
        f"{field} {shown} is outside the timeline, which runs from 0 to {fmt_s(end)} s",
        f"set {field} to a time from 0 to {fmt_s(max(end - 0.5, 0.0))}",
    )
    return False


def _pair(
    ctx: RuleContext,
    base: tuple[str | int, ...],
    start_field: str,
    start: float | str,
    end_field: str,
    end: float | str,
) -> tuple[float, float] | None:
    t0 = _resolve(ctx, pointer(*base, start_field), start)
    t1 = _resolve(ctx, pointer(*base, end_field), end)
    if t0 is None or t1 is None:
        return None
    if not _starts_inside(ctx, pointer(*base, start_field), start_field, start, t0):
        return None
    if t0 >= t1 - _EPS:
        later = min(t0 + 1.0, ctx.lay.duration_s)
        target = '"end"' if later >= ctx.lay.duration_s - _EPS else fmt_s(later)
        ctx.error(
            pointer(*base, end_field),
            "time_order",
            f"{start_field} {fmt_s(t0)} s is not before {end_field} {fmt_s(t1)} s",
            f"set {end_field} to {target}",
        )
        return None
    return t0, t1


def run(ctx: RuleContext) -> None:
    """Resolve every time of the edit."""
    edl = ctx.edl
    for i, ov in enumerate(edl.overlays):
        times = _pair(ctx, ("overlays", i), "from", ov.from_, "to", ov.to)
        if times is not None:
            ctx.overlay_times[i] = times
    audio = edl.audio
    if audio.voice.file is not None:
        t = _resolve(ctx, pointer("audio", "voice", "start"), audio.voice.start)
        if t is not None:
            _starts_inside(ctx, pointer("audio", "voice", "start"), "start", audio.voice.start, t)
    for i, bed in enumerate(audio.ambience):
        _pair(ctx, ("audio", "ambience", i), "start", bed.start, "end", bed.end)
    music = audio.music
    if music is not None:
        if isinstance(music.start, str) and music.start.startswith("beat:"):
            ctx.error(
                pointer("audio", "music", "start"),
                "music_start_anchor",
                f"music start {music.start} is a beat anchor, and the beats depend on where the music starts",
                "set start to seconds or a cut anchor, and move in to line the beats up",
            )
        else:
            _pair(ctx, ("audio", "music"), "start", music.start, "end", music.end)
    for i, sfx in enumerate(audio.sfx):
        t = _resolve(ctx, pointer("audio", "sfx", i, "at"), sfx.at)
        if t is not None:
            _starts_inside(ctx, pointer("audio", "sfx", i, "at"), "at", sfx.at, t)

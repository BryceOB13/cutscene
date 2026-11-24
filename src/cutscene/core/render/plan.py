"""The render plan: every segment, transition and output snapped to frames before anything renders.

:func:`build_plan` lays the storyline on the output frame grid with
:func:`cutscene.core.edl.layout`, snaps each clip's in and out points to source
frames, works out how many real frames per second each clip shows at its
slowest point, picks the HDR route for HLG and PQ sources, places the music's
beats on the timeline and measures each cut against the nearest beat. The
plan's ``text`` is the table ``render --plan`` prints: one line per segment
with its cut time, its offset from the nearest beat and its slowest real frame
rate.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.render import _seams
from cutscene.errors import InvalidInput, Unavailable
from cutscene.schemas.pack import resolve_asset
from cutscene.schemas.render import (
    PlannedRendition,
    PlannedSegment,
    PlannedTransition,
    RenderPlan,
)

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.audio import BeatGrid
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "BEAT_TOLERANCE_S",
    "MIN_REAL_FPS",
    "beat_alignment",
    "build_plan",
    "draft_size",
    "hdr_route",
    "output_name",
    "plan_text",
    "select_renditions",
    "timeline_beat_times",
]

BEAT_TOLERANCE_S = 0.07
"""How close to a beat a cut must be to count as on it when no spec says otherwise (Spec.beat_tolerance_s)."""

MIN_REAL_FPS = 23.976
"""Real frames per second under which a segment is reported as slow (Spec.min_real_fps)."""

_NAME_CHARS = re.compile(r"[^a-z0-9]+")


def output_name(edl: e.Edl, name: str | None = None) -> str:
    """The stem of the output files: ``name``, else the edit's title, in lowercase letters, digits and underscores.

    At most 40 characters. ``edit`` when nothing usable is left.
    """
    raw = name if name is not None else (edl.title or "")
    stem = _NAME_CHARS.sub("_", raw.lower()).strip("_")[:40].strip("_")
    return stem or "edit"


def draft_size(width: int, height: int) -> tuple[int, int]:
    """Half a rendition's size, each side rounded to an even number (at least 2)."""
    return max(e.even_round(width / 2), 2), max(e.even_round(height / 2), 2)


def select_renditions(edl: e.Edl, renditions: Sequence[str] | None) -> list[e.Rendition]:
    """The renditions to render, in the edit's order. Raises InvalidInput for an unknown id."""
    every = edl.output_renditions()
    if not renditions:
        return every
    known = [r.id for r in every]
    unknown = [r for r in renditions if r not in known]
    if unknown:
        raise InvalidInput(
            f"rendition(s) {', '.join(unknown)} are not in this edit; it has {', '.join(known)}",
            fix=f"set renditions to a subset of {known}, or leave it out to render all",
        )
    wanted = set(renditions)
    return [r for r in every if r.id in wanted]


def hdr_route() -> str:
    """The first HDR to SDR route this ffmpeg build has, in the order zscale, libplacebo, scale_vt.

    Raises :class:`cutscene.core.ffmpeg.Unavailable` (feature ``hdr``) when
    the build has none.
    """
    routes = ff.capabilities().hdr_routes
    if not routes:
        ff.require("hdr")
    return routes[0]


def _cue_starts(edl: e.Edl) -> list[float]:
    return [c.from_ for c in edl.captions.cues] if edl.captions else []


def timeline_beat_times(
    edl: e.Edl, grid: BeatGrid, lay: e.Layout, *, cue_starts: Sequence[float] = ()
) -> list[float]:
    """The music's beats on the output timeline, with looping and the music's start and end applied."""
    music = edl.audio.music
    if music is None:
        return []
    start = e.resolve_time(music.start, lay, cue_starts=cue_starts)
    track = list(grid.beats)
    if music.loop and grid.duration_s > 0:
        needed = music.in_ + max(lay.duration_s - start, 0.0) + grid.duration_s
        passes = 1
        while passes * grid.duration_s < needed and passes < 10000:
            track.extend(b + passes * grid.duration_s for b in grid.beats)
            passes += 1
    beats = e.timeline_beats(
        track, music_in=music.in_, music_start=start, duration_s=lay.duration_s
    )
    end_ref = music.end
    if end_ref != "end":
        end = e.resolve_time(end_ref, lay, beats=beats, cue_starts=cue_starts)
        beats = e.timeline_beats(
            track, music_in=music.in_, music_start=start, duration_s=lay.duration_s, music_end=end
        )
    return [round(b, 6) for b in beats]


def _nearest_offset(t: float, beats: Sequence[float]) -> float | None:
    if not beats:
        return None
    best = min(beats, key=lambda b: abs(t - b))
    return round(t - best, 4)


def beat_alignment(
    plan: RenderPlan, tolerance_s: float = BEAT_TOLERANCE_S
) -> tuple[int | None, list[tuple[int, int]]]:
    """Cuts on a beat, and the ones that miss as ``(cut index, signed offset in ms)``.

    Cut ``k`` (1 to segments - 1) is where segment ``k`` starts. Returns
    ``(None, [])`` when the plan has no beats.
    """
    if not plan.beats_s:
        return None, []
    on = 0
    off: list[tuple[int, int]] = []
    for seg in plan.segments[1:]:
        offset = seg.beat_offset_s
        if offset is None:
            continue
        if abs(offset) <= tolerance_s + 1e-9:
            on += 1
        else:
            off.append((seg.index, int(round(offset * 1000))))
    return on, off


def plan_text(plan: RenderPlan) -> str:
    """The plan as a table: one line per segment, then the outputs and any warnings."""
    size = "half size from proxies" if plan.draft else "full size"
    lines = [
        f"plan: {len(plan.segments)} segments, {plan.total_frames} frames, "
        f"{plan.duration_s:.3f} s at {plan.fps}, {size}"
    ]
    lines.append(" #  id                kind   cut_s   frames  beat_ms  real_fps")
    for seg in plan.segments:
        beat = "-" if seg.beat_offset_s is None else f"{seg.beat_offset_s * 1000:+.0f}"
        real = "-" if seg.min_real_fps is None else f"{seg.min_real_fps:.2f}"
        lines.append(
            f"{seg.index:>2}  {seg.id[:16]:<16}  {seg.kind:<5} {seg.start_s:7.3f}  {seg.frames:>6}  "
            f"{beat:>7}  {real:>8}"
        )
    for tr in plan.transitions:
        lines.append(
            f"transition {tr.kind} into {tr.into}: frames {tr.start_frame} to {tr.end_frame - 1}"
        )
    on, off = beat_alignment(plan)
    if on is not None:
        cuts = max(len(plan.segments) - 1, 0)
        lines.append(f"beats: {len(plan.beats_s)} on the timeline; {on} of {cuts} cuts on a beat")
        for index, ms in off:
            lines.append(f"  cut:{index} misses the nearest beat by {ms:+d} ms")
    for r in plan.renditions:
        lines.append(f"output {r.id}: {r.width}x{r.height} -> {r.path}")
    for w in plan.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines) + "\n"


def build_plan(
    edl: e.Edl,
    *,
    config: Config,
    draft: bool = False,
    renditions: Sequence[str] | None = None,
    pack: PackBundle | None = None,
    media: Mapping[str, MediaInfo] | None = None,
    beats: BeatGrid | None = None,
    out_dir: Path | None = None,
    name: str | None = None,
) -> RenderPlan:
    """Snap an edit to frames and describe what a render will make.

    ``media`` defaults to :func:`cutscene.core.probe.media_for_edl` and
    ``beats`` to the music's beat grid from :func:`cutscene.core.beats.beat_grid`.
    ``out_dir`` is the render's output folder; draft paths go in its
    ``draft`` subfolder. A source that is not in ``media`` raises
    :class:`InvalidInput`. An HLG or PQ source on an ffmpeg build with no HDR
    route raises :class:`cutscene.core.ffmpeg.Unavailable`.
    """
    if media is None:
        media = _seams.media_for_edl(edl, config, pack)
    lay = e.layout(edl)
    fps = lay.fps
    warnings: list[str] = []
    cue_starts = _cue_starts(edl)

    beats_s: list[float] = []
    if edl.audio.music is not None:
        grid = beats
        if grid is None:
            try:
                track = resolve_asset(edl.audio.music.file, config, pack)
                grid = _seams.beat_grid(track, config)
            except Unavailable as exc:
                warnings.append(f"no beat grid for the music: {exc.message}")
        if grid is not None:
            try:
                beats_s = timeline_beat_times(edl, grid, lay, cue_starts=cue_starts)
            except e.AnchorError as exc:
                warnings.append(f"music start or end does not resolve: {exc}")

    route: str | None = None
    if any(info.video is not None and info.video.hdr for info in media.values()):
        route = hdr_route()

    segments: list[PlannedSegment] = []
    for span, seg in zip(lay.spans, edl.video, strict=True):
        source_id: str | None = None
        source_fps: str | None = None
        in_frame: int | None = None
        out_frame: int | None = None
        min_real: float | None = None
        bus: Literal["voice", "ambience", "none"] = "none"
        look: str | None = None
        seg_route: str | None = None
        if isinstance(seg, (e.ClipSegment, e.StillSegment)):
            source_id = seg.source
            look = seg.look
            info = media.get(seg.source)
            if info is None:
                raise InvalidInput(
                    f"segment {seg.id} names source {seg.source}, which was not probed",
                    fix=f"add {seg.source} to sources with a path to a media file",
                )
            if info.video is not None and info.video.hdr:
                seg_route = route
        if isinstance(seg, e.ClipSegment):
            info = media[seg.source]
            if info.video is None or info.video.fps is None:
                raise InvalidInput(
                    f"segment {seg.id} is a clip, but source {seg.source} has no video frame rate",
                    fix=f"use a video file for {seg.source}, or make {seg.id} a still",
                )
            src_fps = e.parse_fps(info.video.fps)
            source_fps = e.format_fps(src_fps)
            in_frame = e.snap_source_frame(seg.in_, src_fps)
            out_frame = max(e.snap_source_frame(seg.out, src_fps), in_frame + 1)
            min_real = round(min(float(src_fps) * e.slowest_speed(seg), float(fps)), 3)
            bus = e.clip_audio_bus(seg)
            if min_real < MIN_REAL_FPS:
                warnings.append(
                    f"segment {seg.id} shows {min_real:.2f} real frames per second at its slowest point"
                )
        if span.frames == 0:
            warnings.append(f"segment {seg.id} snaps to zero frames and is not shown")
        segments.append(
            PlannedSegment(
                index=span.index,
                id=seg.id,
                kind=seg.kind,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                start_s=round(span.start_s, 6),
                end_s=round(span.end_s, 6),
                source_id=source_id,
                source_fps=source_fps,
                source_in_frame=in_frame,
                source_out_frame=out_frame,
                min_real_fps=min_real,
                audio_bus=bus,
                look=look,
                hdr_route=seg_route,
                beat_offset_s=_nearest_offset(span.start_s, beats_s) if beats_s else None,
            )
        )

    transitions = _plan_transitions(edl, lay)

    planned: list[PlannedRendition] = []
    folder = (out_dir / "draft") if (out_dir is not None and draft) else out_dir
    stem = output_name(edl, name)
    for r in select_renditions(edl, renditions):
        width, height = draft_size(r.width, r.height) if draft else (r.width, r.height)
        file_name = f"{stem}_{r.id}.mp4"
        if folder is not None:
            path = config.display_path(folder / file_name)
        else:
            path = f"draft/{file_name}" if draft else file_name
        planned.append(
            PlannedRendition(id=r.id, width=width, height=height, reframe=r.reframe, path=path)
        )

    plan = RenderPlan(
        edl_sha256=e.edl_sha256(edl),
        draft=draft,
        scale=0.5 if draft else 1.0,
        fps=e.format_fps(fps),
        total_frames=lay.total_frames,
        duration_s=round(lay.duration_s, 6),
        cut_frames=list(lay.cut_frames),
        segments=segments,
        transitions=transitions,
        renditions=planned,
        beats_s=beats_s,
        warnings=warnings,
    )
    plan.text = plan_text(plan)
    return plan


def _plan_transitions(edl: e.Edl, lay: e.Layout) -> list[PlannedTransition]:
    """Every transition other than a plain cut, as the frames it covers. The last entry for a cut wins."""
    out: list[PlannedTransition] = []
    fps = lay.fps
    targets: list[tuple[str, int | None]] = [(s.id, s.index) for s in lay.spans]
    targets.append(("end", None))
    for target, index in targets:
        tr = edl.transition_into(target)
        if tr is None or tr.kind == "cut":
            continue
        duration = Fraction(e.to_fraction(tr.duration))
        if index is None:
            frames = min(max(e.seconds_to_frame(duration, fps), 1), lay.total_frames)
            out.append(
                PlannedTransition(
                    into="end",
                    kind=tr.kind,
                    cut_frame=lay.total_frames,
                    start_frame=lay.total_frames - frames,
                    end_frame=lay.total_frames,
                )
            )
            continue
        cut = lay.cut_frames[index]
        if index == 0:
            frames = min(max(e.seconds_to_frame(duration, fps), 1), lay.total_frames)
            out.append(
                PlannedTransition(
                    into=target, kind=tr.kind, cut_frame=0, start_frame=0, end_frame=frames
                )
            )
            continue
        before, after = e.transition_frames(float(duration), fps)
        out.append(
            PlannedTransition(
                into=target,
                kind=tr.kind,
                cut_frame=cut,
                start_frame=max(cut - before, 0),
                end_frame=min(cut + after, lay.total_frames),
            )
        )
    return out

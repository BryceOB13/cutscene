"""Style targets: measure an edit list, derive targets from past edits, merge them.

One function measures an edit list (:func:`measure_edl_style`). The pack
importer calls it on past timelines to derive ``style.json``, M8's
``style_<target>`` checks call it on a new edit, and R1's ``style_match``
calls it when an edit list is at hand, so a target means the same thing
everywhere. The names and units are :data:`cutscene.schemas.pack.STYLE_TARGETS`.

What each name measures from an edit list:

- ``duration_s``: the timeline's length after snapping to the frame grid.
- ``shot_length_median_s``, ``shot_length_iqr_s``, ``shot_length_min_s``,
  ``shot_length_max_s``: the length on the frame grid of every storyline
  segment that shows a picture (clips and stills; cards are not shots). The
  spread is the interquartile range with linear interpolation.
- ``cuts_per_minute``: boundaries between storyline segments (one fewer than
  the segments) per minute of timeline.
- ``cuts_on_beat_share``: with ``beats`` (timeline beat times, from
  ``cutscene.core.edl.timeline_beats``), the share of those boundaries within
  :data:`BEAT_TOLERANCE_S` of a beat. M8's ``cuts_on_beat`` check uses the
  same rule.
- ``speed_change_share`` and ``slow_motion_share``: the share of clip time on
  the timeline played at a speed other than 1, and below 1. A ramp is split
  into constant-speed pieces with ``cutscene.core.edl.speed_pieces``, the same
  rule the connectors use, and any ``duration`` fit is included.
- ``dissolve_share``: the share of boundaries whose transition is a dissolve.
- ``transition_length_median_s``: the median length of every dissolve, dip
  and spin.
- ``end_card_length_s``: the length of the last segment when it is a card.
- ``punch_in_median``: the median ``zoom`` of the clips and stills that punch
  in (``zoom`` above 1).
- ``first_word_s``: with ``words`` (from M2's ``timeline_words``), the start
  of the first spoken word on the timeline.
- ``caption_chars_per_line_median``: characters per caption line, lines as
  written in the cue text (a newline starts a line).
- ``caption_cue_length_median_s``: the median of ``to - from`` over the cues.
- ``caption_coverage_share``: with ``words``, the share of spoken words whose
  middle falls inside a cue whose text holds the word. M8's
  ``caption_coverage`` check uses the same rule.
- ``tempo_bpm``: with two or more ``beats``, 60 over the median beat interval.

A target the edit list cannot show is left out of the result, never set to 0:
loudness and true peak need a rendered file, ``music_under_voice_db`` needs
the stems, ``opening_luma`` needs pixels.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import median

from cutscene.core.edl import (
    CardSegment,
    ClipSegment,
    Cue,
    DipTransition,
    DissolveTransition,
    Edl,
    SpinTransition,
    StillSegment,
    layout,
    speed_pieces,
)
from cutscene.schemas.audio import LoudnessReport
from cutscene.schemas.pack import STYLE_TARGETS, StyleSource, StyleTarget, StyleTargets
from cutscene.schemas.transcript import TimelineWord

__all__ = [
    "AUDIO_TARGETS",
    "BEAT_TOLERANCE_S",
    "TOLERANCE_RULES",
    "derive_from_measurements",
    "derive_style",
    "measure_cues",
    "measure_edl_style",
    "measure_loudness_report",
    "merge_style",
    "tolerance_for",
]

BEAT_TOLERANCE_S = 0.07
"""How far a cut may sit from a beat and still count as on the beat. Equal to ``Spec.beat_tolerance_s``'s default."""

AUDIO_TARGETS: tuple[str, ...] = ("integrated_lufs", "loudness_range_lu", "true_peak_db")
"""Targets a rendered file gives through ``measure_loudness``."""

TOLERANCE_RULES: dict[str, tuple[float, float]] = {
    "duration_s": (2.0, 0.15),
    "shot_length_median_s": (0.3, 0.25),
    "shot_length_iqr_s": (0.3, 0.35),
    "shot_length_min_s": (0.2, 0.35),
    "shot_length_max_s": (0.5, 0.35),
    "cuts_per_minute": (4.0, 0.25),
    "cuts_on_beat_share": (0.15, 0.0),
    "speed_change_share": (0.15, 0.0),
    "slow_motion_share": (0.15, 0.0),
    "dissolve_share": (0.15, 0.0),
    "transition_length_median_s": (0.1, 0.25),
    "end_card_length_s": (0.3, 0.2),
    "punch_in_median": (0.03, 0.0),
    "integrated_lufs": (1.0, 0.0),
    "loudness_range_lu": (2.0, 0.25),
    "true_peak_db": (0.5, 0.0),
    "music_under_voice_db": (3.0, 0.0),
    "tempo_bpm": (3.0, 0.03),
    "opening_luma": (0.08, 0.0),
    "first_word_s": (0.2, 0.0),
    "caption_chars_per_line_median": (4.0, 0.15),
    "caption_cue_length_median_s": (0.3, 0.25),
    "caption_coverage_share": (0.1, 0.0),
}
"""Per target: the least tolerance, and the tolerance as a share of the value.

A derived target's tolerance is the largest of the floor, the share of the
value, and the farthest any one past edit sits from the target, so every edit
it came from passes its own target. A name outside this table gets a floor of
5 % of the value.
"""

_DECIMALS = 3
_EPS = 1e-9
_WORD = re.compile(r"[\w']+", re.UNICODE)


# ---------------------------------------------------------------- measuring one edit


def _median(values: Sequence[float]) -> float:
    return float(median(values))


def _iqr(values: Sequence[float]) -> float:
    """Interquartile range with linear interpolation between ranks (numpy's default)."""
    ordered = sorted(values)
    if len(ordered) < 2:
        return 0.0

    def quantile(q: float) -> float:
        pos = q * (len(ordered) - 1)
        low = math.floor(pos)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    return quantile(0.75) - quantile(0.25)


def _words_of(text: str) -> list[str]:
    """Lowercase words of a text without punctuation; apostrophes stay inside a word."""
    found = _WORD.findall(text.lower().replace("’", "'"))
    return [w.strip("'_") for w in found if w.strip("'_")]


def measure_cues(cues: Sequence[Cue]) -> dict[str, float]:
    """Caption targets from cues alone: characters per line and cue length.

    Used for edit lists and for SRT files, which hold nothing else. Lines are
    the cue text split at newlines, each stripped; empty lines do not count.
    """
    out: dict[str, float] = {}
    if not cues:
        return out
    lines = [len(line.strip()) for cue in cues for line in cue.text.splitlines() if line.strip()]
    if lines:
        out["caption_chars_per_line_median"] = _median(lines)
    lengths = [float(cue.to) - float(cue.from_) for cue in cues if cue.to > cue.from_]
    if lengths:
        out["caption_cue_length_median_s"] = _median(lengths)
    return out


def _coverage(cues: Sequence[Cue], words: Sequence[TimelineWord]) -> float:
    spans = [(float(c.from_), float(c.to), set(_words_of(c.text))) for c in cues]
    covered = 0
    for w in words:
        mid = (w.start + w.end) / 2.0
        token = "".join(_words_of(w.word))
        shown = "".join(_words_of(w.shown)) if w.shown else token
        for a, b, tokens in spans:
            if a - _EPS <= mid <= b + _EPS and (token in tokens or shown in tokens):
                covered += 1
                break
    return covered / len(words)


def measure_edl_style(
    edl: Edl,
    *,
    beats: Sequence[float] | None = None,
    words: Sequence[TimelineWord] | None = None,
) -> dict[str, float]:
    """Every style target an edit list shows, by name, in the units of ``STYLE_TARGETS``.

    ``beats`` are the music's beat times on the output timeline and ``words``
    the spoken words on it; each turns on the targets that need it. A target
    that cannot be measured is left out. The module docstring defines each
    name. Values are not rounded.
    """
    lay = layout(edl)
    out: dict[str, float] = {}
    if lay.total_frames <= 0 or not lay.spans:
        return out
    duration = lay.duration_s
    out["duration_s"] = duration

    shots = [
        span.end_s - span.start_s
        for span, seg in zip(lay.spans, edl.video, strict=True)
        if isinstance(seg, (ClipSegment, StillSegment)) and span.frames > 0
    ]
    if shots:
        out["shot_length_median_s"] = _median(shots)
        out["shot_length_iqr_s"] = _iqr(shots)
        out["shot_length_min_s"] = min(shots)
        out["shot_length_max_s"] = max(shots)

    boundaries = len(lay.spans) - 1
    if duration > 0:
        out["cuts_per_minute"] = boundaries * 60.0 / duration
    interior = list(lay.cut_times[1:-1])
    if beats and interior:
        on_beat = sum(1 for t in interior if any(abs(t - b) <= BEAT_TOLERANCE_S for b in beats))
        out["cuts_on_beat_share"] = on_beat / len(interior)

    clip_time = changed = slow = 0.0
    for seg in edl.video:
        if not isinstance(seg, ClipSegment):
            continue
        for piece in speed_pieces(seg):
            clip_time += piece.duration_s
            if abs(piece.speed - 1.0) > 1e-3:
                changed += piece.duration_s
            if piece.speed < 1.0 - 1e-3:
                slow += piece.duration_s
    if clip_time > 0:
        out["speed_change_share"] = changed / clip_time
        out["slow_motion_share"] = slow / clip_time

    ids = [seg.id for seg in edl.video]
    if boundaries > 0:
        dissolves = sum(
            1 for tr in edl.transitions if isinstance(tr, DissolveTransition) and tr.into in ids[1:]
        )
        out["dissolve_share"] = dissolves / boundaries
    lengths = [
        float(tr.duration)
        for tr in edl.transitions
        if isinstance(tr, (DissolveTransition, DipTransition, SpinTransition))
    ]
    if lengths:
        out["transition_length_median_s"] = _median(lengths)

    last_span, last_seg = lay.spans[-1], edl.video[-1]
    if isinstance(last_seg, CardSegment) and last_span.frames > 0:
        out["end_card_length_s"] = last_span.end_s - last_span.start_s

    zooms = [
        float(seg.zoom)
        for seg in edl.video
        if isinstance(seg, (ClipSegment, StillSegment)) and seg.zoom > 1.0 + _EPS
    ]
    if zooms:
        out["punch_in_median"] = _median(zooms)

    cues = list(edl.captions.cues) if edl.captions is not None else []
    out.update(measure_cues(cues))
    if words:
        out["first_word_s"] = min(w.start for w in words)
        out["caption_coverage_share"] = _coverage(cues, words) if cues else 0.0

    if beats is not None and len(beats) >= 2:
        ordered = sorted(beats)
        gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False) if b - a > _EPS]
        if gaps:
            out["tempo_bpm"] = 60.0 / _median(gaps)
    return out


def measure_loudness_report(report: LoudnessReport) -> dict[str, float]:
    """The audio targets a rendered file gives. Digital silence gives none."""
    if report.digital_silence:
        return {}
    values = {
        "integrated_lufs": report.integrated_lufs,
        "loudness_range_lu": report.loudness_range_lu,
        "true_peak_db": report.true_peak_db,
    }
    return {k: float(v) for k, v in values.items() if v is not None and math.isfinite(v)}


# ---------------------------------------------------------------- deriving targets


def _unit(name: str) -> str:
    return STYLE_TARGETS.get(name, "")


def _round(value: float) -> float:
    rounded = round(value, _DECIMALS)
    return 0.0 if rounded == 0 else rounded


def tolerance_for(name: str, value: float, values: Sequence[float] = ()) -> float:
    """The tolerance a derived target gets: see :data:`TOLERANCE_RULES`."""
    floor, share = TOLERANCE_RULES.get(name, (0.0, 0.05))
    spread = max((abs(v - value) for v in values), default=0.0)
    return max(floor, share * abs(value), spread)


def _order(name: str) -> tuple[int, str]:
    names = list(STYLE_TARGETS)
    return (names.index(name) if name in names else len(names), name)


def derive_from_measurements(
    measurements: Iterable[Mapping[str, float]], *, sources: Sequence[StyleSource] = ()
) -> StyleTargets:
    """Targets from per-edit measurements: the median of each name, its tolerance and its count.

    ``n`` is the number of measurements that hold the name. Values and
    tolerances are rounded to 3 decimals. Targets come out in the order of
    ``STYLE_TARGETS``, then by name.
    """
    by_name: dict[str, list[float]] = {}
    for measured in measurements:
        for name, value in measured.items():
            if value is None or not math.isfinite(float(value)):
                continue
            by_name.setdefault(name, []).append(float(value))
    targets = []
    for name in sorted(by_name, key=_order):
        values = by_name[name]
        value = _median(values)
        targets.append(
            StyleTarget(
                name=name,
                value=_round(value),
                tolerance=_round(tolerance_for(name, value, values)),
                unit=_unit(name),
                n=len(values),
            )
        )
    return StyleTargets(targets=targets, sources=list(sources))


def derive_style(
    edls: Sequence[Edl],
    *,
    renders: Sequence[LoudnessReport] = (),
    sources: Sequence[StyleSource] = (),
) -> StyleTargets:
    """Style targets from past edits (edit lists) and past renders (loudness reports).

    Each edit list is measured with :func:`measure_edl_style` (no beats or
    words, which past timelines do not carry) and each render gives the three
    loudness targets. A target's ``n`` counts the edits that showed it.
    """
    measurements: list[Mapping[str, float]] = [measure_edl_style(e) for e in edls]
    measurements += [measure_loudness_report(r) for r in renders]
    return derive_from_measurements(measurements, sources=sources)


def _same_source(a: StyleSource, b: StyleSource) -> bool:
    if a.sha256 is not None and b.sha256 is not None:
        return a.sha256 == b.sha256
    return a.file == b.file and a.kind == b.kind


def merge_style(existing: StyleTargets, new: StyleTargets) -> StyleTargets:
    """Fold newly derived targets into a pack's existing ones.

    A name on one side only is kept as it is. A name on both sides gets the
    mean of the two values weighted by ``n``, ``n`` summed, and a tolerance
    that is the larger of the weighted mean tolerance and the distance from
    the merged value to either side's value. The existing ``unit`` and
    ``hard`` are kept (``hard`` is also set when the new target sets it).
    Sources are joined without repeats. When every source of ``new`` is
    already among ``existing``'s sources (the same file imported again),
    ``existing`` comes back unchanged, so an import counts a file once.
    """
    if new.sources and all(any(_same_source(s, e) for e in existing.sources) for s in new.sources):
        return existing
    merged: dict[str, StyleTarget] = {t.name: t for t in existing.targets}
    for target in new.targets:
        old = merged.get(target.name)
        if old is None:
            merged[target.name] = target
            continue
        n = old.n + target.n
        value = (old.value * old.n + target.value * target.n) / n
        tolerance = max(
            (old.tolerance * old.n + target.tolerance * target.n) / n,
            abs(old.value - value),
            abs(target.value - value),
        )
        merged[target.name] = StyleTarget(
            name=target.name,
            value=_round(value),
            tolerance=_round(tolerance),
            unit=old.unit or target.unit,
            n=n,
            hard=old.hard or target.hard,
        )
    sources = list(existing.sources)
    for source in new.sources:
        if not any(_same_source(source, s) for s in sources):
            sources.append(source)
    return StyleTargets(
        targets=[merged[name] for name in sorted(merged, key=_order)], sources=sources
    )

"""Style checks compiled from a context pack's ``style.json``: one ``style_<target>`` per target.

Edit targets (shot lengths, cut rhythm, speed use, transitions, captions) are
measured from the edit list by ``cutscene.packs.derive.measure_edl_style``,
the same function that derived them from past edits, so a target means the
same thing on both sides. Audio targets are measured on the delivered file
with ``measure_loudness``; ``music_under_voice_db`` on the stems,
``tempo_bpm`` with the music's beat grid, ``opening_luma`` on the first half
second of the picture and ``duration_s`` from the container.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cutscene.core.checks import base
from cutscene.core.checks.base import NO_RECEIPT, CheckContext, Skip, outcome, register
from cutscene.schemas.checks import CheckResult
from cutscene.schemas.pack import STYLE_TARGETS, StyleTarget
from cutscene.schemas.task import CheckSetEntry

__all__ = ["AUDIO_TARGETS", "STYLE_PREFIX", "measure_target", "opening_luma"]

STYLE_PREFIX = "style_"
"""Check names compiled from a pack are this prefix plus the target's name."""

AUDIO_TARGETS = frozenset({"integrated_lufs", "loudness_range_lu", "true_peak_db"})
"""Targets measured with measure_loudness on the delivered file."""


def _target(ctx: CheckContext, entry: CheckSetEntry) -> StyleTarget:
    """The target an entry checks: from the entry's params (what the set pinned), else the pack."""
    name = entry.name[len(STYLE_PREFIX) :]
    params = entry.params
    if "target" in params and "tolerance" in params:
        return StyleTarget(
            name=name,
            value=float(params["target"]),
            tolerance=float(params["tolerance"]),
            unit=str(params.get("unit", STYLE_TARGETS.get(name, ""))),
            n=int(params.get("n", 1)),
            hard=entry.hard,
        )
    if ctx.pack is not None:
        found = ctx.pack.style.get(name)
        if found is not None:
            return found
    raise Skip(f"no style target named {name} in the set or the pack")


def opening_luma(path: Path, seconds: float = 0.5) -> float:
    """Mean luma, from 0 to 1, of the first ``seconds`` of a file's picture."""
    from cutscene.core import ffmpeg as ff

    frames = ff.decode_raw(
        path, 64, 64, pix_fmt="gray", vf=f"trim=duration={seconds:.3f}", timeout_s=120.0
    )
    if not frames.frames:
        return 0.0
    values = [np.frombuffer(f, dtype=np.uint8).mean() for f in frames.frames]
    return float(np.mean(values)) / 255.0


def measure_target(ctx: CheckContext, name: str) -> float | None:
    """The deliverable's value for one style target, or None when it cannot be measured here."""
    first = next(iter(ctx.files.values()), None)
    if name in AUDIO_TARGETS:
        if first is None:
            return None
        rep = base.measure_loudness(first)
        return {
            "integrated_lufs": rep.integrated_lufs,
            "loudness_range_lu": rep.loudness_range_lu,
            "true_peak_db": rep.true_peak_db,
        }[name]
    if name == "duration_s" and first is not None:
        return base.probe_file(first).duration_s
    if name == "opening_luma" and first is not None:
        return opening_luma(first)
    if name == "music_under_voice_db":
        if ctx.receipt is None:
            raise Skip(NO_RECEIPT, hard=False)
        from cutscene.core.checks.content import music_under_voice_db

        voice, music = base.stem_path(ctx, "voice"), base.stem_path(ctx, "music")
        if voice is None or music is None:
            return None
        diff, _ = music_under_voice_db(voice, music)
        return None if diff is None else -diff
    if ctx.edl is None:
        raise Skip(NO_RECEIPT, hard=False)
    if name == "tempo_bpm":
        from cutscene.schemas.pack import resolve_asset

        bed = ctx.edl.audio.music
        if bed is None:
            return None
        return base.beat_grid(resolve_asset(bed.file, ctx.config, ctx.pack), ctx.config).bpm
    from cutscene.core.checks.content import timeline_beats_for, words_for

    beats = timeline_beats_for(ctx) if name == "cuts_on_beat_share" else None
    words = None
    if name in ("first_word_s", "caption_coverage_share") and ctx.transcripts:
        words = words_for(ctx)
    measured = base.measure_edl_style(ctx.edl, beats=beats, words=words)
    return measured.get(name)


def _check_style(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    target = _target(ctx, entry)
    if target.name not in STYLE_TARGETS:
        raise Skip(f"{target.name} is not a target cutscene measures", hard=False)
    value = measure_target(ctx, target.name)
    if value is None:
        raise Skip(f"{target.name} cannot be measured on this deliverable")
    unit = target.unit or STYLE_TARGETS[target.name]
    off = abs(value - target.value)
    ok = off <= target.tolerance + 1e-9
    wanted = f"{target.value:g} +/- {target.tolerance:g} {unit}"
    detail = (
        f"{target.name} is {value:.3g} {unit}, within {target.tolerance:g} of the pack's {target.value:g}."
        if ok
        else f"{target.name} is {value:.3g} {unit}, {off:.3g} from the pack's {target.value:g} (tolerance {target.tolerance:g})."
    )
    hard = entry.hard if "target" in entry.params else target.hard
    return [outcome(entry, ok, measured=value, wanted=wanted, detail=detail, hard=hard)]


for _name in STYLE_TARGETS:
    register(f"{STYLE_PREFIX}{_name}", layer="style")(_check_style)

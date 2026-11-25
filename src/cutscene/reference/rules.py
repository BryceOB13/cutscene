"""Validator rules for a style: ``style_issues`` and ``reference_hashes``, for module M4.

Owned by module R1. REFERENCE_EDITS.md revision 2, section 4.3. Each rule
reads the edit list, compares one value with a style target of confidence 0.3
or more, and returns an :class:`Issue` whose ``fix`` names a field and a value
that would pass. Target rules are warnings unless the pack marks the target
``hard``. ``style.source_is_reference`` is an error: a source file whose
sha256 matches a cached reference not measured with ``--own`` is someone
else's video cut into the edit.

When a style target and the task spec disagree, the spec wins; M4 applies the
spec stage after this one and says so once.

Rule ids: ``style.source_is_reference``, ``style.shot_length_median``,
``style.cuts_per_minute``, ``style.shot_length_range``, ``style.first_cut``,
``style.punch_in``, ``style.transitions``, ``style.captions_present``,
``style.caption_cadence``, ``style.caption_layout``, ``style.graphic``,
``style.first_word``, ``style.end_card``, ``style.cuts_on_beat``,
``style.sound``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from cutscene.config import Config
from cutscene.core.edl import (
    CardSegment,
    ClipSegment,
    DipTransition,
    DissolveTransition,
    Edl,
    ImageOverlay,
    Layout,
    StillSegment,
    TextOverlay,
)
from cutscene.reference.models import USED_CONFIDENCE, confidence_of
from cutscene.schemas.audio import BeatGrid
from cutscene.schemas.base import pointer
from cutscene.schemas.pack import PackBundle, StyleTarget, StyleTargets
from cutscene.schemas.transcript import Word
from cutscene.schemas.validation import Issue

__all__ = ["RANGE_LIMIT", "edl_values", "reference_hashes", "style_issues"]

RANGE_LIMIT = 5
"""``style.shot_length_range`` reports at most this many segments."""

_CANVAS_H = 1920.0
_FONT_OF_LINE = 0.90


def _g(v: float, d: int = 2) -> str:
    s = f"{v:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _body(edl: Edl, lay: Layout) -> tuple[list[int], float]:
    """Indices of body segments (all but a trailing card) and the body's length in seconds."""
    idx = list(range(len(edl.video)))
    if idx and isinstance(edl.video[-1], CardSegment):
        idx = idx[:-1]
    if not idx:
        return [], 0.0
    end = lay.spans[idx[-1]].end_s
    return idx, float(end)


def _crop_width(crop: object) -> float | None:
    """The width of a fixed crop ``[x, y, w, h]``; None for keyframed crops or none."""
    if (
        isinstance(crop, (list, tuple))
        and len(crop) == 4
        and all(isinstance(v, (int, float)) for v in crop)
    ):
        return float(crop[2])
    return None


def _dur(lay: Layout, k: int) -> float:
    span = lay.spans[k]
    return float(span.end_s - span.start_s)


def edl_values(
    edl: Edl,
    lay: Layout,
    *,
    pack: PackBundle | None = None,
    beats: BeatGrid | None = None,
    words: Sequence[Word] | None = None,
) -> dict[str, float]:
    """Style targets an edit list gives before any render, measured as the analyzer measures a render."""
    from cutscene.packs.derive import measure_edl_style

    out: dict[str, float] = {}
    if lay.total_frames <= 0:
        return out
    body, body_end = _body(edl, lay)
    shots = [
        _dur(lay, k)
        for k in body
        if isinstance(edl.video[k], (ClipSegment, StillSegment, CardSegment))
    ]
    out["duration_s"] = float(lay.duration_s)
    if shots:
        q25, q75 = float(np.percentile(shots, 25)), float(np.percentile(shots, 75))
        out["shot_length_median_s"] = float(np.median(shots))
        out["shot_length_iqr_s"] = q75 - q25
        out["shot_length_min_s"] = min(shots)
        out["shot_length_max_s"] = max(shots)
    if body_end > 0:
        out["cuts_per_minute"] = 60.0 * max(len(body) - 1, 0) / body_end
    if len(body) > 1:
        out["time_to_first_cut_s"] = _dur(lay, body[0])
    ids = [s.id for s in edl.video]
    trans = {t.into: t for t in edl.transitions}
    kinds = []
    lengths = []
    for k in body[1:]:
        t = trans.get(ids[k])
        if t is None:
            kinds.append("hard_cut")
        elif isinstance(t, DissolveTransition):
            kinds.append("dissolve")
            lengths.append(float(t.duration))
        elif isinstance(t, DipTransition):
            kinds.append("dip")
            lengths.append(float(t.duration))
        else:
            kinds.append("other")
            lengths.append(float(getattr(t, "duration", 0.0)))
    if kinds:
        out["hard_cut_share"] = kinds.count("hard_cut") / len(kinds)
        out["dissolve_share"] = kinds.count("dissolve") / len(kinds)
        out["dip_share"] = kinds.count("dip") / len(kinds)
        out["other_transition_share"] = kinds.count("other") / len(kinds)
    if lengths:
        out["transition_length_median_s"] = float(np.median(lengths))
    same: list[float] = []
    for a, b in zip(body[:-1], body[1:], strict=False):
        sa, sb = edl.video[a], edl.video[b]
        if (
            isinstance(sa, ClipSegment)
            and isinstance(sb, ClipSegment)
            and sa.source == sb.source
            and ids[b] not in trans
        ):
            wa = _crop_width(sa.crop)
            wb = _crop_width(sb.crop)
            scale = float(sb.zoom) / float(sa.zoom)
            if wa and wb:
                scale *= wa / wb
            same.append(scale)
    if same:
        zoomed = [max(s, 1.0 / s) for s in same if s > 1.03 or s < 1.0 / 1.03]
        out["punch_in_share"] = len(zoomed) / len(same)
        if zoomed:
            out["punch_in_median"] = float(np.median(zoomed))
    cues = list(edl.captions.cues) if edl.captions is not None else []
    out["captions_present"] = 1.0 if cues else 0.0
    if cues:
        out["caption_words_per_cue_median"] = float(np.median([len(c.text.split()) for c in cues]))
        gaps = [float(b.from_) - float(a.to) for a, b in zip(cues[:-1], cues[1:], strict=False)]
        if gaps:
            out["caption_gap_median_s"] = float(np.median(gaps))
        out["caption_emphasis_share"] = sum(1 for c in cues if c.emphasis) / len(cues)
        out["caption_on_first_frame"] = 1.0 if float(cues[0].from_) <= 1e-6 else 0.0
        if pack is not None:
            cap = pack.pack.captions
            ch = float(pack.pack.canvas.height) or _CANVAS_H
            out["caption_center_y_share"] = float(cap.center_y) / ch
            out["caption_center_x_share"] = 0.5
            out["caption_line_height_share"] = float(cap.size_px) / _FONT_OF_LINE / ch
    marks = []
    for k, ov in enumerate(edl.overlays):
        if isinstance(ov, (ImageOverlay, TextOverlay)):
            try:
                from cutscene.core.edl import resolve_time

                t0 = resolve_time(ov.from_, lay)
                t1 = resolve_time(ov.to, lay)
            except Exception:  # noqa: BLE001 - an anchor the validator reports elsewhere
                continue
            if body_end > 0 and (min(t1, body_end) - max(t0, 0.0)) >= 0.9 * body_end:
                marks.append((k, ov, t0))
    out["graphic_present"] = 1.0 if marks else 0.0
    if marks:
        _k, ov, t0 = marks[0]
        tw, th = float(edl.timeline.width), float(edl.timeline.height)
        out["graphic_x_share"] = float(ov.x) / tw
        out["graphic_y_share"] = float(ov.y) / th
        if ov.w is not None:
            out["graphic_w_share"] = float(ov.w) / tw
        out["graphic_on_first_frame"] = 1.0 if t0 <= 1e-6 else 0.0
    else:
        out["graphic_on_first_frame"] = 0.0
    out["end_card_present"] = 1.0 if edl.video and isinstance(edl.video[-1], CardSegment) else 0.0
    if out["end_card_present"]:
        out["end_card_length_s"] = _dur(lay, len(edl.video) - 1)
    audio = edl.audio
    if audio is not None:
        out["integrated_lufs"] = float(audio.master.lufs)
        out["music_present"] = 1.0 if audio.music is not None else 0.0
    if words:
        first = edl.video[0] if edl.video else None
        if isinstance(first, ClipSegment):
            later = [w for w in words if w.start >= float(first.in_) - 1e-6]
            if later:
                out["first_word_s"] = max(
                    0.0, float(min(w.start for w in later)) - float(first.in_)
                )
    if beats is not None and audio is not None and audio.music is not None:
        derived = measure_edl_style(edl, beats=_timeline_beats(edl, lay, beats))
        if "cuts_on_beat_share" in derived:
            out["cuts_on_beat_share"] = derived["cuts_on_beat_share"]
    return out


def _timeline_beats(edl: Edl, lay: Layout, beats: BeatGrid) -> list[float]:
    from cutscene.core.edl import resolve_time, timeline_beats

    music = edl.audio.music if edl.audio is not None else None
    if music is None:
        return []
    try:
        start = resolve_time(music.start, lay)
        end = resolve_time(music.end, lay) if music.end is not None else None
    except Exception:  # noqa: BLE001 - the validator reports a bad anchor
        return []
    return list(
        timeline_beats(
            beats.beats,
            music_in=float(music.in_),
            music_start=start,
            duration_s=lay.duration_s,
            music_end=end,
        )
    )


def _issue(path: str, rule: str, message: str, fix: str, target: StyleTarget) -> Issue:
    return Issue(
        path=path,
        rule=rule,
        message=message,
        fix=fix,
        severity="error" if target.hard else "warning",
    )


def _source_path(ref: str, pack: PackBundle | None) -> Path | None:
    if ref.startswith("pack:"):
        if pack is None:
            return None
        try:
            return pack.resolve(ref)
        except Exception:  # noqa: BLE001 - the validator reports an unresolvable reference
            return None
    p = Path(os.path.expanduser(ref))
    if not p.is_absolute():
        p = Path.cwd() / p
    return p if p.is_file() else None


def style_issues(
    edl: Edl,
    layout: Layout,
    style: StyleTargets,
    *,
    pack: PackBundle | None = None,
    beats: BeatGrid | None = None,
    words: Sequence[Word] | None = None,
    reference_hashes: frozenset[str] = frozenset(),
) -> list[Issue]:
    """Every ``style.*`` issue of an edit list against a measured style, in one pass.

    A relative source path is read against the working directory; M4 passes
    an edit list whose sources resolve there, or absolute paths.
    """
    issues: list[Issue] = []
    if reference_hashes:
        from cutscene.core.probe import file_fingerprint

        for sid, src in sorted(edl.sources.items()):
            path = _source_path(str(src.path), pack)
            if path is None:
                continue
            try:
                sha, _ = file_fingerprint(path)
            except OSError:
                continue
            if sha in reference_hashes:
                issues.append(
                    Issue(
                        path=pointer("sources", sid, "path"),
                        rule="style.source_is_reference",
                        message=f"source {sid} is a reference video; references are measured, never cut in",
                        fix=f"replace sources/{sid} with your own footage",
                        severity="error",
                    )
                )
    firm = {t.name: t for t in style.targets if confidence_of(t) >= USED_CONFIDENCE}
    if not firm:
        return issues
    values = edl_values(edl, layout, pack=pack, beats=beats, words=words)
    body, body_end = _body(edl, layout)

    def miss(name: str) -> tuple[StyleTarget, float] | None:
        t = firm.get(name)
        v = values.get(name)
        if t is None or v is None:
            return None
        if abs(v - t.value) <= t.tolerance + 1e-9:
            return None
        return t, v

    def lo_hi(t: StyleTarget) -> str:
        return f"{_g(max(0.0, t.value - t.tolerance))} to {_g(t.value + t.tolerance)}"

    m = miss("shot_length_median_s")
    if m:
        t, v = m
        longest = sorted(body, key=lambda k: -_dur(layout, k))[:2]
        names = ", ".join(f"{edl.video[k].id} ({_g(_dur(layout, k), 1)} s)" for k in longest)
        issues.append(
            _issue(
                "/video",
                "style.shot_length_median",
                f"median shot is {_g(v)} s; the reference's is {_g(t.value)} ± {_g(t.tolerance)} s",
                f"bring the median shot to {lo_hi(t)} s; longest: {names}",
                t,
            )
        )
    m = miss("cuts_per_minute")
    if m:
        t, v = m
        issues.append(
            _issue(
                "/video",
                "style.cuts_per_minute",
                f"{_g(v, 1)} cuts per minute; the reference has {_g(t.value, 1)} ± {_g(t.tolerance, 1)}",
                f"cut to {lo_hi(t)} cuts per minute",
                t,
            )
        )
    lo_t, hi_t = firm.get("shot_length_min_s"), firm.get("shot_length_max_s")
    if lo_t is not None or hi_t is not None:
        lo = 0.5 * lo_t.value if lo_t is not None else 0.0
        hi = 1.5 * hi_t.value if hi_t is not None else float("inf")
        bad = [
            k
            for k in body
            if isinstance(edl.video[k], (ClipSegment, StillSegment))
            and not lo <= _dur(layout, k) <= hi
        ]
        for k in bad[:RANGE_LIMIT]:
            d = _dur(layout, k)
            if lo_t is not None and d < lo:
                rt: StyleTarget = lo_t
                bound = f"the reference's shortest shot is {_g(lo_t.value)} s"
            elif hi_t is not None:
                rt = hi_t
                bound = f"the reference's longest shot is {_g(hi_t.value)} s"
            else:
                continue
            t = rt
            issues.append(
                _issue(
                    pointer("video", k),
                    "style.shot_length_range",
                    f"{edl.video[k].id} runs {_g(d)} s; {bound}",
                    f"keep {edl.video[k].id} between {_g(lo)} and {_g(hi) if hi != float('inf') else 'any'} s",
                    t,
                )
            )
    m = miss("time_to_first_cut_s")
    if m:
        t, v = m
        issues.append(
            _issue(
                pointer("video", 0),
                "style.first_cut",
                f"first cut at {_g(v)} s; the reference holds its first shot {_g(t.value)} ± {_g(t.tolerance)} s",
                f"make {edl.video[0].id} {lo_hi(t)} s long",
                t,
            )
        )
    for name in ("punch_in_share", "punch_in_median"):
        m = miss(name)
        if m:
            t, v = m
            median = firm.get("punch_in_median")
            want = f"{_g(median.value, 3)}" if median is not None else "the reference's scale"
            issues.append(
                _issue(
                    "/video",
                    "style.punch_in",
                    f"{name.replace('_', ' ')} is {_g(v, 3)}; the reference has {_g(t.value, 3)} ± {_g(t.tolerance, 3)}",
                    f"set zoom on the second clip of each jump cut to {want} times the first",
                    t,
                )
            )
            break
    for name in ("hard_cut_share", "dissolve_share", "dip_share", "other_transition_share"):
        m = miss(name)
        if m:
            t, v = m
            label = name.replace("_share", "").replace("_", " ")
            issues.append(
                _issue(
                    "/transitions",
                    "style.transitions",
                    f"{_g(v)} of cuts are {label}s; the reference has {_g(t.value)} ± {_g(t.tolerance)}",
                    f"make {lo_hi(t)} of cuts {label}s",
                    t,
                )
            )
            break
    m = miss("captions_present")
    if m:
        t, v = m
        what = "add caption cues" if t.value >= 0.5 else "remove the caption cues"
        issues.append(
            _issue(
                "/captions/cues",
                "style.captions_present",
                f"the edit {'has no' if v < 0.5 else 'has'} captions; the reference {'captions its speech' if t.value >= 0.5 else 'has none'}",
                f"{what}; the reference {'captions' if t.value >= 0.5 else 'does not caption'} its speech",
                t,
            )
        )
    for name, label in (
        ("caption_cue_length_median_s", "median cue is {v} s; the reference holds {t}"),
        ("caption_words_per_cue_median", "median cue holds {v} words; the reference {t}"),
        ("caption_gap_median_s", "median gap between cues is {v} s; the reference's is {t}"),
    ):
        m = miss(name)
        if m:
            t, v = m
            issues.append(
                _issue(
                    "/captions/cues",
                    "style.caption_cadence",
                    label.format(v=_g(v), t=f"{_g(t.value)} ± {_g(t.tolerance)}"),
                    f"retime the cues so {name.replace('caption_', '').replace('_', ' ')} lands in {lo_hi(t)}",
                    t,
                )
            )
            break
    m = miss("caption_center_y_share")
    if m:
        t, v = m
        px = int(round(t.value * (float(pack.pack.canvas.height) if pack else _CANVAS_H)))
        issues.append(
            _issue(
                "/captions/style",
                "style.caption_layout",
                f"caption center is {_g(v)} of the height; the reference's is {_g(t.value)} ± {_g(t.tolerance)}",
                f"set [captions] center_y to {px} ({_g(t.value, 3)})",
                t,
            )
        )
    else:
        m = miss("caption_line_height_share")
        if m:
            t, v = m
            size = int(
                round(
                    t.value
                    * _FONT_OF_LINE
                    * (float(pack.pack.canvas.height) if pack else _CANVAS_H)
                )
            )
            issues.append(
                _issue(
                    "/captions/style",
                    "style.caption_layout",
                    f"caption line height is {_g(v, 3)} of the frame; the reference's is {_g(t.value, 3)} ± {_g(t.tolerance, 3)}",
                    f"set [captions] size_px to {size}",
                    t,
                )
            )
    m = miss("graphic_present")
    if m:
        t, v = m
        gx, gy, gw = (
            firm.get("graphic_x_share"),
            firm.get("graphic_y_share"),
            firm.get("graphic_w_share"),
        )
        where = (
            f" at x {_g(gx.value)}, y {_g(gy.value)}, width {_g(gw.value)}"
            if gx and gy and gw
            else ""
        )
        issues.append(
            _issue(
                "/overlays",
                "style.graphic",
                "no overlay runs the whole edit"
                if t.value >= 0.5
                else "an overlay runs the whole edit; the reference keeps no mark",
                f"add your own mark as an image overlay over the whole edit{where}"
                if t.value >= 0.5
                else "remove the full-length overlay",
                t,
            )
        )
    m = miss("first_word_s")
    if m:
        t, v = m
        first = edl.video[0] if edl.video else None
        if isinstance(first, ClipSegment):
            new_in = max(0.0, float(first.in_) + v - t.value)
            issues.append(
                _issue(
                    pointer("video", 0, "in"),
                    "style.first_word",
                    f"the first word lands at {_g(v)} s; the reference speaks at {_g(t.value)} ± {_g(t.tolerance)} s",
                    f"set /video/0/in to {_g(new_in, 3)} so the first word lands at {_g(t.value)} s",
                    t,
                )
            )
    m = miss("end_card_present") or miss("end_card_length_s")
    if m:
        t, v = m
        length = firm.get("end_card_length_s")
        want = f" of {_g(length.value)} ± {_g(length.tolerance)} s" if length is not None else ""
        if t.name == "end_card_present" and t.value < 0.5:
            fix = "end the edit on a clip, not a card"
        else:
            fix = f"end the edit on a card{want}"
        issues.append(
            _issue(
                pointer("video", max(len(edl.video) - 1, 0)),
                "style.end_card",
                f"{t.name.replace('_', ' ')} is {_g(v)}; the reference's is {_g(t.value)}",
                fix,
                t,
            )
        )
    m = miss("cuts_on_beat_share")
    if m:
        t, v = m
        issues.append(
            _issue(
                "/video",
                "style.cuts_on_beat",
                f"{_g(v)} of cuts land on a beat; the reference lands {_g(t.value)} ± {_g(t.tolerance)}",
                "anchor cuts to beats with beat:N times",
                t,
            )
        )
    m = miss("integrated_lufs") or miss("music_present")
    if m:
        t, v = m
        if t.name == "integrated_lufs":
            fix = f"set /audio/master/lufs to {_g(t.value, 1)}"
            msg = f"master loudness is {_g(v, 1)} LUFS; the reference is {_g(t.value, 1)} ± {_g(t.tolerance, 1)}"
        else:
            fix = "add a ducked music bed" if t.value >= 0.5 else "remove the music bed"
            msg = (
                "the edit has no music bed"
                if v < 0.5
                else "the edit has a music bed; the reference has none"
            )
        issues.append(_issue("/audio", "style.sound", msg, fix, t))
    return issues


def reference_hashes(config: Config) -> frozenset[str]:
    """sha256 of every cached reference that was not measured with ``--own``."""
    root = config.cache_dir / "reference"
    found: set[str] = set()
    if not root.is_dir():
        return frozenset()
    for prof in sorted(root.glob("*/profile.json")):
        try:
            data = json.loads(prof.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        src = data.get("source", {})
        if not src.get("own") and isinstance(src.get("sha256"), str):
            found.add(src["sha256"])
    return frozenset(found)

"""Beat grids for music tracks, and the ``beat_grid`` tool.

The tracker is a numpy port of the earlier harness's ``tools/beats.py``:

1. an onset envelope from spectral flux over 32 log-spaced bands (22,050 Hz,
   1,024-sample frames, 256-sample hop, about 86 envelope frames a second);
2. tempo from the envelope's autocorrelation, weighted toward 120 BPM, or
   toward a tempo the file states in its name ("108 BPM") or its tags;
3. beat times by dynamic programming over the envelope (Ellis, "Beat Tracking
   by Dynamic Programming", Journal of New Music Research 36(1), 2007);
4. an optional snap to a straight line for constant-tempo tracks, such as a
   track made in a DAW. ``snap=None`` snaps when the tracked beats sit on one
   line: median distance under 20 ms and 85 % of beats within 45 ms;
5. bar starts from where the track changes level, else from which beat of
   four carries the strongest onsets, and the loud sections in whole bars;
6. a summary of at most ten lines for a brief, and a click track: the music
   with a short tone on every beat (a higher one on each bar start), so a
   person can check the grid by ear.

``librosa.beat.beat_track`` implements the same paper; cutscene keeps the
numpy port so the runtime does not need numba, and the tests use librosa as an
oracle when it is installed.

Cache: namespace ``beats``, keyed by the track's fingerprint (its sha256),
the snap setting and :data:`MODULE_CACHE_VERSION`. Each entry is a
``beats/1`` file (``<key>.json``), the values it was keyed on
(``<key>.key.json``) and the click track (``<key>.click.m4a``).

Error codes: ``no_beats`` (the track holds fewer than four beats, or no sound),
``no_audio`` (the file has no audio stream), ``not_found``,
``invalid_input`` (a beats file that is not ``beats/1``).
"""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import re
import stat
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from cutscene.config import Config, cache_key
from cutscene.core import _files
from cutscene.core import ffmpeg as ff
from cutscene.core.loudness import decode_mono
from cutscene.errors import CutsceneError, InvalidInput, NotFound, PathRefused, ToolError
from cutscene.safefs import short_path
from cutscene.schemas.audio import BeatGrid, LoudSection
from cutscene.schemas.tools import BeatGridInput, BeatGridOutput
from cutscene.tools.registry import ToolContext, ToolResult, tool

__all__ = [
    "MODULE_CACHE_VERSION",
    "beat_grid",
    "beat_grid_entry",
    "load_beats",
    "summarize",
    "write_click",
]

MODULE_CACHE_VERSION = "beats-2"
"""Changes whenever the tracker's output for a given file would change."""

SR = 22050
HOP = 256
NFFT = 1024
FPS = SR / float(HOP)
LEAD = 0.013
"""Seconds the flux peak leads the true onset with these settings, measured on synthetic drum tracks."""

METER = 4
SUMMARY_LINES = 10
CLICK_RATE = 44100
LOW_CONFIDENCE = 0.6
_HASH_LIMIT = 2 * 1024**3

_BPM_IN_NAME = re.compile(r"(?<![0-9])([0-9]{2,3}(?:\.[0-9]+)?)[ _-]*bpm", re.IGNORECASE)
_BPM_TAGS = ("tbpm", "bpm", "tempo")

Progress = Callable[[float, float | None, str], None]


# ---------------------------------------------------------------- analysis


def _onset_envelope(x: np.ndarray) -> np.ndarray:
    """Spectral flux over 32 log-spaced bands, minus its 0.5 s local mean, scaled to unit spread."""
    n = 1 + (len(x) - NFFT) // HOP
    if n < 8:
        raise ToolError(
            f"the track is {len(x) / SR:.2f} s long; a beat grid needs at least 4 beats",
            code="no_beats",
            fix="pass a music track of at least 3 seconds with a steady beat",
        )
    window = np.hanning(NFFT).astype(np.float32)
    edges = np.unique(np.round(np.geomspace(2, NFFT // 2, 32)).astype(int))
    view = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n]
    bands = []
    for start in range(0, n, 2000):
        mag = np.abs(np.fft.rfft(view[start : start + 2000] * window, axis=1)).astype(np.float32)
        bands.append(np.log1p(100.0 * np.add.reduceat(mag, edges, axis=1)))
    stacked = np.concatenate(bands, axis=0)
    flux = np.maximum(0.0, np.diff(stacked, axis=0)).sum(axis=1)
    k = max(3, int(FPS * 0.5))
    local = np.convolve(flux, np.ones(k) / k, mode="same")
    env = np.maximum(0.0, flux - local)
    return np.asarray(env / (env.std() + 1e-9), dtype=np.float64)


def _bpm_hint(track: Path) -> float | None:
    """A tempo the file states: "108 BPM" in its name, or a BPM tag. None when it states none."""
    m = _BPM_IN_NAME.search(track.name)
    if m and 50 <= float(m.group(1)) <= 220:
        return float(m.group(1))
    try:
        with ff.opened(track) as arg:
            info = ff.run_ffprobe_json(["-show_entries", "format_tags:stream_tags", arg])
    except (ff.FFmpegError, CutsceneError):
        return None
    tags: dict[str, Any] = {}
    for item in [info.get("format") or {}, *(info.get("streams") or [])]:
        for key, value in (item.get("tags") or {}).items():
            tags.setdefault(str(key).lower(), value)
    for key in _BPM_TAGS:
        try:
            value = float(str(tags.get(key, "")).strip())
        except ValueError:
            continue
        if 50 <= value <= 220:
            return value
    return None


_BAR_WEIGHTS = ((1, 0.5), (2, 0.5), (4, 1.0), (8, 1.0))
"""Autocorrelation at 1, 2, 4 and 8 beats, weighted: a beat period is scored by its bar and two-bar support.

The earlier tracker scored the beat lag alone, and on 50 instrumentals whose
file names state their tempo it read 24 exactly and 16 at two thirds of the
tempo: the dotted-quarter spacing of 3-3-2 drum patterns, which does not
divide a 4/4 bar. With the bar terms, and the same prior, 43 of 50 read
exactly, 5 at half and 2 at two thirds (hint from the name switched off).
"""


_BEAT_GATE = 0.25
"""Least autocorrelation at one beat, as a share of the best 2-, 4- or 8-beat peak, before a candidate is scaled down."""


def _peak_near(ac: np.ndarray, lag: float) -> float:
    """The autocorrelation's largest value within one frame of a fractional lag."""
    lo = max(1, int(math.floor(lag)) - 1)
    hi = min(len(ac) - 1, int(math.ceil(lag)) + 1)
    return float(ac[lo : hi + 1].max()) if hi >= lo else 0.0


def _tempo_period(env: np.ndarray, hint: float | None) -> float:
    """Beat period in envelope frames, from the envelope's autocorrelation at 1, 2, 4 and 8 beats.

    Candidates run from 200 to 60 BPM (within 5 % of ``hint`` when the file
    states a tempo) in quarter-frame steps. Each scores the weighted
    autocorrelation peaks at its multiples that fit inside the track,
    divided by the weights used, times a log-normal prior centered on the
    hint or on 120 BPM with a spread of 0.9 octave.

    A candidate whose own beat lag has little support is scaled down: when
    the autocorrelation at one beat is under ``_BEAT_GATE`` (0.25) of the
    best of its 2-, 4- and 8-beat peaks, the score is multiplied by their
    ratio over 0.25. Without this, a 60 to 75 BPM track with one kick per
    beat and nothing between read at double tempo, with every other beat on
    silence, because the bar terms carry five sixths of the weight. On 60
    local instrumentals whose names state their tempo (hint off) the gate
    changed no reading: 53 exact, 3 at half and 4 at two thirds either way.
    """
    n = len(env)
    spec = np.fft.rfft(env - env.mean(), 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    if ac[0] > 0:
        ac = ac / ac[0]
    lo_bpm, hi_bpm = (hint * 0.95, hint * 1.05) if hint else (60.0, 200.0)
    lo_lag = max(2.0, FPS * 60.0 / hi_bpm)
    hi_lag = min(FPS * 60.0 / lo_bpm, n - 3.0)
    if hi_lag <= lo_lag:
        lo_lag, hi_lag = 2.0, max(3.0, n - 3.0)
    best_score, best_lag = -math.inf, lo_lag
    for lag in np.arange(lo_lag, hi_lag + 1e-9, 0.25):
        total = weight = 0.0
        support: list[float] = []
        for multiple, w in _BAR_WEIGHTS:
            if multiple * lag < n - 2:
                value = _peak_near(ac, multiple * lag)
                total += w * value
                weight += w
                support.append(value)
        if weight == 0.0:
            continue
        bpm = 60.0 * FPS / lag
        score = total / weight * math.exp(-0.5 * (math.log2(bpm / (hint or 120.0)) / 0.9) ** 2)
        if len(support) > 1:
            bar_support = max(support[1:])
            if bar_support > 0.0 and support[0] < _BEAT_GATE * bar_support:
                score *= max(support[0], 0.0) / (_BEAT_GATE * bar_support)
        if score > best_score:
            best_score, best_lag = score, float(lag)
    return best_lag


def _track_beats(
    env: np.ndarray, period: float, tightness: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    """Envelope frame of every beat, by dynamic programming over the onset envelope."""
    width = max(period / 32.0, 1.0)
    kernel = np.exp(-0.5 * (np.arange(-int(period), int(period) + 1) / width) ** 2)
    local = np.convolve(env, kernel, mode="same")
    n = len(local)
    back = -np.ones(n, dtype=np.int64)
    cum = np.zeros(n)
    offsets = np.arange(-int(round(2 * period)), -int(round(period / 2.0)) + 1)
    penalty = -tightness * np.log(-offsets / period) ** 2
    floor = 0.01 * local.max()
    started = False
    for i in range(n):
        prev = i + offsets
        ok = prev >= 0
        best, where = 0.0, -1
        if ok.any():
            cand = penalty[ok] + cum[prev[ok]]
            j = int(np.argmax(cand))
            best, where = float(cand[j]), int(prev[ok][j])
        cum[i] = local[i] + max(best, 0.0) if where >= 0 else local[i]
        if where >= 0 and (started or local[i] >= floor) and best > 0:
            back[i] = where
            started = True
        elif local[i] >= floor:
            started = True
    tail = np.arange(max(0, n - int(round(period)) - 1), n)
    peaks = [i for i in range(1, n - 1) if cum[i] >= cum[i - 1] and cum[i] >= cum[i + 1]]
    if peaks:
        med = np.median(cum[peaks])
        strong = [i for i in peaks if cum[i] >= 0.5 * med]
        last = strong[-1] if strong else int(tail[np.argmax(cum[tail])])
    else:
        last = int(tail[np.argmax(cum[tail])])
    chain = [last]
    while back[chain[-1]] >= 0:
        chain.append(int(back[chain[-1]]))
    beats = np.array(chain[::-1], dtype=np.int64)
    strength = local[beats]
    keep = np.flatnonzero(strength > 0.15 * np.median(strength))
    if len(keep):
        beats = beats[keep[0] : keep[-1] + 1]
    return beats, local


def _fit_line(times: np.ndarray) -> tuple[float, float]:
    """(first beat, seconds per beat) of the straight line through the beats, with outliers dropped."""
    t = np.asarray(times, dtype=float)
    k = _beat_numbers(t)
    a, b = float(t[0]), float(np.median(np.diff(t)))
    for _ in range(3):
        b, a = (float(v) for v in np.polyfit(k, t, 1))
        res = t - (a + b * k)
        keep = np.abs(res) < 0.12 * b
        if keep.sum() >= 4:
            b, a = (float(v) for v in np.polyfit(k[keep], t[keep], 1))
        k = np.round((t - a) / b)
    return a, b


def _beat_numbers(t: np.ndarray) -> np.ndarray:
    """Beat number of each tracked beat: each interval counts as its rounded number of median intervals.

    Rounding every time against the median interval would let a small error
    in the median slip the numbering after a hundred beats; counting interval
    by interval keeps it right as long as each interval rounds right.
    """
    ibi = np.diff(t)
    step = float(np.median(ibi))
    counts = np.maximum(1.0, np.round(ibi / step))
    return np.concatenate(([0.0], np.cumsum(counts)))


def _steady_grid(times: np.ndarray, hint: float | None) -> tuple[float, float] | None:
    """(first beat, seconds per beat) when the beats hold one tempo, else None."""
    t = np.asarray(times, dtype=float)
    if len(t) < 8:
        return None
    k = _beat_numbers(t)
    a, b = float(t[0]), float(np.median(np.diff(t)))
    for _ in range(3):
        b, a = (float(v) for v in np.polyfit(k, t, 1))
        res = t - (a + b * k)
        keep = np.abs(res) < 0.12 * b
        if keep.sum() < 8:
            return None
        b, a = (float(v) for v in np.polyfit(k[keep], t[keep], 1))
        k = np.round((t - a) / b)
    if hint and abs(60.0 / b / hint - 1.0) < 0.004:
        b_hint = 60.0 / hint
        a_hint = float(np.median(t - b_hint * np.round((t - a) / b_hint)))
        res_free = np.abs(t - (a + b * np.round((t - a) / b)))
        res_hint = np.abs(t - (a_hint + b_hint * np.round((t - a_hint) / b_hint)))
        if np.median(res_hint) <= 1.5 * np.median(res_free) + 0.004:
            a, b = a_hint, b_hint
    res = np.abs(t - (a + b * np.round((t - a) / b)))
    if np.median(res) > 0.02 or np.mean(res < 0.045) < 0.85:
        return None
    return a, b


def _audible_span(x: np.ndarray) -> tuple[float, float]:
    """Seconds from the first to the last 0.1 s stretch above 1 % of the loudest one."""
    hop = SR // 10
    n = len(x) // hop
    if n < 2:
        return 0.0, len(x) / float(SR)
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    loud = np.flatnonzero(rms > 0.01 * rms.max())
    if not len(loud):
        return 0.0, len(x) / float(SR)
    return int(loud[0]) * hop / float(SR), (int(loud[-1]) + 1) * hop / float(SR)


def _find_bars(energy: np.ndarray) -> int | None:
    """Which beat starts the bar, 0 to 3, from where the track changes level. None when it never does."""
    e = np.asarray(energy, dtype=float)
    if len(e) < 40:
        return None
    change = np.zeros(len(e))
    for k in range(4, len(e) - 4):
        change[k] = abs(e[k : k + 4].mean() - e[k - 4 : k].mean())
    peaks = np.zeros(len(e))
    for k in range(4, len(e) - 4):
        if change[k] >= 0.05 and change[k] == float(np.max(change[max(k - 3, 0) : k + 4])):
            peaks[k] = change[k]
    total = peaks.sum()
    if total < 1e-6:
        return None
    for phrase in (32, 16, 8, 4):
        sums = np.array([peaks[p::phrase].sum() for p in range(phrase)])
        best = int(np.argmax(sums))
        if sums[best] / total >= max(4.0 / phrase, 0.3):
            return best % METER
    return None


def _accent_phase(attack: np.ndarray) -> int | None:
    """Which beat of four hits hardest (attack level), when one stands 15 % above the rest."""
    s = np.asarray(attack, dtype=float)
    if len(s) < 2 * METER:
        return None
    means = np.array([s[p::METER].mean() for p in range(METER)])
    best = int(np.argmax(means))
    others = np.delete(means, best)
    if others.max() <= 0 or means[best] >= 1.15 * others.max():
        return best
    return None


def _loud_sections(
    times: np.ndarray, energy: np.ndarray, phase: int, beat_s: float, x: np.ndarray
) -> list[LoudSection]:
    """Stretches of whole bars where the track is loud, when the track also has quiet bars."""
    starts = list(range(phase, len(energy) - (METER - 1), METER))
    if len(starts) < 4:
        return []
    bar_energy = np.array([energy[k : k + METER].mean() for k in starts])
    cut = 0.6 * np.percentile(bar_energy, 90)
    level = (bar_energy >= cut).astype(int)
    for i in range(1, len(level) - 1):
        if level[i - 1] == level[i + 1] != level[i]:
            level[i] = level[i - 1]
    if level.min() == level.max():
        return []
    out: list[LoudSection] = []
    i = 0
    while i < len(level):
        j = i
        while j + 1 < len(level) and level[j + 1] == level[i]:
            j += 1
        if level[i]:
            start = float(times[starts[i]])
            end = min(float(times[starts[j]]) + METER * beat_s, len(x) / float(SR))
            a, b = int(start * SR), max(int(end * SR), int(start * SR) + 1)
            seg = x[a:b].astype(np.float64)
            rms = float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
            out.append(
                LoudSection(
                    start=round(start, 3),
                    end=round(end, 3),
                    rms_db=round(20.0 * math.log10(rms), 1) if rms > 0 else -120.0,
                )
            )
        i = j + 1
    return out


def _confidence(times: np.ndarray) -> float:
    """Share of beat intervals within 5 % of the median of the nine intervals around them."""
    ibi = np.diff(np.asarray(times, dtype=float))
    if len(ibi) < 2:
        return 0.0
    half = 4
    padded = np.concatenate((np.full(half, ibi[0]), ibi, np.full(half, ibi[-1])))
    med = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)
    return round(float(np.mean(np.abs(ibi - med) <= 0.05 * med)), 3)


def _analyze(
    track: Path,
    *,
    source: str,
    sha256: str | None,
    snap: bool | None,
    progress: Progress | None = None,
    check: Callable[[], None] | None = None,
) -> BeatGrid:
    def step(done: float, message: str) -> None:
        if check is not None:
            check()
        if progress is not None:
            progress(done, 4.0, message)

    x = decode_mono(track, sample_rate=SR)
    duration = len(x) / float(SR)
    if not len(x) or float(np.abs(x).max()) == 0.0:
        raise ToolError(
            f"{track.name} holds no sound, so it has no beats",
            code="no_beats",
            fix="pass a music track with a steady beat",
        )
    step(1.0, "decoded")
    hint = _bpm_hint(track)
    env = _onset_envelope(x)
    step(2.0, "onset envelope")
    period = _tempo_period(env, hint)
    frames, _ = _track_beats(env, period)
    raw = (frames + 1) * HOP / float(SR) + NFFT / (2.0 * SR) + LEAD
    step(3.0, "beats tracked")
    if len(raw) < 4:
        raise ToolError(
            f"found {len(raw)} beats in {duration:.2f} s of {track.name}; a beat grid needs at least 4",
            code="no_beats",
            fix="pass a music track with a steady beat, at least 4 beats long",
        )
    confidence = _confidence(raw)
    span = min(8, len(raw) - 1)
    beat_s = float(np.median(raw[span:] - raw[:-span]) / span)
    line: tuple[float, float] | None = None
    if snap is None:
        line = _steady_grid(raw, hint)
    elif snap:
        line = _steady_grid(raw, hint) or _fit_line(raw)
    times: np.ndarray = raw
    if line is not None:
        first, beat_s = line
        audible_start, audible_end = _audible_span(x)
        earliest = max(0.0, audible_start - 0.5 * beat_s)
        first -= math.floor((first - earliest) / beat_s) * beat_s
        if first < 0:
            first += beat_s
        count = int((audible_end - first) / beat_s) + 1
        times = first + beat_s * np.arange(max(count, 1))
    bounds = np.append(times, times[-1] + beat_s)
    energy = np.array(
        [
            float(np.sqrt(np.mean(x[int(a * SR) : max(int(b * SR), int(a * SR) + 1)] ** 2)))
            if int(a * SR) < len(x)
            else 0.0
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
    )
    energy = energy / (energy.max() + 1e-9)
    phase = _find_bars(energy)
    if phase is None:
        attack = np.array(
            [
                float(
                    np.sqrt(
                        np.mean(
                            x[int(t * SR) : max(int((t + beat_s / 4) * SR), int(t * SR) + 1)] ** 2
                        )
                    )
                )
                if int(t * SR) < len(x)
                else 0.0
                for t in times
            ]
        )
        phase = _accent_phase(attack)
    sections = _loud_sections(times, energy, phase if phase is not None else 0, beat_s, x)
    beats = [round(float(t), 4) for t in times]
    grid = BeatGrid(
        source=source,
        sha256=sha256,
        duration_s=round(duration, 3),
        bpm=round(60.0 / beat_s, 2),
        first_beat_s=beats[0],
        period_s=round(beat_s, 6),
        meter=METER,
        beats=beats,
        downbeats=beats[phase::METER] if phase is not None else [],
        snapped=line is not None,
        confidence=confidence,
        loud_sections=sections,
    )
    step(4.0, "grid built")
    return grid.model_copy(update={"summary": summarize(grid)})


# ---------------------------------------------------------------- summary and click


def summarize(grid: BeatGrid) -> str:
    """At most ten lines for a brief: tempo, the beat formula, bars and loud sections."""
    bar = grid.bar_length_s
    lines = [
        f"{grid.bpm:g} BPM: one beat is {grid.period_s:.4f} s, {grid.meter} beats to the bar, one bar is {bar:.3f} s."
    ]
    if grid.snapped:
        lines.append(
            f"The tempo is steady: beat k is at {grid.first_beat_s:.3f} + k * {grid.period_s:.5f} s, k from 0."
        )
    else:
        conf = "" if grid.confidence is None else f" (regularity {grid.confidence:.2f})"
        lines.append(f"The tempo moves{conf}: take beat times from the beats file.")
    if grid.beats:
        lines.append(
            f"{len(grid.beats)} beats from {grid.beats[0]:.3f} s to {grid.beats[-1]:.3f} s of a {grid.duration_s:.2f} s track."
        )
    if grid.downbeats:
        first_bar = _index_of(grid.beats, grid.downbeats[0])
        lines.append(
            f"Bars start on beat {first_bar} ({grid.downbeats[0]:.3f} s) and every {grid.meter} beats after it."
        )
    else:
        lines.append("Bar starts are not marked: no level change or accent places them.")
    room = SUMMARY_LINES - len(lines)
    sections = list(grid.loud_sections)
    shown = sections if len(sections) <= room else sections[: room - 1]
    for sec in shown:
        bars = max(1, round((sec.end - sec.start) / bar)) if bar > 0 else 0
        lines.append(
            f"Loud {sec.start:.2f} to {sec.end:.2f} s: {bars} bars from beat "
            f"{_index_of(grid.beats, sec.start)}, {sec.rms_db:.1f} dBFS."
        )
    if len(shown) < len(sections):
        lines.append(f"{len(sections) - len(shown)} more loud sections are in the beats file.")
    return "\n".join(lines)


def _index_of(beats: list[float], t: float) -> int:
    if not beats:
        return 0
    return int(np.argmin(np.abs(np.asarray(beats) - t)))


def write_click(track: Path, grid: BeatGrid, out: Path, *, config: Config | None = None) -> Path:
    """Write the track with a 30 ms tone on every beat: 1.5 kHz, and 2.2 kHz on bar starts.

    The music is lowered 4 dB under the tones. ``out`` ending in ``.wav``
    gets 16-bit PCM; any other extension is encoded by ffmpeg (``.m4a`` as
    AAC at 160 kbit/s with ffmpeg's fast coder, about 3.5 times quicker than
    its default and plenty for checking timing by ear). The file is written
    to an unguessable temporary name and renamed onto ``out``, never through
    a link; with ``config``, ``out`` must be inside the write roots. Returns
    ``out``.
    """
    x = decode_mono(track, sample_rate=CLICK_RATE).astype(np.float64) * 10 ** (-4 / 20)
    n_blip = int(0.03 * CLICK_RATE)
    ramp = np.hanning(n_blip)
    t = np.arange(n_blip) / CLICK_RATE
    beat_blip = np.sin(2 * np.pi * 1500 * t) * ramp * 0.6
    bar_blip = np.sin(2 * np.pi * 2200 * t) * ramp * 0.7
    bars = {round(b, 4) for b in grid.downbeats}
    for b in grid.beats:
        i = int(round(b * CLICK_RATE))
        if i >= len(x) or i < 0:
            continue
        j = min(len(x), i + n_blip)
        blip = bar_blip if round(b, 4) in bars else beat_blip
        x[i:j] += blip[: j - i]
    pcm = np.clip(x, -1.0, 1.0)
    out = Path(out)
    _files.make_dirs(out.parent, config=config)
    if out.suffix.lower() == ".wav":
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(CLICK_RATE)
            w.writeframes((pcm * 32767).astype("<i2").tobytes())
        _files.write_bytes(out, buffer.getvalue(), config=config)
        return out
    try:
        with _files.staged_arg(out, config=config) as tmp:
            args: list[ff.Arg] = [
                "-y",
                "-f",
                "f32le",
                "-ar",
                str(CLICK_RATE),
                "-ac",
                "1",
                "-i",
                "pipe:0",
            ]
            if out.suffix.lower() in (".m4a", ".mp4", ".aac"):
                args += ["-c:a", "aac", "-aac_coder", "fast", "-b:a", "160k"]
            args += ["-map_metadata", "-1", tmp]
            ff.run_ffmpeg(args, stdin=pcm.astype("<f4").tobytes(), timeout_s=600.0)
            if os.fstat(tmp.fd).st_size == 0:
                raise ToolError(f"the click track {out.name} came out empty", code="click_failed")
    except PathRefused as exc:
        # Two calls that make the same click track at once (two renders of
        # one edit) each move their file onto ``out``; the one that finds the
        # other's file there is refused. The other call's bytes are the same
        # track, so a regular file at ``out`` is the answer.
        if exc.code != "link_in_the_way" or _files.readable(out, config) is None:
            raise
    return out


# ---------------------------------------------------------------- loading and caching


def load_beats(path: Path, *, config: Config | None = None) -> BeatGrid:
    """Read a ``beats/1`` file. ``NotFound`` when it is missing, ``InvalidInput`` when it is not beats/1.

    With ``config`` the file must be inside the read roots; it is opened
    without following a link.
    """
    p = Path(path)
    try:
        raw = _files.read_bytes(p, config=config)
    except NotFound:
        raise NotFound(
            f"no beats file at {short_path(os.fspath(p))}", fix="pass the path of a beats/1 file"
        ) from None
    try:
        return BeatGrid.from_json(raw)
    except ValidationError as exc:
        errs = exc.errors()
        where = "/" + "/".join(str(part) for part in errs[0]["loc"]) if errs else "/"
        why = errs[0]["msg"] if errs else "does not match"
        raise InvalidInput(
            f"{p.name} is not a beats/1 file: {where} {why}",
            fix='a JSON object with "schema": "beats/1", source, duration_s, bpm, first_beat_s, period_s and beats',
        ) from None


def _fingerprint(track: Path, config: Config) -> tuple[str | None, dict[str, Any]]:
    """The track's sha256 (when it can be had) and the values the cache entry is keyed on."""
    try:
        probe = importlib.import_module("cutscene.core.probe")
    except ImportError:
        probe = None
    file_fingerprint = getattr(probe, "file_fingerprint", None) if probe is not None else None
    real = config.resolve_read(track, kind="file")
    st = real.stat()
    if file_fingerprint is not None:
        digest, kind = file_fingerprint(real, config)
        return digest, {"sha256": digest, "hash_kind": kind}
    if st.st_size <= _HASH_LIMIT:
        digest = _files.sha256_of(real, config=config)
        return digest, {"sha256": digest, "hash_kind": "full"}
    return None, {"path": str(real), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _read_key(path: Path, config: Config) -> dict[str, Any] | None:
    try:
        data = json.loads(config.read_bytes(path, limit=1 << 20))
    except (OSError, ValueError, CutsceneError):
        return None
    return data if isinstance(data, dict) else None


def _nonempty_file(path: Path) -> bool:
    """True for a regular file (not a link) with at least one byte."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def beat_grid_entry(
    track: Path,
    *,
    config: Config,
    snap: bool | None = None,
    click: bool = True,
    use_cache: bool = True,
    progress: Progress | None = None,
    check: Callable[[], None] | None = None,
) -> tuple[BeatGrid, Path, Path | None, bool]:
    """:func:`beat_grid` plus where it is stored: (grid, beats/1 file, click track or None, cached)."""
    path = Path(track)
    if not path.is_file():
        raise NotFound(f"no file at {os.fspath(path)}", fix="pass the path of a music file")
    sha, keyed_on = _fingerprint(path, config)
    keyed_on = {**keyed_on, "snap": snap, "version": MODULE_CACHE_VERSION}
    key = cache_key(*(f"{k}={keyed_on[k]}" for k in sorted(keyed_on)))
    grid_path = config.cache_path("beats", key, ".json")
    key_path = config.cache_path("beats", key, ".key.json")
    click_path = config.cache_path("beats", key, ".click.m4a")
    source = config.display_path(path)
    grid: BeatGrid | None = None
    cached = False
    if use_cache and grid_path.is_file() and _read_key(key_path, config) == keyed_on:
        try:
            grid = load_beats(grid_path, config=config)
            cached = True
        except (InvalidInput, NotFound, PathRefused):
            grid = None
    if grid is None:
        grid = _analyze(
            config.recheck(path),
            source=source,
            sha256=sha,
            snap=snap,
            progress=progress,
            check=check,
        )
        config.write_text(grid_path, grid.to_json())
        config.write_text(key_path, json.dumps(keyed_on, sort_keys=True) + "\n")
    elif grid.source != source:
        grid = grid.model_copy(update={"source": source})
    click_out: Path | None = None
    if click:
        if not (use_cache and cached and _nonempty_file(click_path)):
            if check is not None:
                check()
            write_click(config.recheck(path), grid, click_path, config=config)
        click_out = click_path
    return grid, grid_path, click_out, cached


def beat_grid(
    track: Path,
    *,
    config: Config,
    snap: bool | None = None,
    click: bool = True,
    use_cache: bool = True,
) -> BeatGrid:
    """The beats of one music track (``beats/1``), from the cache when the track was analyzed before.

    ``snap`` true fits the beats to a straight line, false keeps the tracked
    times, and None snaps when the tracked beats already sit on one line.
    ``click`` writes the click track into the cache beside the grid.
    ``track`` is a real path; callers resolve it against the roots first.
    """
    grid, _, _, _ = beat_grid_entry(
        track, config=config, snap=snap, click=click, use_cache=use_cache
    )
    return grid


# ---------------------------------------------------------------- the tool


@tool(name="beat_grid")
def beat_grid_tool(args: BeatGridInput, ctx: ToolContext) -> ToolResult[BeatGridOutput]:
    """Find a music track's tempo and beat times; the beats file and the click track go to the cache."""
    path = ctx.config.resolve_read(args.track, kind="file")
    grid, grid_path, click_path, cached = beat_grid_entry(
        path, config=ctx.config, progress=ctx.report, check=ctx.check_cancelled
    )
    warnings: list[str] = []
    if not grid.snapped and grid.confidence is not None and grid.confidence < LOW_CONFIDENCE:
        warnings.append(
            f"the beats are irregular (regularity {grid.confidence:.2f} of 1); "
            "listen to the click track before cutting on them"
        )
    result = BeatGridOutput(
        beats=ctx.config.display_path(grid_path),
        bpm=grid.bpm,
        first_beat_s=grid.first_beat_s,
        period_s=grid.period_s,
        bar_length_s=round(grid.bar_length_s, 4),
        beat_count=len(grid.beats),
        summary=grid.summary,
        click=ctx.config.display_path(click_path) if click_path is not None else None,
        cached=cached,
    )
    return ToolResult(result=result, warnings=warnings)

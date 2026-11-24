"""Decode audio, measure loudness, find clipping, and gate speech by energy.

Every function here works on decoded samples or on one file's first audio
stream (``0:a:0``). Decoding goes through ``cutscene.core.ffmpeg`` with an
argument list; analysis is numpy only.

Public functions:

- :func:`decode_mono` and :func:`decode_stereo` give float32 samples at a
  chosen rate. Speech recognition (M2), the beat tracker and the checks (M8)
  read audio through them.
- :func:`measure_loudness` runs ffmpeg's ``ebur128`` filter once for
  integrated loudness, loudness range, true peak and sample peak (M1, M5, M7,
  M8, M10).
- :func:`detect_clipping` counts full-scale samples and flat-topped crests,
  including crests held flat below full scale, which a peak meter passes.
  :func:`flat_top_runs` lists the crests with their times.
- :func:`short_term_rms`, :func:`speech_regions` and :func:`high_band_energy`
  are the level measurements the transcriber (M2), the mixer (M7) and the
  checks (M8) share. :func:`speech_regions` is the one energy gate.

Levels are in dBFS where a full-scale square wave reads 0 and a full-scale
sine reads -3.01.

Error codes: ``no_audio`` (invalid input: the file has no audio stream),
``not_found`` (the file does not exist), ``ffmpeg_failed`` (ffmpeg could not
decode the file), ``invalid_input`` (an argument out of range).
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.audio import ClippingReport, LoudnessReport
from cutscene.schemas.base import Model, unit

__all__ = [
    "FULL_SCALE",
    "SILENCE_FLOOR_DB",
    "SPEECH_REGIONS_ERROR_S",
    "FlatTop",
    "decode_mono",
    "decode_stereo",
    "detect_clipping",
    "flat_top_runs",
    "high_band_energy",
    "measure_loudness",
    "short_term_rms",
    "speech_regions",
]

FULL_SCALE = 32767.0 / 32768.0
"""Magnitude at or beyond which a decoded sample counts as full scale (32767 of 32768 at 16 bits)."""

SILENCE_FLOOR_DB = -70.0
"""The speech gate's floor when the only quiet frames are digital silence."""

_LOUDNESS_TIMEOUT_S = 3600.0
_DECODE_TIMEOUT_S = 3600.0

# Flat-top detector. A crest is a run of samples that all sit within _CREST_TOL
# of the +-10 ms local extreme, at 60 % or more of the +-0.75 s envelope and
# above -42 dBFS. It is clipped when a cubic through 3 samples on each flank
# predicts a peak at least 6 % above the run's level. These values come from
# an earlier detector validated on finished talking-head videos, lavalier
# recordings and AAC controls; detect_clipping's docstring gives this port's
# own measurements.
_CREST_TOL = 0.03
_ENV_FRAC = 0.60
_FLOOR_DB = -42.0
_FLANK = 3
_OVERSHOOT = 1.06
_CLUSTER_WIN_S = 0.10
_CLUSTER_MIN = 3
_CEIL_DB = 0.6
_CEIL_SHARE = 0.6
_PIN_RATIO = 0.5
_LONE_RUN = 8
_FIT_POINTS = 64

# Low-frequency bursts (plosives): 10 ms frames whose 20 to 150 Hz energy jumps
# 12 dB over its +-0.5 s median, holds half the frame's energy, is above
# -40 dB, and lasts at most 0.25 s.
_LF_HOP_S = 0.010
_LF_JUMP_DB = 12.0
_LF_SHARE = 0.5
_LF_MIN_DB = -40.0
_LF_MAX_S = 0.25
_LF_MEDIAN_FRAMES = 101
_LF_GUARD_S = 0.020

_NO_AUDIO = re.compile(
    r"matches no streams|does not contain any stream|Output file .* does not contain any stream",
    re.IGNORECASE,
)
_MISSING = re.compile(r"No such file or directory", re.IGNORECASE)


class FlatTop(Model):
    """One crest the clipping detector found, in one channel or in the mono mix."""

    at_s: float = Field(ge=0.0, description="Start of the run.", json_schema_extra=unit("seconds"))
    samples: int = Field(ge=1, description="Length of the run.", json_schema_extra=unit("samples"))
    level_db: float = Field(
        description="Mean level of the run.", examples=[-4.9], json_schema_extra=unit("dBFS")
    )
    overshoot_db: float = Field(
        ge=0.0,
        description="How far above the run a cubic through its flanks puts the crest.",
        json_schema_extra=unit("dB"),
    )
    channel: int | None = Field(
        default=None,
        description="Channel index from 0, or None for the mono mix (a plosive crest) or for a run found in every channel.",
    )
    kind: Literal["exact", "pinned", "plosive"] = Field(
        description="exact: every sample in the run has one value. pinned: three or more clipped crests share one ceiling within 0.1 s. plosive: a clipped crest of 8 or more samples inside a low-frequency burst of at most 0.25 s (a plosive, or a kick drum in music)."
    )


# ---------------------------------------------------------------- decoding


def _input_args(path: ff.Arg) -> list[ff.Arg]:
    return ["-i", path]


def _bind(args: Sequence[ff.Arg], path: ff.Arg, arg: ff.FileArg) -> list[ff.Arg]:
    """``args`` with ``path`` replaced by the file opened for it."""
    return [arg if a is path else a for a in args]


def _display(path: ff.Arg) -> str:
    return path.display if isinstance(path, ff.FileArg) else os.fspath(path)


def _exists(path: ff.Arg) -> bool:
    return isinstance(path, ff.FileArg) or Path(path).exists()


def _run_decode(path: ff.Arg, args: list[ff.Arg]) -> bytes:
    """Run one ffmpeg decode and map its failures to cutscene errors.

    The file is handed to ffmpeg by descriptor (:func:`cutscene.core.ffmpeg.opened`).
    """
    if not _exists(path):
        raise NotFound(f"no file at {os.fspath(path)}", fix="pass the path of an existing file")
    try:
        with ff.opened(path) as arg:
            res = ff.run_ffmpeg(_bind(args, path, arg), timeout_s=_DECODE_TIMEOUT_S)
    except ff.FFmpegTimeout:
        raise
    except ff.FFmpegError as exc:
        _raise_decode_error(path, exc)
        raise
    return res.stdout


def _raise_decode_error(path: ff.Arg, exc: ff.FFmpegError) -> None:
    if _NO_AUDIO.search(exc.stderr):
        raise InvalidInput(
            f"{Path(_display(path)).name} has no audio stream",
            code="no_audio",
            fix="pass a file that holds audio, for example a WAV, MP3, M4A or a video with sound",
        ) from None
    if _MISSING.search(exc.stderr):
        raise NotFound(
            f"no file at {_display(path)}", fix="pass the path of an existing file"
        ) from None


def _decode(
    path: ff.Arg,
    *,
    sample_rate: int | None,
    channels: int | None,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> np.ndarray:
    args: list[ff.Arg] = []
    if start_s is not None:
        if start_s < 0:
            raise InvalidInput(f"start_s is {start_s}; it must be 0 or more", fix="start_s: 0")
        args += ["-ss", f"{start_s:.6f}"]
    if duration_s is not None:
        if duration_s <= 0:
            raise InvalidInput(
                f"duration_s is {duration_s}; it must be above 0", fix="duration_s: 1.0"
            )
        args += ["-t", f"{duration_s:.6f}"]
    args += _input_args(path)
    args += ["-map", "0:a:0", "-vn", "-sn", "-dn"]
    if channels is not None:
        args += ["-ac", str(channels)]
    if sample_rate is not None:
        args += ["-ar", str(sample_rate)]
    args += ["-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"]
    raw = _run_decode(path, args)
    return np.frombuffer(raw, dtype="<f4")


def _check_rate(sample_rate: int) -> None:
    if not 1000 <= sample_rate <= 384000:
        raise InvalidInput(
            f"sample_rate is {sample_rate}; it must be from 1000 to 384000",
            fix="sample_rate: 48000",
        )


def decode_mono(
    path: Path,
    *,
    sample_rate: int = 48000,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> np.ndarray:
    """The first audio stream as mono float32 samples in [-1, 1].

    ffmpeg downmixes the channels (``-ac 1``) and resamples to
    ``sample_rate``. ``start_s`` and ``duration_s`` read a part of the file.
    Samples beyond full scale, which lossy decoders can produce, are clipped
    to [-1, 1]; :func:`detect_clipping` reads the unclipped values. A file with
    no audio raises ``InvalidInput(code="no_audio")``.
    """
    _check_rate(sample_rate)
    x = _decode(path, sample_rate=sample_rate, channels=1, start_s=start_s, duration_s=duration_s)
    return np.asarray(np.clip(x, -1.0, 1.0), dtype=np.float32)


def decode_stereo(path: Path, *, sample_rate: int = 48000) -> np.ndarray:
    """The first audio stream as float32 samples of shape (n, 2) in [-1, 1].

    A mono file is copied to both channels; more than two channels are
    downmixed by ffmpeg.
    """
    _check_rate(sample_rate)
    x = _decode(path, sample_rate=sample_rate, channels=2)
    x = x[: len(x) - len(x) % 2].reshape(-1, 2)
    return np.asarray(np.clip(x, -1.0, 1.0), dtype=np.float32)


def _native(path: Path) -> tuple[np.ndarray, int]:
    """The first audio stream at its own rate and channel count, unclipped: (samples (n, ch), rate)."""
    if not _exists(path):
        raise NotFound(f"no file at {os.fspath(path)}", fix="pass the path of an existing file")
    with ff.opened(path) as arg:
        info = ff.run_ffprobe_json(
            ["-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate", arg]
        )
    streams = info.get("streams") or []
    if not streams:
        raise InvalidInput(
            f"{Path(_display(path)).name} has no audio stream",
            code="no_audio",
            fix="pass a file that holds audio, for example a WAV, MP3, M4A or a video with sound",
        )
    channels = int(streams[0].get("channels") or 1)
    rate = int(streams[0].get("sample_rate") or 48000)
    x = _decode(path, sample_rate=None, channels=channels)
    x = x[: len(x) - len(x) % channels].reshape(-1, channels)
    return x, rate


# ---------------------------------------------------------------- loudness

_SUMMARY_FIELDS = {
    "integrated": re.compile(r"I:\s+(-?[0-9.]+|-?inf|nan)\s+LUFS"),
    "lra": re.compile(r"LRA:\s+(-?[0-9.]+|-?inf|nan)\s+LU\b"),
    "sample_peak": re.compile(r"Sample peak:\s*\n\s*Peak:\s+(-?[0-9.]+|-?inf|nan)\s+dBFS"),
    "true_peak": re.compile(r"True peak:\s*\n\s*Peak:\s+(-?[0-9.]+|-?inf|nan)\s+dBFS"),
}
_TIME = re.compile(r"time=\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_EMPTY_OUTPUT = re.compile(r"Output file is empty, nothing was encoded")


def _summary_value(text: str, name: str) -> float | None:
    m = _SUMMARY_FIELDS[name].search(text)
    if m is None:
        return None
    value = float(m.group(1))
    return value if math.isfinite(value) else None


def measure_loudness(path: ff.Arg) -> LoudnessReport:
    """Integrated loudness, loudness range, true peak and sample peak of the first audio stream.

    One ``ffmpeg -af ebur128=peak=sample+true`` run reads the whole stream.
    True peak is measured on 4x oversampled audio. A stream whose sample peak
    is minus infinity holds only zeros: ``digital_silence`` is then true and
    the four numbers are None. A stream with no samples at all is reported
    the same way, with ``duration_s`` 0. Integrated loudness and loudness range are None
    when the audio is too quiet or too short to gate (ebur128 reports
    -70 LUFS). ``duration_s`` is the length ffmpeg read, to 10 ms.
    """
    args = [
        "-nostats",
        *_input_args(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        "ebur128=peak=sample+true:framelog=quiet",
        "-f",
        "null",
        "-",
    ]
    if not _exists(path):
        raise NotFound(f"no file at {os.fspath(path)}", fix="pass the path of an existing file")
    try:
        with ff.opened(path) as arg:
            res = ff.run_ffmpeg(_bind(args, path, arg), quiet=False, timeout_s=_LOUDNESS_TIMEOUT_S)
    except ff.FFmpegTimeout:
        raise
    except ff.FFmpegError as exc:
        _raise_decode_error(path, exc)
        raise
    text = res.stderr
    at = text.rfind("Summary:")
    summary = text[at:] if at >= 0 else ""
    sample_peak = _summary_value(summary, "sample_peak")
    true_peak = _summary_value(summary, "true_peak")
    integrated = _summary_value(summary, "integrated")
    lra = _summary_value(summary, "lra")
    times = _TIME.findall(text)
    if times:
        h, m, s = times[-1]
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    else:
        duration = _stream_duration(path)
    # A stream with no samples at all: ebur128 still prints a summary, with
    # both peaks at 0.0 dBFS, which would read as a full-scale file.
    empty = _EMPTY_OUTPUT.search(text) is not None
    silent = at >= 0 and (sample_peak is None or empty)
    if silent:
        sample_peak = None
        integrated = lra = true_peak = None
    elif integrated is not None and integrated <= -70.0:
        integrated = None
        lra = None
    return LoudnessReport(
        path=_display(path),
        duration_s=round(max(duration, 0.0), 3),
        integrated_lufs=None if integrated is None else round(integrated, 2),
        loudness_range_lu=None if lra is None else round(lra, 2),
        true_peak_db=None if true_peak is None else round(true_peak, 2),
        sample_peak_db=None if sample_peak is None else round(sample_peak, 2),
        digital_silence=silent,
    )


def _stream_duration(path: ff.Arg) -> float:
    with ff.opened(path) as arg:
        info = ff.run_ffprobe_json(
            ["-select_streams", "a:0", "-show_entries", "stream=duration:format=duration", arg]
        )
    for item in [*(info.get("streams") or []), info.get("format") or {}]:
        value = item.get("duration")
        if value not in (None, "N/A"):
            return float(value)
    return 0.0


# ---------------------------------------------------------------- filters and windows


def _running_max(x: np.ndarray, size: int) -> np.ndarray:
    """Maximum over a centered window of ``size`` samples (odd), edges padded with the edge value.

    The van Herk and Gil-Werman method: two passes of block-wise running
    maxima, so the cost does not grow with ``size``.
    """
    n = len(x)
    if n == 0:
        return np.array(x, copy=True)
    # A window wider than the signal sees every sample, as a window of 2n + 1 does.
    size = min(max(1, int(size) | 1), 2 * n + 1)
    if size == 1:
        return np.array(x, copy=True)
    half = size // 2
    padded = np.concatenate((np.full(half, x[0]), x, np.full(half, x[-1])))
    total = len(padded)
    blocks = -(-total // size)
    fill = blocks * size - total
    work = np.concatenate((padded, np.full(fill, padded[-1]))).reshape(blocks, size)
    forward = np.maximum.accumulate(work, axis=1).ravel()
    backward = np.maximum.accumulate(work[:, ::-1], axis=1)[:, ::-1].ravel()
    idx = np.arange(n)
    return np.maximum(backward[idx], forward[idx + size - 1])


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of every run of True."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _lowpass_taps(cutoff_hz: float, sample_rate: float, transition_hz: float) -> np.ndarray:
    """A linear-phase low-pass FIR (Blackman-windowed sinc) with unity gain at 0 Hz."""
    n = int(math.ceil(5.5 * sample_rate / max(transition_hz, 1.0))) | 1
    m = np.arange(n) - (n - 1) / 2.0
    fc = cutoff_hz / sample_rate
    h = 2.0 * fc * np.sinc(2.0 * fc * m) * np.blackman(n)
    return np.asarray(h / h.sum(), dtype=np.float64)


def _highpass_taps(cutoff_hz: float, sample_rate: float, transition_hz: float) -> np.ndarray:
    """A linear-phase high-pass FIR: a unit impulse minus the matching low-pass."""
    h = -_lowpass_taps(cutoff_hz, sample_rate, transition_hz)
    h[(len(h) - 1) // 2] += 1.0
    return h


def _fir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Filter ``x`` with the symmetric FIR ``h`` by FFT overlap-add, with the delay removed (zero phase)."""
    n, taps = len(x), len(h)
    if n == 0:
        return np.zeros(0)
    nfft = 1 << max(16, int(math.ceil(math.log2(4 * taps))))
    block = nfft - taps + 1
    spectrum = np.fft.rfft(h, nfft)
    out = np.zeros(n + taps - 1)
    xs = np.asarray(x, dtype=np.float64)
    for i in range(0, n, block):
        seg = xs[i : i + block]
        y = np.fft.irfft(np.fft.rfft(seg, nfft) * spectrum, nfft)[: len(seg) + taps - 1]
        out[i : i + len(y)] += y
    delay = (taps - 1) // 2
    return out[delay : delay + n]


def _frame_energy(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Mean square of ``x`` over frames that begin at ``starts`` (sorted) and end at the next start."""
    sq = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
    ends = np.append(starts[1:], len(x))
    lengths = np.maximum(ends - starts, 1)
    return np.asarray((sq[ends] - sq[starts]) / lengths, dtype=np.float64)


def _db(power: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.asarray(10.0 * np.log10(power), dtype=np.float64)


# ---------------------------------------------------------------- level measurements


def short_term_rms(
    samples: np.ndarray, sample_rate: int, *, window_s: float = 0.4, hop_s: float = 0.1
) -> np.ndarray:
    """RMS level in dBFS every ``hop_s`` seconds; minus infinity where the window is digital silence.

    Value ``k`` is the RMS of the ``window_s`` window centered on
    ``k * hop_s`` seconds, cut at the ends of the signal, for ``k`` from 0
    while ``k * hop_s`` is inside the signal. Multi-channel input (shape
    (n, channels)) is averaged to mono first.
    """
    x = _as_mono(samples)
    _check_analysis_rate(sample_rate)
    if window_s <= 0 or hop_s <= 0:
        raise InvalidInput(
            f"window_s {window_s} and hop_s {hop_s} must both be above 0",
            fix="window_s: 0.4, hop_s: 0.1",
        )
    n = len(x)
    if n == 0:
        return np.zeros(0)
    hop = hop_s * sample_rate
    half = window_s * sample_rate / 2.0
    count = int(math.floor((n - 1) / hop)) + 1
    centers = np.arange(count) * hop
    lo = np.clip(np.round(centers - half).astype(np.int64), 0, n)
    hi = np.clip(np.round(centers + half).astype(np.int64), 0, n)
    hi = np.maximum(hi, lo + 1)
    hi = np.minimum(hi, n)
    sq = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
    power = (sq[hi] - sq[lo]) / np.maximum(hi - lo, 1)
    power[power < 1e-20] = 0.0
    return _db(power)


def _check_analysis_rate(sample_rate: int) -> None:
    if not sample_rate > 0:
        raise InvalidInput(
            f"sample_rate is {sample_rate}; it must be above 0",
            fix="sample_rate: 48000, the rate the samples were decoded at",
        )


def _as_mono(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise InvalidInput(
            f"samples have shape {x.shape}; pass a 1-D array or an (n, channels) array",
            fix="samples: decode_mono(path)",
        )
    return np.asarray(x, dtype=np.float64)


def speech_regions(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_s: float = 0.02,
    floor_db: float | None = None,
) -> list[tuple[float, float]]:
    """Spans, in seconds, where the level stands above the noise floor: the one energy gate.

    Method. The signal's mean (any DC offset) is removed; it is not
    filtered further, because a filter's ringing would move the edges. Steady
    rumble or hiss raises the floor instead. Frames of ``frame_s`` seconds whose RMS level
    is at or above the floor are active, and each run of active frames is one
    region. Each region's edges are then refined to 0.5 ms with a 2 ms window,
    and regions shorter than 1.5 frames are dropped.

    The floor. With ``floor_db`` unset the floor is 12 dB above the quietest
    tenth of frames (their 10th percentile level), and never below -70 dBFS
    (``SILENCE_FLOOR_DB``). Frames under -70 dBFS (digital silence, a faded
    tail) count only when nothing audible is quiet: when the quietest tenth
    of the frames at or above -70 dBFS sits 12 dB or more under their loudest
    tenth, those frames are the noise floor (room tone, a music bed) and the
    floor is 12 dB above them; otherwise the audible frames are all foreground,
    the quietest tenth of every frame is used, and a file with silence
    between words gets the -70 dBFS floor.

    Measured error. On the generated set's ``audio/speech.wav`` (14 words,
    tone bursts with 2 ms ramps, times to the millisecond) every word is one
    region, each start 0.5 ms early and each end 1.0 ms late; through the
    ``talk`` clip's AAC track the starts are 0.5 to 2.0 ms early
    (``tests/core/test_loudness.py`` holds it within 20 ms).
    """
    x = _as_mono(samples)
    _check_analysis_rate(sample_rate)
    if frame_s <= 0:
        raise InvalidInput(f"frame_s is {frame_s}; it must be above 0", fix="frame_s: 0.02")
    n = len(x)
    frame = max(1, int(round(frame_s * sample_rate)))
    if n < frame:
        return []
    x = x - float(x.mean())
    starts = np.arange(0, n - frame + 1, frame)
    power = _frame_energy(x[: starts[-1] + frame], starts)
    power[power < 1e-20] = 0.0
    level = _db(power)
    floor = _speech_floor(level) if floor_db is None else float(floor_db)
    floor_power = 10.0 ** (floor / 10.0)
    run_starts, run_ends = _runs(level >= floor)
    if not len(run_starts):
        return []
    sq = np.concatenate(([0.0], np.cumsum(x**2)))
    half = max(1, int(round(0.001 * sample_rate)))
    step = max(1, int(round(0.0005 * sample_rate)))

    def fine_power(centers: np.ndarray) -> np.ndarray:
        lo = np.clip(centers - half, 0, n)
        hi = np.clip(centers + half, 0, n)
        return np.asarray((sq[hi] - sq[lo]) / np.maximum(hi - lo, 1), dtype=np.float64)

    out: list[tuple[float, float]] = []
    for rs, re_ in zip(run_starts, run_ends, strict=True):
        a, b = int(starts[rs]), int(starts[re_ - 1]) + frame
        lo_search = np.arange(max(0, a - frame), min(n, a + frame), step)
        hits = lo_search[fine_power(lo_search) >= floor_power]
        start = int(hits[0]) if len(hits) else a
        hi_search = np.arange(max(0, b - frame), min(n, b + frame), step)
        hits = hi_search[fine_power(hi_search) >= floor_power]
        end = int(hits[-1]) + step if len(hits) else b
        end = min(end, n)
        if end - start >= 1.5 * frame:
            out.append((round(start / sample_rate, 4), round(end / sample_rate, 4)))
    merged: list[tuple[float, float]] = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _speech_floor(level: np.ndarray) -> float:
    """The speech gate's default floor in dBFS from per-frame levels (see :func:`speech_regions`)."""
    finite = np.where(np.isfinite(level), level, -1000.0)
    audible = finite[finite >= SILENCE_FLOOR_DB]
    if len(audible) == 0:
        return SILENCE_FLOOR_DB
    quiet = float(np.percentile(audible, 10))
    loud = float(np.percentile(audible, 90))
    reference = quiet if loud - quiet >= 12.0 else float(np.percentile(finite, 10))
    return max(reference + 12.0, SILENCE_FLOOR_DB)


SPEECH_REGIONS_ERROR_S = 0.002
"""The energy gate's largest edge error measured on the generated set: 2.0 ms (see :func:`speech_regions`)."""


def high_band_energy(
    samples: np.ndarray, sample_rate: int, *, frame_s: float = 0.005, above_hz: float = 6000.0
) -> np.ndarray:
    """Level in dB of the content above ``above_hz``, per frame of ``frame_s`` seconds.

    A click or a hard join shows as a frame that stands well above its
    neighbors. The high-pass is a linear-phase FIR with a 1 kHz transition
    band, so a spike stays in the frame where it happens. Frame ``k`` covers
    ``[k * frame_s, (k + 1) * frame_s)``; digital silence reads minus infinity.
    """
    x = _as_mono(samples)
    _check_analysis_rate(sample_rate)
    if frame_s <= 0:
        raise InvalidInput(f"frame_s is {frame_s}; it must be above 0", fix="frame_s: 0.005")
    if not 0 < above_hz < sample_rate / 2:
        raise InvalidInput(
            f"above_hz is {above_hz}; at {sample_rate} Hz it must be between 0 and {sample_rate / 2:g}",
            fix=f"above_hz: {min(6000.0, sample_rate / 4):g}",
        )
    n = len(x)
    if n == 0:
        return np.zeros(0)
    transition = min(1000.0, above_hz / 2, (sample_rate / 2 - above_hz) / 2)
    hp = _fir(x, _highpass_taps(above_hz - transition / 2, sample_rate, transition))
    frame = max(1, int(round(frame_s * sample_rate)))
    starts = np.arange(0, n, frame)
    power = _frame_energy(hp, starts)
    power[power < 1e-20] = 0.0
    return _db(power)


# ---------------------------------------------------------------- clipping


@dataclass(frozen=True)
class _Crest:
    start: int
    end: int
    sign: int
    level: float
    overshoot: float
    exact: bool


def _crests(y: np.ndarray, sample_rate: int, min_run: int, *, exact: bool = False) -> list[_Crest]:
    """Plateau candidates and how far their flanks say the crest should have gone.

    With ``exact`` false a plateau is a run within ``_CREST_TOL`` of the local
    extreme, which tolerates a lossy decoder's ripple. With ``exact`` true it
    is a run of identical sample values that is the local extreme, which pins
    a lossless flat top to its own edges, so the flank test sees the slope
    the clip cut off rather than the rounded shoulders beside it.
    """
    n = len(y)
    if n < 2 * _FLANK + min_run:
        return []
    env_far = _running_max(np.abs(y), int(1.5 * sample_rate) | 1)
    floor = 10.0 ** (_FLOOR_DB / 20.0)
    near = int(0.02 * sample_rate) | 1
    out: list[_Crest] = []
    for sign in (1, -1):
        u = y if sign == 1 else -y
        env_near = _running_max(u, near)
        loud = (u >= _ENV_FRAC * env_far) & (u > floor)
        if exact:
            same = np.zeros(n, dtype=bool)
            same[1:] = u[1:] == u[:-1]
            st, en = _runs(same)
            st = st - 1
            top_ok = (u[st] >= env_near[st]) & loud[st]
            st, en = st[top_ok], en[top_ok]
        else:
            st, en = _runs((u >= (1.0 - _CREST_TOL) * env_near) & loud)
        length = en - st
        keep = (length >= min_run) & (st - _FLANK >= 0) & (en + _FLANK <= n)
        st, en, length = st[keep], en[keep], length[keep]
        if not len(st):
            continue
        csum = np.concatenate(([0.0], np.cumsum(u, dtype=np.float64)))
        level = (csum[en] - csum[st]) / length
        bounds = np.column_stack((st, en)).ravel()
        top = np.maximum.reduceat(u, bounds)[::2]
        bottom = np.minimum.reduceat(u, bounds)[::2]
        overshoot = _overshoot(u, st, en, level)
        for i in range(len(st)):
            out.append(
                _Crest(
                    start=int(st[i]),
                    end=int(en[i]),
                    sign=sign,
                    level=float(level[i]),
                    overshoot=float(overshoot[i]),
                    exact=bool(top[i] == bottom[i]),
                )
            )
    out.sort(key=lambda c: (c.start, c.sign))
    return out


def _overshoot(u: np.ndarray, st: np.ndarray, en: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Peak of a cubic through 3 samples on each flank of every run, over the run, divided by its level."""
    length = (en - st).astype(np.float64)
    offsets = np.arange(1, _FLANK + 1)
    left_x = -offsets[::-1].astype(np.float64)
    xs = np.concatenate(
        (np.broadcast_to(left_x, (len(st), _FLANK)), length[:, None] + offsets[None, :] - 1), axis=1
    )
    idx = np.concatenate(
        (st[:, None] - offsets[::-1][None, :], en[:, None] + offsets[None, :] - 1), axis=1
    )
    ys = u[idx].astype(np.float64)
    scale = np.maximum(length + _FLANK, 1.0)[:, None]
    xn = xs / scale
    design = np.stack([np.ones_like(xn), xn, xn**2, xn**3], axis=2)
    gram = np.einsum("nki,nkj->nij", design, design)
    rhs = np.einsum("nki,nk->ni", design, ys)
    gram += np.eye(4)[None, :, :] * 1e-12
    coef = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    grid = np.linspace(0.0, 1.0, _FIT_POINTS)[None, :] * (length - 1.0)[:, None] / scale
    fitted = coef[:, 0:1] + coef[:, 1:2] * grid + coef[:, 2:3] * grid**2 + coef[:, 3:4] * grid**3
    return np.asarray(fitted.max(axis=1) / level, dtype=np.float64)


def _pinned(crests: list[_Crest], sample_rate: int) -> list[_Crest]:
    """Clipped crests held at one ceiling: 3 or more of one polarity within 0.1 s at a common level."""
    half = _CLUSTER_WIN_S * sample_rate / 2.0
    pinned: list[_Crest] = []
    for sign in (1, -1):
        group = [c for c in crests if c.sign == sign and c.overshoot >= _OVERSHOOT]
        if len(group) < _CLUSTER_MIN:
            continue
        pos = np.array([c.start for c in group], dtype=np.float64)
        lv = np.array([20.0 * math.log10(c.level) for c in group])
        ov = np.array([20.0 * math.log10(c.overshoot) for c in group])
        lo = np.searchsorted(pos, pos - half, side="left")
        hi = np.searchsorted(pos, pos + half, side="right")
        used: set[int] = set()
        for k in range(len(group)):
            g = np.arange(lo[k], hi[k])
            if len(g) < _CLUSTER_MIN:
                continue
            top = lv[g].max()
            ceil = g[lv[g] >= top - _CEIL_DB]
            if len(ceil) < _CLUSTER_MIN or len(ceil) < _CEIL_SHARE * len(g):
                continue
            if lv[ceil].std() > _PIN_RATIO * ov[ceil].std() + 0.03:
                continue
            used.update(int(i) for i in ceil)
        pinned.extend(group[i] for i in sorted(used))
    return pinned


def _lf_bursts(mono: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
    """Sample ranges of short low-frequency bursts: plosives and handling bumps."""
    n = len(mono)
    hop = _LF_HOP_S * sample_rate
    frames = int(n // hop)
    if frames < 10:
        return []
    q = max(1, int(round(sample_rate / 2000.0)))
    rate = sample_rate / q
    low = _fir(mono, _lowpass_taps(0.4 * rate, sample_rate, 0.1 * rate))[::q]
    lf = _fir(low, _lowpass_taps(150.0, rate, 30.0))
    lf = lf - _fir(lf, _lowpass_taps(20.0, rate, 10.0))
    dc = _fir(low, _lowpass_taps(20.0, rate, 10.0))
    starts_full = np.round(np.arange(frames) * hop).astype(np.int64)
    starts_dec = np.round(np.arange(frames) * hop / q).astype(np.int64)
    starts_dec = np.minimum(starts_dec, len(lf) - 1)
    e_all_raw = _frame_energy(mono[: int(round(frames * hop))], starts_full)
    e_lf = _frame_energy(lf[: int(round(frames * hop / q))], starts_dec) + 1e-12
    e_dc = _frame_energy(dc[: int(round(frames * hop / q))], starts_dec)
    e_all = np.maximum(e_all_raw - e_dc, e_lf) + 1e-12
    med = _running_median(e_lf, _LF_MEDIAN_FRAMES)
    burst = (
        (_db(e_lf / med) >= _LF_JUMP_DB) & (e_lf / e_all >= _LF_SHARE) & (_db(e_lf) >= _LF_MIN_DB)
    )
    st, en = _runs(burst)
    out: list[tuple[int, int]] = []
    for s, e in zip(st, en, strict=True):
        if (e - s) * _LF_HOP_S > _LF_MAX_S:
            continue
        out.append((int(round(s * hop)), min(n, int(round(e * hop)))))
    return out


def _running_median(x: np.ndarray, size: int) -> np.ndarray:
    half = size // 2
    padded = np.concatenate((np.full(half, x[0]), x, np.full(half, x[-1])))
    out = np.empty(len(x))
    chunk = 20000
    for i in range(0, len(x), chunk):
        view = np.lib.stride_tricks.sliding_window_view(padded[i : i + chunk + 2 * half], size)
        out[i : i + len(view)] = np.median(view, axis=1)
    return out


def _flat_tops(x: np.ndarray, sample_rate: int, min_run: int) -> list[FlatTop]:
    """Every flat-topped crest in ``x`` (shape (n, channels)), sorted by time."""
    if min_run < 2:
        raise InvalidInput(f"min_run is {min_run}; it must be 2 or more", fix="min_run: 3")
    xs = np.asarray(x, dtype=np.float64)
    channels = xs.shape[1]
    same = channels > 1 and all(np.array_equal(xs[:, 0], xs[:, c]) for c in range(1, channels))
    analyzed = 1 if same else channels
    found: list[tuple[_Crest, int | None, str]] = []
    for c in range(analyzed):
        label = None if channels == 1 or same else c
        crests = _crests(xs[:, c], sample_rate, min_run)
        for crest in _pinned(crests, sample_rate):
            found.append((crest, label, "pinned"))
        for crest in _crests(xs[:, c], sample_rate, min_run, exact=True):
            if crest.overshoot >= _OVERSHOOT:
                found.append((crest, label, "exact"))
    mono = xs.mean(axis=1) if channels > 1 else xs[:, 0]
    lone = max(_LONE_RUN, min_run)
    guard = int(round(_LF_GUARD_S * sample_rate))
    for a0, a1 in _lf_bursts(mono, sample_rate):
        b0, b1 = max(0, a0 - guard), min(len(mono), a1 + guard)
        for crest in _crests(mono[b0:b1], sample_rate, min_run):
            if crest.end - crest.start >= lone and crest.overshoot >= _OVERSHOOT:
                moved = _Crest(
                    start=crest.start + b0,
                    end=crest.end + b0,
                    sign=crest.sign,
                    level=crest.level,
                    overshoot=crest.overshoot,
                    exact=crest.exact,
                )
                found.append((moved, None, "plosive"))
    priority = {"exact": 0, "plosive": 1, "pinned": 2}
    found.sort(key=lambda item: (item[0].start, priority[item[2]], -(item[0].end - item[0].start)))
    kept: list[tuple[_Crest, int | None, str]] = []
    longest = 0
    for crest, channel, kind in found:
        if crest.level >= FULL_SCALE:
            continue
        # found is sorted by start, so only kept runs that start within the
        # longest run's length before this one can overlap it.
        clash: int | None = None
        for i in range(len(kept) - 1, -1, -1):
            other = kept[i][0]
            if other.start + longest < crest.start:
                break
            if other.sign == crest.sign and other.start < crest.end and crest.start < other.end:
                clash = i
                break
        longest = max(longest, crest.end - crest.start)
        if clash is None:
            kept.append((crest, channel, kind))
            continue
        other, other_channel, other_kind = kept[clash]
        longer = crest if crest.end - crest.start > other.end - other.start else other
        merged_channel = other_channel if other_channel == channel else None
        best_kind = kind if priority[kind] < priority[other_kind] else other_kind
        kept[clash] = (longer, merged_channel, best_kind)
    out = [
        FlatTop(
            at_s=round(crest.start / sample_rate, 4),
            samples=crest.end - crest.start,
            level_db=round(20.0 * math.log10(crest.level), 2),
            overshoot_db=round(max(0.0, 20.0 * math.log10(crest.overshoot)), 2),
            channel=channel,
            kind=kind,
        )
        for crest, channel, kind in kept
    ]
    out.sort(key=lambda f: (f.at_s, f.channel if f.channel is not None else -1))
    return out


def flat_top_runs(path: Path, *, min_run: int = 3) -> list[FlatTop]:
    """Every flat-topped crest in the first audio stream, in time order.

    The stream is decoded at its own rate and channel count without
    resampling or clipping, because resampling smooths a flat top away. See
    :func:`detect_clipping` for what counts.
    """
    x, rate = _native(path)
    return _flat_tops(x, rate, min_run)


def detect_clipping(path: Path, *, min_run: int = 3) -> ClippingReport:
    """Full-scale samples and flat-topped crests in the first audio stream.

    The stream is decoded at its own rate and channel count, unclipped.
    ``full_scale_samples`` counts sample values (all channels) whose magnitude
    is at or beyond 32767/32768. A flat top is a crest whose top is cut off
    below full scale: a run of ``min_run`` or more samples that all lie within
    3 % of the +-10 ms local extreme, at 60 % or more of the +-0.75 s envelope
    and above -42 dBFS, where a cubic through 3 samples on each flank puts the
    peak at least 6 % (0.5 dB) above the run. A lossless file keeps a clipped
    crest at one identical value; a lossy decoder (AAC, MP3) adds about 1 %
    of ripple, which is why the run is matched within a tolerance and the
    flank test separates a clipped crest from the rounded top of a loud low
    note. Such a crest counts when:

    - every sample in it has one identical value (``exact``), or
    - three or more clipped crests of one polarity within 0.1 s share one
      ceiling within 0.6 dB (``pinned``: a limiter or converter that clipped
      below full scale, then a gain change), or
    - it is 8 samples or longer and sits inside a low-frequency burst of at
      most 0.25 s (``plosive``: a mic or recorder overloaded by a plosive).

    Runs found in several channels at the same time count once.
    ``worst_at_s`` is the start of the longest run.

    Measured on this machine (Nov 24, 2026): three finished talking-head
    videos (126.5 s of AAC speech over music) give no flat tops and no
    full-scale samples; an iPhone recording whose loudest moment peaks at
    -4.9 dBFS gives its 30-sample crest inside a plosive at 11.86 s as the
    longest run, beside 128 pinned crests at -8.4 dBFS; 100, 440, 1,000 and
    3,000 Hz sines clipped 6 dB deep and lowered to -4.9 dBFS are found as
    16-bit PCM and through AAC at 256 kbit/s, and the same sines unclipped
    are not.
    """
    x, rate = _native(path)
    full = int(np.count_nonzero(np.abs(x) >= FULL_SCALE))
    tops = _flat_tops(x, rate, min_run)
    longest = max(tops, key=lambda f: (f.samples, -f.at_s), default=None)
    return ClippingReport(
        path=_display(path),
        full_scale_samples=full,
        flat_tops=len(tops),
        longest_flat_top=longest.samples if longest is not None else 0,
        worst_at_s=longest.at_s if longest is not None else None,
        clipped=full > 0 or len(tops) > 0,
    )

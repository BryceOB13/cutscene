"""Sound measurements on a finished mix, without stems and without a learned model.

Owned by module R1. Loudness comes from M3's ``measure_loudness`` (ffmpeg
``ebur128``). Beats come from a spectral-flux onset envelope whose speech band
is muted while someone talks, a comb fit and a phase fold (Ellis 2007); a
reference with no speech also gets M3's ``beat_grid``. A music bed needs a
grid contrast of at least 4.0 and an autocorrelation peak of at least 0.12
(set after seeing the rejected cut, in-sample). The level of the bed under the
voice is read in 10 ms gaps inside speech. The first spoken word is timed by
the two-stage ``speech_onset/2`` rule of REFERENCE_EDITS.md section 3.8.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "AC_PEAK_MIN",
    "CONTRAST_MIN",
    "HOP",
    "SR",
    "analyse",
    "cuts_on_beat",
    "onset_env",
    "speech_onset",
    "tempo_and_beats",
]

SR = 48000
NFFT = 4096
HOP = 480
CONTRAST_MIN = 4.0
AC_PEAK_MIN = 0.12
BEAT_WINDOW_S = 0.07
BANDS = {"sub": (30, 70), "speech": (300, 3400), "presence": (3400, 8000), "air": (8000, 16000)}


def _stft_power(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(x) < NFFT:
        x = np.pad(x, (0, NFFT - len(x)))
    n = 1 + (len(x) - NFFT) // HOP
    win = np.hanning(NFFT).astype(np.float32)
    view = np.lib.stride_tricks.sliding_window_view(x.astype(np.float32), NFFT)[::HOP][:n]
    out = np.empty((n, NFFT // 2 + 1), np.float32)
    for s in range(0, n, 512):
        out[s : s + 512] = np.abs(np.fft.rfft(view[s : s + 512] * win, axis=1)) ** 2
    t = (np.arange(n) * HOP + NFFT / 2) / SR
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    return out, t, f


def _band(p: np.ndarray, f: np.ndarray, lo: float, hi: float) -> np.ndarray:
    k = (f >= lo) & (f < hi)
    out: np.ndarray = p[:, k].sum(axis=1) + 1e-12
    return out


def _db(p: np.ndarray | float) -> Any:
    return 10 * np.log10(np.maximum(p, 1e-20))


def _runs(mask: np.ndarray, t: np.ndarray, min_len: float) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            if t[j] - t[i] >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def onset_env(p: np.ndarray, f: np.ndarray, speech_mask: np.ndarray) -> np.ndarray:
    """Spectral flux over 39 log bands, the speech band muted where words are spoken, locally whitened."""
    edges = np.unique(np.round(np.geomspace(30, 16000, 40)).astype(int))
    idx = np.searchsorted(f, edges)
    bands = np.log1p(1e4 * np.add.reduceat(p, idx[:-1], axis=1))
    flux = np.maximum(0, np.diff(bands, axis=0, prepend=bands[:1]))
    centers = np.sqrt(edges[:-1] * edges[1:])
    sb = (centers > 150) & (centers < 5000)
    if speech_mask.any():
        flux[np.ix_(speech_mask, sb)] = 0.0
    env = flux.sum(axis=1)
    local = np.convolve(env, np.ones(50) / 50, mode="same")
    env = np.maximum(0, env - local)
    out: np.ndarray = env / (env.std() + 1e-9)
    return out


def tempo_and_beats(env: np.ndarray, fps: float = SR / HOP) -> dict[str, Any] | None:
    """Steady-tempo grid: period from the autocorrelation, refined by a comb; contrast and peak say how strong it is."""
    n = len(env)
    if n < 600:
        return None
    spec = np.fft.rfft(env - env.mean(), 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(int(fps * 60 / 180), int(fps * 60 / 60) + 1)
    lags = lags[lags < n - 1]
    if len(lags) < 3:
        return None
    bpm = 60 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 110.0) / 0.9) ** 2)
    i = int(np.argmax(ac[lags] * prior))
    lag = float(lags[i])
    if 0 < i < len(lags) - 1:
        a, b, c = ac[lags[i] - 1], ac[lags[i]], ac[lags[i] + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            lag += 0.5 * float(a - c) / float(den)
    peak = float(ac[lags[i]])
    smooth = np.convolve(env, np.ones(3) / 3, mode="same")
    best = (-1.0, lag, 0.0)
    for p_ in np.linspace(lag * 0.97, lag * 1.03, 61):
        period = float(p_)
        for ph in np.arange(0, period, 0.5):
            idx = np.round(np.arange(ph, n - 1, period)).astype(int)
            sc = float(smooth[idx].mean())
            if sc > best[0]:
                best = (sc, float(period), float(ph))
    sc, period, ph = best
    beats = np.arange(ph, n - 1, period) / fps + NFFT / (2 * SR)
    others = []
    for p2 in np.arange(0, period, 1.0):
        idx = np.round(np.arange(p2, n - 1, period)).astype(int)
        others.append(float(smooth[idx].mean()))
    contrast = sc / (float(np.median(others)) + 1e-9)
    return {
        "bpm": round(60 * fps / period, 2),
        "period_s": round(period / fps, 5),
        "t0": round(float(beats[0]), 4),
        "ac_peak": round(peak, 3),
        "grid_contrast": round(float(contrast), 2),
        "beats": [round(float(x), 3) for x in beats],
    }


def cuts_on_beat(cuts: Sequence[float], period_s: float, t0: float) -> tuple[float, float]:
    """Share of cuts within 70 ms of a grid beat, and the share chance would give."""
    if not cuts or period_s <= 0:
        return 0.0, 0.0
    dist = []
    for c in cuts:
        ph = (c - t0) / period_s
        dist.append(abs(ph - round(ph)) * period_s)
    share = float(np.mean([d <= BEAT_WINDOW_S for d in dist]))
    return share, min(1.0, 2 * BEAT_WINDOW_S / period_s)


def speech_onset(spb_db: np.ndarray, t: np.ndarray, level: float, first_word: float) -> float:
    """``speech_onset/2``: recognition finds the word, the signal times it."""
    if (
        first_word <= 0.15
        and len(spb_db)
        and float(np.max(spb_db[t <= 0.05], initial=-200.0)) >= level - 20
    ):
        on = np.nonzero(spb_db > level - 20)[0]
        return max(0.0, float(t[on[0]] - NFFT / (2 * SR))) if len(on) else first_word
    start = max(0.0, first_word - 0.1)
    mask = (t >= start) & (spb_db >= level - 6)
    for i, _j in _runs(mask, t, 0.05):
        return max(0.0, float(t[i] - NFFT / (2 * SR)))
    return first_word


def analyse(
    mono: np.ndarray,
    words: Sequence[dict[str, Any]],
    duration: float,
    card_start: float | None,
    cuts: Sequence[float],
) -> dict[str, Any]:
    """Music presence, tempo, cuts on beat, the bed under the voice, pauses, first word and effects per minute."""
    p, t, f = _stft_power(mono)
    bp = {k: _band(p, f, *v) for k, v in BANDS.items()}
    full = _band(p, f, 30, 16000)
    speech = np.zeros(len(t), bool)
    for w in words:
        speech |= (t >= w["start"] - 0.03) & (t <= w["end"] + 0.03)
    body = t < (card_start if card_start else duration)
    res: dict[str, Any] = {"speech_s": round(float(speech.sum()) * HOP / SR, 2)}
    env = onset_env(p, f, speech)
    rhythm = tempo_and_beats(env)
    if rhythm is not None:
        res["rhythm"] = {
            k: rhythm[k] for k in ("bpm", "period_s", "t0", "ac_peak", "grid_contrast")
        }
        res["beats"] = rhythm["beats"]
        res["music_present"] = bool(
            rhythm["grid_contrast"] >= CONTRAST_MIN and rhythm["ac_peak"] >= AC_PEAK_MIN
        )
        if res["music_present"] and cuts:
            share, chance = cuts_on_beat(cuts, rhythm["period_s"], rhythm["t0"])
            res["cuts_on_beat"] = {
                "share": round(share, 3),
                "chance": round(chance, 3),
                "n": len(cuts),
            }
    sp = speech & body
    if words and sp.any():
        p_sp = float(full[sp].mean())
        spb = bp["speech"]
        loc = np.array([np.median(spb[max(0, i - 150) : i + 150]) for i in range(len(spb))])
        mg = body & (_db(spb) < _db(loc) - 15)
        mg &= np.convolve(mg.astype(float), np.ones(4), mode="same") >= 3
        span = (t >= words[0]["start"]) & (t <= words[-1]["end"])
        mg &= span
        res["gap_s"] = round(float(mg.sum()) * HOP / SR, 2)
        if mg.sum() > 20 and p_sp > float(full[mg].mean()):
            res["music_under_voice_db"] = round(
                float(_db(p_sp - float(full[mg].mean())) - _db(float(full[mg].mean()))), 2
            )
        spb_db = _db(spb)
        level = float(np.median(spb_db[sp]))
        res["first_word_s"] = round(speech_onset(spb_db, t, level, float(words[0]["start"])), 3)
        res["last_word_end_s"] = round(float(words[-1]["end"]), 3)
        smooth = np.convolve(spb_db, np.ones(10) / 10, mode="same")
        quiet = span & (smooth < level - 12)
        pauses = [float(t[j] - t[i]) for i, j in _runs(quiet, t, 0.15)]
        res["pause_max_s"] = round(max(pauses), 3) if pauses else 0.0
        res["pauses"] = len(pauses)
    hi = _db(bp["presence"] + bp["air"])
    base = np.array([np.median(hi[max(0, i - 100) : i + 100]) for i in range(len(hi))])
    hits = 0
    for i, j in _runs((hi - base) > 9.0, t, 0.05):
        pk = i + int(np.argmax(hi[i : j + 1]))
        if speech[pk] or any(0 <= w["start"] - t[pk] <= 0.15 for w in words):
            continue
        hits += 1
    minutes = max(duration, 1e-3) / 60.0
    res["sfx_per_minute"] = round(hits / minutes, 2)
    return res

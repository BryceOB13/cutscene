"""Speech to text on this machine, with word times taken from the signal. Module M2.

``transcribe_file`` turns one media file into a ``transcript/1`` document in
five steps:

1. Decode the first audio stream once to 16 kHz mono
   (``cutscene.core.loudness.decode_mono``, module M3).
2. Silence first. Mark silent spans before any recognizer runs: runs of exact
   digital zero at least ``MIN_DIGITAL_SILENCE_S`` long, and stretches where
   the short-term RMS (``cutscene.core.loudness.short_term_rms``) stays under
   ``FLOOR_DB`` (-70 dBFS) for more than ``MIN_BELOW_FLOOR_S`` (1 s). When the
   speech band (``SPEECH_BAND_HZ``) never rises above the floor, the file is
   ``no_speech`` and no recognizer runs. Two event interviews with digitally
   silent camera audio each came back from Whisper as "Thank you."; this step
   is why that cannot happen here.
3. Recognize with the chosen engine (``cutscene.core.asr``).
4. Clean up: words whose time lies at least half inside a silent span are
   dropped and flagged ``in_silence``; a phrase that is only a phrase from
   ``KNOWN_HALLUCINATIONS`` is flagged ``hallucination``; a phrase whose mean
   word probability is under 0.5 is flagged ``low_confidence``.
5. Timing from the signal. Word edges move to the edges of the speech regions
   found by ``cutscene.core.loudness.speech_regions`` (the one energy gate),
   the recognizer's own times are kept in ``asr_start`` and ``asr_end``, and
   ``Transcript.timing`` becomes ``energy_gate``. A word with no region within
   ``GATE_REACH_S`` (0.5 s) keeps the recognizer's times.

Results are cached in the ``transcribe`` namespace, keyed by the file's real
path, size and modification time, the engine, the model, the language and
``CACHE_VERSION``. The pack's spelling list is applied after the cache, so it
never splits the cache.

Error codes this module adds: ``no_audio`` (the file has no audio stream) and
``asr_failed`` (the recognizer raised or exited with an error). Missing
engines and weights raise ``Unavailable`` with feature ``asr`` or
``asr-model``; the fix is the install command or ``cutscene doctor --fetch-models``.
"""

from __future__ import annotations

import glob as globmod
import json
import os
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from cutscene.config import Config, cache_key
from cutscene.core import _files
from cutscene.core import edl as edlmod
from cutscene.core import ffmpeg as ff
from cutscene.core.asr import ENGINES, RECOGNIZERS, AsrEngine, default_engine_name, pick_engine
from cutscene.core.asr.common import (
    ASR_SAMPLE_RATE,
    forget_audio,
    load_audio,
    loudness_module,
    segments_from_dicts,
)
from cutscene.errors import (
    Cancelled,
    CutsceneError,
    InvalidInput,
    NotFound,
    ToolError,
)
from cutscene.safefs import short_path
from cutscene.schemas.tools import LINE_LIMIT, TranscribeInput, TranscribeOutput
from cutscene.schemas.transcript import (
    KNOWN_HALLUCINATIONS,
    EngineStatus,
    ReviewFlag,
    SilentSpan,
    TimelineWord,
    Transcript,
    TranscriptEntry,
    TranscriptIndex,
    TranscriptSegment,
    Word,
)
from cutscene.tokens import estimate_tokens, truncate_to_tokens
from cutscene.tools.registry import ToolContext, ToolResult, tool

__all__ = [
    "CACHE_VERSION",
    "FLOOR_DB",
    "GATE_REACH_S",
    "MEDIA_SUFFIXES",
    "MIN_BELOW_FLOOR_S",
    "MIN_DIGITAL_SILENCE_S",
    "cached_transcript",
    "engine_status",
    "fetch_models",
    "gate_words",
    "load_transcript",
    "pack_text",
    "remove_dc",
    "silent_spans",
    "speech_band_db",
    "timeline_words",
    "transcribe_file",
    "transcribe_tool",
]

CACHE_VERSION = "m2.1"
"""Bumped whenever the cached transcript of a file would change for the same inputs."""

FLOOR_DB = -70.0
"""Short-term RMS under this many dBFS counts as silence."""

MIN_BELOW_FLOOR_S = 1.0
"""A stretch under the floor is a silent span when it lasts longer than this."""

MIN_DIGITAL_SILENCE_S = 0.25
"""A run of exact zero samples is a silent span when it lasts at least this long."""

SPEECH_BAND_HZ = (250.0, 4000.0)
"""The band a voice's energy lives in. A file whose band level never rises above ``FLOOR_DB`` has no speech."""

GATE_REACH_S = 0.5
"""A word is moved to a speech region's edge only when the region lies within this distance."""

IN_SILENCE_SHARE = 0.5
"""A word is dropped when at least this share of its length lies inside silent spans."""

LOW_CONFIDENCE = 0.5
"""A phrase whose mean word probability is under this is flagged."""

FLAG_BUDGET_MIN = 60
"""Tokens the tool's flag lines may take at the least. They take at most a quarter of ``budget_tokens`` above that."""

RMS_WINDOW_S = 0.4
RMS_HOP_S = 0.1
DC_WINDOW_S = 0.025
BAND_FRAME_S = 0.02

MEDIA_SUFFIXES: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".mkv",
        ".webm",
        ".avi",
        ".mxf",
        ".mts",
        ".m2ts",
        ".3gp",
        ".mpg",
        ".mpeg",
        ".ts",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".flac",
        ".ogg",
        ".oga",
        ".opus",
        ".aif",
        ".aiff",
        ".caf",
        ".wma",
    }
)
"""Files a folder in ``paths`` contributes: video and audio containers, lowercase with the dot."""

_GLOB_CHARS = re.compile(r"[*?\[]")
_NORM = re.compile(r"[\W_]+", re.UNICODE)
_EDGE_PUNCT = re.compile(r"^(\W*)(.*?)(\W*)$", re.UNICODE | re.DOTALL)
_EPS = 1e-6


# ================================================================ engines


def _model_for(engine: AsrEngine, model: str | None, config: Config) -> str | None:
    if model:
        return model
    if config.asr_model and (config.asr_engine in (None, "", engine.name)):
        return config.asr_model
    return cast(str | None, getattr(engine, "default_model", None))


def engine_status(*, config: Config, offline: bool = False) -> list[EngineStatus]:
    """One status per recognizer (mlx-whisper, faster-whisper, whisper.cpp), for ``cutscene doctor``.

    Reads only what is on disk; nothing is downloaded. The engine
    ``transcribe`` would pick when none is named has ``default`` set. The
    fixture engine is left out: it runs no recognizer.
    """
    default = default_engine_name()
    preferred = (config.asr_engine or os.environ.get("CUTSCENE_ASR_ENGINE", "")).strip()
    if preferred in RECOGNIZERS:
        default = preferred
    rows: list[EngineStatus] = []
    for name in RECOGNIZERS:
        engine = ENGINES[name]
        model = _model_for(engine, None, config)
        st = engine.status(model=model, offline=offline, config=config)
        rows.append(st.model_copy(update={"default": st.available and name == default}))
    return rows


def fetch_models(
    engine: str | None = None, model: str | None = None, *, config: Config
) -> list[EngineStatus]:
    """Download speech recognition weights. The only function in cutscene that downloads them.

    ``engine`` None fetches for the engine ``transcribe`` picks by default.
    When no engine is installed, returns every engine's status, each with the
    install command in ``fix``. Raises :class:`InvalidInput` for an unknown
    engine name.
    """
    if engine is not None and engine not in ENGINES:
        raise InvalidInput(
            f"unknown speech engine {engine!r}", fix="use one of: " + ", ".join(sorted(ENGINES))
        )
    name = engine or (config.asr_engine or "").strip() or default_engine_name()
    if not name or name not in ENGINES:
        return engine_status(config=config, offline=True)
    chosen = ENGINES[name]
    return [chosen.fetch(_model_for(chosen, model, config), config=config)]


# ================================================================ signal


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [start, end) where ``mask`` is true."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[0::2], edges[1::2], strict=True)]


def _subtract(
    spans: Sequence[tuple[float, float]], holes: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in spans:
        pieces = [(s, e)]
        for hs, he in holes:
            nxt: list[tuple[float, float]] = []
            for ps, pe in pieces:
                if he <= ps or hs >= pe:
                    nxt.append((ps, pe))
                    continue
                if hs > ps:
                    nxt.append((ps, hs))
                if he < pe:
                    nxt.append((he, pe))
            pieces = nxt
        out.extend(pieces)
    return out


def remove_dc(
    samples: np.ndarray, sample_rate: int, *, window_s: float = DC_WINDOW_S
) -> np.ndarray:
    """The samples less their moving average over ``window_s`` (a high-pass near 18 Hz).

    A DC offset or a slow drift from a camera's converter carries no sound,
    but it holds the RMS above -70 dBFS. One measured event clip with no sound
    at all read -56 dBFS for that reason. Exact zeros stay zero. Works in
    blocks, so memory stays near the size of the samples.
    """
    x = np.asarray(samples, dtype=np.float32)
    n = int(x.shape[0])
    w = max(1, int(round(window_s * sample_rate)))
    if n == 0 or w == 1:
        return x
    half = w // 2
    out = np.empty(n, dtype=np.float32)
    block = 1 << 22
    for a in range(0, n, block):
        b = min(n, a + block)
        lo, hi = max(0, a - half), min(n, b + half)
        seg = x[lo:hi].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(seg)))
        idx = np.arange(a, b) - lo
        left = np.clip(idx - half, 0, seg.shape[0])
        right = np.clip(idx + half + 1, 0, seg.shape[0])
        mean = (cs[right] - cs[left]) / (right - left)
        out[a:b] = (seg[idx] - mean).astype(np.float32)
    out[x == 0.0] = 0.0
    return out


def silent_spans(samples: np.ndarray, sample_rate: int) -> list[SilentSpan]:
    """Stretches with no usable sound: exact digital zero, or under -70 dBFS for more than 1 s.

    A run of zero samples at least ``MIN_DIGITAL_SILENCE_S`` long is
    ``digital_silence``. A stretch where every 0.4 s short-term RMS window
    (``short_term_rms``, hop 0.1 s, measured after :func:`remove_dc`, so a
    converter's DC offset does not count as sound) is under ``FLOOR_DB`` for more than
    ``MIN_BELOW_FLOOR_S`` is ``below_floor``, less any digital silence inside
    it. RMS value ``k`` is the window centered on ``k * hop``, so a run of
    quiet values from ``i`` to ``j`` covers ``i * hop - window / 2`` to
    ``j * hop + window / 2``, every sample of which lies in a quiet window.
    """
    n = int(samples.shape[0])
    if n == 0:
        return []
    duration = n / sample_rate
    digital = [
        (a / sample_rate, b / sample_rate)
        for a, b in _runs(samples == 0.0)
        if (b - a) >= MIN_DIGITAL_SILENCE_S * sample_rate
    ]
    rms_fn = cast(Callable[..., np.ndarray], loudness_module().short_term_rms)
    rms = np.asarray(
        rms_fn(
            remove_dc(samples, sample_rate), sample_rate, window_s=RMS_WINDOW_S, hop_s=RMS_HOP_S
        ),
        dtype=np.float64,
    )
    quiet = ~(rms >= FLOOR_DB)
    below: list[tuple[float, float]] = []
    for i, j in _runs(quiet):
        start = max(0.0, i * RMS_HOP_S - RMS_WINDOW_S / 2)
        end = min(duration, (j - 1) * RMS_HOP_S + RMS_WINDOW_S / 2)
        if end - start > MIN_BELOW_FLOOR_S:
            below.append((start, end))
    pieces = [(s, e) for s, e in _subtract(below, digital) if e - s >= 0.05]
    spans = [
        SilentSpan(start=round(s, 3), end=round(e, 3), kind="digital_silence") for s, e in digital
    ] + [SilentSpan(start=round(s, 3), end=round(e, 3), kind="below_floor") for s, e in pieces]
    return sorted(spans, key=lambda sp: (sp.start, sp.end))


def speech_band_db(
    samples: np.ndarray,
    sample_rate: int,
    *,
    band_hz: tuple[float, float] = SPEECH_BAND_HZ,
    frame_s: float = BAND_FRAME_S,
    window_s: float = RMS_WINDOW_S,
) -> np.ndarray:
    """Level of the speech band in dBFS, averaged over ``window_s``, one value per ``frame_s`` step.

    The band level of a frame is the power of the FFT bins inside ``band_hz``
    (Parseval), so 0 dBFS is a full-scale square wave whose energy all lies in
    the band. Digital silence is ``-inf``. Works in blocks, so an hour of audio
    needs a few megabytes beyond the samples.
    """
    n = max(1, int(round(frame_s * sample_rate)))
    frames = int(samples.shape[0]) // n
    if frames == 0:
        if samples.size == 0:
            return np.array([-np.inf])
        frames = 1
        samples = np.pad(samples, (0, n - samples.shape[0]))
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1]) & (freqs > 0) & (freqs < sample_rate / 2)
    power = np.empty(frames, dtype=np.float64)
    block = 20000
    for i in range(0, frames, block):
        m = min(block, frames - i)
        chunk = samples[i * n : (i + m) * n].astype(np.float64).reshape(m, n)
        spec = np.fft.rfft(chunk, axis=1)[:, mask]
        power[i : i + m] = (spec.real**2 + spec.imag**2).sum(axis=1) * 2.0 / (n * n)
    k = max(1, int(round(window_s / frame_s)))
    if frames >= k:
        cs = np.concatenate(([0.0], np.cumsum(power)))
        mean = (cs[k:] - cs[:-k]) / k
    else:
        mean = np.array([power.mean()])
    with np.errstate(divide="ignore"):
        return np.where(mean > 0, 10.0 * np.log10(np.maximum(mean, 1e-300)), -np.inf)


def _overlap(start: float, end: float, spans: Sequence[SilentSpan]) -> float:
    total = 0.0
    for sp in spans:
        lo, hi = max(start, sp.start), min(end, sp.end)
        if hi > lo:
            total += hi - lo
    return total


def _in_silence(start: float, end: float, spans: Sequence[SilentSpan]) -> bool:
    if not spans:
        return False
    if end - start <= _EPS:
        return any(sp.start <= start <= sp.end for sp in spans)
    return _overlap(start, end, spans) >= IN_SILENCE_SHARE * (end - start)


def _merge_regions(regions: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    regs: list[tuple[float, float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in regions if b > a):
        if regs and a <= regs[-1][1]:
            regs[-1] = (regs[-1][0], max(regs[-1][1], b))
        else:
            regs.append((a, b))
    return regs


def gate_words(
    words: Sequence[Word], regions: Sequence[tuple[float, float]], *, reach_s: float = GATE_REACH_S
) -> tuple[list[Word], int]:
    """Move word edges to the edges of speech regions. Returns the words and how many were gated.

    The regions are where the signal stands above its noise floor; the gaps
    between them hold no speech. Words are taken in order, and each edge is
    judged on its own:

    - A start that falls in a gap moves forward to the next region's start
      (the onset) when that lies within ``reach_s``. A start inside a region
      moves back to the region's start when no earlier word reaches into the
      region and the start lies within ``reach_s`` of it.
    - An end that falls in a gap moves back to the previous region's end when
      that lies within ``reach_s``. An end inside a region moves on to the
      region's end when no later word starts inside the region and the end
      lies within ``reach_s`` of it.
    - A word that lies wholly in a gap is placed at the start of the next
      region or the end of the previous one, whichever is nearer (a tie goes
      to the next region, because recognizers tend to start words early),
      keeping its length.
    - A word never starts before the previous word's corrected end.

    A word with no region in reach of either edge keeps its times and is not
    counted as gated. A word whose times changed keeps the recognizer's in
    ``asr_start`` and ``asr_end``.
    """
    regs = _merge_regions(regions)
    starts = [r[0] for r in regs]
    out: list[Word] = []
    gated = 0
    prev_end: float | None = None
    for i, w in enumerate(words):
        s, e = w.start, w.end
        nxt = words[i + 1] if i + 1 < len(words) else None
        touched = False
        new_s, new_e = s, e

        k = bisect_right(starts, s) - 1
        after: tuple[float, float] | None = regs[k + 1] if k + 1 < len(regs) else None
        if k >= 0 and regs[k][1] > s:
            rs, _ = regs[k]
            touched = True
            first = prev_end is None or prev_end <= rs + _EPS
            if first and s - rs <= reach_s:
                new_s = rs
        elif after is not None and after[0] - s <= reach_s:
            new_s = after[0]
            touched = True

        j = bisect_left(starts, e) - 1
        before: tuple[float, float] | None = regs[j] if j >= 0 else None
        if before is not None and before[1] >= e:
            touched = True
            last = nxt is None or nxt.start >= before[1] - _EPS
            if last and before[1] - e <= reach_s:
                new_e = before[1]
        elif before is not None and e - before[1] <= reach_s:
            new_e = before[1]
            touched = True

        if new_e - new_s <= _EPS and touched:
            dur = max(e - s, 0.02)
            d_after = after[0] - e if after is not None and after[0] >= e else float("inf")
            gap_before = regs[k] if k >= 0 and regs[k][1] <= s else None
            d_before = s - gap_before[1] if gap_before is not None else float("inf")
            if after is not None and d_after <= reach_s and d_after <= d_before:
                new_s, new_e = after[0], min(after[1], after[0] + dur)
            elif gap_before is not None and d_before <= reach_s:
                new_s, new_e = max(gap_before[0], gap_before[1] - dur), gap_before[1]
            else:
                new_s, new_e = s, e
        if prev_end is not None and new_s < prev_end:
            new_s = min(prev_end, new_e)
        if new_e < new_s:
            new_e = new_s
        new_s, new_e = round(new_s, 3), round(new_e, 3)
        if touched:
            gated += 1
        if abs(new_s - s) > 0.0005 or abs(new_e - e) > 0.0005:
            out.append(
                w.model_copy(update={"start": new_s, "end": new_e, "asr_start": s, "asr_end": e})
            )
        else:
            out.append(w)
        prev_end = out[-1].end
    return out, gated


# ================================================================ cleanup


def _norm(text: str) -> str:
    return _NORM.sub("", text.casefold())


_HALLUCINATIONS = {h.strip().lower() for h in KNOWN_HALLUCINATIONS} | {
    _norm(h) for h in KNOWN_HALLUCINATIONS
}


def _is_hallucination(text: str) -> bool:
    t = text.strip().lower()
    return bool(t) and (t in _HALLUCINATIONS or _norm(t) in _HALLUCINATIONS)


def _clean(
    segments: Sequence[TranscriptSegment],
    spans: Sequence[SilentSpan],
    regions: Sequence[tuple[float, float]],
) -> tuple[list[TranscriptSegment], list[ReviewFlag], dict[str, int]]:
    """Drop words in silence, gate the rest, flag hallucinations and low confidence."""
    flags: list[ReviewFlag] = []
    dropped_words = 0
    kept_segments: list[tuple[TranscriptSegment, list[Word]]] = []
    for seg in segments:
        if not seg.words:
            if _in_silence(seg.start, seg.end, spans):
                flags.append(
                    ReviewFlag(
                        kind="in_silence",
                        start=seg.start,
                        end=seg.end,
                        detail=f"A phrase from {seg.start:.2f} s to {seg.end:.2f} s lay inside a silent span and was dropped.",
                    )
                )
                dropped_words += max(1, len(seg.text.split()))
                continue
            kept_segments.append((seg, []))
            continue
        keep = [w for w in seg.words if not _in_silence(w.start, w.end, spans)]
        lost = len(seg.words) - len(keep)
        if lost:
            dropped_words += lost
            flags.append(
                ReviewFlag(
                    kind="in_silence",
                    start=seg.start,
                    end=seg.end,
                    detail=(
                        f"{lost} of {len(seg.words)} words between {seg.start:.2f} s and {seg.end:.2f} s "
                        "lay inside a silent span and were dropped."
                    ),
                )
            )
        if keep:
            kept_segments.append((seg, keep))

    all_words = [w for _, ws in kept_segments for w in ws]
    gated_words, gated = gate_words(all_words, regions)
    pos = 0
    final: list[TranscriptSegment] = []
    for seg, ws in kept_segments:
        if not ws:
            final.append(seg.model_copy(update={"id": len(final)}))
            continue
        new_words = gated_words[pos : pos + len(ws)]
        pos += len(ws)
        text = seg.text if len(ws) == len(seg.words) else " ".join(w.word for w in new_words)
        final.append(
            TranscriptSegment(
                id=len(final),
                start=min(w.start for w in new_words),
                end=max(w.end for w in new_words),
                text=text,
                words=new_words,
            )
        )

    for seg in final:
        if _is_hallucination(seg.text):
            flags.append(
                ReviewFlag(
                    kind="hallucination",
                    segment=seg.id,
                    start=seg.start,
                    end=seg.end,
                    detail=f"Phrase {seg.id} is only a phrase recognizers print for silence; check the audio under it.",
                )
            )
        probs = [w.probability for w in seg.words if w.probability is not None]
        if probs:
            mean = sum(probs) / len(probs)
            if mean < LOW_CONFIDENCE:
                flags.append(
                    ReviewFlag(
                        kind="low_confidence",
                        segment=seg.id,
                        start=seg.start,
                        end=seg.end,
                        detail=f"Phrase {seg.id} has a mean word probability of {mean:.2f}.",
                    )
                )
    flags.sort(key=lambda f: (f.start if f.start is not None else -1.0, f.kind))
    stats = {
        "dropped_in_silence": dropped_words,
        "gated_words": gated,
        "ungated_words": len(all_words) - gated,
    }
    return final, flags, stats


def _apply_spelling(t: Transcript, spelling: Sequence[str]) -> Transcript:
    """Set ``display`` on heard words that match a spelling entry without case and punctuation."""
    entries = [e.split() for e in spelling if e and e.strip()]
    if not entries or not t.segments:
        return t
    flat = [(si, wi) for si, seg in enumerate(t.segments) for wi in range(len(seg.words))]
    words = {(si, wi): t.segments[si].words[wi] for si, wi in flat}
    norms = [_norm(words[k].word) for k in flat]
    display: dict[tuple[int, int], str] = {}
    for toks in entries:
        ntoks = [_norm(x) for x in toks]
        if not all(ntoks):
            continue
        for i in range(len(flat) - len(toks) + 1):
            if all(norms[i + j] == ntoks[j] for j in range(len(toks))):
                for j, tok in enumerate(toks):
                    key = flat[i + j]
                    heard = words[key].word
                    m = _EDGE_PUNCT.match(heard)
                    lead, trail = (m.group(1), m.group(3)) if m else ("", "")
                    shown = f"{lead}{tok.strip(''.join(set(lead + trail)))}{trail}"
                    if shown != heard:
                        display[key] = shown
    if not display:
        return t
    segs = []
    for si, seg in enumerate(t.segments):
        new_words = [
            w.model_copy(update={"display": display[(si, wi)]}) if (si, wi) in display else w
            for wi, w in enumerate(seg.words)
        ]
        segs.append(seg.model_copy(update={"words": new_words}))
    return t.model_copy(update={"segments": segs})


# ================================================================ files and cache


def _fingerprint(real: Path) -> tuple[str, int, int]:
    st = real.stat()
    return (str(real), int(st.st_size), int(st.st_mtime_ns))


def _cache_meta(
    fp: tuple[str, int, int], engine: str, model: str | None, language: str | None
) -> dict[str, Any]:
    return {
        "path": fp[0],
        "size": fp[1],
        "mtime_ns": fp[2],
        "engine": engine,
        "model": model,
        "language": language,
        "version": CACHE_VERSION,
    }


def _entry_key(meta: Mapping[str, Any]) -> str:
    return cache_key(
        (meta["path"], meta["size"], meta["mtime_ns"]),
        meta["engine"],
        meta["model"],
        meta["language"],
        CACHE_VERSION,
    )


def _pointer_path(config: Config, fp: tuple[str, int, int]) -> Path:
    return config.cache_path("transcribe", cache_key(fp, "latest", CACHE_VERSION), ".latest")


def _write_text(config: Config, path: Path, text: str) -> None:
    """Write a cache file by unguessable temporary file and rename; a link at the name is refused."""
    config.write_text(path, text)


def _read_cached(config: Config, path: Path, meta: Mapping[str, Any]) -> Transcript | None:
    try:
        t = Transcript.from_json(config.read_bytes(path))
    except (OSError, ValueError, CutsceneError):
        return None
    if t.extra.get("cache") != dict(meta):
        return None
    return t


def cached_transcript(path: Path, config: Config) -> Transcript | None:
    """The latest cached transcript of a file, from any engine, or None.

    Answers from the cache only: nothing is decoded or recognized. A relative
    ``path`` is read against ``config.base_dir``. The entry must match the
    file's current real path, size and modification time.
    """
    try:
        real = config.resolve_read(path, kind="file")
        fp = _fingerprint(real)
        pointer = _pointer_path(config, fp)
        key = config.read_text(pointer).strip()
        entry = config.cache_path("transcribe", key, ".json")
        t = Transcript.from_json(config.read_bytes(entry))
    except (OSError, ValueError, CutsceneError):
        return None
    meta = t.extra.get("cache")
    if (
        not isinstance(meta, dict)
        or (meta.get("path"), meta.get("size"), meta.get("mtime_ns")) != fp
    ):
        return None
    return t.model_copy(update={"source": config.display_path(real)})


def load_transcript(path: Path, *, config: Config | None = None) -> Transcript:
    """Read a ``transcript/1`` file, or a fixture file in the generated set's format.

    With ``config`` the file must be inside the read roots; it is opened
    without following a link. Raises :class:`NotFound` when the file is
    missing and :class:`InvalidInput` when it is neither format.
    """
    p = Path(path)
    try:
        raw = _files.read_text(p, config=config)
    except NotFound:
        raise NotFound(
            f"{short_path(str(p))} does not exist", fix="pass the path of a transcript/1 file"
        ) from None
    except UnicodeDecodeError as exc:
        raise InvalidInput(
            f"{p.name} is not UTF-8 text: {exc}", fix="pass a transcript/1 file"
        ) from None
    except OSError as exc:
        raise ToolError(f"cannot read {short_path(str(p))}: {exc}", code="io_error") from None
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidInput(f"{p.name} is not JSON: {exc}", fix="pass a transcript/1 file") from None
    if not isinstance(doc, dict):
        raise InvalidInput(f"{p.name} is not a JSON object", fix="pass a transcript/1 file")
    if doc.get("schema") == "transcript/1":
        try:
            return Transcript.model_validate(doc)
        except ValueError as exc:
            raise InvalidInput(
                f"{p.name} does not match transcript/1: {exc}",
                fix="regenerate it with cutscene transcribe",
            ) from None
    if isinstance(doc.get("segments"), list) and isinstance(doc.get("source"), str):
        segments = segments_from_dicts(doc["segments"])
        end = max((s.end for s in segments), default=0.0)
        return Transcript(
            source=doc["source"],
            engine=str(doc.get("engine") or "fixture"),
            language=str(doc["language"]) if doc.get("language") else None,
            duration_s=float(doc.get("duration_s") or end),
            timing="asr",
            segments=segments,
        )
    raise InvalidInput(
        f"{p.name} is neither transcript/1 nor a fixture with source and segments",
        fix="pass a transcript/1 file",
    )


def _audio_state(path: Path) -> bool | None:
    """True with an audio stream, False without one, None when ffprobe cannot read the file."""
    try:
        with ff.opened(path) as arg:
            data = ff.run_ffprobe_json(
                ["-select_streams", "a", "-show_entries", "stream=index", arg]
            )
    except ff.FFmpegError:
        return None
    return bool(data.get("streams"))


def _sha256_of(real: Path, config: Config) -> str | None:
    try:
        import importlib

        probe = importlib.import_module("cutscene.core.probe")
        value = probe.cached_fingerprint(real, config)
    except Exception:  # noqa: BLE001 - the fingerprint is optional
        return None
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return value
    return None


def _transcribe(
    path: Path,
    config: Config,
    *,
    engine: str | None,
    model: str | None,
    language: str | None,
    use_cache: bool,
    progress: Callable[[float], None] | None,
) -> tuple[Transcript, bool, Path]:
    """One file: the transcript (without spelling), whether it came from the cache, and its cache file."""
    real = config.resolve_read(path, kind="file")
    chosen = pick_engine(engine, config)
    model_name = _model_for(chosen, model, config)
    lang = (language or "").strip() or None
    fp = _fingerprint(real)
    meta = _cache_meta(fp, chosen.name, model_name, lang)
    entry = config.cache_path("transcribe", _entry_key(meta), ".json")
    display = config.display_path(real)
    if use_cache:
        hit = _read_cached(config, entry, meta)
        if hit is not None:
            _write_text(config, _pointer_path(config, fp), entry.stem + "\n")
            return hit.model_copy(update={"source": display}), True, entry

    state = _audio_state(config.recheck(real))
    if state is None:
        raise InvalidInput(
            f"{display} is not a media file ffprobe can read",
            code="not_media",
            fix="pass a video or audio file",
        )
    if not state:
        raise InvalidInput(
            f"{display} has no audio stream",
            code="no_audio",
            fix="pass a video or audio file that carries sound",
        )

    try:
        samples = load_audio(real)
        sr = ASR_SAMPLE_RATE
        duration = round(samples.shape[0] / sr, 3)
        spans = silent_spans(samples, sr)
        band = speech_band_db(samples, sr)
        peak_band = float(np.max(band)) if band.size else float("-inf")
        extra: dict[str, Any] = {"cache": meta}
        if not peak_band > FLOOR_DB:
            if samples.size == 0:
                why = "the audio stream holds no samples"
            elif not np.any(samples):
                why = "every sample is digital zero"
            else:
                why = f"the speech band peaks at {peak_band:.1f} dBFS, under the {FLOOR_DB:.0f} dBFS floor"
            extra["speech_band_peak_db"] = (
                None if not np.isfinite(peak_band) else round(peak_band, 1)
            )
            transcript = Transcript(
                source=display,
                sha256=_sha256_of(real, config),
                engine=chosen.name,
                model=model_name,
                language=lang,
                duration_s=duration,
                timing="energy_gate",
                segments=[],
                silent_spans=spans,
                no_speech=True,
                review_flags=[
                    ReviewFlag(
                        kind="no_speech",
                        start=0.0,
                        end=duration,
                        detail=f"No speech: {why}, so no recognizer ran.",
                    )
                ],
                extra=extra,
            )
        else:
            raw_segments = chosen.transcribe(
                real, model=model_name, language=lang, config=config, progress=progress
            )
            regions_fn = cast(
                Callable[..., list[tuple[float, float]]], loudness_module().speech_regions
            )
            regions = [(float(a), float(b)) for a, b in regions_fn(samples, sr)]
            segments, flags, stats = _clean(raw_segments, spans, regions)
            extra.update(stats)
            extra["speech_band_peak_db"] = round(peak_band, 1)
            extra["speech_regions"] = len(regions)
            detected = getattr(chosen, "last_language", None)
            words = sum(len(s.words) for s in segments)
            transcript = Transcript(
                source=display,
                sha256=_sha256_of(real, config),
                engine=chosen.name,
                model=model_name,
                language=lang or (str(detected) if detected else None),
                duration_s=duration,
                timing="energy_gate" if stats["gated_words"] > 0 or words == 0 else "asr",
                segments=segments,
                silent_spans=spans,
                no_speech=False,
                review_flags=flags,
                extra=extra,
            )
    finally:
        forget_audio()
    _write_text(config, entry, transcript.to_json())
    _write_text(config, _pointer_path(config, fp), entry.stem + "\n")
    if progress is not None:
        progress(1.0)
    return transcript, False, entry


def transcribe_file(
    path: Path,
    *,
    config: Config,
    engine: str | None = None,
    model: str | None = None,
    language: str | None = None,
    spelling: Sequence[str] = (),
    use_cache: bool = True,
    progress: Callable[[float], None] | None = None,
) -> Transcript:
    """Transcribe one media file on this machine. See the module docstring for the steps.

    ``path`` is resolved with ``config.resolve_read``. ``spelling`` sets the
    ``display`` of heard words that match an entry without case and
    punctuation (a multi-word entry matches consecutive words). ``progress``
    receives the fraction done, from 0 to 1.

    Raises :class:`Unavailable` (feature ``asr`` or ``asr-model``) when no
    engine or no weights are on this machine, :class:`InvalidInput` with code
    ``no_audio`` for a file without sound, and :class:`ToolError` with code
    ``asr_failed`` when the recognizer fails.
    """
    transcript, _, _ = _transcribe(
        path,
        config,
        engine=engine,
        model=model,
        language=language,
        use_cache=use_cache,
        progress=progress,
    )
    return _apply_spelling(transcript, spelling)


# ================================================================ reading views


def _phrase_text(seg: TranscriptSegment) -> str:
    if seg.words:
        return " ".join(w.shown for w in seg.words)
    return seg.text.strip()


def _no_speech_reason(t: Transcript) -> str:
    covered = sum(sp.end - sp.start for sp in t.silent_spans if sp.kind == "digital_silence")
    if t.duration_s > 0 and covered >= 0.95 * t.duration_s:
        return "no speech (digital silence)"
    return f"no speech (under the {FLOOR_DB:.0f} dBFS floor)"


def pack_text(
    transcripts: Sequence[Transcript], *, budget_tokens: int | None = None
) -> tuple[str, bool]:
    """The reading view of transcripts and whether it was cut to ``budget_tokens``.

    Per file a heading ``## <path>  <duration> s  <n> words`` (or ``no speech
    (digital silence)``), then one ``[<start>-<end>] <text>`` line per phrase,
    source seconds to 2 decimals, with display spellings. Files are separated
    by a blank line. With a budget the text is cut at a line break
    (``cutscene.tokens.truncate_to_tokens``).
    """
    blocks: list[str] = []
    for t in transcripts:
        n_words = sum(len(s.words) for s in t.segments)
        if t.no_speech:
            head = f"## {t.source}  {t.duration_s:.2f} s  {_no_speech_reason(t)}"
        else:
            head = f"## {t.source}  {t.duration_s:.2f} s  {n_words} words"
        lines = [head]
        for seg in t.segments:
            text = _phrase_text(seg)
            if text:
                lines.append(f"[{seg.start:.2f}-{seg.end:.2f}] {text}")
        blocks.append("\n".join(lines))
    full = "\n\n".join(blocks) + ("\n" if blocks else "")
    if budget_tokens is None:
        return full, False
    return truncate_to_tokens(full, max(0, budget_tokens))


def _out_time(seg: edlmod.ClipSegment, start_s: float, source_time: float) -> float:
    mapped = edlmod.source_to_output(seg, start_s, source_time)
    if mapped is not None:
        return mapped
    t = min(max(source_time, seg.in_), seg.out)
    played = edlmod.natural_time(seg.out - seg.in_, seg.speed, t - seg.in_)
    return start_s + played / edlmod.speed_scale(seg)


def timeline_words(
    edl: edlmod.Edl, transcripts: Mapping[str, Transcript], lay: edlmod.Layout
) -> list[TimelineWord]:
    """Every heard word on the output timeline, in time order.

    For each clip segment whose audio goes to the voice bus
    (``edl.clip_audio_bus``), the words of its source's transcript that fall
    inside ``[in, out)`` are carried through ``edl.source_to_output``.
    ``transcripts`` is keyed by source id (a key equal to the source's path
    also works). A word a cut lands inside is kept with the heard part's
    times and ``clipped`` set.
    """
    out: list[tuple[float, int, TimelineWord]] = []
    for span in lay.spans:
        if span.kind != "clip":
            continue
        seg = edl.segment(span.id)
        if not isinstance(seg, edlmod.ClipSegment) or edlmod.clip_audio_bus(seg) != "voice":
            continue
        transcript = transcripts.get(seg.source)
        if transcript is None:
            src = edl.sources.get(seg.source)
            transcript = transcripts.get(str(src.path)) if src is not None else None
        if transcript is None:
            continue
        for w in transcript.all_words():
            if w.end <= seg.in_ + _EPS and w.end - w.start > _EPS:
                continue
            if w.start >= seg.out - _EPS:
                continue
            if w.end < seg.in_ - _EPS:
                continue
            clipped = w.start < seg.in_ - _EPS or w.end > seg.out + _EPS
            s_src = max(w.start, seg.in_)
            e_src = min(w.end, seg.out)
            start = _out_time(seg, span.start_s, s_src)
            end = max(start, _out_time(seg, span.start_s, e_src))
            out.append(
                (
                    start,
                    span.index,
                    TimelineWord(
                        word=w.word,
                        shown=w.shown,
                        start=round(max(0.0, start), 4),
                        end=round(max(0.0, end), 4),
                        segment=seg.id,
                        source=seg.source,
                        source_start=w.start,
                        source_end=w.end,
                        clipped=clipped,
                    ),
                )
            )
    out.sort(key=lambda item: (item[0], item[1]))
    return [tw for _, _, tw in out]


# ================================================================ the tool


def _expand(paths: Sequence[str], config: Config) -> list[Path]:
    """Files named by ``paths``: files, folders (recursive, ``MEDIA_SUFFIXES``) and globs."""
    found: dict[str, Path] = {}

    def add_dir(folder: Path) -> None:
        # rglob does not descend into linked folders; a linked file is read only when it
        # leads inside the roots, and is skipped otherwise.
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() not in MEDIA_SUFFIXES or p.name.startswith("."):
                continue
            real = _files.readable(p, config)
            if real is not None:
                found.setdefault(str(real), real)

    for entry in paths:
        text = str(entry).strip()
        if not text:
            continue
        if _GLOB_CHARS.search(text):
            pattern = Path(text).expanduser()
            if not pattern.is_absolute():
                pattern = config.base_dir / pattern
            matches = sorted(globmod.glob(str(pattern), recursive=True))
            if not matches:
                raise NotFound(
                    f"no file matches {text}", fix="check the pattern, or pass the files themselves"
                )
            for m in matches:
                try:
                    real = config.resolve_read(m)
                except CutsceneError:
                    # A match that leads out of the roots is skipped, not read.
                    continue
                if real.is_dir():
                    add_dir(real)
                elif real.is_file():
                    found.setdefault(str(real), real)
            continue
        real = config.resolve_read(text)
        if real.is_dir():
            add_dir(real)
        else:
            found.setdefault(str(real), real)
    return list(found.values())


def _flag_line(path: str, t: Transcript) -> str | None:
    parts: list[str] = []
    if t.no_speech:
        parts.append(_no_speech_reason(t))
    hall = [f for f in t.review_flags if f.kind == "hallucination"]
    if hall:
        at = ", ".join(f"{f.start:.2f} s" for f in hall[:3] if f.start is not None)
        parts.append(f"{len(hall)} likely hallucination(s) at {at}")
    dropped = int(t.extra.get("dropped_in_silence", 0) or 0)
    if dropped:
        parts.append(f"{dropped} word(s) dropped inside silent spans")
    low = [f for f in t.review_flags if f.kind == "low_confidence"]
    if low:
        parts.append(f"low confidence in {len(low)} phrase(s)")
    if t.timing == "asr" and t.segments:
        parts.append("no speech edges found, word times are the recognizer's")
    if not parts:
        return None
    line = f"{path}: " + "; ".join(parts)
    return line if len(line) <= 240 else line[:237] + "..."


def _cap_flag_lines(lines: Sequence[str], *, budget: int, index: str) -> list[str]:
    """At most ``LINE_LIMIT`` flag lines whose estimated tokens fit ``budget``.

    Lines are kept in order. When some do not fit, the last kept line says how
    many more files need a look and names the index whose entries carry each
    file's review flags. The flags share ``budget_tokens`` with the packed text,
    so a call over many flagged files stays within ``budget_tokens`` + 250.
    """
    kept: list[str] = []
    used = 0
    for i, line in enumerate(lines):
        rest = len(lines) - i
        cost = estimate_tokens(line)
        tail = f"{rest} more file(s) need a look; see review_flags in {index}"
        room_for_tail = estimate_tokens(tail) if rest > 1 else 0
        if len(kept) < LINE_LIMIT - 1 and used + cost + room_for_tail <= budget:
            kept.append(line)
            used += cost
            continue
        if rest == 1 and len(kept) < LINE_LIMIT and used + cost <= budget:
            kept.append(line)
            return kept
        kept.append(tail)
        return kept
    return kept


@tool(name="transcribe")
def transcribe_tool(args: TranscribeInput, ctx: ToolContext) -> ToolResult[TranscribeOutput]:
    """Transcribe every file in ``paths`` and return the packed text within ``budget_tokens``."""
    config = ctx.config
    files = _expand(args.paths, config)
    if not files:
        raise NotFound(
            "no video or audio file was found in paths",
            fix="pass video or audio files, folders or globs inside the footage roots",
        )
    engine = pick_engine(args.engine, config)
    model_name = _model_for(engine, args.model, config)

    with_audio: list[Path] = []
    skipped: list[str] = []
    unreadable: list[str] = []
    for f in files:
        state = _audio_state(f)
        if state:
            with_audio.append(f)
        elif state is None:
            unreadable.append(config.display_path(f))
        else:
            skipped.append(config.display_path(f))
    if not with_audio:
        if unreadable and not skipped:
            raise InvalidInput(
                f"none of the {len(files)} file(s) is a media file ffprobe can read",
                code="not_media",
                fix="pass video or audio files",
            )
        raise InvalidInput(
            f"none of the {len(files)} file(s) has an audio stream",
            code="no_audio",
            fix="pass video or audio files that carry sound",
        )
    with_audio.sort(key=lambda p: config.display_path(p))

    n = len(with_audio)
    done: list[tuple[str, Transcript, bool, Path]] = []
    failed: list[str] = []
    first_error: ToolError | None = None
    for i, f in enumerate(with_audio):
        ctx.check_cancelled()
        shown = config.display_path(f)
        ctx.report(i, n, f"transcribing {shown}")

        def step(frac: float, i: int = i, shown: str = shown) -> None:
            ctx.report(i + max(0.0, min(1.0, frac)), n, f"transcribing {shown}")
            if ctx.cancelled():
                raise Cancelled("the call was cancelled")

        try:
            t, cached, entry = _transcribe(
                f,
                config,
                engine=engine.name,
                model=args.model,
                language=args.language,
                use_cache=True,
                progress=step,
            )
        except Cancelled:
            raise
        except ToolError as exc:
            first_error = first_error or exc
            failed.append(f"{shown}: failed: {exc.message}"[:240])
            continue
        done.append((shown, t, cached, entry))
    ctx.report(n, n, "transcribed")
    if not done and first_error is not None:
        raise first_error

    transcripts = [t for _, t, _, _ in done]
    packed_full, _ = pack_text(transcripts)
    call_key = cache_key(
        tuple((shown, entry.stem) for shown, _, _, entry in done), "packed", CACHE_VERSION
    )
    packed_path = config.cache_path("transcribe", call_key, ".packed.txt")
    _write_text(config, packed_path, packed_full)
    entries = [
        TranscriptEntry(
            path=shown,
            transcript=config.display_path(entry),
            words=sum(len(s.words) for s in t.segments),
            duration_s=t.duration_s,
            no_speech=t.no_speech,
            silent_s=round(sum(sp.end - sp.start for sp in t.silent_spans), 3),
            flags=len(t.review_flags),
            cached=cached,
        )
        for shown, t, cached, entry in done
    ]
    index = TranscriptIndex(
        engine=engine.name,
        model=model_name,
        packed=config.display_path(packed_path),
        files=entries,
    )
    index_path = config.cache_path("transcribe", call_key, ".index.json")
    _write_text(config, index_path, index.to_json())

    lines = _cap_flag_lines(
        failed + [line for shown, t, _, _ in done if (line := _flag_line(shown, t))],
        budget=max(FLAG_BUDGET_MIN, args.budget_tokens // 4),
        index=config.display_path(index_path),
    )
    flag_tokens = sum(estimate_tokens(line) for line in lines)
    text_budget = max(0, args.budget_tokens - flag_tokens)
    text, truncated = truncate_to_tokens(packed_full, text_budget)

    warnings: list[str] = []
    for names, why in (
        (skipped, "without an audio stream"),
        (unreadable, "that ffprobe cannot read"),
    ):
        if names:
            listed = ", ".join(names[:5]) + (
                f" and {len(names) - 5} more" if len(names) > 5 else ""
            )
            warnings.append(f"{len(names)} file(s) {why} were skipped: {listed}")
    result = TranscribeOutput(
        count=len(done),
        words=sum(e.words for e in entries),
        duration_s=round(sum(e.duration_s for e in entries), 3),
        text=text,
        text_tokens=estimate_tokens(text),
        truncated=truncated,
        packed=config.display_path(packed_path),
        flags=lines,
        detail=config.display_path(index_path),
        engine=engine.name,
        cached=sum(1 for e in entries if e.cached),
    )
    return ToolResult(result=result, warnings=warnings)

"""Measuring a reference: the analyzer pipeline, ``measure_style`` and ``analyze``.

Owned by module R1. The pipeline has eight steps (docs/reference-edits.md
describes what each measures):

1. Probe and hash; frame times from timestamps; the active picture from
   ``cropdetect`` (letterboxing is a trait); the color group unmeasured for an
   HLG or PQ reference, since this ffmpeg may have no tone mapper.
2. A streaming 270 px proxy with ``scdet`` scores on the side
   (:func:`cutscene.reference._detect.media.scan_video`).
3. Hard cuts and 4. transition windows (:mod:`cutscene.reference.shots`).
5. English speech through M2's ``transcribe_file``, skipped when ``words`` is
   given or ``asr`` is false.
6. Text and face rectangles at 4 frames per second through the Apple Vision
   helper, after speech recognition (the two contend for the same hardware).
7. Caption events matched to the words, edges refined to the frame.
8. Persistent overlays, punch-in fits across cuts, color per shot, audio
   (M3's ``measure_loudness``, ``beat_grid``, ``decode_mono``,
   ``speech_regions``), opening and ending.

Files under ``<cache>/reference/<ref>/``: ``style.json`` (``style/1``),
``profile.json`` (``reference/1``), ``evidence/shots.json``,
``evidence/captions.json``, ``evidence/sheet.jpg``, ``timings.json`` and
``warnings.json`` (the first answer's warnings, which a cached answer repeats).

Stated limits: cuts less than 6 frames apart are not detected until the cut
ladder of gate (b) measures the detector at 4, 3 and 2 frames; a caption plate
that fades is timed where its text becomes legible, about the fade short;
caption targets need English speech and macOS. ``[reference] max_seconds`` is
60 until the memory test of gate (f) passes on CI: a longer reference is
measured over its first 60 s.

Error codes: ``use_file``, ``protected``, ``pack_read_only``,
``not_a_video``, ``nothing_measured``, ``media_not_deleted``,
``reference_extra_missing``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import resource
import shutil
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cutscene.config import Config, cache_key, data_dir
from cutscene.errors import (
    Cancelled,
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    Refused,
    ToolError,
    Unavailable,
)
from cutscene.reference import shots as shot_mod
from cutscene.reference._detect import audio as audio_mod
from cutscene.reference._detect import color as color_mod
from cutscene.reference._detect import evidence as evidence_mod
from cutscene.reference._detect import media
from cutscene.reference._detect import overlay as overlay_mod
from cutscene.reference._detect import profile as profile_mod
from cutscene.reference._detect import targets as targets_mod
from cutscene.reference._detect import text as text_mod
from cutscene.reference._detect import zoom as zoom_mod
from cutscene.reference.models import (
    USED_CONFIDENCE,
    Analysis,
    FetchedReference,
    Measure,
    ProfileSource,
    ReferenceProfile,
    UnmeasuredReason,
    has_confidence_field,
    make_target,
)
from cutscene.schemas.pack import StyleSource, StyleTargets
from cutscene.schemas.transcript import Word

__all__ = [
    "ANALYZER",
    "MAX_SECONDS",
    "VALIDATED_ENGINE",
    "Pipeline",
    "analyze",
    "measure_style",
    "reference_dir",
    "reference_setting",
    "run_pipeline",
    "unmeasured_lines",
]

ANALYZER = "cutscene-reference/2"
"""Analyzer name and version; part of every cache key and of every profile."""

MAX_SECONDS = 60.0
"""Longest span measured until the streaming memory test of gate (f) passes on CI."""

VALIDATED_ENGINE = ("mlx-whisper", "large-v3-turbo")
"""The only speech engine and model the word-dependent targets were validated with."""

UNMEASURED_LIMIT_DEFAULT = 12
OCR_HZ = 4.0
OCR_BATCH = 16
ProgressFn = Callable[[float, str], None]

BEAT_S = 1.0
"""Seconds without a report after which the heartbeat reports. The contract allows 5 s between reports.

The margin is for C calls that hold the GIL and so delay the heartbeat thread:
on a real 30 s reel, with BEAT_S at 2.0, speech recognition (model load and
decode) left one gap of 4.19 s at a load average of 48 to 99.
"""

STAGE_RISE_S = 20.0
"""Seconds after which a blocking stage's heartbeat is 45% of the way through the stage."""

STAGES: tuple[tuple[str, float], ...] = (
    ("fingerprint", 0.02),
    ("probe_hash", 0.03),
    ("active_picture", 0.06),
    ("speech", 0.2),
    ("decode_proxy_scdet", 0.45),
    ("text", 0.65),
    ("shots_transitions", 0.7),
    ("captions_graphics", 0.75),
    ("punch_ins", 0.8),
    ("color", 0.85),
    ("audio", 0.92),
    ("targets", 0.96),
    ("write", 0.99),
)
"""The pipeline's stages in order, each with the progress fraction reported when it ends."""


def reference_setting(config: Config, name: str, default: Any) -> Any:
    """A ``[reference]`` setting: ``config.reference.<name>``, then ``config.reference_<name>``, then ``default``."""
    table = getattr(config, "reference", None)
    if table is not None:
        value = table.get(name) if isinstance(table, dict) else getattr(table, name, None)
        if value is not None:
            return value
    value = getattr(config, f"reference_{name}", None)
    return default if value is None else value


def reference_dir(config: Config, ref: str) -> Path:
    """The folder of one reference in the cache."""
    return config.cache_path("reference", ref)


def _unmeasured_limit() -> int:
    try:
        from cutscene.schemas import tools as tool_models

        return int(getattr(tool_models, "UNMEASURED_LIMIT", UNMEASURED_LIMIT_DEFAULT))
    except ImportError:
        return UNMEASURED_LIMIT_DEFAULT


def unmeasured_lines(reasons: Sequence[UnmeasuredReason]) -> list[str]:
    """One line per reason with its count and groups, at most ``UNMEASURED_LIMIT``."""
    lines = []
    for u in reasons:
        if not u.groups and u.reason.startswith("not measured in"):
            continue
        plural = "target" if u.count == 1 else "targets"
        groups = f" ({', '.join(u.groups)})" if u.groups else ""
        lines.append(f"{u.reason}: {u.count} {plural}{groups}")
    limit = _unmeasured_limit()
    if len(lines) > limit:
        rest = len(lines) - (limit - 1)
        lines = lines[: limit - 1] + [f"{rest} more reasons in profile.json"]
    return lines


# ---------------------------------------------------------------- the pipeline


@dataclass
class Pipeline:
    """Everything one run of the analyzer produced."""

    facts: media.Facts
    span: tuple[float, float]
    active_box: tuple[int, int, int, int]
    readings: targets_mod.Readings
    rows: list[targets_mod.TargetRow]
    unmeasured: list[UnmeasuredReason]
    confidences: dict[str, float]
    extra: dict[str, Measure]
    traits: dict[str, Any]
    shots_doc: dict[str, Any]
    captions: list[dict[str, Any]]
    shot_spans: list[tuple[float, float]]
    sheet_frames: dict[int, np.ndarray]
    times: np.ndarray
    timings: dict[str, float]
    warnings: list[str]
    environment: dict[str, str]
    peak_rss_mb: float = 0.0
    peaks: dict[str, float] = field(default_factory=dict)

    def values(self) -> dict[str, float]:
        return {r.name: float(r.value) for r in self.rows}


class _Clock:
    """Stage timings, cancellation checks and progress reports at least every :data:`BEAT_S` seconds.

    Stages that report as they go (decode, text, punch-ins) call
    :meth:`report`. A stage that blocks in one call, such as the file hash
    (a full read below 2 GiB), speech recognition (M2's mlx engine reports
    only at its start and end) or the shot pass, is covered by a heartbeat: a daemon thread reports a fraction
    that rises toward the running stage's end, without reaching it, whenever
    no report went out for :data:`BEAT_S`. The blocking call stays on the
    calling thread, so an MLX model keeps the thread it was loaded on. Reports
    only go forward, and they are sent one at a time under a lock.
    """

    def __init__(self, progress: ProgressFn | None, cancelled: Callable[[], bool] | None) -> None:
        self.started = time.perf_counter()
        self.last = self.started
        self.timings: dict[str, float] = {}
        self.peaks: dict[str, float] = {}
        self.progress = progress
        self.cancelled = cancelled
        self._lock = threading.Lock()
        self._done = 0.0
        self._stage = 0
        self._stage_at = self.started
        self._reported_at = self.started
        self._beat_s = float(BEAT_S)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if progress is not None:
            self._thread = threading.Thread(
                target=self._beat, name="reference-progress", daemon=True
            )
            self._thread.start()

    def stage(self, name: str, done: float) -> None:
        now = time.perf_counter()
        self.timings[name] = round(now - self.last, 3)
        self.peaks[name] = _peak_rss_mb()
        self.last = now
        with self._lock:
            names = [s[0] for s in STAGES]
            self._stage = names.index(name) + 1 if name in names else self._stage
            self._stage_at = now
            self._emit(done, name)
        self.check()

    def report(self, done: float, message: str) -> None:
        """Report ``done`` (0 to 1) with a short message; a report that does not move forward is dropped."""
        if self.progress is None:
            return
        with self._lock:
            self._emit(done, message)

    def check(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise Cancelled("the analysis was cancelled", code="cancelled")

    def close(self) -> None:
        """Stop the heartbeat thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _emit(self, done: float, message: str) -> None:
        # The caller holds self._lock.
        if self.progress is None or done <= self._done:
            return
        self._done = done
        self._reported_at = time.perf_counter()
        self.progress(done, message)

    def _beat(self) -> None:
        poll = max(0.05, min(0.5, self._beat_s / 4.0))
        while not self._stop.wait(poll):
            with self._lock:
                now = time.perf_counter()
                if now - self._reported_at < self._beat_s or self._stage >= len(STAGES):
                    continue
                name, high = STAGES[self._stage]
                low = STAGES[self._stage - 1][1] if self._stage else 0.0
                elapsed = now - self._stage_at
                rise = low + (high - low) * 0.9 * elapsed / (elapsed + STAGE_RISE_S)
                done = max(rise, self._done + (high - self._done) * 0.02)
                try:
                    self._emit(done, f"{name} {elapsed:.0f} s")
                except Exception:  # noqa: BLE001 - progress is best effort
                    self._reported_at = now


def _peak_rss_mb() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    scale = 1.0 / (1024 * 1024) if sys.platform == "darwin" else 1.0 / 1024
    return round(max(own, kids) * scale, 1)


def _engine_label(engine: str | None, model: str | None) -> str:
    return f"{engine or 'unknown'} {model or ''}".strip()


def _words_from(items: Sequence[Word], start: float, end: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for w in items:
        if w.end < start or w.start > end:
            continue
        for tok in text_mod.norm_tokens(w.word) or []:
            out.append(
                {
                    "word": w.word,
                    "norm": tok,
                    "start": max(0.0, float(w.start) - start),
                    "end": max(0.0, float(w.end) - start),
                    "p": float(w.probability) if w.probability is not None else 1.0,
                }
            )
    out.sort(key=lambda d: (d["start"], d["end"]))
    return out


def _speech(
    facts: media.Facts,
    config: Config,
    span: tuple[float, float],
    words: Sequence[Word] | None,
    asr: bool,
    warnings: list[str],
    progress: Callable[[float], None] | None,
    forget: bool = False,
) -> tuple[list[dict[str, Any]], str, str, bool]:
    """Words in span time, the reason speech is unmeasured (or ""), the method, and whether it is validated.

    With ``forget`` (a fetched file), the transcript M2 writes into the cache
    is deleted once it is read, so no text of a fetched reference remains.
    """
    if words is not None:
        got = _words_from(words, span[0], span[1])
        if not got:
            return [], "no spoken words were given", "", True
        return got, "", "words given by the caller", True
    if not asr:
        return [], "speech recognition turned off", "", True
    if not facts.has_audio:
        return [], "no audio stream", "", True
    try:
        transcript = _transcribe(facts.path, config, progress, forget=forget)
    except Unavailable:
        warnings.append("No speech engine is installed; caption and word targets are unmeasured.")
        return [], "no speech engine", "", True
    except (NotFound, InvalidInput):
        return [], "no speech found", "", True
    except ToolError as exc:
        warnings.append(
            f"Speech recognition failed ({exc.code}); caption and word targets are unmeasured."
        )
        return [], "speech recognition failed", "", True
    if transcript.language not in (None, "en", "english"):
        return [], "the speech is not English", "", True
    items = [w for seg in transcript.segments if _heard(seg) for w in seg.words]
    got = _words_from(items, span[0], span[1])
    if len(got) < 3:
        return [], "no English speech found", "", True
    label = _engine_label(transcript.engine, transcript.model)
    validated = transcript.engine == VALIDATED_ENGINE[0] and VALIDATED_ENGINE[1] in (
        transcript.model or ""
    )
    return got, "", f"speech: {label}", validated


def _transcribe(
    path: Path, config: Config, progress: Callable[[float], None] | None, *, forget: bool
) -> Any:
    """M2's ``transcribe_file``; with ``forget``, the cache files it added are deleted afterwards."""
    from cutscene.core.transcribe import transcribe_file

    if not forget:
        return transcribe_file(path, config=config, progress=progress)
    folder = config.cache_path("transcribe", "probe").parent
    before = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    try:
        return transcribe_file(path, config=config, progress=progress, use_cache=False)
    finally:
        if folder.is_dir():
            for p in folder.iterdir():
                if p.name not in before:
                    with contextlib.suppress(OSError):
                        p.unlink()


def _heard(seg: Any) -> bool:
    """False for a segment that is a known recognizer phrase for silence or music, or heard at mean probability under 0.5.

    Over a music bed with no voice, a recognizer prints short low-probability
    phrases and stock endings; a finished fashion reel read six such words.
    """
    from cutscene.schemas.transcript import KNOWN_HALLUCINATIONS

    text = (
        " ".join(w.word for w in seg.words).strip().lower()
        or str(getattr(seg, "text", "")).strip().lower()
    )
    norm = " ".join(text_mod.norm_tokens(text))
    if norm in {" ".join(text_mod.norm_tokens(h)) for h in KNOWN_HALLUCINATIONS}:
        return False
    probs = [float(w.probability) for w in seg.words if w.probability is not None]
    return not probs or float(np.mean(probs)) >= 0.5


def _drop_noise_words(
    words: list[dict[str, Any]], card_start: float | None
) -> list[dict[str, Any]]:
    """Drop words that start on the end card and isolated words heard at probability under 0.6."""
    keep = []
    for i, w in enumerate(words):
        on_card = card_start is not None and w["start"] >= card_start + 0.2
        gap_prev = w["start"] - words[i - 1]["end"] if i > 0 else 99.0
        gap_next = words[i + 1]["start"] - w["end"] if i + 1 < len(words) else 99.0
        isolated = min(gap_prev, gap_next) > 1.5 and w["p"] < 0.6
        if not (on_card or isolated):
            keep.append(w)
    return keep


def _ocr(
    facts: media.Facts,
    config: Config,
    span: tuple[float, float] | None,
    box: tuple[int, int, int, int],
    work: Path,
    times: np.ndarray,
    clock: _Clock,
    warnings: list[str],
) -> tuple[list[dict[str, Any]], str]:
    helper, reason = text_mod.find_vision_helper(config)
    if helper is None:
        warnings.append(
            f"Text recognition is unavailable ({reason}); 22 caption, graphics and ending targets are unmeasured."
        )
        return [], reason
    n = len(times)
    fps = (n - 1) / max(float(times[-1] - times[0]), 1e-6) if n > 1 else 30.0
    every = max(1, int(round(fps / OCR_HZ)), int(math.ceil(n / 900)))
    frames = media.extract_every(
        facts, every=every, span=span, active_box=box, out_dir=work / "ocr"
    )
    frames = [(i, p) for i, p in frames if i < n]
    raw: list[dict[str, Any]] = []
    try:
        for start in range(0, len(frames), OCR_BATCH):
            part = frames[start : start + OCR_BATCH]
            raw += text_mod.run_vision(helper, [p for _, p in part], work)
            clock.check()
            clock.report(0.45 + 0.2 * min(1.0, (start + len(part)) / max(len(frames), 1)), "text")
    except (RuntimeError, OSError, ValueError) as exc:
        warnings.append(
            f"Text recognition failed ({exc}); caption and graphics targets are unmeasured."
        )
        return [], "text recognition failed"
    unread = sum(1 for r in raw if r.get("missing") or "error" in r)
    if unread > 0.05 * len(frames):
        warnings.append(
            f"Text recognition read {len(frames) - unread} of {len(frames)} frames; the other {unread} count as frames without text."
        )
    w, h = box[2], box[3]
    samples = []
    prev = -1
    for (fi, path), r in zip(frames, raw, strict=True):
        iw, ih = float(r.get("w") or w), float(r.get("h") or h)
        sx, sy = w / iw, h / ih
        lines = []
        for ln in r.get("text", []) or []:
            b = ln.get("box", [0, 0, 0, 0])
            words = [
                {
                    "s": wd.get("s", ""),
                    "box": [
                        wd["box"][0] * sx,
                        wd["box"][1] * sy,
                        wd["box"][2] * sx,
                        wd["box"][3] * sy,
                    ],
                }
                for wd in ln.get("words", []) or []
                if "box" in wd
            ]
            lines.append(
                {
                    "s": ln.get("s", ""),
                    "c": float(ln.get("c", 0.0)),
                    "box": [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy],
                    "words": words,
                }
            )
        faces = [
            {
                "box": [f["box"][0] * sx, f["box"][1] * sy, f["box"][2] * sx, f["box"][3] * sy],
                "c": f.get("c", 0.0),
            }
            for f in r.get("faces", []) or []
        ]
        samples.append(
            {
                "frame": fi,
                "t": float(times[fi]),
                "prev_frame": prev,
                "path": path,
                "text": lines,
                "faces": faces,
            }
        )
        prev = fi
    return samples, ""


def _valid_cells(
    samples: Sequence[dict[str, Any]], box: tuple[int, int, int, int]
) -> np.ndarray | None:
    """Cells of the 6 by 8 grid that text covers by more than half are left out of the cut test."""
    if not samples:
        return None
    w, h = box[2], box[3]
    mask = np.zeros((media.CELL_ROWS * 8, media.CELL_COLS * 8), bool)
    for s in samples:
        for ln in s["text"]:
            x, y, bw, bh = ln["box"]
            x0, y0 = int(max(0, x) / w * mask.shape[1]), int(max(0, y) / h * mask.shape[0])
            x1 = int(math.ceil(min(w, x + bw) / w * mask.shape[1]))
            y1 = int(math.ceil(min(h, y + bh) / h * mask.shape[0]))
            mask[y0:y1, x0:x1] = True
    cover = mask.reshape(media.CELL_ROWS, 8, media.CELL_COLS, 8).mean(axis=(1, 3)).reshape(-1)
    valid = cover <= 0.5
    return valid if valid.any() else None


def _end_card(
    scan: media.Scan, cut_frames: Sequence[int], samples: Sequence[dict[str, Any]], text_ok: bool
) -> tuple[dict[str, float] | None, bool, dict[str, Any]]:
    """The end card, whether it could be judged, and its traits."""
    n = scan.n
    if not cut_frames:
        return None, False, {}
    s0 = int(cut_frames[-1])
    dur = float(scan.times[-1] - scan.times[s0]) + 1.0 / scan.fps_estimate()
    if not (1.0 <= dur <= 10.0):
        return None, True, {}
    seg = scan.store[s0:n].astype(np.float32)
    motion = float(np.abs(np.diff(seg, axis=0)).mean()) if len(seg) > 1 else 0.0
    if not text_ok:
        return None, False, {}
    has_text = any(s["frame"] >= s0 and s["text"] for s in samples)
    if motion < 1.0 and has_text:
        sd = float(seg.std(axis=(1, 2)).mean())
        background = "solid" if sd < 6 else "picture"
        return (
            {
                "start_s": float(scan.times[s0]),
                "duration_s": round(dur, 4),
                "start_frame": float(s0),
            },
            True,
            {"end_card_background": background},
        )
    return None, True, {}


def _captions(
    samples: list[dict[str, Any]],
    words: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    box: tuple[int, int, int, int],
    scan: media.Scan,
    card_start: float | None,
) -> tuple[list[dict[str, Any]], float | None, bool, dict[str, Any]]:
    cv2 = media.cv()
    w, h = box[2], box[3]
    samples = text_mod.classify_lines(samples, words, persistent, w, h, end_card_start=card_start)
    samples = text_mod.refine_titles(samples, w, h)
    events = text_mod.caption_events(samples)
    if not events:
        return [], None, False, {}
    sw, sh = scan.store.shape[2], scan.store.shape[1]
    events = text_mod.refine_boundaries(
        events, [s["frame"] for s in samples], scan.store, (sw / w, sh / h), scan.times
    )
    events, coverage = text_mod.align_to_speech(events, words)
    short, missing = text_mod.read_quality(events)
    noisy = short >= 0.2 or missing >= 0.15
    cues: list[dict[str, Any]] = []
    colors: list[str] = []
    accents: list[str] = []
    cases: list[str] = []
    xs: list[float] = []
    for e in events:
        nmid = len(e["samples"]) // 2
        best = max(
            enumerate(e["samples"]),
            key=lambda kv: (
                sum(1 for ln in kv[1]["text"] if ln.get("kind") == "caption"),
                -abs(kv[0] - nmid),
            ),
        )[1]
        lines = sorted(
            [ln for ln in best["text"] if ln.get("kind") == "caption"], key=lambda ln: ln["box"][1]
        )
        picks = sorted(
            {int(i) for i in np.linspace(0, len(e["samples"]) - 1, min(5, len(e["samples"])))}
        )
        imgs = []
        for i in picks:
            img = cv2.imread(str(e["samples"][i]["path"]))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                imgs.append(img)
        style = text_mod.text_style(imgs, lines) if imgs else {}
        if style.get("text_color"):
            colors.append(style["text_color"])
        if style.get("accent_color"):
            accents.append(style["accent_color"])
        cases.append(text_mod.case_style(e["text"]))
        ub = e["union_box"]
        cx = (ub[0] + ub[2] / 2.0) / w
        xs.append(cx)
        cues.append(
            {
                "start": float(e["start"]),
                "end": float(e["end"]),
                "start_frame": int(e["start_frame"]),
                "end_frame": int(e["end_frame"]),
                "box": [
                    round(ub[0] / w, 4),
                    round(ub[1] / h, 4),
                    round(ub[2] / w, 4),
                    round(ub[3] / h, 4),
                ],
                "cx": round(cx, 4),
                "cy": round((ub[1] + ub[3] / 2.0) / h, 4),
                "lines": max(1, len(lines)),
                "line_heights": [round(ln["box"][3] / h, 5) for ln in lines],
                "chars": [len(ln["s"]) for ln in lines],
                "words": len(text_mod.norm_tokens(e["text"])),
                "emphasis": bool(style.get("accent_words", 0) > 0),
                "lead_s": e.get("lead_s"),
                "hold_s": e.get("hold_s"),
                "text": e["text"],
            }
        )
    traits: dict[str, Any] = {}
    if cases:
        traits["caption_case"] = max(set(cases), key=cases.count)
    if xs:
        mx = float(np.median(xs))
        traits["caption_alignment"] = "left" if mx < 0.4 else "right" if mx > 0.6 else "center"
    if colors:
        traits["caption_text_color"] = max(set(colors), key=colors.count)
    if accents:
        traits["caption_emphasis_color"] = max(set(accents), key=accents.count)
    return cues, coverage, noisy, traits


def run_pipeline(
    path: Path,
    config: Config,
    *,
    span: tuple[float, float] | None = None,
    words: Sequence[Word] | None = None,
    asr: bool = True,
    cuts: Sequence[float] | None = None,
    platform: str = "local",
    work: Path,
    progress: ProgressFn | None = None,
    cancelled: Callable[[], bool] | None = None,
    forget_speech: bool = False,
    clock: _Clock | None = None,
) -> Pipeline:
    """Run the analyzer on a resolved file. ``work`` is a scratch folder the caller deletes.

    ``forget_speech`` is set for a fetched file: its transcript is not kept in the cache.
    ``progress`` hears from the pipeline at least every :data:`BEAT_S` seconds. A
    caller that already started a ``clock`` (for the file hash) passes it, and
    then ``progress`` and ``cancelled`` are the clock's and the caller closes it.
    """
    own_clock = clock is None
    if clock is None:
        clock = _Clock(progress, cancelled)
    try:
        return _pipeline(
            path,
            config,
            span=span,
            words=words,
            asr=asr,
            cuts=cuts,
            platform=platform,
            work=work,
            clock=clock,
            forget_speech=forget_speech,
        )
    finally:
        if own_clock:
            clock.close()


def _pipeline(
    path: Path,
    config: Config,
    *,
    span: tuple[float, float] | None,
    words: Sequence[Word] | None,
    asr: bool,
    cuts: Sequence[float] | None,
    platform: str,
    work: Path,
    clock: _Clock,
    forget_speech: bool,
) -> Pipeline:
    cancelled = clock.cancelled
    cv2 = media.cv()
    warnings: list[str] = []
    facts = media.probe_facts(path, config)
    clock.stage("probe_hash", 0.03)
    max_s = float(reference_setting(config, "max_seconds", MAX_SECONDS))
    if span is not None:
        s0, s1 = max(0.0, float(span[0])), min(facts.duration_s, float(span[1]))
        if s1 - s0 < 2.0:
            raise InvalidInput(
                f"the span {span[0]:g}:{span[1]:g} leaves {max(s1 - s0, 0):.2f} s of a {facts.duration_s:.2f} s file",
                fix=f"pass a span of at least 2 s inside 0:{facts.duration_s:.2f}",
            )
        if s1 - s0 > max_s:
            s1 = s0 + max_s
            warnings.append(
                f"Measured {max_s:g} s from {s0:g} s; longer spans wait for the streaming memory test."
            )
        used_span: tuple[float, float] | None = (s0, s1)
    elif facts.duration_s > max_s:
        used_span = (0.0, max_s)
        warnings.append(f"Measured the first {max_s:g} s of {facts.duration_s:.1f} s.")
    else:
        used_span = None
    span_t = used_span or (0.0, facts.duration_s)
    box = media.detect_active_box(facts, used_span)
    letterboxed = box != (0, 0, facts.width, facts.height)
    clock.stage("active_picture", 0.06)

    def asr_progress(frac: float) -> None:
        clock.report(0.06 + 0.14 * frac, "speech")

    spoken, speech_reason, words_method, validated = _speech(
        facts, config, span_t, words, asr, warnings, asr_progress, forget_speech
    )
    clock.stage("speech", 0.2)

    def scan_progress(frac: float) -> None:
        clock.report(0.2 + 0.25 * frac, "decode")
        clock.check()

    scan = media.scan_video(
        facts, span=used_span, active_box=box, progress=scan_progress, cancelled=cancelled
    )
    if float(scan.luma_p99.max(initial=0.0)) < 16.0:
        raise Refused(
            f"every frame of {facts.name} is black, as protected playback records",
            code="protected",
            fix="save the video with the platform's own download button and pass that file",
        )
    clock.stage("decode_proxy_scdet", 0.45)
    samples, text_reason = _ocr(facts, config, used_span, box, work, scan.times, clock, warnings)
    clock.stage("text", 0.65)
    w, h = box[2], box[3]
    persistent = text_mod.find_persistent(samples, w, h) if samples else []
    shotlist = shot_mod.find_boundaries(scan, valid_cells=_valid_cells(samples, box))
    boundaries = list(shotlist.boundaries)
    clock.stage("shots_transitions", 0.7)

    fps = scan.fps_estimate()
    n = scan.n
    duration = float(scan.times[-1]) + 1.0 / fps
    # One row per boundary: (time of the new shot, kind, confidence, window length or None, frame).
    marks: list[tuple[float, str, float, float | None, int]] = []
    if cuts is not None:
        for f in sorted({int(np.argmin(np.abs(scan.times - t))) for t in cuts if 0 < t < duration}):
            if f >= 2:
                marks.append((float(scan.times[f]), "hard_cut", 1.0, None, f))
        cut_frames = [m[4] for m in marks]
    else:
        cut_frames = shotlist.cut_frames()
        for b in boundaries:
            if b.end_frame is None:
                marks.append((float(scan.times[b.frame]), b.kind, b.confidence, None, b.frame))
            else:
                e = min(b.end_frame, n - 1)
                mid_t = float((scan.times[b.frame] + scan.times[e]) / 2.0 + 0.5 / fps)
                marks.append((mid_t, b.kind, b.confidence, float(b.duration_s), b.frame))
    end_card, card_known, card_traits = _end_card(scan, cut_frames, samples, not text_reason)
    card_start = end_card["start_s"] if end_card else None
    body_end = card_start if card_start is not None else duration
    body = [m for m in marks if m[0] < body_end - 1e-3]
    body_cuts = [m[0] for m in body]
    body_kinds = [m[1] for m in body]
    body_confs = [m[2] for m in body]
    body_windows = [m[3] for m in body if m[3] is not None]
    hard_frames = [m[4] for m in body if m[1] == "hard_cut"]
    edges = [0.0, *body_cuts, body_end]
    shot_lengths = [b - a for a, b in zip(edges[:-1], edges[1:], strict=False) if b - a > 1e-3]
    if len(shot_lengths) >= 3 and float(np.median(shot_lengths)) * fps <= 10:
        warnings.append(
            f"Median shot is {float(np.median(shot_lengths)) * fps:.0f} frames; cuts less than 6 frames apart are not detected."
        )
    if spoken:
        spoken = _drop_noise_words(spoken, card_start)
        if len(spoken) < 3 and words is None:
            spoken, speech_reason = [], "no English speech found"

    # Captions, graphics, faces and the first frame.
    captions: list[dict[str, Any]] = []
    coverage: float | None = None
    noisy = False
    traits: dict[str, Any] = {"letterboxed": letterboxed, **card_traits}
    caption_frame0: bool | None = None
    if samples and spoken and not speech_reason:
        captions, coverage, noisy, cap_traits = _captions(
            samples, spoken, persistent, box, scan, card_start
        )
        traits.update(cap_traits)
        caption_frame0 = any(ln.get("kind") == "caption" for ln in samples[0]["text"])
        if noisy:
            warnings.append(
                "The caption read is noisy (short or unmatched events); caption targets carry half confidence."
            )
    body_frames = [i for i in sorted(scan.samples) if scan.times[i] < body_end]
    if len(body_frames) > 240:
        body_frames = [body_frames[int(k)] for k in np.linspace(0, len(body_frames) - 1, 240)]
    static = overlay_mod.static_overlays([scan.samples[i] for i in body_frames], (w, h))
    graphic: dict[str, Any] | None = None
    graphic_frame0: bool | None = None
    if samples:
        body_samples = [s for s in samples if card_start is None or s["t"] < card_start]
        pers = text_mod.find_persistent(body_samples, w, h) if body_samples else []
        items = [it for it in static.get("items", []) if float(it["on_screen_share"]) >= 0.9]
        if pers:
            b = pers[0]["box"]
            graphic = {"box": [b[0] / w, b[1] / h, b[2] / w, b[3] / h], "kind": "text"}
            graphic_frame0 = 0 in pers[0]["samples"]
        elif items:
            b = items[0]["box"]
            graphic = {"box": [b[0] / w, b[1] / h, b[2] / w, b[3] / h], "kind": "mark"}
            graphic_frame0 = True
        else:
            graphic_frame0 = False
        face_rows = []
        counted = 0
        for s in body_samples:
            counted += 1
            fs = s.get("faces") or []
            if fs:
                f0 = max(fs, key=lambda f: f["box"][2] * f["box"][3])
                fx, fy, fw, fh = f0["box"]
                face_rows.append(((fy + fh / 2) / h, fh / h))
        faces = (
            {
                "cy": float(np.median([r[0] for r in face_rows])),
                "h": float(np.median([r[1] for r in face_rows])),
                "share": len(face_rows) / max(counted, 1),
                "n": float(len(face_rows)),
            }
            if face_rows
            else None
        )
        titles = sum(1 for s in body_samples if any(ln.get("kind") == "title" for ln in s["text"]))
        onscreen_share = titles / max(len(body_samples), 1)
    else:
        faces = None
        onscreen_share = None
    clock.stage("captions_graphics", 0.75)

    # Punch-ins across body hard cuts, and zooms within long shots.
    zoom_fits: list[tuple[str, float, float]] = []
    zoom_rows: list[dict[str, Any]] = []
    zoom_rate: float | None = None
    if hard_frames:
        short = 540
        zw, zh = media.proxy_size(w, h, short)
        need = [f for c in hard_frames for f in (c - 1, c)]
        frame_edges = [0, *hard_frames, int(np.searchsorted(scan.times, body_end - 1e-6))]
        within = [
            (a + 2, b - 3)
            for a, b in zip(frame_edges[:-1], frame_edges[1:], strict=False)
            if (b - a) / fps >= 2.0
        ]
        need += [f for pair in within for f in pair]
        files = media.extract_indices(
            facts, need, span=used_span, active_box=box, out_dir=work / "zoom", size=(zw, zh)
        )
        imgs = {i: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for i, p in files.items()}
        zs = zw / w
        ov = [list(p["box"]) for p in persistent] + [
            list(it["box"]) for it in static.get("items", [])
        ]
        ov += [
            [c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h] for c in captions
        ]
        mask = zoom_mod.overlay_mask(zh, zw, [[v * zs for v in b] for b in ov])
        for j, c in enumerate(hard_frames):
            if j % 8 == 7:
                clock.check()
                clock.report(0.75 + 0.05 * j / len(hard_frames), "punch_ins")
            fit = zoom_mod.similarity(imgs.get(c - 1), imgs.get(c), mask)
            kind, conf = zoom_mod.classify_scale(fit)
            if kind != "different_shot":
                zoom_fits.append((kind, float(fit.get("scale", 1.0)), conf))
            else:
                zoom_fits.append((kind, 1.0, 0.0))
            zoom_rows.append({"frame": c, "kind": kind, "confidence": conf, **fit})
        rates = []
        for fa, fb in within:
            fit = zoom_mod.similarity(imgs.get(fa), imgs.get(fb), mask)
            if fit.get("scale") and fit.get("inliers", 0) >= 25:
                dt = float(scan.times[min(fb, n - 1)] - scan.times[fa])
                if dt > 0:
                    rates.append(100.0 * (float(fit["scale"]) - 1.0) / dt)
        zoom_rate = float(np.median(rates)) if rates else None
        punch = [k for k, _s, _c in zoom_fits if k in ("punch_in", "punch_out")]
        if len(punch) >= 2:
            alternate = all(punch[i] != punch[i + 1] for i in range(len(punch) - 1))
            traits["punch_in_pattern"] = (
                "alternate"
                if alternate
                else "progressive"
                if set(punch) == {"punch_in"}
                else "mixed"
            )
    clock.stage("punch_ins", 0.8)

    # Color per body shot, overlays masked.
    shot_colors: list[dict[str, Any]] = []
    hdr = facts.hdr
    if not hdr:
        pmask = np.ones((scan.height, scan.width), bool)
        sx, sy = scan.width / w, scan.height / h
        boxes = [list(p["box"]) for p in persistent] + [
            list(it["box"]) for it in static.get("items", [])
        ]
        boxes += [
            [c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h] for c in captions
        ]
        for bx in boxes:
            pmask[
                max(0, int(bx[1] * sy) - 2) : int((bx[1] + bx[3]) * sy) + 3,
                max(0, int(bx[0] * sx) - 2) : int((bx[0] + bx[2]) * sx) + 3,
            ] = False
        sample_ids = np.array(sorted(scan.samples))
        sample_t = scan.times[sample_ids]
        for ta, tb in zip(edges[:-1], edges[1:], strict=False):
            inside = sample_ids[(sample_t >= ta) & (sample_t < tb)]
            if len(inside) == 0:
                inside = sample_ids[[int(np.argmin(np.abs(sample_t - (ta + tb) / 2)))]]
            picks = inside[np.linspace(0, len(inside) - 1, min(5, len(inside))).astype(int)]
            st = color_mod.mean_stats(
                [color_mod.frame_stats(scan.samples[int(i)], pmask) for i in picks]
            )
            st["from_s"], st["to_s"] = round(ta, 3), round(tb, 3)
            shot_colors.append(st)
        if shot_colors:
            mid = {
                k: float(
                    np.median([float(s[k]) for s in shot_colors if s.get(k) is not None] or [0.0])
                )
                for k in ("luma_p5", "luma_p50", "luma_p95", "chroma_mean")
            }
            nb = [float(s["neutral_b"]) for s in shot_colors if s.get("neutral_b") is not None]
            mid_any: dict[str, Any] = dict(mid)
            mid_any["neutral_b"] = float(np.median(nb)) if nb else None
            traits["look"] = color_mod.describe(mid_any)
    else:
        warnings.append("The reference is HDR (HLG or PQ); the color group is unmeasured.")
    clock.stage("color", 0.85)

    # Audio.
    loud: dict[str, float | None] | None = None
    aud: dict[str, Any] = {}
    tempo: float | None = None
    signal_first: float | None = None
    if facts.has_audio:
        from cutscene.core.loudness import decode_mono, measure_loudness, speech_regions

        try:
            mono = decode_mono(
                facts.path,
                sample_rate=audio_mod.SR,
                start_s=span_t[0] if used_span else None,
                duration_s=(span_t[1] - span_t[0]) if used_span else None,
            )
        except (InvalidInput, ToolError):
            mono = np.zeros(0, np.float32)
        if len(mono) > audio_mod.SR // 2:
            aud = audio_mod.analyse(mono, spoken, duration, card_start, body_cuts)
            rh = aud.get("rhythm")
            tempo = float(rh["bpm"]) if rh else None
            if aud.get("music_present") and not spoken and used_span is None:
                tempo = _beat_grid_tempo(facts.path, config, tempo)
            if speech_reason == "no speech engine":
                regions = speech_regions(mono, audio_mod.SR)
                signal_first = round(float(regions[0][0]), 3) if regions else None
        try:
            if used_span is None:
                rep = measure_loudness(facts.path)
            else:
                cut_wav = work / "span.wav"
                from cutscene.core import ffmpeg as ff

                ff.run_ffmpeg(
                    [
                        "-y",
                        "-ss",
                        f"{span_t[0]:.6f}",
                        "-t",
                        f"{span_t[1] - span_t[0]:.6f}",
                        "-i",
                        os.fspath(facts.path),
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        "48000",
                        os.fspath(cut_wav),
                    ],
                    timeout_s=600.0,
                )
                rep = measure_loudness(cut_wav)
            if not rep.digital_silence:
                loud = {
                    "integrated_lufs": rep.integrated_lufs,
                    "loudness_range_lu": rep.loudness_range_lu,
                    "true_peak_db": rep.true_peak_db,
                }
        except (InvalidInput, ToolError) as exc:
            warnings.append(f"Loudness could not be measured ({exc.code}).")
    clock.stage("audio", 0.92)

    readings = targets_mod.Readings(
        duration_s=round(span_t[1] - span_t[0] if used_span else facts.duration_s, 4),
        fps=fps,
        body_end_s=body_end,
        shots=shot_lengths,
        cut_times=body_cuts,
        cut_confidences=body_confs,
        boundary_kinds=body_kinds,
        transition_lengths=body_windows,
        zoom_fits=zoom_fits,
        end_card=end_card,
        end_card_known=card_known,
        text_reason=text_reason,
        speech_reason=speech_reason,
        words_method=words_method,
        words_validated=validated,
        words=spoken,
        captions=captions,
        caption_coverage=coverage,
        caption_noisy=noisy,
        caption_frame0=caption_frame0,
        graphic=graphic,
        graphic_frame0=graphic_frame0,
        faces=faces,
        hdr=hdr,
        shot_colors=shot_colors,
        loudness=loud,
        audio=aud,
        tempo_bpm=tempo,
        has_audio=facts.has_audio,
        platform=platform,
        signal_first_word=signal_first,
    )
    rows, unmeasured, confidences = targets_mod.compile_targets(readings)
    if not rows or (len(rows) == 1 and rows[0].name == "duration_s"):
        raise ToolError(
            f"no style target could be measured on {facts.name}",
            code="nothing_measured",
            fix="pass a video with picture changes, sound or text",
        )
    extra: dict[str, Measure] = {}
    if onscreen_share is not None:
        extra["titles.onscreen_text_present"] = Measure(
            value=1.0 if onscreen_share >= 0.3 else 0.0,
            unit="boolean",
            method="text boxes that are not captions in 30% of samples",
            confidence=0.2,
            note=f"share {onscreen_share:.2f}",
        )
    if "sfx_per_minute" in aud:
        extra["audio.sfx_per_minute"] = Measure(
            value=float(aud["sfx_per_minute"]),
            unit="per minute",
            method="presence and air band bursts outside speech",
            confidence=0.2,
        )
    if zoom_rate is not None:
        extra["punch_ins.zoom_pct_per_s"] = Measure(
            value=round(zoom_rate, 3),
            unit="percent per second",
            method="ORB similarity between shot start and end",
            confidence=0.2,
        )
    if body_kinds:
        traits["dominant_transition"] = max(set(body_kinds), key=body_kinds.count)
    shots_doc = {
        "fps": round(fps, 4),
        "frames": n,
        "vfr": scan.vfr,
        "boundaries": [b.to_json_dict() for b in boundaries]
        if cuts is None
        else [
            {
                "frame": f,
                "time_s": round(float(scan.times[f]), 4),
                "kind": "hard_cut",
                "given": True,
            }
            for f in cut_frames
        ],
        "rejected_windows": [list(r) for r in shotlist.rejected],
        "zoom_fits": zoom_rows,
        "shot_edges_s": [round(e, 4) for e in edges],
        "end_card": end_card,
    }
    environment = {
        "os": text_mod.os_build(),
        "vision_revision": str(text_mod.VISION_REVISION) if not text_reason else "none",
        "speech": words_method or speech_reason,
        "opencv": media.cv_version(),
    }
    clock.stage("targets", 0.96)
    clock.timings["total"] = round(time.perf_counter() - clock.started, 3)
    return Pipeline(
        facts=facts,
        span=span_t,
        active_box=box,
        readings=readings,
        rows=rows,
        unmeasured=unmeasured,
        confidences=confidences,
        extra=extra,
        traits=traits,
        shots_doc=shots_doc,
        captions=captions,
        shot_spans=list(zip(edges[:-1], edges[1:], strict=False)),
        sheet_frames=scan.samples,
        times=scan.times,
        timings=clock.timings,
        warnings=warnings,
        environment=environment,
        peak_rss_mb=_peak_rss_mb(),
        peaks=dict(clock.peaks),
    )


def _beat_grid_tempo(path: Path, config: Config, fallback: float | None) -> float | None:
    """Tempo from M3's beat grid for a reference without speech, when it is confident."""
    try:
        from cutscene.core.beats import LOW_CONFIDENCE, beat_grid

        grid = beat_grid(path, config=config, click=False)
    except (InvalidInput, ToolError, Unavailable, ImportError):
        return fallback
    if grid.confidence is not None and grid.confidence >= LOW_CONFIDENCE:
        return float(grid.bpm)
    return fallback


# ---------------------------------------------------------------- style files


def _style_of(rows: Sequence[targets_mod.TargetRow], ref: str, sha256: str) -> StyleTargets:
    keep_all = has_confidence_field()
    targets = [
        make_target(
            r.name, r.value, r.tolerance, r.unit, n=r.n, method=r.method, confidence=r.confidence
        )
        for r in rows
        if keep_all or r.confidence >= USED_CONFIDENCE
    ]
    return StyleTargets(
        targets=targets,
        sources=[StyleSource(file=f"reference:{ref}", kind="render", sha256=sha256)],
    )


def _write_json(path: Path, text: str) -> None:
    """Write ``text`` beside ``path`` under a name of this call's own and rename it into place.

    Two analyses of the same file may run at once (three profiles of one
    session, say); each writes its own scratch name, so neither renames the
    other's half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _work_folder(parent: Path, stem: str) -> Path:
    """A fresh working folder under ``parent`` that no concurrent analysis shares."""
    import tempfile

    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{stem}-", dir=parent))


def _style_text(style: StyleTargets) -> str:
    return json.dumps(style.to_json_dict(), indent=1, sort_keys=False, ensure_ascii=False) + "\n"


def _words_key(words: Sequence[Word] | None) -> str:
    if words is None:
        return "asr"
    h = hashlib.sha256()
    for w in words:
        h.update(f"{w.word}|{w.start:.4f}|{w.end:.4f};".encode())
    return h.hexdigest()[:16]


def _env_key(config: Config) -> tuple[str, ...]:
    return (
        ANALYZER,
        text_mod.os_build(),
        str(text_mod.VISION_REVISION),
        str(config.asr_engine or "auto"),
        str(config.asr_model or "auto"),
        media.cv_version(),
    )


def measure_style(
    video: Path,
    *,
    config: Config,
    cuts: Sequence[float] | None = None,
    words: Sequence[Word] | None = None,
) -> dict[str, float]:
    """Every target measured on ``video``, by name. A target that could not be measured is absent, never 0.

    Cached under the ``reference`` namespace by the file's fingerprint, the
    analyzer environment, ``cuts`` and ``words``, so ``run_checks`` and a later
    ``style_match`` on the same file measure it once.
    """
    values, _reasons = measure_with_reasons(video, config=config, cuts=cuts, words=words)
    return values


def measure_with_reasons(
    video: Path,
    *,
    config: Config,
    cuts: Sequence[float] | None = None,
    words: Sequence[Word] | None = None,
    progress: ProgressFn | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """``measure_style`` plus the reason each absent target is absent."""

    path = config.resolve_read(video, kind="file")
    media.cv()
    clock = _Clock(progress, cancelled)
    try:
        return _measure_file(path, config, cuts, words, clock)
    finally:
        clock.close()


def _measure_file(
    path: Path,
    config: Config,
    cuts: Sequence[float] | None,
    words: Sequence[Word] | None,
    clock: _Clock,
) -> tuple[dict[str, float], dict[str, str]]:
    from cutscene.core.probe import file_fingerprint

    sha, _ = file_fingerprint(path, config)
    clock.stage("fingerprint", STAGES[0][1])
    key = cache_key(
        sha,
        *_env_key(config),
        tuple(round(c, 4) for c in cuts) if cuts is not None else None,
        _words_key(words),
    )
    entry = config.cache_path("reference", f"m{key}", ".json")
    if entry.is_file():
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
            if data.get("sha256") == sha and data.get("analyzer") == ANALYZER:
                return {k: float(v) for k, v in data["values"].items()}, dict(data["reasons"])
        except (OSError, ValueError, KeyError):
            pass
    work = _work_folder(config.cache_path("reference", "work"), key)
    try:
        pipe = run_pipeline(path, config, cuts=cuts, words=words, work=work, clock=clock)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    values = pipe.values()
    reasons = {name: u.reason for u in pipe.unmeasured for name in u.targets}
    _write_json(
        entry,
        json.dumps(
            {"sha256": sha, "analyzer": ANALYZER, "values": values, "reasons": reasons},
            sort_keys=True,
        ),
    )
    return values, reasons


# ---------------------------------------------------------------- analyze


_BARE_URL_PREFIXES = ("www.", "youtu.be/", "pin.it/")


def _looks_like_url(text: str, config: Config | None = None) -> bool:
    """True when ``text`` names a URL rather than a file.

    A scheme (``://`` in the first 16 characters) always counts. A bare host
    prefix such as ``www.`` counts only when no readable file has that name,
    so ``www.reel.mp4`` in a read root is analyzed as the file it is.
    """
    if "://" in text[:16]:
        return True
    if not text.lower().startswith(_BARE_URL_PREFIXES):
        return False
    if config is None:
        return True
    try:
        return not config.resolve_read(text, kind="file").is_file()
    except CutsceneError:
        return True


def _load_cached(folder: Path) -> tuple[StyleTargets, ReferenceProfile] | None:
    style_p, prof_p = folder / "style.json", folder / "profile.json"
    if not (style_p.is_file() and prof_p.is_file()):
        return None
    try:
        style = StyleTargets.model_validate_json(style_p.read_text(encoding="utf-8"))
        prof = ReferenceProfile.model_validate_json(prof_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return style, prof


def analyze(
    video: str,
    *,
    config: Config,
    out_dir: Path | None = None,
    pack: str | None = None,
    own: bool = False,
    show_agent: bool = False,
    platform: str | None = None,
    span: tuple[float, float] | None = None,
    words: Sequence[Word] | None = None,
    asr: bool = True,
    fetched: FetchedReference | None = None,
) -> Analysis:
    """Measure a reference video into ``style.json``, ``profile.json`` and its evidence files.

    ``video`` is a file inside the read roots. A URL is refused with
    ``use_file``; a fetched file arrives through ``fetched``, which only
    ``cutscene refs add URL --fetch`` passes. ``own``, ``show_agent`` and
    ``platform`` are the person's command-line choices.
    """
    return analyze_with(
        video,
        config=config,
        out_dir=out_dir,
        pack=pack,
        own=own,
        show_agent=show_agent,
        platform=platform,
        span=span,
        words=words,
        asr=asr,
        fetched=fetched,
    )


@dataclass
class _Hooks:
    progress: ProgressFn | None = None
    cancelled: Callable[[], bool] | None = None
    keep_work: bool = False
    extra_warnings: list[str] = field(default_factory=list)


def analyze_with(
    video: str,
    *,
    config: Config,
    out_dir: Path | None = None,
    pack: str | None = None,
    own: bool = False,
    show_agent: bool = False,
    platform: str | None = None,
    span: tuple[float, float] | None = None,
    words: Sequence[Word] | None = None,
    asr: bool = True,
    fetched: FetchedReference | None = None,
    progress: ProgressFn | None = None,
    cancelled: Callable[[], bool] | None = None,
    keep_work: bool = False,
) -> Analysis:
    """:func:`analyze` with progress, cancellation and ``--keep-work``, for the tool and the commands."""
    if fetched is None and _looks_like_url(video, config):
        from cutscene.reference.fetch import refuse_url

        raise refuse_url(video)
    media.cv()
    if fetched is not None:
        path = Path(fetched.path)
    else:
        path = config.resolve_read(video, kind="file")
    plat = (platform or "local").lower()
    if pack is not None:
        from cutscene.reference.brief import check_pack_name

        check_pack_name(pack, config)
    try:
        return _analyze_file(
            path,
            config=config,
            out_dir=out_dir,
            pack=pack,
            own=own,
            show_agent=show_agent,
            platform=plat,
            span=span,
            words=words,
            asr=asr,
            fetched=fetched,
            hooks=_Hooks(
                progress=progress, cancelled=cancelled, keep_work=keep_work and fetched is None
            ),
        )
    finally:
        if fetched is not None:
            _delete_fetched(Path(fetched.path))


def _delete_fetched(path: Path) -> None:
    """Delete a fetched file and the folder ``fetch`` made for it, with any pieces yt-dlp left there."""
    folder = path.parent
    # fetch.fetch_folder makes <cache>/reference/tmp/<id> for each fetch.
    own_folder = (
        folder.parent.name == "tmp"
        and folder.parent.parent.name == "reference"
        and folder.name.isalnum()
    )
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    if own_folder:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            folder.rmdir()
    if path.exists() or (own_folder and folder.exists()):
        raise Contradiction(
            f"the fetched file {path.name} could not be deleted after measurement",
            code="media_not_deleted",
            fix=f"delete {path} by hand",
            details={"path": str(path)},
        )


def _analyze_file(
    path: Path,
    *,
    config: Config,
    out_dir: Path | None,
    pack: str | None,
    own: bool,
    show_agent: bool,
    platform: str,
    span: tuple[float, float] | None,
    words: Sequence[Word] | None,
    asr: bool,
    fetched: FetchedReference | None,
    hooks: _Hooks,
) -> Analysis:
    clock = _Clock(hooks.progress, hooks.cancelled)
    try:
        return _analyze_hashed(
            path,
            config=config,
            out_dir=out_dir,
            pack=pack,
            own=own,
            show_agent=show_agent,
            platform=platform,
            span=span,
            words=words,
            asr=asr,
            fetched=fetched,
            hooks=hooks,
            clock=clock,
        )
    finally:
        clock.close()


def _analyze_hashed(
    path: Path,
    *,
    config: Config,
    out_dir: Path | None,
    pack: str | None,
    own: bool,
    show_agent: bool,
    platform: str,
    span: tuple[float, float] | None,
    words: Sequence[Word] | None,
    asr: bool,
    fetched: FetchedReference | None,
    hooks: _Hooks,
    clock: _Clock,
) -> Analysis:
    """:func:`_analyze_file` once ``clock`` runs: the hash, the cache lookup, then the pipeline."""
    from cutscene.core.probe import file_fingerprint

    sha, _ = file_fingerprint(path, config)
    clock.stage("fingerprint", STAGES[0][1])
    span_key = None if span is None else (round(span[0], 3), round(span[1], 3))
    ref = cache_key(
        sha,
        *_env_key(config),
        span_key,
        _words_key(words),
        asr,
        platform,
        own,
        show_agent,
        fetched is not None,
    )
    folder = reference_dir(config, ref)
    cached = _load_cached(folder)
    warnings: list[str] = []
    if cached is None:
        work = _work_folder(folder, "work")
        try:
            pipe = run_pipeline(
                path,
                config,
                span=span,
                words=words,
                asr=asr,
                platform=platform,
                work=work,
                forget_speech=fetched is not None,
                clock=clock,
            )
            style, prof = _write_reference(
                folder,
                ref,
                pipe,
                own=own,
                show_agent=show_agent,
                platform=platform,
                fetched=fetched,
            )
            clock.stage("write", 0.99)
        except BaseException:
            if not hooks.keep_work:
                shutil.rmtree(work, ignore_errors=True)
            raise
        if not hooks.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        warnings += pipe.warnings
        if pipe.readings.platform not in ("", "local"):
            warnings.append(
                f"Saved from {platform}: graphics and ending targets carry confidence 0.2 and are not used."
            )
        # A cached answer repeats the first answer's warnings (docs/internals/contracts.md section 2, rule 10).
        _write_json(folder / "warnings.json", json.dumps(warnings, ensure_ascii=False) + "\n")
        is_cached = False
    else:
        style, prof = cached
        is_cached = True
        with contextlib.suppress(OSError, ValueError):
            saved = json.loads((folder / "warnings.json").read_text(encoding="utf-8"))
            warnings = [str(w) for w in saved] if isinstance(saved, list) else []
    from cutscene.reference.brief import render_summary

    out_style: str | None = None
    if out_dir is not None:
        target = config.resolve_write(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / "style.json", target / "style.json")
        shutil.copyfile(folder / "profile.json", target / "profile.json")
        StyleTargets.model_validate_json((target / "style.json").read_text(encoding="utf-8"))
        out_style = config.display_path(target / "style.json")
    pack_name: str | None = None
    if pack is not None:
        from cutscene.reference.brief import write_session_pack

        write_session_pack(pack, ref, style, prof, config=config)
        pack_name = pack
    lines = unmeasured_lines(prof.unmeasured)
    return Analysis(
        style=style,
        path=config.display_path(folder / "style.json"),
        summary=render_summary(style),
        shots=int(float(prof.traits.get("shots") or 1)),
        ref=ref,
        profile=config.display_path(folder / "profile.json"),
        unmeasured=lines,
        pack=pack_name,
        duration_s=float(prof.source.duration_s),
        source=(f"{fetched.url} (deleted)" if fetched is not None else config.display_path(path)),
        warnings=warnings,
        cached=is_cached,
        out_style=out_style,
    )


def _write_reference(
    folder: Path,
    ref: str,
    pipe: Pipeline,
    *,
    own: bool,
    show_agent: bool,
    platform: str,
    fetched: FetchedReference | None,
) -> tuple[StyleTargets, ReferenceProfile]:
    facts = pipe.facts
    traits = dict(pipe.traits)
    traits["shots"] = float(max(1, len(pipe.shot_spans)))
    sheet_written = False
    if fetched is None or show_agent:
        times = pipe.times
        frames = pipe.sheet_frames

        def frame_at(t: float) -> np.ndarray | None:
            if not frames:
                return None
            ids = np.array(sorted(frames))
            k = int(ids[int(np.argmin(np.abs(times[ids] - t)))])
            return frames[k]

        sheet = evidence_mod.write_sheet(folder, pipe.shot_spans, frame_at)
        if sheet is not None:
            from cutscene.core.sheets import image_tokens

            sheet_written = True
            pipe.shots_doc["sheet_image_tokens"] = image_tokens(sheet[1], sheet[2])
    pipe.shots_doc["sheet_written"] = sheet_written
    evidence_mod.write_shots(folder, pipe.shots_doc)
    evidence_mod.write_captions(folder, pipe.captions, own=own and fetched is None)
    source = ProfileSource(
        kind="url" if fetched is not None else "file",
        name=facts.name,
        own=own,
        show_agent=show_agent,
        platform=platform,
        url=fetched.url if fetched is not None else None,
        fetched_at=fetched.fetched_at if fetched is not None else None,
        ytdlp_version=fetched.ytdlp_version if fetched is not None else None,
        sha256=facts.sha256,
        duration_s=round(facts.duration_s, 4),
        width=facts.width,
        height=facts.height,
        active_box=list(pipe.active_box),
        fps=facts.fps_text,
        vfr=bool(pipe.shots_doc.get("vfr")),
        color_transfer=facts.color_transfer,
        analyzed_span_s=[round(pipe.span[0], 4), round(pipe.span[1], 4)],
        analyzer=ANALYZER,
        environment=pipe.environment,
    )
    prof = profile_mod.build_profile(
        ref=ref,
        source=source,
        rows=pipe.rows,
        confidences=pipe.confidences,
        unmeasured=pipe.unmeasured,
        extra=pipe.extra,
        traits=traits,
    )
    style = _style_of(pipe.rows, ref, facts.sha256)
    _write_json(
        folder / "profile.json",
        json.dumps(prof.to_json_dict(), indent=1, ensure_ascii=False) + "\n",
    )
    _write_json(folder / "style.json", _style_text(style))
    _write_json(
        folder / "timings.json",
        json.dumps(
            {
                "wall_s": dict(pipe.timings),
                "peak_rss_mb_after": dict(pipe.peaks),
                "peak_rss_mb": pipe.peak_rss_mb,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n",
    )
    return style, prof


def builtin_pack_dirs(config: Config) -> list[Path]:
    """Pack folders a tool must not write into: the configured ones and the shipped packs."""
    return [*config.pack_dirs, data_dir("packs")]

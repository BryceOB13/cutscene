"""Shot boundaries: hard cuts from ``scdet`` peaks and gradual transitions from histogram windows.

Owned by module R1. Ported from the reference prototype with the changes of
REFERENCE_EDITS.md revision 2, section 3.7:

- Frame times come from each frame's timestamp (``pts_time``), never from the
  frame index over the nominal rate, so a variable frame rate is measured
  correctly.
- A hard cut is a local ``scdet`` peak of at least 3.0 (``scdet`` units, 0 to
  100) that is at least 8 times a baseline, confirmed by 35% of a 6 by 8 cell
  grid or a histogram distance of 0.25. The baseline is the 25th percentile of
  the 25 frames around the candidate with detected peaks left out.
  Candidates at frames 0 and 1 are dropped, since ``scdet`` has no previous
  frame difference there. The shortest shot is 2 frames.
- Gradual transitions are windows of content change from the Bhattacharyya
  distance between the HSV histograms of frames 6 apart, classified as
  dissolve, fade through black or white, flash, wipe, whip or blur. A window
  that holds a hard cut and spans at most 3 frames stays a hard cut. A window
  with no signature and no hard cut is camera or subject motion and is
  dropped.

Stated limit: cuts less than 6 frames apart are not detected until the cut
ladder of gate (b) measures the detector at 4, 3 and 2 frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cutscene.config import Config
from cutscene.reference._detect import media
from cutscene.reference.models import Boundary

__all__ = [
    "CUT_THRESHOLD",
    "MIN_SHOT_FRAMES",
    "ShotList",
    "detect_boundaries",
    "detect_shots",
    "find_boundaries",
    "find_hard_cuts",
]

CUT_THRESHOLD = 3.0
"""Least ``scdet`` score of a hard cut."""

PEAK_RATIO = 8.0
"""A hard cut's score over its peak-excluded baseline, at least."""

MIN_SHOT_FRAMES = 2
"""Shortest shot the detector reports, in frames."""

CELL_SHARE = 0.35
HIST_CONFIRM = 0.25
WINDOW_HALF = 6
GRADUAL_KINDS = frozenset(
    {
        "dissolve",
        "fade_through_black",
        "fade_through_white",
        "flash",
        "wipe",
        "whip",
        "blur_transition",
    }
)
DIP_KINDS = frozenset({"fade_through_black", "fade_through_white", "flash"})


def _windows(x: np.ndarray, half: int) -> np.ndarray:
    pad = np.pad(np.asarray(x, dtype=np.float64), half, mode="edge")
    out: np.ndarray = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)[: len(x)].copy()
    return out


def rolling_stat(
    x: np.ndarray, half: int, *, exclude: int = 1, q: float = 50.0, drop: np.ndarray | None = None
) -> np.ndarray:
    """Percentile ``q`` of ``x`` over ``[i - half, i + half]``, leaving out ``|j - i| <= exclude`` and dropped frames."""
    values = np.asarray(x, dtype=np.float64).copy()
    if drop is not None and drop.any():
        values[drop] = np.nan
    win = _windows(values, half)
    if exclude >= 0:
        win[:, half - exclude : half + exclude + 1] = np.nan
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanpercentile(win, q, axis=1)
    result: np.ndarray = np.nan_to_num(np.asarray(out, dtype=np.float64), nan=0.0)
    return result


def find_hard_cuts(
    scan: media.Scan,
    *,
    threshold: float = CUT_THRESHOLD,
    valid_cells: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Hard cut candidates as dicts with ``frame``, ``time_s``, ``confidence`` and the scores that fired."""
    n = scan.n
    scd = scan.scd[:n]
    if n < 3:
        return []
    local_max = np.zeros(n, bool)
    for i in range(n):
        lo, hi = max(0, i - 3), min(n, i + 4)
        local_max[i] = scd[i] >= scd[lo:hi].max() and scd[i] > 0
    peaks = local_max & (scd >= threshold)
    drop = peaks.copy()
    drop[1:] |= peaks[:-1]
    drop[:-1] |= peaks[1:]
    base = rolling_stat(scd, 12, exclude=1, q=25.0, drop=drop)
    cells = scan.cells[:n]
    valid = np.ones(cells.shape[1], bool) if valid_cells is None else valid_cells
    cbase = np.stack(
        [rolling_stat(cells[:, k], 12, exclude=1, q=50.0) for k in range(cells.shape[1])], axis=1
    )
    fired = (cells > np.maximum(4.0, 3.0 * cbase)) & valid[None]
    frac = fired.sum(axis=1) / max(int(valid.sum()), 1)
    hist = scan.hist_prev[:n]
    found: list[dict[str, Any]] = []
    for raw_i in np.nonzero(peaks)[0]:
        i = int(raw_i)
        if i < 2:
            continue
        ratio = scd[i] / max(base[i], 0.05)
        if ratio < PEAK_RATIO:
            continue
        if not (frac[i] >= CELL_SHARE or hist[i] >= HIST_CONFIRM):
            continue
        conf = min(
            1.0,
            0.5
            + 0.25 * float(frac[i] >= 0.5)
            + 0.15 * float(ratio >= 20)
            + 0.1 * float(hist[i] >= HIST_CONFIRM),
        )
        found.append(
            {
                "frame": i,
                "time_s": float(scan.times[i]),
                "confidence": round(conf, 2),
                "scores": {
                    "scdet": round(float(scd[i]), 3),
                    "ratio": round(float(min(ratio, 9999.0)), 1),
                    "cells": round(float(frac[i]), 3),
                    "hist": round(float(hist[i]), 3),
                },
            }
        )
    kept: list[dict[str, Any]] = []
    for cut in found:
        if kept and cut["frame"] - kept[-1]["frame"] < MIN_SHOT_FRAMES:
            if cut["scores"]["scdet"] > kept[-1]["scores"]["scdet"]:
                kept[-1] = cut
            continue
        kept.append(cut)
    return kept


def _bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    """OpenCV's HISTCMP_BHATTACHARYYA on two flattened histograms."""
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 0 or sb <= 0:
        return 0.0
    bc = float(np.sqrt(a * b).sum()) / np.sqrt(sa * sb)
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def window_distance(scan: media.Scan, half: int = WINDOW_HALF) -> np.ndarray:
    """``hk[i]``: histogram distance between frames ``i - half`` and ``i + half``."""
    n = scan.n
    hk = np.zeros(n)
    for i in range(half, n - half):
        hk[i] = _bhattacharyya(scan.hists[i - half], scan.hists[i + half])
    return hk


def transition_windows(
    scan: media.Scan, *, half: int = WINDOW_HALF, min_peak: float = 0.2, ratio: float = 4.0
) -> list[tuple[int, int, float]]:
    """Windows of content change as ``(start_frame, end_frame, peak)``."""
    n = scan.n
    hk = window_distance(scan, half)
    base = rolling_stat(hk, 45, exclude=half + 2, q=50.0)
    out: list[tuple[int, int, float]] = []
    i = half
    while i < n - half:
        level = max(min_peak, ratio * base[i])
        if hk[i] >= level:
            j = i
            while j + 1 < n - half and hk[j + 1] >= level:
                j += 1
            pk = i + int(np.argmax(hk[i : j + 1]))
            thr = 0.3 * hk[pk]
            a, b = pk, pk
            while a - 1 >= half and hk[a - 1] > thr:
                a -= 1
            while b + 1 < n - half and hk[b + 1] > thr:
                b += 1
            out.append((max(0, a + half - 1), min(n - 1, b - half + 1), round(float(hk[pk]), 3)))
            i = b + 1
        else:
            i += 1
    return out


def _alpha_fit(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    d = (a - b).ravel()
    y = (x - b).ravel()
    den = float(d @ d)
    if den < 1e-6:
        return 0.0, 1.0
    alpha = float(d @ y) / den
    res = y - alpha * d
    return alpha, float(np.sqrt(float(res @ res) / max(float(y @ y), 1e-6)))


def _blur(g: np.ndarray) -> tuple[float, float]:
    cv2 = media.cv()
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ratio = float((gx * gx).mean() + 1e-6) / float((gy * gy).mean() + 1e-6)
    return ratio, float(cv2.Laplacian(g, cv2.CV_32F).var())


def _wipe_score(pre: np.ndarray, post: np.ndarray, mid: list[np.ndarray]) -> tuple[float, int]:
    cv2 = media.cv()
    pre_b = cv2.GaussianBlur(pre, (5, 5), 0)
    post_b = cv2.GaussianBlur(post, (5, 5), 0)
    differ = np.abs(pre_b - post_b) > 15
    if differ.mean() < 0.2:
        return 0.0, 0
    steps = used = 0
    for m in mid:
        mb = cv2.GaussianBlur(m, (5, 5), 0)
        is_post = (np.abs(mb - post_b) < np.abs(mb - pre_b)) & differ
        share = is_post.sum() / max(int(differ.sum()), 1)
        if not 0.15 < share < 0.85:
            continue
        used += 1
        best = 1.0
        for axis in (0, 1):
            c = is_post.sum(axis=axis) / np.maximum(differ.sum(axis=axis), 1)
            best = min(best, float(np.mean(np.minimum(c, 1 - c))))
        steps += int(best < 0.12)
    return (steps / used if used else 0.0), used


def classify_window(
    g: np.ndarray, s: int, e: int, fps: float, sharp: np.ndarray | None = None
) -> tuple[str, dict[str, float]]:
    """Kind of a multi-frame transition over frames ``s..e`` of the grayscale store.

    ``sharp`` holds each frame's horizontal and vertical gradient energy and
    Laplacian variance at the proxy size; without it they are taken from the
    store.
    """
    n = len(g)
    pre = g[max(0, s - 3)].astype(np.float32)
    post = g[min(n - 1, e + 3)].astype(np.float32)
    lum = np.array([float(g[k].mean()) for k in range(max(0, s - 1), min(n, e + 2))])
    mid = [g[k].astype(np.float32) for k in range(s, e + 1)]
    pl, ql = float(pre.mean()), float(post.mean())
    dur = (e - s + 1) / fps
    feats: dict[str, float] = {
        "min_luma": round(float(lum.min()), 1),
        "max_luma": round(float(lum.max()), 1),
        "duration_s": round(dur, 3),
    }
    if lum.min() < 25 and lum.min() < min(pl, ql) - 25:
        return "fade_through_black", feats
    if lum.max() > 190 and lum.max() > max(pl, ql) + 40:
        return ("flash" if dur <= 0.34 else "fade_through_white"), feats
    ws, used = _wipe_score(pre, post, mid)
    fits = [_alpha_fit(pre, post, m) for m in mid]
    alphas = [f[0] for f in fits]
    resid = float(np.median([f[1] for f in fits]))
    mono = all(alphas[k] >= alphas[k + 1] - 0.1 for k in range(len(alphas) - 1))
    ipre, ipost = max(0, s - 3), min(n - 1, e + 3)
    if sharp is not None and len(sharp) == n:

        def at(k: int) -> tuple[float, float]:
            gx, gy, lap = sharp[k]
            return float(gx + 1e-6) / float(gy + 1e-6), float(lap)

        blurs = [at(k) for k in range(s, e + 1)]
        pre_dir, pre_lap = at(ipre)
        post_dir, post_lap = at(ipost)
    else:
        blurs = [_blur(m) for m in mid]
        pre_dir, pre_lap = _blur(pre)
        post_dir, post_lap = _blur(post)
    # A blend of two uncorrelated pictures keeps at least this much Laplacian energy; a blur keeps far less.
    floor = pre_lap * post_lap / max(pre_lap + post_lap, 1e-6)
    lap_min = float(min(b[1] for b in blurs))
    dir_low = min(b[0] for b in blurs) / max(min(pre_dir, post_dir), 1e-6)
    dir_high = max(b[0] for b in blurs) / max(max(pre_dir, post_dir), 1e-6)
    feats.update(
        {
            "wipe_score": round(ws, 2),
            "alpha_resid": round(resid, 3),
            "alpha_first": round(alphas[0], 2),
            "alpha_last": round(alphas[-1], 2),
            "lap_min_ratio": round(lap_min / max(floor, 1e-6), 3),
            "direction_low": round(dir_low, 3),
            "direction_high": round(dir_high, 3),
        }
    )
    if used >= 2 and ws >= 0.5:
        return "wipe", feats
    if dir_low < 0.5 or dir_high > 2.0:
        return "whip", feats
    if lap_min < 0.35 * floor:
        return "blur_transition", feats
    if resid < 0.5 and mono and alphas[0] > 0.55 and alphas[-1] < 0.45:
        return "dissolve", feats
    return "other_gradual", feats


def _hard_kind(g: np.ndarray, i: int) -> str:
    """``flash`` when a one-frame change sits beside a burst of white, else ``hard_cut``."""
    n = len(g)
    pre, post = float(g[max(0, i - 2)].mean()), float(g[min(n - 1, i + 1)].mean())
    around = max(float(g[k].mean()) for k in range(max(0, i - 3), min(n, i + 4)))
    if around > max(pre, post) + 60 and around > 170:
        return "flash"
    return "hard_cut"


@dataclass(frozen=True)
class ShotList:
    """Every boundary of a reference, in frame order, with the rejected windows kept as evidence."""

    boundaries: tuple[Boundary, ...]
    rejected: tuple[tuple[int, int, float], ...]
    frames: int

    def cut_frames(self) -> list[int]:
        """The first frame of each new shot: a hard cut's frame, a transition window's last frame."""
        out = []
        for b in self.boundaries:
            if b.kind in ("hard_cut", "flash") or b.end_frame is None:
                out.append(b.frame)
            else:
                out.append(b.end_frame)
        return sorted(set(out))


def find_boundaries(
    scan: media.Scan,
    *,
    threshold: float = CUT_THRESHOLD,
    valid_cells: np.ndarray | None = None,
) -> ShotList:
    """Hard cuts and classified transition windows from one scan."""
    fps = scan.fps_estimate()
    g = scan.store
    hard = find_hard_cuts(scan, threshold=threshold, valid_cells=valid_cells)
    remaining = list(hard)
    boundaries: list[Boundary] = []
    rejected: list[tuple[int, int, float]] = []
    for s, e, peak in transition_windows(scan):
        inside = [h for h in remaining if s - 2 <= h["frame"] <= e + 2]
        if e - s + 1 <= 3:
            continue
        kind, feats = classify_window(g, s, e, fps, scan.sharp)
        if kind not in GRADUAL_KINDS:
            rejected.append((s, e, peak))
            continue
        for h in inside:
            remaining.remove(h)
        boundaries.append(
            Boundary(
                frame=s,
                time_s=round(float(scan.times[s]), 4),
                kind=kind,
                confidence=0.6,
                scores={"window_peak": peak, **feats},
                end_frame=e,
                duration_s=round(
                    float(scan.times[min(e, scan.n - 1)] - scan.times[s]) + 1.0 / fps, 4
                ),
            )
        )
    for h in remaining:
        boundaries.append(
            Boundary(
                frame=h["frame"],
                time_s=round(h["time_s"], 4),
                kind=_hard_kind(g, h["frame"]),
                confidence=h["confidence"],
                scores=h["scores"],
            )
        )
    boundaries.sort(key=lambda b: b.frame)
    return ShotList(boundaries=tuple(boundaries), rejected=tuple(rejected), frames=scan.n)


def _scan(path: Path, config: Config | None) -> media.Scan:
    from cutscene.config import default_config

    cfg = config or default_config(path.parent)
    facts = media.probe_facts(path, cfg)
    return media.scan_video(facts, span=None, active_box=(0, 0, facts.width, facts.height))


def detect_shots(path: Path, *, threshold: float = CUT_THRESHOLD) -> list[float]:
    """Hard cut times of a video file, in seconds from the frames' timestamps.

    ``threshold`` is the least ``scdet`` score (0 to 100) of a cut.
    """
    scan = _scan(Path(path), None)
    return [float(h["time_s"]) for h in find_hard_cuts(scan, threshold=threshold)]


def detect_boundaries(path: Path, *, config: Config) -> list[Boundary]:
    """Every boundary of a video file: hard cuts, dissolves, dips, wipes, whips and flashes."""
    return list(find_boundaries(_scan(Path(path), config)).boundaries)

"""Punch-ins: the scale change across a cut from ORB features and a RANSAC similarity fit.

Owned by module R1. OpenCV comes from the ``reference`` extra and is imported
on first use. Overlays (captions, a logo) are masked before the fit, because
their features do not move and would pull the scale toward 1.0. A fit rotated
more than 2 degrees is unknown: on a handheld jump cut it read 0.98 for a true
1.08 while rotated 6.63 degrees. A fit whose scale is outside 1/4 to 4 (or
not finite) is unknown too: RANSAC can collapse onto a few matches between two
different pictures and return a scale near 0, which is no zoom.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from cutscene.reference._detect.media import cv

__all__ = [
    "MAX_ROTATION_DEG",
    "MAX_SCALE",
    "PUNCH_MIN",
    "classify_scale",
    "overlay_mask",
    "similarity",
]

MAX_ROTATION_DEG = 2.0
"""A fit rotated more than this is unknown and leaves the punch-in statistics."""

MAX_SCALE = 4.0
"""A fit that scales by more than this, either way, is a degenerate fit and unknown."""

PUNCH_MIN = 1.03
"""A same-shot cut whose scale changes by more than 3% is a punch-in or a punch-out."""


def overlay_mask(
    h: int, w: int, boxes: Sequence[Sequence[float]], border: float = 0.04
) -> np.ndarray:
    """A mask that is 255 where features may be taken: away from the border and from overlay boxes."""
    m = np.full((h, w), 255, np.uint8)
    bx, by = max(1, int(border * w)), max(1, int(border * h))
    m[:by, :] = 0
    m[-by:, :] = 0
    m[:, :bx] = 0
    m[:, -bx:] = 0
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, int(x - 6)), max(0, int(y - 6))
        x1, y1 = min(w, int(x + bw + 6)), min(h, int(y + bh + 6))
        m[y0:y1, x0:x1] = 0
    return m


def similarity(
    a: np.ndarray | None, b: np.ndarray | None, mask: np.ndarray | None = None
) -> dict[str, Any]:
    """The similarity transform mapping gray frame ``a`` onto ``b``. ``scale`` above 1 means ``b`` is tighter."""
    if a is None or b is None:
        return {}
    cv2 = cv()
    orb = cv2.ORB_create(nfeatures=4000, scaleFactor=1.2, nlevels=8, fastThreshold=8)
    ka, da = orb.detectAndCompute(a, mask)
    kb, db = orb.detectAndCompute(b, mask)
    res: dict[str, Any] = {"kp_a": len(ka), "kp_b": len(kb)}
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        res["matches"] = 0
        return res
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    res["matches"] = len(good)
    if len(good) < 12:
        return res
    src = np.array([ka[g.queryIdx].pt for g in good], dtype=np.float32)
    dst = np.array([kb[g.trainIdx].pt for g in good], dtype=np.float32)
    cv2.setRNGSeed(0)
    mat, inl = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000, confidence=0.999
    )
    if mat is None:
        return res
    inliers = inl.ravel().astype(bool)
    scale = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
    rot = math.degrees(math.atan2(float(mat[1, 0]), float(mat[0, 0])))
    res.update(
        {
            "scale": round(scale, 4),
            "rot_deg": round(rot, 2),
            "inliers": int(inliers.sum()),
            "inlier_ratio": round(float(inliers.mean()), 3),
        }
    )
    return res


def classify_scale(
    fit: dict[str, Any], min_inliers: int = 25, min_ratio: float = 0.25
) -> tuple[str, float]:
    """``punch_in``, ``punch_out``, ``same_size``, ``different_shot`` or ``unknown``, with a confidence."""
    if not fit or fit.get("inliers", 0) < min_inliers or fit.get("inlier_ratio", 0.0) < min_ratio:
        return "different_shot", 0.0
    if abs(float(fit.get("rot_deg", 0.0))) > MAX_ROTATION_DEG:
        return "unknown", 0.0
    s = float(fit.get("scale", 0.0))
    if not math.isfinite(s) or not (1.0 / MAX_SCALE <= s <= MAX_SCALE):
        return "unknown", 0.0
    conf = min(1.0, 0.4 + fit["inliers"] / 200.0 + 0.3 * float(fit["inlier_ratio"]))
    if s > PUNCH_MIN:
        return "punch_in", round(conf, 2)
    if s < 1.0 / PUNCH_MIN:
        return "punch_out", round(conf, 2)
    return "same_size", round(conf, 2)

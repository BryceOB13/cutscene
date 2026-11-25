"""Persistent graphics: pixels whose edges stay put while the picture under them changes.

Owned by module R1. Finds a logo bug or watermark that carries no text, which
text recognition cannot see. A locked-off shot makes the whole background look
persistent; the result says so instead of guessing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cutscene.reference._detect.media import cv

__all__ = ["static_overlays"]


def static_overlays(frames: Sequence[np.ndarray], full_wh: tuple[int, int]) -> dict[str, Any]:
    """Boxes (in display pixels of the active picture) of graphics that hold still across ``frames``."""
    if len(frames) < 10:
        return {"items": [], "note": "too few frames"}
    cv2 = cv()
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]).astype(np.float32)
    sd = g.std(axis=0)
    edges = np.median(
        np.stack(
            [np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) for x in g]
        ),
        axis=0,
    )
    h, w = sd.shape
    moving = float(np.median(sd))
    res: dict[str, Any] = {"background_temporal_sd": round(moving, 2), "items": []}
    if moving < 4.0:
        res["note"] = "the background barely changes, so held pixels cannot be told from a logo"
        return res
    cand = ((sd < 7.0) & (edges > 40.0)).astype(np.uint8)
    cand = cv2.dilate(cand, np.ones((5, 5), np.uint8))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(cand)
    sx, sy = full_wh[0] / w, full_wh[1] / h
    template = np.median(g, axis=0)
    items = []
    for k in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[k])
        if area < 0.0015 * w * h or bw * bh > 0.25 * w * h:
            continue
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        reg = template[y : y + bh, x : x + bw].ravel()
        hits = 0
        for fr in g:
            a = fr[y : y + bh, x : x + bw].ravel()
            if a.std() < 1 or reg.std() < 1:
                continue
            if float(np.corrcoef(a, reg)[0, 1]) > 0.8:
                hits += 1
        items.append(
            {
                "box": [round(x * sx, 1), round(y * sy, 1), round(bw * sx, 1), round(bh * sy, 1)],
                "on_screen_share": round(hits / len(g), 3),
            }
        )
    items.sort(key=lambda d: -float(str(d["on_screen_share"])))
    res["items"] = items
    return res

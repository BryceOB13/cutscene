"""Color statistics per shot: BT.709 luma percentiles, CIE Lab chroma and the color of neutrals.

Owned by module R1. Statistics are measured inside the active picture with
overlay boxes masked, on the proxy's sampled frames. Luma is in 0 to 255
codes here and divided by 255 when it becomes a target.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cutscene.reference._detect.media import cv

__all__ = ["describe", "frame_stats", "mean_stats"]


def frame_stats(rgb: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | None]:
    """Statistics of one full-range RGB frame; ``mask`` is True where pixels are measured."""
    cv2 = cv()
    f = rgb.astype(np.float32)
    y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    lab = cv2.cvtColor(f / 255.0, cv2.COLOR_RGB2Lab)
    if mask is None or not mask.any():
        mask = np.ones(y.shape, bool)
    yy = y[mask]
    lum, a, b = lab[..., 0][mask], lab[..., 1][mask], lab[..., 2][mask]
    chroma = np.hypot(a, b)
    neutral = (chroma < 12) & (lum > 15) & (lum < 92)
    pct = np.percentile(yy, [5, 50, 95])
    return {
        "luma_p5": float(pct[0]),
        "luma_p50": float(pct[1]),
        "luma_p95": float(pct[2]),
        "luma_mean": float(yy.mean()),
        "chroma_mean": float(chroma.mean()),
        "b_mean": float(b.mean()),
        "neutral_share": float(neutral.mean()),
        "neutral_a": float(a[neutral].mean()) if neutral.sum() > 50 else None,
        "neutral_b": float(b[neutral].mean()) if neutral.sum() > 50 else None,
    }


def mean_stats(stats: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    """The mean of each statistic over frames, ignoring frames where it is None."""
    out: dict[str, float | None] = {}
    if not stats:
        return out
    for key in stats[0]:
        vals = [s[key] for s in stats if s.get(key) is not None]
        out[key] = (
            round(float(np.mean([float(v) for v in vals if v is not None])), 3) if vals else None
        )
    return out


def describe(st: dict[str, Any]) -> str:
    """A rule-based reading of a shot's statistics: key, contrast, saturation and white balance."""
    words = []
    p50 = float(st.get("luma_p50") or 0.0)
    words.append("dark" if p50 < 70 else "bright" if p50 > 150 else "mid-key")
    spread = float(st.get("luma_p95") or 0.0) - float(st.get("luma_p5") or 0.0)
    words.append(
        "high contrast" if spread > 190 else "low contrast" if spread < 110 else "moderate contrast"
    )
    chroma = float(st.get("chroma_mean") or 0.0)
    words.append("muted" if chroma < 10 else "saturated" if chroma > 28 else "natural saturation")
    nb = st.get("neutral_b")
    if nb is not None:
        words.append(
            "warm neutrals" if nb > 4 else "cool neutrals" if nb < -4 else "neutral white balance"
        )
    return ", ".join(words)

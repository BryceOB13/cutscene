"""Evidence files of a reference: the shot list, the caption cues and the contact sheet.

Owned by module R1. ``evidence/shots.json`` lists every boundary with the
scores that fired and the zoom fit. ``evidence/captions.json`` keeps times,
boxes, line and word counts and colors of each cue, and its text only for a
reference measured with ``--own``. ``evidence/sheet.jpg`` is one 180 px tile
per shot at the shot's midpoint, 4 columns, at most 16 tiles (the longest
shots when there are more), each labeled with its time span. The sheet stays
local; its path reaches an agent only as docs/internals/contracts.md R1 allows.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

__all__ = [
    "SHEET_COLS",
    "SHEET_MAX_TILES",
    "TILE_WIDTH",
    "write_captions",
    "write_sheet",
    "write_shots",
]

TILE_WIDTH = 180
SHEET_COLS = 4
SHEET_MAX_TILES = 16


def _dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_shots(folder: Path, data: dict[str, Any]) -> Path:
    """``evidence/shots.json``."""
    out = folder / "evidence" / "shots.json"
    _dump(out, data)
    return out


def write_captions(folder: Path, events: Sequence[dict[str, Any]], *, own: bool) -> Path:
    """``evidence/captions.json``: text only when ``own``."""
    cues = []
    for e in events:
        cue = {k: v for k, v in e.items() if k != "text"}
        if own and "text" in e:
            cue["text"] = e["text"]
        cues.append(cue)
    out = folder / "evidence" / "captions.json"
    _dump(out, {"cues": cues, "text_kept": own})
    return out


def _label(t0: float, t1: float) -> str:
    return f"{t0:.2f}-{t1:.2f} s"


def write_sheet(
    folder: Path,
    shots: Sequence[tuple[float, float]],
    frame_at: Any,
) -> tuple[Path, int, int] | None:
    """``evidence/sheet.jpg`` from ``frame_at(t) -> RGB array``; returns the path and its size."""
    if not shots:
        return None
    picked = list(enumerate(shots))
    if len(picked) > SHEET_MAX_TILES:
        picked = sorted(picked, key=lambda kv: -(kv[1][1] - kv[1][0]))[:SHEET_MAX_TILES]
        picked.sort(key=lambda kv: kv[0])
    tiles: list[Image.Image] = []
    for _idx, (t0, t1) in picked:
        rgb = frame_at((t0 + t1) / 2.0)
        if rgb is None:
            continue
        img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        scale = TILE_WIDTH / img.width
        tile = img.resize(
            (TILE_WIDTH, max(2, int(round(img.height * scale)))), Image.Resampling.BILINEAR
        )
        draw = ImageDraw.Draw(tile)
        text = _label(t0, t1)
        draw.rectangle((0, 0, 6 * len(text) + 6, 13), fill=(0, 0, 0))
        draw.text((3, 1), text, fill=(255, 255, 255))
        tiles.append(tile)
    if not tiles:
        return None
    th = max(t.height for t in tiles)
    cols = min(SHEET_COLS, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE_WIDTH, rows * th), (16, 16, 16))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % cols) * TILE_WIDTH, (k // cols) * th))
    out = folder / "evidence" / "sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=85)
    return out, sheet.width, sheet.height

"""Helpers the timeline importers share: source naming, rates, crop keyframes and building the Edl.

``read_otio`` and ``read_fcpxml`` turn another tool's timeline into edl/1.
Every media path goes through ``Config.resolve_read`` with ``kind="file"``
and ``must_exist=False``, so a path outside the allowed roots raises
``PathRefused`` while a timeline whose media is offline still imports (the
validator reports the missing file later).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

from pydantic import ValidationError

from cutscene.core import edl as e
from cutscene.errors import InvalidInput
from cutscene.schemas.issues import issues_from_error

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "IMAGE_SUFFIXES",
    "SourceTable",
    "assemble_audio",
    "build_edl",
    "even_size",
    "fit_duration",
    "path_from_url",
    "rate_from_float",
    "seconds",
    "simplify_crop_keys",
    "unique_id",
]

IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif", ".gif", ".dng"}
)
"""File extensions an importer treats as stills."""

_ID_CHARS = re.compile(r"[^A-Za-z0-9_]+")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


def seconds(value: float) -> float:
    """A time rounded to the microsecond, so imported files stay readable."""
    return round(float(value), 6)


def path_from_url(text: str) -> str:
    """A file path from a ``file://`` URL (``file://localhost/...`` or ``file:///...``), or the text unchanged."""
    if text.startswith("file:"):
        parsed = urlparse(text)
        return unquote(parsed.path)
    return text


def rate_from_float(rate: float) -> Fraction:
    """A frame rate as an exact fraction: NTSC rates become ``n*1000/1001``, others the nearest simple fraction."""
    for base in (24, 30, 48, 60, 96, 120, 240):
        ntsc = Fraction(base * 1000, 1001)
        if abs(rate - float(ntsc)) < 5e-4:
            return ntsc
    near = round(rate)
    if near > 0 and abs(rate - near) < 1e-6:
        return Fraction(near)
    return Fraction(rate).limit_denominator(1001)


def unique_id(wanted: str, used: set[str], fallback: str) -> str:
    """An edl/1 id from ``wanted`` (sanitized), unique among ``used``; ``used`` gets it."""
    base = _ID_CHARS.sub("_", wanted).strip("_")
    if not base or not base[0].isalpha():
        base = f"{fallback}_{base}" if base else fallback
    base = base[:56]
    candidate = base
    n = 2
    while candidate in used or not _ID_RE.match(candidate):
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


class SourceTable:
    """The sources an import refers to, by real path, with edl/1 ids."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.ids: dict[Path, str] = {}
        self.sources: dict[str, dict[str, Any]] = {}
        self.used: set[str] = set()

    def add(self, url: str, preferred: str | None = None, ref: str | None = None) -> str:
        """The id of the source at ``url``, adding it when new. Raises ``PathRefused`` for a path outside the roots."""
        real = self.config.resolve_read(path_from_url(url), must_exist=False, kind="file")
        if real in self.ids:
            return self.ids[real]
        sid = unique_id(preferred or real.stem, self.used, "src")
        self.ids[real] = sid
        self.sources[sid] = {"path": ref or self.config.display_path(real)}
        return sid

    def path(self, sid: str) -> Path:
        for real, known in self.ids.items():
            if known == sid:
                return real
        raise KeyError(sid)


def even_size(width: float, height: float) -> tuple[int, int]:
    """A canvas size edl/1 accepts: even sides from 16 to 8192, scaled down to fit when larger."""
    scale = min(1.0, 8192.0 / max(width, height, 1.0))
    w = min(max(e.even_round(width * scale), 16), 8192)
    h = min(max(e.even_round(height * scale), 16), 8192)
    return w, h


def fit_duration(
    in_s: float, out_s: float, speed: float, frames: int, fps: Fraction
) -> float | None:
    """A ``duration`` for a clip when its span and speed alone would not snap to ``frames``; else ``None``."""
    span = e.to_fraction(out_s) - e.to_fraction(in_s)
    natural = span / e.to_fraction(speed) if speed > 0 else span
    if round(natural * fps) == frames:
        return None
    return seconds(frames / float(fps))


def simplify_crop_keys(
    keys: Sequence[tuple[float, tuple[int, int, int, int]]], tolerance: float = 1.0
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Drop crop keyframes that linear interpolation between their neighbors reproduces within ``tolerance`` pixels."""
    if len(keys) <= 2:
        return list(keys)
    kept = [keys[0]]
    anchor = 0
    for k in range(2, len(keys)):
        p0, c0 = keys[anchor]
        p1, c1 = keys[k]
        fine = True
        for m in range(anchor + 1, k):
            pm, cm = keys[m]
            t = (pm - p0) / (p1 - p0) if p1 > p0 else 0.0
            for a, b, v in zip(c0, c1, cm, strict=True):
                if abs(a + (b - a) * t - v) > tolerance:
                    fine = False
                    break
            if not fine:
                break
        if not fine:
            kept.append(keys[k - 1])
            anchor = k - 1
    kept.append(keys[-1])
    return kept


def build_edl(data: dict[str, Any], notes: Sequence[str], origin: str) -> e.Edl:
    """Validate an imported document as edl/1. Raises ``InvalidInput`` with every schema problem."""
    lines = [f"Imported from {origin} by cutscene."] + list(notes)
    text = " ".join(lines)
    data["notes"] = text if len(text) <= 2000 else text[:1996] + " ..."
    try:
        return e.Edl.model_validate(data)
    except ValidationError as exc:
        issues = issues_from_error(e.Edl, data, exc)
        first = issues[0] if issues else None
        raise InvalidInput(
            f"the imported timeline does not make a valid edl/1 document: {len(issues)} problem(s)"
            + (f"; first: {first.path or '/'} {first.message}" if first else ""),
            fix=first.fix if first else "check the timeline in its editor",
            details={"issues": [i.to_json_dict() for i in issues[:50]]},
        ) from None


def assemble_audio(
    placed: list[dict[str, Any]], notes: list[str], *, total_s: float, frame_s: float
) -> dict[str, Any]:
    """The ``audio`` object of an imported edit from placed audio clips.

    Each entry of ``placed`` has ``bus`` (``voice``, ``ambience``, ``music``,
    ``sfx`` or ``None``), ``file``, ``in``, ``start`` and ``end`` in seconds.
    Clips with no bus are assigned by length: the longest becomes the music,
    clips under 5 s sound effects, the rest ambience beds. A run of the same
    file restarting at 0 after the first clip is a loop.
    """
    unnamed = [p for p in placed if p["bus"] is None]
    if unnamed:
        longest = max(unnamed, key=lambda p: p["end"] - p["start"])
        for p in unnamed:
            length = p["end"] - p["start"]
            p["bus"] = "music" if p is longest else ("sfx" if length < 5.0 else "ambience")
        notes.append(
            f"{len(unnamed)} audio clip(s) on tracks not named for a bus were assigned by length"
        )
    doc: dict[str, Any] = {}
    for bus in ("voice", "music"):
        items = [p for p in placed if p["bus"] == bus]
        if not items:
            continue
        first = items[0]
        loop = len(items) > 1 and all(
            p["file"] == first["file"] and p["in"] == 0.0 for p in items[1:]
        )
        end = items[-1]["end"] if loop else first["end"]
        if bus == "voice":
            doc["voice"] = {"file": first["file"], "in": first["in"], "start": first["start"]}
        else:
            music: dict[str, Any] = {
                "file": first["file"],
                "in": first["in"],
                "start": first["start"],
            }
            if end < total_s - frame_s / 2:
                music["end"] = end
            if loop:
                music["loop"] = True
            doc["music"] = music
        if len(items) > 1 and not loop:
            notes.append(
                f"{len(items) - 1} more {bus} clip(s) were left out; edl/1 holds one {bus} file"
            )
    beds = [p for p in placed if p["bus"] == "ambience"]
    if beds:
        doc["ambience"] = [
            {"file": p["file"], "in": p["in"], "start": p["start"], "end": p["end"], "loop": False}
            for p in beds
        ]
    sfx = [p for p in placed if p["bus"] == "sfx"]
    if sfx:
        doc["sfx"] = [
            {
                "file": p["file"],
                "at": round(p["start"] + p.get("hit_s", 0.0), 6),
                "hit_s": p.get("hit_s", 0.0),
            }
            for p in sfx
        ]
    return doc

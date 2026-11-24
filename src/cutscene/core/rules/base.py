"""Shared pieces of the validator's rules: the rule context, issue helpers and crop fitting.

Every rule module receives one :class:`RuleContext`. It holds the parsed edit,
the layout on the output frame grid, and the facts the validator loaded before
the rules ran (the pack, source facts from probe, the music's beats, the
renderer's feature list, the text and look helpers). A fact that could not be
loaded is ``None`` and the rules that need it stay quiet; the validator has
already reported one ``rule_skipped`` warning that names them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, NamedTuple

from cutscene.config import Config
from cutscene.core.edl import (
    ClipSegment,
    Edl,
    Layout,
    Rect,
    StillSegment,
    parse_fps,
    snap_crop,
)
from cutscene.schemas.media import MediaInfo
from cutscene.schemas.pack import PackBundle, PackCaptions
from cutscene.schemas.task import Spec
from cutscene.schemas.validation import Issue

__all__ = [
    "LINE_HEIGHT",
    "CHAR_WIDTH",
    "DEFAULT_CANVAS_WIDTH",
    "Stage",
    "RuleInfo",
    "RuleContext",
    "SourceFacts",
    "aspect_ok",
    "fit_crop",
    "fmt_crop",
    "fmt_s",
    "natural_key",
    "short",
]

Stage = Literal["schema", "rules", "spec"]

LINE_HEIGHT = 1.2
"""Height of one line of drawn text as a multiple of the text size. The caption and text-overlay geometry rules use it."""

CHAR_WIDTH = 0.55
"""Average advance of one character as a multiple of the text size, for the width of a caption block."""

DEFAULT_CANVAS_WIDTH = 1080
"""Width of the canvas a style's pixel values are measured on when the edit names no pack (``PackCanvas`` default)."""


class RuleInfo(NamedTuple):
    """What the validator knows about one rule."""

    severity: Literal["error", "warning"]
    stage: Stage
    description: str


@dataclass(frozen=True)
class SourceFacts:
    """The facts about one source that the rules use, taken from probe's ``MediaInfo``."""

    kind: Literal["video", "audio", "image"]
    width: int | None
    height: int | None
    fps: Fraction | None
    frames: int | None
    duration_s: float | None
    sha256: str | None

    @classmethod
    def from_media(cls, info: MediaInfo) -> SourceFacts:
        video = info.video
        fps = parse_fps(video.fps) if video is not None and video.fps else None
        frames = video.frames if video is not None else None
        if frames is None and fps is not None and info.duration_s is not None:
            frames = int(round(info.duration_s * float(fps)))
        duration = info.duration_s
        if duration is None and frames is not None and fps is not None:
            duration = float(Fraction(frames) / fps)
        return cls(
            kind=info.kind,
            width=video.width if video is not None else None,
            height=video.height if video is not None else None,
            fps=fps,
            frames=frames,
            duration_s=duration,
            sha256=info.sha256,
        )

    @property
    def end_s(self) -> float | None:
        """The time just after the last frame, which is the latest an out point may be."""
        if self.frames is not None and self.fps is not None:
            return float(Fraction(self.frames) / self.fps)
        return self.duration_s


@dataclass
class RuleContext:
    """Everything a rule reads, and the list it appends issues to."""

    edl: Edl
    config: Config
    lay: Layout
    spec: Spec | None = None
    pack: PackBundle | None = None
    pack_state: Literal["none", "loaded", "not_found", "skipped"] = "none"
    """none: the edit names no pack. not_found: it names one that did not load (already reported). skipped: the pack loader is not installed."""
    media: dict[str, SourceFacts] = field(default_factory=dict)
    """Facts per source id, for every source that resolved and probed."""
    media_loaded: bool = False
    """True when source facts could be loaded at all (probe is installed and ran)."""
    resolved: dict[str, Path] = field(default_factory=dict)
    """Real path of every file reference that resolved, by JSON pointer."""
    beats: list[float] | None = None
    """Beat times of the music on the output timeline, when the edit has music and its grid loaded."""
    beats_skipped: bool = False
    """True when the edit has music but its beat grid could not be loaded."""
    cue_starts: list[float] = field(default_factory=list)
    rendered: frozenset[str] | None = None
    check_look: Callable[[Any], list[tuple[str, str]]] | None = None
    look_options: dict[str, frozenset[str]] | None = None
    wrap_lines: Callable[[str, int, int], list[str]] | None = None
    resolve_style: Callable[[str | None, PackBundle | None], PackCaptions] | None = None
    broken_segments: set[int] = field(default_factory=set)
    """Storyline indexes whose span is invalid; rules that need a valid span skip them."""
    bad_sources: set[str] = field(default_factory=set)
    """Source ids whose file is missing, refused, unreadable or of the wrong kind."""
    music_start_s: float | None = None
    styles: dict[str | None, PackCaptions | None] = field(default_factory=dict)
    """Text styles already resolved, by reference."""
    overlay_times: dict[int, tuple[float, float]] = field(default_factory=dict)
    """Resolved ``from`` and ``to`` of each overlay whose times resolved, by overlay index."""
    issues: list[Issue] = field(default_factory=list)

    # ------------------------------------------------------------ issues

    def error(self, path: str, rule: str, message: str, fix: str) -> None:
        self.issues.append(Issue(path=path, rule=rule, message=message, fix=fix, severity="error"))

    def warn(self, path: str, rule: str, message: str, fix: str) -> None:
        self.issues.append(
            Issue(path=path, rule=rule, message=message, fix=fix, severity="warning")
        )

    def has_error(self, path: str, rule: str | None = None) -> bool:
        return any(
            i.severity == "error" and i.path == path and (rule is None or i.rule == rule)
            for i in self.issues
        )

    # ------------------------------------------------------------ lookups

    def facts(self, source_id: str) -> SourceFacts | None:
        """Facts for a source id, or ``None`` when the source is unknown, broken or not probed."""
        if source_id in self.bad_sources:
            return None
        return self.media.get(source_id)

    def picture(self, seg: ClipSegment | StillSegment) -> SourceFacts | None:
        """Facts for a segment's source when it is a picture of the right kind."""
        facts = self.facts(seg.source)
        if facts is None or facts.width is None or facts.height is None:
            return None
        wanted = "video" if isinstance(seg, ClipSegment) else "image"
        return facts if facts.kind == wanted else None

    @property
    def canvas_scale(self) -> float:
        """Factor from a style's pixel values to master pixels."""
        width = self.pack.pack.canvas.width if self.pack is not None else DEFAULT_CANVAS_WIDTH
        return self.edl.timeline.width / float(width)


# ---------------------------------------------------------------- formatting


def fmt_s(value: float, places: int = 3) -> str:
    """A number of seconds written briefly: ``1.3``, ``0.033``, ``12``."""
    text = f"{value:.{places}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def fmt_crop(crop: Sequence[float]) -> str:
    """A crop as JSON: ``[0, 0, 180, 320]``."""
    return "[" + ", ".join(str(int(v)) if float(v).is_integer() else f"{v:g}" for v in crop) + "]"


def short(text: str, limit: int = 40) -> str:
    """Text clipped for a message, quoted."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = flat[: limit - 3].rstrip() + "..."
    return f'"{flat}"'


_NUM = re.compile(r"(\d+)")


_TOP_ORDER = {
    name: rank
    for rank, name in enumerate((info.alias or key) for key, info in Edl.model_fields.items())
}


def natural_key(path: str) -> tuple[Any, ...]:
    """Sort key for JSON pointers in document order: top-level keys as edl/1 lists them, ``/video/2`` before ``/video/10``."""
    top = path.split("/")[1] if path.startswith("/") else ""
    rank = _TOP_ORDER.get(top, -1 if top == "" else len(_TOP_ORDER))
    rest = tuple((0, int(p)) if p.isdigit() else (1, p) for p in _NUM.split(path) if p != "")
    return (rank, *rest)


# ---------------------------------------------------------------- crops


def aspect_ok(w: float, h: float, aspect: float) -> bool:
    """True when a crop is at a shape within 1 px: its width or its height is within 1 px of what the other implies."""
    return min(abs(w - h * aspect), abs(h - w / aspect)) <= 1.0 + 1e-9


def fit_crop(
    rect: Rect,
    source_w: int | None,
    source_h: int | None,
    aspect: float | None,
) -> tuple[int, int, int, int]:
    """The nearest crop that is inside the source and at ``aspect``, snapped with ``edl.snap_crop``.

    The crop keeps its center. With an aspect, the side that is too long for
    the shape is shortened, so the result shows what the crop showed, within
    a pixel of rounding.
    A crop larger than the source is scaled down about its center until it
    fits, then shifted the shortest distance into the frame. Width and height
    are even, and the height is the even number nearest to what the width
    implies that fits the source and stays within 1 px of the shape, so the
    result passes ``crop_aspect``. A 102 px wide crop at 9:16 in a 180 px
    tall source is 180 px tall, not 182 cut down to 178. ``source_w`` and
    ``source_h`` of ``None`` mean the source size is unknown.
    """
    big = 1 << 14
    sw = int(source_w) if source_w else big
    sh = int(source_h) if source_h else big
    max_w = sw - sw % 2
    max_h = sh - sh % 2
    w, h = float(rect.w), float(rect.h)
    if aspect is not None:
        if w / h > aspect:
            w = h * aspect
        else:
            h = w / aspect
    scale = min(1.0, max_w / w if w > 0 else 1.0, max_h / h if h > 0 else 1.0)
    w, h = w * scale, h * scale
    cx, cy = rect.cx, rect.cy
    if aspect is not None:
        # The even width nearest the exact one that still fits, the larger on a tie.
        starts = sorted(
            {2 * math.ceil(w / 2), 2 * math.floor(w / 2)}, key=lambda c: (abs(c - w), -c)
        )
        ew, eh = 2, 2
        found = False
        for start in starts:
            cand_w = max(min(start, max_w), 2)
            while not found and cand_w >= 2:
                # The even heights either side of what the width implies, nearest first,
                # that fit the source and keep the shape within 1 px.
                exact_h = cand_w / aspect
                heights = sorted(
                    {2 * math.floor(exact_h / 2), 2 * math.ceil(exact_h / 2)},
                    key=lambda c: (abs(c - exact_h), -c),
                )
                fitting = [c for c in heights if 2 <= c <= max_h and aspect_ok(cand_w, c, aspect)]
                if fitting:
                    ew, eh, found = cand_w, fitting[0], True
                else:
                    cand_w -= 2
            if found:
                break
    else:
        ew = min(max(2 * math.floor(w / 2), 2), max_w)
        eh = min(max(2 * math.floor(h / 2), 2), max_h)
    x, y, fw, fh = snap_crop(Rect(cx - ew / 2.0, cy - eh / 2.0, ew, eh), sw, sh)
    return x, y, fw, fh

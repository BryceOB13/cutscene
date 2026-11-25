"""Clip choice and framing for the aesthetic family: a hidden quality map, and two outcomes per edit.

Module B1 (docs/internals/contracts.md section 8; docs/checks.md and docs/benchmark.md). A
quality map (``quality/1``) grades spans of a footage set as good, usable or
reject, with one sentence each, and may mark a subject box a frame of the span
must keep. A map belongs to a footage set, not a task: it is valid only for
the set whose manifest hash it names, and it is stored beside the set's
manifest under the harness folder (``<sets root>/<set name>.quality.json``),
never inside the folder handed to the agent.

:func:`score_clips` returns two outcomes, layer ``brief``:

- ``clip_quality``: the share of the edit's used source seconds (storyline and
  clip overlays) that fall in ``reject`` spans. It fails on any reject second.
- ``framing``: every segment whose source span has a ``subject`` keeps that box
  inside ``edl.effective_crop`` at the segment's start, middle and end, in
  every rendition. It is skipped when no used span has a subject.

Both are soft (``hard: false``): the methodology must report how often a map
agrees with the footage owner's own picks before a score depends on it. They
stay soft when ``agreement`` is set. docs/internals/contracts.md makes them hard only once
the agreement is filled in and the methodology reports it; the second step is
a person's review of the reported agreement, which no field of the map
records, so a later contract flips them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from cutscene.core import edl as e
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.base import Model
from cutscene.schemas.media import MediaInfo
from cutscene.schemas.results import CheckOutcome

__all__ = [
    "QualityMap",
    "QualitySpan",
    "clip_quality_share",
    "load_quality_map",
    "map_path",
    "score_clips",
    "used_spans",
]

_EPS = 1e-6


class QualitySpan(Model):
    """One graded span of one footage file."""

    file: str = Field(description="Path relative to the set root, as in SetManifest.files.")
    start_s: float = Field(ge=0.0, description="Start of the span in source seconds.")
    end_s: float = Field(gt=0.0, description="End of the span in source seconds.")
    grade: Literal["good", "usable", "reject"] = Field(description="good, usable or reject.")
    reason: str = Field(min_length=1, description="One sentence; a reject names what makes it one.")
    subject: tuple[int, int, int, int] | None = Field(
        default=None,
        description="[x, y, w, h] in display pixels that a frame of this span must keep in every crop.",
    )

    @model_validator(mode="after")
    def _ordered(self) -> QualitySpan:
        if self.end_s <= self.start_s:
            raise ValueError(f"end_s {self.end_s} must be after start_s {self.start_s}")
        if self.subject is not None and (self.subject[2] <= 0 or self.subject[3] <= 0):
            raise ValueError("subject width and height must be above 0")
        return self


class QualityMap(Model):
    """quality/1: graded spans of one footage set."""

    schema_: Literal["quality/1"] = Field(
        default="quality/1", alias="schema", description="Format name and version."
    )
    set: str = Field(description="SetManifest.name of the set the map was made on.")
    set_sha256: str = Field(description="SetManifest.sha256(); the map is valid only for that set.")
    spans: list[QualitySpan] = Field(description="The graded spans.")
    agreement: str | None = Field(
        default=None,
        description="How often the map agrees with the footage owner's own picks, such as '41 of 48'.",
    )


def map_path(sets_root: Path, set_name: str) -> Path:
    """Where a set's quality map lives: ``<sets root>/<set name>.quality.json``."""
    return Path(sets_root) / f"{set_name}.quality.json"


def load_quality_map(path: Path) -> QualityMap:
    """Read a quality map. Raises NotFound or InvalidInput (every problem in one message)."""
    file = Path(path)
    if not file.is_file():
        raise NotFound(f"no quality map at {file.name}")
    try:
        return QualityMap.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError as exc:
        problems = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
        raise InvalidInput(f"{file.name} is not quality/1: " + "; ".join(problems)) from None


def _set_relative(path: str) -> str:
    text = Path(path).as_posix()
    while text.startswith("./"):
        text = text[2:]
    return text[len("footage/") :] if text.startswith("footage/") else text


def used_spans(edl: e.Edl) -> list[tuple[str, str, float, float]]:
    """Every used source span: (source id, set-relative path, start, end) for clip segments and clip overlays."""
    lay = e.layout(edl)
    out: list[tuple[str, str, float, float]] = []
    for seg in edl.video:
        if isinstance(seg, e.ClipSegment):
            out.append(
                (
                    seg.source,
                    _set_relative(edl.sources[seg.source].path),
                    float(seg.in_),
                    float(seg.out),
                )
            )
    for ov in edl.overlays:
        if isinstance(ov, e.ClipOverlay):
            try:
                start = e.resolve_time(ov.from_, lay)
                end = e.resolve_time(ov.to, lay)
            except Exception:
                continue
            length = max(end - start, 0.0) * float(ov.speed)
            out.append(
                (
                    ov.source,
                    _set_relative(edl.sources[ov.source].path),
                    float(ov.in_),
                    float(ov.in_) + length,
                )
            )
    return out


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def clip_quality_share(edl: e.Edl, qmap: QualityMap) -> tuple[float, float]:
    """(reject seconds, used seconds) of the edit's source spans under the map."""
    rejects: dict[str, list[tuple[float, float]]] = {}
    for span in qmap.spans:
        if span.grade == "reject":
            rejects.setdefault(_set_relative(span.file), []).append((span.start_s, span.end_s))
    used = 0.0
    bad = 0.0
    for _, path, start, end in used_spans(edl):
        used += max(end - start, 0.0)
        for r0, r1 in rejects.get(path, []):
            bad += _overlap(start, end, r0, r1)
    return round(bad, 6), round(used, 6)


def _inside(box: tuple[int, int, int, int], crop: tuple[int, int, int, int]) -> bool:
    x, y, w, h = box
    cx, cy, cw, ch = crop
    return x >= cx - _EPS and y >= cy - _EPS and x + w <= cx + cw + _EPS and y + h <= cy + ch + _EPS


def _framing(edl: e.Edl, qmap: QualityMap, media: Mapping[str, MediaInfo]) -> bool | None:
    subjects: dict[str, list[QualitySpan]] = {}
    for span in qmap.spans:
        if span.subject is not None:
            subjects.setdefault(_set_relative(span.file), []).append(span)
    lay = e.layout(edl)
    checked = 0
    for seg in edl.video:
        if not isinstance(seg, (e.ClipSegment, e.StillSegment)):
            continue
        path = _set_relative(edl.sources[seg.source].path)
        spans = subjects.get(path)
        info = media.get(seg.source)
        if not spans or info is None or info.video is None:
            continue
        span_of = lay.span(seg.id)
        start_s = e.frame_to_seconds(span_of.start_frame, lay.fps)
        dur = e.frame_to_seconds(span_of.end_frame - span_of.start_frame, lay.fps)
        for position in (0.0, 0.5, 1.0):
            if isinstance(seg, e.ClipSegment):
                t = e.output_to_source(seg, start_s, start_s + position * dur)
            else:
                t = 0.0
            for span in spans:
                if not (span.start_s - _EPS <= t <= span.end_s + _EPS):
                    continue
                assert span.subject is not None
                for rendition in edl.output_renditions():
                    crop = e.effective_crop(
                        edl, seg, rendition, position, info.video.width, info.video.height
                    )
                    checked += 1
                    if not _inside(span.subject, crop):
                        return False
    return True if checked else None


def score_clips(
    edl: e.Edl, qmap: QualityMap, *, media: Mapping[str, MediaInfo]
) -> list[CheckOutcome]:
    """The ``clip_quality`` and ``framing`` outcomes of one edit, layer ``brief``, soft.

    ``media`` maps the edit's source ids to probe facts (M1's
    ``media_for_edl``), whose display size the crops are taken in.
    ``clip_quality`` fails on any used second inside a reject span;
    ``framing`` fails when a subject box leaves a crop and is skipped (None)
    when no used span has a subject.
    """
    bad, used = clip_quality_share(edl, qmap)
    quality_ok: bool | None = (bad <= _EPS) if used > 0 else None
    return [
        CheckOutcome(name="clip_quality", layer="brief", hard=False, ok=quality_ok),
        CheckOutcome(name="framing", layer="brief", hard=False, ok=_framing(edl, qmap, media)),
    ]

"""Final Cut Pro 7 XML (``xmeml`` version 5): export with crop and scale, and import.

cutscene writes this format itself with ``xml.etree.ElementTree``, not with
the OpenTimelineIO adapter, because the adapter does not carry crop.

Export. One ``<sequence>`` per rendition, inside one ``<project>``, each at
its rendition's size, named ``<name> <rendition id>``:

- Video track 1, the storyline. Each clip item has ``start`` and ``end``
  (timeline frames), ``in`` and ``out`` (frames of the clip at its own rate),
  ``rate`` with ``timebase`` and ``ntsc``, a Basic Motion filter (``scale`` in
  percent; ``center`` as the offset of the picture's center from the frame's
  center, in fractions of the sequence's width and height, down positive), a
  Crop filter (``left``, ``right``, ``top``, ``bottom`` in percent of the
  source) and, for a speed other than 1, a Time Remap filter (``speed`` in
  percent). The crop is ``edl.effective_crop`` for that rendition, so the
  frame shows exactly the rectangle the render shows. A crop that moves gets
  a keyframe on every output frame. Following the format, ``in`` and ``out``
  of a retimed clip count frames of the retimed clip, so the source frame at
  ``in`` is ``in * speed``. A speed ramp becomes constant-speed pieces
  (``edl.speed_pieces``). A still is a clip item of its image. A card is a
  Color matte generator in its ground color.
- A dissolve is a centered Cross Dissolve transition item; the clip items on
  either side take ``-1`` for the edge the transition covers, with ``in`` and
  ``out`` extended by its frames, as Final Cut writes them. A dip is an
  Opacity filter on the clip items beside the cut that fades them to the
  sequence's black background and back.
- Video tracks 2 and up: image overlays and cutaways, placed with Basic
  Motion and Crop and faded with Opacity, one track per overlay that overlaps
  an earlier one.
- Audio tracks 1 to 4: voice, ambience, music, sound effects, in that order,
  each named in a ``cutscene.bus`` attribute; a bus whose items overlap
  continues on tracks after the fourth.
- Sequence markers: each cut whose segment has a ``reason``, each spin and
  each text overlay.

Looks, caption styling and mix automation are dropped. Each look is written
beside the file as a ``.cube`` file, and the captions as an SRT sidecar. The
round trip parses the written XML with :func:`read_fcpxml` and compares the
segment count, every segment's frames and source range, and every
rendition's crops (within one pixel). Every file is written by temporary
file and rename through the configuration's write roots and read back
through its read roots, so a link at a file's name is refused and never
followed.

Error codes: ``fcp_rate`` (a timeline rate the format cannot hold),
``invalid_input`` (an option value, or a file that is not FCP 7 XML),
``path_outside_roots`` (an imported clip names a file outside the roots).
"""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from cutscene.connectors._importing import (
    IMAGE_SUFFIXES,
    SourceTable,
    assemble_audio,
    build_edl,
    even_size,
    fit_duration,
    path_from_url,
    seconds,
    simplify_crop_keys,
    unique_id,
)
from cutscene.connectors._plan import (
    AUDIO_BUSES,
    ExportPlan,
    FidelityBuilder,
    LutOutcome,
    MediaFile,
    OverlayItem,
    StoryPiece,
    build_plan,
    card_ground,
    exported_file,
    lut_file_name,
    lut_plan,
    read_cube_size,
    read_text,
    write_bytes,
    write_luts,
    write_text,
)
from cutscene.core import edl as e
from cutscene.errors import InvalidInput
from cutscene.schemas.export import ExportRequest, ExportResult, Fidelity, RoundTrip

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "OPTIONS",
    "export",
    "fcp_rate",
    "planned_files",
    "read_fcpxml",
    "to_fcp7_xml",
]

OPTIONS: dict[str, str] = {
    "renditions": "rendition ids to write as sequences, in the edit's order (default: every rendition)",
}
"""Options the fcpxml target takes."""

Crop4 = tuple[int, int, int, int]


def fcp_rate(fps: Fraction) -> tuple[int, bool] | None:
    """``(timebase, ntsc)`` for a frame rate, or ``None`` when FCP 7 XML cannot hold it exactly."""
    if fps.denominator == 1:
        return fps.numerator, False
    if fps.denominator == 1001 and fps.numerator % 1000 == 0:
        return fps.numerator // 1000, True
    return None


def _rate_of(timebase: int, ntsc: bool) -> Fraction:
    return Fraction(timebase * 1000, 1001) if ntsc else Fraction(timebase)


def _num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _sub(
    parent: ET.Element, tag: str, text: str | int | float | None = None, **attrib: str
) -> ET.Element:
    child = ET.SubElement(parent, tag, attrib)
    if text is not None:
        child.text = (
            text if isinstance(text, str) else (str(text) if isinstance(text, int) else _num(text))
        )
    return child


def _rate_el(parent: ET.Element, rate: tuple[int, bool]) -> ET.Element:
    el = _sub(parent, "rate")
    _sub(el, "timebase", rate[0])
    _sub(el, "ntsc", "TRUE" if rate[1] else "FALSE")
    return el


def pathurl(path: Path) -> str:
    """A ``file://localhost`` URL with characters outside RFC 2396 escaped, as Final Cut writes it."""
    return "file://localhost" + quote(str(path), safe="/-_.~")


# ---------------------------------------------------------------- geometry


def _motion_for(
    crop: Crop4,
    sw: int,
    sh: int,
    frame_w: float,
    frame_h: float,
    rect: tuple[float, float, float, float] | None = None,
) -> dict[str, float]:
    """Basic Motion and Crop values that show source rectangle ``crop`` filling ``rect`` (default: the whole frame)."""
    x, y, w, h = crop
    rx, ry, rw, rh = rect if rect is not None else (0.0, 0.0, frame_w, frame_h)
    s = rw / w
    img_cx = rx + rw / 2.0 - s * (x + w / 2.0 - sw / 2.0)
    img_cy = ry + rh / 2.0 - s * (y + h / 2.0 - sh / 2.0)
    return {
        "scale": 100.0 * s,
        "horiz": (img_cx - frame_w / 2.0) / frame_w,
        "vert": (img_cy - frame_h / 2.0) / frame_h,
        "left": 100.0 * x / sw,
        "right": 100.0 * (sw - x - w) / sw,
        "top": 100.0 * y / sh,
        "bottom": 100.0 * (sh - y - h) / sh,
    }


def _param(
    effect: ET.Element, pid: str, name: str, lo: float | None, hi: float | None
) -> ET.Element:
    p = _sub(effect, "parameter", authoringApp="PremierePro")
    _sub(p, "parameterid", pid)
    _sub(p, "name", name)
    if lo is not None:
        _sub(p, "valuemin", lo)
    if hi is not None:
        _sub(p, "valuemax", hi)
    return p


def _effect(parent: ET.Element, name: str, effectid: str, category: str = "motion") -> ET.Element:
    flt = _sub(parent, "filter")
    eff = _sub(flt, "effect")
    _sub(eff, "name", name)
    _sub(eff, "effectid", effectid)
    _sub(eff, "effectcategory", category)
    _sub(eff, "effecttype", "motion")
    _sub(eff, "mediatype", "video")
    return eff


def _scalar_param(
    effect: ET.Element,
    pid: str,
    name: str,
    lo: float,
    hi: float,
    track: Sequence[tuple[int, float]],
) -> None:
    p = _param(effect, pid, name, lo, hi)
    values = [v for _, v in track]
    if all(abs(v - values[0]) < 1e-9 for v in values):
        _sub(p, "value", values[0])
        return
    for when, value in track:
        kf = _sub(p, "keyframe")
        _sub(kf, "when", when)
        _sub(kf, "value", value)


def _center_param(effect: ET.Element, track: Sequence[tuple[int, float, float]]) -> None:
    p = _param(effect, "center", "Center", None, None)
    first = track[0]
    if all(abs(h - first[1]) < 1e-9 and abs(v - first[2]) < 1e-9 for _, h, v in track):
        val = _sub(p, "value")
        _sub(val, "horiz", first[1])
        _sub(val, "vert", first[2])
        return
    for when, horiz, vert in track:
        kf = _sub(p, "keyframe")
        _sub(kf, "when", when)
        val = _sub(kf, "value")
        _sub(val, "horiz", horiz)
        _sub(val, "vert", vert)


def _motion_filters(item: ET.Element, frames: Sequence[tuple[int, dict[str, float]]]) -> None:
    """Basic Motion and Crop filters from per-frame values; constant values are written once, moving ones as keyframes."""
    motion = _effect(item, "Basic Motion", "basic")
    _scalar_param(motion, "scale", "Scale", 0, 1000, [(w, m["scale"]) for w, m in frames])
    _scalar_param(motion, "rotation", "Rotation", -8640, 8640, [(frames[0][0], 0.0)])
    _center_param(motion, [(w, m["horiz"], m["vert"]) for w, m in frames])
    off = _param(motion, "centerOffset", "Anchor Point", None, None)
    val = _sub(off, "value")
    _sub(val, "horiz", 0)
    _sub(val, "vert", 0)
    crop = _effect(item, "Crop", "crop")
    for side in ("left", "right", "top", "bottom"):
        _scalar_param(crop, side, side, 0, 100, [(w, m[side]) for w, m in frames])
    _scalar_param(crop, "edgefeather", "edgefeather", 0, 100, [(frames[0][0], 0.0)])


def _opacity_filter(item: ET.Element, track: Sequence[tuple[int, float]]) -> None:
    eff = _effect(item, "Opacity", "opacity")
    _scalar_param(eff, "opacity", "opacity", 0, 100, track)


def _time_remap(item: ET.Element, speed: float, duration: int, media_frames: int) -> None:
    eff = _effect(item, "Time Remap", "timeremap")
    p = _param(eff, "variablespeed", "variablespeed", 0, 1)
    _sub(p, "value", 0)
    p = _param(eff, "speed", "speed", -100000, 100000)
    _sub(p, "value", 100.0 * speed)
    p = _param(eff, "reverse", "reverse", None, None)
    _sub(p, "value", "FALSE")
    p = _param(eff, "frameblending", "frameblending", None, None)
    _sub(p, "value", "FALSE")
    p = _param(eff, "graphdict", "graphdict", 0, duration)
    for when, value in ((0, 0.0), (duration, float(media_frames))):
        kf = _sub(p, "keyframe")
        _sub(kf, "when", when)
        _sub(kf, "value", value)


# ---------------------------------------------------------------- writing


@dataclass
class _Expected:
    name: str
    start: int
    end: int
    kind: str
    src_in_s: float | None
    src_tolerance_s: float
    crops: dict[str, tuple[Crop4, Crop4]] = field(default_factory=dict)


@dataclass
class _Written:
    data: bytes
    sequences: list[str]
    expected: list[_Expected]
    dips: dict[str, str]
    overlay_quality: dict[str, str]
    clamped_fades: list[str]


class _Writer:
    def __init__(
        self,
        plan: ExportPlan,
        *,
        name: str,
        renditions: Sequence[e.Rendition],
        pack: PackBundle | None,
    ):
        self.plan, self.name, self.renditions, self.pack = plan, name, list(renditions), pack
        edl = plan.edl
        rate = fcp_rate(plan.fps)
        if rate is None:
            raise InvalidInput(
                f"timeline.fps is {edl.timeline.fps}; FCP 7 XML holds whole-number rates and NTSC rates (n*1000/1001)",
                code="fcp_rate",
                fix="set timeline.fps to a rate such as 30/1, 25/1, 24000/1001 or 30000/1001",
            )
        self.seq_rate = rate
        self.fps = plan.fps
        self.file_ids: dict[Path, str] = {}
        self.defined: set[str] = set()
        self.counter = 0
        self.dips: dict[str, str] = {}
        self.overlay_quality: dict[str, str] = {}
        self.clamped: list[str] = []
        self.image_frames: dict[Path, int] = {}
        for piece in plan.pieces:
            if piece.media is not None and piece.media.kind == "image":
                self.image_frames[piece.media.path] = max(
                    self.image_frames.get(piece.media.path, 0), piece.frames
                )
        for o in plan.overlays:
            if o.media is not None and o.media.kind == "image":
                self.image_frames[o.media.path] = max(
                    self.image_frames.get(o.media.path, 0), o.end - o.start
                )

    # -------------------------------------------------------- rates and files

    def clip_rate(self, mf: MediaFile) -> tuple[Fraction, tuple[int, bool]]:
        if mf.kind == "video" and mf.fps is not None:
            exact = fcp_rate(mf.fps)
            if exact is not None:
                return mf.fps, exact
            near = (max(round(float(mf.fps)), 1), False)
            return Fraction(near[0]), near
        return self.fps, self.seq_rate

    def next_id(self, kind: str) -> str:
        self.counter += 1
        return f"{kind}-{self.counter}"

    def file_el(self, parent: ET.Element, mf: MediaFile) -> None:
        fid = self.file_ids.setdefault(mf.path, f"file-{len(self.file_ids) + 1}")
        el = _sub(parent, "file", id=fid)
        if fid in self.defined:
            return
        self.defined.add(fid)
        _sub(el, "name", mf.name)
        _sub(el, "pathurl", pathurl(mf.path))
        rate_f, rate = self.clip_rate(mf)
        _rate_el(el, rate)
        if mf.kind == "video":
            frames = mf.frames or 0
        elif mf.kind == "image":
            frames = self.image_frames.get(mf.path, 1)
        else:
            frames = round((mf.duration_s or 0.0) * float(rate_f))
        _sub(el, "duration", frames)
        media = _sub(el, "media")
        if mf.kind in ("video", "image"):
            video = _sub(media, "video")
            sc = _sub(video, "samplecharacteristics")
            _rate_el(sc, rate)
            _sub(sc, "width", mf.width)
            _sub(sc, "height", mf.height)
            _sub(sc, "anamorphic", "FALSE")
            _sub(sc, "pixelaspectratio", "square")
            _sub(sc, "fielddominance", "none")
        if mf.has_audio:
            audio = _sub(media, "audio")
            sc = _sub(audio, "samplecharacteristics")
            _sub(sc, "depth", 16)
            _sub(sc, "samplerate", mf.sample_rate or 48000)
            _sub(audio, "channelcount", mf.channels or 2)

    # -------------------------------------------------------- the document

    def document(self) -> _Written:
        root = ET.Element("xmeml", version="5")
        project = _sub(root, "project")
        _sub(project, "name", self.plan.edl.title or self.name)
        children = _sub(project, "children")
        expected: list[_Expected] = []
        names: list[str] = []
        for n, rendition in enumerate(self.renditions):
            seq_name = f"{self.name} {rendition.id}"
            names.append(seq_name)
            expected = self.sequence(children, rendition, seq_name, expected if n else None)
        ET.indent(root, space="  ")
        body = ET.tostring(root, encoding="unicode")
        data = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + body + "\n").encode(
            "utf-8"
        )
        return _Written(data, names, expected, self.dips, self.overlay_quality, self.clamped)

    def sequence(
        self,
        parent: ET.Element,
        rendition: e.Rendition,
        seq_name: str,
        expected: list[_Expected] | None,
    ) -> list[_Expected]:
        plan = self.plan
        edl = plan.edl
        width, height = rendition.width, rendition.height
        seq = _sub(parent, "sequence", id=self.next_id("sequence"))
        _sub(
            seq,
            "uuid",
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"cutscene:{e.edl_sha256(edl)}:{rendition.id}")),
        )
        _sub(seq, "name", seq_name)
        _sub(seq, "duration", plan.total)
        _rate_el(seq, self.seq_rate)
        tc = _sub(seq, "timecode")
        _rate_el(tc, self.seq_rate)
        _sub(tc, "string", "00:00:00:00")
        _sub(tc, "frame", 0)
        _sub(tc, "displayformat", "NDF")
        media = _sub(seq, "media")
        video = _sub(media, "video")
        fmt = _sub(video, "format")
        sc = _sub(fmt, "samplecharacteristics")
        _rate_el(sc, self.seq_rate)
        _sub(sc, "width", width)
        _sub(sc, "height", height)
        _sub(sc, "anamorphic", "FALSE")
        _sub(sc, "pixelaspectratio", "square")
        _sub(sc, "fielddominance", "none")

        rows = self.storyline(_sub(video, "track"), rendition, width, height)
        self.overlay_tracks(video, rendition, width, height)
        self.audio_tracks(_sub(media, "audio"))
        self.markers(seq)
        if expected is None:
            return rows
        for row, new in zip(expected, rows, strict=True):
            row.crops.update(new.crops)
        return expected

    # -------------------------------------------------------- storyline

    def storyline(
        self, track: ET.Element, rendition: e.Rendition, width: int, height: int
    ) -> list[_Expected]:
        plan = self.plan
        pieces = plan.pieces
        dissolves = {tr.into: tr for tr in plan.transitions if tr.kind == "dissolve"}
        dips = [tr for tr in plan.transitions if tr.kind == "dip"]
        fade_in: dict[int, int] = {}
        fade_out: dict[int, int] = {}
        for tr in dips:
            black = tr.color.upper() == "#000000"
            self.dips[tr.into] = "black" if black else tr.color
            if tr.into == "end":
                idx_out = len(pieces) - 1
                fade_out[idx_out] = tr.before
                continue
            first = next(k for k, p in enumerate(pieces) if p.seg_id == tr.into and p.index == 0)
            if tr.after:
                fade_in[first] = tr.after
            if tr.before and first > 0:
                fade_out[first - 1] = tr.before
        rows: list[_Expected] = []
        for k, piece in enumerate(pieces):
            head = dissolves.get(piece.seg_id) if piece.index == 0 and k > 0 else None
            nxt = pieces[k + 1] if k + 1 < len(pieces) else None
            tail = dissolves.get(nxt.seg_id) if nxt is not None and nxt.index == 0 else None
            if head is not None:
                tr_el = _sub(track, "transitionitem")
                _sub(tr_el, "start", head.cut - head.before)
                _sub(tr_el, "end", head.cut + head.after)
                _sub(tr_el, "alignment", "center")
                _sub(tr_el, "cutPointTicks", 0)
                _rate_el(tr_el, self.seq_rate)
                eff = _sub(tr_el, "effect")
                _sub(eff, "name", "Cross Dissolve")
                _sub(eff, "effectid", "Cross Dissolve")
                _sub(eff, "effectcategory", "Dissolve")
                _sub(eff, "effecttype", "transition")
                _sub(eff, "mediatype", "video")
                _sub(eff, "wipecode", 0)
                _sub(eff, "wipeaccuracy", 100)
                _sub(eff, "startratio", 0)
                _sub(eff, "endratio", 1)
                _sub(eff, "reverse", "FALSE")
            rows.append(
                self.story_item(
                    track,
                    piece,
                    rendition,
                    width,
                    height,
                    head_frames=head.before if head is not None else None,
                    tail_frames=tail.after if tail is not None else None,
                    fade_in=fade_in.get(k, 0),
                    fade_out=fade_out.get(k, 0),
                )
            )
        return rows

    def story_item(
        self,
        track: ET.Element,
        piece: StoryPiece,
        rendition: e.Rendition,
        width: int,
        height: int,
        *,
        head_frames: int | None,
        tail_frames: int | None,
        fade_in: int,
        fade_out: int,
    ) -> _Expected:
        seg = piece.segment
        frames = piece.frames
        start = "-1" if head_frames is not None else str(piece.start)
        end = "-1" if tail_frames is not None else str(piece.end)
        if isinstance(seg, e.CardSegment):
            item = _sub(track, "generatoritem", id=self.next_id("generatoritem"))
            _sub(item, "name", piece.name)
            _sub(item, "enabled", "TRUE")
            _sub(item, "duration", frames)
            _rate_el(item, self.seq_rate)
            _sub(item, "start", start)
            _sub(item, "end", end)
            _sub(item, "in", 0)
            _sub(item, "out", frames)
            eff = _sub(item, "effect")
            _sub(eff, "name", "Color")
            _sub(eff, "effectid", "Color")
            _sub(eff, "effectcategory", "Matte")
            _sub(eff, "effecttype", "generator")
            _sub(eff, "mediatype", "video")
            p = _param(eff, "fillcolor", "Color", None, None)
            color = card_ground(seg, self.plan.edl, self.pack).lstrip("#")
            val = _sub(p, "value")
            _sub(val, "alpha", 255)
            _sub(val, "red", int(color[0:2], 16))
            _sub(val, "green", int(color[2:4], 16))
            _sub(val, "blue", int(color[4:6], 16))
            self.fades(item, 0, frames, self.fps, fade_in, fade_out, piece.name)
            return _Expected(piece.name, piece.start, piece.end, "card", None, 0.0)
        mf = piece.media
        assert mf is not None
        rate_f, rate = self.clip_rate(mf)
        per = rate_f / self.fps
        speed = piece.speed
        item = _sub(track, "clipitem", id=self.next_id("clipitem"))
        _sub(item, "name", piece.name)
        _sub(item, "enabled", "TRUE")
        if mf.kind == "image":
            duration = self.image_frames.get(mf.path, frames)
            in_r = 0
            src_in_s: float | None = None
            tolerance = 0.0
        else:
            media_frames = mf.frames or 0
            duration = round(media_frames / speed)
            src_frame_seconds = piece.src_in_frame / float(mf.fps or rate_f)
            in_r = round(src_frame_seconds * float(rate_f) / speed)
            src_in_s = src_frame_seconds
            tolerance = max(1.0, speed) / float(mf.fps or rate_f) + 1e-6
        out_r = in_r + round(frames * per)
        whens = [in_r + round(j * per) for j in range(frames)]
        if head_frames is not None:
            in_r -= round(head_frames * per)
        if tail_frames is not None:
            out_r += round(tail_frames * per)
        _sub(item, "duration", duration)
        _rate_el(item, rate)
        _sub(item, "start", start)
        _sub(item, "end", end)
        _sub(item, "in", in_r)
        _sub(item, "out", out_r)
        self.file_el(item, mf)
        crops = piece.crops[rendition.id]
        values = [_motion_for(c, mf.width, mf.height, width, height) for c in crops]
        _motion_filters(item, _dedupe(list(zip(whens, values, strict=True))))
        if mf.kind == "video" and abs(speed - 1.0) > 1e-12:
            _time_remap(item, speed, duration, mf.frames or 0)
        self.fades(item, whens[0], frames, rate_f, fade_in, fade_out, piece.name)
        row = _Expected(piece.name, piece.start, piece.end, piece.segment.kind, src_in_s, tolerance)
        row.crops[rendition.id] = (crops[0], crops[-1])
        return row

    def fades(
        self,
        item: ET.Element,
        when0: int,
        frames: int,
        rate_f: Fraction,
        fade_in: int,
        fade_out: int,
        name: str,
    ) -> None:
        if not fade_in and not fade_out:
            return
        if fade_in + fade_out > frames:
            self.clamped.append(name)
            total = fade_in + fade_out
            fade_in = frames * fade_in // total
            fade_out = frames - fade_in
        per = rate_f / self.fps
        track: list[tuple[int, float]] = []
        if fade_in:
            track += [(when0, 0.0), (when0 + round(fade_in * per), 100.0)]
        else:
            track += [(when0, 100.0)]
        if fade_out:
            track += [
                (when0 + round((frames - fade_out) * per), 100.0),
                (when0 + round(frames * per), 0.0),
            ]
        else:
            track += [(when0 + round(frames * per), 100.0)]
        _opacity_filter(item, _dedupe_scalar(track))

    # -------------------------------------------------------- overlays

    def overlay_tracks(
        self, video: ET.Element, rendition: e.Rendition, width: int, height: int
    ) -> None:
        plan = self.plan
        visual = [o for o in plan.overlays if not isinstance(o.overlay, e.TextOverlay)]
        lanes = sorted({o.lane for o in visual})
        gm = e.graphics_map(plan.edl.timeline, rendition)
        for lane in lanes:
            track = _sub(video, "track")
            for o in sorted((x for x in visual if x.lane == lane), key=lambda x: x.start):
                self.overlay_item(track, o, gm, width, height)

    def overlay_item(
        self, track: ET.Element, o: OverlayItem, gm: e.GraphicsMap, width: int, height: int
    ) -> None:
        ov = o.overlay
        mf = o.media
        assert mf is not None
        length = o.end - o.start
        rate_f, rate = self.clip_rate(mf)
        per = rate_f / self.fps
        item = _sub(track, "clipitem", id=self.next_id("clipitem"))
        _sub(item, "name", o.label)
        _sub(item, "enabled", "TRUE")
        timeline = self.plan.edl.timeline
        if isinstance(ov, e.ClipOverlay):
            speed = ov.speed
            sw, sh = mf.width, mf.height
            content = (
                e.Rect(*(float(v) for v in ov.crop))
                if ov.crop is not None
                else e.Rect(0.0, 0.0, float(sw), float(sh))
            )
            w_m = ov.w if ov.w is not None else float(timeline.width)
            h_m = ov.h if ov.h is not None else w_m / (content.w / content.h)
            rect = gm.rect(ov.x, ov.y, w_m, h_m)
            w_px = max(e.even_round(rect.w), 2)
            h_px = max(e.even_round(rect.h), 2)
            source_rect = content if ov.crop is not None else e.default_crop(sw, sh, w_px / h_px)
            if abs(source_rect.w / source_rect.h - w_px / h_px) > 0.5 / min(w_px, h_px):
                source_rect = e.reframe_crop(source_rect, sw, sh, w_px / h_px)
            crop = e.snap_crop(source_rect, sw, sh)
            values = _motion_for(
                crop, sw, sh, width, height, (rect.x, rect.y, float(w_px), float(h_px))
            )
            duration = round((mf.frames or 0) / speed)
            in_r = round(o.src_in_frame / float(mf.fps or rate_f) * float(rate_f) / speed)
        else:
            iw, ih = mf.width, mf.height
            if ov.w is not None and ov.h is not None:
                w_m, h_m = ov.w, ov.h
            elif ov.w is not None:
                w_m, h_m = ov.w, ov.w * ih / iw
            elif ov.h is not None:
                w_m, h_m = ov.h * iw / ih, ov.h
            else:
                w_m, h_m = float(iw), float(ih)
            rect = gm.rect(ov.x, ov.y, w_m, h_m)
            if abs(rect.h / ih - rect.w / iw) > 0.01 * (rect.w / iw):
                self.overlay_quality[o.label] = (
                    "its width and height give two scales; the width's is used"
                )
            values = _motion_for(
                (0, 0, iw, ih), iw, ih, width, height, (rect.x, rect.y, rect.w, rect.w * ih / iw)
            )
            duration = self.image_frames.get(mf.path, length)
            in_r = 0
            speed = 1.0
        out_r = in_r + round(length * per)
        _sub(item, "duration", duration)
        _rate_el(item, rate)
        _sub(item, "start", o.start)
        _sub(item, "end", o.end)
        _sub(item, "in", in_r)
        _sub(item, "out", out_r)
        self.file_el(item, mf)
        _motion_filters(item, [(in_r, values)])
        if mf.kind == "video" and abs(speed - 1.0) > 1e-12:
            _time_remap(item, speed, duration, mf.frames or 0)
        if o.fade_in or o.fade_out or ov.opacity < 1.0:
            op = 100.0 * ov.opacity
            track_vals: list[tuple[int, float]] = []
            if o.fade_in:
                track_vals += [(in_r, 0.0), (in_r + round(o.fade_in * per), op)]
            else:
                track_vals.append((in_r, op))
            if o.fade_out:
                track_vals += [(in_r + round((length - o.fade_out) * per), op), (out_r, 0.0)]
            else:
                track_vals.append((out_r, op))
            _opacity_filter(item, _dedupe_scalar(track_vals))

    # -------------------------------------------------------- audio

    def audio_tracks(self, audio: ET.Element) -> None:
        plan = self.plan
        _sub(audio, "numOutputChannels", 2)
        fmt = _sub(audio, "format")
        sc = _sub(fmt, "samplecharacteristics")
        _sub(sc, "depth", 16)
        _sub(sc, "samplerate", 48000)
        lanes: dict[str, set[int]] = {}
        for placed in plan.audio:
            lanes.setdefault(placed.bus, set()).add(placed.lane)
        order = [(bus, 0) for bus in AUDIO_BUSES]
        for bus in AUDIO_BUSES:
            order += [(bus, lane) for lane in sorted(lanes.get(bus, set())) if lane > 0]
        for bus, lane in order:
            track = _sub(audio, "track", **{"cutscene.bus": bus})
            for a in sorted(
                (x for x in plan.audio if x.bus == bus and x.lane == lane), key=lambda x: x.start
            ):
                mf = a.media
                rate_f, rate = self.clip_rate(mf)
                per = rate_f / self.fps
                item = _sub(track, "clipitem", id=self.next_id("clipitem"))
                _sub(item, "name", a.label)
                _sub(item, "enabled", "TRUE")
                if mf.kind == "video":
                    duration = round((mf.frames or 0) / a.speed)
                    in_r = round(a.src_in_s * float(rate_f) / a.speed)
                else:
                    duration = round((mf.duration_s or 0.0) * float(rate_f))
                    in_r = round(a.src_in_s * float(rate_f))
                _sub(item, "duration", duration)
                _rate_el(item, rate)
                _sub(item, "start", a.start)
                _sub(item, "end", a.end)
                _sub(item, "in", in_r)
                _sub(item, "out", in_r + round((a.end - a.start) * per))
                self.file_el(item, mf)
                st = _sub(item, "sourcetrack")
                _sub(st, "mediatype", "audio")
                _sub(st, "trackindex", 1)
                if mf.kind == "video" and abs(a.speed - 1.0) > 1e-12:
                    _time_remap(item, a.speed, duration, mf.frames or 0)

    # -------------------------------------------------------- markers

    def markers(self, seq: ET.Element) -> None:
        plan = self.plan
        rows: list[tuple[int, int, str, str]] = []
        for piece in plan.pieces:
            if piece.index == 0 and piece.segment.reason:
                rows.append((piece.start, -1, piece.seg_id, piece.segment.reason))
            if isinstance(piece.segment, e.CardSegment):
                text = " / ".join(t for t in (piece.segment.text, piece.segment.sub) if t)
                if text:
                    rows.append((piece.start, piece.end, f"card {piece.seg_id}", text))
        for tr in plan.transitions:
            if tr.kind == "spin":
                rows.append(
                    (
                        tr.cut - tr.before,
                        tr.cut + tr.after,
                        f"spin into {tr.into}",
                        f"spin of {tr.degrees or 0:g} degrees",
                    )
                )
        for o in plan.overlays:
            if isinstance(o.overlay, e.TextOverlay):
                rows.append((o.start, o.end, o.label, o.overlay.text))
        for start, end, name, comment in sorted(rows, key=lambda r: (r[0], r[2])):
            m = _sub(seq, "marker")
            _sub(m, "comment", comment)
            _sub(m, "name", name)
            _sub(m, "in", start)
            _sub(m, "out", end)


def _dedupe(rows: list[tuple[int, dict[str, float]]]) -> list[tuple[int, dict[str, float]]]:
    out: dict[int, dict[str, float]] = {}
    for when, values in rows:
        out[when] = values
    return sorted(out.items())


def _dedupe_scalar(rows: list[tuple[int, float]]) -> list[tuple[int, float]]:
    out: dict[int, float] = {}
    for when, value in rows:
        out[when] = value
    return sorted(out.items())


def _selected(edl: e.Edl, options: Mapping[str, Any]) -> list[e.Rendition]:
    every = edl.output_renditions()
    wanted = options.get("renditions")
    if wanted is None:
        return every
    if isinstance(wanted, str):
        wanted = [wanted]
    if not isinstance(wanted, list) or not wanted or not all(isinstance(w, str) for w in wanted):
        raise InvalidInput(
            "options.renditions must be a non-empty list of rendition ids",
            fix=f"set options.renditions to a subset of {[r.id for r in every]}",
        )
    known = [r.id for r in every]
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise InvalidInput(
            f"options.renditions names {', '.join(unknown)}, which this edit does not have",
            fix=f"set options.renditions to a subset of {known}",
        )
    return [r for r in every if r.id in wanted]


def to_fcp7_xml(
    edl: e.Edl, media: Mapping[str, MediaInfo], *, config: Config, pack: PackBundle | None
) -> bytes:
    """The edit as FCP 7 XML bytes, one sequence per rendition, laid out as the module docstring describes."""
    request = ExportRequest(
        edl=edl, target="fcpxml", out_dir=config.base_dir, config=config, media=media, pack=pack
    )
    plan = build_plan(request)
    return _Writer(plan, name="edit", renditions=edl.output_renditions(), pack=pack).document().data


# ---------------------------------------------------------------- export


def planned_files(request: ExportRequest) -> list[Path]:
    """``<name>.xml``, the SRT sidecar when the edit has captions, and one ``.cube`` per look that has a color part."""
    out = [request.out_dir / f"{request.name}.xml"]
    if request.edl.captions is not None and request.edl.captions.cues:
        out.append(request.out_dir / f"{request.name}.srt")
    for lid, mode in lut_plan(request.edl).items():
        if mode:
            out.append(request.out_dir / lut_file_name(request.name, lid))
    return out


def export(request: ExportRequest) -> ExportResult:
    """Write the edit as FCP 7 XML with its sidecars, import the XML back and compare."""
    from cutscene.connectors.srt import compare_cues, cues_to_srt, parse_srt

    edl, config, name = request.edl, request.config, request.name
    renditions = _selected(edl, request.options)
    plan = build_plan(request)
    writer = _Writer(plan, name=name, renditions=renditions, pack=request.pack)
    written = writer.document()
    path = request.out_dir / f"{name}.xml"
    overwrite = request.overwrite
    write_bytes(path, written.data, config, overwrite=overwrite)
    files = [exported_file(path, "timeline", config)]
    luts = write_luts(
        edl,
        config=config,
        pack=request.pack,
        out_dir=request.out_dir,
        name=name,
        overwrite=overwrite,
    )
    checks: list[str] = []
    problems: list[str] = []
    if plan.cues:
        srt_path = request.out_dir / f"{name}.srt"
        write_text(srt_path, cues_to_srt(plan.cues), config, overwrite=overwrite)
        files.append(exported_file(srt_path, "captions", config))
        ok, found = compare_cues(
            plan.cues, parse_srt(read_text(srt_path, config)), e.format_fps(plan.fps)
        )
        checks.append("caption sidecar")
        if not ok:
            problems.append(f"SRT sidecar: {found}")
    for _lid, outcome in sorted(luts.items()):
        if outcome.path is None:
            continue
        files.append(exported_file(outcome.path, "lut", config))
        size, entries = read_cube_size(outcome.path, config)
        if entries != size**3:
            problems.append(f"{outcome.path.name} holds {entries} entries for size {size}")
    if any(o.path for o in luts.values()):
        checks.append("LUT files")
    ok, detail = _readback(path, written, plan, renditions, config)
    round_trip = RoundTrip(
        ok=ok and not problems,
        detail=detail + (f" Also: {'; '.join(problems)}." if problems else ""),
        checked=["segment count", "segment frames", "source ranges", "crops"] + checks,
    )
    notes = list(plan.cue_notes)
    if plan.beat_note:
        notes.append(plan.beat_note)
    if written.clamped_fades:
        notes.append(
            f"dip fades on {', '.join(written.clamped_fades[:4])} were shortened to fit their clip items"
        )
    hdr = plan.hdr_sources()
    if hdr:
        notes.append(
            f"{len(hdr)} source(s) are HDR ({', '.join(hdr[:4])}); an editor applies its own color management, so its picture will not match the render until that is set."
        )
    return ExportResult(
        target="fcpxml",
        files=files,
        fidelity=_fidelity(plan, written, luts, renditions, name),
        round_trip=round_trip,
        app_versions={"xmeml": "5"},
        notes=notes,
    )


def _readback(
    path: Path,
    written: _Written,
    plan: ExportPlan,
    renditions: Sequence[e.Rendition],
    config: Config,
) -> tuple[bool, str]:
    read = read_fcpxml(path, config=config)
    lay = e.layout(read)
    rows = written.expected
    differences: list[str] = []
    if len(read.video) != len(rows):
        differences.append(f"{len(read.video)} segments read back where {len(rows)} were written")
    read_renditions = read.output_renditions()
    if len(read_renditions) != len(renditions):
        differences.append(
            f"{len(read_renditions)} renditions read back where {len(renditions)} were written"
        )
    media = {sid: _size_of(plan, read, sid, config) for sid in read.sources}
    crop_checks = 0
    crop_ok = 0
    range_ok = 0
    for seg, span, row in zip(read.video, lay.spans, rows, strict=False):
        good = span.start_frame == row.start and span.end_frame == row.end
        if isinstance(seg, e.ClipSegment) and row.src_in_s is not None:
            good = good and abs(seg.in_ - row.src_in_s) <= row.src_tolerance_s
        if good:
            range_ok += 1
        elif len(differences) < 3:
            differences.append(
                f"{row.name}: frames {span.start_frame}-{span.end_frame} where {row.start}-{row.end} were written"
            )
        if isinstance(seg, e.CardSegment):
            continue
        size = media.get(seg.source)
        if size is None:
            continue
        for written_r, read_r in zip(renditions, read_renditions, strict=False):
            pair = row.crops.get(written_r.id)
            if pair is None:
                continue
            for position, want in ((0.0, pair[0]), (1.0, pair[1])):
                got = e.effective_crop(read, seg, read_r, position, size[0], size[1])
                crop_checks += 1
                if all(abs(a - b) <= 1 for a, b in zip(got, want, strict=True)):
                    crop_ok += 1
                elif len(differences) < 3:
                    differences.append(
                        f"{row.name} on {written_r.id}: crop {list(got)} where {list(want)} was written"
                    )
    ok = not differences and range_ok == len(rows) and crop_ok == crop_checks
    detail = (
        f"read_fcpxml read back {len(read.video)} of {len(rows)} segments, {range_ok} with their frames and "
        f"source ranges, and {crop_ok} of {crop_checks} crops within 1 px in {len(read_renditions)} sequence(s)."
    )
    if differences:
        detail += f" Differences: {'; '.join(differences[:3])}."
    return ok, detail


def _size_of(plan: ExportPlan, read: e.Edl, sid: str, config: Config) -> tuple[int, int] | None:
    want = config.resolve_read(read.sources[sid].path, must_exist=False, kind="file")
    for mf in plan.sources.values():
        if mf.path == want:
            return mf.width, mf.height
    return None


def _fidelity(
    plan: ExportPlan,
    written: _Written,
    luts: Mapping[str, LutOutcome],
    renditions: Sequence[e.Rendition],
    name: str,
) -> Fidelity:
    edl = plan.edl
    fb = FidelityBuilder(edl)
    with_pieces = {p.seg_id for p in plan.pieces}
    clips, stills, cards, empty = [], [], [], []
    for seg in edl.video:
        if seg.id not in with_pieces:
            empty.append(seg.id)
        elif isinstance(seg, e.ClipSegment):
            clips.append(seg.id)
        elif isinstance(seg, e.StillSegment):
            stills.append(seg.id)
        else:
            cards.append(seg.id)
    fb.put("segment", clips, "kept", "clip items with in, out, start and end on video track 1")
    fb.put("segment", stills, "kept", "still clip items on video track 1")
    fb.put("segment", cards, "approximated", "color mattes; text in a marker")
    fb.put("segment", empty, "dropped", "it snaps to zero frames")
    for sid in fb.pending("speed"):
        count = len(plan.pieces_of(sid))
        if count <= 1:
            fb.put("speed", [sid], "kept", "constant speed as a Time Remap filter")
        else:
            fb.put(
                "speed",
                [sid],
                "approximated",
                f"{count} constant-speed pieces cut at its keyframes",
            )
    moving = [
        sid
        for sid in fb.pending("crop")
        if any(p.static_crop(r.id) is None for p in plan.pieces_of(sid) for r in renditions)
    ]
    fb.put("crop", moving, "kept", "Crop and Basic Motion keyframes on every output frame")
    fb.put("crop", fb.pending("crop"), "kept", "Crop and Basic Motion filters on each clip item")
    fb.put("zoom", fb.pending("zoom"), "kept", "in the Basic Motion scale and the Crop filter")
    for lid in fb.pending("look"):
        outcome = luts.get(lid)
        how = outcome.how if outcome is not None else "not written"
        fb.put("look", [lid], "dropped", f"{how}; FCP 7 XML holds no grade")
    for tr in plan.transitions:
        if ("transition", tr.into) not in fb.pending_parts():
            continue
        if tr.kind == "dissolve":
            fb.put(
                "transition",
                [tr.into],
                "kept",
                "Cross Dissolve transition items centered on the cut",
            )
        elif tr.kind == "dip":
            if written.dips.get(tr.into) == "black":
                fb.put(
                    "transition",
                    [tr.into],
                    "kept",
                    "Opacity fades to the black sequence background",
                )
            else:
                fb.put(
                    "transition",
                    [tr.into],
                    "approximated",
                    f"Opacity fades to black, not to {tr.color}",
                )
        else:
            fb.put(
                "transition",
                [tr.into],
                "dropped",
                "a sequence marker at the cut; FCP 7 XML has no spin",
            )
    fb.put("transition", fb.pending("transition"), "dropped", "it covers no frame")
    for o in plan.overlays:
        if isinstance(o.overlay, e.TextOverlay):
            fb.put("overlay", [o.label], "dropped", "a sequence marker; no text generator")
        elif o.label in written.overlay_quality:
            fb.put("overlay", [o.label], "approximated", written.overlay_quality[o.label])
        elif isinstance(o.overlay, e.ImageOverlay):
            fb.put(
                "overlay",
                [o.label],
                "kept",
                "clip items above the storyline with Basic Motion and Opacity",
            )
        else:
            fb.put(
                "overlay",
                [o.label],
                "kept",
                "clip items above the storyline with Crop, Basic Motion and Opacity",
            )
    for label, why in plan.overlay_problems.items():
        fb.put("overlay", [label], "dropped", f"left out: {why}")
    if ("caption", "cues") in fb.pending_parts():
        if plan.cues:
            fb.put("caption", ["cues"], "kept", f"in the SRT sidecar {name}.srt")
        else:
            fb.put("caption", ["cues"], "dropped", "no cue covers a frame of the timeline")
    fb.put(
        "caption",
        [i for i in fb.pending("caption") if i == "emphasis"],
        "approximated",
        "plain text in the SRT sidecar",
    )
    fb.put(
        "caption",
        [i for i in fb.pending("caption") if i == "style"],
        "dropped",
        "not in FCP 7 XML or SRT",
    )
    placed = {a.bus for a in plan.audio}
    for n, bus in enumerate(AUDIO_BUSES):
        if bus not in fb.pending("audio"):
            continue
        if bus in plan.audio_problems:
            fb.put(
                "audio",
                [bus],
                "approximated",
                f"on audio track {n + 1} where it could be placed; {plan.audio_problems[bus]}",
            )
        elif bus in placed:
            fb.put("audio", [bus], "kept", f"clip items on audio track {n + 1}")
        else:
            fb.put("audio", [bus], "dropped", "no sound to place: its files have no audio stream")
    fb.put(
        "audio",
        fb.pending("audio"),
        "dropped",
        "gain, ducking, fades, voice chain, loudness target; in the render's stems",
    )
    chosen = {r.id for r in renditions}
    fb.put(
        "rendition",
        [r for r in fb.pending("rendition") if r in chosen],
        "kept",
        "one sequence per rendition, each with its own crops",
    )
    fb.put(
        "rendition",
        fb.pending("rendition"),
        "dropped",
        "not written: left out by options.renditions",
    )
    return fb.build()


# ---------------------------------------------------------------- import


def _text(el: ET.Element | None, path: str, default: str | None = None) -> str | None:
    if el is None:
        return default
    found = el.find(path)
    if found is None or found.text is None:
        return default
    return found.text.strip()


def _int(el: ET.Element | None, path: str, default: int) -> int:
    text = _text(el, path)
    try:
        return int(float(text)) if text is not None else default
    except ValueError:
        return default


def _rate(el: ET.Element | None) -> Fraction | None:
    if el is None:
        return None
    rate = el.find("rate")
    if rate is None:
        return None
    tb = _text(rate, "timebase")
    if tb is None:
        return None
    try:
        base = round(float(tb))
    except ValueError:
        return None
    return _rate_of(base, (_text(rate, "ntsc", "FALSE") or "FALSE").upper() == "TRUE")


def _top_sequences(root: ET.Element) -> list[ET.Element]:
    out: list[ET.Element] = []

    def walk(el: ET.Element) -> None:
        for child in el:
            if child.tag == "sequence":
                out.append(child)
            elif child.tag not in ("clipitem", "generatoritem", "clip", "file"):
                walk(child)

    walk(root)
    return out


@dataclass
class _Param:
    static: float | tuple[float, float] | None
    keys: list[tuple[int, float | tuple[float, float]]]

    def at(self, when: int) -> float | tuple[float, float] | None:
        if not self.keys:
            return self.static
        if when <= self.keys[0][0]:
            return self.keys[0][1]
        for (w0, v0), (w1, v1) in zip(self.keys, self.keys[1:], strict=False):
            if when <= w1:
                t = (when - w0) / (w1 - w0) if w1 > w0 else 1.0
                if isinstance(v0, tuple) and isinstance(v1, tuple):
                    return (v0[0] + (v1[0] - v0[0]) * t, v0[1] + (v1[1] - v0[1]) * t)
                if isinstance(v0, float) and isinstance(v1, float):
                    return v0 + (v1 - v0) * t
        return self.keys[-1][1]


def _value(el: ET.Element) -> float | tuple[float, float] | None:
    h = _text(el, "horiz")
    v = _text(el, "vert")
    if h is not None and v is not None:
        return (float(h), float(v))
    if el.text is not None and el.text.strip():
        try:
            return float(el.text.strip())
        except ValueError:
            return None
    return None


def _params(item: ET.Element, effectid: str) -> dict[str, _Param] | None:
    for flt in item.findall("filter"):
        eff = flt.find("effect")
        if eff is None:
            continue
        eid = (_text(eff, "effectid") or "").lower()
        if eid != effectid.lower():
            continue
        out: dict[str, _Param] = {}
        for p in eff.findall("parameter"):
            pid = (_text(p, "parameterid") or _text(p, "name") or "").strip()
            keys: list[tuple[int, float | tuple[float, float]]] = []
            for kf in p.findall("keyframe"):
                when = _text(kf, "when")
                val_el = kf.find("value")
                if when is None or val_el is None:
                    continue
                val = _value(val_el)
                if val is not None:
                    keys.append((int(float(when)), val))
            val_el = p.find("value")
            static = _value(val_el) if val_el is not None else None
            out[pid] = _Param(static, sorted(keys))
        return out
    return None


def _num_at(params: Mapping[str, _Param] | None, pid: str, when: int, default: float) -> float:
    if params is None or pid not in params:
        return default
    value = params[pid].at(when)
    return float(value) if isinstance(value, float) else default


def _point_at(params: Mapping[str, _Param] | None, when: int) -> tuple[float, float]:
    if params is None or "center" not in params:
        return 0.0, 0.0
    value = params["center"].at(when)
    return value if isinstance(value, tuple) else (0.0, 0.0)


def _whens(*groups: Mapping[str, _Param] | None) -> list[int]:
    found: set[int] = set()
    for params in groups:
        if params is None:
            continue
        for p in params.values():
            found.update(w for w, _ in p.keys)
    return sorted(found)


def _crop_at(
    motion: Mapping[str, _Param] | None,
    crop: Mapping[str, _Param] | None,
    when: int,
    sw: int,
    sh: int,
    fw: int,
    fh: int,
) -> Crop4:
    s = _num_at(motion, "scale", when, 100.0) / 100.0
    s = s if s > 0 else 1.0
    horiz, vert = _point_at(motion, when)
    win_w, win_h = fw / s, fh / s
    cx = sw / 2.0 - horiz * fw / s
    cy = sh / 2.0 - vert * fh / s
    window = e.Rect(cx - win_w / 2.0, cy - win_h / 2.0, win_w, win_h)
    left = _num_at(crop, "left", when, 0.0) * sw / 100.0
    right = _num_at(crop, "right", when, 0.0) * sw / 100.0
    top = _num_at(crop, "top", when, 0.0) * sh / 100.0
    bottom = _num_at(crop, "bottom", when, 0.0) * sh / 100.0
    region = e.Rect(left, top, sw - left - right, sh - top - bottom)
    tol_x, tol_y = max(2.0, 0.02 * window.w), max(2.0, 0.02 * window.h)
    close = (
        abs(region.x - window.x) <= tol_x
        and abs(region.y - window.y) <= tol_y
        and abs(region.x + region.w - window.x - window.w) <= tol_x
        and abs(region.y + region.h - window.y - window.h) <= tol_y
    )
    if max(left, right, top, bottom) > 0.01 and close:
        window = region
    elif max(left, right, top, bottom) > 0.01:
        x0, y0 = max(window.x, left), max(window.y, top)
        x1 = min(window.x + window.w, sw - right)
        y1 = min(window.y + window.h, sh - bottom)
        if x1 - x0 > 1.0 and y1 - y0 > 1.0:
            window = e.Rect(x0, y0, x1 - x0, y1 - y0)
    if (
        window.x < -0.5
        or window.y < -0.5
        or window.x + window.w > sw + 0.5
        or window.y + window.h > sh + 0.5
    ):
        window = e.reframe_crop(window, sw, sh, window.w / window.h)
    return e.snap_crop(window, sw, sh)


def _placed_rect(
    motion: Mapping[str, _Param] | None,
    when: int,
    region: e.Rect,
    sw: int,
    sh: int,
    fw: int,
    fh: int,
) -> e.Rect:
    s = _num_at(motion, "scale", when, 100.0) / 100.0
    horiz, vert = _point_at(motion, when)
    img_cx = fw / 2.0 + horiz * fw
    img_cy = fh / 2.0 + vert * fh
    return e.Rect(
        img_cx + s * (region.x - sw / 2.0),
        img_cy + s * (region.y - sh / 2.0),
        s * region.w,
        s * region.h,
    )


def _fades(item: ET.Element, in_r: int, out_r: int) -> tuple[int, int, float]:
    """Fade-in and fade-out lengths (clip frames) and the opacity (0 to 1) from an Opacity filter."""
    params = _params(item, "opacity")
    if params is None or "opacity" not in params:
        return 0, 0, 1.0
    p = params["opacity"]
    if not p.keys:
        value = p.static if isinstance(p.static, float) else 100.0
        return 0, 0, min(max(value / 100.0, 0.0), 1.0)
    keys = [(w, float(v)) for w, v in p.keys if isinstance(v, float)]
    if not keys:
        return 0, 0, 1.0
    top = max(v for _, v in keys)
    fade_in = fade_out = 0
    if keys[0][1] <= 0.5 and keys[0][0] <= in_r + 1:
        reach = next((w for w, v in keys if v >= top - 0.5), keys[0][0])
        fade_in = max(reach - keys[0][0], 0)
    if keys[-1][1] <= 0.5 and keys[-1][0] >= out_r - 1:
        last_top = next((w for w, v in reversed(keys) if v >= top - 0.5), keys[-1][0])
        fade_out = max(keys[-1][0] - last_top, 0)
    return fade_in, fade_out, min(max(top / 100.0, 0.0), 1.0)


@dataclass
class _Item:
    el: ET.Element
    kind: str
    start: int
    end: int
    head: int = 0
    """Timeline frames between the start of a preceding transition and this item's cut point."""


def _track_items(track: ET.Element) -> tuple[list[_Item], list[tuple[int, ET.Element]]]:
    """The clip and generator items of a track with their cut points resolved, and the transitions with the index of the item after them."""
    children = [c for c in track if c.tag in ("clipitem", "generatoritem", "transitionitem")]
    items: list[_Item] = []
    transitions: list[tuple[int, ET.Element]] = []

    def cut_point(tr: ET.Element) -> int:
        start, end = _int(tr, "start", 0), _int(tr, "end", 0)
        alignment = (_text(tr, "alignment", "center") or "center").lower()
        if alignment in ("end", "end-black"):
            return end
        if alignment in ("start", "start-black"):
            return start
        return int((start + end) / 2)

    for k, child in enumerate(children):
        if child.tag == "transitionitem":
            transitions.append((len(items), child))
            continue
        start, end = _int(child, "start", 0), _int(child, "end", 0)
        head = 0
        if start < 0:
            prev = children[k - 1] if k > 0 and children[k - 1].tag == "transitionitem" else None
            if prev is not None:
                start = cut_point(prev)
                head = start - _int(prev, "start", start)
            else:
                start = items[-1].end if items else 0
        if end < 0:
            nxt = (
                children[k + 1]
                if k + 1 < len(children) and children[k + 1].tag == "transitionitem"
                else None
            )
            end = cut_point(nxt) if nxt is not None else start
        items.append(_Item(child, child.tag, start, end, head))
    return items, transitions


class _Files:
    def __init__(self, root: ET.Element) -> None:
        self.by_id: dict[str, ET.Element] = {}
        for el in root.iter("file"):
            fid = el.get("id")
            if fid and (fid not in self.by_id or el.find("pathurl") is not None):
                if el.find("pathurl") is not None or fid not in self.by_id:
                    self.by_id[fid] = el

    def of(self, item: ET.Element) -> ET.Element | None:
        ref = item.find("file")
        if ref is None:
            return None
        if ref.find("pathurl") is not None:
            return ref
        return self.by_id.get(ref.get("id") or "", ref)


def _file_size(file_el: ET.Element, config: Config, real: Path | None) -> tuple[int, int] | None:
    sc = file_el.find("media/video/samplecharacteristics")
    w, h = _int(sc, "width", 0), _int(sc, "height", 0)
    if w > 0 and h > 0:
        return w, h
    if real is not None:
        from cutscene.core.probe import probe_file

        try:
            # probe_file reads through the roots; a missing or refused file gives no size.
            info = probe_file(real, config=config)
        except Exception:  # noqa: BLE001 - a file that does not probe gives no size
            return None
        if info.video is not None:
            return info.video.width, info.video.height
    return None


def read_fcpxml(path: Path, *, config: Config) -> e.Edl:
    """Import FCP 7 XML (``xmeml``) as edl/1.

    The first sequence becomes the timeline (rate and size). Video track 1
    becomes the storyline in order: clip items become clips (range, constant
    speed from Time Remap, and the crop the frame shows, from the Basic
    Motion and Crop filters, keyframes included), clip items of images
    become stills, generators and gaps become cards, Cross Dissolves become
    dissolves and Opacity fades to black at cuts become dips. Every further
    sequence with the same storyline becomes a rendition whose crops are its
    own. Upper video tracks become cutaways and image overlays; audio tracks
    fill the buses (by their ``cutscene.bus`` attribute, else by length).

    Raises ``PathRefused`` when a clip names a file outside the allowed roots
    and ``InvalidInput`` for a file that is not FCP 7 XML or that declares
    XML entities.
    """
    real = config.resolve_read(path, kind="file")
    shown = config.display_path(real)
    data = config.read_bytes(real)
    if b"<!ENTITY" in data:
        raise InvalidInput(
            f"{shown} declares XML entities, which cutscene does not expand",
            fix="export the sequence again from the editor, without entity declarations",
        )
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise InvalidInput(
            f"{shown} is not well-formed XML: {exc}", fix="pass an FCP 7 XML file"
        ) from None
    if root.tag != "xmeml":
        raise InvalidInput(
            f"{shown} is not FCP 7 XML: its root element is <{root.tag}>, not <xmeml>",
            fix="pass an FCP 7 XML (xmeml) file; FCPXML from Final Cut Pro 10 is a different format",
        )
    sequences = _top_sequences(root)
    if not sequences:
        raise InvalidInput(
            f"{shown} holds no sequence", fix="export a sequence, not a bin of clips"
        )
    files = _Files(root)
    table = SourceTable(config)
    notes: list[str] = []
    first = sequences[0]
    fps = _rate(first) or Fraction(30)
    sc = first.find("media/video/format/samplecharacteristics")
    fw, fh = _int(sc, "width", 0), _int(sc, "height", 0)
    v_tracks = first.findall("media/video/track")
    if not v_tracks:
        raise InvalidInput(
            f"{shown}: the first sequence has no video track", fix="export a sequence with video"
        )
    used: set[str] = set()
    sizes: dict[str, tuple[int, int]] = {}
    segments, transitions = _read_storyline(
        v_tracks[0], files, table, fps, fw, fh, used, sizes, notes, config
    )
    if not segments:
        raise InvalidInput(
            f"{shown}: video track 1 of the first sequence is empty",
            fix="export a sequence with clips",
        )
    if fw <= 0 or fh <= 0:
        fw, fh = next(iter(sizes.values()), (1920, 1080))
        notes.append(f"the sequence size is not in the file; it was set to {fw} x {fh}")
    width, height = even_size(fw, fh)
    renditions: list[dict[str, Any]] = []
    if len(sequences) > 1:
        rid_used: set[str] = set()
        renditions.append(
            {"id": _rendition_id(first, rid_used, 1), "width": width, "height": height}
        )
        for n, seq in enumerate(sequences[1:], start=2):
            rend = _read_rendition(seq, files, table, segments, sizes, n, rid_used, notes, config)
            if rend is not None:
                renditions.append(rend)
    overlays = _read_overlays(v_tracks[1:], files, table, fps, fw, fh, notes, config)
    total_s = sum(_seg_seconds(s) for s in segments)
    audio = _read_audio(
        first.findall("media/audio/track"), files, table, fps, notes, config, total_s
    )
    data_doc: dict[str, Any] = {
        "schema": "edl/1",
        "title": (_text(first, "name") or "")[:200] or None,
        "timeline": {"fps": e.format_fps(fps), "width": width, "height": height},
        "sources": table.sources,
        "video": segments,
    }
    if renditions:
        data_doc["renditions"] = renditions
    if transitions:
        data_doc["transitions"] = transitions
    if overlays:
        data_doc["overlays"] = overlays
    if audio:
        data_doc["audio"] = audio
    return build_edl(
        {k: v for k, v in data_doc.items() if v is not None}, notes, f"{shown} (FCP 7 XML)"
    )


def _rendition_id(seq: ET.Element, used: set[str], n: int) -> str:
    import re

    name = (_text(seq, "name") or "").strip()
    token = name.split()[-1] if name.split() else ""
    if re.match(r"^[A-Za-z0-9][A-Za-z0-9_]{0,31}$", token) and token not in used:
        used.add(token)
        return token
    rid = f"seq{n}"
    while rid in used:
        rid += "_"
    used.add(rid)
    return rid


def _seg_seconds(seg: Mapping[str, Any]) -> float:
    if seg.get("duration") is not None:
        return float(seg["duration"])
    return (float(seg["out"]) - float(seg["in"])) / float(seg.get("speed", 1.0))


def _clip_speed(item: ET.Element, notes: list[str]) -> float:
    params = _params(item, "timeremap")
    if params is None:
        return 1.0
    speed = _num_at(params, "speed", 0, 100.0) / 100.0
    rev_el = None
    for flt in item.findall("filter"):
        eff = flt.find("effect")
        if eff is not None and (_text(eff, "effectid") or "").lower() == "timeremap":
            for p in eff.findall("parameter"):
                if (_text(p, "parameterid") or "") == "reverse":
                    rev_el = _text(p, "value")
    if (rev_el or "").upper() == "TRUE" or speed < 0:
        notes.append(f"{_text(item, 'name') or 'a clip'} plays in reverse; it was imported forward")
        speed = abs(speed)
    if speed == 0:
        notes.append(
            f"{_text(item, 'name') or 'a clip'} is a freeze frame; it was imported at speed 1"
        )
        speed = 1.0
    return min(max(speed, 0.05), 20.0)


def _visual(
    item: _Item,
    files: _Files,
    table: SourceTable,
    fps: Fraction,
    fw: int,
    fh: int,
    sizes: dict[str, tuple[int, int]],
    notes: list[str],
    config: Config,
) -> dict[str, Any] | None:
    """A storyline segment from a clip item: a clip or a still, with its crop."""
    el = item.el
    frames = item.end - item.start
    file_el = files.of(el)
    url = _text(file_el, "pathurl") if file_el is not None else None
    name = _text(el, "name") or ""
    if file_el is None or url is None:
        notes.append(f"{name or 'a clip item'} names no media file; it became a plain card")
        return None
    sid = table.add(url, None)
    real = table.path(sid)
    size = _file_size(file_el, config, real)
    if size is not None:
        sizes[sid] = size
    rate = _rate(el) or _rate(file_el) or fps
    in_r = _int(el, "in", 0)
    speed = _clip_speed(el, notes)
    per = rate / fps
    in_at_cut = in_r + round(item.head * per)
    motion, crop_params = _params(el, "basic"), _params(el, "crop")
    still = Path(path_from_url(url)).suffix.lower() in IMAGE_SUFFIXES
    seg: dict[str, Any]
    if still:
        seg = {"kind": "still", "source": sid, "duration": seconds(frames / float(fps))}
        in_s = 0.0
        out_s = 0.0
    else:
        in_s = seconds(in_at_cut * speed / float(rate))
        out_s = seconds(in_s + frames / float(fps) * speed)
        seg = {"kind": "clip", "source": sid, "in": in_s, "out": out_s}
        if abs(speed - 1.0) > 1e-9:
            seg["speed"] = round(speed, 9)
        duration = fit_duration(in_s, out_s, speed, frames, fps)
        if duration is not None:
            seg["duration"] = duration
    if size is not None and fw > 0 and fh > 0:
        seg["crop"] = _crop_value(
            motion,
            crop_params,
            in_at_cut,
            frames,
            per,
            size,
            fw,
            fh,
            still,
            in_s,
            out_s,
            speed,
            rate,
        )
    return seg


def _crop_value(
    motion: Mapping[str, _Param] | None,
    crop_params: Mapping[str, _Param] | None,
    in_at_cut: int,
    frames: int,
    per: Fraction,
    size: tuple[int, int],
    fw: int,
    fh: int,
    still: bool,
    in_s: float,
    out_s: float,
    speed: float,
    rate: Fraction,
) -> Any:
    sw, sh = size
    whens = _whens(motion, crop_params)
    if not whens:
        return list(_crop_at(motion, crop_params, in_at_cut, sw, sh, fw, fh))
    keys: list[tuple[float, Crop4]] = []
    for when in whens:
        if still:
            j = (when - in_at_cut) / float(per) if per else 0.0
            position = j / (frames - 1) if frames > 1 else 0.0
        else:
            span = out_s - in_s
            src = when * speed / float(rate)
            position = (src - in_s) / span if span > 0 else 0.0
        keys.append(
            (min(max(position, 0.0), 1.0), _crop_at(motion, crop_params, when, sw, sh, fw, fh))
        )
    dedup: dict[float, Crop4] = {}
    for position, crop in keys:
        dedup[round(position, 6)] = crop
    ordered = sorted(dedup.items())
    if len({c for _, c in ordered}) == 1:
        return list(ordered[0][1])
    return [[p, list(c)] for p, c in simplify_crop_keys(ordered)]


def _read_storyline(
    track: ET.Element,
    files: _Files,
    table: SourceTable,
    fps: Fraction,
    fw: int,
    fh: int,
    used: set[str],
    sizes: dict[str, tuple[int, int]],
    notes: list[str],
    config: Config,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items, transitions = _track_items(track)
    segments: list[dict[str, Any]] = []
    fades: list[tuple[int, int]] = []
    cursor = 0
    index_of_item: dict[int, int] = {}
    for k, item in enumerate(items):
        if item.start > cursor:
            segments.append(
                {
                    "id": unique_id(f"gap{len(segments) + 1}", used, "g"),
                    "kind": "card",
                    "duration": seconds((item.start - cursor) / float(fps)),
                }
            )
            fades.append((0, 0))
            notes.append(f"a gap of {item.start - cursor} frames became a plain card")
        frames = item.end - item.start
        if frames <= 0:
            continue
        name = _text(item.el, "name") or ""
        seg: dict[str, Any] | None
        if item.kind == "generatoritem":
            seg = {"kind": "card", "duration": seconds(frames / float(fps))}
            params = None
            eff = item.el.find("effect")
            if eff is not None:
                for p in eff.findall("parameter"):
                    val = p.find("value")
                    if val is not None and val.find("red") is not None:
                        params = val
            if params is not None:
                r, g, b = (_int(params, c, 0) for c in ("red", "green", "blue"))
                seg["ground"] = f"#{r:02X}{g:02X}{b:02X}"
        else:
            seg = _visual(item, files, table, fps, fw, fh, sizes, notes, config)
            if seg is None:
                seg = {"kind": "card", "duration": seconds(frames / float(fps))}
        seg["id"] = unique_id(name or f"v{len(segments) + 1}", used, "v")
        index_of_item[k] = len(segments)
        segments.append(seg)
        in_r, out_r = _int(item.el, "in", 0), _int(item.el, "out", 0)
        rate = _rate(item.el) or fps
        fi, fo, _ = _fades(item.el, in_r, out_r)
        per = float(rate / fps)
        fades.append((round(fi / per) if per else fi, round(fo / per) if per else fo))
        cursor = item.end
    out_tr: list[dict[str, Any]] = []
    for after_index, tr in transitions:
        target = index_of_item.get(after_index)
        frames = _int(tr, "end", 0) - _int(tr, "start", 0)
        if target is None or frames <= 0:
            continue
        eff = tr.find("effect")
        label = ((_text(eff, "effectid") or "") + " " + (_text(eff, "name") or "")).lower()
        if "dissolve" in label and "dip" not in label and target > 0:
            out_tr.append(
                {
                    "into": segments[target]["id"],
                    "kind": "dissolve",
                    "duration": seconds(frames / float(fps)),
                }
            )
        elif "dip" in label or "black" in (_text(tr, "alignment") or ""):
            out_tr.append(
                {
                    "into": segments[target]["id"],
                    "kind": "dip",
                    "duration": seconds(frames / float(fps)),
                }
            )
        else:
            notes.append(
                f"transition {label.strip() or 'item'} is not a dissolve or a dip and was left out"
            )
    for k, seg in enumerate(segments):
        fi, fo = fades[k]
        prev_fo = fades[k - 1][1] if k > 0 else 0
        if fi and (k == 0 or prev_fo):
            out_tr.append(
                {
                    "into": seg["id"],
                    "kind": "dip",
                    "duration": seconds((fi + prev_fo) / float(fps)),
                    "color": "#000000",
                }
            )
    if segments and fades[-1][1] and not any(t["into"] == "end" for t in out_tr):
        out_tr.append(
            {
                "into": "end",
                "kind": "dip",
                "duration": seconds(fades[-1][1] / float(fps)),
                "color": "#000000",
            }
        )
    return segments, out_tr


def _read_rendition(
    seq: ET.Element,
    files: _Files,
    table: SourceTable,
    segments: list[dict[str, Any]],
    sizes: dict[str, tuple[int, int]],
    n: int,
    used: set[str],
    notes: list[str],
    config: Config,
) -> dict[str, Any] | None:
    sc = seq.find("media/video/format/samplecharacteristics")
    fw, fh = _int(sc, "width", 0), _int(sc, "height", 0)
    tracks = seq.findall("media/video/track")
    name = _text(seq, "name") or f"sequence {n}"
    if fw <= 0 or fh <= 0 or not tracks:
        notes.append(f"sequence {name} has no size or no video track and was left out")
        return None
    fps = _rate(seq) or Fraction(30)
    items, _ = _track_items(tracks[0])
    items = [i for i in items if i.end > i.start]
    visual_segments = [s for s in segments if not s["id"].startswith("gap")]
    if len(items) != len(visual_segments):
        notes.append(
            f"sequence {name} has {len(items)} storyline items where the first has {len(visual_segments)}; it was left out"
        )
        return None
    w, h = even_size(fw, fh)
    crops: dict[str, Any] = {}
    scratch: dict[str, tuple[int, int]] = {}
    for item, seg in zip(items, visual_segments, strict=True):
        if seg["kind"] == "card":
            continue
        got = _visual(item, files, table, fps, fw, fh, scratch, [], config)
        if got is not None and "crop" in got:
            crops[seg["id"]] = got["crop"]
    rendition: dict[str, Any] = {"id": _rendition_id(seq, used, n), "width": w, "height": h}
    if crops:
        rendition["crops"] = crops
    return rendition


def _read_overlays(
    tracks: list[ET.Element],
    files: _Files,
    table: SourceTable,
    fps: Fraction,
    fw: int,
    fh: int,
    notes: list[str],
    config: Config,
) -> list[dict[str, Any]]:
    found: list[tuple[int, int, dict[str, Any]]] = []
    used: set[str] = set()
    for depth, track in enumerate(tracks):
        items, _ = _track_items(track)
        for item in items:
            frames = item.end - item.start
            if frames <= 0:
                continue
            name = _text(item.el, "name") or ""
            if item.kind == "generatoritem":
                notes.append(f"generator {name or 'item'} above the storyline was left out")
                continue
            file_el = files.of(item.el)
            url = _text(file_el, "pathurl") if file_el is not None else None
            if file_el is None or url is None:
                notes.append(
                    f"{name or 'a clip item'} above the storyline names no media file and was left out"
                )
                continue
            real = config.resolve_read(path_from_url(url), must_exist=False, kind="file")
            size = _file_size(file_el, config, real)
            rate = _rate(item.el) or _rate(file_el) or fps
            in_r, out_r = _int(item.el, "in", 0), _int(item.el, "out", 0)
            fi, fo, opacity = _fades(item.el, in_r, out_r)
            per = float(rate / fps) or 1.0
            ov: dict[str, Any] = {
                "from": seconds(item.start / float(fps)),
                "to": seconds(item.end / float(fps)),
            }
            if name and not name.startswith("#"):
                ov["id"] = unique_id(name, used, "o")
            if opacity < 1.0:
                ov["opacity"] = round(opacity, 4)
            if fi:
                ov["fade_in"] = seconds(fi / per / float(fps))
            if fo:
                ov["fade_out"] = seconds(fo / per / float(fps))
            motion = _params(item.el, "basic")
            crop_params = _params(item.el, "crop")
            suffix = Path(path_from_url(url)).suffix.lower()
            if size is not None and fw > 0 and fh > 0:
                sw, sh = size
                left = _num_at(crop_params, "left", in_r, 0.0) * sw / 100.0
                right = _num_at(crop_params, "right", in_r, 0.0) * sw / 100.0
                top = _num_at(crop_params, "top", in_r, 0.0) * sh / 100.0
                bottom = _num_at(crop_params, "bottom", in_r, 0.0) * sh / 100.0
                region = e.Rect(left, top, sw - left - right, sh - top - bottom)
                rect = _placed_rect(motion, in_r, region, sw, sh, fw, fh)
                ov.update(
                    {
                        "x": round(rect.x, 3),
                        "y": round(rect.y, 3),
                        "w": round(max(rect.w, 1.0), 3),
                        "h": round(max(rect.h, 1.0), 3),
                    }
                )
                if suffix not in IMAGE_SUFFIXES and (left or right or top or bottom):
                    ov["crop"] = list(e.snap_crop(region, sw, sh))
            if suffix in IMAGE_SUFFIXES:
                ov["kind"] = "image"
                ov["image"] = config.display_path(real)
            else:
                speed = _clip_speed(item.el, notes)
                ov["kind"] = "clip"
                ov["source"] = table.add(url, None)
                ov["in"] = seconds(in_r * speed / float(rate))
                if abs(speed - 1.0) > 1e-9:
                    ov["speed"] = round(speed, 9)
            found.append((depth, item.start, ov))
    found.sort(key=lambda x: (x[0], x[1]))
    return [ov for _, _, ov in found]


def _read_audio(
    tracks: list[ET.Element],
    files: _Files,
    table: SourceTable,
    fps: Fraction,
    notes: list[str],
    config: Config,
    total_s: float,
) -> dict[str, Any]:
    storyline = set(table.ids)
    placed: list[dict[str, Any]] = []
    for track in tracks:
        bus = track.get("cutscene.bus")
        if bus not in AUDIO_BUSES:
            bus = None
        items, _ = _track_items(track)
        for item in items:
            if item.end <= item.start or item.kind != "clipitem":
                continue
            file_el = files.of(item.el)
            url = _text(file_el, "pathurl") if file_el is not None else None
            if url is None:
                continue
            real = config.resolve_read(path_from_url(url), must_exist=False, kind="file")
            if real in storyline and bus in (None, "voice", "ambience"):
                continue
            rate = _rate(item.el) or _rate(file_el) or fps
            placed.append(
                {
                    "bus": bus,
                    "file": config.display_path(real),
                    "in": seconds(_int(item.el, "in", 0) / float(rate)),
                    "start": seconds(item.start / float(fps)),
                    "end": seconds(item.end / float(fps)),
                }
            )
    return assemble_audio(placed, notes, total_s=total_s, frame_s=1.0 / float(fps))

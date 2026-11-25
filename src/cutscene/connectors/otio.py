"""OpenTimelineIO (.otio): export for Resolve and Premiere, and import of any timeline OTIO reads.

Export layout:

- ``V1``: the storyline. A clip is an OTIO clip whose ``source_range`` starts
  at its first source frame (in the source's rate) and lasts its frames on
  the timeline (in the timeline's rate); a constant speed is a
  ``LinearTimeWarp``. A speed ramp becomes constant-speed pieces cut at its
  keyframes (``edl.speed_pieces``), each piece starting on the source frame
  the render shows there (``edl.frame_map``). A still is an image clip. A
  card is a ``SolidColor`` generator in its ground color. A dissolve is an
  ``SMPTE_Dissolve`` transition centered on its cut.
- ``V2`` and up: image overlays and cutaways, one track per overlay that
  overlaps an earlier one, so later overlays sit on higher tracks.
- ``A1 voice``, ``A2 ambience``, ``A3 music``, ``A4 sfx``: the audio buses
  (a clip's own sound uses the clip's file). A bus whose items overlap
  continues on tracks after ``A4`` named for the bus.
- Markers: one on the stack at each cut whose segment carries a ``reason``;
  one at each dip and spin; one over each text overlay; one on each clip for
  its crop and zoom and one for its look.

OTIO's core schema has no spatial transform, so crop, zoom and overlay
position go into each clip's ``metadata["cutscene"]`` and a marker, and are
listed as dropped. Each look is written beside the timeline as a ``.cube``
file. The captions go to an SRT sidecar. The round trip reads the file back
with opentimelineio and compares the track layout, every clip's source range
and the duration (within one frame).

cutscene serializes the timeline itself and writes every file by temporary
file and rename through the configuration's write roots, so a link at a
file's name is refused and never followed; readbacks go through the read
roots the same way.

Error codes: ``unavailable`` with feature ``otio`` when opentimelineio is not
installed, ``invalid_input`` for an option value or a file OTIO cannot read.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from cutscene.connectors._importing import (
    IMAGE_SUFFIXES,
    SourceTable,
    assemble_audio,
    build_edl,
    even_size,
    fit_duration,
    rate_from_float,
    seconds,
    unique_id,
)
from cutscene.connectors._plan import (
    AUDIO_BUSES,
    ExportPlan,
    FidelityBuilder,
    MediaFile,
    StoryPiece,
    build_plan,
    card_ground,
    exported_file,
    lut_file_name,
    lut_plan,
    media_url,
    read_cube_size,
    read_text,
    write_luts,
    write_text,
)
from cutscene.core import edl as e
from cutscene.errors import InvalidInput, NotFound, PathRefused, Unavailable, install_hint
from cutscene.schemas.export import ExportRequest, ExportResult, RoundTrip

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "INSTALL",
    "OPTIONS",
    "export",
    "planned_files",
    "read_otio",
    "to_otio",
    "unavailable_reason",
]

INSTALL = install_hint("otio")
"""The command that provides opentimelineio."""

OPTIONS: dict[str, str] = {
    "url_style": "path (default): media references are absolute paths; file_url: file:// URLs",
}
"""Options the otio target takes."""

_URL_STYLES = ("path", "file_url")


def unavailable_reason() -> str:
    """Why the otio target cannot run here, or an empty string when it can."""
    try:
        import opentimelineio  # noqa: F401
    except ImportError as exc:
        return f"opentimelineio is not installed ({exc}); run {INSTALL}"
    return ""


def _otio() -> Any:
    try:
        import opentimelineio
    except ImportError as exc:
        raise Unavailable(
            f"the otio target needs opentimelineio, which is not installed: {exc}",
            feature="otio",
            fix=INSTALL,
        ) from None
    return opentimelineio


def _url_style(options: Mapping[str, Any]) -> Literal["path", "file_url"]:
    style = options.get("url_style", "path")
    if style not in _URL_STYLES:
        raise InvalidInput(
            f"options.url_style is {style!r}; it takes path or file_url",
            fix='set options.url_style to "path" or "file_url"',
        )
    return "file_url" if style == "file_url" else "path"


def _jsonable(value: Any) -> Any:
    """A value OTIO metadata holds: dicts, lists, strings, numbers, booleans."""
    return json.loads(json.dumps(value))


def _plain(value: Any) -> Any:
    """OTIO metadata (AnyDictionary, AnyVector) as plain Python values."""
    if hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) or (
        hasattr(value, "__iter__") and not isinstance(value, (str, bytes))
    ):
        return [_plain(v) for v in value]
    return value


# ---------------------------------------------------------------- building the timeline


@dataclass
class _Built:
    timeline: Any
    expected: list[tuple[str, list[tuple[str, float, float, float, float]]]]
    bus_tracks: dict[str, list[str]] = field(default_factory=dict)
    overlay_tracks: list[str] = field(default_factory=list)
    placed_buses: set[str] = field(default_factory=set)


def _record(clip: Any) -> tuple[str, float, float, float, float]:
    sr = clip.source_range
    return (
        str(clip.name),
        float(sr.start_time.value),
        float(sr.start_time.rate),
        float(sr.duration.value),
        float(sr.duration.rate),
    )


def _crop_text(piece: StoryPiece, renditions: list[e.Rendition]) -> str:
    parts = []
    for r in renditions:
        crops = piece.crops.get(r.id, ())
        if not crops:
            continue
        static = piece.static_crop(r.id)
        if static is not None:
            parts.append(f"{r.id} {list(static)}")
        else:
            parts.append(f"{r.id} moves from {list(crops[0])} to {list(crops[-1])}")
    zoom = getattr(piece.segment, "zoom", 1.0)
    zoom_text = f", zoom {zoom:g} included" if zoom != 1.0 else ""
    return (
        "crop [x, y, w, h] in source pixels: "
        + "; ".join(parts)
        + zoom_text
        + ". Editors do not apply it."
    )


def _build(
    plan: ExportPlan,
    *,
    name: str,
    url_style: str,
    lut_names: Mapping[str, str],
    pack: PackBundle | None,
) -> _Built:
    otio = _otio()
    ot = otio.opentime
    schema = otio.schema
    edl = plan.edl
    rate = float(plan.fps)

    def rt(value: float, r: float = rate) -> Any:
        return ot.RationalTime(value, r)

    def rng(start: Any, duration: Any) -> Any:
        return ot.TimeRange(start, duration)

    def video_ref(mf: MediaFile) -> Any:
        ref = schema.ExternalReference(target_url=media_url(mf.path, url_style))
        ref.name = mf.name
        if mf.kind == "video" and mf.fps is not None:
            sr = float(mf.fps)
            ref.available_range = rng(rt(0, sr), rt(mf.frames or 0, sr))
        return ref

    def audio_ref(mf: MediaFile) -> Any:
        if mf.kind == "video":
            return video_ref(mf)
        ref = schema.ExternalReference(target_url=media_url(mf.path, url_style))
        ref.name = mf.name
        sr = float(mf.sample_rate or 48000)
        ref.available_range = rng(rt(0, sr), rt(round((mf.duration_s or 0.0) * sr), sr))
        return ref

    def marker(name_: str, start: Any, frames: float, color: str, comment: str) -> Any:
        m = schema.Marker(
            name=name_,
            marked_range=rng(start, ot.RationalTime(frames, start.rate)),
            color=getattr(schema.MarkerColor, color),
        )
        m.comment = comment
        return m

    tl = schema.Timeline(name=edl.title or name)
    tl.global_start_time = rt(0)
    tl.metadata["cutscene"] = _jsonable(
        {
            "schema": "edl/1",
            "edl_sha256": e.edl_sha256(edl),
            "pack": edl.pack,
            "timeline": edl.timeline.model_dump(mode="json", by_alias=True),
            "renditions": [r.model_dump(mode="json", by_alias=True) for r in edl.renditions],
            "looks": {
                lid: look.model_dump(mode="json", by_alias=True, exclude_none=True)
                for lid, look in edl.looks.items()
            },
            "captions": (
                {"style": edl.captions.style, "burn_in": edl.captions.burn_in}
                if edl.captions is not None
                else None
            ),
        }
    )
    stack_markers = tl.tracks.markers
    built = _Built(timeline=tl, expected=[])

    # V1
    v1 = schema.Track(name="V1", kind=schema.TrackKind.Video)
    v1_expected: list[tuple[str, float, float, float, float]] = []
    lay = plan.lay
    for piece in plan.pieces:
        seg = piece.segment
        if piece.index == 0:
            tr = plan.transition_into(seg.id)
            if tr is not None and tr.kind == "dissolve" and len(v1) > 0:
                v1.append(
                    schema.Transition(
                        name=f"dissolve into {seg.id}",
                        transition_type=schema.TransitionTypes.SMPTE_Dissolve,
                        in_offset=rt(tr.before),
                        out_offset=rt(tr.after),
                    )
                )
            if seg.reason:
                stack_markers.append(marker(seg.id, rt(piece.start), 0, "GREEN", seg.reason))
        md: dict[str, Any] = {
            "segment": seg.id,
            "kind": seg.kind,
            "piece": piece.index + 1,
            "pieces": piece.count,
            "frames": piece.frames,
            "segment_frames": lay.span(seg.id).frames,
        }
        if isinstance(seg, e.CardSegment):
            ground = card_ground(seg, edl, pack)
            ref = schema.GeneratorReference(
                name="card",
                generator_kind="SolidColor",
                parameters={"color": ground},
                available_range=rng(rt(0), rt(piece.frames)),
            )
            clip = schema.Clip(
                name=piece.name, media_reference=ref, source_range=rng(rt(0), rt(piece.frames))
            )
            md.update(
                {
                    k: v
                    for k, v in seg.model_dump(
                        mode="json", by_alias=True, exclude_none=True
                    ).items()
                    if k in ("text", "sub", "template", "ink", "ground", "duration")
                }
            )
            text = " / ".join(t for t in (seg.text, seg.sub) if t) or "plain card"
            clip.markers.append(marker("cutscene card", rt(0), 0, "CYAN", f"card {ground}: {text}"))
        else:
            mf = piece.media
            assert mf is not None
            if isinstance(seg, e.StillSegment):
                clip = schema.Clip(
                    name=piece.name,
                    media_reference=video_ref(mf),
                    source_range=rng(rt(0), rt(piece.frames)),
                )
                md.update({"source": seg.source, "duration": seg.duration})
            else:
                assert mf.fps is not None
                clip = schema.Clip(
                    name=piece.name,
                    media_reference=video_ref(mf),
                    source_range=rng(rt(piece.src_in_frame, float(mf.fps)), rt(piece.frames)),
                )
                if abs(piece.speed - 1.0) > 1e-12:
                    clip.effects.append(schema.LinearTimeWarp(time_scalar=piece.speed))
                md.update(
                    {
                        "source": seg.source,
                        "in_frame": piece.src_in_frame,
                        "in": seg.in_,
                        "out": seg.out,
                        "speed": seg.speed,
                        "duration": seg.duration,
                        "audio": e.clip_audio_bus(seg),
                    }
                )
            md.update(
                {
                    "ref": mf.ref,
                    "crop": seg.crop,
                    "zoom": seg.zoom,
                    "look": seg.look,
                    "crops": {
                        r.id: (
                            list(c) if (c := piece.static_crop(r.id)) is not None else "keyframed"
                        )
                        for r in plan.renditions
                    },
                }
            )
            clip.markers.append(
                marker(
                    "cutscene framing",
                    clip.source_range.start_time,
                    0,
                    "YELLOW",
                    _crop_text(piece, plan.renditions),
                )
            )
            if seg.look:
                look = edl.looks.get(seg.look)
                where = lut_names.get(seg.look)
                comment = f"look {seg.look}: {look.intent if look else ''}"
                comment += f" Apply {where}." if where else " No LUT file holds it."
                clip.markers.append(
                    marker("cutscene look", clip.source_range.start_time, 0, "PURPLE", comment)
                )
        clip.metadata["cutscene"] = _jsonable({k: v for k, v in md.items() if v is not None})
        v1.append(clip)
        v1_expected.append(_record(clip))
    tl.tracks.append(v1)
    built.expected.append(("V1", v1_expected))

    for tr in plan.transitions:
        if tr.kind in ("dip", "spin"):
            what = f"dip to {tr.color}" if tr.kind == "dip" else f"spin of {tr.degrees:g} degrees"
            stack_markers.append(
                marker(
                    f"{tr.kind} into {tr.into}",
                    rt(tr.cut - tr.before),
                    tr.before + tr.after,
                    "RED",
                    f"{what} over {tr.before + tr.after} frames, centered on frame {tr.cut}",
                )
            )

    # overlays
    visual = [o for o in plan.overlays if not isinstance(o.overlay, e.TextOverlay)]
    lanes = sorted({o.lane for o in visual})
    for o in plan.overlays:
        if isinstance(o.overlay, e.TextOverlay):
            stack_markers.append(
                marker(o.label, rt(o.start), o.end - o.start, "CYAN", f"text: {o.overlay.text}")
            )
    for k, lane in enumerate(lanes):
        track_name = f"V{k + 2}"
        track = schema.Track(name=track_name, kind=schema.TrackKind.Video)
        records: list[tuple[str, float, float, float, float]] = []
        cursor = 0
        for o in sorted((x for x in visual if x.lane == lane), key=lambda x: x.start):
            if o.start > cursor:
                track.append(schema.Gap(source_range=rng(rt(0), rt(o.start - cursor))))
            ov = o.overlay
            mf = o.media
            assert mf is not None
            length = o.end - o.start
            omd: dict[str, Any] = {
                "overlay": o.label,
                "kind": ov.kind,
                "ref": mf.ref,
                "x": ov.x,
                "y": ov.y,
                "w": ov.w,
                "h": ov.h,
                "opacity": ov.opacity,
                "fade_in": ov.fade_in,
                "fade_out": ov.fade_out,
            }
            if isinstance(ov, e.ClipOverlay):
                assert mf.fps is not None
                clip = schema.Clip(
                    name=o.label,
                    media_reference=video_ref(mf),
                    source_range=rng(rt(o.src_in_frame, float(mf.fps)), rt(length)),
                )
                if abs(ov.speed - 1.0) > 1e-12:
                    clip.effects.append(schema.LinearTimeWarp(time_scalar=ov.speed))
                omd.update(
                    {
                        "source": ov.source,
                        "crop": list(ov.crop) if ov.crop else None,
                        "look": ov.look,
                        "audio": ov.audio,
                        "gain_db": ov.gain_db,
                    }
                )
            else:
                clip = schema.Clip(
                    name=o.label,
                    media_reference=video_ref(mf),
                    source_range=rng(rt(0), rt(length)),
                )
            clip.metadata["cutscene"] = _jsonable({k2: v for k2, v in omd.items() if v is not None})
            box = f"x {ov.x:g}, y {ov.y:g}" + (f", w {ov.w:g}" if ov.w else "")
            box += f", h {ov.h:g}" if ov.h else ""
            clip.markers.append(
                marker(
                    "cutscene placement",
                    clip.source_range.start_time,
                    0,
                    "YELLOW",
                    f"{box} in master pixels, opacity {ov.opacity:g}, fades {ov.fade_in:g} s and {ov.fade_out:g} s. Editors do not apply it.",
                )
            )
            track.append(clip)
            records.append(_record(clip))
            cursor = o.end
        tl.tracks.append(track)
        built.expected.append((track_name, records))
        built.overlay_tracks.append(track_name)

    # audio
    if plan.audio or any(p[0] == "audio" for p in _audio_parts(edl)):
        lanes_by_bus: dict[str, list[int]] = {}
        for item in plan.audio:
            lanes_by_bus.setdefault(item.bus, [])
            if item.lane not in lanes_by_bus[item.bus]:
                lanes_by_bus[item.bus].append(item.lane)
        order: list[tuple[str, int, str]] = [
            (bus, 0, f"A{n + 1} {bus}") for n, bus in enumerate(AUDIO_BUSES)
        ]
        extra = 5
        for bus in AUDIO_BUSES:
            for lane in sorted(lanes_by_bus.get(bus, [])):
                if lane > 0:
                    order.append((bus, lane, f"A{extra} {bus}"))
                    extra += 1
        for bus, lane, track_name in order:
            track = schema.Track(name=track_name, kind=schema.TrackKind.Audio)
            records = []
            cursor = 0
            for item in sorted(
                (a for a in plan.audio if a.bus == bus and a.lane == lane), key=lambda a: a.start
            ):
                if item.start > cursor:
                    track.append(schema.Gap(source_range=rng(rt(0), rt(item.start - cursor))))
                mf = item.media
                if item.src_in_frame is not None and mf.fps is not None:
                    start = rt(item.src_in_frame, float(mf.fps))
                elif mf.kind == "video" and mf.fps is not None:
                    start = rt(round(item.src_in_s * float(mf.fps)), float(mf.fps))
                else:
                    sr = float(mf.sample_rate or 48000)
                    start = rt(round(item.src_in_s * sr), sr)
                clip = schema.Clip(
                    name=item.label,
                    media_reference=audio_ref(mf),
                    source_range=rng(start, rt(item.end - item.start)),
                )
                if abs(item.speed - 1.0) > 1e-12:
                    clip.effects.append(schema.LinearTimeWarp(time_scalar=item.speed))
                clip.metadata["cutscene"] = _jsonable(
                    {"bus": bus, "lane": lane, "ref": mf.ref, "in": item.src_in_s}
                )
                track.append(clip)
                records.append(_record(clip))
                cursor = item.end
                built.placed_buses.add(bus)
            tl.tracks.append(track)
            built.expected.append((track_name, records))
            built.bus_tracks.setdefault(bus, []).append(track_name)
    return built


def _audio_parts(edl: e.Edl) -> list[tuple[str, str]]:
    from cutscene.connectors._plan import fidelity_parts

    return [p for p in fidelity_parts(edl) if p[0] == "audio"]


def to_otio(
    edl: e.Edl,
    media: Mapping[str, MediaInfo],
    *,
    config: Config,
    pack: PackBundle | None,
    url_style: Literal["path", "file_url"] = "path",
) -> Any:
    """The edit as an ``opentimelineio.schema.Timeline``, laid out as the module docstring describes.

    ``media`` holds the probe facts of every source by id. Raises
    ``Unavailable`` (feature ``otio``) when opentimelineio is not installed.
    """
    request = ExportRequest(
        edl=edl, target="otio", out_dir=config.base_dir, config=config, media=media, pack=pack
    )
    plan = build_plan(request)
    names = {lid: lut_file_name("edit", lid) for lid, mode in lut_plan(edl).items() if mode}
    return _build(plan, name="edit", url_style=url_style, lut_names=names, pack=pack).timeline


# ---------------------------------------------------------------- export


def planned_files(request: ExportRequest) -> list[Path]:
    """``<name>.otio``, the SRT sidecar when the edit has captions, and one ``.cube`` per look that has a color part."""
    out = [request.out_dir / f"{request.name}.otio"]
    if request.edl.captions is not None and request.edl.captions.cues:
        out.append(request.out_dir / f"{request.name}.srt")
    for lid, mode in lut_plan(request.edl).items():
        if mode:
            out.append(request.out_dir / lut_file_name(request.name, lid))
    return out


def export(request: ExportRequest) -> ExportResult:
    """Write the edit as OTIO with its sidecars, read it back with opentimelineio and compare."""
    from cutscene.connectors.srt import compare_cues, cues_to_srt, parse_srt

    otio = _otio()
    style = _url_style(request.options)
    plan = build_plan(request)
    edl, config, name = request.edl, request.config, request.name
    overwrite = request.overwrite
    luts = write_luts(
        edl,
        config=config,
        pack=request.pack,
        out_dir=request.out_dir,
        name=name,
        overwrite=overwrite,
    )
    lut_names = {lid: o.path.name for lid, o in luts.items() if o.path is not None}
    built = _build(plan, name=name, url_style=style, lut_names=lut_names, pack=request.pack)
    path = request.out_dir / f"{name}.otio"
    # Serialized here and written by cutscene, so the write never follows a link at the name.
    document = otio.adapters.write_to_string(built.timeline, adapter_name="otio_json")
    write_text(path, document, config, overwrite=overwrite)
    files = [exported_file(path, "timeline", config)]

    checks: list[str] = []
    problems: list[str] = []
    srt_path = request.out_dir / f"{name}.srt"
    if plan.cues:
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
    if lut_names:
        checks.append("LUT files")

    ok, detail, compared = _readback(otio, path, built, plan, config)
    round_trip = RoundTrip(
        ok=ok and not problems,
        detail=detail + (f" Also: {'; '.join(problems)}." if problems else ""),
        checked=compared + checks,
    )
    fidelity = _fidelity(plan, built, luts, name)
    notes = list(plan.cue_notes)
    if plan.beat_note:
        notes.append(plan.beat_note)
    hdr = plan.hdr_sources()
    if hdr:
        notes.append(
            f"{len(hdr)} source(s) are HDR ({', '.join(hdr[:4])}); an editor applies its own color management, so its picture will not match the render until that is set."
        )
    return ExportResult(
        target="otio",
        files=files,
        fidelity=fidelity,
        round_trip=round_trip,
        app_versions={"opentimelineio": str(otio.__version__)},
        notes=notes,
    )


def _readback(
    otio: Any, path: Path, built: _Built, plan: ExportPlan, config: Config
) -> tuple[bool, str, list[str]]:
    read = otio.adapters.read_from_string(read_text(path, config), adapter_name="otio_json")
    tracks = list(read.tracks)
    names = [str(t.name) for t in tracks]
    want = [n for n, _ in built.expected]
    matched = 0
    total = 0
    differences: list[str] = []
    if names != want:
        differences.append(f"tracks {names} where {want} were written")
    for track, (tname, records) in zip(tracks, built.expected, strict=False):
        got = [_record(item) for item in track if isinstance(item, otio.schema.Clip)]
        total += len(records)
        for a, b in zip(records, got, strict=False):
            if a == b:
                matched += 1
            elif len(differences) < 3:
                differences.append(f"{tname} {a[0]}: {b[1:]} where {a[1:]} was written")
        if len(got) != len(records):
            differences.append(f"{tname} holds {len(got)} clips where {len(records)} were written")
    rate = float(plan.fps)
    v1 = tracks[0] if tracks else None
    frames = round(v1.duration().rescaled_to(rate).value) if v1 is not None else 0
    drift = abs(frames - plan.total)
    if drift > 1:
        differences.append(f"V1 lasts {frames} frames where the edit lasts {plan.total}")
    ok = not differences and matched == total
    detail = (
        f"Read back {frames} of {plan.total} frames and {matched} of {total} source ranges "
        f"on {len(tracks)} tracks."
    )
    if differences:
        detail += f" Differences: {'; '.join(differences[:3])}."
    return ok, detail, ["duration", "track layout", "clip order", "source ranges"]


def _fidelity(plan: ExportPlan, built: _Built, luts: Mapping[str, Any], name: str) -> Any:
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
    fb.put("segment", clips, "kept", "clips with their source ranges on V1")
    fb.put("segment", stills, "kept", "image clips on V1 for their time on screen")
    fb.put("segment", cards, "approximated", "solid color generators; text in a marker")
    fb.put("segment", empty, "dropped", "it snaps to zero frames")
    for sid in fb.pending("speed"):
        count = len(plan.pieces_of(sid))
        if count <= 1:
            fb.put("speed", [sid], "kept", "constant speed as LinearTimeWarp")
        else:
            fb.put(
                "speed",
                [sid],
                "approximated",
                f"{count} constant-speed pieces cut at its keyframes",
            )
    fb.put(
        "crop",
        fb.pending("crop"),
        "dropped",
        "in clip metadata only; OTIO has no spatial transform",
    )
    fb.put(
        "zoom",
        fb.pending("zoom"),
        "dropped",
        "in clip metadata only; OTIO has no spatial transform",
    )
    for lid in fb.pending("look"):
        outcome = luts.get(lid)
        fb.put("look", [lid], "dropped", outcome.how if outcome is not None else "not written")
    for tr in plan.transitions:
        if ("transition", tr.into) not in fb.pending_parts():
            continue
        if tr.kind == "dissolve":
            fb.put("transition", [tr.into], "kept", "SMPTE dissolves centered on the cut")
        else:
            fb.put(
                "transition", [tr.into], "dropped", f"a marker at the cut; OTIO has no {tr.kind}"
            )
    fb.put("transition", fb.pending("transition"), "dropped", "it covers no frame")
    for o in plan.overlays:
        if isinstance(o.overlay, (e.ImageOverlay, e.ClipOverlay)):
            fb.put(
                "overlay",
                [o.label],
                "approximated",
                "clips above V1; placement, crop and fades in metadata only",
            )
        else:
            fb.put("overlay", [o.label], "dropped", "a marker; OTIO has no text")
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
        "not in OTIO or SRT",
    )
    for bus in fb.pending("audio"):
        if bus == "mix":
            continue
        where = ", ".join(built.bus_tracks.get(bus, []))
        if bus in plan.audio_problems:
            fb.put(
                "audio",
                [bus],
                "approximated",
                f"on {where} where it could be placed; {plan.audio_problems[bus]}",
            )
        elif bus in built.placed_buses:
            fb.put("audio", [bus], "kept", f"clips on {where}")
        else:
            fb.put("audio", [bus], "dropped", "no sound to place: its files have no audio stream")
    fb.put(
        "audio",
        fb.pending("audio"),
        "dropped",
        "gain, ducking, fades, voice chain, loudness target; in the render's stems",
    )
    fb.put(
        "rendition",
        fb.pending("rendition"),
        "dropped",
        "one timeline; their crops in clip metadata only",
    )
    return fb.build()


# ---------------------------------------------------------------- import


def _timeline_of(otio: Any, obj: Any) -> Any:
    if isinstance(obj, otio.schema.Timeline):
        return obj
    for child in obj.find_children(descended_from_type=otio.schema.Timeline):
        return child
    if isinstance(obj, otio.schema.SerializableCollection):
        for child in obj:
            if isinstance(child, otio.schema.Timeline):
                return child
    return None


def _frames(time: Any, rate: float) -> int:
    return round(float(time.rescaled_to(rate).value))


def _speed(otio: Any, item: Any, notes: list[str]) -> float:
    speed = 1.0
    for effect in item.effects:
        if isinstance(effect, otio.schema.LinearTimeWarp):
            scalar = float(effect.time_scalar)
            if scalar < 0:
                notes.append(f"{item.name} plays in reverse; it was imported forward")
                scalar = -scalar
            if scalar == 0:
                notes.append(f"{item.name} is a freeze frame; it was imported at speed 1")
                scalar = 1.0
            speed *= scalar
    return min(max(speed, 0.05), 20.0)


def _first_size(config: Config, table: SourceTable) -> tuple[int, int] | None:
    from cutscene.core.probe import probe_file

    for real in table.ids:
        try:
            # probe_file reads through the roots; a missing or refused file gives no size.
            info = probe_file(real, config=config)
        except Exception:  # noqa: BLE001 - a file that does not probe gives no size
            continue
        if info.video is not None:
            return even_size(info.video.width, info.video.height)
    return None


def _read_timeline_file(otio: Any, real: Path, config: Config) -> Any:
    """What opentimelineio reads from ``real``, a file ``config.resolve_read`` returned.

    An adapter that reads from a string (``.otio`` and most others) gets the
    file's text, read by cutscene through the read roots without following a
    link. An adapter that needs the file by name (a zipped ``.otioz`` bundle)
    gets ``/dev/fd/N`` for a descriptor cutscene opened the same way
    (``Config.open_arg``), so a link swapped in since the check is refused,
    never followed.
    """
    adapter = otio.adapters.from_filepath(str(real))
    if adapter.has_feature("read_from_string"):
        return otio.adapters.read_from_string(read_text(real, config), adapter_name=adapter.name)
    with config.open_arg(real) as arg:
        return otio.adapters.read_from_file(os.fspath(arg), adapter_name=adapter.name)


def _sidecar_cues(sidecar: Path, config: Config, notes: list[str]) -> list[e.Cue]:
    """The cues of the SRT beside an imported timeline; none when there is no such file.

    The sidecar is read through the read roots. A sidecar that is a link out
    of them, or that cannot be read, is left out and named in the notes; its
    text never reaches the edit.
    """
    from cutscene.connectors.srt import parse_srt

    if not os.path.lexists(sidecar):
        return []
    try:
        text = read_text(sidecar, config)
    except NotFound:
        return []
    except PathRefused:
        notes.append(f"{sidecar.name} was not read: it is a link or lies outside the allowed roots")
        return []
    try:
        return parse_srt(text)
    except InvalidInput as exc:
        notes.append(f"{sidecar.name} was not read: {exc.message[:120]}")
        return []


def read_otio(path: Path, *, config: Config) -> e.Edl:
    """Import a timeline file that opentimelineio reads (``.otio`` and any installed adapter) as edl/1.

    The first video track becomes the storyline: clips become clips (source
    range and constant speed), image clips become stills, gaps and
    generators become cards and SMPTE dissolves become dissolves. Upper video
    tracks become cutaways and image overlays. Audio tracks named for a bus
    (voice, ambience, music, sfx) fill that bus; on other tracks an audio-only
    file becomes the music (the longest), a sound effect (under 5 s) or an
    ambience bed, and a storyline clip's own sound is left to the clip. A file
    cutscene wrote also restores segment ids, crops, zoom, looks, renditions,
    speed ramps (when every piece is present and untrimmed) and the caption
    cues from its SRT sidecar.

    Raises ``PathRefused`` for media outside the allowed roots,
    ``InvalidInput`` when the file holds no timeline or the result is not
    valid edl/1, and ``Unavailable`` (feature ``otio``) without opentimelineio.
    The file and its sidecar are read through the read roots; a sidecar that
    is a link out of them is left out and named in the notes.
    """
    otio = _otio()
    real = config.resolve_read(path, kind="file")
    shown = config.display_path(real)
    try:
        obj = _read_timeline_file(otio, real, config)
    except (NotFound, PathRefused):
        raise
    except Exception as exc:  # noqa: BLE001 - adapters raise many kinds of errors
        raise InvalidInput(
            f"opentimelineio cannot read {shown}: {exc}",
            fix="pass an .otio file, or a file an installed OTIO adapter reads",
        ) from None
    timeline = _timeline_of(otio, obj)
    if timeline is None:
        raise InvalidInput(f"{shown} holds no timeline", fix="export a timeline, not a bin")
    md = _plain(timeline.metadata.get("cutscene", {})) or {}
    tracks = list(timeline.tracks)
    video = [t for t in tracks if t.kind == otio.schema.TrackKind.Video]
    audio = [t for t in tracks if t.kind == otio.schema.TrackKind.Audio]
    if not video:
        raise InvalidInput(
            f"{shown} has no video track", fix="export a timeline with a video track"
        )
    tmd = md.get("timeline") or {}
    if tmd.get("fps"):
        fps = e.parse_fps(str(tmd["fps"]))
    else:
        rate_guess = None
        for item in video[0]:
            if hasattr(item, "source_range") and item.source_range is not None:
                rate_guess = float(item.source_range.duration.rate)
                break
        fps = rate_from_float(rate_guess or float(timeline.global_start_time.rate or 30.0))
    rate = float(fps)
    notes: list[str] = []
    table = SourceTable(config)
    used: set[str] = set()
    raw: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    pending: float | None = None

    def add_segment(seg: dict[str, Any], seg_md: dict[str, Any]) -> None:
        nonlocal pending
        raw.append({"seg": seg, "md": seg_md})
        if pending is not None:
            transitions.append(
                {"into_index": len(raw) - 1, "kind": "dissolve", "duration": pending}
            )
            pending = None

    for item in video[0]:
        if isinstance(item, otio.schema.Transition):
            frames = _frames(item.in_offset, rate) + _frames(item.out_offset, rate)
            if item.transition_type == otio.schema.TransitionTypes.SMPTE_Dissolve and frames > 0:
                pending = seconds(frames / rate)
            else:
                notes.append(
                    f"transition {item.name or item.transition_type} is not a dissolve and was left out"
                )
            continue
        frames = _frames(item.duration(), rate)
        if frames <= 0:
            continue
        if isinstance(item, otio.schema.Gap):
            add_segment({"kind": "card", "duration": seconds(frames / rate)}, {"frames": frames})
            continue
        if not isinstance(item, otio.schema.Clip):
            notes.append(
                f"{item.name or 'a nested item'} on V1 is not a clip; it became a plain card"
            )
            add_segment({"kind": "card", "duration": seconds(frames / rate)}, {"frames": frames})
            continue
        cmd = _plain(item.metadata.get("cutscene", {})) or {}
        ref = item.media_reference
        if isinstance(ref, otio.schema.GeneratorReference):
            card: dict[str, Any] = {"kind": "card", "duration": seconds(frames / rate)}
            color = _plain(ref.parameters).get("color") if ref.parameters else None
            if isinstance(color, str) and len(color) == 7 and color.startswith("#"):
                card["ground"] = color
            for key in ("text", "sub", "template", "ink"):
                if key in cmd:
                    card[key] = cmd[key]
            add_segment(card, {**cmd, "frames": frames})
            continue
        if not isinstance(ref, otio.schema.ExternalReference) or not ref.target_url:
            notes.append(f"{item.name} has no media file; it became a plain card")
            add_segment({"kind": "card", "duration": seconds(frames / rate)}, {"frames": frames})
            continue
        sid = table.add(str(ref.target_url), cmd.get("source"), _restored_ref(cmd, md))
        suffix = Path(str(ref.target_url)).suffix.lower()
        geometry = {k: cmd[k] for k in ("crop", "zoom", "look") if cmd.get(k) is not None}
        if suffix in IMAGE_SUFFIXES or cmd.get("kind") == "still":
            add_segment(
                {"kind": "still", "source": sid, "duration": seconds(frames / rate), **geometry},
                {**cmd, "frames": frames},
            )
            continue
        speed = _speed(otio, item, notes)
        start = item.source_range.start_time
        in_s = seconds(float(start.to_seconds()))
        out_s = seconds(in_s + frames / rate * speed)
        clip: dict[str, Any] = {"kind": "clip", "source": sid, "in": in_s, "out": out_s, **geometry}
        if abs(speed - 1.0) > 1e-9:
            clip["speed"] = round(speed, 9)
        duration = fit_duration(in_s, out_s, speed, frames, fps)
        if duration is not None:
            clip["duration"] = duration
        if cmd.get("audio") in ("voice", "ambience", "none"):
            clip["audio"] = cmd["audio"]
        add_segment(clip, {**cmd, "frames": frames, "read_in_frame": round(float(start.value))})

    segments = _merge_pieces(raw, used, notes)
    id_of_raw = {id(r["seg"]): r["seg"]["id"] for r in raw if "id" in r["seg"]}
    out_transitions = []
    for tr in transitions:
        target = raw[tr["into_index"]]["seg"]
        into = target.get("id") or id_of_raw.get(id(target))
        if into and into != segments[0]["id"]:
            out_transitions.append({"into": into, "kind": "dissolve", "duration": tr["duration"]})

    overlays = _read_overlays(otio, video[1:], table, rate, md, notes)
    audio_doc = _read_audio(
        otio, audio, table, rate, notes, total_s=sum(_seg_seconds(s, fps) for s in segments)
    )

    size = (
        (int(tmd["width"]), int(tmd["height"])) if tmd.get("width") else _first_size(config, table)
    )
    if size is None:
        size = (1920, 1080)
        notes.append(
            "the canvas size is not in the file and no source could be probed; it was set to 1920 x 1080"
        )
    data: dict[str, Any] = {
        "schema": "edl/1",
        "title": str(timeline.name)[:200] if timeline.name else None,
        "timeline": {
            "fps": e.format_fps(fps),
            "width": size[0],
            "height": size[1],
            "background": tmd.get("background", "#000000"),
        },
        "sources": table.sources,
        "video": segments,
    }
    if md.get("pack"):
        data["pack"] = md["pack"]
    if md.get("renditions"):
        data["renditions"] = md["renditions"]
    if md.get("looks"):
        looked = {s.get("look") for s in segments} | {o.get("look") for o in overlays}
        data["looks"] = {k: v for k, v in md["looks"].items() if k in looked}
    if out_transitions:
        data["transitions"] = out_transitions
    if overlays:
        data["overlays"] = overlays
    if audio_doc:
        data["audio"] = audio_doc
    sidecar = real.with_suffix(".srt")
    cues = _sidecar_cues(sidecar, config, notes)
    if cues:
        cap: dict[str, Any] = {
            "cues": [c.model_dump(mode="json", by_alias=True, exclude_defaults=True) for c in cues]
        }
        cmd_caps = md.get("captions") or {}
        if cmd_caps.get("style"):
            cap["style"] = cmd_caps["style"]
        if cmd_caps.get("burn_in") is False:
            cap["burn_in"] = False
        data["captions"] = cap
        notes.append(f"captions read from {sidecar.name}")
    return build_edl(
        {k: v for k, v in data.items() if v is not None}, notes, f"{shown} (OpenTimelineIO)"
    )


def _restored_ref(cmd: Mapping[str, Any], md: Mapping[str, Any]) -> str | None:
    ref = cmd.get("ref")
    if isinstance(ref, str) and ref.startswith("pack:") and md.get("pack"):
        return ref
    return None


def _seg_seconds(seg: Mapping[str, Any], fps: Any) -> float:
    if seg.get("duration") is not None:
        return float(seg["duration"])
    speed = seg.get("speed", 1.0)
    if isinstance(speed, list):
        return e.natural_duration(float(seg["out"]) - float(seg["in"]), speed)
    return (float(seg["out"]) - float(seg["in"])) / float(speed)


def _merge_pieces(
    raw: list[dict[str, Any]], used: set[str], notes: list[str]
) -> list[dict[str, Any]]:
    """Give each segment an id, and put a ramp written as pieces back together when all its pieces are there untouched."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(raw):
        md = raw[i]["md"]
        count = int(md.get("pieces", 1) or 1)
        run = raw[i : i + count]
        whole = (
            md.get("piece") == 1
            and len(run) == count
            and all(r["md"].get("segment") == md.get("segment") for r in run)
            and [r["md"].get("piece") for r in run] == list(range(1, count + 1))
            and sum(int(r["md"].get("frames", 0)) for r in run) == md.get("segment_frames")
            and "in" in md
            and md.get("read_in_frame") == md.get("in_frame")
        )
        if whole:
            seg = dict(run[0]["seg"])
            seg["in"], seg["out"] = md["in"], md["out"]
            seg["speed"] = md.get("speed", 1.0)
            seg.pop("duration", None)
            if md.get("duration") is not None:
                seg["duration"] = md["duration"]
            seg["id"] = unique_id(str(md["segment"]), used, "v")
            for r in run:
                r["seg"]["id"] = seg["id"]
            out.append(seg)
            i += count
            continue
        seg = raw[i]["seg"]
        wanted = md.get("segment")
        if wanted and count > 1:
            wanted = f"{wanted}_{md.get('piece', 1)}"
        seg["id"] = unique_id(str(wanted) if wanted else f"v{len(out) + 1}", used, "v")
        out.append(seg)
        i += 1
    return out


def _read_overlays(
    otio: Any,
    tracks: list[Any],
    table: SourceTable,
    rate: float,
    md: Mapping[str, Any],
    notes: list[str],
) -> list[dict[str, Any]]:
    found: list[tuple[int, int, dict[str, Any]]] = []
    used: set[str] = set()
    for depth, track in enumerate(tracks):
        pos = 0
        for item in track:
            if isinstance(item, otio.schema.Transition):
                continue
            frames = _frames(item.duration(), rate)
            start = pos
            pos += frames
            if not isinstance(item, otio.schema.Clip) or frames <= 0:
                continue
            ref = item.media_reference
            if not isinstance(ref, otio.schema.ExternalReference) or not ref.target_url:
                notes.append(f"{item.name} on {track.name} has no media file and was left out")
                continue
            cmd = _plain(item.metadata.get("cutscene", {})) or {}
            ov: dict[str, Any] = {
                "from": seconds(start / rate),
                "to": seconds((start + frames) / rate),
            }
            label = cmd.get("overlay") or item.name
            if label and not str(label).startswith("#"):
                ov["id"] = unique_id(str(label), used, "o")
            for key in ("x", "y", "w", "h", "opacity", "fade_in", "fade_out"):
                if cmd.get(key) is not None:
                    ov[key] = cmd[key]
            suffix = Path(str(ref.target_url)).suffix.lower()
            if suffix in IMAGE_SUFFIXES:
                restored = _restored_ref(cmd, md)
                ov["kind"] = "image"
                ov["image"] = restored or table.config.display_path(
                    table.config.resolve_read(
                        _url_path(str(ref.target_url)), must_exist=False, kind="file"
                    )
                )
            else:
                ov["kind"] = "clip"
                ov["source"] = table.add(str(ref.target_url), cmd.get("source"))
                ov["in"] = seconds(float(item.source_range.start_time.to_seconds()))
                speed = _speed(otio, item, notes)
                if abs(speed - 1.0) > 1e-9:
                    ov["speed"] = round(speed, 9)
                for key in ("crop", "look", "audio", "gain_db"):
                    if cmd.get(key) is not None:
                        ov[key] = cmd[key]
            found.append((depth, start, ov))
    found.sort(key=lambda x: (x[0], x[1]))
    return [ov for _, _, ov in found]


def _url_path(url: str) -> str:
    from cutscene.connectors._importing import path_from_url

    return path_from_url(url)


def _read_audio(
    otio: Any,
    tracks: list[Any],
    table: SourceTable,
    rate: float,
    notes: list[str],
    *,
    total_s: float,
) -> dict[str, Any]:
    config = table.config
    storyline = set(table.ids)
    placed: list[dict[str, Any]] = []
    for track in tracks:
        lower = str(track.name or "").lower()
        bus = next((b for b in AUDIO_BUSES if b in lower), None)
        pos = 0
        for item in track:
            if isinstance(item, otio.schema.Transition):
                continue
            frames = _frames(item.duration(), rate)
            start = pos
            pos += frames
            if not isinstance(item, otio.schema.Clip) or frames <= 0:
                continue
            ref = item.media_reference
            if not isinstance(ref, otio.schema.ExternalReference) or not ref.target_url:
                continue
            real = config.resolve_read(
                _url_path(str(ref.target_url)), must_exist=False, kind="file"
            )
            if real in storyline and bus in (None, "voice", "ambience"):
                continue
            cmd = _plain(item.metadata.get("cutscene", {})) or {}
            placed.append(
                {
                    "bus": cmd.get("bus") or bus,
                    "file": cmd.get("ref")
                    if str(cmd.get("ref", "")).startswith("pack:")
                    else config.display_path(real),
                    "in": seconds(float(item.source_range.start_time.to_seconds())),
                    "start": seconds(start / rate),
                    "end": seconds((start + frames) / rate),
                }
            )
    return assemble_audio(placed, notes, total_s=total_s, frame_s=1.0 / rate)

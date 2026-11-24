"""CapCut: a handoff that any CapCut version opens, and an experimental draft writer.

Two modes, chosen with ``options["mode"]``:

``handoff`` (the default)
    Writes ``<out_dir>/capcut/``: each storyline segment rendered as
    ``NN_<segment id>.mp4`` by ``cutscene.core.render.render_segment_files``
    (crop, zoom, look and speed are baked into the pixels), the captions as
    ``captions.srt`` through ``cutscene.connectors.srt.cues_to_srt``,
    ``cutlist.json`` (every file in order with its duration, plus the music,
    sound effects, transitions and overlays the user places by hand) and
    ``README.txt`` (the same steps in sentences). The readback probes every
    segment file and compares its frame count and duration with the plan
    within one frame, and parses the SRT back.

``draft`` (needs ``options["experimental"] = true`` and ``options["template"]``)
    Clones a draft folder the user saved in their own CapCut into
    ``<out_dir>/<name>_capcut/`` and rewrites its timeline: clips with their
    source ranges in order, constant speed, text (captions, text overlays and
    card text) and audio (music, beds, sound effects, a voice file), with
    every time converted from seconds to microseconds. Before anything is
    written it refuses while CapCut runs (``pgrep -x CapCut``) or a
    ``.locked`` file exists, refuses unless the template's folder layout and
    CapCut version match a row of :data:`VERIFIED_VERSIONS`, refuses a
    template with no video clip, and refuses existing output without
    ``overwrite``. Only then does it zip the template to
    ``<out_dir>/<name>_capcut_template.zip``, copy it, write the new timeline
    into every timeline file of the layout, and read the result back with
    :func:`read_draft`. :data:`VERIFIED_VERSIONS` ships with 0 rows, so draft
    mode refuses every template until a manual import is recorded.

The draft writer is clean-room code written from the field names a draft
file shows (``materials``, ``tracks``, ``segments``, ``target_timerange``,
``source_timerange``, ``speed``, ``volume``, ``extra_material_refs``). It
copies no code from another CapCut project. Every new segment and material
is a copy of one the template already holds, so keys this module does not
know keep the values the user's CapCut wrote; a kind of item the template
lacks (no text, no audio) is listed as dropped.

:func:`read_draft` reads ``draft_content.json``, or ``draft_info.json`` where a
version writes that instead, into an ``Edl`` (clips, ranges, order, constant
speed, and the plain text of text segments as captions). The pack importer
(M10) uses it.

Error codes this module raises: ``capcut_experimental`` (draft mode without
the experimental flag), ``capcut_busy`` (CapCut runs or a ``.locked`` file
exists), ``capcut_version_unverified`` (layout or version not in the table,
or a timeline file that is not plain JSON), ``capcut_template_empty`` (the
template holds no video clip to copy), ``capcut_draft_unreadable`` (a draft
that is not JSON or names materials it does not hold), ``exists`` (output
present without ``overwrite``) and ``invalid_input`` (a wrong option).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import uuid
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pydantic import ValidationError

from cutscene import safefs
from cutscene.connectors._plan import (
    AudioItem,
    ExportPlan,
    FidelityBuilder,
    StoryPiece,
    build_plan,
    exported_file,
    snapped_cues,
)
from cutscene.core import edl as e
from cutscene.core.edl import Edl
from cutscene.errors import CutsceneError, InvalidInput, NotFound, Refused
from cutscene.safefs import WriteLog
from cutscene.schemas.export import ExportedFile, ExportRequest, ExportResult, Fidelity, RoundTrip
from cutscene.schemas.issues import issues_from_error

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "LAYOUT_FILES",
    "OPTION_KEYS",
    "PHOTO_DURATION_US",
    "READ_ORDER",
    "TIMELINE_FILES",
    "US_PER_SECOND",
    "VERIFIED_VERSIONS",
    "VerifiedCapcut",
    "draft_identity",
    "export",
    "planned_files",
    "read_draft",
]

US_PER_SECOND = 1_000_000
"""CapCut stores every time and duration as whole microseconds."""

PHOTO_DURATION_US = 10_800_000_000
"""The material duration a draft gives a photo (3 hours), so a still can be held for any length."""

TIMELINE_FILES: tuple[str, ...] = (
    "draft_content.json",
    "draft_info.json",
    "template-2.tmp",
    "template.tmp",
)
"""Files that hold a copy of the timeline, in the order this module prefers them as the source.

Community notes (not verified here) report CapCut 8.7 and later reading
``template-2.tmp`` ahead of ``draft_content.json`` and newer Mac builds
writing ``draft_info.json`` with no ``draft_content.json``. The writer puts the
new timeline into every one of these that the template holds, so whichever
file a version reads says the same thing.
"""

LAYOUT_FILES: tuple[str, ...] = (*TIMELINE_FILES, "draft_meta_info.json")
"""The files whose presence defines a draft folder's layout, the second key of a verified row."""

READ_ORDER: tuple[str, ...] = ("draft_content.json", "draft_info.json")
"""The files :func:`read_draft` reads, first match wins."""

OPTION_KEYS: tuple[str, ...] = ("mode", "experimental", "template", "rendition")
"""The options this target accepts. ``rendition`` picks the rendition the handoff renders."""

_SKIP_NAMES = frozenset({".locked", ".DS_Store", safefs.MANIFEST_NAME})
_SKIP_DIRS = frozenset({".backup"})
_STALE_SEGMENT = re.compile(r"^\d{2,}_[A-Za-z][A-Za-z0-9_]*\.mp4$")
_ID_NAMESPACE = uuid.UUID("6f1e3c52-8a1d-4f0e-9b57-2d3c4a5b6e7f")
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_FULL_CROP = {
    "upper_left_x": 0.0,
    "upper_left_y": 0.0,
    "upper_right_x": 1.0,
    "upper_right_y": 0.0,
    "lower_left_x": 0.0,
    "lower_left_y": 1.0,
    "lower_right_x": 1.0,
    "lower_right_y": 1.0,
}


class VerifiedCapcut(NamedTuple):
    """One CapCut version a draft written by this module was opened in by hand, with the import recorded."""

    app_version: str
    """The version as the draft records it in ``last_modified_platform.app_version``, for example ``"5.9.0"``."""
    platform: str
    """``mac`` or ``windows``, as the draft records it in ``last_modified_platform.os``."""
    layout_files: tuple[str, ...]
    """The names from :data:`LAYOUT_FILES` that the version's draft folder holds, sorted."""
    recorded: str
    """Where the manual import is recorded, with its date: ``docs/interop.md, <date>``."""


VERIFIED_VERSIONS: tuple[VerifiedCapcut, ...] = ()
"""CapCut versions with a recorded manual import of a draft this module wrote.

The table is empty: no import has been recorded yet, and CapCut is not
installed on the machine this module was built on. Draft mode therefore
refuses every template with ``capcut_version_unverified`` until a row is
added. A row is added only after a draft written by this module opens in
that version and the import is recorded in ``docs/interop.md`` with the app
version, the date and a screenshot. The handoff mode works on any version.
"""


# ---------------------------------------------------------------- options


@dataclass(frozen=True)
class _Options:
    mode: Literal["handoff", "draft"]
    experimental: bool
    template: str | None
    rendition: str | None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "on"}
    return False


def _options(request: ExportRequest) -> _Options:
    raw = dict(request.options or {})
    unknown = sorted(k for k in raw if k not in OPTION_KEYS)
    if unknown:
        raise InvalidInput(
            f"capcut does not take the option(s) {', '.join(unknown)}",
            fix=f'use only {", ".join(OPTION_KEYS)}, for example {{"mode": "handoff"}}',
            details={"path": f"/options/{unknown[0]}"},
        )
    mode = raw.get("mode", "handoff")
    if mode not in ("handoff", "draft"):
        raise InvalidInput(
            f"capcut mode {mode!r} is not known",
            fix='set options.mode to "handoff" (any CapCut version) or "draft" (experimental)',
            details={"path": "/options/mode"},
        )
    template = raw.get("template")
    if template is not None and (not isinstance(template, str) or not template.strip()):
        raise InvalidInput(
            "options.template must be the path of a CapCut draft folder",
            fix='set options.template to a folder such as "capcut/drafts/my_template"',
            details={"path": "/options/template"},
        )
    rendition = raw.get("rendition")
    if rendition is not None and not isinstance(rendition, str):
        raise InvalidInput(
            "options.rendition must be a rendition id",
            fix='set options.rendition to an id from "renditions", for example "9x16"',
            details={"path": "/options/rendition"},
        )
    return _Options(
        mode="draft" if mode == "draft" else "handoff",
        experimental=_truthy(raw.get("experimental", False)),
        template=template,
        rendition=rendition,
    )


def _rendition(edl: e.Edl, rendition_id: str | None) -> e.Rendition:
    renditions = edl.output_renditions()
    if rendition_id is None:
        return renditions[0]
    for r in renditions:
        if r.id == rendition_id:
            return r
    ids = ", ".join(r.id for r in renditions)
    raise InvalidInput(
        f"the edit has no rendition {rendition_id!r}",
        fix=f'set options.rendition to one of {ids}, for example "{renditions[0].id}"',
        details={"path": "/options/rendition"},
    )


HANDOFF_DIR = "capcut"
"""The folder in ``out_dir`` that holds a handoff. The dispatcher writes one ``export.json`` per ``out_dir``, so one name is enough."""

CAPTIONS_NAME = "captions.srt"
"""The file name of the handoff's captions."""

_BY_HAND = "placed by hand in CapCut; README.txt lists each with its times"
_DRAFT_NOT_WRITTEN = "not written to the draft; redo it in CapCut"
_DRAFT_TEXT_STYLE = "plain text in the template's text style"


def _dest(request: ExportRequest, mode: Literal["handoff", "draft"]) -> Path:
    """The handoff folder ``<out_dir>/capcut``, or the draft folder ``<out_dir>/<name>_capcut``, whose name CapCut shows."""
    if mode == "handoff":
        return request.out_dir / HANDOFF_DIR
    return request.out_dir / f"{request.name}_capcut"


def _backup_path(request: ExportRequest) -> Path:
    return request.out_dir / f"{request.name}_capcut_template.zip"


def _draft_template(request: ExportRequest, opts: _Options) -> Path:
    if not opts.experimental:
        raise Refused(
            "the CapCut draft writer is experimental and is off by default",
            code="capcut_experimental",
            fix='set options.experimental to true (CLI: --experimental-capcut), or use options.mode "handoff", which works on any CapCut version',
        )
    if opts.template is None:
        raise InvalidInput(
            "draft mode needs options.template, a draft folder saved in your own CapCut",
            fix='set options.template to the folder of a draft that holds at least one clip, for example "capcut/drafts/my_template"',
            details={"path": "/options/template"},
        )
    return request.config.resolve_read(opts.template, kind="dir")


# ---------------------------------------------------------------- planned files


def _story_files(edl: e.Edl, dest: Path) -> list[tuple[Path, e.SegmentSpan]]:
    lay = e.layout(edl)
    return [
        (dest / f"{span.index + 1:02d}_{span.id}.mp4", span)
        for span in lay.spans
        if span.frames > 0
    ]


def _handoff_files(edl: e.Edl, dest: Path) -> list[Path]:
    files = [p for p, _ in _story_files(edl, dest)]
    cues, _ = snapped_cues(edl, e.layout(edl))
    if cues:
        files.append(dest / CAPTIONS_NAME)
    files += [dest / "cutlist.json", dest / "README.txt"]
    return files


def _template_files(template: Path) -> list[Path]:
    """Every file of a draft folder that a copy carries, relative to the folder, sorted."""
    out: list[Path] = []
    for path in sorted(template.rglob("*")):
        rel = path.relative_to(template)
        if any(part in _SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if rel.name in _SKIP_NAMES or rel.name.endswith(".bak"):
            continue
        out.append(rel)
    return out


def planned_files(request: ExportRequest) -> list[Path]:
    """What :func:`export` would write, before it writes anything.

    Handoff: the segment files, ``captions.srt`` when the edit has captions,
    ``cutlist.json`` and ``README.txt``, all in ``<out_dir>/capcut/``.
    Draft: every file of the template folder at its place in the copy
    ``<out_dir>/<name>_capcut/``, and the template's backup zip. Raises the same refusals as :func:`export`
    for a draft request without the experimental flag or a template.
    """
    opts = _options(request)
    dest = _dest(request, opts.mode)
    if opts.mode == "handoff":
        _rendition(request.edl, opts.rendition)
        return _handoff_files(request.edl, dest)
    template = _draft_template(request, opts)
    return [dest / rel for rel in _template_files(template)] + [_backup_path(request)]


def export(request: ExportRequest) -> ExportResult:
    """Write the CapCut handoff (default) or, behind the experimental flag, a CapCut draft.

    Returns the ``export/1`` result with every file, the fidelity lists and
    the readback. The dispatcher writes ``export.json`` and raises
    ``Contradiction`` when ``round_trip.ok`` is false.
    """
    opts = _options(request)
    if opts.mode == "handoff":
        return _export_handoff(request, opts)
    return _export_draft(request, opts)


# ---------------------------------------------------------------- shared helpers


def _frame_us(frame: int, fps: Fraction) -> int:
    return e.round_half_even(Fraction(frame) * US_PER_SECOND / fps)


def _seconds_us(seconds: float | Fraction) -> int:
    return e.round_half_even(e.to_fraction(seconds) * US_PER_SECOND)


def _db_to_linear(gain_db: float) -> float:
    return round(math.pow(10.0, gain_db / 20.0), 6)


def _secs(frames: int, fps: Fraction) -> float:
    return round(float(Fraction(frames) / fps), 3)


def _handoff_owned(rel: str) -> bool:
    """True for a file name a handoff writes: a numbered segment, the captions, the cut list, the README."""
    return rel in (CAPTIONS_NAME, "cutlist.json", "README.txt") or (
        _STALE_SEGMENT.match(rel) is not None
    )


def _refuse_existing(paths: Iterable[Path], overwrite: bool, config: Config) -> None:
    present = [p for p in paths if os.path.lexists(p)]
    if present and not overwrite:
        raise Refused(
            f"{len(present)} output file(s) exist, first {config.display_path(present[0])}",
            code="exists",
            fix="set overwrite to true, or choose another out_dir",
        )


def _clip_sound(seg: e.ClipSegment, edl: e.Edl) -> bool:
    """Whether a clip's own sound is heard: its bus is voice or ambience and no voice file replaces it."""
    bus = e.clip_audio_bus(seg)
    return bus != "none" and not (bus == "voice" and edl.audio.voice.file)


def _unit_speed(seg: e.ClipSegment) -> bool:
    return (
        isinstance(seg.speed, (int, float))
        and abs(e.speed_scale(seg) * float(seg.speed) - 1.0) < 1e-9
    )


def _file_gain(edl: e.Edl, item: AudioItem) -> float:
    audio = edl.audio
    if item.bus == "voice":
        return audio.voice.gain_db
    if item.bus == "music" and audio.music is not None:
        return audio.music.gain_db
    match = re.fullmatch(r"(ambience|sfx)(\d+)", item.label)
    if match:
        index = int(match.group(2))
        if match.group(1) == "ambience" and index < len(audio.ambience):
            return audio.ambience[index].gain_db
        if match.group(1) == "sfx" and index < len(audio.sfx):
            gain = audio.sfx[index].gain_db
            return gain if gain is not None else 0.0
    return 0.0


def _file_items(plan: ExportPlan) -> list[AudioItem]:
    """Placed sound that comes from its own file (voice file, beds, music, effects), not from a clip."""
    return [a for a in plan.audio if a.src_in_frame is None]


# ---------------------------------------------------------------- handoff


def _export_handoff(request: ExportRequest, opts: _Options) -> ExportResult:
    from cutscene.core import ffmpeg as ff
    from cutscene.core.render import render_segment_files

    edl, config = request.edl, request.config
    rendition = _rendition(edl, opts.rendition)
    plan = build_plan(request)
    dest = _dest(request, "handoff")
    story = _story_files(edl, dest)
    planned = _handoff_files(edl, dest)
    log = WriteLog()
    config.make_dirs(dest, log=log)
    # The files an earlier handoff in this folder wrote, as its signed manifest
    # lists them; a file no export of this cache wrote is never removed.
    earlier = [
        str(entry.get("path"))
        for entry in (config.read_manifest(dest) or [])
        if isinstance(entry.get("path"), str)
    ]
    stale = [dest / rel for rel in earlier if dest / rel not in planned]
    _refuse_existing(
        [*planned, *(p for p in stale if os.path.lexists(p))], request.overwrite, config
    )
    if request.overwrite:
        config.clear_written(dest, select=_handoff_owned)

    try:
        written = render_segment_files(
            edl, dest, config=config, rendition=rendition.id, pack=request.pack, log=log
        )

        srt_path: Path | None = None
        if plan.cues:
            from cutscene.connectors.srt import cues_to_srt

            srt_path = dest / CAPTIONS_NAME
            config.write_text(srt_path, cues_to_srt(plan.cues), log=log)

        cutlist = _cutlist(plan, story, rendition, srt_path, request)
        cutlist_path = dest / "cutlist.json"
        config.write_text(
            cutlist_path, json.dumps(cutlist, indent=2, ensure_ascii=False) + "\n", log=log
        )
        readme_path = dest / "README.txt"
        config.write_text(readme_path, _readme(plan, story, rendition, srt_path, request), log=log)
    finally:
        if log.paths(under=dest):
            config.write_manifest(dest, log)

    round_trip = _handoff_readback(plan, story, written, srt_path, config)
    fidelity = _handoff_fidelity(plan, story, rendition, srt_path)

    # The guide files come first, so a capped list in a tool result still shows them.
    files: list[ExportedFile] = [
        exported_file(readme_path, "readme", config),
        exported_file(cutlist_path, "timeline", config),
    ]
    if srt_path is not None:
        files.append(exported_file(srt_path, "captions", config))
    files += [exported_file(p, "media", config) for p, _ in story if config.can_read(p)]

    notes = [
        f"Put the {len(story)} mp4 files on the main track in numeric order; README.txt lists the rest."
    ]
    notes.extend(plan.cue_notes[:2])
    if plan.beat_note:
        notes.append(plan.beat_note)
    try:
        versions = {"ffmpeg": ff.capabilities().version}
    except (CutsceneError, OSError):
        versions = {}
    return ExportResult(
        target="capcut",
        files=files,
        fidelity=fidelity,
        round_trip=round_trip,
        app_versions=versions,
        notes=notes,
    )


def _sound_of(seg: e.ClipSegment | e.StillSegment | e.CardSegment, plan: ExportPlan) -> str:
    """What a segment file carries: the clip's own sound (render_segment_files' rule) or silence."""
    if not isinstance(seg, e.ClipSegment):
        return "silent"
    bus = e.clip_audio_bus(seg)
    media = plan.sources.get(seg.source)
    if bus in ("voice", "ambience") and _unit_speed(seg) and media is not None and media.has_audio:
        return "clip"
    return "silent"


def _cutlist(
    plan: ExportPlan,
    story: Sequence[tuple[Path, e.SegmentSpan]],
    rendition: e.Rendition,
    srt_path: Path | None,
    request: ExportRequest,
) -> dict[str, Any]:
    edl, fps = plan.edl, plan.fps
    files: list[dict[str, Any]] = []
    for order, (path, span) in enumerate(story, start=1):
        seg = edl.video[span.index]
        entry: dict[str, Any] = {
            "order": order,
            "file": path.name,
            "segment": seg.id,
            "kind": seg.kind,
            "start_s": _secs(span.start_frame, fps),
            "duration_s": _secs(span.frames, fps),
            "frames": span.frames,
            "sound": _sound_of(seg, plan),
        }
        if isinstance(seg, (e.ClipSegment, e.StillSegment)):
            entry["source"] = plan.sources[seg.source].name
        if isinstance(seg, e.ClipSegment):
            entry["in_s"] = seg.in_
            entry["out_s"] = seg.out
            entry["speed"] = (
                round(float(seg.speed) * e.speed_scale(seg), 6)
                if isinstance(seg.speed, (int, float))
                else "ramp"
            )
        files.append(entry)
    audio = [
        {
            "bus": item.bus,
            "file": str(item.media.path),
            "start_s": _secs(item.start, fps),
            "in_s": round(item.src_in_s, 3),
            "duration_s": _secs(item.end - item.start, fps),
            "gain_db": _file_gain(edl, item),
        }
        for item in _file_items(plan)
    ]
    transitions = [
        {
            "into": tr.into,
            "kind": tr.kind,
            "at_s": _secs(tr.cut, fps),
            "duration_s": _secs(tr.before + tr.after, fps),
        }
        for tr in plan.transitions
    ]
    overlays: list[dict[str, Any]] = []
    for ov in plan.overlays:
        item: dict[str, Any] = {
            "overlay": ov.label,
            "kind": ov.overlay.kind,
            "start_s": _secs(ov.start, fps),
            "end_s": _secs(ov.end, fps),
        }
        if isinstance(ov.overlay, e.TextOverlay):
            item["text"] = ov.overlay.text
        elif ov.media is not None:
            item["file"] = str(ov.media.path)
        overlays.append(item)
    return {
        "edit": edl.title or request.name,
        "fps": e.format_fps(fps),
        "rendition": {"id": rendition.id, "width": rendition.width, "height": rendition.height},
        "frames": plan.total,
        "duration_s": _secs(plan.total, fps),
        "files": files,
        "captions": srt_path.name if srt_path else None,
        "cues": len(plan.cues),
        "audio": audio,
        "transitions": transitions,
        "overlays": overlays,
        "not_placed": dict(sorted({**plan.overlay_problems, **plan.audio_problems}.items())),
    }


def _readme(
    plan: ExportPlan,
    story: Sequence[tuple[Path, e.SegmentSpan]],
    rendition: e.Rendition,
    srt_path: Path | None,
    request: ExportRequest,
) -> str:
    fps, edl = plan.fps, plan.edl
    rate = float(fps)
    rate_text = f"{rate:.3f}".rstrip("0").rstrip(".")
    lines = [
        f"CapCut handoff for {edl.title or request.name}",
        "",
        f"1. Start a CapCut project at {rendition.width}x{rendition.height} and {rate_text} frames per second.",
        f"2. Import the {len(story)} video files in this folder and place them on the main track in numeric order, "
        f"01 first, with no gaps. Together they run {_secs(plan.total, fps)} s ({plan.total} frames).",
    ]
    for path, span in story:
        lines.append(f"   {path.name}: {_secs(span.frames, fps)} s, {span.frames} frames")
    step = 3
    if srt_path is not None:
        lines.append(f"{step}. Import {srt_path.name} as captions ({len(plan.cues)} cues).")
        step += 1
    items = _file_items(plan)
    if items:
        lines.append(f"{step}. Import these sounds and place each at its time:")
        for item in items:
            lines.append(
                f"   {item.media.name} on the {item.bus} track at {_secs(item.start, fps)} s, "
                f"from {round(item.src_in_s, 3)} s into the file, for {_secs(item.end - item.start, fps)} s, "
                f"at {_file_gain(edl, item):+.1f} dB."
            )
        step += 1
    if plan.transitions:
        lines.append(f"{step}. Add these transitions at the cuts:")
        for tr in plan.transitions:
            lines.append(
                f"   {tr.kind} into {tr.into} at {_secs(tr.cut, fps)} s, {_secs(tr.before + tr.after, fps)} s long."
            )
        step += 1
    if plan.overlays:
        lines.append(f"{step}. Add these overlays:")
        for ov in plan.overlays:
            what = (
                f'text "{ov.overlay.text}"'
                if isinstance(ov.overlay, e.TextOverlay)
                else (ov.media.name if ov.media is not None else ov.overlay.kind)
            )
            lines.append(
                f"   {ov.label}: {what} from {_secs(ov.start, fps)} s to {_secs(ov.end, fps)} s."
            )
        step += 1
    lines += [
        "",
        "Crop, zoom, color and speed are already in each video file. The mix (levels, ducking,",
        "fades and the loudness target) is not; set it in CapCut.",
        "cutlist.json holds every number above in machine-readable form.",
        "",
    ]
    return "\n".join(lines)


def _handoff_readback(
    plan: ExportPlan,
    story: Sequence[tuple[Path, e.SegmentSpan]],
    written: Sequence[Path],
    srt_path: Path | None,
    config: Config,
) -> RoundTrip:
    from cutscene.core.probe import probe_file

    fps = plan.fps
    frame_s = float(1 / fps)
    problems: list[str] = []
    expected_names = [p.name for p, _ in story]
    written_names = [Path(p).name for p in written]
    if written_names != expected_names:
        problems.append(
            f"the renderer wrote {len(written_names)} file(s) where the plan has {len(expected_names)}"
        )
    matched = 0
    for path, span in story:
        if not path.exists():
            problems.append(f"{path.name} is missing")
            continue
        info = probe_file(path, config=config)
        planned_s = float(Fraction(span.frames) / fps)
        video = info.video
        frames = video.frames if video is not None else None
        stream_s = (
            float(Fraction(frames) / e.parse_fps(video.fps))
            if video is not None and frames is not None and video.fps
            else None
        )
        bad = []
        if frames is not None and abs(frames - span.frames) > 1:
            bad.append(f"{frames} frames for {span.frames}")
        if stream_s is not None and abs(stream_s - planned_s) > frame_s + 1e-6:
            bad.append(f"video runs {stream_s:.3f} s for {planned_s:.3f} s")
        if info.duration_s is None or abs(info.duration_s - planned_s) > frame_s + 1e-6:
            bad.append(f"file runs {info.duration_s} s for {planned_s:.3f} s")
        if bad:
            problems.append(f"{path.name}: {'; '.join(bad)}")
        else:
            matched += 1
    checked = ["segment durations", "file order"]
    detail = f"{matched} of {len(story)} segment files within 1 frame of the plan"
    if srt_path is not None:
        from cutscene.connectors.srt import parse_srt

        checked.append("caption cues")
        back = parse_srt(srt_path.read_text(encoding="utf-8"))
        cue_ok = len(back) == len(plan.cues) and all(
            a.text == b.text and abs(a.from_ - b.from_) <= 0.001 and abs(a.to - b.to) <= 0.001
            for a, b in zip(back, plan.cues, strict=False)
        )
        if not cue_ok:
            problems.append(
                f"{srt_path.name} parses back to {len(back)} cue(s) that differ from the {len(plan.cues)} written"
            )
        detail += f"; the SRT parses back to {len(back)} cues"
    if problems:
        return RoundTrip(ok=False, detail="; ".join(problems)[:600], checked=checked)
    return RoundTrip(ok=True, detail=detail + ".", checked=checked)


def _handoff_fidelity(
    plan: ExportPlan,
    story: Sequence[tuple[Path, e.SegmentSpan]],
    rendition: e.Rendition,
    srt_path: Path | None,
) -> Fidelity:
    edl = plan.edl
    fb = FidelityBuilder(edl)
    in_files = {span.id for _, span in story}
    fb.put(
        "segment",
        [s.id for s in edl.video if s.id in in_files],
        "kept",
        "one file each, in timeline order",
    )
    fb.put(
        "segment",
        [s.id for s in edl.video if s.id not in in_files],
        "dropped",
        "covers no output frame",
    )
    fb.put("speed", fb.pending("speed"), "kept", "rendered into the segment files frame by frame")
    fb.put("crop", fb.pending("crop"), "kept", f"rendered into the {rendition.id} segment files")
    fb.put("zoom", fb.pending("zoom"), "kept", f"rendered into the {rendition.id} segment files")
    story_looks = {
        s.look for s in edl.video if not isinstance(s, e.CardSegment) and s.look is not None
    }
    fb.put(
        "look",
        [lid for lid in fb.pending("look") if lid in story_looks],
        "kept",
        "rendered into the segment files",
    )
    fb.put("look", fb.pending("look"), "dropped", "used by no storyline segment")
    fb.put("transition", fb.pending("transition"), "dropped", _BY_HAND)
    placed = {ov.label for ov in plan.overlays}
    fb.put("overlay", [o for o in fb.pending("overlay") if o in placed], "dropped", _BY_HAND)
    for label in fb.pending("overlay"):
        fb.put("overlay", [label], "dropped", plan.overlay_problems.get(label, "not placed"))
    if srt_path is not None:
        has_emphasis = "emphasis" in fb.pending("caption")
        fb.put("caption", ["cues"], "kept", f"in {srt_path.name}, times on the frame grid")
        if has_emphasis:
            fb.put("caption", ["emphasis"], "approximated", "plain text in the SRT")
        fb.put(
            "caption",
            fb.pending("caption"),
            "dropped",
            "an SRT carries no styling",
        )
    else:
        fb.put("caption", fb.pending("caption"), "dropped", "no cue covers an output frame")
    _handoff_audio(fb, plan)
    if rendition.id in fb.pending("rendition"):
        fb.put(
            "rendition",
            [rendition.id],
            "kept",
            f"the segment files are {rendition.width}x{rendition.height}",
        )
    fb.put(
        "rendition",
        fb.pending("rendition"),
        "dropped",
        "export again with options.rendition",
    )
    return fb.build()


def _handoff_audio(fb: FidelityBuilder, plan: ExportPlan) -> None:
    edl = plan.edl
    pending = fb.pending("audio")
    files_by_bus: dict[str, list[AudioItem]] = {}
    for item in _file_items(plan):
        files_by_bus.setdefault(item.bus, []).append(item)
    for bus in ("voice", "ambience"):
        if bus not in pending:
            continue
        clips = [
            s
            for s in edl.video
            if isinstance(s, e.ClipSegment) and e.clip_audio_bus(s) == bus and _clip_sound(s, edl)
        ]
        silent = [s.id for s in clips if _sound_of(s, plan) != "clip"]
        files = files_by_bus.get(bus, [])
        others = bus == "ambience" and any(
            isinstance(ov.overlay, e.ClipOverlay) and ov.overlay.audio == "ambience"
            for ov in plan.overlays
        )
        problem = plan.audio_problems.get(bus)
        if not clips:
            how = _BY_HAND if files or others else "no segment file or sound file carries it"
            fb.put("audio", [bus], "dropped", problem or how)
        elif silent or files or others or problem:
            parts = []
            if silent:
                parts.append(
                    f"speed-changed clips {', '.join(silent[:4])} are silent in their files"
                )
            if files or others:
                parts.append("other sound for this bus is listed in README.txt")
            if problem:
                parts.append(problem)
            fb.put(
                "audio",
                [bus],
                "approximated",
                "clip sound is in the segment files; " + "; ".join(parts),
            )
        else:
            fb.put("audio", [bus], "kept", "each segment file carries its clip's sound")
    for bus in ("music", "sfx"):
        if bus in pending:
            fb.put("audio", [bus], "dropped", plan.audio_problems.get(bus) or _BY_HAND)
    if "mix" in pending:
        fb.put(
            "audio",
            ["mix"],
            "dropped",
            "levels, ducking, fades and loudness are left to CapCut",
        )


# ---------------------------------------------------------------- draft: identity and safety


def _capcut_running() -> bool | None:
    """True when a process named CapCut runs, False when none does, None when pgrep is not here."""
    try:
        done = subprocess.run(
            ["pgrep", "-x", "CapCut"], capture_output=True, timeout=10, check=False
        )
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return None
    return done.returncode == 0


def _layout(folder: Path) -> tuple[str, ...]:
    return tuple(sorted(name for name in LAYOUT_FILES if (folder / name).is_file()))


def _load_timeline_json(path: Path, config: Config | None = None) -> dict[str, Any]:
    """Parse one timeline file. Raises ``ValueError`` with the reason when it is not a plain JSON timeline.

    With ``config`` the file is read inside the roots without following a
    link; without one it must still be a regular file reached without a link.
    """
    try:
        if config is not None:
            raw = config.read_bytes(path)
        else:
            with safefs.open_read(safefs.canonical(Path(os.path.realpath(path)))) as handle:
                raw = handle.read()
    except CutsceneError as exc:
        raise ValueError(f"{path.name} cannot be read: {exc.message}") from None
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(
            f"{path.name} is not plain JSON; CapCut versions that encrypt drafts write it that way"
        ) from None
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("tracks"), list)
        or not isinstance(doc.get("materials"), dict)
    ):
        raise ValueError(f"{path.name} has no tracks list and materials object")
    return doc


def draft_identity(folder: Path) -> tuple[str, str, tuple[str, ...]]:
    """``(app version, platform, layout files)`` of a draft folder: the key a verified row must match.

    The version and platform come from ``last_modified_platform`` (else
    ``platform``) of the first readable timeline file in
    :data:`TIMELINE_FILES` order; either is ``"unknown"`` when the file does
    not record it. Raises ``ValueError`` when no timeline file parses.
    """
    layout = _layout(folder)
    doc = _primary_timeline(folder)[1]
    for key in ("last_modified_platform", "platform"):
        block = doc.get(key)
        if isinstance(block, dict) and block.get("app_version"):
            return (
                str(block.get("app_version")),
                str(block.get("os") or "unknown").lower(),
                layout,
            )
    return "unknown", "unknown", layout


def _primary_timeline(folder: Path, config: Config | None = None) -> tuple[str, dict[str, Any]]:
    reasons: list[str] = []
    for name in TIMELINE_FILES:
        path = folder / name
        if not path.is_file():
            continue
        try:
            return name, _load_timeline_json(path, config)
        except ValueError as exc:
            reasons.append(str(exc))
    if reasons:
        raise ValueError("; ".join(reasons))
    raise ValueError(f"the folder holds none of {', '.join(TIMELINE_FILES)}")


def _verified_names() -> str:
    if not VERIFIED_VERSIONS:
        return "none yet (no manual import is recorded)"
    return "; ".join(
        f"{row.app_version} on {row.platform} with {', '.join(row.layout_files)}"
        for row in VERIFIED_VERSIONS
    )


def _check_draft_safety(template: Path, dest: Path, config: Config) -> list[str]:
    notes: list[str] = []
    for folder in (template, dest):
        if (folder / ".locked").exists():
            raise Refused(
                f"{config.display_path(folder)} holds a .locked file, so CapCut has the draft open",
                code="capcut_busy",
                fix="close the draft in CapCut (quit CapCut) and run the export again",
            )
    running = _capcut_running()
    if running:
        raise Refused(
            "CapCut is running; it can overwrite a draft written while it is open",
            code="capcut_busy",
            fix="quit CapCut and run the export again",
        )
    if running is None:
        notes.append(
            "Could not check whether CapCut runs (pgrep is not available); quit CapCut before opening the draft."
        )
    return notes


def _check_verified(
    template: Path, config: Config
) -> tuple[str, str, tuple[str, ...], str, dict[str, Any]]:
    try:
        primary_name, primary = _primary_timeline(template, config)
    except ValueError as exc:
        raise Refused(
            f"{config.display_path(template)} cannot be written: {exc}. Verified versions: {_verified_names()}",
            code="capcut_version_unverified",
            fix='use options.mode "handoff", which works on any CapCut version',
        ) from None
    version, platform, layout = draft_identity(template)
    for row in VERIFIED_VERSIONS:
        if (
            row.app_version == version
            and row.platform.lower() == platform
            and tuple(sorted(row.layout_files)) == layout
        ):
            return version, platform, layout, primary_name, primary
    raise Refused(
        f"the template is CapCut {version} on {platform} with {', '.join(layout) or 'no layout files'}, "
        f"which is not a verified version. Verified versions: {_verified_names()}",
        code="capcut_version_unverified",
        fix='use options.mode "handoff", which works on any CapCut version, or save the template in a verified version',
        details={"app_version": version, "platform": platform, "layout_files": list(layout)},
    )


# ---------------------------------------------------------------- draft: timeline items


@dataclass(frozen=True)
class _Item:
    """One segment of a written timeline, as the readback compares it."""

    track: str
    lane: int
    ref: str
    """The media path, or the text of a text segment."""
    src_start: int | None
    src_duration: int | None
    start: int
    duration: int
    speed: float
    volume: float | None


def _item_key(item: _Item) -> tuple[str, int, int, int, str]:
    return (item.track, item.lane, item.start, item.duration, item.ref)


def _text_of(content: Any) -> str:
    """The plain text of a text material's ``content``: a JSON string with ``text``, or ``[text]`` markup."""
    if not isinstance(content, str):
        return ""
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("text"), str):
        return str(obj["text"])
    if "<" in content:
        match = re.search(r"\[(.*)\]", content, re.S)
        if match:
            return match.group(1)
    return content


def _with_text(content: Any, text: str) -> str:
    """``content`` in the template's own shape with its text replaced, and every style range covering it."""
    if isinstance(content, str):
        try:
            obj = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("text"), str):
            obj["text"] = text
            styles = obj.get("styles")
            if isinstance(styles, list) and styles:
                first = styles[0]
                if isinstance(first, dict):
                    first = copy.deepcopy(first)
                    first["range"] = [0, len(text)]
                    obj["styles"] = [first]
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        if "<" in content and re.search(r"\[(.*)\]", content, re.S):
            return re.sub(r"\[(.*)\]", lambda _m: "[" + text + "]", content, count=1, flags=re.S)
    return text


def _materials_index(doc: Mapping[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    index: dict[str, tuple[str, dict[str, Any]]] = {}
    materials = doc.get("materials")
    if not isinstance(materials, dict):
        return index
    for list_name, items in materials.items():
        if not isinstance(items, list):
            continue
        for mat in items:
            if isinstance(mat, dict) and isinstance(mat.get("id"), str):
                index[mat["id"]] = (str(list_name), mat)
    return index


def _segment_speed(
    seg: Mapping[str, Any], index: Mapping[str, tuple[str, dict[str, Any]]]
) -> float:
    value = seg.get("speed")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    for ref in seg.get("extra_material_refs") or []:
        found = index.get(ref) if isinstance(ref, str) else None
        if found and found[0] == "speeds":
            speed = found[1].get("speed")
            if isinstance(speed, (int, float)) and speed > 0:
                return float(speed)
    return 1.0


def _range(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict):
        return None
    start, duration = value.get("start"), value.get("duration")
    if isinstance(start, (int, float)) and isinstance(duration, (int, float)):
        return int(start), int(duration)
    return None


def _timeline_items(doc: Mapping[str, Any]) -> list[_Item]:
    """Every video, audio and text segment of a timeline, in track order."""
    index = _materials_index(doc)
    items: list[_Item] = []
    lanes: dict[str, int] = {}
    for track in doc.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        kind = track.get("type")
        if kind not in ("video", "audio", "text"):
            continue
        lane = lanes.get(kind, 0)
        lanes[kind] = lane + 1
        for seg in track.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            target = _range(seg.get("target_timerange"))
            if target is None:
                continue
            found = index.get(str(seg.get("material_id")))
            mat = found[1] if found else {}
            ref = (
                _text_of(mat.get("content"))
                if kind == "text"
                else str(mat.get("path") or mat.get("media_path") or "")
            )
            source = _range(seg.get("source_timerange"))
            volume = seg.get("volume")
            items.append(
                _Item(
                    track=str(kind),
                    lane=lane,
                    ref=ref,
                    src_start=source[0] if source and kind != "text" else None,
                    src_duration=source[1] if source and kind != "text" else None,
                    start=target[0],
                    duration=target[1],
                    speed=_segment_speed(seg, index),
                    volume=float(volume)
                    if isinstance(volume, (int, float)) and kind != "text"
                    else None,
                )
            )
    return items


# ---------------------------------------------------------------- draft: building the timeline


@dataclass
class _Prototypes:
    video_track: dict[str, Any]
    video_segment: dict[str, Any]
    video_material: dict[str, Any]
    text_track: dict[str, Any] | None = None
    text_segment: dict[str, Any] | None = None
    text_material: dict[str, Any] | None = None
    audio_track: dict[str, Any] | None = None
    audio_segment: dict[str, Any] | None = None
    audio_material: dict[str, Any] | None = None
    speed_material: dict[str, Any] | None = None


def _prototypes(doc: Mapping[str, Any]) -> _Prototypes | None:
    index = _materials_index(doc)
    found: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    wanted = {"video": "videos", "text": "texts", "audio": "audios"}
    for track in doc.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        kind = track.get("type")
        if kind not in wanted or kind in found:
            continue
        for seg in track.get("segments") or []:
            if not isinstance(seg, dict) or _range(seg.get("target_timerange")) is None:
                continue
            hit = index.get(str(seg.get("material_id")))
            if hit is None or hit[0] != wanted[kind]:
                continue
            if kind == "video" and hit[1].get("type") == "photo":
                continue
            found[str(kind)] = (track, seg, hit[1])
            break
    if "video" not in found:
        # A template whose only clip is a photo still gives a usable prototype.
        for track in doc.get("tracks") or []:
            if isinstance(track, dict) and track.get("type") == "video":
                for seg in track.get("segments") or []:
                    hit = index.get(str(seg.get("material_id"))) if isinstance(seg, dict) else None
                    if hit is not None and hit[0] == "videos":
                        found["video"] = (track, seg, hit[1])
                        break
            if "video" in found:
                break
    if "video" not in found:
        return None
    vt, vs, vm = found["video"]
    speed_material: dict[str, Any] | None = None
    for ref in vs.get("extra_material_refs") or []:
        hit = index.get(ref) if isinstance(ref, str) else None
        if hit and hit[0] == "speeds":
            speed_material = hit[1]
            break
    protos = _Prototypes(vt, vs, vm, speed_material=speed_material)
    if "text" in found:
        protos.text_track, protos.text_segment, protos.text_material = found["text"]
    if "audio" in found:
        protos.audio_track, protos.audio_segment, protos.audio_material = found["audio"]
    return protos


class _Builder:
    """Writes clones of the template's own segments and materials into a copy of its timeline."""

    def __init__(self, primary: dict[str, Any], protos: _Prototypes, seed: str) -> None:
        self.doc = copy.deepcopy(primary)
        self.protos = protos
        self.seed = seed
        self.index = _materials_index(primary)
        materials = self.doc.setdefault("materials", {})
        self.materials: dict[str, Any] = materials
        used: set[str] = set()
        for track in primary.get("tracks") or []:
            if not isinstance(track, dict):
                continue
            for seg in track.get("segments") or []:
                if not isinstance(seg, dict):
                    continue
                if isinstance(seg.get("material_id"), str):
                    used.add(seg["material_id"])
                used.update(r for r in seg.get("extra_material_refs") or [] if isinstance(r, str))
        for name, items in materials.items():
            if isinstance(items, list):
                materials[name] = [
                    m for m in items if not (isinstance(m, dict) and m.get("id") in used)
                ]
        self.tracks: list[dict[str, Any]] = []
        self.intended: list[_Item] = []
        self.lanes: dict[str, int] = {}

    def uid(self, label: str) -> str:
        return str(uuid.uuid5(_ID_NAMESPACE, f"{self.seed}:{label}")).upper()

    def add_material(self, list_name: str, material: dict[str, Any]) -> None:
        bucket = self.materials.setdefault(list_name, [])
        if isinstance(bucket, list):
            bucket.append(material)

    def track(self, kind: str, proto: dict[str, Any], label: str) -> dict[str, Any]:
        track = copy.deepcopy(proto)
        track["id"] = self.uid(f"track:{label}")
        track["type"] = kind
        track["segments"] = []
        self.tracks.append(track)
        self.lanes[kind] = self.lanes.get(kind, 0) + 1
        track["_lane"] = self.lanes[kind] - 1
        return track

    def segment(
        self,
        track: dict[str, Any],
        proto_seg: dict[str, Any],
        material: dict[str, Any],
        list_name: str,
        label: str,
        *,
        ref: str,
        target: tuple[int, int],
        source: tuple[int, int] | None,
        speed: float,
        volume: float | None,
    ) -> None:
        material["id"] = self.uid(f"material:{label}")
        self.add_material(list_name, material)
        seg = copy.deepcopy(proto_seg)
        seg["id"] = self.uid(f"segment:{label}")
        seg["material_id"] = material["id"]
        refs: list[str] = []
        want_speed = list_name != "texts" and (
            self.protos.speed_material is not None or abs(speed - 1.0) > 1e-9
        )
        if want_speed:
            speed_mat: dict[str, Any] = (
                copy.deepcopy(self.protos.speed_material)
                if self.protos.speed_material is not None
                else {"type": "speed", "mode": 0, "curve_speed": None}
            )
            speed_mat["id"] = self.uid(f"speed:{label}")
            speed_mat["speed"] = speed
            speed_mat["mode"] = 0
            speed_mat["curve_speed"] = None
            self.add_material("speeds", speed_mat)
            refs.append(speed_mat["id"])
        for old in proto_seg.get("extra_material_refs") or []:
            hit = self.index.get(old) if isinstance(old, str) else None
            if hit is None or hit[0] == "speeds":
                continue
            clone = copy.deepcopy(hit[1])
            clone["id"] = self.uid(f"{hit[0]}:{label}:{old}")
            self.add_material(hit[0], clone)
            refs.append(clone["id"])
        seg["extra_material_refs"] = refs
        seg["target_timerange"] = {"start": target[0], "duration": target[1]}
        if source is not None:
            seg["source_timerange"] = {"start": source[0], "duration": source[1]}
        elif isinstance(seg.get("source_timerange"), dict):
            seg["source_timerange"] = {"start": 0, "duration": target[1]}
        if list_name != "texts":
            seg["speed"] = speed
            if volume is not None:
                seg["volume"] = volume
        for key in ("common_keyframes", "keyframe_refs"):
            if isinstance(seg.get(key), list):
                seg[key] = []
        clip = seg.get("clip")
        if isinstance(clip, dict) and list_name == "videos":
            if isinstance(clip.get("scale"), dict):
                clip["scale"] = {"x": 1.0, "y": 1.0}
            if isinstance(clip.get("transform"), dict):
                clip["transform"] = {"x": 0.0, "y": 0.0}
            if "rotation" in clip:
                clip["rotation"] = 0.0
            if "alpha" in clip:
                clip["alpha"] = 1.0
        track["segments"].append(seg)
        self.intended.append(
            _Item(
                track=str(track["type"]),
                lane=int(track["_lane"]),
                ref=ref,
                src_start=source[0] if source is not None and list_name != "texts" else None,
                src_duration=source[1] if source is not None and list_name != "texts" else None,
                start=target[0],
                duration=target[1],
                speed=speed if list_name != "texts" else _segment_speed(seg, {}),
                volume=volume if list_name != "texts" else None,
            )
        )

    def media_material(
        self,
        proto: dict[str, Any],
        path: Path,
        *,
        photo: bool,
        duration_us: int,
        width: int,
        height: int,
        has_audio: bool,
    ) -> dict[str, Any]:
        mat = copy.deepcopy(proto)
        mat["path"] = str(path)
        if "media_path" in mat:
            mat["media_path"] = str(path)
        mat["type"] = "photo" if photo else "video"
        mat["duration"] = duration_us
        mat["width"] = width
        mat["height"] = height
        mat["material_name"] = path.name
        if "has_audio" in mat:
            mat["has_audio"] = has_audio and not photo
        for key in ("local_material_id", "material_id"):
            if key in mat:
                mat[key] = ""
        crop = mat.get("crop")
        if isinstance(crop, dict):
            for key, value in _FULL_CROP.items():
                if key in crop:
                    crop[key] = value
        return mat

    def audio_material(self, proto: dict[str, Any], path: Path, duration_us: int) -> dict[str, Any]:
        mat = copy.deepcopy(proto)
        mat["path"] = str(path)
        mat["duration"] = duration_us
        mat["name"] = path.name
        for key in ("local_material_id", "music_id"):
            if key in mat:
                mat[key] = ""
        return mat

    def finish(self, total_us: int, fps: Fraction) -> dict[str, Any]:
        for track in self.tracks:
            track.pop("_lane", None)
        self.doc["tracks"] = self.tracks
        self.doc["duration"] = total_us
        if "fps" in self.doc:
            self.doc["fps"] = float(fps)
        self.doc["id"] = self.uid("draft")
        return self.doc


def _pack_lanes(spans: Sequence[tuple[int, int]]) -> list[int]:
    """The lowest lane where each span overlaps nothing placed before it."""
    ends: list[int] = []
    out: list[int] = []
    for start, end in spans:
        lane = next((k for k, last in enumerate(ends) if last <= start), len(ends))
        if lane == len(ends):
            ends.append(end)
        else:
            ends[lane] = end
        out.append(lane)
    return out


@dataclass
class _DraftOutcome:
    doc: dict[str, Any]
    intended: list[_Item]
    storyline: list[tuple[str, int, int, str | None, int | None, int | None]]
    """Per main-track piece: (kind, start frame, end frame, path, source start us, source duration us)."""
    text_written: bool
    audio_written: bool
    cards_as_text: list[str]
    overlays_written: dict[str, str]
    """Overlay label to ``"video"`` or ``"text"`` for the overlays that went into the draft."""


def _build_draft(plan: ExportPlan, protos: _Prototypes, primary: dict[str, Any]) -> _DraftOutcome:
    edl, fps = plan.edl, plan.fps
    builder = _Builder(primary, protos, e.edl_sha256(edl))

    def target(start: int, end: int) -> tuple[int, int]:
        a, b = _frame_us(start, fps), _frame_us(end, fps)
        return a, b - a

    main = builder.track("video", protos.video_track, "main")
    storyline: list[tuple[str, int, int, str | None, int | None, int | None]] = []
    cards: list[StoryPiece] = []
    for piece in plan.pieces:
        seg = piece.segment
        label = piece.name
        tgt = target(piece.start, piece.end)
        if isinstance(seg, e.CardSegment) or piece.media is None:
            cards.append(piece)
            storyline.append(("card", piece.start, piece.end, None, None, None))
            continue
        mf = piece.media
        if isinstance(seg, e.StillSegment):
            mat = builder.media_material(
                protos.video_material,
                mf.path,
                photo=True,
                duration_us=PHOTO_DURATION_US,
                width=mf.width,
                height=mf.height,
                has_audio=False,
            )
            src = (0, tgt[1])
            builder.segment(
                main,
                protos.video_segment,
                mat,
                "videos",
                label,
                ref=str(mf.path),
                target=tgt,
                source=src,
                speed=1.0,
                volume=0.0,
            )
            storyline.append(("still", piece.start, piece.end, str(mf.path), src[0], src[1]))
            continue
        assert mf.fps is not None
        duration_us = _seconds_us(mf.duration_s) if mf.duration_s else 0
        src_start = e.round_half_even(Fraction(piece.src_in_frame) * US_PER_SECOND / mf.fps)
        speed = round(piece.speed, 6)
        src_dur = e.round_half_even(e.to_fraction(tgt[1]) * e.to_fraction(speed))
        if duration_us > src_start:
            src_dur = max(1, min(src_dur, duration_us - src_start))
        volume = _db_to_linear(seg.gain_db) if _clip_sound(seg, edl) else 0.0
        mat = builder.media_material(
            protos.video_material,
            mf.path,
            photo=False,
            duration_us=duration_us,
            width=mf.width,
            height=mf.height,
            has_audio=mf.has_audio,
        )
        builder.segment(
            main,
            protos.video_segment,
            mat,
            "videos",
            label,
            ref=str(mf.path),
            target=tgt,
            source=(src_start, src_dur),
            speed=speed,
            volume=volume,
        )
        storyline.append(("clip", piece.start, piece.end, str(mf.path), src_start, src_dur))

    overlays_written: dict[str, str] = {}
    pictures = [
        ov
        for ov in plan.overlays
        if not isinstance(ov.overlay, e.TextOverlay) and ov.media is not None
    ]
    lanes = _pack_lanes([(ov.start, ov.end) for ov in pictures])
    upper: dict[int, dict[str, Any]] = {}
    for ov, lane in zip(pictures, lanes, strict=True):
        if lane not in upper:
            upper[lane] = builder.track("video", protos.video_track, f"overlay{lane}")
        omf = ov.media
        assert omf is not None
        tgt = target(ov.start, ov.end)
        label = f"overlay:{ov.label}"
        if isinstance(ov.overlay, e.ClipOverlay) and omf.fps is not None:
            duration_us = _seconds_us(omf.duration_s) if omf.duration_s else 0
            src_start = e.round_half_even(Fraction(ov.src_in_frame) * US_PER_SECOND / omf.fps)
            speed = float(ov.overlay.speed)
            src_dur = e.round_half_even(e.to_fraction(tgt[1]) * e.to_fraction(speed))
            if duration_us > src_start:
                src_dur = max(1, min(src_dur, duration_us - src_start))
            volume = _db_to_linear(ov.overlay.gain_db) if ov.overlay.audio == "ambience" else 0.0
            mat = builder.media_material(
                protos.video_material,
                omf.path,
                photo=False,
                duration_us=duration_us,
                width=omf.width,
                height=omf.height,
                has_audio=omf.has_audio,
            )
            builder.segment(
                upper[lane],
                protos.video_segment,
                mat,
                "videos",
                label,
                ref=str(omf.path),
                target=tgt,
                source=(src_start, src_dur),
                speed=speed,
                volume=volume,
            )
        else:
            mat = builder.media_material(
                protos.video_material,
                omf.path,
                photo=True,
                duration_us=PHOTO_DURATION_US,
                width=omf.width,
                height=omf.height,
                has_audio=False,
            )
            builder.segment(
                upper[lane],
                protos.video_segment,
                mat,
                "videos",
                label,
                ref=str(omf.path),
                target=tgt,
                source=(0, tgt[1]),
                speed=1.0,
                volume=0.0,
            )
        overlays_written[ov.label] = "video"

    text_written = False
    cards_as_text: list[str] = []
    if (
        protos.text_track is not None
        and protos.text_segment is not None
        and protos.text_material is not None
    ):
        tt, ts, tm = protos.text_track, protos.text_segment, protos.text_material
        if plan.cues:
            captions = builder.track("text", tt, "captions")
            for i, cue in enumerate(plan.cues):
                start = e.seconds_to_frame(cue.from_, fps)
                end = e.seconds_to_frame(cue.to, fps)
                mat = copy.deepcopy(tm)
                mat["content"] = _with_text(tm.get("content"), cue.text)
                builder.segment(
                    captions,
                    ts,
                    mat,
                    "texts",
                    f"cue{i}",
                    ref=cue.text,
                    target=target(start, end),
                    source=None,
                    speed=1.0,
                    volume=None,
                )
            text_written = True
        texts: list[tuple[str, int, int, str]] = []
        for piece in cards:
            seg = piece.segment
            if isinstance(seg, e.CardSegment):
                words = "\n".join(t for t in (seg.text, seg.sub) if t)
                if words:
                    texts.append((f"card:{seg.id}", piece.start, piece.end, words))
                    cards_as_text.append(seg.id)
        for ov in plan.overlays:
            if isinstance(ov.overlay, e.TextOverlay):
                texts.append((f"overlay:{ov.label}", ov.start, ov.end, ov.overlay.text))
                overlays_written[ov.label] = "text"
        text_lanes = _pack_lanes([(a, b) for _, a, b, _ in texts])
        text_tracks: dict[int, dict[str, Any]] = {}
        for (label, start, end, words), lane in zip(texts, text_lanes, strict=True):
            if lane not in text_tracks:
                text_tracks[lane] = builder.track("text", tt, f"text{lane}")
            mat = copy.deepcopy(tm)
            mat["content"] = _with_text(tm.get("content"), words)
            builder.segment(
                text_tracks[lane],
                ts,
                mat,
                "texts",
                label,
                ref=words,
                target=target(start, end),
                source=None,
                speed=1.0,
                volume=None,
            )

    audio_written = False
    files = _file_items(plan)
    if (
        files
        and protos.audio_track is not None
        and protos.audio_segment is not None
        and protos.audio_material is not None
    ):
        audio_tracks: dict[tuple[str, int], dict[str, Any]] = {}
        for n, item in enumerate(files):
            key = (item.bus, item.lane)
            if key not in audio_tracks:
                audio_tracks[key] = builder.track(
                    "audio", protos.audio_track, f"{item.bus}{item.lane}"
                )
            tgt = target(item.start, item.end)
            duration_us = _seconds_us(item.media.duration_s) if item.media.duration_s else 0
            src_start = _seconds_us(item.src_in_s)
            src_dur = tgt[1]
            if duration_us > src_start:
                src_dur = max(1, min(src_dur, duration_us - src_start))
            mat = builder.audio_material(protos.audio_material, item.media.path, duration_us)
            builder.segment(
                audio_tracks[key],
                protos.audio_segment,
                mat,
                "audios",
                f"audio{n}:{item.label}",
                ref=str(item.media.path),
                target=tgt,
                source=(src_start, src_dur),
                speed=1.0,
                volume=_db_to_linear(_file_gain(edl, item)),
            )
        audio_written = True

    doc = builder.finish(_frame_us(plan.total, fps), fps)
    return _DraftOutcome(
        doc,
        builder.intended,
        storyline,
        text_written,
        audio_written,
        cards_as_text,
        overlays_written,
    )


# ---------------------------------------------------------------- draft: export


def _zip_folder(folder: Path, out: Path, config: Config, *, overwrite: bool, log: WriteLog) -> None:
    """Zip every regular file of a folder under the folder's name, with fixed timestamps so the same folder gives the same bytes.

    Each file is read through the configuration (inside the roots, no link
    followed) and the archive is written to a fresh temporary name that is
    renamed onto ``out`` (``Config.open_write``).
    """
    files = _template_files(folder)
    with (
        config.open_write(out, overwrite=overwrite, log=log) as handle,
        zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED) as archive,
    ):
        for rel in files:
            info = zipfile.ZipInfo(str(Path(folder.name) / rel), date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, config.read_bytes(folder / rel))


def _copy_template(
    template: Path, dest: Path, files: Sequence[Path], config: Config, log: WriteLog
) -> None:
    """Copy the template's files into ``dest``, each read and written through the configuration."""
    for rel in files:
        config.write_bytes(dest / rel, config.read_bytes(template / rel), log=log)


def _export_draft(request: ExportRequest, opts: _Options) -> ExportResult:
    config = request.config
    template = _draft_template(request, opts)
    dest = _dest(request, "draft")
    backup = _backup_path(request)
    in_place = dest.exists() and dest.resolve() == template.resolve()
    notes = _check_draft_safety(template, dest, config)
    version, platform, layout, primary_name, primary = _check_verified(template, config)
    protos = _prototypes(primary)
    if protos is None:
        raise InvalidInput(
            f"{primary_name} in the template holds no video clip to copy",
            code="capcut_template_empty",
            fix="add one video clip to the draft in CapCut, save it, quit CapCut and pass that folder as options.template",
            details={"path": "/options/template"},
        )
    files = _template_files(template)
    existing = [backup]
    if in_place:
        existing += [dest / rel for rel in files]
    elif dest.exists():
        existing.append(dest)
    _refuse_existing(existing, request.overwrite, config)
    plan = build_plan(request)
    outcome = _build_draft(plan, protos, primary)

    log = WriteLog()
    _zip_folder(template, backup, config, overwrite=request.overwrite, log=log)
    payload = json.dumps(outcome.doc, ensure_ascii=False, separators=(",", ":"))
    timeline_names = [name for name in TIMELINE_FILES if name in layout]
    meta_path = dest / "draft_meta_info.json"
    config.make_dirs(dest, log=log)
    try:
        if not in_place:
            # A draft this cache wrote here before goes first, file by file,
            # as its signed manifest lists it; nothing else in the folder is removed.
            config.clear_written(dest)
            _copy_template(template, dest, files, config, log)
        for name in timeline_names:
            config.write_text(dest / name, payload, log=log)
        if config.can_read(meta_path):
            _update_meta(meta_path, dest, outcome.doc, plan, config, log)
    finally:
        if log.paths(under=dest):
            config.write_manifest(dest, log)

    round_trip = _draft_readback(dest, timeline_names, outcome, plan, config)
    fidelity = _draft_fidelity(plan, outcome)
    # The timeline files, the meta file and the backup come first, so a capped list in a tool result shows them.
    copied = _template_files(dest)
    first = [rel for rel in copied if rel.as_posix() in timeline_names]
    if Path("draft_meta_info.json") in copied:
        first.append(Path("draft_meta_info.json"))
    written: list[ExportedFile] = [
        exported_file(
            dest / rel, "timeline" if rel.as_posix() in timeline_names else "project", config
        )
        for rel in first
    ]
    written.append(exported_file(backup, "backup", config))
    written += [exported_file(dest / rel, "project", config) for rel in copied if rel not in first]
    kept_note = "replaced in place" if in_place else "unchanged"
    notes = [
        f"Experimental CapCut {version} ({platform}) draft; the template is {kept_note}, "
        "the .zip is its backup. Quit CapCut, move the folder into its drafts folder, open it.",
        *notes,
    ]
    if plan.beat_note:
        notes.append(plan.beat_note)
    return ExportResult(
        target="capcut",
        files=written,
        fidelity=fidelity,
        round_trip=round_trip,
        app_versions={"capcut": version, "capcut_platform": platform},
        notes=notes,
    )


def _update_meta(
    path: Path,
    dest: Path,
    doc: Mapping[str, Any],
    plan: ExportPlan,
    config: Config,
    log: WriteLog,
) -> None:
    try:
        meta = json.loads(config.read_bytes(path).decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if not isinstance(meta, dict):
        return
    updates: dict[str, Any] = {
        "draft_fold_path": str(dest),
        "draft_name": dest.name,
        "draft_id": doc.get("id"),
        "tm_duration": _frame_us(plan.total, plan.fps),
        "draft_root_path": str(dest.parent),
    }
    for key, value in updates.items():
        if key in meta:
            meta[key] = value
    config.write_text(path, json.dumps(meta, ensure_ascii=False, separators=(",", ":")), log=log)


def _draft_readback(
    dest: Path,
    timeline_names: Sequence[str],
    outcome: _DraftOutcome,
    plan: ExportPlan,
    config: Config,
) -> RoundTrip:
    problems: list[str] = []
    for name in timeline_names:
        try:
            back = _timeline_items(_load_timeline_json(dest / name, config))
        except ValueError as exc:
            problems.append(str(exc))
            continue
        mine = sorted(outcome.intended, key=_item_key)
        back = sorted(back, key=_item_key)
        if back != mine:
            diff = sum(1 for a, b in zip(back, mine, strict=False) if a != b)
            diff += abs(len(back) - len(mine))
            problems.append(
                f"{name}: {diff} of {len(outcome.intended)} segment(s) differ from what was written"
            )
    fps = plan.fps
    one_frame = _frame_us(1, fps)
    try:
        edl_back = read_draft(dest, config=config)
    except (InvalidInput, NotFound) as exc:
        problems.append(f"read_draft failed: {exc.message}")
        edl_back = None
    if edl_back is not None:
        lay = e.layout(edl_back)
        expect = outcome.storyline
        if len(lay.spans) != len(expect):
            problems.append(
                f"read_draft finds {len(lay.spans)} storyline segment(s) for {len(expect)}"
            )
        else:
            for span, (kind, start, end, path, src_start, src_dur), seg in zip(
                lay.spans, expect, edl_back.video, strict=True
            ):
                bad = abs(span.start_frame - start) > 1 or abs(span.end_frame - end) > 1
                bad = bad or (kind == "card") != isinstance(seg, e.CardSegment)
                if isinstance(seg, e.ClipSegment) and src_start is not None and src_dur is not None:
                    source = edl_back.sources[seg.source].path
                    bad = bad or source != path
                    bad = bad or abs(_seconds_us(seg.in_) - src_start) > one_frame
                    bad = bad or abs(_seconds_us(seg.out) - (src_start + src_dur)) > one_frame
                if bad:
                    problems.append(
                        f"storyline segment {seg.id} reads back as frames {span.start_frame} to {span.end_frame}, expected {start} to {end}"
                    )
                    break
    texts = sum(1 for i in outcome.intended if i.track == "text")
    sounds = sum(1 for i in outcome.intended if i.track == "audio")
    clips = sum(1 for i in outcome.intended if i.track == "video")
    checked = ["clip order", "source ranges", "target ranges", "speed", "text", "audio"]
    if problems:
        return RoundTrip(ok=False, detail="; ".join(problems)[:600], checked=checked)
    return RoundTrip(
        ok=True,
        detail=(
            f"{len(timeline_names)} timeline file(s) read back as written: {clips} clips, "
            f"{texts} texts, {sounds} sounds; read_draft gives {len(outcome.storyline)} segments within 1 frame."
        ),
        checked=checked,
    )


def _draft_fidelity(plan: ExportPlan, outcome: _DraftOutcome) -> Fidelity:
    edl = plan.edl
    fb = FidelityBuilder(edl)
    placed = {p.seg_id for p in plan.pieces}
    pictured = [s.id for s in edl.video if s.id in placed and not isinstance(s, e.CardSegment)]
    fb.put(
        "segment",
        pictured,
        "kept",
        "on the main video track with its source range (stills as photos)",
    )
    fb.put(
        "segment",
        outcome.cards_as_text,
        "approximated",
        "card text as a text segment over a gap; the ground is not drawn",
    )
    fb.put(
        "segment",
        [
            s.id
            for s in edl.video
            if s.id in placed and isinstance(s, e.CardSegment) and s.id not in outcome.cards_as_text
        ],
        "dropped",
        "a card has no picture in a draft; the main track has a gap there",
    )
    fb.put("segment", fb.pending("segment"), "dropped", "covers no output frame")
    ramps: list[str] = []
    for sid in fb.pending("speed"):
        seg = edl.segment(sid)
        if isinstance(seg, e.ClipSegment) and not isinstance(seg.speed, (int, float)):
            ramps.append(sid)
    fb.put("speed", ramps, "approximated", "constant-speed clips cut at the ramp's keyframes")
    fb.put("speed", fb.pending("speed"), "kept", "constant speed on the clip")
    fb.put("crop", fb.pending("crop"), "dropped", _DRAFT_NOT_WRITTEN)
    fb.put("zoom", fb.pending("zoom"), "dropped", _DRAFT_NOT_WRITTEN)
    fb.put("look", fb.pending("look"), "dropped", _DRAFT_NOT_WRITTEN)
    fb.put("transition", fb.pending("transition"), "dropped", _DRAFT_NOT_WRITTEN)
    pictures = [o for o in fb.pending("overlay") if outcome.overlays_written.get(o) == "video"]
    fb.put(
        "overlay",
        pictures,
        "approximated",
        "on an upper video track at their times; placement, opacity and fades are not written",
    )
    words = [o for o in fb.pending("overlay") if outcome.overlays_written.get(o) == "text"]
    fb.put("overlay", words, "approximated", _DRAFT_TEXT_STYLE)
    for label in fb.pending("overlay"):
        reason = plan.overlay_problems.get(label, "the template has no text segment to copy")
        fb.put("overlay", [label], "dropped", reason)
    if outcome.text_written:
        fb.put("caption", ["cues"], "kept", "one text segment per cue at its times")
        fb.put("caption", fb.pending("caption"), "approximated", _DRAFT_TEXT_STYLE)
    else:
        why = (
            "no cue covers an output frame"
            if not plan.cues
            else "the template has no text segment to copy; add one text in CapCut"
        )
        fb.put("caption", fb.pending("caption"), "dropped", why)
    files_by_bus: dict[str, int] = {}
    for item in _file_items(plan):
        files_by_bus[item.bus] = files_by_bus.get(item.bus, 0) + 1
    for bus in [b for b in fb.pending("audio") if b != "mix"]:
        clip_sound = any(a.bus == bus and a.src_in_frame is not None for a in plan.audio)
        count = files_by_bus.get(bus, 0)
        problem = plan.audio_problems.get(bus)
        if problem and not clip_sound and not count:
            fb.put("audio", [bus], "dropped", problem)
        elif count and not outcome.audio_written:
            if clip_sound:
                fb.put(
                    "audio",
                    [bus],
                    "approximated",
                    "clip sound stays with each clip; the files are not written: the template has no audio clip to copy",
                )
            else:
                fb.put(
                    "audio",
                    [bus],
                    "dropped",
                    "the template has no audio clip to copy; add one sound in CapCut",
                )
        elif problem:
            fb.put("audio", [bus], "approximated", f"written where it loads; {problem}")
        else:
            fb.put(
                "audio",
                [bus],
                "kept",
                "clip sound stays with each clip and files are audio segments at their times, gain as volume",
            )
    if "mix" in fb.pending("audio"):
        fb.put("audio", ["mix"], "dropped", _DRAFT_NOT_WRITTEN)
    fb.put("rendition", fb.pending("rendition"), "dropped", "the draft keeps the template's canvas")
    return fb.build()


# ---------------------------------------------------------------- read_draft


def _fps_from_draft(value: Any) -> Fraction:
    if not isinstance(value, (int, float)) or value <= 0 or not math.isfinite(value):
        return Fraction(30, 1)
    for base in (24, 30, 48, 60, 120, 240):
        ntsc = base * 1000 / 1001
        if abs(value - ntsc) < 0.005:
            return Fraction(base * 1000, 1001)
    if abs(value - round(value)) < 0.005:
        return Fraction(round(value), 1)
    return Fraction(value).limit_denominator(1001)


def _even_side(value: Any, default: int) -> int:
    if not isinstance(value, (int, float)) or value <= 0:
        return default
    side = int(round(value / 2.0)) * 2
    return min(max(side, 16), 8192)


def _source_id(path: str, taken: set[str]) -> str:
    stem = Path(path).stem
    base = re.sub(r"[^A-Za-z0-9_]", "_", stem).strip("_") or "clip"
    if not base[0].isalpha():
        base = "s" + base
    base = base[:56]
    candidate, n = base, 2
    while candidate in taken:
        candidate = f"{base}_{n}"
        n += 1
    taken.add(candidate)
    return candidate


def _unreadable(message: str, fix: str) -> InvalidInput:
    return InvalidInput(message, code="capcut_draft_unreadable", fix=fix)


def read_draft(folder: Path, *, config: Config) -> Edl:
    """Read a CapCut draft folder into an ``Edl``: clips, ranges, order and constant speed.

    Reads ``draft_content.json``, else ``draft_info.json``. ``folder`` goes
    through ``config.resolve_read``; a path to one of those files works too.
    The first video track is the storyline: a video material becomes a clip
    (``in`` and ``out`` from its source range, ``speed`` from the segment or
    its speed material), a photo becomes a still, and a gap longer than half a
    frame becomes a black card. Where a main-track segment starts before the
    previous one ends, the overlap is trimmed off its head (its source in-point
    moves forward by the overlap times its speed), so the edit runs as long as
    the draft. Text segments become caption cues with their
    plain text. Media paths are kept as the draft writes them; the renderer
    checks them against the roots when the edit is used. Raises
    ``InvalidInput(code="capcut_draft_unreadable")`` for a draft that is not
    plain JSON, names a material it does not hold, or has no clip.
    """
    real = config.resolve_read(folder)
    if real.is_dir():
        found = next((real / n for n in READ_ORDER if (real / n).is_file()), None)
        if found is None:
            raise NotFound(
                f"{config.display_path(real)} holds neither {READ_ORDER[0]} nor {READ_ORDER[1]}",
                fix="pass the folder of a draft CapCut saved, the one that holds draft_content.json or draft_info.json",
                details={"path": config.display_path(real)},
            )
        file, title = found, real.name
    else:
        file, title = real, real.parent.name
    try:
        doc = _load_timeline_json(file, config)
    except ValueError as exc:
        raise _unreadable(
            str(exc),
            "export a draft from a CapCut version that writes plain JSON, or use another importer",
        ) from None
    return _draft_to_edl(doc, title=title)


def _draft_to_edl(doc: Mapping[str, Any], *, title: str) -> e.Edl:
    index = _materials_index(doc)
    fps = _fps_from_draft(doc.get("fps"))
    canvas = doc.get("canvas_config") if isinstance(doc.get("canvas_config"), dict) else {}
    assert isinstance(canvas, dict)
    width = _even_side(canvas.get("width"), 1080)
    height = _even_side(canvas.get("height"), 1920)
    half_frame_us = _frame_us(1, fps) / 2

    main: dict[str, Any] | None = next(
        (t for t in doc.get("tracks") or [] if isinstance(t, dict) and t.get("type") == "video"),
        None,
    )
    if main is None:
        raise _unreadable(
            "the draft has no video track", "pass a draft that holds at least one clip"
        )
    segments = [
        s
        for s in main.get("segments") or []
        if isinstance(s, dict) and _range(s.get("target_timerange"))
    ]
    segments.sort(key=lambda s: _range(s.get("target_timerange")) or (0, 0))

    sources: dict[str, dict[str, Any]] = {}
    by_path: dict[str, str] = {}
    taken: set[str] = set()
    video: list[dict[str, Any]] = []
    cursor = 0

    def next_id() -> str:
        return f"v{len(video) + 1}"

    for seg in segments:
        target = _range(seg.get("target_timerange"))
        assert target is not None
        start, duration = target
        # A segment that starts before the previous one ends (a hand-edited or damaged draft):
        # keep the earlier segment whole and trim the overlap off the head of this one.
        overlap = max(0, cursor - start)
        start, duration = start + overlap, duration - overlap
        if duration <= half_frame_us:
            # Shorter than half a frame: it covers no output frame on the edit's grid.
            continue
        if start - cursor > half_frame_us:
            video.append(
                {
                    "id": next_id(),
                    "kind": "card",
                    "duration": round((start - cursor) / US_PER_SECOND, 6),
                    "ground": "#000000",
                }
            )
        hit = index.get(str(seg.get("material_id")))
        if hit is None:
            raise _unreadable(
                f"segment {seg.get('id')} names material {seg.get('material_id')}, which the draft does not hold",
                "save the draft again in CapCut so its materials are complete",
            )
        mat = hit[1]
        path = mat.get("path") or mat.get("media_path")
        if not isinstance(path, str) or not path:
            raise _unreadable(
                f"material {mat.get('id')} has no file path",
                "relink the clip's media in CapCut and save the draft again",
            )
        if path not in by_path:
            sid = _source_id(path, taken)
            by_path[path] = sid
            sources[sid] = {"path": path}
        sid = by_path[path]
        if mat.get("type") == "photo":
            video.append(
                {
                    "id": next_id(),
                    "kind": "still",
                    "source": sid,
                    "duration": round(duration / US_PER_SECOND, 6),
                }
            )
        else:
            speed = _segment_speed(seg, index)
            source = _range(seg.get("source_timerange")) or (0, duration + overlap)
            if overlap:
                head = min(source[1], round(overlap * speed))
                source = (source[0] + head, source[1] - head)
            if source[1] <= 0:
                continue
            clip: dict[str, Any] = {
                "id": next_id(),
                "kind": "clip",
                "source": sid,
                "in": round(source[0] / US_PER_SECOND, 6),
                "out": round((source[0] + source[1]) / US_PER_SECOND, 6),
            }
            natural_us = source[1] / speed
            if 0.05 <= speed <= 20.0:
                if abs(speed - 1.0) > 1e-9:
                    clip["speed"] = round(speed, 6)
                if abs(natural_us - duration) > half_frame_us:
                    clip["duration"] = round(duration / US_PER_SECOND, 6)
            else:
                clip["duration"] = round(duration / US_PER_SECOND, 6)
            video.append(clip)
        cursor = max(cursor, start + duration)
    total = doc.get("duration")
    if video and isinstance(total, (int, float)) and total - cursor > half_frame_us:
        video.append(
            {
                "id": next_id(),
                "kind": "card",
                "duration": round((total - cursor) / US_PER_SECOND, 6),
                "ground": "#000000",
            }
        )
    if not video or all(v["kind"] == "card" for v in video):
        raise _unreadable(
            "the draft's main video track has no clip", "pass a draft that holds at least one clip"
        )

    cues: list[dict[str, Any]] = []
    for item in _timeline_items(doc):
        if item.track != "text" or item.duration <= 0:
            continue
        text = item.ref.strip()
        if not text:
            continue
        cues.append(
            {
                "from": round(item.start / US_PER_SECOND, 6),
                "to": round((item.start + item.duration) / US_PER_SECOND, 6),
                "text": text[:300],
            }
        )
    cues.sort(key=lambda c: (c["from"], c["to"]))
    data: dict[str, Any] = {
        "schema": "edl/1",
        "title": (str(doc.get("name") or "") or title)[:200],
        "timeline": {"fps": e.format_fps(fps), "width": width, "height": height},
        "sources": sources,
        "video": video,
    }
    if cues:
        data["captions"] = {"cues": cues}
    try:
        return e.Edl.model_validate(data)
    except ValidationError as exc:
        issues = issues_from_error(e.Edl, data, exc)
        first = issues[0] if issues else None
        raise _unreadable(
            f"the draft does not map to edl/1: {len(issues)} problem(s)"
            + (f"; first: {first.path or '/'} {first.message}" if first else ""),
            "save the draft again in CapCut, or report the draft layout",
        ) from None

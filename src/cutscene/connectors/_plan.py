"""What the C1 connectors share: the export plan, the fidelity lists, LUT files and file records.

Every timeline connector (OpenTimelineIO, Final Cut Pro 7 XML) starts from
:func:`build_plan`, which lays the edit on its output frame grid once:

- the storyline as pieces with timeline frames, source frames and the crop
  each rendition shows on every output frame (``edl.layout``,
  ``edl.frame_map``, ``edl.speed_pieces`` and ``edl.effective_crop``; no
  connector rounds seconds on its own);
- transitions with the frames they cover before and after their cut;
- overlays with resolved times and a track each, so an overlay that overlaps
  an earlier one sits above it;
- the audio buses as placed items (voice, ambience, music, sound effects),
  each bus packed into as few lanes as its overlaps allow;
- the captions snapped to the frame grid.

Fidelity is computed, not written by hand. :func:`fidelity_parts` lists every
part of an edit (each segment, speed change, crop, zoom, look, transition,
overlay, the captions, each audio bus, the mix and each rendition), and a
connector files each part under kept, approximated or dropped through
:class:`FidelityBuilder`, which refuses to finish while a part is missing or
filed twice. A line reads ``"<label> <ids>: <how>"``, for example
``"crops on v1, v2: kept in clip metadata"``; :func:`fidelity_index` reads the
lines back.

Files. :func:`write_bytes`, :func:`write_text`, :func:`read_text`,
:func:`sha256_file`, :func:`exported_file` and :func:`write_luts` go through
the configuration's file methods (:mod:`cutscene.safefs` underneath): a file
is written to a fresh temporary name and renamed onto its own, and no
symbolic link is followed at the file or on the way to it, for reads or
writes. Without a configuration the path must already be a canonical real
path inside the output root, as ``ExportRequest.out_dir`` is.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from cutscene import safefs
from cutscene.core import edl as e
from cutscene.errors import CutsceneError, InvalidInput, NotFound, ToolError
from cutscene.schemas.export import ExportedFile, ExportRequest, Fidelity
from cutscene.schemas.pack import resolve_asset

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "AUDIO_BUSES",
    "CATEGORY_LABELS",
    "LUT_SIZE",
    "SPATIAL_FILTERS",
    "AudioItem",
    "ExportPlan",
    "FidelityBuilder",
    "LutOutcome",
    "MediaFile",
    "OverlayItem",
    "StoryPiece",
    "TransitionItem",
    "bake_cube",
    "build_plan",
    "card_ground",
    "compact_line",
    "exported_file",
    "fidelity_index",
    "fidelity_parts",
    "lut_file_name",
    "lut_plan",
    "media_url",
    "merge_lines",
    "overlay_label",
    "read_cube_size",
    "read_text",
    "sha256_file",
    "snapped_cues",
    "write_bytes",
    "write_luts",
    "write_text",
]

Disposition = Literal["kept", "approximated", "dropped"]
Part = tuple[str, str]
Crop4 = tuple[int, int, int, int]

CATEGORY_LABELS: dict[str, str] = {
    "segment": "segments",
    "speed": "speed on",
    "crop": "crops on",
    "zoom": "zoom on",
    "look": "looks",
    "transition": "transitions into",
    "overlay": "overlays",
    "caption": "captions",
    "audio": "audio",
    "rendition": "renditions",
}
"""Part categories and the words that open their fidelity lines."""

AUDIO_BUSES: tuple[str, ...] = ("voice", "ambience", "music", "sfx")
"""The audio buses in track order: A1 voice, A2 ambience, A3 music, A4 SFX."""

SPATIAL_FILTERS: frozenset[str] = frozenset({"vignette", "unsharp", "noise", "gblur"})
"""Look filters that change pixels by position. A 3D LUT holds color only, so these stay out of a baked LUT."""

LUT_SIZE = 33
"""Grid points per axis of a baked LUT. 33 is a size Premiere, Resolve and Final Cut all read."""


# ---------------------------------------------------------------- fidelity


def overlay_label(index: int, overlay: e.ImageOverlay | e.ClipOverlay | e.TextOverlay) -> str:
    """The name an overlay goes by in fidelity lines: its id, else ``#<index>``."""
    return overlay.id if overlay.id else f"#{index}"


def _has_speed_change(seg: e.ClipSegment) -> bool:
    if not isinstance(seg.speed, (int, float)):
        return True
    return abs(float(seg.speed) - 1.0) > 1e-12 or abs(e.speed_scale(seg) - 1.0) > 1e-9


def fidelity_parts(edl: e.Edl) -> list[Part]:
    """Every part of an edit, as ``(category, id)``, in the order fidelity lines list them.

    Parts: each segment; each clip whose speed is not 1 (a number, a ramp or
    a ``duration`` fit); the crop of each clip and still (every one shows a
    crop, the default one included); each zoom other than 1; each look;
    each transition that is not a plain cut; each overlay; the caption cues,
    their emphasis and their styling; each audio bus in use and the mix; and
    each listed rendition.
    """
    parts: list[Part] = [("segment", seg.id) for seg in edl.video]
    for seg in edl.video:
        if isinstance(seg, e.ClipSegment) and _has_speed_change(seg):
            parts.append(("speed", seg.id))
    for seg in edl.video:
        if not isinstance(seg, e.CardSegment):
            parts.append(("crop", seg.id))
    for seg in edl.video:
        if not isinstance(seg, e.CardSegment) and seg.zoom != 1.0:
            parts.append(("zoom", seg.id))
    parts.extend(("look", look_id) for look_id in edl.looks)
    for tr in edl.transitions:
        if tr.kind != "cut":
            part = ("transition", tr.into)
            if part not in parts:
                parts.append(part)
    parts.extend(("overlay", overlay_label(i, ov)) for i, ov in enumerate(edl.overlays))
    if edl.captions is not None and edl.captions.cues:
        parts.append(("caption", "cues"))
        if any(cue.emphasis for cue in edl.captions.cues):
            parts.append(("caption", "emphasis"))
        parts.append(("caption", "style"))
    buses = _buses_in_use(edl)
    parts.extend(("audio", bus) for bus in AUDIO_BUSES if bus in buses)
    if buses:
        parts.append(("audio", "mix"))
    parts.extend(("rendition", r.id) for r in edl.renditions)
    return parts


def _buses_in_use(edl: e.Edl) -> set[str]:
    buses: set[str] = set()
    audio = edl.audio
    for seg in edl.video:
        if isinstance(seg, e.ClipSegment):
            bus = e.clip_audio_bus(seg)
            if bus != "none" and not (bus == "voice" and audio.voice.file):
                buses.add(bus)
    if audio.voice.file:
        buses.add("voice")
    if audio.ambience or any(
        isinstance(ov, e.ClipOverlay) and ov.audio == "ambience" for ov in edl.overlays
    ):
        buses.add("ambience")
    if audio.music is not None:
        buses.add("music")
    if audio.sfx:
        buses.add("sfx")
    return buses


class FidelityBuilder:
    """Files every part of an edit under kept, approximated or dropped, exactly once."""

    def __init__(self, edl: e.Edl) -> None:
        self._parts = fidelity_parts(edl)
        self._known = set(self._parts)
        self._entries: dict[Part, tuple[Disposition, str]] = {}

    def put(self, category: str, ids: Iterable[str], disposition: Disposition, how: str) -> None:
        """File the parts ``(category, id)`` for each id under one disposition with one explanation."""
        for item in ids:
            part = (category, item)
            if part not in self._known:
                raise ToolError(
                    f"connector filed {category} {item}, which is not a part of this edit",
                    code="fidelity_unknown_part",
                )
            if part in self._entries:
                raise ToolError(
                    f"connector filed {category} {item} twice",
                    code="fidelity_duplicate_part",
                )
            self._entries[part] = (disposition, how)

    def pending(self, category: str | None = None) -> list[str]:
        """Ids of the parts not filed yet, optionally of one category."""
        return [
            pid
            for cat, pid in self._parts
            if (category is None or cat == category) and (cat, pid) not in self._entries
        ]

    def pending_parts(self) -> list[Part]:
        """Parts not filed yet."""
        return [p for p in self._parts if p not in self._entries]

    def put_rest(self, disposition: Disposition, how: str) -> None:
        """File every part not filed yet under one disposition."""
        for cat, pid in self.pending_parts():
            self.put(cat, [pid], disposition, how)

    def build(self) -> Fidelity:
        """The three lists. Raises ``ToolError`` when a part was never filed."""
        missing = self.pending_parts()
        if missing:
            listed = ", ".join(f"{c} {i}" for c, i in missing[:6])
            raise ToolError(
                f"connector left {len(missing)} part(s) of the edit unfiled: {listed}",
                code="fidelity_incomplete",
            )
        groups: dict[tuple[Disposition, str, str], list[str]] = {}
        for part in self._parts:
            disposition, how = self._entries[part]
            groups.setdefault((disposition, part[0], how), []).append(part[1])
        lines: dict[Disposition, list[str]] = {"kept": [], "approximated": [], "dropped": []}
        for (disposition, category, how), ids in groups.items():
            lines[disposition].append(f"{CATEGORY_LABELS[category]} {', '.join(ids)}: {how}")
        return Fidelity(
            kept=lines["kept"], approximated=lines["approximated"], dropped=lines["dropped"]
        )


def fidelity_index(fidelity: Fidelity) -> dict[Part, list[str]]:
    """Read fidelity lines back: each part with the lists it appears in (exactly one when the lists are sound)."""
    labels = sorted(CATEGORY_LABELS.items(), key=lambda kv: -len(kv[1]))
    found: dict[Part, list[str]] = {}
    for disposition, lines in (
        ("kept", fidelity.kept),
        ("approximated", fidelity.approximated),
        ("dropped", fidelity.dropped),
    ):
        for line in lines:
            head = line.split(": ", 1)[0]
            for category, label in labels:
                if head.startswith(label + " "):
                    for item in head[len(label) + 1 :].split(", "):
                        found.setdefault((category, item), []).append(disposition)
                    break
    return found


def _split_line(line: str) -> tuple[str, list[str], str] | None:
    head, sep, how = line.partition(": ")
    if not sep:
        return None
    for label in sorted(CATEGORY_LABELS.values(), key=len, reverse=True):
        if head.startswith(label + " "):
            return label, head[len(label) + 1 :].split(", "), how
    return None


def merge_lines(lines: Sequence[str], limit: int = 200) -> list[str]:
    """Fidelity lines for a tool result: lines that share an explanation become one line, and long id lists are cut.

    ``["segments v1, v2: x", "crops on v1: x"]`` becomes
    ``["segments v1, v2; crops on v1: x"]``. The full lines stay in
    ``export.json``.
    """
    groups: dict[str, list[tuple[str, list[str]]]] = {}
    plain: list[str] = []
    order: list[str] = []
    for line in lines:
        parts = _split_line(line)
        if parts is None:
            plain.append(line)
            continue
        label, ids, how = parts
        if how not in groups:
            groups[how] = []
            order.append(how)
        groups[how].append((label, ids))
    out: list[str] = []
    for how in order:
        entries = groups[how]
        if len(entries) == 1:
            label, ids = entries[0]
            out.append(compact_line(f"{label} {', '.join(ids)}: {how}", limit))
            continue
        heads = []
        for label, ids in entries:
            shown = (
                ", ".join(ids) if len(ids) <= 3 else f"{', '.join(ids[:2])} and {len(ids) - 2} more"
            )
            heads.append(f"{label} {shown}")
        text = f"{'; '.join(heads)}: {how}"
        if len(text) > limit:
            counted = "; ".join(f"{label} ({len(ids)})" for label, ids in entries)
            text = f"{counted}: {how}"
        out.append(text if len(text) <= limit else text[: limit - 3].rstrip() + "...")
    return out + [compact_line(p, limit) for p in plain]


def compact_line(line: str, limit: int = 160) -> str:
    """A fidelity line short enough for a tool result: a long id list becomes its first three ids and a count."""
    if len(line) <= limit:
        return line
    head, sep, how = line.partition(": ")
    for label in sorted(CATEGORY_LABELS.values(), key=len, reverse=True):
        if head.startswith(label + " "):
            ids = head[len(label) + 1 :].split(", ")
            if len(ids) > 3:
                head = f"{label} {', '.join(ids[:3])} and {len(ids) - 3} more"
            break
    out = f"{head}{sep}{how}"
    return out if len(out) <= limit else out[: limit - 3].rstrip() + "..."


# ---------------------------------------------------------------- files


def _open_read(path: Path, config: Config | None) -> BinaryIO:
    """``path`` opened to read: through ``config``'s read roots when given, else as a canonical real path.

    Either way no component, the file included, is followed when it is a
    symbolic link.
    """
    if config is not None:
        return config.open_read(path)
    return safefs.open_read(path)


def _digest(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path, config: Config | None = None) -> str:
    """sha256 of a file, read in 1 MiB blocks.

    With ``config`` the file must be inside its read roots. A symbolic link
    at the file or on the way to it is never followed.
    """
    with _open_read(path, config) as handle:
        return _digest(handle)


def exported_file(path: Path, role: str, config: Config) -> ExportedFile:
    """The record of one written file, with its hash and size, read through the configuration's roots."""
    with config.open_read(path) as handle:
        size = os.fstat(handle.fileno()).st_size
        digest = _digest(handle)
    return ExportedFile(
        path=config.display_path(path),
        sha256=digest,
        size_bytes=size,
        role=role,
    )


def media_url(path: Path, style: str) -> str:
    """A media reference: the absolute real path, or a ``file://`` URL when ``style`` is ``file_url``."""
    return path.as_uri() if style == "file_url" else str(path)


def write_bytes(
    path: Path, data: bytes, config: Config | None = None, *, overwrite: bool = True
) -> Path:
    """Write ``data`` at ``path`` by temporary file and rename, never through a link.

    With ``config`` (every C1 connector passes it) the path must be inside the
    write roots. Without one, ``path`` must be a canonical real path, as
    ``ExportRequest.out_dir`` is. A target that is a symbolic link or has
    more than one hard link is refused (code ``link_in_the_way``), and so is
    an existing target when ``overwrite`` is false (code ``exists``).
    Returns the path written.
    """
    if config is not None:
        return config.write_bytes(path, data, overwrite=overwrite)
    with safefs.open_write(path, overwrite=overwrite) as handle:
        handle.write(data)
    return path


def write_text(
    path: Path, text: str, config: Config | None = None, *, overwrite: bool = True
) -> Path:
    """Write UTF-8 text with ``\\n`` line ends through :func:`write_bytes`."""
    return write_bytes(path, text.encode("utf-8"), config, overwrite=overwrite)


def read_text(path: Path, config: Config | None = None) -> str:
    """The UTF-8 text of a file, read as :func:`sha256_file` reads; undecodable bytes become U+FFFD."""
    with _open_read(path, config) as handle:
        return handle.read().decode("utf-8", errors="replace")


# ---------------------------------------------------------------- media


@dataclass(frozen=True)
class MediaFile:
    """A file an export refers to, with the facts the writers need."""

    ref: str
    """The reference as the edit writes it."""
    path: Path
    """The real absolute path."""
    kind: str
    fps: Fraction | None
    frames: int | None
    width: int
    height: int
    duration_s: float | None
    sample_rate: int | None
    channels: int
    has_audio: bool
    hdr: bool

    @property
    def name(self) -> str:
        return self.path.name

    @classmethod
    def from_info(cls, ref: str, path: Path, info: MediaInfo) -> MediaFile:
        v = info.video
        fps = e.parse_fps(v.fps) if v is not None and v.fps else None
        frames = v.frames if v is not None else None
        if frames is None and fps is not None and info.duration_s is not None:
            frames = round(info.duration_s * fps)
        a = info.audio
        kind = info.kind
        return cls(
            ref=ref,
            path=path,
            kind=kind,
            fps=fps if kind == "video" else None,
            frames=frames if kind == "video" else None,
            width=v.width if v is not None else 0,
            height=v.height if v is not None else 0,
            duration_s=info.duration_s if info.duration_s is not None else None,
            sample_rate=a.sample_rate if a is not None else None,
            channels=a.channels if a is not None else 0,
            has_audio=a is not None,
            hdr=bool(v is not None and v.hdr),
        )


# ---------------------------------------------------------------- the plan


@dataclass(frozen=True)
class StoryPiece:
    """One item of the storyline track: a whole segment, or one constant-speed piece of a ramp."""

    segment: e.ClipSegment | e.StillSegment | e.CardSegment
    index: int
    count: int
    start: int
    """First timeline frame."""
    end: int
    """Exclusive end frame."""
    media: MediaFile | None
    src_in_frame: int
    """The source frame shown on the piece's first output frame (``edl.frame_map``); 0 for stills and cards."""
    speed: float
    """Constant playback rate of this piece, any ``duration`` fit applied; 1 for stills and cards."""
    crops: dict[str, tuple[Crop4, ...]]
    """Rendition id to the crop shown on each output frame of the piece (``edl.effective_crop``)."""

    @property
    def seg_id(self) -> str:
        return self.segment.id

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def name(self) -> str:
        return self.segment.id if self.count == 1 else f"{self.segment.id}_{self.index + 1}"

    def static_crop(self, rendition_id: str) -> Crop4 | None:
        """The crop when it does not move over the piece, else ``None``."""
        crops = self.crops.get(rendition_id, ())
        if not crops:
            return None
        first = crops[0]
        return first if all(c == first for c in crops) else None


@dataclass(frozen=True)
class TransitionItem:
    """A transition at a cut, in frames."""

    index: int
    kind: str
    into: str
    cut: int
    before: int
    after: int
    color: str
    degrees: float | None


@dataclass(frozen=True)
class OverlayItem:
    """An overlay with resolved frames and the track above the storyline it sits on (0 is V2)."""

    index: int
    label: str
    overlay: e.ImageOverlay | e.ClipOverlay | e.TextOverlay
    start: int
    end: int
    lane: int
    media: MediaFile | None
    src_in_frame: int
    fade_in: int
    fade_out: int


@dataclass(frozen=True)
class AudioItem:
    """A placed piece of sound on one bus."""

    bus: str
    lane: int
    start: int
    end: int
    media: MediaFile
    src_in_s: float
    """Seconds into the file at the item's first frame."""
    src_in_frame: int | None
    """For a clip's own sound: the source video frame at the first frame."""
    speed: float
    label: str


@dataclass
class ExportPlan:
    """An edit laid on its output frame grid, ready for a timeline writer."""

    edl: e.Edl
    lay: e.Layout
    fps: Fraction
    renditions: list[e.Rendition]
    sources: dict[str, MediaFile]
    pieces: list[StoryPiece]
    transitions: list[TransitionItem]
    overlays: list[OverlayItem]
    overlay_problems: dict[str, str]
    audio: list[AudioItem]
    audio_problems: dict[str, str]
    cues: list[e.Cue]
    cue_notes: list[str]
    files: dict[str, MediaFile] = field(default_factory=dict)
    beat_note: str | None = None

    @property
    def total(self) -> int:
        return self.lay.total_frames

    def pieces_of(self, segment_id: str) -> list[StoryPiece]:
        return [p for p in self.pieces if p.seg_id == segment_id]

    def transition_into(self, segment_id: str) -> TransitionItem | None:
        found = None
        for tr in self.transitions:
            if tr.into == segment_id:
                found = tr
        return found

    def hdr_sources(self) -> list[str]:
        return sorted(sid for sid, mf in self.sources.items() if mf.hdr)


def card_ground(card: e.CardSegment, edl: e.Edl, pack: PackBundle | None) -> str:
    """A card's ground color: its own, else the pack's ``ground``, else the timeline background."""
    if card.ground:
        return card.ground.upper()
    if pack is not None and "ground" in pack.pack.brand.colors:
        return pack.pack.brand.colors["ground"].upper()
    return edl.timeline.background.upper()


class _Times:
    """Resolves times and anchors on one edit, loading the music's beats only when an anchor needs them."""

    def __init__(self, edl: e.Edl, lay: e.Layout, config: Config, pack: PackBundle | None):
        self.edl, self.lay, self.config, self.pack = edl, lay, config, pack
        self.cue_starts = [c.from_ for c in edl.captions.cues] if edl.captions else []
        self._beats: list[float] | None = None
        self._tried = False
        self.beat_note: str | None = None

    def beats(self) -> list[float] | None:
        if self._tried:
            return self._beats
        self._tried = True
        music = self.edl.audio.music
        if music is None:
            return None
        try:
            from cutscene.core.beats import beat_grid
            from cutscene.core.render.plan import timeline_beat_times

            track = resolve_asset(music.file, self.config, self.pack)
            grid = beat_grid(track, config=self.config)
            self._beats = timeline_beat_times(self.edl, grid, self.lay, cue_starts=self.cue_starts)
        except ImportError as exc:
            self.beat_note = f"no beat grid for the music: {exc}"
        except (CutsceneError, e.AnchorError) as exc:
            self.beat_note = f"no beat grid for the music: {getattr(exc, 'message', exc)}"
        return self._beats

    def resolve(self, ref: float | int | str) -> float:
        """Seconds on the timeline. Raises ``edl.AnchorError``."""
        beats = self.beats() if isinstance(ref, str) and "beat:" in ref else None
        return e.resolve_time(ref, self.lay, beats=beats, cue_starts=self.cue_starts)

    def frame(self, ref: float | int | str) -> int:
        return min(
            max(e.seconds_to_frame(self.resolve(ref), self.lay.fps), 0), self.lay.total_frames
        )


def snapped_cues(edl: e.Edl, lay: e.Layout) -> tuple[list[e.Cue], list[str]]:
    """The caption cues with both times on the output frame grid, clamped to the timeline.

    A cue that covers no output frame is left out and named in the notes.
    """
    if edl.captions is None:
        return [], []
    fps, total = lay.fps, lay.total_frames
    cues: list[e.Cue] = []
    notes: list[str] = []
    for i, cue in enumerate(edl.captions.cues):
        start = min(max(e.seconds_to_frame(cue.from_, fps), 0), total)
        end = min(max(e.seconds_to_frame(cue.to, fps), 0), total)
        if end <= start:
            notes.append(f"caption cue {i} covers no output frame and is left out")
            continue
        cues.append(
            e.Cue.model_validate(
                {
                    "from": e.frame_to_seconds(start, fps),
                    "to": e.frame_to_seconds(end, fps),
                    "text": cue.text,
                    "emphasis": list(cue.emphasis),
                }
            )
        )
    return cues, notes


def _file_facts(ref: str, config: Config, pack: PackBundle | None) -> MediaFile:
    from cutscene.core.probe import probe_file

    path = resolve_asset(ref, config, pack)
    return MediaFile.from_info(ref, path, probe_file(path, config=config))


def build_plan(request: ExportRequest) -> ExportPlan:
    """Lay the request's edit on its output frame grid for a timeline writer.

    ``request.media`` supplies the facts of every source; other files (music,
    sound effects, beds, a voice file, overlay images) are probed here.
    Raises ``NotFound`` when a source has no probe facts.
    """
    edl, config, pack = request.edl, request.config, request.pack
    lay = e.layout(edl)
    fps = lay.fps
    renditions = edl.output_renditions()
    sources: dict[str, MediaFile] = {}
    for sid, src in edl.sources.items():
        info = request.media.get(sid)
        if info is None:
            raise NotFound(
                f"source {sid!r} has no probe facts",
                fix="probe every source first (cutscene.core.probe.media_for_edl)",
                details={"path": f"/sources/{sid}"},
            )
        sources[sid] = MediaFile.from_info(src.path, resolve_asset(src.path, config, pack), info)

    pieces = _story(edl, lay, sources, renditions)
    transitions = _transitions(edl, lay)
    times = _Times(edl, lay, config, pack)
    files: dict[str, MediaFile] = {}

    def facts(ref: str) -> MediaFile:
        if ref not in files:
            files[ref] = _file_facts(ref, config, pack)
        return files[ref]

    overlays, overlay_problems = _overlays(edl, times, sources, facts)
    audio, audio_problems = _audio(edl, lay, times, pieces, overlays, sources, facts, pack)
    cues, cue_notes = snapped_cues(edl, lay)
    return ExportPlan(
        edl=edl,
        lay=lay,
        fps=fps,
        renditions=renditions,
        sources=sources,
        pieces=pieces,
        transitions=transitions,
        overlays=overlays,
        overlay_problems=overlay_problems,
        audio=audio,
        audio_problems=audio_problems,
        cues=cues,
        cue_notes=cue_notes,
        files=files,
        beat_note=times.beat_note,
    )


def _story(
    edl: e.Edl, lay: e.Layout, sources: Mapping[str, MediaFile], renditions: Sequence[e.Rendition]
) -> list[StoryPiece]:
    fps = lay.fps
    out: list[StoryPiece] = []
    for seg, span in zip(edl.video, lay.spans, strict=True):
        if span.frames <= 0:
            continue
        if isinstance(seg, e.CardSegment):
            out.append(
                StoryPiece(seg, 0, 1, span.start_frame, span.end_frame, None, 0, 1.0, crops={})
            )
            continue
        mf = sources[seg.source]
        if isinstance(seg, e.StillSegment):
            n = span.frames
            keyed = _keyed_crop(edl, seg)
            positions = [(j / (n - 1)) if (keyed and n > 1) else 0.0 for j in range(n)]
            crops = {
                r.id: tuple(
                    e.effective_crop(edl, seg, r, p, mf.width, mf.height) for p in positions
                )
                for r in renditions
            }
            out.append(StoryPiece(seg, 0, 1, span.start_frame, span.end_frame, mf, 0, 1.0, crops))
            continue
        assert mf.fps is not None
        fmap = e.frame_map(
            seg,
            out_frames=span.frames,
            timeline_fps=fps,
            source_fps=mf.fps,
            source_frames=mf.frames,
        )
        span_s = seg.out - seg.in_
        keyed = _keyed_crop(edl, seg)
        src_fps = float(mf.fps)

        positions = [_clip_position(i, src_fps, seg.in_, span_s, keyed) for i in fmap]
        all_crops = {
            r.id: [e.effective_crop(edl, seg, r, p, mf.width, mf.height) for p in positions]
            for r in renditions
        }
        speed_parts = e.speed_pieces(seg)
        bounds = [span.start_frame]
        elapsed = 0.0
        for k, sp in enumerate(speed_parts):
            elapsed += sp.duration_s
            if k == len(speed_parts) - 1:
                b = span.end_frame
            else:
                share = elapsed / span.natural_s if span.natural_s > 0 else 1.0
                b = span.start_frame + round(share * span.frames)
                b = min(max(b, bounds[-1]), span.end_frame)
            bounds.append(b)
        kept = [
            (sp, bounds[k], bounds[k + 1])
            for k, sp in enumerate(speed_parts)
            if bounds[k + 1] > bounds[k]
        ]
        for idx, (sp, b0, b1) in enumerate(kept):
            j0, j1 = b0 - span.start_frame, b1 - span.start_frame
            out.append(
                StoryPiece(
                    seg,
                    idx,
                    len(kept),
                    b0,
                    b1,
                    mf,
                    fmap[j0],
                    sp.speed,
                    {rid: tuple(c[j0:j1]) for rid, c in all_crops.items()},
                )
            )
    return out


def _clip_position(frame: int, src_fps: float, in_s: float, span_s: float, keyed: bool) -> float:
    """The crop position the renderer uses for a source frame: how far it is through the span, 0 for a fixed crop."""
    if not keyed or span_s <= 0:
        return 0.0
    return min(max((frame / src_fps - in_s) / span_s, 0.0), 1.0)


def _keyed_crop(edl: e.Edl, seg: e.ClipSegment | e.StillSegment) -> bool:
    values: list[Any] = [seg.crop]
    values.extend(r.crops.get(seg.id) for r in edl.output_renditions())
    return any(isinstance(v, list) and bool(v) and isinstance(v[0], (list, tuple)) for v in values)


def _transitions(edl: e.Edl, lay: e.Layout) -> list[TransitionItem]:
    fps = lay.fps
    first = edl.video[0].id
    out: list[TransitionItem] = []
    for i, tr in enumerate(edl.transitions):
        if tr.kind == "cut":
            continue
        if tr.into == "end":
            cut = lay.total_frames
        else:
            cut = lay.span(tr.into).start_frame
        color = edl.timeline.background.upper()
        degrees: float | None = None
        if isinstance(tr, e.DipTransition):
            color = (tr.color or edl.timeline.background).upper()
            whole = max(e.seconds_to_frame(tr.duration, fps), 1)
            if tr.into == first:
                before, after = 0, whole
            elif tr.into == "end":
                before, after = whole, 0
            else:
                before, after = e.transition_frames(tr.duration, fps)
        else:
            assert isinstance(tr, (e.DissolveTransition, e.SpinTransition))
            before, after = e.transition_frames(tr.duration, fps)
            if isinstance(tr, e.SpinTransition):
                degrees = tr.degrees
        out.append(TransitionItem(i, tr.kind, tr.into, cut, before, after, color, degrees))
    return out


def _fade_frames(fade_in: float, fade_out: float, fps: Fraction, length: int) -> tuple[int, int]:
    fi = e.seconds_to_frame(fade_in, fps) if fade_in > 0 else 0
    fo = e.seconds_to_frame(fade_out, fps) if fade_out > 0 else 0
    if fi + fo > length and fi + fo > 0:
        fi_new = math.floor(length * fi / (fi + fo))
        fo = length - fi_new if fo else 0
        fi = fi_new
    return fi, fo


def _overlays(
    edl: e.Edl,
    times: _Times,
    sources: Mapping[str, MediaFile],
    facts: Any,
) -> tuple[list[OverlayItem], dict[str, str]]:
    fps = times.lay.fps
    placed: list[OverlayItem] = []
    problems: dict[str, str] = {}
    for i, ov in enumerate(edl.overlays):
        label = overlay_label(i, ov)
        try:
            start, end = times.frame(ov.from_), times.frame(ov.to)
        except e.AnchorError as exc:
            problems[label] = f"its times do not resolve: {exc.message}"
            continue
        if end <= start:
            problems[label] = "it covers no output frame"
            continue
        media: MediaFile | None = None
        src_in = 0
        if isinstance(ov, e.ClipOverlay):
            media = sources[ov.source]
            if media.fps is None:
                problems[label] = f"source {ov.source} has no frame rate"
                continue
            src_in = e.snap_source_frame(ov.in_, media.fps)
        elif isinstance(ov, e.ImageOverlay):
            try:
                media = facts(ov.image)
            except CutsceneError as exc:
                problems[label] = f"its image does not load: {exc.message}"
                continue
        fade_in, fade_out = _fade_frames(ov.fade_in, ov.fade_out, fps, end - start)
        lane = 0
        for prior in placed:
            if prior.start < end and start < prior.end:
                lane = max(lane, prior.lane + 1)
        if lane == 0:
            lane = _lowest_free_lane(placed, start, end)
        placed.append(OverlayItem(i, label, ov, start, end, lane, media, src_in, fade_in, fade_out))
    return placed, problems


def _lowest_free_lane(placed: Sequence[OverlayItem], start: int, end: int) -> int:
    lane = 0
    while any(p.lane == lane and p.start < end and start < p.end for p in placed):
        lane += 1
    return lane


def _pack_lanes(items: list[AudioItem]) -> list[AudioItem]:
    """Give each item the lowest lane of its bus where it overlaps nothing."""
    out: list[AudioItem] = []
    ends: dict[str, list[int]] = {}
    for item in sorted(items, key=lambda a: (AUDIO_BUSES.index(a.bus), a.start, a.end)):
        lanes = ends.setdefault(item.bus, [])
        lane = next((k for k, last in enumerate(lanes) if last <= item.start), len(lanes))
        if lane == len(lanes):
            lanes.append(item.end)
        else:
            lanes[lane] = item.end
        out.append(
            AudioItem(
                item.bus,
                lane,
                item.start,
                item.end,
                item.media,
                item.src_in_s,
                item.src_in_frame,
                item.speed,
                item.label,
            )
        )
    return out


def _bed_items(
    bus: str,
    label: str,
    mf: MediaFile,
    *,
    file_in: float,
    start_s: float,
    end_frame: int,
    loop: bool,
    fps: Fraction,
    total: int,
) -> list[AudioItem]:
    offset = file_in
    if start_s < 0:
        offset += -start_s
        start_s = 0.0
    pos = min(max(e.seconds_to_frame(start_s, fps), 0), total)
    end = min(max(end_frame, 0), total)
    dur = mf.duration_s or 0.0
    items: list[AudioItem] = []
    if dur <= 0:
        return items
    guard = 0
    while pos < end and guard < 100000:
        guard += 1
        avail = dur - offset
        n = min(end - pos, math.floor(avail * float(fps) + 1e-9)) if avail > 0 else 0
        if n <= 0:
            if not loop or offset == 0.0:
                break
            offset = 0.0
            continue
        items.append(AudioItem(bus, 0, pos, pos + n, mf, offset, None, 1.0, label))
        pos += n
        if not loop:
            break
        offset = 0.0
    return items


def _audio(
    edl: e.Edl,
    lay: e.Layout,
    times: _Times,
    pieces: Sequence[StoryPiece],
    overlays: Sequence[OverlayItem],
    sources: Mapping[str, MediaFile],
    facts: Any,
    pack: PackBundle | None,
) -> tuple[list[AudioItem], dict[str, str]]:
    fps, total = lay.fps, lay.total_frames
    audio = edl.audio
    items: list[AudioItem] = []
    problems: dict[str, str] = {}

    def load(bus: str, ref: str) -> MediaFile | None:
        try:
            mf: MediaFile = facts(ref)
        except CutsceneError as exc:
            problems[bus] = f"{ref} does not load: {exc.message}"
            return None
        if not mf.has_audio:
            problems[bus] = f"{ref} has no audio stream"
            return None
        return mf

    def when(bus: str, ref: float | int | str) -> float | None:
        try:
            return times.resolve(ref)
        except e.AnchorError as exc:
            problems[bus] = f"a time does not resolve: {exc.message}"
            return None

    for piece in pieces:
        seg = piece.segment
        if not isinstance(seg, e.ClipSegment) or piece.media is None:
            continue
        bus = e.clip_audio_bus(seg)
        if bus == "none" or (bus == "voice" and audio.voice.file):
            continue
        if not piece.media.has_audio:
            continue
        assert piece.media.fps is not None
        items.append(
            AudioItem(
                bus,
                0,
                piece.start,
                piece.end,
                piece.media,
                piece.src_in_frame / float(piece.media.fps),
                piece.src_in_frame,
                piece.speed,
                piece.name,
            )
        )
    if audio.voice.file:
        mf = load("voice", audio.voice.file)
        start = when("voice", audio.voice.start)
        if mf is not None and start is not None:
            items.extend(
                _bed_items(
                    "voice",
                    "voice",
                    mf,
                    file_in=audio.voice.in_,
                    start_s=start,
                    end_frame=total,
                    loop=False,
                    fps=fps,
                    total=total,
                )
            )
    for ov_item in overlays:
        ov = ov_item.overlay
        if isinstance(ov, e.ClipOverlay) and ov.audio == "ambience":
            mf_src = sources[ov.source]
            if mf_src.has_audio and mf_src.fps is not None:
                items.append(
                    AudioItem(
                        "ambience",
                        0,
                        ov_item.start,
                        ov_item.end,
                        mf_src,
                        ov_item.src_in_frame / float(mf_src.fps),
                        ov_item.src_in_frame,
                        ov.speed,
                        ov_item.label,
                    )
                )
    for i, bed in enumerate(audio.ambience):
        mf = load("ambience", bed.file)
        start = when("ambience", bed.start)
        end = when("ambience", bed.end)
        if mf is None or start is None or end is None:
            continue
        items.extend(
            _bed_items(
                "ambience",
                f"ambience{i}",
                mf,
                file_in=bed.in_,
                start_s=start,
                end_frame=e.seconds_to_frame(end, fps),
                loop=bed.loop,
                fps=fps,
                total=total,
            )
        )
    if audio.music is not None:
        music = audio.music
        mf = load("music", music.file)
        start = when("music", music.start)
        end = when("music", music.end)
        if mf is not None and start is not None and end is not None:
            items.extend(
                _bed_items(
                    "music",
                    "music",
                    mf,
                    file_in=music.in_,
                    start_s=start,
                    end_frame=e.seconds_to_frame(end, fps),
                    loop=music.loop,
                    fps=fps,
                    total=total,
                )
            )
    for i, sfx in enumerate(audio.sfx):
        mf = load("sfx", sfx.file)
        at = when("sfx", sfx.at)
        if mf is None or at is None:
            continue
        entry = None
        if sfx.file.startswith("pack:") and pack is not None:
            entry = pack.asset(sfx.file[len("pack:") :])
        hit = (
            sfx.hit_s
            if sfx.hit_s is not None
            else (entry.hit_s if entry is not None and entry.hit_s is not None else 0.0)
        )
        t0 = at - hit
        offset = max(0.0, -t0)
        start_f = min(max(e.seconds_to_frame(max(t0, 0.0), fps), 0), total)
        n = math.floor(((mf.duration_s or 0.0) - offset) * float(fps) + 1e-9)
        end_f = min(start_f + max(n, 0), total)
        if end_f > start_f:
            items.append(AudioItem("sfx", 0, start_f, end_f, mf, offset, None, 1.0, f"sfx{i}"))
    return _pack_lanes(items), problems


# ---------------------------------------------------------------- looks as LUT files


@dataclass(frozen=True)
class LutOutcome:
    """What happened to one look: the LUT written beside the timeline, or why none was."""

    path: Path | None
    how: str


def lut_file_name(name: str, look_id: str) -> str:
    """The file a look's LUT is written to: ``<name>_<look id>.cube``."""
    return f"{name}_{look_id}.cube"


def lut_plan(edl: e.Edl) -> dict[str, str | None]:
    """For each look: ``copy`` (its LUT file as is), ``bake`` (its color filters, after any LUT, into a new LUT) or ``None``."""
    out: dict[str, str | None] = {}
    for look_id, look in edl.looks.items():
        color = [f for f in look.filters if f.name not in SPATIAL_FILTERS]
        if color:
            out[look_id] = "bake"
        elif look.lut:
            out[look_id] = "copy"
        else:
            out[look_id] = None
    return out


def bake_cube(
    look: e.Look, *, config: Config, pack: PackBundle | None, size: int = LUT_SIZE, title: str = ""
) -> str:
    """A look's color part as the text of a ``.cube`` 3D LUT with ``size`` points per axis.

    A grid of colors goes through ``cutscene.core.looks.apply_look``, the same
    filters the renderer applies (the LUT first, then the color filters), and
    each graded color becomes one LUT entry, red fastest. Filters in
    :data:`SPATIAL_FILTERS` are left out, because a 3D LUT maps each color on
    its own. The grid goes through ffmpeg as 8-bit RGB, so an entry can be
    off by the 8-bit rounding of its grid color (up to half a level) plus the
    filters' own rounding. Measured on Nov 24, 2026 at 33 points: an identity
    ``colorbalance`` gives at most 0.5 levels of 255 (mean 0.24), and an
    identity ``eq``, which works in YUV, at most 2.5 levels (mean 0.53).
    """
    import numpy as np
    from PIL import Image

    from cutscene.core.looks import apply_look

    n = size
    idx = np.arange(n**3)
    grid = np.stack([idx % n, (idx // n) % n, idx // (n * n)], axis=1).astype(np.float64)
    values = np.rint(grid * 255.0 / (n - 1)).astype(np.uint8)
    width, height = n * n + (n * n) % 2, n + n % 2
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:n, : n * n] = values.reshape(n, n * n, 3)
    color_look = look.model_copy(
        update={"filters": [f for f in look.filters if f.name not in SPATIAL_FILTERS]}
    )
    graded = apply_look(Image.fromarray(canvas, "RGB"), color_look, config=config, pack=pack)
    out = np.asarray(graded.convert("RGB"), dtype=np.float64)[:n, : n * n].reshape(-1, 3) / 255.0
    lines = []
    if title:
        lines.append(f'TITLE "{title}"')
    lines += [f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in out]
    return "\n".join(lines) + "\n"


def write_luts(
    edl: e.Edl,
    *,
    config: Config,
    pack: PackBundle | None,
    out_dir: Path,
    name: str,
    overwrite: bool = True,
) -> dict[str, LutOutcome]:
    """Write each look's LUT beside the timeline and say for each look what was written.

    A look with only a LUT gets a copy of that file, read through the
    configuration's read roots (a pack's LUT may sit in a pack that ships
    with cutscene). A look with color filters gets a baked LUT
    (:func:`bake_cube`). Every LUT is written with ``config.write_bytes``, so
    a link at the target is refused, never followed, and an existing target
    is refused when ``overwrite`` is false. Spatial filters are named as left
    out. A look whose LUT cannot be made keeps ``path`` ``None`` and the
    reason in ``how``.
    """
    out: dict[str, LutOutcome] = {}
    for look_id, mode in lut_plan(edl).items():
        look = edl.looks[look_id]
        spatial = sorted({f.name for f in look.filters if f.name in SPATIAL_FILTERS})
        extra = f" without {', '.join(spatial)}, which a LUT cannot hold" if spatial else ""
        target = out_dir / lut_file_name(name, look_id)
        if mode is None:
            if spatial:
                verb = "changes" if len(spatial) == 1 else "change"
                why = f"not written: {', '.join(spatial)} {verb} pixels by position, which a LUT cannot hold"
            else:
                why = "not written: the look has no LUT and no color filter, so it leaves color as it is"
            out[look_id] = LutOutcome(None, why)
            continue
        try:
            if mode == "copy":
                assert look.lut is not None
                source = resolve_asset(look.lut, config, pack)
                data = config.read_bytes(source, builtin_packs=look.lut.startswith("pack:"))
                how = "its LUT copied beside the timeline"
            else:
                data = bake_cube(look, config=config, pack=pack, title=look_id).encode("utf-8")
                how = "baked into a .cube LUT beside the timeline"
        except (CutsceneError, OSError) as exc:
            message = exc.message if isinstance(exc, CutsceneError) else str(exc)
            out[look_id] = LutOutcome(None, f"not written: {message}")
            continue
        # A link, a hard link or (without overwrite) a file where the LUT goes
        # refuses the whole export; it is not a property of the look.
        write_bytes(target, data, config, overwrite=overwrite)
        out[look_id] = LutOutcome(target, how + extra)
    return out


def read_cube_size(path: Path, config: Config | None = None) -> tuple[int, int]:
    """``(LUT_3D_SIZE, entry count)`` of a ``.cube`` file. Raises ``InvalidInput`` when it is not one.

    The file is read as :func:`read_text` reads: through ``config``'s read
    roots when given, never through a link.
    """
    size = 0
    entries = 0
    number = re.compile(r"^-?\d")
    for line in read_text(path, config).splitlines():
        text = line.strip()
        if text.startswith("LUT_3D_SIZE"):
            size = int(text.split()[1])
        elif number.match(text):
            entries += 1
    if size <= 0:
        raise InvalidInput(f"{path.name} has no LUT_3D_SIZE line")
    return size, entries

"""edl/1: the edit decision list an agent writes and the renderer reads.

This module holds the Pydantic models for the format, the JSON Schema export,
and the time and geometry rules every other module must share. The validator,
the renderer, the caption and overlay code, the audio graph, the connectors and
the checks all call the helpers here, so a cut lands on the same frame
everywhere.

Units
    Times are seconds as decimals. Positions inside a segment run from 0 to 1.
    Crops are ``[x, y, w, h]`` in source pixels in display orientation (after
    rotation metadata), each an even whole number because the pipeline is
    4:2:0. Overlay positions are master pixels. Gain is dB. Colors are
    ``#RRGGBB``. Frame rates are rationals written ``"30000/1001"``.

Freeze rule
    edl/1 freezes at the v0.1.0 tag. Until then a rendering field stays in
    this module only if the renderer implements it and a fixture renders it.
    A field that lacks either is deleted here, not refused at run time, and
    comes back as edl/1.x together with its renderer support. :data:`FEATURES`
    names every optional rendering feature and :func:`features_used` reports
    which of them a document uses; ``tests/test_freeze.py`` holds the gate.
    ``reason``, ``quote``, ``title`` and ``notes`` are notes for people, not
    rendering fields.

Paths
    A relative path resolves against the project folder (``Config.base_dir``),
    not against the folder that holds the edit list. ``pack:<path>`` resolves
    inside the context pack named by the top-level ``pack`` key.

Time model
    The file holds seconds. The renderer maps every time to the output frame
    grid with :func:`seconds_to_frame`, which rounds half to even on the
    decimal value as written (``0.55`` at 30 fps is frame 16, not 17).
    :func:`layout` gives every segment its first and last output frame: a
    segment's boundaries are the cumulative durations snapped to the grid, so
    rounding never accumulates from one segment to the next.

Positions
    Inside a clip, a position is a fraction of the source span from ``in`` to
    ``out``: 0.25 is a quarter of the way through the action, whatever the
    speed. Inside a still, a card or an overlay it is a fraction of the time on
    screen.

Speed
    ``speed`` is a number or a list of ``[position, speed]`` keyframes. Speed
    is linear between keyframes and held outside them. Slow motion repeats
    source frames and fast motion drops them; nothing is interpolated.
    :func:`frame_map` is the one definition of which source frame each output
    frame shows.

Cuts
    ``cut:k`` is the output time where the segment at zero-based index ``k``
    starts. ``cut:0`` is the start of the timeline and ``cut:n`` (``n``
    segments) is its end.

Transitions
    A transition never changes the timeline's length or any segment's start.
    A dissolve or a spin of ``duration`` seconds is centered on its cut: the
    outgoing segment plays past its out point and the incoming one starts
    before its in point, each by half the duration, so both need that much
    extra source (a still or a card needs none). A dip fades the outgoing
    picture to a color over the first half and the incoming picture up from it
    over the second half, and needs no extra source.

Renditions
    Graphics (overlays, captions, cards) are placed in master pixels. Each
    rendition shows a centered window of the master canvas with the
    rendition's shape, scaled to the rendition's size; :func:`graphics_map`
    gives the mapping. The picture under the graphics follows the rendition's
    ``reframe`` rule. :func:`effective_crop` is the one definition of the
    source rectangle a rendition shows for a segment: the rendition's override
    or the segment's crop, reshaped for the rendition, punched in by ``zoom``
    and snapped to even whole pixels with :func:`snap_crop`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from pydantic import Field, StringConstraints, ValidationError

from cutscene.errors import InvalidInput
from cutscene.schemas.base import (
    AssetPath,
    Fraction01,
    HexColor,
    Id,
    Model,
    RationalStr,
    RenditionId,
    Sha256,
    json_schema_document,
    pointer,
    unit,
)
from cutscene.schemas.issues import fit_issue, issues_from_error
from cutscene.schemas.validation import Issue

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "ANCHOR_PATTERN",
    "FEATURES",
    "LOOK_FILTERS",
    "SCHEMA_ID",
    "AmbienceBed",
    "Anchor",
    "AnchorError",
    "Audio",
    "Captions",
    "CardSegment",
    "ClipOverlay",
    "ClipSegment",
    "Crop",
    "CropKey",
    "Cue",
    "CutTransition",
    "DipTransition",
    "DissolveTransition",
    "Duck",
    "Edl",
    "GraphicsMap",
    "ImageOverlay",
    "Layout",
    "Look",
    "LookFilter",
    "Master",
    "MusicBed",
    "Overlay",
    "Rect",
    "Rendition",
    "Segment",
    "SegmentSpan",
    "SfxEvent",
    "Source",
    "SpeedKey",
    "SpeedPiece",
    "SpinTransition",
    "StillSegment",
    "TextOverlay",
    "TimeRef",
    "Timeline",
    "Transition",
    "VoiceBus",
    "apply_zoom",
    "clip_audio_bus",
    "clip_duration",
    "crop_at",
    "default_crop",
    "edl_json_schema",
    "edl_sha256",
    "effective_crop",
    "even_round",
    "features_used",
    "format_fps",
    "frame_map",
    "frame_to_seconds",
    "graphics_map",
    "layout",
    "load_edl",
    "natural_duration",
    "natural_time",
    "output_to_source",
    "parse_anchor",
    "parse_fps",
    "reframe_crop",
    "resolve_time",
    "round_half_even",
    "schema_issues",
    "seconds_to_frame",
    "segment_duration",
    "slowest_speed",
    "snap_crop",
    "snap_source_frame",
    "source_offset",
    "source_to_output",
    "speed_keys",
    "speed_pieces",
    "speed_scale",
    "timeline_beats",
    "to_fraction",
    "transition_frames",
]

SCHEMA_ID = "edl/1"

LOOK_FILTERS: tuple[str, ...] = (
    "eq",
    "curves",
    "colorbalance",
    "colortemperature",
    "hue",
    "vibrance",
    "unsharp",
    "vignette",
    "noise",
    "gblur",
)
"""ffmpeg filters a look may use. A LUT goes in the look's ``lut`` field, which the renderer applies with ``lut3d``."""

ANCHOR_PATTERN = (
    r"^(?:(?:cut|beat|caption):(?:0|[1-9][0-9]{0,5})|segment:[A-Za-z][A-Za-z0-9_]{0,63}|start|end)"
    r"(?:[+-][0-9]{1,5}(?:\.[0-9]{1,6})?)?$"
)
"""An event on the timeline with an optional offset in seconds: ``cut:3``, ``segment:v4+0.5``, ``beat:8``, ``caption:2-0.1``, ``start``, ``end-1.5``."""

# ---------------------------------------------------------------- value types

_NonNeg = Annotated[float, Field(ge=0.0)]
_Pos = Annotated[float, Field(gt=0.0)]
_SpeedValue = Annotated[float, Field(ge=0.05, le=20.0)]
_GainDb = Annotated[float, Field(ge=-60.0, le=24.0)]
_Dim = Annotated[int, Field(ge=16, le=8192, multiple_of=2)]

_EvenPx = Annotated[int, Field(ge=0, le=16384, multiple_of=2)]
_EvenSize = Annotated[int, Field(ge=2, le=16384, multiple_of=2)]

Crop = tuple[_EvenPx, _EvenPx, _EvenSize, _EvenSize]
"""``[x, y, w, h]`` in source pixels in display orientation. Every value is an even whole number (rule ``crop_even_for_420``)."""

SpeedKey = tuple[Fraction01, _SpeedValue]
"""``[position, speed]``: the playback rate at a position from 0 to 1 of the source span."""

CropKey = tuple[Fraction01, Crop]
"""``[position, [x, y, w, h]]``: the crop at a position from 0 to 1."""

AnchorStr = Annotated[str, StringConstraints(pattern=ANCHOR_PATTERN)]

TimeRef = _NonNeg | AnchorStr
"""An output time: seconds from the start of the timeline, or an anchor string."""

_ArgName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
_ArgText = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.+\-*/() ]{1,200}$")]
_PackName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]
_ShortText = Annotated[str, StringConstraints(max_length=500)]

LookFilterName = Literal[
    "eq",
    "curves",
    "colorbalance",
    "colortemperature",
    "hue",
    "vibrance",
    "unsharp",
    "vignette",
    "noise",
    "gblur",
]

ReframeRule = Literal["keep_crop_center", "crop_master"]

_SECONDS = unit("seconds")
_PIXELS = unit("pixels")
_DB = unit("dB")
_RATIO = unit("ratio")
_NONE = unit("none")
_TEXT = unit("text")
_ID = unit("id")
_PATH = unit("path")
_COLOR = unit("hex color")
_ENUM = unit("enum")
_BOOL = unit("boolean")
_TIME = unit("seconds or anchor")


# ---------------------------------------------------------------- timeline and renditions


class Timeline(Model):
    """The master canvas and frame rate. Every time in the file is laid on this frame grid."""

    fps: RationalStr = Field(
        description="Frame rate as a rational, numerator/denominator. NTSC rates stay exact: 30000/1001, 24000/1001.",
        examples=["30/1"],
        json_schema_extra=unit("frames per second"),
    )
    width: _Dim = Field(
        description="Master width in pixels. Even, from 16 to 8192.",
        examples=[1080],
        json_schema_extra=_PIXELS,
    )
    height: _Dim = Field(
        description="Master height in pixels. Even, from 16 to 8192.",
        examples=[1920],
        json_schema_extra=_PIXELS,
    )
    background: HexColor = Field(
        default="#000000",
        description="Color behind the picture: the ground of a plain card and the color a dip fades to by default.",
        examples=["#000000"],
        json_schema_extra=_COLOR,
    )

    @property
    def rate(self) -> Fraction:
        """The frame rate as an exact fraction."""
        return parse_fps(self.fps)

    @property
    def aspect(self) -> Fraction:
        """Width over height of the master canvas."""
        return Fraction(self.width, self.height)


class Rendition(Model):
    """One output size made from the same edit."""

    id: RenditionId = Field(
        description="Name of this output, used in file names and in receipts.",
        examples=["4x5"],
        json_schema_extra=_ID,
    )
    width: _Dim = Field(
        description="Output width in pixels. Even.", examples=[1080], json_schema_extra=_PIXELS
    )
    height: _Dim = Field(
        description="Output height in pixels. Even.", examples=[1350], json_schema_extra=_PIXELS
    )
    reframe: ReframeRule = Field(
        default="keep_crop_center",
        description=(
            "How the picture is fitted when this shape differs from the master. "
            "keep_crop_center: each segment's crop keeps its center and is widened or tightened in the source to this shape, "
            "so the rendition shows more of the source where there is room. "
            "crop_master: a centered window of the master picture. "
            "Graphics always use the centered window of the master canvas."
        ),
        examples=["keep_crop_center"],
        json_schema_extra=_ENUM,
    )
    crops: dict[Id, Crop | list[CropKey]] = Field(
        default_factory=dict,
        description="Crop overrides for this rendition, by segment id. Each replaces what the reframe rule would compute for that segment. Even whole numbers.",
        examples=[{"v3": [420, 0, 864, 1080]}],
        json_schema_extra=_PIXELS,
    )


class Source(Model):
    """One footage file, named so segments can refer to it by id."""

    path: AssetPath = Field(
        description="Path of the file, relative to the project folder or absolute. Must be inside an allowed root.",
        examples=["footage/interview_01.mov"],
        json_schema_extra=_PATH,
    )
    sha256: Sha256 | None = Field(
        default=None,
        description="The file's sha256 as probe reported it. When present the renderer refuses a file whose hash differs.",
        examples=["9f2c0e7b6a1d4c3e8f5a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e"],
        json_schema_extra=unit("sha256 hex"),
    )


# ---------------------------------------------------------------- looks


class LookFilter(Model):
    """One ffmpeg filter of a look, from the allowlist."""

    name: LookFilterName = Field(
        description="Filter name. Only color and sharpness filters that read no files are allowed.",
        examples=["eq"],
        json_schema_extra=_ENUM,
    )
    args: dict[_ArgName, float | _ArgText] = Field(
        default_factory=dict,
        description="Filter options by name. Values are numbers, or short strings of letters, digits, spaces and . + - * / ( ).",
        examples=[{"contrast": 1.06, "saturation": 0.92}],
        json_schema_extra=_NONE,
    )


class Look(Model):
    """A named grade: a LUT, a filter chain, or a LUT followed by filters."""

    intent: str = Field(
        min_length=1,
        max_length=200,
        description="One sentence on what the grade is for. Shown on the review page.",
        examples=["Warm room, skin true."],
        json_schema_extra=_TEXT,
    )
    lut: AssetPath | None = Field(
        default=None,
        description="A .cube LUT file, applied before the filters.",
        examples=["pack:looks/room_warm.cube"],
        json_schema_extra=_PATH,
    )
    filters: list[LookFilter] = Field(
        default_factory=list,
        max_length=12,
        description="Filters applied in order after the LUT.",
        examples=[[{"name": "eq", "args": {"contrast": 1.06, "saturation": 0.92}}]],
        json_schema_extra=_NONE,
    )


# ---------------------------------------------------------------- video segments


class _SegmentBase(Model):
    id: Id = Field(
        description="Unique id of this segment. Anchors, rendition crop overrides and review notes refer to it.",
        examples=["v1"],
        json_schema_extra=_ID,
    )
    reason: _ShortText | None = Field(
        default=None,
        description="Why this segment is in the cut. The renderer ignores it; the review page shows it.",
        examples=["Opens on his first word."],
        json_schema_extra=_TEXT,
    )
    quote: _ShortText | None = Field(
        default=None,
        description="The words spoken in this segment, copied from the transcript. The renderer ignores it.",
        examples=["We started this in a garage."],
        json_schema_extra=_TEXT,
    )


class ClipSegment(_SegmentBase):
    """A span of a video source."""

    kind: Literal["clip"] = Field(
        description="Segment kind.", examples=["clip"], json_schema_extra=_ENUM
    )
    source: Id = Field(
        description="Id of an entry in sources.", examples=["intro"], json_schema_extra=_ID
    )
    in_: _NonNeg = Field(
        alias="in",
        description="Where the span starts in the source, in seconds from the source's first frame. Snapped to the nearest source frame.",
        examples=[3.412],
        json_schema_extra=_SECONDS,
    )
    out: _Pos = Field(
        description="Where the span ends in the source, in seconds. Exclusive, and snapped to the nearest source frame.",
        examples=[7.98],
        json_schema_extra=_SECONDS,
    )
    speed: _SpeedValue | list[SpeedKey] = Field(
        default=1.0,
        description=(
            "Playback rate from 0.05 to 20: one number, or [position, speed] keyframes where position runs from 0 at in to 1 at out. "
            "0.5 is half speed. Linear between keyframes, held outside them. Frames are repeated or dropped, never interpolated."
        ),
        examples=[[[0.0, 1.0], [0.4, 1.0], [0.6, 0.25], [1.0, 0.25]]],
        json_schema_extra=unit("ratio, or [fraction, ratio] pairs"),
    )
    duration: _Pos | None = Field(
        default=None,
        description="Exact length on the timeline in seconds. When set, the whole speed curve is scaled by one factor so the segment lasts this long, which is how a cut lands on a beat.",
        examples=[1.111],
        json_schema_extra=_SECONDS,
    )
    crop: Crop | list[CropKey] | None = Field(
        default=None,
        description=(
            "The part of the source to show: [x, y, w, h] in source pixels in display orientation, each an even whole number, "
            "or [position, [x, y, w, h]] keyframes for a crop that moves. "
            "Omitted: the largest centered rectangle of the master's shape."
        ),
        examples=[[0, 0, 2160, 3840]],
        json_schema_extra=_PIXELS,
    )
    zoom: float = Field(
        default=1.0,
        ge=1.0,
        le=8.0,
        description="Punch-in factor about the crop's center. 1.1 shows the middle 1/1.1 of the crop.",
        examples=[1.1],
        json_schema_extra=_RATIO,
    )
    look: Id | None = Field(
        default=None,
        description="Id of an entry in looks.",
        examples=["room_warm"],
        json_schema_extra=_ID,
    )
    audio: Literal["voice", "ambience", "none"] | None = Field(
        default=None,
        description="Where this clip's own sound goes. Omitted: voice when speed is exactly 1, none otherwise. A clip with any other speed must not ask for voice.",
        examples=["voice"],
        json_schema_extra=_ENUM,
    )
    gain_db: _GainDb = Field(
        default=0.0,
        description="Gain on this clip's own sound, before the bus chain.",
        examples=[-3.0],
        json_schema_extra=_DB,
    )


class StillSegment(_SegmentBase):
    """A photo held on screen, with an optional pan."""

    kind: Literal["still"] = Field(
        description="Segment kind.", examples=["still"], json_schema_extra=_ENUM
    )
    source: Id = Field(
        description="Id of an image entry in sources.", examples=["photo_03"], json_schema_extra=_ID
    )
    duration: _Pos = Field(
        description="Time on screen in seconds.", examples=[1.5], json_schema_extra=_SECONDS
    )
    crop: Crop | list[CropKey] | None = Field(
        default=None,
        description="The part of the photo to show, as on a clip. Keyframe positions run from 0 to 1 over the time on screen, which makes a pan.",
        examples=[[[0.0, [0, 0, 1080, 1920]], [1.0, [200, 0, 1080, 1920]]]],
        json_schema_extra=_PIXELS,
    )
    zoom: float = Field(
        default=1.0,
        ge=1.0,
        le=8.0,
        description="Punch-in factor about the crop's center.",
        examples=[1.0],
        json_schema_extra=_RATIO,
    )
    look: Id | None = Field(
        default=None,
        description="Id of an entry in looks.",
        examples=["room_warm"],
        json_schema_extra=_ID,
    )


class CardSegment(_SegmentBase):
    """A title card: text on a flat ground, or an HTML template from a pack."""

    kind: Literal["card"] = Field(
        description="Segment kind.", examples=["card"], json_schema_extra=_ENUM
    )
    duration: _Pos = Field(
        description="Time on screen in seconds.", examples=[1.8], json_schema_extra=_SECONDS
    )
    text: Annotated[str, StringConstraints(max_length=300)] | None = Field(
        default=None,
        description="The card's main line. Omitted with no template: a plain card in the ground color.",
        examples=["Founder interviews all week."],
        json_schema_extra=_TEXT,
    )
    sub: Annotated[str, StringConstraints(max_length=300)] | None = Field(
        default=None,
        description="A smaller second line under the main line.",
        examples=["New episodes daily"],
        json_schema_extra=_TEXT,
    )
    template: AssetPath | None = Field(
        default=None,
        description="An HTML template from the pack that draws the card. text and sub fill its {{text}} and {{sub}} placeholders. Needs Chrome.",
        examples=["pack:templates/card-9x16.html"],
        json_schema_extra=_PATH,
    )
    ink: HexColor | None = Field(
        default=None,
        description="Text color. Omitted: the pack's ink color, else white.",
        examples=["#FFFFFF"],
        json_schema_extra=_COLOR,
    )
    ground: HexColor | None = Field(
        default=None,
        description="Ground color. Omitted: the pack's ground color, else the timeline background.",
        examples=["#000000"],
        json_schema_extra=_COLOR,
    )


Segment = Annotated[ClipSegment | StillSegment | CardSegment, Field(discriminator="kind")]

# ---------------------------------------------------------------- transitions


class _TransitionBase(Model):
    into: Id | Literal["end"] = Field(
        description='The segment this transition leads into: it happens at that segment\'s start. "end" puts it at the end of the timeline (dip only).',
        examples=["v3"],
        json_schema_extra=_ID,
    )


class CutTransition(_TransitionBase):
    """A plain cut. Cuts are the default, so this entry is only ever a note to the reader."""

    kind: Literal["cut"] = Field(
        description="Transition kind.", examples=["cut"], json_schema_extra=_ENUM
    )


class DissolveTransition(_TransitionBase):
    """A cross dissolve centered on the cut. Both sides need duration/2 of extra source."""

    kind: Literal["dissolve"] = Field(
        description="Transition kind.", examples=["dissolve"], json_schema_extra=_ENUM
    )
    duration: Annotated[float, Field(gt=0.0, le=10.0)] = Field(
        description="Total length of the dissolve in seconds, half before the cut and half after.",
        examples=[0.4],
        json_schema_extra=_SECONDS,
    )


class DipTransition(_TransitionBase):
    """A dip to a color: out to the color before the cut, up from it after. At the first segment or at end it is a fade in or a fade out."""

    kind: Literal["dip"] = Field(
        description="Transition kind.", examples=["dip"], json_schema_extra=_ENUM
    )
    duration: Annotated[float, Field(gt=0.0, le=10.0)] = Field(
        description="Total length in seconds, half before the cut and half after. At the first segment or at end the whole length is one fade.",
        examples=[0.5],
        json_schema_extra=_SECONDS,
    )
    color: HexColor | None = Field(
        default=None,
        description="The color to dip to. Omitted: the timeline background.",
        examples=["#000000"],
        json_schema_extra=_COLOR,
    )


class SpinTransition(_TransitionBase):
    """A spin: both sides rotate and push in around the cut, with blur over those frames."""

    kind: Literal["spin"] = Field(
        description="Transition kind.", examples=["spin"], json_schema_extra=_ENUM
    )
    duration: Annotated[float, Field(gt=0.0, le=2.0)] = Field(
        default=0.4,
        description="Total length in seconds, half before the cut and half after.",
        examples=[0.4],
        json_schema_extra=_SECONDS,
    )
    degrees: Annotated[float, Field(ge=1.0, le=180.0)] = Field(
        default=40.0,
        description="Peak rotation at the cut.",
        examples=[40.0],
        json_schema_extra=unit("degrees"),
    )


Transition = Annotated[
    CutTransition | DissolveTransition | DipTransition | SpinTransition, Field(discriminator="kind")
]

# ---------------------------------------------------------------- overlays


class _OverlayBase(Model):
    id: Id | None = Field(
        default=None,
        description="Optional id, so review notes can name this overlay.",
        examples=["logo"],
        json_schema_extra=_ID,
    )
    from_: TimeRef = Field(
        default=0.0,
        alias="from",
        description="When it appears: seconds on the output timeline, or an anchor such as cut:3 or segment:v4+0.5.",
        examples=["segment:v4+0.5"],
        json_schema_extra=_TIME,
    )
    to: TimeRef = Field(
        default="end",
        description="When it disappears: seconds on the output timeline, or an anchor. end is the end of the timeline.",
        examples=["end"],
        json_schema_extra=_TIME,
    )
    x: Annotated[float, Field(ge=-8192.0, le=8192.0)] = Field(
        default=0.0,
        description="Left edge in master pixels.",
        examples=[60],
        json_schema_extra=_PIXELS,
    )
    y: Annotated[float, Field(ge=-8192.0, le=8192.0)] = Field(
        default=0.0,
        description="Top edge in master pixels.",
        examples=[350],
        json_schema_extra=_PIXELS,
    )
    w: Annotated[float, Field(gt=0.0, le=8192.0)] | None = Field(
        default=None,
        description="Width in master pixels. Omitted: the image's own width, the master width for a clip, or the width left of the right edge for text.",
        examples=[180],
        json_schema_extra=_PIXELS,
    )
    h: Annotated[float, Field(gt=0.0, le=8192.0)] | None = Field(
        default=None,
        description="Height in master pixels. Omitted: follows from the width and the content's shape.",
        examples=[64],
        json_schema_extra=_PIXELS,
    )
    opacity: Fraction01 = Field(
        default=1.0,
        description="Opacity from 0 (invisible) to 1 (solid).",
        examples=[1.0],
        json_schema_extra=unit("fraction"),
    )
    fade_in: Annotated[float, Field(ge=0.0, le=10.0)] = Field(
        default=0.0,
        description="Fade-in length in seconds, starting at from.",
        examples=[0.2],
        json_schema_extra=_SECONDS,
    )
    fade_out: Annotated[float, Field(ge=0.0, le=10.0)] = Field(
        default=0.0,
        description="Fade-out length in seconds, ending at to.",
        examples=[0.2],
        json_schema_extra=_SECONDS,
    )
    reason: _ShortText | None = Field(
        default=None,
        description="Why this overlay is here. The renderer ignores it.",
        examples=["House logo, on screen throughout."],
        json_schema_extra=_TEXT,
    )


class ImageOverlay(_OverlayBase):
    """An image over the picture: a logo, a badge, a graphic."""

    kind: Literal["image"] = Field(
        description="Overlay kind.", examples=["image"], json_schema_extra=_ENUM
    )
    image: AssetPath = Field(
        description="The image file. PNG with alpha for anything that is not a rectangle.",
        examples=["pack:logos/bug.png"],
        json_schema_extra=_PATH,
    )


class ClipOverlay(_OverlayBase):
    """A cutaway: a video source shown over the storyline while the storyline's sound continues."""

    kind: Literal["clip"] = Field(
        description="Overlay kind.", examples=["clip"], json_schema_extra=_ENUM
    )
    source: Id = Field(
        description="Id of a video entry in sources.", examples=["room"], json_schema_extra=_ID
    )
    in_: _NonNeg = Field(
        default=0.0,
        alias="in",
        description="Where the cutaway starts in its source, in seconds. It runs for the overlay's time on screen times speed.",
        examples=[2.0],
        json_schema_extra=_SECONDS,
    )
    speed: _SpeedValue = Field(
        default=1.0,
        description="Constant playback rate of the cutaway.",
        examples=[1.0],
        json_schema_extra=_RATIO,
    )
    crop: Crop | None = Field(
        default=None,
        description="The part of the source to show, in source pixels in display orientation. Omitted: the largest centered rectangle of the overlay's shape.",
        examples=[[0, 0, 2160, 3840]],
        json_schema_extra=_PIXELS,
    )
    look: Id | None = Field(
        default=None,
        description="Id of an entry in looks.",
        examples=["room_warm"],
        json_schema_extra=_ID,
    )
    audio: Literal["none", "ambience"] = Field(
        default="none",
        description="Where the cutaway's own sound goes. none drops it.",
        examples=["none"],
        json_schema_extra=_ENUM,
    )
    gain_db: _GainDb = Field(
        default=0.0,
        description="Gain on the cutaway's own sound when audio is ambience.",
        examples=[-18.0],
        json_schema_extra=_DB,
    )


class TextOverlay(_OverlayBase):
    """Text that cutscene draws: a name, a lower third, a label."""

    kind: Literal["text"] = Field(
        description="Overlay kind.", examples=["text"], json_schema_extra=_ENUM
    )
    text: Annotated[str, StringConstraints(min_length=1, max_length=300)] = Field(
        description="The words to draw. A line break may be written as \\n.",
        examples=["Dana Okafor, founder"],
        json_schema_extra=_TEXT,
    )
    style: Annotated[str, StringConstraints(min_length=1, max_length=200)] | None = Field(
        default=None,
        description="A text style: a built-in name (plain, plate) or pack:captions/<name>, a style file in the pack. Omitted: the pack's caption style, else plain. The style sets font, size and color.",
        examples=["pack:captions/lower_third"],
        json_schema_extra=_PATH,
    )
    align: Literal["left", "center", "right"] = Field(
        default="left",
        description="How lines sit inside the box that x and w define.",
        examples=["left"],
        json_schema_extra=_ENUM,
    )


Overlay = Annotated[ImageOverlay | ClipOverlay | TextOverlay, Field(discriminator="kind")]

# ---------------------------------------------------------------- captions


class Cue(Model):
    """One caption: its words and when they are on screen."""

    from_: _NonNeg = Field(
        alias="from",
        description="When the cue appears, in seconds on the output timeline.",
        examples=[0.0],
        json_schema_extra=_SECONDS,
    )
    to: _Pos = Field(
        description="When the cue disappears, in seconds on the output timeline.",
        examples=[1.9],
        json_schema_extra=_SECONDS,
    )
    text: Annotated[str, StringConstraints(min_length=1, max_length=300)] = Field(
        description="The words on screen. A line break may be written as \\n; otherwise lines are wrapped to the style's limit.",
        examples=["We started this in a garage."],
        json_schema_extra=_TEXT,
    )
    emphasis: list[Annotated[str, StringConstraints(min_length=1, max_length=80)]] = Field(
        default_factory=list,
        max_length=8,
        description="Words or phrases of text to draw in the accent color. Each must occur in text. SRT export writes them as plain text.",
        examples=[["garage"]],
        json_schema_extra=_TEXT,
    )


class Captions(Model):
    """Captions for the edit. One cue list feeds the burn-in and the SRT, so they match."""

    style: Annotated[str, StringConstraints(min_length=1, max_length=200)] | None = Field(
        default=None,
        description="The caption style: a built-in name (plain, plate) or pack:captions/<name>, a style file in the pack. Omitted: the pack's caption style, else plain.",
        examples=["pack:captions/plate"],
        json_schema_extra=_PATH,
    )
    burn_in: bool = Field(
        default=True,
        description="Draw the cues into the picture. False keeps them for SRT and VTT export only.",
        examples=[True],
        json_schema_extra=_BOOL,
    )
    cues: list[Cue] = Field(
        default_factory=list,
        description="The cues in time order. caption:N anchors count them from 0.",
        examples=[[{"from": 0.0, "to": 1.9, "text": "We started this in a garage."}]],
        json_schema_extra=_NONE,
    )


# ---------------------------------------------------------------- audio


class VoiceBus(Model):
    """The voice bus. By default it carries the sound of the clips in the storyline."""

    file: AssetPath | None = Field(
        default=None,
        description="A voice recording to use in place of the clips' own sound, such as a voiceover.",
        examples=["footage/voiceover.wav"],
        json_schema_extra=_PATH,
    )
    in_: _NonNeg = Field(
        default=0.0,
        alias="in",
        description="Where playback of file starts, in seconds into the file.",
        examples=[0.0],
        json_schema_extra=_SECONDS,
    )
    start: TimeRef = Field(
        default=0.0,
        description="When file starts on the output timeline.",
        examples=[0.0],
        json_schema_extra=_TIME,
    )
    gain_db: _GainDb = Field(
        default=0.0,
        description="Gain on the whole bus, after its chain.",
        examples=[0.0],
        json_schema_extra=_DB,
    )
    declip: bool = Field(
        default=True,
        description="Repair overloaded samples first, before any other processing.",
        examples=[True],
        json_schema_extra=_BOOL,
    )
    highpass_hz: Annotated[float, Field(ge=0.0, le=400.0)] = Field(
        default=80.0,
        description="High-pass corner frequency. 0 turns the filter off.",
        examples=[80.0],
        json_schema_extra=unit("Hz"),
    )
    denoise_db: Annotated[float, Field(ge=0.0, le=40.0)] = Field(
        default=12.0,
        description="Noise reduction amount. 0 turns it off.",
        examples=[12.0],
        json_schema_extra=_DB,
    )
    compress: bool = Field(
        default=True,
        description="Apply the voice compressor.",
        examples=[True],
        json_schema_extra=_BOOL,
    )
    match_levels: bool = Field(
        default=True,
        description="Bring every clip's speech to one loudness before the bus chain, so speakers match.",
        examples=[True],
        json_schema_extra=_BOOL,
    )
    crossfade_ms: Annotated[float, Field(ge=10.0, le=30.0)] = Field(
        default=20.0,
        description="Length of the crossfade at every cut, from 10 to 30.",
        examples=[20.0],
        json_schema_extra=unit("milliseconds"),
    )


class AmbienceBed(Model):
    """Room tone or atmosphere under the edit."""

    file: AssetPath = Field(
        description="The sound file.", examples=["pack:sfx/room_tone.wav"], json_schema_extra=_PATH
    )
    in_: _NonNeg = Field(
        default=0.0,
        alias="in",
        description="Where playback starts, in seconds into the file.",
        examples=[0.0],
        json_schema_extra=_SECONDS,
    )
    start: TimeRef = Field(
        default=0.0,
        description="When it starts on the output timeline.",
        examples=[0.0],
        json_schema_extra=_TIME,
    )
    end: TimeRef = Field(
        default="end",
        description="When it stops on the output timeline.",
        examples=["end"],
        json_schema_extra=_TIME,
    )
    gain_db: _GainDb = Field(
        default=-24.0, description="Gain on this bed.", examples=[-24.0], json_schema_extra=_DB
    )
    loop: bool = Field(
        default=True,
        description="Repeat the file when it is shorter than the span it covers.",
        examples=[True],
        json_schema_extra=_BOOL,
    )
    fade_in: Annotated[float, Field(ge=0.0, le=30.0)] = Field(
        default=0.25,
        description="Fade-in length in seconds.",
        examples=[0.25],
        json_schema_extra=_SECONDS,
    )
    fade_out: Annotated[float, Field(ge=0.0, le=30.0)] = Field(
        default=0.25,
        description="Fade-out length in seconds.",
        examples=[0.25],
        json_schema_extra=_SECONDS,
    )


class Duck(Model):
    """Lower the music while another bus is active."""

    under: Literal["voice"] = Field(
        default="voice",
        description="The bus that pushes the music down.",
        examples=["voice"],
        json_schema_extra=_ENUM,
    )
    depth_db: Annotated[float, Field(ge=0.0, le=40.0)] = Field(
        default=12.0,
        description="How far the music sits under the voice while the voice is active.",
        examples=[12.0],
        json_schema_extra=_DB,
    )
    attack_ms: Annotated[float, Field(ge=1.0, le=2000.0)] = Field(
        default=50.0,
        description="How fast the music drops when the voice starts.",
        examples=[50.0],
        json_schema_extra=unit("milliseconds"),
    )
    release_ms: Annotated[float, Field(ge=10.0, le=5000.0)] = Field(
        default=400.0,
        description="How fast the music returns when the voice stops.",
        examples=[400.0],
        json_schema_extra=unit("milliseconds"),
    )


class MusicBed(Model):
    """The music track. beat:N anchors count this track's beats on the output timeline."""

    file: AssetPath = Field(
        description="The music file.", examples=["pack:music/bed_02.wav"], json_schema_extra=_PATH
    )
    in_: _NonNeg = Field(
        default=0.0,
        alias="in",
        description="Where playback starts, in seconds into the track.",
        examples=[12.0],
        json_schema_extra=_SECONDS,
    )
    start: TimeRef = Field(
        default=0.0,
        description="When the music starts on the output timeline. Beat anchors are not allowed here.",
        examples=[0.0],
        json_schema_extra=_TIME,
    )
    end: TimeRef = Field(
        default="end",
        description="When the music stops on the output timeline.",
        examples=["end"],
        json_schema_extra=_TIME,
    )
    gain_db: _GainDb = Field(
        default=0.0,
        description="Gain on the track before ducking.",
        examples=[-12.0],
        json_schema_extra=_DB,
    )
    duck: Duck | None = Field(
        default=None,
        description="Ducking under the voice. Omitted: the music plays at one level.",
        examples=[{"under": "voice", "depth_db": 12}],
        json_schema_extra=_NONE,
    )
    fade_in: Annotated[float, Field(ge=0.0, le=30.0)] = Field(
        default=0.0,
        description="Fade-in length in seconds.",
        examples=[0.0],
        json_schema_extra=_SECONDS,
    )
    fade_out: Annotated[float, Field(ge=0.0, le=30.0)] = Field(
        default=0.1,
        description="Fade-out length in seconds.",
        examples=[0.5],
        json_schema_extra=_SECONDS,
    )
    loop: bool = Field(
        default=False,
        description="Repeat the track when it is shorter than the span it covers.",
        examples=[False],
        json_schema_extra=_BOOL,
    )
    reason: _ShortText | None = Field(
        default=None,
        description="Why this track and this in point. The renderer ignores it.",
        examples=["Starts on the downbeat before the first cut."],
        json_schema_extra=_TEXT,
    )


class SfxEvent(Model):
    """One sound effect, placed so its hit point lands on an event."""

    file: AssetPath = Field(
        description="The sound file.",
        examples=["pack:sfx/whoosh_01_air.wav"],
        json_schema_extra=_PATH,
    )
    at: TimeRef = Field(
        description="When the sound's hit point lands: seconds on the output timeline, or an anchor such as cut:2, beat:8 or caption:3.",
        examples=["cut:2"],
        json_schema_extra=_TIME,
    )
    gain_db: _GainDb | None = Field(
        default=None,
        description="Gain on this sound. Omitted: the pack manifest's starting gain for the file, else -6.",
        examples=[-7.0],
        json_schema_extra=_DB,
    )
    hit_s: _NonNeg | None = Field(
        default=None,
        description="The hit point inside the file, in seconds from its start. Omitted: the pack manifest's value for the file, else 0.",
        examples=[0.18],
        json_schema_extra=_SECONDS,
    )
    reason: _ShortText | None = Field(
        default=None,
        description="Why this sound is here. The renderer ignores it.",
        examples=["Marks the cut to the room."],
        json_schema_extra=_TEXT,
    )


class Master(Model):
    """Loudness of the final mix."""

    lufs: Annotated[float, Field(ge=-40.0, le=-5.0)] = Field(
        default=-14.0,
        description="Integrated loudness target.",
        examples=[-14.0],
        json_schema_extra=unit("LUFS"),
    )
    true_peak_db: Annotated[float, Field(ge=-20.0, le=0.0)] = Field(
        default=-1.0,
        description="True-peak ceiling.",
        examples=[-1.0],
        json_schema_extra=unit("dBTP"),
    )


class Audio(Model):
    """The audio buses. Everything is mixed as one continuous graph over the timeline."""

    voice: VoiceBus = Field(
        default_factory=VoiceBus,
        description="The voice bus and its chain.",
        examples=[{"highpass_hz": 80, "denoise_db": 12}],
        json_schema_extra=_NONE,
    )
    ambience: list[AmbienceBed] = Field(
        default_factory=list,
        description="Room tone and atmosphere beds.",
        examples=[[{"file": "pack:sfx/room_tone.wav", "gain_db": -24}]],
        json_schema_extra=_NONE,
    )
    music: MusicBed | None = Field(
        default=None,
        description="The music track.",
        examples=[
            {
                "file": "pack:music/bed_02.wav",
                "in": 12.0,
                "gain_db": -12,
                "duck": {"under": "voice", "depth_db": 12},
            }
        ],
        json_schema_extra=_NONE,
    )
    sfx: list[SfxEvent] = Field(
        default_factory=list,
        description="Sound effects, each tied to a time or an event.",
        examples=[[{"file": "pack:sfx/whoosh_01_air.wav", "at": "cut:2", "gain_db": -7}]],
        json_schema_extra=_NONE,
    )
    master: Master = Field(
        default_factory=Master,
        description="Loudness target and true-peak ceiling of the final mix.",
        examples=[{"lufs": -14, "true_peak_db": -1.0}],
        json_schema_extra=_NONE,
    )


# ---------------------------------------------------------------- the document


class Edl(Model):
    """An edit decision list in edl/1."""

    schema_: Literal["edl/1"] = Field(
        alias="schema",
        description="Format name and major version.",
        examples=["edl/1"],
        json_schema_extra=_ENUM,
    )
    title: Annotated[str, StringConstraints(max_length=200)] | None = Field(
        default=None,
        description="A name for this edit. Used on the review page.",
        examples=["Day 1 recap"],
        json_schema_extra=_TEXT,
    )
    notes: Annotated[str, StringConstraints(max_length=2000)] | None = Field(
        default=None,
        description="Free text for people reading the file. The renderer ignores it.",
        examples=["Cut for the synthetic set, small profile."],
        json_schema_extra=_TEXT,
    )
    pack: _PackName | None = Field(
        default=None,
        description="Name of the context pack that pack: paths resolve inside. Required when any pack: path is used.",
        examples=["example-studio"],
        json_schema_extra=_ID,
    )
    timeline: Timeline = Field(
        description="Frame rate, master size and background.",
        examples=[{"fps": "30/1", "width": 1080, "height": 1920}],
        json_schema_extra=_NONE,
    )
    renditions: list[Rendition] = Field(
        default_factory=list,
        description="Output sizes. Omitted or empty: one output named master at the timeline's size.",
        examples=[
            [
                {"id": "9x16", "width": 1080, "height": 1920},
                {"id": "4x5", "width": 1080, "height": 1350},
            ]
        ],
        json_schema_extra=_NONE,
    )
    sources: dict[Id, Source] = Field(
        default_factory=dict,
        description="Footage files by id.",
        examples=[{"intro": {"path": "footage/interview_01.mov"}}],
        json_schema_extra=_NONE,
    )
    looks: dict[Id, Look] = Field(
        default_factory=dict,
        description="Named grades by id.",
        examples=[
            {"room_warm": {"intent": "Warm room, skin true.", "lut": "pack:looks/room_warm.cube"}}
        ],
        json_schema_extra=_NONE,
    )
    video: list[Segment] = Field(
        min_length=1,
        description="The storyline: segments played in order.",
        examples=[[{"id": "v1", "kind": "clip", "source": "intro", "in": 3.412, "out": 7.98}]],
        json_schema_extra=_NONE,
    )
    transitions: list[Transition] = Field(
        default_factory=list,
        description="Transitions at cuts. A cut with no entry here is a plain cut.",
        examples=[[{"into": "v3", "kind": "dissolve", "duration": 0.4}]],
        json_schema_extra=_NONE,
    )
    overlays: list[Overlay] = Field(
        default_factory=list,
        description="Images, cutaways and text over the storyline, drawn in order with later entries on top. Captions are drawn above all of them.",
        examples=[
            [
                {
                    "kind": "image",
                    "image": "pack:logos/bug.png",
                    "from": 0,
                    "to": "end",
                    "x": 60,
                    "y": 350,
                    "w": 180,
                }
            ]
        ],
        json_schema_extra=_NONE,
    )
    captions: Captions | None = Field(
        default=None,
        description="Caption style and cues.",
        examples=[
            {
                "style": "pack:captions/plate",
                "cues": [{"from": 0.0, "to": 1.9, "text": "We started this in a garage."}],
            }
        ],
        json_schema_extra=_NONE,
    )
    audio: Audio = Field(
        default_factory=Audio,
        description="Voice, ambience, music, sound effects and the master loudness.",
        examples=[{"master": {"lufs": -14, "true_peak_db": -1.0}}],
        json_schema_extra=_NONE,
    )

    # ------------------------------------------------------------ lookups

    def segment(self, segment_id: str) -> ClipSegment | StillSegment | CardSegment:
        """The storyline segment with this id. Raises ``KeyError``."""
        for seg in self.video:
            if seg.id == segment_id:
                return seg
        raise KeyError(segment_id)

    def segment_index(self, segment_id: str) -> int:
        """Zero-based position of a segment in the storyline. Raises ``KeyError``."""
        for i, seg in enumerate(self.video):
            if seg.id == segment_id:
                return i
        raise KeyError(segment_id)

    def output_renditions(self) -> list[Rendition]:
        """The renditions to render: the listed ones, or one named ``master`` at the timeline's size."""
        if self.renditions:
            return list(self.renditions)
        return [
            Rendition(
                id="master",
                width=self.timeline.width,
                height=self.timeline.height,
                reframe="crop_master",
            )
        ]

    def rendition(self, rendition_id: str) -> Rendition:
        """The output rendition with this id. Raises ``KeyError``."""
        for r in self.output_renditions():
            if r.id == rendition_id:
                return r
        raise KeyError(rendition_id)

    def transition_into(
        self, segment_id: str
    ) -> CutTransition | DissolveTransition | DipTransition | SpinTransition | None:
        """The transition that leads into a segment (or ``"end"``), if one is listed. The last entry wins."""
        found = None
        for tr in self.transitions:
            if tr.into == segment_id:
                found = tr
        return found

    def asset_paths(self) -> list[tuple[str, str]]:
        """Every file reference in the document as ``(json pointer, path)``, sources included."""
        out: list[tuple[str, str]] = []
        for sid, src in self.sources.items():
            out.append((pointer("sources", sid, "path"), src.path))
        for lid, look in self.looks.items():
            if look.lut:
                out.append((pointer("looks", lid, "lut"), look.lut))
        for i, seg in enumerate(self.video):
            if isinstance(seg, CardSegment) and seg.template:
                out.append((pointer("video", i, "template"), seg.template))
        for i, ov in enumerate(self.overlays):
            if isinstance(ov, ImageOverlay):
                out.append((pointer("overlays", i, "image"), ov.image))
            elif isinstance(ov, TextOverlay) and ov.style and ov.style.startswith("pack:"):
                out.append((pointer("overlays", i, "style"), ov.style))
        if self.captions and self.captions.style and self.captions.style.startswith("pack:"):
            out.append((pointer("captions", "style"), self.captions.style))
        if self.audio.voice.file:
            out.append((pointer("audio", "voice", "file"), self.audio.voice.file))
        for i, bed in enumerate(self.audio.ambience):
            out.append((pointer("audio", "ambience", i, "file"), bed.file))
        if self.audio.music:
            out.append((pointer("audio", "music", "file"), self.audio.music.file))
        for i, sfx in enumerate(self.audio.sfx):
            out.append((pointer("audio", "sfx", i, "file"), sfx.file))
        return out


# ---------------------------------------------------------------- loading and schema


def schema_issues(data: Any) -> list[Issue]:
    """Structural problems of a would-be edl/1 document, each with a pointer and a fix.

    An empty list means ``Edl.model_validate(data)`` succeeds. This is the
    validator's schema stage.
    """
    try:
        Edl.model_validate(data)
    except ValidationError as exc:
        return issues_from_error(Edl, data, exc)
    return []


def load_edl(ref: str | Mapping[str, Any] | Edl, config: Config | None = None) -> Edl:
    """Load an edit list from a path, an inline object or a model.

    A string is a path and is read through ``config.resolve_read`` (so it must
    be inside an allowed root); without a config it is opened as given. Raises
    :class:`cutscene.errors.InvalidInput` when the file is not JSON or does not
    match edl/1; ``details["issues"]`` then lists every problem with its
    pointer and fix.
    """
    if isinstance(ref, Edl):
        return ref
    if isinstance(ref, str):
        from pathlib import Path

        try:
            text = (
                config.read_text(ref)
                if config is not None
                else Path(ref).read_text(encoding="utf-8")
            )
            data = json.loads(text)
        except OSError as exc:
            raise InvalidInput(f"cannot read the edit list {ref}: {exc.strerror or exc}") from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InvalidInput(
                f"the edit list {ref} is not valid JSON: {exc}",
                fix="write the file as one JSON object",
            ) from None
    else:
        data = dict(ref)
    try:
        return Edl.model_validate(data)
    except ValidationError as exc:
        # Each issue is cut to the 90 tokens an error envelope allows it
        # (``fit_issue``); the registry writes the whole envelope to a detail
        # file when it leaves issues out.
        issues = [fit_issue(i) for i in issues_from_error(Edl, data, exc)]
        first = issues[0] if issues else None
        raise InvalidInput(
            f"the edit list does not match edl/1: {len(issues)} problem(s)"
            + (f"; first at {first.path or '/'}" if first else ""),
            fix="fix each issue listed; validate_edl returns them all with a fix for each",
            details={"issues": [i.to_json_dict() for i in issues]},
        ) from None


def edl_json_schema() -> dict[str, Any]:
    """The JSON Schema (2020-12) for edl/1, as written to ``schema/edl-1.schema.json``."""
    return json_schema_document(
        Edl,
        schema_id="cutscene://schema/edl/1",
        title="edl/1",
        description=(
            "An edit decision list for cutscene. Times are seconds, positions run from 0 to 1, crops are "
            "[x, y, w, h] in source pixels in display orientation, gain is dB, colors are #RRGGBB and frame rates "
            "are rationals such as 30000/1001. The x-unit keyword gives each field's unit."
        ),
    )


def edl_sha256(edl: Edl) -> str:
    """sha256 of an edit list's canonical JSON.

    The canonical form is the model written with every default filled in,
    keys sorted and no extra whitespace, so two files that differ only in key
    order, spacing or spelled-out defaults hash the same. Plans, receipts and
    notes/1 identify an edit by this value.
    """
    text = json.dumps(
        edl.model_dump(mode="json", by_alias=True, exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- time model


def to_fraction(value: float | int | Fraction | str) -> Fraction:
    """An exact fraction for a time or a rate, using the decimal value as written.

    A float goes through its shortest round-trip decimal form, so ``0.55``
    becomes 11/20 and not the nearest binary fraction. Raises ``ValueError``
    for NaN and infinity.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("a time must be a number, not a boolean")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{value!r} is not a finite number")
    return Fraction(repr(float(value)))


def parse_fps(text: str) -> Fraction:
    """Parse a rational frame rate such as ``"30000/1001"``. Raises ``ValueError``."""
    num, sep, den = text.partition("/")
    if not sep or not num.isdigit() or not den.isdigit() or int(num) == 0 or int(den) == 0:
        raise ValueError(f"frame rate {text!r} is not a rational like 30/1 or 30000/1001")
    return Fraction(int(num), int(den))


def format_fps(rate: Fraction) -> str:
    """Write a frame rate as ``numerator/denominator``, for example ``30/1``."""
    return f"{rate.numerator}/{rate.denominator}"


def round_half_even(value: Fraction | float | int) -> int:
    """Round to the nearest integer, ties to the even one."""
    return round(to_fraction(value))


def seconds_to_frame(seconds: float | int | Fraction, fps: Fraction) -> int:
    """The frame index nearest to a time on a frame grid, ties to the even frame."""
    return round(to_fraction(seconds) * fps)


def frame_to_seconds(frame: int, fps: Fraction) -> float:
    """The start time of a frame on a frame grid, in seconds."""
    return float(Fraction(frame) / fps)


def snap_source_frame(seconds: float, source_fps: Fraction) -> int:
    """The source frame an in or out point names: the nearest frame, ties to even."""
    return seconds_to_frame(seconds, source_fps)


# ---------------------------------------------------------------- speed


def speed_keys(speed: float | Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Speed as keyframes covering 0 to 1: the first value is held before the first key and the last after the last."""
    if isinstance(speed, (int, float)):
        return [(0.0, float(speed)), (1.0, float(speed))]
    keys = sorted((float(k[0]), float(k[1])) for k in speed)
    if not keys:
        return [(0.0, 1.0), (1.0, 1.0)]
    if keys[0][0] > 0.0:
        keys.insert(0, (0.0, keys[0][1]))
    if keys[-1][0] < 1.0:
        keys.append((1.0, keys[-1][1]))
    return keys


def _log_mean(a: float, b: float) -> float:
    """The constant speed that covers a linear ramp from ``a`` to ``b`` in the same time."""
    if abs(a - b) < 1e-12:
        return a
    return (b - a) / math.log(b / a)


def natural_duration(span_s: float, speed: float | Sequence[Sequence[float]]) -> float:
    """Seconds on the timeline that ``span_s`` source seconds take at ``speed``, before any ``duration`` fit."""
    if span_s <= 0:
        return 0.0
    total = 0.0
    for (p0, s0), (p1, s1) in pairwise(speed_keys(speed)):
        if p1 > p0:
            total += span_s * (p1 - p0) / _log_mean(s0, s1)
    return total


def source_offset(
    span_s: float, speed: float | Sequence[Sequence[float]], t_natural: float
) -> float:
    """Source seconds played after ``t_natural`` seconds of the unscaled speed curve.

    The inverse of :func:`natural_duration`. For a clip with a ``duration``
    fit, pass ``t_out * natural / duration``.
    """
    if span_s <= 0 or t_natural <= 0:
        return 0.0
    elapsed = 0.0
    for (p0, s0), (p1, s1) in pairwise(speed_keys(speed)):
        if p1 <= p0:
            continue
        piece_span = span_s * (p1 - p0)
        piece_time = piece_span / _log_mean(s0, s1)
        if t_natural <= elapsed + piece_time:
            dt = t_natural - elapsed
            if abs(s1 - s0) < 1e-12:
                advanced = dt * s0
            else:
                k = (s1 - s0) / piece_span
                advanced = s0 * math.expm1(k * dt) / k
            return span_s * p0 + min(max(advanced, 0.0), piece_span)
        elapsed += piece_time
    return span_s


def natural_time(span_s: float, speed: float | Sequence[Sequence[float]], offset_s: float) -> float:
    """Seconds of the unscaled speed curve it takes to play the first ``offset_s`` source seconds.

    The inverse of :func:`source_offset`; ``natural_time(span, speed, span)``
    equals :func:`natural_duration`.
    """
    if span_s <= 0 or offset_s <= 0:
        return 0.0
    offset = min(offset_s, span_s)
    total = 0.0
    for (p0, s0), (p1, s1) in pairwise(speed_keys(speed)):
        if p1 <= p0:
            continue
        start, end = span_s * p0, span_s * p1
        if offset <= start:
            break
        played = min(offset, end) - start
        if abs(s1 - s0) < 1e-12:
            total += played / s0
        else:
            k = (s1 - s0) / (end - start)
            total += math.log1p(k * played / s0) / k
    return total


def clip_duration(seg: ClipSegment) -> float:
    """Seconds a clip takes on the timeline: its ``duration`` when set, else what its span and speed give."""
    if seg.duration is not None:
        return seg.duration
    return natural_duration(seg.out - seg.in_, seg.speed)


def segment_duration(seg: ClipSegment | StillSegment | CardSegment) -> float:
    """Seconds a storyline segment takes on the timeline, before snapping to the frame grid."""
    if isinstance(seg, ClipSegment):
        return clip_duration(seg)
    return seg.duration


def _exact_duration(seg: ClipSegment | StillSegment | CardSegment) -> Fraction:
    if not isinstance(seg, ClipSegment) or seg.duration is not None:
        return to_fraction(segment_duration(seg))
    span = to_fraction(seg.out) - to_fraction(seg.in_)
    if span <= 0:
        return Fraction(0)
    if isinstance(seg.speed, (int, float)):
        return span / to_fraction(seg.speed)
    return to_fraction(natural_duration(float(span), seg.speed))


def clip_audio_bus(seg: ClipSegment) -> Literal["voice", "ambience", "none"]:
    """Where a clip's own sound goes: its ``audio`` field, or voice at speed 1 and none otherwise."""
    if seg.audio is not None:
        return seg.audio
    unit_speed = (
        isinstance(seg.speed, (int, float))
        and seg.speed == 1.0
        and (seg.duration is None or abs(seg.duration - (seg.out - seg.in_)) < 1e-9)
    )
    return "voice" if unit_speed else "none"


def speed_scale(seg: ClipSegment) -> float:
    """The one factor a clip's speed curve is multiplied by to honor ``duration``. 1.0 without a fit."""
    if seg.duration is None:
        return 1.0
    natural = natural_duration(seg.out - seg.in_, seg.speed)
    return natural / seg.duration if natural > 0 else 1.0


def slowest_speed(seg: ClipSegment) -> float:
    """The lowest playback rate a clip reaches, after any ``duration`` fit.

    Source frame rate times this is the number of real frames per second at
    the clip's slowest point. The validator warns when that is under the
    spec's ``min_real_fps`` (23.976 by default).
    """
    return min(s for _, s in speed_keys(seg.speed)) * speed_scale(seg)


def output_to_source(seg: ClipSegment, start_s: float, output_time: float) -> float:
    """The source time on screen at an output time inside a clip that starts at ``start_s``. Not snapped to a frame."""
    span = seg.out - seg.in_
    return seg.in_ + source_offset(span, seg.speed, (output_time - start_s) * speed_scale(seg))


def source_to_output(seg: ClipSegment, start_s: float, source_time: float) -> float | None:
    """The output time at which a source time is on screen, for a clip that starts at ``start_s``.

    Returns ``None`` when the source time is outside the clip's span
    ``[in, out)``. Caption coverage and the word checks use this to carry
    transcript word times onto the timeline.
    """
    if not seg.in_ <= source_time < seg.out:
        return None
    played = natural_time(seg.out - seg.in_, seg.speed, source_time - seg.in_)
    return start_s + played / speed_scale(seg)


class SpeedPiece(NamedTuple):
    """One constant-speed piece of a clip."""

    source_start_s: float
    source_end_s: float
    speed: float
    duration_s: float


def speed_pieces(seg: ClipSegment, *, steps: int = 6) -> list[SpeedPiece]:
    """A clip as constant-speed pieces, for formats that cannot hold a speed ramp.

    A stretch between two keyframes with the same speed is one piece. A ramp
    is cut into ``steps`` pieces, each at the log-mean speed of its two ends,
    so the pieces' durations add up to the clip's duration on the timeline.
    Any ``duration`` fit is already applied to the speeds. OTIO, FCP 7 XML,
    CapCut and Remotion exports all use this one rule.
    """
    span = seg.out - seg.in_
    if span <= 0:
        return []
    scale = speed_scale(seg)
    pieces: list[SpeedPiece] = []
    for (p0, s0), (p1, s1) in pairwise(speed_keys(seg.speed)):
        if p1 <= p0:
            continue
        count = 1 if abs(s1 - s0) < 1e-12 else max(steps, 1)
        for i in range(count):
            a = p0 + (p1 - p0) * i / count
            b = p0 + (p1 - p0) * (i + 1) / count
            sa = s0 + (s1 - s0) * i / count
            sb = s0 + (s1 - s0) * (i + 1) / count
            speed = _log_mean(sa, sb) * scale
            pieces.append(
                SpeedPiece(
                    source_start_s=seg.in_ + a * span,
                    source_end_s=seg.in_ + b * span,
                    speed=speed,
                    duration_s=(b - a) * span / speed,
                )
            )
    return pieces


def frame_map(
    seg: ClipSegment,
    *,
    out_frames: int,
    timeline_fps: Fraction,
    source_fps: Fraction,
    source_frames: int | None = None,
) -> list[int]:
    """The source frame each output frame of a clip shows.

    ``out_frames`` is the segment's frame count from :func:`layout`. Output
    frame ``j`` (0 for the segment's first frame) shows the source frame that
    is on screen at the source time the speed curve reaches after ``j`` output
    frames: ``in_frame + floor(frames advanced)``. The in and out points snap
    to the nearest source frame first. Indices are clamped to the span
    ``[in_frame, out_frame - 1]`` and to the source's length when
    ``source_frames`` is given. No frame is synthesized: slow motion repeats
    indices and fast motion skips them.
    """
    if out_frames <= 0:
        return []
    in_frame = snap_source_frame(seg.in_, source_fps)
    out_frame = max(snap_source_frame(seg.out, source_fps), in_frame + 1)
    last = out_frame - 1
    if source_frames is not None:
        last = min(last, max(source_frames - 1, 0))
        in_frame = min(in_frame, last)
    span = seg.out - seg.in_
    natural = natural_duration(span, seg.speed)
    constant = isinstance(seg.speed, (int, float))
    result: list[int] = []
    if constant:
        if seg.duration is not None:
            rate = (to_fraction(seg.out) - to_fraction(seg.in_)) / to_fraction(seg.duration)
        else:
            assert isinstance(seg.speed, (int, float))
            rate = to_fraction(seg.speed)
        per_frame = rate * source_fps / timeline_fps
        for j in range(out_frames):
            advanced = math.floor(per_frame * j)
            result.append(min(max(in_frame + advanced, in_frame), last))
        return result
    scale = natural / seg.duration if seg.duration else 1.0
    fps_out = float(timeline_fps)
    fps_src = float(source_fps)
    for j in range(out_frames):
        seconds = source_offset(span, seg.speed, (j / fps_out) * scale)
        advanced = math.floor(seconds * fps_src + 1e-6)
        result.append(min(max(in_frame + advanced, in_frame), last))
    return result


# ---------------------------------------------------------------- layout


@dataclass(frozen=True)
class SegmentSpan:
    """Where one storyline segment sits on the output frame grid."""

    index: int
    id: str
    kind: str
    start_frame: int
    end_frame: int
    """Exclusive: the next segment's first frame."""
    start_s: float
    end_s: float
    natural_s: float
    """The segment's duration before snapping to the grid."""

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class Layout:
    """The output frame grid of an edit: every segment's frames, and the total."""

    fps: Fraction
    spans: tuple[SegmentSpan, ...]
    total_frames: int

    @property
    def duration_s(self) -> float:
        return frame_to_seconds(self.total_frames, self.fps)

    @property
    def cut_frames(self) -> tuple[int, ...]:
        """Frame of every boundary: index ``k`` is ``cut:k``. One more entry than there are segments."""
        return tuple(s.start_frame for s in self.spans) + (self.total_frames,)

    @property
    def cut_times(self) -> tuple[float, ...]:
        """Time of every boundary in seconds: index ``k`` is ``cut:k``."""
        return tuple(frame_to_seconds(f, self.fps) for f in self.cut_frames)

    def span(self, segment_id: str) -> SegmentSpan:
        """The span of a segment by id. Raises ``KeyError``."""
        for s in self.spans:
            if s.id == segment_id:
                return s
        raise KeyError(segment_id)

    def frame_of(self, seconds: float) -> int:
        """The output frame nearest a time, clamped to the timeline."""
        return min(max(seconds_to_frame(seconds, self.fps), 0), self.total_frames)

    def segment_at(self, frame: int) -> SegmentSpan | None:
        """The segment that owns an output frame, or ``None`` outside the timeline."""
        for s in self.spans:
            if s.start_frame <= frame < s.end_frame:
                return s
        return None


def layout(edl: Edl) -> Layout:
    """Lay the storyline on the output frame grid.

    Boundary ``k`` is the sum of the first ``k`` durations, snapped with
    :func:`seconds_to_frame`. A segment shorter than half a frame can snap to
    zero frames; the validator reports it. Never raises for a document that
    passed the schema stage.
    """
    fps = edl.timeline.rate
    total = Fraction(0)
    bounds = [0]
    naturals: list[float] = []
    for seg in edl.video:
        dur = _exact_duration(seg)
        if dur < 0:
            dur = Fraction(0)
        naturals.append(float(dur))
        total += dur
        bounds.append(max(round(total * fps), bounds[-1]))
    spans = tuple(
        SegmentSpan(
            index=i,
            id=seg.id,
            kind=seg.kind,
            start_frame=bounds[i],
            end_frame=bounds[i + 1],
            start_s=frame_to_seconds(bounds[i], fps),
            end_s=frame_to_seconds(bounds[i + 1], fps),
            natural_s=naturals[i],
        )
        for i, seg in enumerate(edl.video)
    )
    return Layout(fps=fps, spans=spans, total_frames=bounds[-1])


def transition_frames(duration_s: float, fps: Fraction) -> tuple[int, int]:
    """Frames a centered transition covers before and after its cut.

    The total is the duration snapped to the grid (at least 2 frames); the
    half before the cut gets the smaller share when the total is odd.
    """
    total = max(seconds_to_frame(duration_s, fps), 2)
    before = total // 2
    return before, total - before


# ---------------------------------------------------------------- anchors


class Anchor(NamedTuple):
    """A parsed anchor: the event, what it refers to, and the offset in seconds."""

    kind: Literal["cut", "segment", "beat", "caption", "start", "end"]
    ref: str | int | None
    offset: float


class AnchorError(LookupError):
    """An anchor does not resolve. ``fix`` says what would."""

    def __init__(self, message: str, fix: str) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix


def parse_anchor(text: str) -> Anchor:
    """Parse an anchor string such as ``segment:v4+0.5``. Raises ``ValueError`` when it is malformed."""
    import re

    if not re.match(ANCHOR_PATTERN, text):
        raise ValueError(
            f"{text!r} is not an anchor; write cut:N, segment:ID, beat:N, caption:N, start or end, "
            "with an optional +seconds or -seconds"
        )
    head, offset = text, 0.0
    m = re.search(r"[+-][0-9]+(?:\.[0-9]+)?$", text)
    if m:
        head, offset = text[: m.start()], float(m.group(0))
    if head in ("start", "end"):
        return Anchor("start" if head == "start" else "end", None, offset)
    name, _, ref = head.partition(":")
    if name == "segment":
        return Anchor("segment", ref, offset)
    if name == "cut":
        return Anchor("cut", int(ref), offset)
    if name == "beat":
        return Anchor("beat", int(ref), offset)
    return Anchor("caption", int(ref), offset)


def resolve_time(
    ref: float | int | str,
    lay: Layout,
    *,
    beats: Sequence[float] | None = None,
    cue_starts: Sequence[float] | None = None,
) -> float:
    """Resolve a :data:`TimeRef` to seconds on the output timeline.

    ``beats`` are beat times on the output timeline (see :func:`timeline_beats`)
    and ``cue_starts`` are caption cue start times; pass them when the document
    may use ``beat:N`` or ``caption:N``. Cut and segment anchors resolve to
    frame boundaries. The result is not clamped. Raises :class:`AnchorError`
    when the anchor names something that does not exist.
    """
    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        return float(ref)
    try:
        anchor = parse_anchor(str(ref))
    except ValueError as exc:
        raise AnchorError(
            str(exc), "use seconds, or an anchor such as cut:2 or segment:v4+0.5"
        ) from None
    cuts = lay.cut_times
    if anchor.kind == "start":
        base = 0.0
    elif anchor.kind == "end":
        base = lay.duration_s
    elif anchor.kind == "cut":
        assert isinstance(anchor.ref, int)
        if anchor.ref >= len(cuts):
            raise AnchorError(
                f"cut:{anchor.ref} does not exist; this edit has cuts 0 to {len(cuts) - 1}",
                f"use a cut from 0 to {len(cuts) - 1}",
            )
        base = cuts[anchor.ref]
    elif anchor.kind == "segment":
        try:
            base = lay.span(str(anchor.ref)).start_s
        except KeyError:
            known = ", ".join(s.id for s in lay.spans[:8])
            raise AnchorError(
                f"segment {anchor.ref!r} does not exist", f"use one of the segment ids: {known}"
            ) from None
    elif anchor.kind == "beat":
        assert isinstance(anchor.ref, int)
        if beats is None:
            raise AnchorError(
                f"beat:{anchor.ref} needs a beat grid and none is available",
                "set audio.music to a track with a beat grid, or use seconds",
            )
        if anchor.ref >= len(beats):
            raise AnchorError(
                f"beat:{anchor.ref} does not exist; the music gives {len(beats)} beat(s) on this timeline",
                f"use a beat from 0 to {max(len(beats) - 1, 0)}"
                if beats
                else "use seconds, or lengthen the music",
            )
        base = beats[anchor.ref]
    else:
        assert isinstance(anchor.ref, int)
        if cue_starts is None or anchor.ref >= len(cue_starts):
            count = len(cue_starts or ())
            raise AnchorError(
                f"caption:{anchor.ref} does not exist; there are {count} cue(s)",
                f"use a caption from 0 to {max(count - 1, 0)}"
                if count
                else "add caption cues, or use seconds",
            )
        base = cue_starts[anchor.ref]
    return base + anchor.offset


def timeline_beats(
    track_beats: Sequence[float],
    *,
    music_in: float,
    music_start: float,
    duration_s: float,
    music_end: float | None = None,
) -> list[float]:
    """Beat times of the music on the output timeline.

    ``track_beats`` are beat times inside the track (from the beat grid). A
    beat at track time ``b`` lands at ``b - music_in + music_start``. Only
    beats that are heard are kept: those from ``music_start`` (or 0, if
    later) to ``music_end`` (the end of the timeline by default). ``beat:0``
    is the first one left. For a looped track the caller repeats the track's
    beats, each pass shifted by the track's length, before calling.
    """
    first = max(music_start, 0.0)
    last = duration_s if music_end is None else min(music_end, duration_s)
    out = []
    for b in track_beats:
        t = b - music_in + music_start
        if first - 1e-9 <= t <= last + 1e-9:
            out.append(max(t, 0.0))
    return out


# ---------------------------------------------------------------- geometry


class Rect(NamedTuple):
    """A rectangle: left, top, width, height."""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0


def default_crop(source_w: float, source_h: float, aspect: Fraction | float) -> Rect:
    """The largest centered rectangle of a shape (width over height) inside a source frame."""
    a = float(aspect)
    if source_w / source_h > a:
        h = float(source_h)
        w = h * a
    else:
        w = float(source_w)
        h = w / a
    return Rect((source_w - w) / 2.0, (source_h - h) / 2.0, w, h)


def apply_zoom(crop: Rect, zoom: float) -> Rect:
    """Punch in about a crop's center: the result is ``1/zoom`` the size."""
    if zoom <= 1.0:
        return crop
    w, h = crop.w / zoom, crop.h / zoom
    return Rect(crop.cx - w / 2.0, crop.cy - h / 2.0, w, h)


def crop_at(crop: Sequence[Any], position: float) -> Rect:
    """The crop rectangle at a position from 0 to 1: linear between keyframes, held outside them.

    ``crop`` is a segment's ``crop`` value: ``[x, y, w, h]``, or a list of
    ``[position, [x, y, w, h]]`` keyframes.
    """
    if isinstance(crop[0], (int, float)):
        x, y, w, h = (float(v) for v in crop)
        return Rect(x, y, w, h)
    keys: list[tuple[float, Rect]] = sorted(
        ((float(key[0]), Rect(*(float(v) for v in key[1]))) for key in crop),
        key=lambda item: item[0],
    )
    if position <= keys[0][0]:
        return keys[0][1]
    for (p0, r0), (p1, r1) in pairwise(keys):
        if position <= p1 and p1 > p0:
            t = (position - p0) / (p1 - p0)
            return Rect(*(a + (b - a) * t for a, b in zip(r0, r1, strict=True)))
    return keys[-1][1]


def reframe_crop(crop: Rect, source_w: float, source_h: float, aspect: Fraction | float) -> Rect:
    """The ``keep_crop_center`` rule: reshape a crop to another shape inside the source.

    The result has the given shape (width over height) and the same center as
    ``crop``. It is the smallest such rectangle that contains ``crop``, so
    nothing the master shows is lost. When that rectangle is larger than the
    source it is scaled down about the center until it fits. Last, it is
    shifted the shortest distance needed to sit inside the source frame.
    """
    a = float(aspect)
    if crop.w / crop.h >= a:
        w, h = crop.w, crop.w / a
    else:
        w, h = crop.h * a, crop.h
    fit = min(1.0, source_w / w, source_h / h)
    w, h = w * fit, h * fit
    x = min(max(crop.cx - w / 2.0, 0.0), max(source_w - w, 0.0))
    y = min(max(crop.cy - h / 2.0, 0.0), max(source_h - h, 0.0))
    return Rect(x, y, w, h)


def even_round(value: float | int | Fraction) -> int:
    """The even whole number nearest a value. A tie goes to the multiple of 4 (round half to even on ``value / 2``)."""
    return 2 * round(to_fraction(value) / 2)


def snap_crop(rect: Rect, source_w: int, source_h: int) -> tuple[int, int, int, int]:
    """The crop the renderer applies for a rectangle: even whole pixels, inside the source.

    Width and height round to the nearest even number, at least 2 and at most
    the source size rounded down to even. Then x and y round to the nearest
    even number and are clamped so the rectangle stays inside the source. The
    validator's suggested fixes and the renderer's crop filter both come from
    this function, so a fix the validator prints is the crop that renders.
    """
    max_w = max(int(source_w) - int(source_w) % 2, 2)
    max_h = max(int(source_h) - int(source_h) % 2, 2)
    w = min(max(even_round(rect.w), 2), max_w)
    h = min(max(even_round(rect.h), 2), max_h)
    x = min(max(even_round(rect.x), 0), max_w - w)
    y = min(max(even_round(rect.y), 0), max_h - h)
    return x, y, w, h


def effective_crop(
    edl: Edl,
    seg: ClipSegment | StillSegment,
    rendition: Rendition,
    position: float,
    source_w: int,
    source_h: int,
) -> tuple[int, int, int, int]:
    """The source rectangle one rendition shows for a segment at a position from 0 to 1.

    Steps, in order:

    1. the rendition's crop override for the segment when it has one, else the
       segment's crop, else the largest centered rectangle of the master's
       shape (:func:`default_crop`), each taken at ``position`` with
       :func:`crop_at`;
    2. without an override, when the rendition's shape differs from the
       master's: ``keep_crop_center`` reshapes the rectangle inside the source
       (:func:`reframe_crop`); ``crop_master`` takes the centered window of
       the rectangle that has the rendition's shape;
    3. ``zoom`` punches in about the center (:func:`apply_zoom`);
    4. :func:`snap_crop` makes it even whole pixels inside the source.

    ``source_w`` and ``source_h`` are the source's display size from probe.
    The validator, the renderer and the connectors all call this.
    """
    master_aspect = edl.timeline.aspect
    rendition_aspect = Fraction(rendition.width, rendition.height)
    override = rendition.crops.get(seg.id)
    if override is not None:
        rect = crop_at(override, position)
    else:
        if seg.crop is not None:
            rect = crop_at(seg.crop, position)
        else:
            rect = default_crop(source_w, source_h, master_aspect)
        if rendition_aspect != master_aspect:
            if rendition.reframe == "crop_master":
                inner = default_crop(rect.w, rect.h, rendition_aspect)
                rect = Rect(rect.x + inner.x, rect.y + inner.y, inner.w, inner.h)
            else:
                rect = reframe_crop(rect, source_w, source_h, rendition_aspect)
    return snap_crop(apply_zoom(rect, seg.zoom), source_w, source_h)


@dataclass(frozen=True)
class GraphicsMap:
    """Maps master pixels to a rendition's pixels: ``rendition = master * scale + (dx, dy)``."""

    scale: float
    dx: float
    dy: float
    window: Rect
    """The part of the master canvas the rendition shows, in master pixels."""

    def point(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale + self.dx, y * self.scale + self.dy

    def length(self, value: float) -> float:
        return value * self.scale

    def rect(self, x: float, y: float, w: float, h: float) -> Rect:
        px, py = self.point(x, y)
        return Rect(px, py, w * self.scale, h * self.scale)


def graphics_map(timeline: Timeline, rendition: Rendition) -> GraphicsMap:
    """How graphics placed in master pixels land in a rendition.

    The rendition shows the largest centered window of the master canvas that
    has the rendition's shape, scaled to the rendition's size. A graphic that
    falls outside the window is cut off in that rendition; the validator
    warns about it.
    """
    mw, mh = float(timeline.width), float(timeline.height)
    rw, rh = float(rendition.width), float(rendition.height)
    window = default_crop(mw, mh, rw / rh)
    scale = rw / window.w
    return GraphicsMap(scale, -window.x * scale, -window.y * scale, window)


# ---------------------------------------------------------------- features

FEATURES: dict[str, str] = {
    "segment.still": "a video entry with kind still",
    "segment.card": "a video entry with kind card",
    "card.template": "template on a card",
    "speed.ramp": "speed written as [position, speed] keyframes",
    "clip.duration_fit": "duration on a clip",
    "crop.keyframes": "crop written as [position, [x, y, w, h]] keyframes",
    "segment.zoom": "zoom other than 1 on a clip or a still",
    "look.lut": "lut on a look",
    "look.filters": "filters on a look",
    "transition.dissolve": "a transitions entry with kind dissolve",
    "transition.dip": "a transitions entry with kind dip",
    "transition.spin": "a transitions entry with kind spin",
    "overlay.image": "an overlays entry with kind image",
    "overlay.clip": "an overlays entry with kind clip",
    "overlay.text": "an overlays entry with kind text",
    "overlay.fades": "fade_in or fade_out above 0 on an overlay",
    "captions.burn_in": "captions.cues with burn_in true",
    "captions.emphasis": "emphasis on a caption cue",
    "rendition.keep_crop_center": "a rendition of another shape with reframe keep_crop_center",
    "rendition.crop_master": "a rendition of another shape with reframe crop_master",
    "rendition.crop_overrides": "crops on a rendition",
    "audio.voice_file": "audio.voice.file",
    "audio.ambience": "an audio.ambience entry",
    "audio.music": "audio.music",
    "audio.duck": "audio.music.duck",
    "audio.sfx": "an audio.sfx entry",
    "anchor.beat": "a beat:N anchor",
    "anchor.caption": "a caption:N anchor",
}
"""Every optional rendering feature of edl/1 and the field that expresses it.

The freeze rule (module docstring) is enforced through this table. The renderer
exports ``RENDERED_FEATURES``, the names it implements. The validator rejects a
document that uses a feature outside that set with rule
``feature_not_rendered`` and a fix that says to remove the field; it never
promises a version. ``tests/test_freeze.py`` fails while a name here is
missing from ``RENDERED_FEATURES`` or has no example edit that uses it, and
the remedy is to implement it or to delete the field from this module.
"""


def _is_keyed(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], (list, tuple))


def features_used(edl: Edl) -> dict[str, list[str]]:
    """Which optional features a document uses, each with the JSON pointers that use it.

    Keys are names from :data:`FEATURES`. The validator compares them with the
    renderer's ``RENDERED_FEATURES`` so that no field is ever silently ignored.
    """
    used: dict[str, list[str]] = {}

    def add(feature: str, *parts: str | int) -> None:
        used.setdefault(feature, []).append(pointer(*parts))

    def anchors(value: Any, *parts: str | int) -> None:
        if isinstance(value, str):
            if value.startswith("beat:"):
                add("anchor.beat", *parts)
            elif value.startswith("caption:"):
                add("anchor.caption", *parts)

    for i, seg in enumerate(edl.video):
        if isinstance(seg, StillSegment):
            add("segment.still", "video", i)
        elif isinstance(seg, CardSegment):
            add("segment.card", "video", i)
            if seg.template:
                add("card.template", "video", i, "template")
        if isinstance(seg, ClipSegment):
            if not isinstance(seg.speed, (int, float)):
                add("speed.ramp", "video", i, "speed")
            if seg.duration is not None:
                add("clip.duration_fit", "video", i, "duration")
        if not isinstance(seg, CardSegment):
            if _is_keyed(seg.crop):
                add("crop.keyframes", "video", i, "crop")
            if seg.zoom != 1.0:
                add("segment.zoom", "video", i, "zoom")
    for lid, look in edl.looks.items():
        if look.lut:
            add("look.lut", "looks", lid, "lut")
        if look.filters:
            add("look.filters", "looks", lid, "filters")
    for i, tr in enumerate(edl.transitions):
        if tr.kind != "cut":
            add(f"transition.{tr.kind}", "transitions", i)
    for i, ov in enumerate(edl.overlays):
        add(f"overlay.{ov.kind}", "overlays", i)
        if ov.fade_in > 0 or ov.fade_out > 0:
            add("overlay.fades", "overlays", i)
        anchors(ov.from_, "overlays", i, "from")
        anchors(ov.to, "overlays", i, "to")
    if edl.captions and edl.captions.cues:
        if edl.captions.burn_in:
            add("captions.burn_in", "captions")
        for i, cue in enumerate(edl.captions.cues):
            if cue.emphasis:
                add("captions.emphasis", "captions", "cues", i, "emphasis")
    for i, rend in enumerate(edl.renditions):
        same_shape = rend.width * edl.timeline.height == rend.height * edl.timeline.width
        if not same_shape:
            add(f"rendition.{rend.reframe}", "renditions", i, "reframe")
        if rend.crops:
            add("rendition.crop_overrides", "renditions", i, "crops")
    audio = edl.audio
    if audio.voice.file:
        add("audio.voice_file", "audio", "voice", "file")
        anchors(audio.voice.start, "audio", "voice", "start")
    for i, bed in enumerate(audio.ambience):
        add("audio.ambience", "audio", "ambience", i)
        anchors(bed.start, "audio", "ambience", i, "start")
        anchors(bed.end, "audio", "ambience", i, "end")
    if audio.music:
        add("audio.music", "audio", "music")
        if audio.music.duck:
            add("audio.duck", "audio", "music", "duck")
        anchors(audio.music.start, "audio", "music", "start")
        anchors(audio.music.end, "audio", "music", "end")
    for i, sfx in enumerate(audio.sfx):
        add("audio.sfx", "audio", "sfx", i)
        anchors(sfx.at, "audio", "sfx", i, "at")
    return used

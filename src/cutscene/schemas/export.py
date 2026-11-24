"""What an export produces and what a connector receives. Used by modules C1, C2 and C3."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from cutscene.schemas.base import Model, Sha256, unit

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.core.edl import Edl
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "EXPORT_TARGETS",
    "ExportRequest",
    "ExportResult",
    "ExportTarget",
    "ExportedFile",
    "Fidelity",
    "RoundTrip",
]

ExportTarget = Literal["otio", "fcpxml", "srt", "vtt", "capcut", "remotion"]

EXPORT_TARGETS: dict[str, str] = {
    "srt": "cutscene.connectors.srt",
    "vtt": "cutscene.connectors.srt",
    "otio": "cutscene.connectors.otio",
    "fcpxml": "cutscene.connectors.fcpxml",
    "capcut": "cutscene.connectors.capcut",
    "remotion": "cutscene.connectors.remotion",
}
"""Which module handles each target. Each module exports ``export(request: ExportRequest) -> ExportResult``."""


class Fidelity(Model):
    """What survived the trip to another format. Every part of the edit appears in exactly one list."""

    kept: list[str] = Field(
        default_factory=list,
        description="Parts of the edit the target holds exactly.",
        examples=[["clip source ranges", "track order", "cue text and times"]],
    )
    approximated: list[str] = Field(
        default_factory=list,
        description="Parts written in a nearby form, each with how.",
        examples=[["speed ramp on v3: 6 constant-speed pieces cut at its keyframes"]],
    )
    dropped: list[str] = Field(
        default_factory=list,
        description="Parts the target cannot hold, each with where they went.",
        examples=[["look room_warm: written beside the file as room_warm.cube with a marker"]],
    )


class RoundTrip(Model):
    """The result of reading the written files back and comparing them with the edit."""

    ok: bool | None = Field(
        description="True: the readback matches. False: it does not. None: the readback could not run here, with the reason in detail."
    )
    detail: str = Field(
        description="What was compared and what was found.",
        examples=[
            "Read back with opentimelineio 0.18.1: duration within 1 frame, 4 of 4 source ranges match."
        ],
    )
    checked: list[str] = Field(
        default_factory=list,
        description="The properties that were compared.",
        examples=[["duration", "source ranges", "clip order"]],
    )


class ExportedFile(Model):
    """One file an export wrote."""

    path: str = Field(description="The file.", examples=["out/export/day1.otio"])
    sha256: Sha256 = Field(description="sha256 of the file.")
    size_bytes: int = Field(ge=0, description="File size.", json_schema_extra=unit("bytes"))
    role: str = Field(
        description="What the file is: timeline, captions, lut, project, readme, media, backup or media_link.",
        examples=["timeline"],
    )


class ExportResult(Model):
    """export/1: what an export wrote and how faithful it is.

    A connector returns this, and the dispatcher writes it as ``export.json``.
    The ``export`` tool returns the shorter ``ExportOutput``.
    """

    schema_: Literal["export/1"] = Field(
        default="export/1", alias="schema", description="Format name and version."
    )
    target: ExportTarget = Field(description="The format written.")
    files: list[ExportedFile] = Field(default_factory=list, description="Every file written.")
    fidelity: Fidelity = Field(
        default_factory=Fidelity, description="What was kept, approximated and dropped."
    )
    round_trip: RoundTrip = Field(description="The readback's result.")
    app_versions: dict[str, str] = Field(
        default_factory=dict,
        description="Library and app versions the export was written for or read back with.",
        examples=[{"opentimelineio": "0.18.1"}],
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Anything the user needs to do or know, such as a license term.",
    )


@dataclass(frozen=True)
class ExportRequest:
    """Everything a connector needs. The dispatcher builds it; a connector never resolves paths itself.

    ``out_dir`` is already checked against the output root and exists.
    ``media`` maps each source id to its probe result, so a connector knows
    frame rates and durations without probing. ``layout`` is
    ``cutscene.core.edl.layout(edl)``.
    """

    edl: Edl
    target: str
    out_dir: Path
    config: Config
    media: Mapping[str, MediaInfo]
    name: str = "edit"
    """Base name for the files written, without an extension."""
    pack: PackBundle | None = None
    overwrite: bool = False
    options: Mapping[str, Any] = field(default_factory=dict)
    """Target-specific options, such as ``{"template": "<draft folder>"}`` for CapCut."""

"""What probe reports about a file, and what a contact sheet holds. Produced by module M1."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from cutscene.schemas.base import JsonObject, Model, RationalStr, Sha256, unit

__all__ = [
    "HDR_NAMES",
    "HDR_TRANSFERS",
    "AudioInfo",
    "ContactSheet",
    "MediaInfo",
    "MediaReport",
    "ProbeSkip",
    "SampleFile",
    "SampleManifest",
    "SheetTile",
    "VideoInfo",
]

HDR_TRANSFERS: frozenset[str] = frozenset({"arib-std-b67", "smpte2084"})
"""Transfer characteristics that mark HDR footage: HLG and PQ, as ffprobe names them."""

HDR_NAMES: dict[str, str] = {"arib-std-b67": "hlg", "smpte2084": "pq"}
"""The short name probe prints for each HDR transfer."""


class VideoInfo(Model):
    """The first video stream of a file (attached pictures are skipped)."""

    codec: str = Field(description="Codec name as ffprobe reports it.", examples=["hevc"])
    profile: str | None = Field(default=None, description="Codec profile.", examples=["Main 10"])
    pix_fmt: str | None = Field(default=None, description="Pixel format.", examples=["yuv420p10le"])
    bit_depth: int | None = Field(
        default=None, description="Bits per sample.", examples=[10], json_schema_extra=unit("bits")
    )
    stored_width: int = Field(
        description="Width of the stored picture, before rotation.",
        examples=[3840],
        json_schema_extra=unit("pixels"),
    )
    stored_height: int = Field(
        description="Height of the stored picture, before rotation.",
        examples=[2160],
        json_schema_extra=unit("pixels"),
    )
    width: int = Field(
        description="Display width, after rotation metadata. Crops use this orientation.",
        examples=[2160],
        json_schema_extra=unit("pixels"),
    )
    height: int = Field(
        description="Display height, after rotation metadata.",
        examples=[3840],
        json_schema_extra=unit("pixels"),
    )
    rotation: Literal[0, 90, 180, 270] = Field(
        default=0,
        description="Rotation metadata as ffprobe reports it, taken modulo 360 (so -90 reads 270). ffmpeg applies it when decoding.",
        examples=[270],
        json_schema_extra=unit("degrees"),
    )
    fps: RationalStr | None = Field(
        default=None,
        description="Frame rate as a reduced rational: the nominal rate when the average is within 0.05% of it, else the average. None for a still image.",
        examples=["120/1"],
        json_schema_extra=unit("frames per second"),
    )
    frames: int | None = Field(
        default=None,
        description="Frame count: the container's count when it has one, else duration times frame rate, rounded.",
        examples=[3600],
        json_schema_extra=unit("frames"),
    )
    color_primaries: str | None = Field(
        default=None, description="Color primaries tag.", examples=["bt2020"]
    )
    color_transfer: str | None = Field(
        default=None, description="Transfer characteristics tag.", examples=["arib-std-b67"]
    )
    color_matrix: str | None = Field(
        default=None,
        description="Matrix coefficients tag (ffprobe's color_space).",
        examples=["bt2020nc"],
    )
    color_range: str | None = Field(
        default=None, description="Color range tag: tv or pc.", examples=["tv"]
    )
    hdr: bool = Field(
        default=False, description="True when the transfer is HLG (arib-std-b67) or PQ (smpte2084)."
    )


class AudioInfo(Model):
    """The first audio stream of a file."""

    codec: str = Field(description="Codec name as ffprobe reports it.", examples=["aac"])
    sample_rate: int = Field(
        description="Samples per second.", examples=[48000], json_schema_extra=unit("Hz")
    )
    channels: int = Field(description="Channel count.", examples=[2])
    channel_layout: str | None = Field(
        default=None, description="Channel layout name.", examples=["stereo"]
    )
    duration_s: float | None = Field(
        default=None,
        description="Stream duration.",
        examples=[30.03],
        json_schema_extra=unit("seconds"),
    )
    lufs: float | None = Field(
        default=None,
        description="Integrated loudness. Measured only when probe is asked for loudness; None for digital silence.",
        examples=[-19.4],
        json_schema_extra=unit("LUFS"),
    )
    true_peak_db: float | None = Field(
        default=None,
        description="True peak. Measured only when probe is asked for loudness; None for digital silence.",
        examples=[-2.1],
        json_schema_extra=unit("dBTP"),
    )
    silent: bool | None = Field(
        default=None,
        description="True when every decoded sample is zero. Measured only when probe is asked for loudness.",
    )


class MediaInfo(Model):
    """One probed file."""

    path: str = Field(
        description="The file, as tools print paths: relative to the project folder when inside it.",
        examples=["footage/interview_01.mov"],
    )
    kind: Literal["video", "audio", "image"] = Field(
        description="What the file is, from its streams."
    )
    sha256: Sha256 | None = Field(
        default=None,
        description="Fingerprint of the file. Present when probe was asked to hash or the hash was already cached. See hash_kind.",
    )
    hash_kind: Literal["full", "head_tail_8mb"] = Field(
        default="full",
        description="full: sha256 of the whole file (files under 2 GB). head_tail_8mb: sha256 of the size plus the first and last 8 MB.",
    )
    mtime_ns: int | None = Field(
        default=None,
        description="Modification time when the file was probed. With path and size_bytes it keys the hash cache.",
        json_schema_extra=unit("nanoseconds since 1970"),
    )
    size_bytes: int = Field(
        description="File size.", examples=[104857600], json_schema_extra=unit("bytes")
    )
    container: str = Field(
        description="Container format name as ffprobe reports it.",
        examples=["mov,mp4,m4a,3gp,3g2,mj2"],
    )
    duration_s: float | None = Field(
        default=None,
        description="Container duration. None for a still image.",
        examples=[30.03],
        json_schema_extra=unit("seconds"),
    )
    video: VideoInfo | None = Field(
        default=None, description="The first video stream, when there is one."
    )
    audio: AudioInfo | None = Field(
        default=None, description="The first audio stream, when there is one."
    )
    extra: JsonObject = Field(
        default_factory=dict,
        description="Anything else the prober wants to keep. Other modules do not rely on it.",
    )


class ProbeSkip(Model):
    """A path probe matched but could not read as media."""

    path: str = Field(description="The path as given.")
    reason: str = Field(description="Why it was skipped.", examples=["not a media file"])


class MediaReport(Model):
    """media/1: the full result of one probe call. The probe tool returns a table and the path of this file."""

    schema_: Literal["media/1"] = Field(
        default="media/1", alias="schema", description="Format name and version."
    )
    files: list[MediaInfo] = Field(
        default_factory=list, description="One entry per media file found, sorted by path."
    )
    skipped: list[ProbeSkip] = Field(
        default_factory=list, description="Paths that matched but could not be read as media."
    )


class SheetTile(Model):
    """One frame on a contact sheet."""

    index: int = Field(
        description="Position on the sheet, left to right then top to bottom, from 0."
    )
    file: int = Field(default=0, description="Index into the sheet's sources of the file shown.")
    time_s: float = Field(
        description="Source time of the frame.", examples=[12.5], json_schema_extra=unit("seconds")
    )
    x: int = Field(
        description="Left edge of the tile on the sheet.", json_schema_extra=unit("pixels")
    )
    y: int = Field(
        description="Top edge of the tile on the sheet.", json_schema_extra=unit("pixels")
    )
    w: int = Field(description="Tile width.", json_schema_extra=unit("pixels"))
    h: int = Field(description="Tile height.", json_schema_extra=unit("pixels"))


class ContactSheet(Model):
    """A grid of frames from one or more files, with each tile's time drawn on it.

    This is what ``cutscene.core.sheets.contact_sheet`` returns. The
    ``contact_sheet`` tool returns a shorter form (``ContactSheetOutput``).
    """

    png: str = Field(
        description="Path of the sheet image.", examples=["out/.cache/sheets/3f9a1c0b7e2d4a61.png"]
    )
    sources: list[str] = Field(description="The files the frames came from, by index.")
    width: int = Field(description="Sheet width.", json_schema_extra=unit("pixels"))
    height: int = Field(description="Sheet height.", json_schema_extra=unit("pixels"))
    cols: int = Field(description="Tiles per row.")
    rows: int = Field(description="Rows of tiles.")
    tiles: list[SheetTile] = Field(description="The tiles in reading order.")
    dropped: int = Field(
        default=0, ge=0, description="Frames asked for that did not fit on the sheet."
    )
    image_tokens: dict[str, int] = Field(
        default_factory=dict,
        description="Estimated tokens this image costs, by provider (anthropic, openai), from each provider's published rule.",
        examples=[{"anthropic": 1229, "openai": 1105}],
    )
    cached: bool = Field(default=False, description="True when the sheet came from the cache.")


class SampleFile(Model):
    """One file of the committed sample set."""

    path: str = Field(
        description="The file, relative to the manifest's folder, with forward slashes.",
        examples=["clips/look_03.mp4"],
    )
    sha256: Sha256 = Field(description="sha256 of the file.")
    size_bytes: int = Field(ge=0, description="File size.", json_schema_extra=unit("bytes"))
    kind: Literal["video", "audio", "image", "json"] = Field(description="What the file is.")
    role: str = Field(
        description="What the demo uses it for.",
        examples=["lineup", "ramp", "grade", "carousel", "music", "transcript"],
    )
    duration_s: float | None = Field(
        default=None, description="Length, for video and audio.", json_schema_extra=unit("seconds")
    )
    fps: RationalStr | None = Field(default=None, description="Frame rate, for video.")
    width: int | None = Field(
        default=None, description="Display width.", json_schema_extra=unit("pixels")
    )
    height: int | None = Field(
        default=None, description="Display height.", json_schema_extra=unit("pixels")
    )


class SampleManifest(Model):
    """sample/1: ``examples/media/manifest.json``, the list of the committed sample set.

    The sample set is real footage its owner licensed for this repository. The
    demo and the README visuals are rendered from it. Automated tests never
    read it; they use the generated set from ``cutscene.core.synth``. The
    privacy scan allows a file over 5 MB only when this manifest lists it.
    """

    schema_: Literal["sample/1"] = Field(
        default="sample/1", alias="schema", description="Format name and version."
    )
    license: str = Field(
        description="The media license file, relative to the manifest's folder.",
        examples=["LICENSE.md"],
    )
    rights_holder: str = Field(description="Who owns the footage.")
    files: list[SampleFile] = Field(description="Every media file of the set.")
    edits: list[str] = Field(
        default_factory=list,
        description="The demo's edit lists and posts, relative to the manifest's folder.",
        examples=[["../demo/lineup_reel.json"]],
    )
    note: str = Field(default="", description="Anything a reader should know about the set.")

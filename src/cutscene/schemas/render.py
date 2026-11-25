"""The renderer's plan, its exchange types, provenance rows and the receipt.

Produced by module M5 (plan, provenance, receipt), M6 (placed graphics and
cutaways) and M7 (the audio result). Read by M8 (checks), the connectors and
the benchmark.

Frames in these models are output frames on the timeline's grid unless a field
says source. A frame range's end is exclusive.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from cutscene.schemas.audio import LoudnessReport
from cutscene.schemas.base import JsonObject, Model, RationalStr, Sha256, unit

__all__ = [
    "PROVENANCE_COLUMNS",
    "AssetReceipt",
    "AudioResult",
    "EncodeSettings",
    "FfmpegBuild",
    "FrameRef",
    "Machine",
    "OverlayLayers",
    "PlacedCutaway",
    "PlacedGraphic",
    "PlannedRendition",
    "PlannedSegment",
    "PlannedTransition",
    "ProvenanceRow",
    "Receipt",
    "RenderPlan",
    "RenderResult",
    "RenditionOutput",
    "SourceReceipt",
    "StemOutput",
    "Timings",
    "Verification",
]

PROVENANCE_COLUMNS: tuple[str, ...] = (
    "out_frame",
    "rendition",
    "kind",
    "source_id",
    "source_frame",
    "transform_id",
)
"""Header of ``provenance.csv``, in order. A blend row joins its ids and its frames with ``+`` in matching order."""

_FRAMES = unit("frames")
_SECONDS = unit("seconds")
_PIXELS = unit("pixels")

# ---------------------------------------------------------------- plan


class PlannedSegment(Model):
    """One storyline segment, snapped to the output grid and to its source's frames."""

    index: int = Field(
        ge=0, description="Zero-based position in the storyline. cut:index is this segment's start."
    )
    id: str = Field(description="The segment's id.")
    kind: Literal["clip", "still", "card"] = Field(description="Segment kind.")
    start_frame: int = Field(ge=0, description="First output frame.", json_schema_extra=_FRAMES)
    end_frame: int = Field(
        ge=0, description="Output frame after the last one.", json_schema_extra=_FRAMES
    )
    start_s: float = Field(ge=0.0, description="Time of start_frame.", json_schema_extra=_SECONDS)
    end_s: float = Field(ge=0.0, description="Time of end_frame.", json_schema_extra=_SECONDS)
    source_id: str | None = Field(default=None, description="The source it shows. None for a card.")
    source_fps: RationalStr | None = Field(
        default=None, description="The source's frame rate. None for stills and cards."
    )
    source_in_frame: int | None = Field(
        default=None,
        description="First source frame of the span, after snapping.",
        json_schema_extra=_FRAMES,
    )
    source_out_frame: int | None = Field(
        default=None,
        description="Source frame after the last one of the span.",
        json_schema_extra=_FRAMES,
    )
    min_real_fps: float | None = Field(
        default=None,
        description="Distinct source frames per output second at the segment's slowest point: source rate times slowest speed, capped at the timeline rate.",
        json_schema_extra=unit("frames per second"),
    )
    audio_bus: Literal["voice", "ambience", "none"] = Field(
        default="none", description="Where the clip's own sound goes."
    )
    look: str | None = Field(default=None, description="The look id applied.")
    hdr_route: str | None = Field(
        default=None,
        description="The HDR to SDR route used for this source (zscale, libplacebo or scale_vt). None for SDR sources.",
    )
    beat_offset_s: float | None = Field(
        default=None,
        description="Signed distance from this segment's start to the nearest beat. None without a beat grid.",
        json_schema_extra=_SECONDS,
    )

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


class PlannedTransition(Model):
    """A transition, as the frames it covers."""

    into: str = Field(description="The segment it leads into, or end.")
    kind: Literal["cut", "dissolve", "dip", "spin"] = Field(description="Transition kind.")
    cut_frame: int = Field(
        ge=0, description="The output frame of the cut it sits on.", json_schema_extra=_FRAMES
    )
    start_frame: int = Field(
        ge=0, description="First output frame it touches.", json_schema_extra=_FRAMES
    )
    end_frame: int = Field(
        ge=0, description="Output frame after the last one it touches.", json_schema_extra=_FRAMES
    )


class PlannedRendition(Model):
    """One output file the render will write."""

    id: str = Field(description="Rendition id.")
    width: int = Field(
        description="Output width. In a draft render this is half the rendition's width, rounded to even.",
        json_schema_extra=_PIXELS,
    )
    height: int = Field(description="Output height.", json_schema_extra=_PIXELS)
    reframe: Literal["keep_crop_center", "crop_master"] = Field(
        description="The reframe rule in force."
    )
    path: str = Field(
        description="Where the file will be written.", examples=["out/talking_head_9x16.mp4"]
    )


class RenderPlan(Model):
    """What a render will do, before any frame is made. ``render --plan`` prints ``text``."""

    schema_: Literal["plan/1"] = Field(
        default="plan/1", alias="schema", description="Format name and version."
    )
    edl_sha256: Sha256 = Field(description="sha256 of the edit list's canonical JSON.")
    draft: bool = Field(description="True for a half-size draft from proxies.")
    scale: float = Field(
        description="Output size over rendition size: 1.0 for a final, 0.5 for a draft."
    )
    fps: RationalStr = Field(description="Timeline frame rate.")
    total_frames: int = Field(
        ge=0, description="Frames in every output.", json_schema_extra=_FRAMES
    )
    duration_s: float = Field(
        ge=0.0, description="Length of every output.", json_schema_extra=_SECONDS
    )
    cut_frames: list[int] = Field(
        description="Frame of every boundary: entry k is cut:k. One more entry than segments."
    )
    segments: list[PlannedSegment] = Field(description="The storyline, snapped.")
    transitions: list[PlannedTransition] = Field(
        default_factory=list, description="Transitions other than plain cuts."
    )
    renditions: list[PlannedRendition] = Field(description="The output files.")
    beats_s: list[float] = Field(
        default_factory=list,
        description="Beats of the music on the output timeline. Empty without a beat grid.",
    )
    warnings: list[str] = Field(
        default_factory=list, description="Things worth a look that do not stop the render."
    )
    text: str = Field(
        default="",
        description="The plan as a table for a person or an agent: one line per segment with its cut time, beat offset and slowest real frame rate.",
    )


# ---------------------------------------------------------------- graphics and audio exchange


class PlacedGraphic(Model):
    """One RGBA image placed on one rendition for a range of frames. M6 makes these; M5 composites them."""

    ref: str = Field(
        description="JSON pointer of the edit list item it came from.",
        examples=["/captions/cues/3"],
    )
    role: Literal["overlay", "caption", "text"] = Field(
        description="What it is. Captions are composited above overlays and text."
    )
    png: str = Field(description="Path of an RGBA PNG that is exactly w by h pixels.")
    sha256: Sha256 = Field(description="sha256 of the PNG file.")
    x: int = Field(description="Left edge on the rendition.", json_schema_extra=_PIXELS)
    y: int = Field(description="Top edge on the rendition.", json_schema_extra=_PIXELS)
    w: int = Field(gt=0, description="Width on the rendition.", json_schema_extra=_PIXELS)
    h: int = Field(gt=0, description="Height on the rendition.", json_schema_extra=_PIXELS)
    start_frame: int = Field(
        ge=0, description="First output frame it is on.", json_schema_extra=_FRAMES
    )
    end_frame: int = Field(
        ge=0, description="Output frame after the last one it is on.", json_schema_extra=_FRAMES
    )
    opacity: float = Field(default=1.0, ge=0.0, le=1.0, description="Opacity from 0 to 1.")
    fade_in_frames: int = Field(
        default=0,
        ge=0,
        description="Frames of fade-in from start_frame.",
        json_schema_extra=_FRAMES,
    )
    fade_out_frames: int = Field(
        default=0,
        ge=0,
        description="Frames of fade-out before end_frame.",
        json_schema_extra=_FRAMES,
    )
    text: str | None = Field(
        default=None,
        description="The words drawn, for captions and text. Checks compare it with the cue.",
    )
    lines: list[str] = Field(
        default_factory=list, description="The text as wrapped lines, for the caption layout check."
    )


class PlacedCutaway(Model):
    """A video overlay, resolved to frames and rendition pixels. M6 resolves it; M5 renders the video."""

    ref: str = Field(description="JSON pointer of the overlay.", examples=["/overlays/1"])
    source_id: str = Field(description="The source it shows.")
    in_s: float = Field(
        ge=0.0, description="Where it starts in its source.", json_schema_extra=_SECONDS
    )
    speed: float = Field(gt=0.0, description="Constant playback rate.")
    crop: tuple[int, int, int, int] | None = Field(
        default=None,
        description="Source crop [x, y, w, h] in display pixels, even whole numbers, already reshaped for this rendition.",
    )
    look: str | None = Field(default=None, description="The look id to apply.")
    x: int = Field(description="Left edge on the rendition.", json_schema_extra=_PIXELS)
    y: int = Field(description="Top edge on the rendition.", json_schema_extra=_PIXELS)
    w: int = Field(gt=0, description="Width on the rendition.", json_schema_extra=_PIXELS)
    h: int = Field(gt=0, description="Height on the rendition.", json_schema_extra=_PIXELS)
    start_frame: int = Field(
        ge=0, description="First output frame it is on.", json_schema_extra=_FRAMES
    )
    end_frame: int = Field(
        ge=0, description="Output frame after the last one it is on.", json_schema_extra=_FRAMES
    )
    opacity: float = Field(default=1.0, ge=0.0, le=1.0, description="Opacity from 0 to 1.")
    fade_in_frames: int = Field(
        default=0, ge=0, description="Frames of fade-in.", json_schema_extra=_FRAMES
    )
    fade_out_frames: int = Field(
        default=0, ge=0, description="Frames of fade-out.", json_schema_extra=_FRAMES
    )
    audio: Literal["none", "ambience"] = Field(
        default="none", description="Where its own sound goes."
    )
    gain_db: float = Field(
        default=0.0, description="Gain on its own sound.", json_schema_extra=unit("dB")
    )


class OverlayLayers(Model):
    """Everything drawn over the storyline on one rendition, in drawing order."""

    rendition: str = Field(description="The rendition these are placed on.")
    graphics: list[PlacedGraphic] = Field(
        default_factory=list, description="Images and text, bottom to top. Captions come last."
    )
    cutaways: list[PlacedCutaway] = Field(
        default_factory=list,
        description="Video overlays, bottom to top. They sit under every graphic.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Things worth a look, such as a cue that had to shrink to fit.",
    )


class StemOutput(Model):
    """One audio file the mix produced."""

    bus: Literal["voice", "ambience", "music", "sfx", "mix"] = Field(
        description="Which bus it holds. mix is the mastered program."
    )
    path: str = Field(description="Path of a 48 kHz stereo WAV as long as the timeline.")
    sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the file. Checks measure a stem only when it matches; a stem without it cannot be vouched for.",
    )
    duration_s: float = Field(ge=0.0, description="Length.", json_schema_extra=_SECONDS)
    silent: bool = Field(
        default=False, description="True when the bus has no sound at all in this edit."
    )


class AudioResult(Model):
    """The audio graph's output. M7 makes it; M5 encodes ``mix`` into every rendition."""

    mix: str = Field(
        description="Path of the mastered program: 48 kHz stereo WAV, exactly total_frames long."
    )
    sample_rate: int = Field(
        default=48000, description="Sample rate of every file.", json_schema_extra=unit("Hz")
    )
    duration_s: float = Field(ge=0.0, description="Length of the mix.", json_schema_extra=_SECONDS)
    stems: list[StemOutput] = Field(
        default_factory=list,
        description="The buses before the final mix, for checks: voice, ambience, music (after ducking) and sfx. Each is as long as the mix.",
    )
    loudness: LoudnessReport = Field(
        description="Loudness of the mix after mastering, measured on the WAV."
    )
    master_gain_db: float = Field(
        default=0.0,
        description="Gain the second loudness pass applied.",
        json_schema_extra=unit("dB"),
    )
    normalization: Literal["linear"] = Field(
        default="linear",
        description="The mode loudnorm's second pass reported. The render fails when it is not linear, so a receipt only ever holds linear.",
    )
    lra_target_lu: float | None = Field(
        default=None,
        description="The loudness range target given to the second pass: the larger of the measured range and 7.",
        json_schema_extra=unit("LU"),
    )
    limiter: bool = Field(
        default=False,
        description="True when the true-peak limiter ran before the second pass because the gain would have passed the ceiling.",
    )
    crossfades: int = Field(default=0, ge=0, description="Cuts that got a crossfade.")
    has_voice: bool = Field(
        default=False, description="True when any clip or file feeds the voice bus."
    )
    warnings: list[str] = Field(
        default_factory=list, description="Things worth a look, such as a limiter that worked hard."
    )


# ---------------------------------------------------------------- provenance


class FrameRef(Model):
    """One source frame."""

    source_id: str = Field(description="A source id, or the segment id for a card.")
    frame: int = Field(
        ge=0,
        description="Zero-based frame number in that source. 0 for a still or a card.",
        json_schema_extra=_FRAMES,
    )


class ProvenanceRow(Model):
    """One row of ``provenance.csv``: where one output frame of one rendition came from."""

    out_frame: int = Field(ge=0, description="Zero-based output frame.", json_schema_extra=_FRAMES)
    rendition: str = Field(description="Rendition id.")
    kind: Literal["clip", "still", "card", "graphic", "blend"] = Field(
        description="clip: one frame of a video source. still: a photo. card: a card cutscene drew. graphic: a pack image shown as the picture. blend: a transition frame made from two sources."
    )
    sources: list[FrameRef] = Field(
        min_length=1,
        description="The source frames behind this output frame: one, or two for a blend, outgoing first.",
    )
    transform_id: str = Field(
        description="Key into the receipt's transforms table: the crop, scale, look and route applied.",
        examples=["t3f9a1c"],
    )

    @property
    def source_id(self) -> str:
        """The CSV cell: ids joined with ``+``."""
        return "+".join(ref.source_id for ref in self.sources)

    @property
    def source_frame(self) -> str:
        """The CSV cell: frames joined with ``+``, in the order of ``source_id``."""
        return "+".join(str(ref.frame) for ref in self.sources)


# ---------------------------------------------------------------- receipt


class FfmpegBuild(Model):
    """The ffmpeg build that rendered. Output depends on it."""

    version: str = Field(description="Version token from ffmpeg -version.", examples=["8.1"])
    configuration_sha256: Sha256 = Field(description="sha256 of the build's configuration line.")


class Machine(Model):
    """The machine that rendered. GPU routes give the same pixels only on the same chip and OS build."""

    os: str = Field(description="Operating system name.", examples=["macOS"])
    os_build: str = Field(
        description="Operating system version and build.", examples=["26.5 (25F71)"]
    )
    chip: str = Field(
        description="Processor name, with no host or user name.", examples=["Apple M4"]
    )


class EncodeSettings(Model):
    """How the final files were encoded."""

    video_codec: str = Field(default="libx264", description="Video encoder.")
    profile: str = Field(default="high", description="Encoder profile.")
    preset: str = Field(description="Encoder preset.", examples=["medium"])
    crf: int = Field(description="Constant rate factor.", examples=[16])
    pix_fmt: str = Field(default="yuv420p", description="Pixel format.")
    threads: int = Field(
        description="Pinned encoder thread count. Bytes are stable for one count, not across counts.",
        examples=[4],
    )
    audio_codec: str = Field(default="aac", description="Audio encoder.")
    audio_bitrate: str = Field(default="192k", description="Audio bitrate.")
    audio_coder: str | None = Field(
        default=None,
        description="AAC coder when not ffmpeg's default (twoloop): fast, chosen when a trial encode of the mix passed its true-peak ceiling.",
    )
    bitexact: bool = Field(
        default=True,
        description="True when version strings and metadata were left out so bytes are stable.",
    )


class SourceReceipt(Model):
    """One source file a render read."""

    id: str = Field(description="Source id.")
    path: str = Field(description="The path as written in the edit list.")
    sha256: Sha256 = Field(description="Fingerprint of the file that was read.")
    hash_kind: Literal["full", "head_tail_8mb"] = Field(
        default="full", description="How the fingerprint was taken."
    )
    fps: RationalStr | None = Field(default=None, description="Frame rate. None for an image.")
    frames: int | None = Field(default=None, description="Frame count.", json_schema_extra=_FRAMES)
    hdr_route: str | None = Field(
        default=None, description="HDR to SDR route used, for an HDR source."
    )
    proxy: str | None = Field(
        default=None, description="The proxy file a draft render read in place of the source."
    )


class AssetReceipt(Model):
    """One other file a render read: a LUT, an image, a template, a font, a sound."""

    ref: str = Field(
        description="JSON pointer of the field that named it.", examples=["/overlays/0/image"]
    )
    path: str = Field(
        description="The path as written in the edit list.", examples=["pack:logos/bug.png"]
    )
    sha256: Sha256 = Field(description="sha256 of the file that was read.")
    role: Literal[
        "lut", "image", "template", "style", "font", "voice", "ambience", "music", "sfx"
    ] = Field(description="What it was used for.")
    license: str | None = Field(default=None, description="The license its pack lists for it.")


class RenditionOutput(Model):
    """One rendered file, as verified by reading it back."""

    rendition: str = Field(description="Rendition id.")
    path: str = Field(description="The file.", examples=["out/talking_head_9x16.mp4"])
    sha256: Sha256 = Field(description="sha256 of the file.")
    size_bytes: int = Field(ge=0, description="File size.", json_schema_extra=unit("bytes"))
    width: int = Field(description="Decoded width.", json_schema_extra=_PIXELS)
    height: int = Field(description="Decoded height.", json_schema_extra=_PIXELS)
    fps: RationalStr = Field(description="Frame rate.")
    frames: int = Field(
        ge=0, description="Frames counted by a full decode.", json_schema_extra=_FRAMES
    )
    duration_s: float = Field(ge=0.0, description="frames over fps.", json_schema_extra=_SECONDS)
    framemd5_sha256: str = Field(
        description="One sha256 over the per-frame MD5 digests of the decoded video. Equal values mean identical pixels."
    )
    lufs: float | None = Field(
        default=None,
        description="Integrated loudness of the encoded file.",
        json_schema_extra=unit("LUFS"),
    )
    true_peak_db: float | None = Field(
        default=None, description="True peak of the encoded file.", json_schema_extra=unit("dBTP")
    )


class Verification(Model):
    """What the readback found. The render reports ok only when all of it holds."""

    decoded: bool = Field(
        description="Every output decoded from the first frame to the last without an error."
    )
    frames_match_provenance: bool = Field(
        description="Each output's decoded frame count equals its provenance rows."
    )
    duration_delta_frames: int = Field(
        description="Largest difference, over the outputs, between the decoded frame count and the plan's.",
        json_schema_extra=_FRAMES,
    )
    audio_matches_video: bool = Field(
        default=True, description="Each output's audio is within one frame of its video's length."
    )


class Timings(Model):
    """Where the render's wall time went."""

    plan_ms: int = Field(
        default=0, ge=0, description="Probing and planning.", json_schema_extra=unit("milliseconds")
    )
    video_ms: int = Field(
        default=0,
        ge=0,
        description="Segments, graphics and compositing.",
        json_schema_extra=unit("milliseconds"),
    )
    audio_ms: int = Field(
        default=0, ge=0, description="The audio graph.", json_schema_extra=unit("milliseconds")
    )
    encode_ms: int = Field(
        default=0, ge=0, description="Final encodes.", json_schema_extra=unit("milliseconds")
    )
    verify_ms: int = Field(
        default=0, ge=0, description="Readback.", json_schema_extra=unit("milliseconds")
    )
    total_ms: int = Field(
        default=0, ge=0, description="Everything.", json_schema_extra=unit("milliseconds")
    )


class Receipt(Model):
    """``receipt.json``: what a render read, how it rendered and what it wrote."""

    schema_: Literal["receipt/1"] = Field(
        default="receipt/1", alias="schema", description="Format name and version."
    )
    cutscene_version: str = Field(description="Version of cutscene that rendered.")
    created_utc: str = Field(
        description="When the render finished, ISO 8601 in UTC.", examples=["2026-11-24T05:10:11Z"]
    )
    draft: bool = Field(description="True for a draft render.")
    edl_sha256: Sha256 = Field(description="sha256 of the edit list's canonical JSON.")
    edl_path: str | None = Field(
        default=None,
        description="The edit list file, when it came from one. A copy named edl.json sits beside the receipt.",
    )
    pack: str | None = Field(default=None, description="The context pack used, as name@version.")
    ffmpeg: FfmpegBuild = Field(description="The ffmpeg build.")
    machine: Machine | None = Field(
        default=None, description="Operating system build and chip, recorded for GPU routes."
    )
    encode: EncodeSettings = Field(description="Final encode settings.")
    routes: dict[str, str] = Field(
        default_factory=dict,
        description="Which implementation each choice took.",
        examples=[{"hdr": "scale_vt", "text": "pillow", "templates": "chrome"}],
    )
    plan: RenderPlan = Field(
        description="The plan that was rendered. Checks read cut frames, cards, stills and transitions from here."
    )
    sources: list[SourceReceipt] = Field(description="Every source file read.")
    assets: list[AssetReceipt] = Field(default_factory=list, description="Every other file read.")
    transforms: dict[str, JsonObject] = Field(
        default_factory=dict,
        description="The transform behind each transform_id in provenance.csv: crop, scale, look, route.",
    )
    graphics: list[PlacedGraphic] = Field(
        default_factory=list,
        description="Every image and text layer, per rendition, for the caption and logo checks.",
    )
    graphics_renditions: list[str] = Field(
        default_factory=list,
        description="The rendition id of each entry in graphics, in the same order.",
    )
    outputs: list[RenditionOutput] = Field(description="The rendered files.")
    stems: list[StemOutput] = Field(
        default_factory=list, description="Audio stems kept for checks."
    )
    provenance: str = Field(description="Path of provenance.csv.")
    provenance_rows: int = Field(
        ge=0, description="Rows in provenance.csv, all renditions together."
    )
    provenance_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of provenance.csv as written. Checks read the file only when it matches; a receipt without it cannot vouch for the file.",
    )
    verified: Verification = Field(description="What the readback found.")
    timings: Timings = Field(default_factory=Timings, description="Wall time by stage.")
    warnings: list[str] = Field(
        default_factory=list, description="Everything the render warned about."
    )


class RenderResult(Model):
    """What ``cutscene.core.render.render`` returns."""

    plan: RenderPlan = Field(
        description="The plan. When only a plan was asked for, nothing else is filled."
    )
    files: list[RenditionOutput] = Field(default_factory=list, description="The rendered files.")
    provenance: str | None = Field(default=None, description="Path of provenance.csv.")
    receipt: str | None = Field(default=None, description="Path of receipt.json.")
    verified: Verification | None = Field(default=None, description="What the readback found.")
    warnings: list[str] = Field(
        default_factory=list, description="Everything the render warned about."
    )

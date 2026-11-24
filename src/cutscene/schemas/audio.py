"""beats/1 and loudness measurements. Produced by module M3."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from cutscene.schemas.base import Model, Sha256, unit

__all__ = ["BeatGrid", "ClippingReport", "LoudSection", "LoudnessReport"]


class LoudSection(Model):
    """A stretch of a track that is louder than the rest: a drop, a chorus."""

    start: float = Field(
        ge=0.0, description="Start of the section.", json_schema_extra=unit("seconds")
    )
    end: float = Field(ge=0.0, description="End of the section.", json_schema_extra=unit("seconds"))
    rms_db: float = Field(
        description="Mean level of the section.", examples=[-11.2], json_schema_extra=unit("dBFS")
    )


class BeatGrid(Model):
    """The beats of one music track."""

    schema_: Literal["beats/1"] = Field(
        default="beats/1", alias="schema", description="Format name and version."
    )
    source: str = Field(
        description="The track that was analyzed.", examples=["footage/music/track.wav"]
    )
    sha256: Sha256 | None = Field(
        default=None, description="The track's fingerprint, as probe reports it."
    )
    duration_s: float = Field(
        ge=0.0, description="Length of the track.", json_schema_extra=unit("seconds")
    )
    bpm: float = Field(
        gt=0.0, description="Tempo.", examples=[108.0], json_schema_extra=unit("beats per minute")
    )
    first_beat_s: float = Field(
        ge=0.0, description="Time of beat 0.", examples=[0.037], json_schema_extra=unit("seconds")
    )
    period_s: float = Field(
        gt=0.0,
        description="Seconds between beats.",
        examples=[0.55556],
        json_schema_extra=unit("seconds"),
    )
    meter: int = Field(default=4, ge=1, le=12, description="Beats per bar.", examples=[4])
    beats: list[float] = Field(
        description="Time of every beat in the track, in order.", json_schema_extra=unit("seconds")
    )
    downbeats: list[float] = Field(
        default_factory=list,
        description="Time of the first beat of every bar.",
        json_schema_extra=unit("seconds"),
    )
    snapped: bool = Field(
        default=False,
        description="True when the beats were snapped to a straight line (constant tempo), as for a track made in a DAW.",
    )
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="How regular the detected beats are, from 0 to 1."
    )
    loud_sections: list[LoudSection] = Field(
        default_factory=list, description="The loudest stretches, for placing the busiest cuts."
    )
    summary: str = Field(
        default="",
        description="At most ten lines for the brief: tempo, first beat, bar length, loud sections.",
    )

    @property
    def bar_length_s(self) -> float:
        """Seconds per bar."""
        return self.period_s * self.meter


class LoudnessReport(Model):
    """Loudness and peaks of one audio stream, from ffmpeg's ebur128 and the decoded samples."""

    path: str = Field(description="The file that was measured.")
    duration_s: float = Field(
        ge=0.0, description="Length of the audio that was read.", json_schema_extra=unit("seconds")
    )
    integrated_lufs: float | None = Field(
        default=None,
        description="Integrated loudness (EBU R 128). None when the audio is too quiet or too short to measure.",
        examples=[-14.2],
        json_schema_extra=unit("LUFS"),
    )
    loudness_range_lu: float | None = Field(
        default=None, description="Loudness range.", examples=[5.3], json_schema_extra=unit("LU")
    )
    true_peak_db: float | None = Field(
        default=None,
        description="True peak (4x oversampled). None for digital silence.",
        examples=[-1.3],
        json_schema_extra=unit("dBTP"),
    )
    sample_peak_db: float | None = Field(
        default=None,
        description="Largest sample magnitude. None for digital silence.",
        examples=[-1.6],
        json_schema_extra=unit("dBFS"),
    )
    digital_silence: bool = Field(
        default=False, description="True when every decoded sample is zero."
    )


class ClippingReport(Model):
    """Signs of overload in the decoded samples."""

    path: str = Field(description="The file that was measured.")
    full_scale_samples: int = Field(
        ge=0,
        description="Samples at or beyond full scale (magnitude 32767 of 32768 or more at 16 bits).",
    )
    flat_tops: int = Field(
        ge=0,
        description="Crests cut off below full scale: runs of 3 or more samples at one identical extreme, or within 3% of the local extreme with flanks pointing at least 0.5 dB higher (cutscene.core.loudness.detect_clipping). The shape a clipped peak leaves, even after the level was lowered or a lossy codec rippled it.",
    )
    longest_flat_top: int = Field(
        ge=0, description="Length of the longest such run.", json_schema_extra=unit("samples")
    )
    worst_at_s: float | None = Field(
        default=None, description="Time of the longest run.", json_schema_extra=unit("seconds")
    )
    clipped: bool = Field(description="True when full_scale_samples or flat_tops is above zero.")

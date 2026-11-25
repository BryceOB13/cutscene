"""The reference module's models: URL classes, fetched files, boundaries, matches, ``reference/1`` and ``match/1``.

Owned by module R1. ``ReferenceProfile`` is the ``reference/1`` document a
reference folder keeps as ``profile.json``; ``MatchDoc`` is the ``match/1``
detail file of ``style_match``. ``Analysis`` and ``Match`` are what
:func:`cutscene.reference.measure.analyze` and
:func:`cutscene.reference.match.match` return.

``make_target`` and ``confidence_of`` are the one place that reads and writes
the optional ``method`` and ``confidence`` fields of
:class:`cutscene.schemas.pack.StyleTarget`, so the module works the same
before and after those fields exist (docs/internals/contracts.md section 8.0, item 8).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from cutscene.schemas.base import Model
from cutscene.schemas.pack import StyleTarget, StyleTargets

__all__ = [
    "CLOSENESS_LABEL",
    "USED_CONFIDENCE",
    "Analysis",
    "Boundary",
    "FetchedReference",
    "GroupDistance",
    "Match",
    "MatchDoc",
    "MatchRow",
    "Measure",
    "ProfileSource",
    "ReferenceProfile",
    "TargetMatch",
    "UnmeasuredReason",
    "UrlClass",
    "confidence_of",
    "has_confidence_field",
    "make_target",
    "method_of",
]

USED_CONFIDENCE = 0.3
"""A target at this confidence or more drives the brief, the validator, the checks, the count and closeness."""

CLOSENESS_LABEL = "unvalidated"
"""The label closeness carries until the blind study of REFERENCE_EDITS.md section 6.4 passes."""


def has_confidence_field() -> bool:
    """True when ``StyleTarget`` has the ``confidence`` field of docs/internals/contracts.md 8.0 item 8."""
    return "confidence" in StyleTarget.model_fields


def make_target(
    name: str,
    value: float,
    tolerance: float,
    unit: str,
    *,
    n: int = 1,
    method: str | None = None,
    confidence: float | None = None,
    hard: bool = False,
) -> StyleTarget:
    """A ``StyleTarget``, with ``method`` and ``confidence`` set when the model has those fields."""
    data: dict[str, Any] = {
        "name": name,
        "value": float(value),
        "tolerance": float(tolerance),
        "unit": unit,
        "n": max(1, int(n)),
        "hard": hard,
    }
    fields = StyleTarget.model_fields
    if "method" in fields and method is not None:
        data["method"] = method
    if "confidence" in fields and confidence is not None:
        data["confidence"] = round(float(confidence), 2)
    return StyleTarget(**data)


def confidence_of(target: StyleTarget, default: float = 1.0) -> float:
    """A target's confidence. A target written without one (a past timeline's) counts as ``default``."""
    value = getattr(target, "confidence", None)
    return default if value is None else float(value)


def method_of(target: StyleTarget) -> str | None:
    """A target's method, when the model and the file carry one."""
    value = getattr(target, "method", None)
    return None if value is None else str(value)


class UrlClass(Model):
    """What :func:`cutscene.reference.fetch.classify_url` decided about a URL."""

    host: str = Field(description="The URL's host, lowercase, or empty when it has none.")
    allowed: bool = Field(description="True only for one video on a host in FETCH_HOSTS.")
    reason: Literal["ok", "use_file", "not_one_video"] = Field(
        description="ok, use_file (any other host or scheme) or not_one_video (a playlist, board, profile or search)."
    )


class FetchedReference(Model):
    """A reference fetched by the person's own yt-dlp after they approved it at a terminal."""

    path: str = Field(
        description="The downloaded file, inside the cache. Deleted after measurement."
    )
    url: str = Field(description="The URL the person approved.")
    platform: str = Field(description="The platform the person typed.")
    ytdlp_version: str = Field(description="The yt-dlp version string, a date.")
    sha256: str = Field(description="sha256 of the downloaded file.")
    fetched_at: str = Field(default="", description="UTC time of the fetch, ISO 8601.")


class Boundary(Model):
    """One shot boundary found in a reference."""

    frame: int = Field(
        ge=0, description="The first frame of the new shot, or of the transition window."
    )
    time_s: float = Field(ge=0.0, description="That frame's time from its timestamp.")
    kind: str = Field(
        description="hard_cut, dissolve, fade_through_black, fade_through_white, flash, wipe, whip, blur_transition."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="How sure the detector is.")
    scores: dict[str, float] = Field(
        default_factory=dict, description="The detector values that fired, by name."
    )
    end_frame: int | None = Field(
        default=None, description="Last frame of a gradual transition window; None for a hard cut."
    )
    duration_s: float = Field(default=0.0, ge=0.0, description="Length of a transition window.")


class TargetMatch(Model):
    """One target against one measured value, as :func:`cutscene.reference.match.compare` returns it."""

    name: str
    unit: str
    target: float
    tolerance: float
    measured: float | None
    within: bool | None
    distance: float | None
    confidence: float


class Measure(Model):
    """One leaf of ``reference/1``: a value with how it was measured."""

    value: float | bool | str | list[float] | None = Field(description="The measured value.")
    unit: str = Field(description="Unit, fixed per leaf.")
    method: str = Field(description="Detector and version.")
    confidence: float = Field(ge=0.0, le=1.0, description="Reliability weight, 0 to 1.")
    tolerance: float | None = Field(default=None, description="Window a new edit must land in.")
    n: int | None = Field(default=None, description="Observations behind the value.")
    spread: dict[str, float] | None = Field(
        default=None, description="p10, p90, min, max and similar."
    )
    note: str | None = Field(default=None, description="A short remark.")


class UnmeasuredReason(Model):
    """Targets the analyzer did not measure, grouped by one reason."""

    reason: str = Field(description="Why, in a few words.")
    count: int = Field(ge=0, description="How many targets.")
    groups: list[str] = Field(default_factory=list, description="The groups they belong to.")
    targets: list[str] = Field(default_factory=list, description="The target names.")


class ProfileSource(Model):
    """What was measured and with what. No absolute path is kept."""

    kind: Literal["file", "recording", "url"] = "file"
    name: str = Field(description="The file's name without its folder.")
    own: bool = Field(default=False, description="True when measured with --own.")
    show_agent: bool = Field(
        default=False,
        description="True when the person passed --show-agent: the sheet may reach the agent.",
    )
    platform: str = Field(default="local", description="local, or the --platform value.")
    url: str | None = Field(default=None, description="Fetched references only.")
    fetched_at: str | None = None
    ytdlp_version: str | None = None
    sha256: str
    duration_s: float
    width: int
    height: int
    active_box: list[int] = Field(description="x, y, w, h of the picture inside letterbox bars.")
    fps: str
    vfr: bool = False
    color_transfer: str | None = None
    analyzed_span_s: list[float] = Field(description="Start and end of the analyzed span.")
    analyzer: str
    environment: dict[str, str] = Field(default_factory=dict)
    members: list[str] = Field(
        default_factory=list, description="Member reference ids of a merged profile."
    )


class ReferenceProfile(Model):
    """``reference/1``: every measurement with method and confidence, traits and the unmeasured list."""

    schema_: Literal["reference/1"] = Field(
        default="reference/1", alias="schema", description="Format name and version."
    )
    ref: str = Field(description="The 16-character reference id.")
    source: ProfileSource
    groups: dict[str, dict[str, Measure]] = Field(
        default_factory=dict,
        description="format, pacing, transitions, punch_ins, framing, captions, graphics, titles, hook, color, audio, ending.",
    )
    traits: dict[str, str | float | bool | None] = Field(
        default_factory=dict, description="Measurements that are not numbers."
    )
    unmeasured: list[UnmeasuredReason] = Field(default_factory=list)
    targets: dict[str, float] = Field(
        default_factory=dict,
        description="Confidence of every target written or demoted, by name, including those under 0.3.",
    )


class GroupDistance(Model):
    """One closeness group of ``match/1``."""

    distance: float
    confidence: float
    weight: int
    measured: int
    targets: int
    note: str | None = None


class MatchRow(Model):
    """One target of ``match/1``."""

    name: str
    unit: str
    target: float
    tolerance: float
    measured: float | None
    within: bool | None
    distance: float | None
    confidence: float
    group: str
    applicable: bool
    note: str | None = None


class MatchDoc(Model):
    """``match/1``: section 5 of docs/internals/contracts.md plus closeness, worst group, coverage, weights and groups."""

    schema_: Literal["match/1"] = Field(
        default="match/1", alias="schema", description="Format name and version."
    )
    score: float
    within: int
    applicable: int
    total: int
    closeness: float | None
    closeness_label: str = CLOSENESS_LABEL
    worst_group: str | None
    worst_group_distance: float | None = None
    coverage: float
    weights: str
    groups: dict[str, GroupDistance] = Field(default_factory=dict)
    unmeasured: list[str] = Field(default_factory=list)
    targets: list[MatchRow] = Field(default_factory=list)


class Analysis(Model):
    """What :func:`cutscene.reference.measure.analyze` returns."""

    style: StyleTargets
    path: str = Field(description="style.json in the reference folder.")
    summary: str
    shots: int
    ref: str
    profile: str = Field(description="profile.json in the reference folder.")
    unmeasured: list[str] = Field(default_factory=list, description="One line per reason.")
    pack: str | None = None
    duration_s: float = 0.0
    source: str = ""
    warnings: list[str] = Field(default_factory=list)
    cached: bool = False
    out_style: str | None = Field(
        default=None, description="style.json copied into out_dir, if any."
    )


class Match(Model):
    """What :func:`cutscene.reference.match.match` returns."""

    score: float
    measured: int
    total: int
    misses: list[TargetMatch]
    path: str
    closeness: float | None
    worst_group: str | None
    coverage: float
    unmeasured: list[str] = Field(default_factory=list)
    within: int = 0
    more_misses: int = 0
    warnings: list[str] = Field(default_factory=list)

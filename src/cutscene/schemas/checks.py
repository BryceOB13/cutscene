"""checks/1: what the checks measured on rendered files. Produced by module M8."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from cutscene.schemas.base import Model

__all__ = ["CHECK_NAMES", "CheckReport", "CheckResult"]

CHECK_NAMES: dict[str, str] = {
    # delivery
    "container": "delivery",
    "size": "delivery",
    "fps": "delivery",
    "color_tags": "delivery",
    "faststart": "delivery",
    "audio_format": "delivery",
    "duration": "delivery",
    "loudness": "delivery",
    "true_peak": "delivery",
    "no_clipping": "delivery",
    "no_black": "delivery",
    "no_freeze": "delivery",
    # content
    "provenance": "content",
    "edl_matches_render": "content",
    "speech_at_start": "content",
    "cuts_between_words": "content",
    "caption_coverage": "content",
    "caption_sync": "content",
    "caption_layout": "content",
    "logo_persistent": "content",
    "music_under_voice": "content",
    "joins_clean": "content",
    "cuts_on_beat": "content",
    "looks_consistent": "content",
    "originals_untouched": "content",
    # brief
    "must_say": "brief",
    "names_spelled": "brief",
    "end_card": "brief",
    "renditions_present": "brief",
    "report": "brief",
}
"""Every launch check and its layer (DESIGN.md section 5.12). Style checks compiled from a pack are named ``style_<target>``."""


class CheckResult(Model):
    """One check on one deliverable."""

    name: str = Field(description="The check's name.", examples=["true_peak"])
    version: int = Field(default=1, ge=1, description="The check's version.")
    layer: Literal["delivery", "content", "brief", "style", "taste"] = Field(
        description="Which layer of scoring the check belongs to."
    )
    ok: bool | None = Field(
        description="True: passed. False: failed. None: skipped, with the reason in skipped."
    )
    hard: bool = Field(default=True, description="Hard checks decide whether the run passed.")
    rendition: str | None = Field(
        default=None, description="The rendition measured, for checks that run once per rendition."
    )
    measured: Any = Field(
        default=None,
        description="What was measured, as JSON: a number, a string or a small object.",
        examples=[-1.3],
    )
    wanted: Any = Field(
        default=None,
        description="What would pass, in the same form as measured.",
        examples=["<= -1.0 dBTP"],
    )
    detail: str = Field(
        default="",
        description="One sentence a person can act on.",
        examples=["True peak -0.4 dBTP is 0.6 dB over the -1.0 dBTP ceiling."],
    )
    skipped: str | None = Field(
        default=None,
        description="Why the check did not run, when ok is None.",
        examples=["no transcript for source 'intro'"],
    )
    instrument: str | None = Field(
        default=None,
        description="For a timing check: how the time was measured.",
        examples=["energy gate on 20 ms frames"],
    )
    instrument_error_s: float | None = Field(
        default=None,
        description="For a timing check: the instrument's measured error on hand-labeled words. A tolerance is never tighter than this.",
        examples=[0.02],
    )


class CheckReport(Model):
    """The result of running a check set on one output folder. Written as ``checks.json``."""

    schema_: Literal["checks/1"] = Field(
        default="checks/1", alias="schema", description="Format name and version."
    )
    check_set: str = Field(description="The set that ran, as name@version.", examples=["house@1"])
    check_set_sha256: str | None = Field(
        default=None,
        description="sha256 of the set's resolved thresholds (cutscene.schemas.task.check_set_sha256). A run record pins it.",
    )
    out_dir: str = Field(description="The folder that was checked.")
    ok: bool = Field(
        description="True when every hard check that ran passed and none of them was skipped."
    )
    passed: int = Field(ge=0, description="Checks that passed.")
    failed: int = Field(ge=0, description="Checks that failed.")
    skipped: int = Field(ge=0, description="Checks that did not run.")
    total: int = Field(
        ge=0,
        description="All checks in the set, one per rendition where a check runs per rendition.",
    )
    checks: list[CheckResult] = Field(
        default_factory=list, description="Every result, in the set's order."
    )
    receipt: str | None = Field(
        default=None, description="The render receipt the checks read, when there was one."
    )

    def failures(self) -> list[CheckResult]:
        """The checks that failed."""
        return [c for c in self.checks if c.ok is False]

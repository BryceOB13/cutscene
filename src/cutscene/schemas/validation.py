"""Validation results: one issue per problem, each with a pointer, a rule and a fix."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from cutscene.schemas.base import Model

__all__ = ["Issue", "ValidationReport"]


class Issue(Model):
    """One problem in an edit list or a post.

    ``path`` is an RFC 6901 JSON pointer into the document. ``rule`` is the
    rule's snake_case name; structural problems use ``schema.<kind>``. ``fix``
    names a field and a value that would pass, in the document's own units.
    """

    path: str = Field(description="JSON pointer to the value at fault.", examples=["/video/2/crop"])
    rule: str = Field(description="Name of the rule that failed.", examples=["crop_inside_source"])
    message: str = Field(
        description="What is wrong, with the offending value.",
        examples=["crop [0, 300, 2160, 3840] runs 300 px past the bottom of a 2160x3840 source"],
    )
    fix: str = Field(
        description="A field and a value that would pass.",
        examples=["set crop to [0, 0, 2160, 3840]"],
    )
    severity: Literal["error", "warning"] = Field(
        default="error", description="Errors block a render. Warnings do not."
    )


class ValidationReport(Model):
    """The validator's full result for one document.

    ``cutscene.core.validate.validate`` returns this. The ``validate_edl`` tool
    returns the shorter ``ValidateEdlOutput`` and writes this as the detail
    file when the issues do not all fit.
    """

    schema_: Literal["validation/1"] = Field(
        default="validation/1", alias="schema", description="Format name and version."
    )
    ok: bool = Field(description="True when there are no errors. Warnings do not change it.")
    errors: list[Issue] = Field(default_factory=list, description="Problems that block a render.")
    warnings: list[Issue] = Field(
        default_factory=list, description="Problems worth a look that do not block a render."
    )
    summary: str = Field(
        description="One line: counts of errors and warnings, and the first error.",
        examples=["2 errors, 1 warning. First: /video/2/crop crop_inside_source"],
    )
    stages: list[Literal["schema", "rules", "spec"]] = Field(
        default_factory=list,
        description="Stages that ran, in order. Rules run only when the schema stage passes; the spec stage runs only when a spec is given.",
    )
    frames: int | None = Field(
        default=None, description="Length of the edit in frames, when the schema stage passed."
    )
    duration_s: float | None = Field(
        default=None, description="Length of the edit in seconds, when the schema stage passed."
    )

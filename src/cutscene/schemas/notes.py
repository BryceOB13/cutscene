"""notes/1: review notes as data.

A note names a segment or a time range, a fix type and the reviewer's words.
The revision task hands an agent a base cut and a notes file; the revision
checks then ask whether every note was answered and whether each answer
changed the thing its note names in the direction its fix type means.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from cutscene.schemas.base import Id, Model, RenditionId, Sha256, unit

__all__ = ["FIX_TYPES", "FixType", "Note", "NoteAnswer", "Notes"]

FixType = Literal[
    "trim_start",
    "trim_end",
    "extend_start",
    "extend_end",
    "remove",
    "replace",
    "reorder",
    "add",
    "reframe",
    "regrade",
    "retime",
    "caption_text",
    "caption_timing",
    "audio_level",
    "music",
    "sfx",
    "overlay",
    "other",
]

FIX_TYPES: dict[str, str] = {
    "trim_start": "The named segment starts later: its in point rises, or its time on screen falls.",
    "trim_end": "The named segment ends sooner: its out point falls, or its time on screen falls.",
    "extend_start": "The named segment starts earlier: its in point falls.",
    "extend_end": "The named segment ends later: its out point rises.",
    "remove": "The named segment, overlay, cue or sound is gone.",
    "replace": "The named segment shows a different source or a different span of it.",
    "reorder": "The named segment sits at a different position in the storyline.",
    "add": "A new segment, overlay, cue or sound exists inside the named time range.",
    "reframe": "The named segment's crop or zoom changed.",
    "regrade": "The named segment's look changed, or the look's definition changed.",
    "retime": "The named segment's speed or fitted duration changed.",
    "caption_text": "The text of a cue inside the named range changed.",
    "caption_timing": "The from or to of a cue inside the named range changed.",
    "audio_level": "A gain that applies inside the named range changed.",
    "music": "The music file, in point, level or ducking changed.",
    "sfx": "A sound effect inside the named range was added, removed or changed.",
    "overlay": "An overlay inside the named range was added, removed or changed.",
    "other": "Anything else. The answer's text carries the proof; no automatic direction test applies.",
}
"""What each fix type means the revised edit list must show. The revision checks implement these sentences."""

_SECONDS = unit("seconds")
_ID = unit("id")
_TEXT = unit("text")
_ENUM = unit("enum")


class Note(Model):
    """One thing the reviewer wants changed."""

    id: Id = Field(
        description="Unique id of the note. Answers refer to it.",
        examples=["n1"],
        json_schema_extra=_ID,
    )
    segment: Id | None = Field(
        default=None,
        description="The storyline segment the note is about. Give this, a time range, or both.",
        examples=["v1"],
        json_schema_extra=_ID,
    )
    from_: float | None = Field(
        default=None,
        ge=0.0,
        alias="from",
        description="Start of the stretch of the base cut the note is about, on its output timeline.",
        examples=[0.0],
        json_schema_extra=_SECONDS,
    )
    to: float | None = Field(
        default=None,
        gt=0.0,
        description="End of that stretch.",
        examples=[1.7],
        json_schema_extra=_SECONDS,
    )
    rendition: RenditionId | None = Field(
        default=None,
        description="The rendition the note is about, when it applies to one only.",
        examples=["4x5"],
        json_schema_extra=_ID,
    )
    fix: FixType = Field(
        description="The kind of change asked for. It decides what the revision check looks for.",
        examples=["trim_start"],
        json_schema_extra=_ENUM,
    )
    text: str = Field(
        min_length=1,
        max_length=1000,
        description="The note in the reviewer's words.",
        examples=["Open on the first word. Cut the 1.7 s look before he speaks."],
        json_schema_extra=_TEXT,
    )
    severity: Literal["must", "should", "nit"] = Field(
        default="must",
        description="must: the cut cannot ship without it. should: expected. nit: optional.",
        examples=["must"],
        json_schema_extra=_ENUM,
    )

    @model_validator(mode="after")
    def _needs_a_target(self) -> Note:
        if self.segment is None and self.from_ is None and self.to is None:
            raise ValueError('a note needs a target: set "segment", or "from" and "to"')
        if (self.from_ is None) != (self.to is None):
            raise ValueError('a time range needs both "from" and "to"')
        if self.from_ is not None and self.to is not None and self.to <= self.from_:
            raise ValueError('"to" must be greater than "from"')
        return self


class NoteAnswer(Model):
    """What the editor did about one note."""

    note: Id = Field(
        description="The id of the note answered.", examples=["n1"], json_schema_extra=_ID
    )
    status: Literal["done", "partly", "declined"] = Field(
        description="done: changed as asked. partly: changed, with a limit explained in text. declined: not changed, with the reason in text.",
        examples=["done"],
        json_schema_extra=_ENUM,
    )
    text: str = Field(
        min_length=1,
        max_length=1000,
        description="What changed, or why not.",
        examples=["Moved v1's in point from 1.71 to 3.41 so the cut opens on 'We'."],
        json_schema_extra=_TEXT,
    )
    changed: list[Id] = Field(
        default_factory=list,
        description="Ids of the segments this answer changed. Segments no answer lists must be unchanged.",
        examples=[["v1"]],
        json_schema_extra=_ID,
    )


class Notes(Model):
    """A set of review notes on one cut, and the answers once it is revised."""

    schema_: Literal["notes/1"] = Field(
        alias="schema",
        description="Format name and major version.",
        examples=["notes/1"],
        json_schema_extra=_ENUM,
    )
    title: str | None = Field(
        default=None,
        max_length=200,
        description="What the notes are on.",
        examples=["Day 1 recap, version 1"],
        json_schema_extra=_TEXT,
    )
    edl_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the canonical JSON of the edit list the notes were written against.",
        examples=["7c1e9a0b2d3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b"],
        json_schema_extra=unit("sha256 hex"),
    )
    reviewer: str | None = Field(
        default=None,
        max_length=80,
        description="A label for who wrote the notes. Use a role or a code in anything published.",
        examples=["client"],
        json_schema_extra=_TEXT,
    )
    notes: list[Note] = Field(
        min_length=1,
        description="The notes, in the order the reviewer gave them.",
        examples=[
            [{"id": "n1", "segment": "v1", "fix": "trim_start", "text": "Open on the first word."}]
        ],
        json_schema_extra=unit("none"),
    )
    answers: list[NoteAnswer] = Field(
        default_factory=list,
        description="One answer per note, written by whoever revised the cut. Empty until then.",
        examples=[
            [
                {
                    "note": "n1",
                    "status": "done",
                    "text": "Moved v1's in point to the first word.",
                    "changed": ["v1"],
                }
            ]
        ],
        json_schema_extra=unit("none"),
    )

    def answer_for(self, note_id: str) -> NoteAnswer | None:
        """The answer to a note, when there is one. The last answer wins."""
        found = None
        for answer in self.answers:
            if answer.note == note_id:
                found = answer
        return found

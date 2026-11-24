"""post/1: a photo carousel.

A post uses the same sources, crops and looks as edl/1, so a carousel and a
reel cut from one shoot can share a grade. Crops are ``[x, y, w, h]`` in source
pixels in display orientation (after EXIF orientation). Relative paths resolve
against the project folder. Module P1 renders and checks posts.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from cutscene.core.edl import Crop, Look, Source
from cutscene.schemas.base import Id, Model, unit

__all__ = ["Post", "Slide"]

_PIXELS = unit("pixels")
_TEXT = unit("text")
_ID = unit("id")
_ENUM = unit("enum")
_NONE = unit("none")

_Hashtag = Annotated[str, StringConstraints(pattern=r"^#?[A-Za-z0-9_]{1,60}$")]
_PackName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]
_Dim = Annotated[int, Field(ge=16, le=8192)]


class Slide(Model):
    """One image of the carousel."""

    id: Id = Field(description="Unique id of the slide.", examples=["s1"], json_schema_extra=_ID)
    source: Id = Field(
        description="Id of an image entry in sources.", examples=["photo_03"], json_schema_extra=_ID
    )
    crop: Crop | None = Field(
        default=None,
        description="The part of the photo to show: [x, y, w, h] in source pixels in display orientation. Omitted: the largest centered rectangle of the post's shape.",
        examples=[[120, 0, 1728, 2160]],
        json_schema_extra=_PIXELS,
    )
    look: Id | None = Field(
        default=None,
        description="Id of an entry in looks.",
        examples=["studio_clean"],
        json_schema_extra=_ID,
    )
    alt: Annotated[str, StringConstraints(min_length=1, max_length=500)] = Field(
        description="Alt text: what the image shows, for someone who cannot see it.",
        examples=["A model in a red wool coat stands under a concrete stair."],
        json_schema_extra=_TEXT,
    )
    reason: Annotated[str, StringConstraints(max_length=500)] | None = Field(
        default=None,
        description="Why this frame and why here. The renderer ignores it; the review page shows it.",
        examples=["Strongest silhouette of the set, so it leads."],
        json_schema_extra=_TEXT,
    )


class Post(Model):
    """A carousel in post/1: slides in order, the caption and the hashtags."""

    schema_: Literal["post/1"] = Field(
        alias="schema",
        description="Format name and major version.",
        examples=["post/1"],
        json_schema_extra=_ENUM,
    )
    title: Annotated[str, StringConstraints(max_length=200)] | None = Field(
        default=None,
        description="A name for this post.",
        examples=["Fall lookbook, part 1"],
        json_schema_extra=_TEXT,
    )
    pack: _PackName | None = Field(
        default=None,
        description="Name of the context pack that pack: paths resolve inside.",
        examples=["example-studio"],
        json_schema_extra=_ID,
    )
    width: _Dim = Field(
        default=1080,
        description="Width of every exported slide.",
        examples=[1080],
        json_schema_extra=_PIXELS,
    )
    height: _Dim = Field(
        default=1350,
        description="Height of every exported slide.",
        examples=[1350],
        json_schema_extra=_PIXELS,
    )
    sources: dict[Id, Source] = Field(
        description="Photo files by id.",
        examples=[{"photo_03": {"path": "photos/IMG_0312.jpg"}}],
        json_schema_extra=_NONE,
    )
    looks: dict[Id, Look] = Field(
        default_factory=dict,
        description="Named grades by id, as in edl/1.",
        examples=[
            {
                "studio_clean": {
                    "intent": "Neutral studio, true fabric color.",
                    "filters": [{"name": "eq", "args": {"contrast": 1.04}}],
                }
            }
        ],
        json_schema_extra=_NONE,
    )
    slides: list[Slide] = Field(
        min_length=1,
        max_length=20,
        description="The slides in the order they are posted.",
        examples=[
            [
                {
                    "id": "s1",
                    "source": "photo_03",
                    "alt": "A model in a red wool coat stands under a concrete stair.",
                }
            ]
        ],
        json_schema_extra=_NONE,
    )
    cover: Id | None = Field(
        default=None,
        description="Id of the slide used as the cover. Omitted: the first slide.",
        examples=["s1"],
        json_schema_extra=_ID,
    )
    caption: Annotated[str, StringConstraints(max_length=2200)] = Field(
        default="",
        description="The post's caption.",
        examples=["Six looks, one stairwell. Which one would you wear?"],
        json_schema_extra=_TEXT,
    )
    hashtags: list[_Hashtag] = Field(
        default_factory=list,
        max_length=30,
        description="Hashtags, with or without the leading #.",
        examples=[["lookbook", "fallfashion"]],
        json_schema_extra=_TEXT,
    )
    storyboard: list[Annotated[str, StringConstraints(min_length=1, max_length=300)]] = Field(
        default_factory=list,
        description="The story of the sequence, one line per beat: why the slides are in this order.",
        examples=[
            [
                "Open on the strongest silhouette.",
                "Step in for fabric detail.",
                "Close on the pair walking away.",
            ]
        ],
        json_schema_extra=_TEXT,
    )

    def slide(self, slide_id: str) -> Slide:
        """The slide with this id. Raises ``KeyError``."""
        for s in self.slides:
            if s.id == slide_id:
                return s
        raise KeyError(slide_id)

    def cover_slide(self) -> Slide:
        """The cover: the slide ``cover`` names, or the first one."""
        if self.cover is not None:
            return self.slide(self.cover)
        return self.slides[0]

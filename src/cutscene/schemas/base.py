"""The base model and the small value types every shared schema uses.

Rules for every model in ``cutscene.schemas`` and ``cutscene.core.edl``:

- unknown keys are errors (``extra="forbid"``), so the JSON Schema says
  ``additionalProperties: false``;
- NaN and infinity are rejected, so every model serializes to plain JSON;
- a field whose JSON key is a Python keyword or shadows a Pydantic attribute
  (``in``, ``from``, ``schema``) has a trailing underscore in Python and an
  alias in JSON. Models accept both spellings and write the alias.

Write JSON with :meth:`Model.to_json` or :meth:`Model.to_json_dict`; both use
the aliases. Do not call ``model_dump()`` without ``by_alias=True`` for files.
"""

from __future__ import annotations

import json
from fractions import Fraction
from typing import Annotated, Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic.config import JsonDict

__all__ = [
    "AssetPath",
    "Fraction01",
    "HexColor",
    "Id",
    "JsonObject",
    "Model",
    "RationalStr",
    "RenditionId",
    "Sha256",
    "json_schema_document",
    "pointer",
    "unit",
]

M = TypeVar("M", bound="Model")

JsonObject = dict[str, Any]
"""A JSON object whose shape is not fixed by a model."""

ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,63}$"
RENDITION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_]{0,31}$"
RATIONAL_PATTERN = r"^[1-9][0-9]{0,8}/[1-9][0-9]{0,8}$"
HEX_COLOR_PATTERN = r"^#[0-9A-Fa-f]{6}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"

Id = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
"""An id for a source, segment, look or overlay: a letter, then letters, digits or underscores."""

RenditionId = Annotated[str, StringConstraints(pattern=RENDITION_ID_PATTERN)]
"""A rendition id such as ``9x16``: letters, digits and underscores, up to 32 characters."""

RationalStr = Annotated[str, StringConstraints(pattern=RATIONAL_PATTERN)]
"""A frame rate as ``numerator/denominator``, for example ``30/1`` or ``24000/1001``."""

HexColor = Annotated[str, StringConstraints(pattern=HEX_COLOR_PATTERN)]
"""A color as ``#RRGGBB``."""

Sha256 = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]
"""A sha256 digest as 64 lowercase hex characters."""

AssetPath = Annotated[str, StringConstraints(min_length=1, max_length=1024)]
"""A file reference: a path relative to the project folder, an absolute path, or ``pack:<path inside the pack>``."""

Fraction01 = Annotated[float, Field(ge=0.0, le=1.0)]
"""A position from 0 to 1."""


def unit(name: str) -> JsonDict:
    """``json_schema_extra`` that records a field's unit as the ``x-unit`` keyword."""
    return {"x-unit": name}


def pointer(*parts: str | int) -> str:
    """Build an RFC 6901 JSON pointer, for example ``pointer("video", 2, "crop")`` gives ``/video/2/crop``."""
    out = []
    for part in parts:
        text = str(part).replace("~", "~0").replace("/", "~1")
        out.append(text)
    return "/" + "/".join(out) if out else ""


def fraction_to_str(value: Fraction) -> str:
    """Write a rational as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


def _finalize(node: Any, *, is_map_of_schemas: bool = False) -> Any:
    """Tidy a generated schema: drop generated titles and close objects that are maps."""
    if isinstance(node, list):
        return [_finalize(item) for item in node]
    if not isinstance(node, dict):
        return node
    if is_map_of_schemas:
        return {key: _finalize(value) for key, value in node.items()}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in ("examples", "default", "const", "enum"):
            out[key] = value
            continue
        out[key] = _finalize(
            value, is_map_of_schemas=key in ("properties", "$defs", "patternProperties")
        )
    if "patternProperties" in out and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


def json_schema_document(
    model: type[BaseModel],
    *,
    schema_id: str,
    title: str,
    description: str,
) -> dict[str, Any]:
    """A model's JSON Schema as a published 2020-12 document.

    Generated titles are dropped, a map whose keys follow a pattern is closed
    with ``additionalProperties: false``, and ``$schema``, ``$id``, ``title``
    and ``description`` are set. Every schema file under ``schema/`` is written
    by this function, so the files and the models cannot drift apart.
    """
    raw = _finalize(model.model_json_schema(by_alias=True, mode="validation"))
    doc: dict[str, Any] = {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": schema_id,
        "title": title,
        "description": description,
    }
    for key, value in raw.items():
        if key not in doc:
            doc[key] = value
    return doc


class Model(BaseModel):
    """Base class for every shared model. See the module docstring for the rules."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        allow_inf_nan=False,
        validate_assignment=True,
    )

    def to_json_dict(self, *, exclude_none: bool = True) -> dict[str, Any]:
        """A JSON-ready dict that uses the aliases (``in``, ``from``, ``schema``)."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=exclude_none)

    def to_json(self, *, indent: int | None = 2, exclude_none: bool = True) -> str:
        """JSON text that uses the aliases, with a trailing newline when indented."""
        text = json.dumps(
            self.to_json_dict(exclude_none=exclude_none), indent=indent, ensure_ascii=False
        )
        return text + "\n" if indent is not None else text

    @classmethod
    def from_json(cls: type[M], text: str | bytes) -> M:
        """Parse JSON text into this model. Raises ``pydantic.ValidationError`` on a mismatch."""
        return cls.model_validate_json(text)

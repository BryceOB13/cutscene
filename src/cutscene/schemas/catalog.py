"""The published JSON Schemas: which models they come from and the files under ``schema/``.

``cutscene schema`` prints these, ``make schema`` regenerates the files (and
``cutscene schema --write DIR`` writes a copy into a folder under the output
root), and ``cutscene schema --check`` (run by the tests) fails when a file on
disk differs from what the models generate.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from cutscene.errors import CutsceneError, NotFound
from cutscene.schemas.base import JSON_SCHEMA_DRAFT, json_schema_document

__all__ = ["SCHEMAS", "SchemaEntry", "build", "check_all", "dumps", "write_all"]


@dataclass(frozen=True)
class SchemaEntry:
    """One published schema."""

    name: str
    """Short name used on the command line, such as ``edl``."""
    schema_id: str
    """The ``$id``, which is also the MCP resource URI."""
    title: str
    file: str
    """File name under ``schema/``."""
    description: str
    load: Callable[[], type[BaseModel]]


def _edl() -> type[BaseModel]:
    from cutscene.core.edl import Edl

    return Edl


def _results() -> type[BaseModel]:
    from cutscene.schemas.results import RunRecord

    return RunRecord


def _pack() -> type[BaseModel]:
    from cutscene.schemas.pack import Pack

    return Pack


def _style() -> type[BaseModel]:
    from cutscene.schemas.pack import StyleTargets

    return StyleTargets


def _assets() -> type[BaseModel]:
    from cutscene.schemas.pack import AssetManifest

    return AssetManifest


def _post() -> type[BaseModel]:
    from cutscene.schemas.post import Post

    return Post


def _reference() -> type[BaseModel]:
    from cutscene.reference.models import ReferenceProfile

    return ReferenceProfile


def _notes() -> type[BaseModel]:
    from cutscene.schemas.notes import Notes

    return Notes


SCHEMAS: tuple[SchemaEntry, ...] = (
    SchemaEntry(
        name="edl",
        schema_id="cutscene://schema/edl/1",
        title="edl/1",
        file="edl-1.schema.json",
        description=(
            "An edit decision list for cutscene. Times are seconds, positions run from 0 to 1, crops are "
            "[x, y, w, h] in source pixels in display orientation, gain is dB, colors are #RRGGBB and frame rates "
            "are rationals such as 30000/1001. The x-unit keyword gives each field's unit."
        ),
        load=_edl,
    ),
    SchemaEntry(
        name="results",
        schema_id="cutscene://schema/results/1",
        title="results/1",
        file="results-1.schema.json",
        description="One record per benchmark attempt: what ran, what it cost, how it ended and what the checks found. A ledger file holds one record per line.",
        load=_results,
    ),
    SchemaEntry(
        name="pack",
        schema_id="cutscene://schema/pack/1",
        title="pack/1",
        file="pack-1.schema.json",
        description="A context pack's pack.toml, as JSON: brand, caption, audio, edit and copy rules. Pixel values are measured on the pack's canvas.",
        load=_pack,
    ),
    SchemaEntry(
        name="style",
        schema_id="cutscene://schema/style/1",
        title="style/1",
        file="style-1.schema.json",
        description="A pack's style.json: numeric targets derived from past edits or a reference video, each with a tolerance.",
        load=_style,
    ),
    SchemaEntry(
        name="assets",
        schema_id="cutscene://schema/assets/1",
        title="assets/1",
        file="assets-1.schema.json",
        description="A pack's assets.json: every asset file with its sha256, license and source.",
        load=_assets,
    ),
    SchemaEntry(
        name="post",
        schema_id="cutscene://schema/post/1",
        title="post/1",
        file="post-1.schema.json",
        description="A photo carousel: slides in order, each with a source, a crop, a look and alt text, plus the caption and hashtags.",
        load=_post,
    ),
    SchemaEntry(
        name="notes",
        schema_id="cutscene://schema/notes/1",
        title="notes/1",
        file="notes-1.schema.json",
        description="Review notes on a cut: each names a segment or a time range, a fix type and the reviewer's words. Answers are added when the cut is revised.",
        load=_notes,
    ),
    SchemaEntry(
        name="reference",
        schema_id="cutscene://schema/reference/1",
        title="reference/1",
        file="reference-1.schema.json",
        description="A reference video's profile.json: every measurement with its method and confidence, the traits, and why any target could not be measured. It holds no URL text an agent wrote and no absolute path.",
        load=_reference,
    ),
)

TOOLS_FILE = "tools.schema.json"


def _tools_document() -> dict[str, Any]:
    from cutscene.tools.registry import mcp_tools

    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": "cutscene://schema/tools",
        "title": "cutscene tools",
        "description": "The tools the CLI, the MCP server and the benchmark share, each with its input schema, as an MCP tools/list response carries them.",
        "tools": mcp_tools(),
    }


def names() -> list[str]:
    """Names accepted by :func:`build`."""
    return [entry.name for entry in SCHEMAS] + ["tools"]


def build(name: str) -> dict[str, Any]:
    """The schema document for a published schema name. Raises ``KeyError`` for an unknown name."""
    if name == "tools":
        return _tools_document()
    for entry in SCHEMAS:
        if entry.name == name:
            return json_schema_document(
                entry.load(),
                schema_id=entry.schema_id,
                title=entry.title,
                description=entry.description,
            )
    raise KeyError(name)


def dumps(document: dict[str, Any]) -> str:
    """Schema text exactly as the files hold it: two-space indent, UTF-8, trailing newline."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _files() -> dict[str, str]:
    out = {entry.file: entry.name for entry in SCHEMAS}
    out[TOOLS_FILE] = "tools"
    return out


def documents() -> dict[str, str]:
    """Every schema file's name and the text the models generate for it."""
    return {file: dumps(build(name)) for file, name in _files().items()}


def write_all(folder: Path) -> list[Path]:
    """Write every schema file into ``folder``, a maintainer's own checkout (``make schema``). Returns the paths written.

    This is not a tool path: it takes no configuration and is called only by
    the Makefile. ``cutscene schema --write DIR`` writes through the
    configuration's write roots instead.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for file, text in documents().items():
        path = folder / file
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def check_all(folder: Path, read: Callable[[Path], str] | None = None) -> list[str]:
    """Compare the files in ``folder`` with what the models generate. Returns one line per file that is missing or stale.

    ``read`` reads one file. The command line passes ``Config.read_text`` for
    a folder a person named, so a schema file that is a link, or sits under
    one, is reported as refused and never read; the default reads the
    checkout's own schema folder.
    """
    problems = []
    for file, name in _files().items():
        path = folder / file
        if read is None:
            if not path.is_file():
                problems.append(f"{file}: missing; run make schema")
                continue
            text = path.read_text(encoding="utf-8")
        else:
            try:
                text = read(path)
            except NotFound:
                problems.append(f"{file}: missing; run make schema")
                continue
            except CutsceneError as exc:
                problems.append(f"{file}: not read ({exc.code}); run make schema")
                continue
        if text != dumps(build(name)):
            problems.append(f"{file}: differs from the {name} models; run make schema")
    return problems

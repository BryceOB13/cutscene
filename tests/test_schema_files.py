"""The published JSON Schemas: hygiene rules, agreement with the models, and the example documents."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from cutscene.schemas import catalog
from cutscene.tools.table import TOOL_TABLE

DOCUMENT_SCHEMAS = ("edl", "results", "pack", "style", "assets", "post", "notes")


def _objects(node: Any, path: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """Every object schema in a document, with a readable path."""
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node or "patternProperties" in node:
            yield path or "/", node
        for key, value in node.items():
            if key in ("examples", "default", "const", "enum"):
                continue
            yield from _objects(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _objects(item, f"{path}/{i}")


def _properties(document: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for path, obj in _objects(document):
        for name, prop in (obj.get("properties") or {}).items():
            yield f"{path}/properties/{name}", prop


@pytest.fixture(scope="module")
def documents() -> dict[str, dict[str, Any]]:
    return {name: catalog.build(name) for name in DOCUMENT_SCHEMAS}


def test_schema_files_match_the_models(repo_root: Path) -> None:
    assert catalog.check_all(repo_root / "schema") == [], "run: make schema"
    assert sorted(p.name for p in (repo_root / "schema").glob("*.json")) == sorted(
        [entry.file for entry in catalog.SCHEMAS] + [catalog.TOOLS_FILE]
    )


def test_every_document_is_a_closed_2020_12_schema(documents: dict[str, dict[str, Any]]) -> None:
    for name, document in documents.items():
        assert document["$schema"] == "https://json-schema.org/draft/2020-12/schema", name
        assert document["$id"] == f"cutscene://schema/{name}/1", name
        assert document["title"] == f"{name}/1"
        assert document["description"]
        jsonschema.Draft202012Validator.check_schema(document)
        for path, obj in _objects(document):
            if "properties" in obj or "patternProperties" in obj:
                assert obj.get("additionalProperties") is False, f"{name}{path} is open"
            else:
                # A free-form object is allowed only where the model says so.
                assert obj.get("additionalProperties") in (True, None) or isinstance(
                    obj.get("additionalProperties"), dict
                ), f"{name}{path}"


def test_no_generated_titles(documents: dict[str, dict[str, Any]]) -> None:
    for name, document in documents.items():
        for path, obj in _objects(document):
            if path != "/":
                assert "title" not in obj, f"{name}{path}"


def test_every_property_has_a_description(documents: dict[str, dict[str, Any]]) -> None:
    """A property is described on itself, or by the definition it refers to when the two texts are the same."""
    for name, document in documents.items():
        defs = document.get("$defs", {})
        for path, prop in _properties(document):
            described = prop.get("description")
            if not described and "$ref" in prop:
                described = defs.get(prop["$ref"].rsplit("/", 1)[-1], {}).get("description")
            assert described, f"{name}{path} has no description"


@pytest.mark.parametrize("name", ["edl", "post", "notes", "pack", "style", "assets"])
def test_every_field_has_a_unit_and_an_example(
    documents: dict[str, dict[str, Any]], name: str
) -> None:
    for path, prop in _properties(documents[name]):
        assert prop.get("x-unit"), f"{name}{path} has no x-unit"
        assert prop.get("examples"), f"{name}{path} has no example"


def test_results_fields_have_examples(documents: dict[str, dict[str, Any]]) -> None:
    top = documents["results"]["properties"]
    for field, prop in top.items():
        assert prop.get("examples"), f"results/1 {field} has no example"
    tokens = documents["results"]["$defs"]["TokenCounts"]["properties"]
    assert list(tokens) == [
        "total",
        "input",
        "cache_read",
        "cache_write",
        "cache_write_short",
        "cache_write_long",
        "output",
        "reasoning",
        "reasoning_in_output",
        "image",
    ]


def test_examples_in_the_schema_validate_against_their_own_field(
    documents: dict[str, dict[str, Any]],
) -> None:
    """An example that the field itself would reject teaches the wrong thing."""
    for name, document in documents.items():
        defs = {"$defs": document.get("$defs", {})}
        for path, prop in _properties(document):
            for example in prop.get("examples", []):
                schema = {**defs, **{k: v for k, v in prop.items() if k != "examples"}}
                errors = list(jsonschema.Draft202012Validator(schema).iter_errors(example))
                assert not errors, f"{name}{path}: example {example!r}: {errors[0].message}"


# ---------------------------------------------------------------- example documents


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_example_documents_validate_with_a_plain_json_schema_validator(
    repo_root: Path, documents: dict[str, dict[str, Any]]
) -> None:
    cases = [("edl", p) for p in sorted((repo_root / "examples" / "edl").glob("*.json"))]
    cases += [("post", p) for p in sorted((repo_root / "examples" / "post").glob("*.json"))]
    cases += [("notes", p) for p in sorted((repo_root / "examples" / "notes").glob("*.json"))]
    assert len(cases) >= 6
    for name, path in cases:
        validator = jsonschema.Draft202012Validator(documents[name])
        errors = sorted(validator.iter_errors(_load(path)), key=lambda err: list(err.path))
        assert not errors, f"{path.name}: {errors[0].message} at {list(errors[0].path)}"


def test_json_schema_alone_rejects_what_the_models_reject(
    repo_root: Path, documents: dict[str, dict[str, Any]]
) -> None:
    validator = jsonschema.Draft202012Validator(documents["edl"])
    good = _load(repo_root / "examples" / "edl" / "talking_head.json")
    assert validator.is_valid(good)

    def broken(change: Any) -> dict[str, Any]:
        doc = copy.deepcopy(good)
        change(doc)
        return doc

    cases = {
        "odd crop": lambda d: d["video"][0].__setitem__("crop", [1, 0, 179, 320]),
        "fractional crop": lambda d: d["video"][0].__setitem__("crop", [0, 0, 101.25, 180]),
        "unknown key": lambda d: d["video"][0].__setitem__("sped", 2),
        "unknown top-level key": lambda d: d.__setitem__("colour", "red"),
        "decimal fps": lambda d: d["timeline"].__setitem__("fps", "29.97"),
        "odd width": lambda d: d["timeline"].__setitem__("width", 361),
        "filter off the allowlist": lambda d: d["looks"]["talk_warm"]["filters"][0].__setitem__(
            "name", "movie"
        ),
        "removed reframe rule": lambda d: d["renditions"][1].__setitem__("reframe", "pad"),
        "bad anchor": lambda d: d["overlays"][0].__setitem__("from", "frame:3"),
        "wrong schema name": lambda d: d.__setitem__("schema", "edl/2"),
    }
    for label, change in cases.items():
        assert not validator.is_valid(broken(change)), f"the JSON Schema accepts: {label}"


def test_tools_document_lists_every_tool(repo_root: Path) -> None:
    document = _load(repo_root / "schema" / "tools.schema.json")
    assert document["$id"] == "cutscene://schema/tools"
    names = [tool["name"] for tool in document["tools"]]
    assert len(names) == 12 and "render" in names
    assert all("annotations" in tool for tool in document["tools"])
    # Core tools carry their output schema; outside the core it gives way (docs/internals/contracts.md 8.0 item 6).
    core = {row.name for row in TOOL_TABLE if row.core}
    assert all("outputSchema" in tool for tool in document["tools"] if tool["name"] in core)

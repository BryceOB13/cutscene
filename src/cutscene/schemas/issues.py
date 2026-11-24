"""Turn a Pydantic validation failure into issues with JSON pointers and fixes.

``model_issues(Model, data)`` validates ``data`` against a model and returns
one :class:`~cutscene.schemas.validation.Issue` per problem. The pointer names
the value in the caller's JSON (aliases, no union tags), the rule is
``schema.<kind>`` and the fix quotes the field's example, so an agent can
repair the document without reading the schema.

A crop whose numbers are odd or fractional is reported once, at the crop, with
rule ``crop_even_for_420`` and a fix that holds the nearest even values, in
place of one generic issue per number.

The validator (``cutscene.core.validate``) uses this for its schema stage and
the tool registry uses it for payloads that do not match a tool's input model.
"""

from __future__ import annotations

import difflib
import json
import types
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

from cutscene.schemas.base import pointer
from cutscene.schemas.validation import Issue
from cutscene.tokens import estimate_tokens, fit_tokens

__all__ = ["ISSUE_TOKENS", "NAME_CHARS", "fit_issue", "issues_from_error", "model_issues"]

NAME_CHARS = 40
"""Longest key name from the caller's data that an issue prints; longer ones keep both ends around ``...``."""

NAME_TOKENS = 12
"""A key name an issue prints is also held to this many estimated tokens (CJK runs one per character)."""

VALUE_TOKENS = 16
"""A value from the caller's data that a message quotes back is held to this many estimated tokens."""

MESSAGE_TOKENS = 30
"""Pydantic's own message, which can quote the caller's value (an invalid union tag), is held to this many."""

ISSUE_TOKENS = 75
"""Estimated tokens past which an issue is cut for a result or an error envelope (:func:`fit_issue`).

Section 2 allows 90 tokens per issue. The estimate runs up to about 20%
under the ``o200k_base`` count on text heavy in punctuation (a regular
expression in a pattern fix, a crop's list of numbers), so an issue is held
to 75 estimated tokens, which keeps it at or under 90 counted."""

_ISSUE_CUTS = (("message", 28), ("path", 10), ("message", 14), ("fix", 28), ("fix", 16))
"""How an issue over ``ISSUE_TOKENS`` is cut, one step at a time until it fits.

The message goes first: the fix holds the values that would pass, so it is
cut last and least."""


def _issue_size(issue: Issue) -> int:
    """Estimated tokens of the issue as a result carries it: compact JSON, defaults left out."""
    shown = issue.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    return estimate_tokens(json.dumps(shown, separators=(",", ":"), ensure_ascii=False))


def fit_issue(issue: Issue) -> Issue:
    """``issue`` itself when it fits ``ISSUE_TOKENS``, else a copy with its long fields cut in the middle.

    A message or fix can quote a value the caller sent (a 3,000 character id,
    a key in a script that runs one token per character, the same key in the
    path, the message and the fix); the copy keeps both ends of each field,
    and the caller keeps the full text in its detail file.
    """
    for name, budget in _ISSUE_CUTS:
        if _issue_size(issue) <= ISSUE_TOKENS:
            break
        value = str(getattr(issue, name) or "")
        if value:
            issue = issue.model_copy(update={name: fit_tokens(value, budget)})
    return issue


_TYPE_WORDS = {
    "float_type": "a number",
    "float_parsing": "a number",
    "int_type": "a whole number",
    "int_parsing": "a whole number",
    "int_from_float": "a whole number",
    "string_type": "a string",
    "bool_type": "true or false",
    "bool_parsing": "true or false",
    "list_type": "a list",
    "tuple_type": "a list",
    "dict_type": "an object",
    "model_type": "an object",
    "model_attributes_type": "an object",
}


def model_issues(model: type[BaseModel], data: Any) -> list[Issue]:
    """Validate ``data`` against ``model``. Returns an empty list when it is valid."""
    try:
        model.model_validate(data)
    except ValidationError as exc:
        return issues_from_error(model, data, exc)
    return []


def issues_from_error(model: type[BaseModel], data: Any, exc: ValidationError) -> list[Issue]:
    """Convert a ``ValidationError`` raised for ``data`` into issues, one per pointer."""
    grouped: dict[str, list[tuple[dict[str, Any], list[str | int]]]] = {}
    order: list[str] = []
    crops: dict[str, Issue] = {}
    crop_fields: set[str] = set()
    for detail in exc.errors(include_url=False):
        parts = _clean_loc(data, list(detail["loc"]), str(detail["type"]))
        crop = _odd_crop(data, parts)
        if crop is not None:
            crop_parts, values, field_parts = crop
            crop_path = pointer(*crop_parts)
            crop_fields.add(pointer(*field_parts))
            if crop_path not in crops:
                crops[crop_path] = _crop_issue(_shown_pointer(crop_parts), values)
                order.append(crop_path)
            continue
        path = pointer(*parts)
        if path not in grouped:
            grouped[path] = []
            order.append(path)
        grouped[path].append((dict(detail), parts))
    issues: list[Issue] = []
    for path in order:
        if path in crops:
            issues.append(crops[path])
            continue
        if any(path == c or path.startswith(c + "/") for c in crop_fields):
            # The other shape a crop may take also failed; the crop issue already says what to fix.
            continue
        entries = grouped[path]
        err, parts = entries[0]
        field = _field_at(model, data, parts)
        kind = str(err["type"])
        if len(entries) > 1 and len({str(e["type"]) for e, _ in entries}) > 1:
            # Several union members each rejected the value: report it once.
            forms = fit_tokens(
                "; ".join(sorted({str(e["msg"]) for e, _ in entries})), MESSAGE_TOKENS
            )
            message = f"{_label(parts)} matches none of the accepted forms ({forms})"
            issues.append(
                Issue(
                    path=_shown_pointer(parts),
                    rule="schema.union",
                    message=message,
                    fix=_example_fix(parts, field),
                )
            )
            continue
        issues.append(
            Issue(
                path=_shown_pointer(parts),
                rule=f"schema.{kind}",
                message=_message(err, parts),
                fix=_fix(model, data, err, parts, field),
            )
        )
    return issues


# ---------------------------------------------------------------- locations


def _clean_loc(data: Any, loc: list[str | int], kind: str) -> list[str | int]:
    """Drop union tags and union member labels from a Pydantic location.

    Pydantic puts the discriminator value (``clip``) and smart-union member
    labels (``float``, ``list[...]``) into ``loc``. Neither is a key of the
    caller's JSON, so the walk keeps only items that address the data. A tag
    comes directly after the object it describes and before that object's
    keys: ``("overlays", 0, "image", "image")`` is index, tag, key.
    """
    out: list[str | int] = []
    node: Any = data
    last = len(loc) - 1
    tag_pending = isinstance(node, Mapping) and isinstance(node.get("kind"), str)
    for i, item in enumerate(loc):
        if isinstance(node, Mapping):
            if tag_pending and item == node.get("kind"):
                tag_pending = False
                continue
            tag_pending = False
            if isinstance(item, str) and item in node:
                out.append(item)
                node = node[item]
                tag_pending = isinstance(node, Mapping) and isinstance(node.get("kind"), str)
            elif isinstance(item, str) and i == last and kind == "missing":
                out.append(item)
                node = None
            continue
        if isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
            if isinstance(item, int) and 0 <= item < len(node):
                out.append(item)
                node = node[item]
                tag_pending = isinstance(node, Mapping) and isinstance(node.get("kind"), str)
            continue
        # A scalar, or nothing: whatever follows is a member label.
    if kind in {"union_tag_invalid", "union_tag_not_found"}:
        out.append("kind")
    return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _even(value: float, least: int) -> int:
    """The even whole number nearest a value, never under ``least``. A tie goes to the multiple of 4."""
    return max(2 * round(value / 2), least)


def _odd_crop(
    data: Any, parts: Sequence[str | int]
) -> tuple[list[str | int], list[float], list[str | int]] | None:
    """The crop a failing location sits in, when that crop is four numbers that are not all even whole numbers.

    Looks for a ``crop`` key, or a value under a rendition's ``crops`` map,
    along the location. The crop is the value itself when it is four numbers,
    or keyframe ``[position, [x, y, w, h]]``'s second item. Returns the
    pointer parts of the four-number list, its values, and the pointer parts
    of the crop field that holds it.
    """
    node: Any = data
    walked: list[str | int] = []
    holder: int | None = None
    for i, part in enumerate(parts):
        if isinstance(node, Mapping) and isinstance(part, str) and part in node:
            node = node[part]
        elif (
            isinstance(node, Sequence)
            and not isinstance(node, (str, bytes))
            and isinstance(part, int)
            and 0 <= part < len(node)
        ):
            node = node[part]
        else:
            break
        walked.append(part)
        if part == "crop" or (i > 0 and parts[i - 1] == "crops"):
            holder = len(walked)
            break
    if holder is None:
        return None
    candidates: list[tuple[list[str | int], Any]] = [(walked, node)]
    rest = list(parts[holder:])
    if (
        isinstance(node, Sequence)
        and not isinstance(node, (str, bytes))
        and rest
        and isinstance(rest[0], int)
        and 0 <= rest[0] < len(node)
    ):
        key = node[rest[0]]
        if isinstance(key, Sequence) and not isinstance(key, (str, bytes)) and len(key) == 2:
            candidates.append(([*walked, rest[0], 1], key[1]))
    for where, value in reversed(candidates):
        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) == 4
            and all(_is_number(v) for v in value)
        ):
            numbers = [float(v) for v in value]
            fine = all(
                v == int(v) and int(v) % 2 == 0 and v >= (0 if k < 2 else 2)
                for k, v in enumerate(numbers)
            )
            return None if fine else (where, numbers, walked)
    return None


def _crop_issue(path: str, values: Sequence[float]) -> Issue:
    shown = [int(v) if v == int(v) else v for v in values]
    fixed = [_even(v, 0 if k < 2 else 2) for k, v in enumerate(values)]
    return Issue(
        path=path,
        rule="crop_even_for_420",
        message=f"crop {_json(shown)} is not all even whole numbers, which 4:2:0 video needs",
        fix=f"set crop to {_json(fixed)}",
    )


def _shorten(text: str, limit: int = NAME_CHARS) -> str:
    """``text`` with its middle elided when it is longer than ``limit`` characters or ``NAME_TOKENS`` tokens."""
    if len(text) > limit:
        head = (limit - 3 + 1) // 2
        text = text[:head] + "..." + text[len(text) - (limit - 3 - head) :]
    return fit_tokens(text, NAME_TOKENS)


def _shown_pointer(parts: Sequence[str | int]) -> str:
    """The pointer an issue prints: each key taken from the caller's data cut to ``NAME_CHARS``.

    The full pointer is still used to group problems; only the printed one is
    shortened, so a 6,000-character key costs a few tokens and not thousands.
    """
    return pointer(*(_shorten(p) if isinstance(p, str) else p for p in parts))


def _raw_label(parts: Sequence[str | int]) -> str:
    for part in reversed(parts):
        if isinstance(part, str):
            return part
    return "the document" if not parts else f"item {parts[-1]}"


def _label(parts: Sequence[str | int]) -> str:
    """The name a message or fix prints for the value at ``parts``, at most ``NAME_CHARS`` characters."""
    return _shorten(_raw_label(parts))


# ---------------------------------------------------------------- field lookup


def _unwrap(annotation: Any) -> list[Any]:
    """Flatten Annotated and Union layers into the member types."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _unwrap(get_args(annotation)[0])
    if origin is Union or origin is types.UnionType:
        out: list[Any] = []
        for arg in get_args(annotation):
            out.extend(_unwrap(arg))
        return out
    return [annotation]


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    return [t for t in _unwrap(annotation) if isinstance(t, type) and issubclass(t, BaseModel)]


def _find_field(model: type[BaseModel], key: str) -> FieldInfo | None:
    for name, info in model.model_fields.items():
        if key in (info.alias, name):
            return info
    return None


def _pick_model(models: list[type[BaseModel]], node: Any) -> list[type[BaseModel]]:
    """Narrow union members by the data's ``kind`` when the members carry one."""
    if not isinstance(node, Mapping) or "kind" not in node:
        return models
    wanted = node["kind"]
    picked = []
    for m in models:
        info = m.model_fields.get("kind")
        if (
            info is not None
            and get_origin(info.annotation) is Literal
            and wanted in get_args(info.annotation)
        ):
            picked.append(m)
    return picked or models


def _field_at(model: type[BaseModel], data: Any, parts: Sequence[str | int]) -> FieldInfo | None:
    """The field metadata for the value a pointer names, when it can be found."""
    candidates: list[Any] = [model]
    node: Any = data
    found: FieldInfo | None = None
    for part in parts:
        next_candidates: list[Any] = []
        found = None
        for cand in candidates:
            for typ in _unwrap(cand):
                origin = get_origin(typ)
                if isinstance(typ, type) and issubclass(typ, BaseModel):
                    if isinstance(part, str):
                        for m in _pick_model([typ], node):
                            info = _find_field(m, part)
                            if info is not None:
                                found = found or info
                                next_candidates.append(info.annotation)
                elif origin in (list, tuple, Sequence) and isinstance(part, int):
                    args = get_args(typ)
                    if origin is tuple and args and args[-1] is not Ellipsis:
                        if part < len(args):
                            next_candidates.append(args[part])
                    elif args:
                        next_candidates.append(args[0])
                elif origin in (dict, Mapping) and isinstance(part, str):
                    args = get_args(typ)
                    if len(args) == 2:
                        next_candidates.append(args[1])
        if isinstance(node, Mapping) and isinstance(part, str):
            node = node.get(part)
        elif (
            isinstance(node, Sequence)
            and not isinstance(node, (str, bytes))
            and isinstance(part, int)
        ):
            node = node[part] if 0 <= part < len(node) else None
        else:
            node = None
        candidates = next_candidates
        if not candidates:
            return found
    return found


def _owner_models(
    model: type[BaseModel], data: Any, parts: Sequence[str | int]
) -> list[type[BaseModel]]:
    """The model classes of the object that holds the last pointer part."""
    candidates: list[Any] = [model]
    node: Any = data
    for part in parts[:-1]:
        nxt: list[Any] = []
        for cand in candidates:
            for typ in _unwrap(cand):
                origin = get_origin(typ)
                if isinstance(typ, type) and issubclass(typ, BaseModel) and isinstance(part, str):
                    for m in _pick_model([typ], node):
                        info = _find_field(m, part)
                        if info is not None:
                            nxt.append(info.annotation)
                elif origin in (list, tuple, Sequence) and isinstance(part, int):
                    args = get_args(typ)
                    if origin is tuple and args and args[-1] is not Ellipsis:
                        if part < len(args):
                            nxt.append(args[part])
                    elif args:
                        nxt.append(args[0])
                elif origin in (dict, Mapping) and isinstance(part, str):
                    args = get_args(typ)
                    if len(args) == 2:
                        nxt.append(args[1])
        if isinstance(node, Mapping) and isinstance(part, str):
            node = node.get(part)
        elif (
            isinstance(node, Sequence)
            and not isinstance(node, (str, bytes))
            and isinstance(part, int)
        ):
            node = node[part] if 0 <= part < len(node) else None
        else:
            node = None
        candidates = nxt
    models: list[type[BaseModel]] = []
    for cand in candidates:
        models.extend(_pick_model(_models_in(cand), node))
    return models


# ---------------------------------------------------------------- messages and fixes


def _json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def _short(value: Any, limit: int = 80) -> str:
    """A value the caller sent, as JSON, at most ``limit`` characters and ``VALUE_TOKENS`` tokens."""
    text = (
        _json(value)
        if not isinstance(value, str) or len(value) <= 4 * limit
        else _json(value[: 2 * limit] + value[-2 * limit :])
    )
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return fit_tokens(text, VALUE_TOKENS)


def _example(field: FieldInfo | None) -> str | None:
    if field is not None and field.examples:
        return _json(field.examples[0])
    return None


def _example_fix(parts: Sequence[str | int], field: FieldInfo | None) -> str:
    name = _label(parts)
    example = _example(field)
    if example is not None:
        return f'set "{name}" to a value like {example}'
    if field is not None and field.description:
        return f'set "{name}" as described: {field.description}'
    return f'set "{name}" to a value the schema accepts'


def _message(err: Mapping[str, Any], parts: Sequence[str | int]) -> str:
    kind = str(err["type"])
    name = _label(parts)
    got = err.get("input")
    if kind == "missing":
        return f'required key "{name}" is missing'
    if kind == "extra_forbidden":
        return f'unknown key "{name}"'
    if kind in _TYPE_WORDS:
        return f'"{name}" must be {_TYPE_WORDS[kind]}, got {_short(got)}'
    if kind == "string_pattern_mismatch":
        # The pattern is in the fix; a regular expression runs near one token per
        # character, so the message does not repeat it.
        return f'"{name}" does not match its pattern, got {_short(got)}'
    msg = fit_tokens(str(err.get("msg", "invalid value")), MESSAGE_TOKENS)
    return f'"{name}": {msg[0].lower() + msg[1:] if msg else msg}, got {_short(got)}'


def _fix(
    model: type[BaseModel],
    data: Any,
    err: Mapping[str, Any],
    parts: Sequence[str | int],
    field: FieldInfo | None,
) -> str:
    kind = str(err["type"])
    name = _label(parts)
    ctx: Mapping[str, Any] = err.get("ctx") or {}
    example = _example(field)
    if kind == "missing":
        return f'add "{name}": {example}' if example is not None else f'add "{name}"'
    if kind == "extra_forbidden":
        allowed: list[str] = []
        for owner in _owner_models(model, data, parts):
            allowed.extend(info.alias or key for key, info in owner.model_fields.items())
        allowed = sorted(set(allowed))
        raw = _raw_label(parts)
        close = (
            difflib.get_close_matches(raw, allowed, n=1, cutoff=0.6)
            if len(raw) <= 4 * NAME_CHARS
            else []
        )
        if close:
            return f'rename "{name}" to "{close[0]}", or remove it'
        if allowed:
            return f'remove "{name}"; the keys allowed here are {", ".join(allowed)}'
        return f'remove "{name}"'
    if kind in {"literal_error", "enum"}:
        return f'set "{name}" to one of: {ctx.get("expected", "the listed values")}'
    if kind == "union_tag_invalid":
        return f'set "{ctx.get("discriminator", "kind").strip(chr(39))}" to one of: {ctx.get("expected_tags", "the listed kinds")}'
    if kind == "union_tag_not_found":
        return f"add {ctx.get('discriminator', 'kind')} to say which kind of item this is"
    bounds = {
        "greater_than": ("greater than", "gt"),
        "greater_than_equal": ("at least", "ge"),
        "less_than": ("less than", "lt"),
        "less_than_equal": ("at most", "le"),
        "multiple_of": ("a multiple of", "multiple_of"),
    }
    if kind in bounds:
        words, key = bounds[kind]
        tail = f", for example {example}" if example is not None else ""
        return f'set "{name}" to a value {words} {ctx.get(key)}{tail}'
    if kind == "string_pattern_mismatch":
        tail = f", for example {example}" if example is not None else ""
        return f'write "{name}" to match the pattern {ctx.get("pattern")}{tail}'
    if kind in {"too_short", "too_long", "string_too_short", "string_too_long"}:
        limit = ctx.get("min_length", ctx.get("max_length"))
        words = "at least" if "short" in kind else "at most"
        return f'give "{name}" {words} {limit} item(s) or character(s)'
    return _example_fix(parts, field)

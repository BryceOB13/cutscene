"""Find, load and check context packs, and the ``load_context`` tool.

A pack is a folder holding ``pack.toml`` (see :mod:`cutscene.schemas.pack`
for the layout). :func:`find_pack` looks for it by name in
``Config.pack_search_dirs()``; :func:`load_pack` parses every file into a
:class:`~cutscene.schemas.pack.PackBundle`; :func:`check_pack` compares
``assets.json`` with the files on disk. The renderer, the validator and the
checks reach a document's pack through :func:`pack_for`.

The pack is read as one JSON-like document whose keys are its files, so an
issue's pointer names the file first: ``/pack.toml/brand/logo/x``,
``/assets.json/assets/3/sha256``, ``/notes/2026-11-20_intro.json/notes/0/fix``.

Error codes this module adds: ``pack_invalid`` (a pack file does not parse or
does not match its format; ``details["issues"]`` lists every problem),
``pack_assets`` (``assets.json`` disagrees with the files; the same details).
Check rules ``check_pack`` reports: ``asset_missing``, ``asset_sha256``,
``asset_license``, ``asset_outside_pack``, ``asset_duplicate``,
``asset_unlisted``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from cutscene.config import Config, cache_key
from cutscene.core.edl import Edl
from cutscene.errors import InvalidInput, NotFound, PathRefused
from cutscene.schemas.base import pointer
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.notes import Notes
from cutscene.schemas.pack import AssetEntry, AssetManifest, Pack, PackBundle, StyleTargets
from cutscene.schemas.post import Post
from cutscene.schemas.tools import LoadContextInput, LoadContextOutput
from cutscene.schemas.validation import Issue
from cutscene.tokens import count_tokens, estimate_tokens
from cutscene.tools.registry import MAX_WARNINGS, ToolContext, ToolResult, tool

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

__all__ = [
    "ASSET_FOLDERS",
    "ESTIMATE_MARGIN",
    "FULL_BRIEF_BUDGET",
    "GUARD_SLACK",
    "MAX_WARNING_CHARS",
    "MAX_WARNING_LINES",
    "MIN_BRIEF_BUDGET",
    "PACK_NAME_PATTERN",
    "RESULT_ALLOWANCE",
    "WARNING_ALLOWANCE",
    "check_pack",
    "file_sha256",
    "find_pack",
    "load_context_tool",
    "load_pack",
    "pack_for",
]

PACK_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
"""A pack's name, as ``pack.toml`` and an edit list's ``pack`` field spell it."""

ASSET_FOLDERS: tuple[str, ...] = (
    "captions",
    "fonts",
    "logos",
    "looks",
    "music",
    "notes",
    "references",
    "sfx",
    "templates",
)
"""Folders whose files are assets. A file in one of them that ``assets.json`` does not list draws a warning."""

FULL_BRIEF_BUDGET = 1_000_000
"""Budget used to render the uncut brief that the context/1 file keeps."""

RESULT_ALLOWANCE = 200
"""Tokens the load_context envelope may take beyond budget_tokens (CONTRACTS.md section 2)."""

ESTIMATE_MARGIN = 1.09
"""The most ``estimate_tokens`` reads below the ``o200k_base`` count on mostly ASCII text (``cutscene.tokens``)."""

MIN_BRIEF_BUDGET = 60
"""The smallest budget ``load_context`` cuts the brief to while it fits the envelope in its limit."""

GUARD_SLACK = 12
"""Tokens the result-size guard keeps free for the detail file's name and the elapsed time."""

WARNING_ALLOWANCE = 100
"""Most tokens the ``load_context`` warnings may take; more collapse into one summary line."""

MAX_WARNING_LINES = MAX_WARNINGS
"""Warning lines ``load_context`` sends, the last one a count of the rest (the registry's cap)."""

MAX_WARNING_CHARS = 300
"""Longest warning line, as the registry clips it (CONTRACTS.md section 2, rule 8)."""

_UNKNOWN_LICENSES = {"", "?", "none", "unknown", "n/a", "na", "tbd", "unlicensed"}
_HASH_MEMO: dict[tuple[str, int, int], str] = {}


# ---------------------------------------------------------------- finding


def _looks_like_path(text: str) -> bool:
    """A path names a folder (a separator, ``~`` or a leading dot); any other text is a pack name.

    A bare word that is not a valid pack name is still looked up as a name,
    so an unknown name always raises :class:`NotFound` with the known packs,
    whatever the roots are.
    """
    return "/" in text or "\\" in text or text.startswith(("~", ".")) or os.path.isabs(text)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def find_pack(name: str, config: Config) -> Path:
    """The real path of a pack folder: by name in ``config.pack_search_dirs()``, or a path to one.

    A name matches a folder of that name holding ``pack.toml``; the first
    search folder that has it wins. A path is accepted when it points at a
    folder holding ``pack.toml`` that sits inside a pack search folder or a
    read root. Raises :class:`NotFound` naming the folders searched, and
    :class:`PathRefused` for a path outside the roots.
    """
    text = str(name).strip()
    searched = config.pack_search_dirs()
    if not text:
        raise InvalidInput("the pack name is empty", fix='name a pack, such as "example-studio"')
    if _looks_like_path(text):
        candidate = Path(os.path.expanduser(text))
        if not candidate.is_absolute():
            candidate = config.base_dir / candidate
        real = candidate.resolve()
        if not any(_within(real, d.resolve()) for d in searched if d.exists()):
            real = config.resolve_read(text, kind="dir")
        if (real / "pack.toml").is_file():
            return real
        raise NotFound(
            f"{text} is not a pack folder: it holds no pack.toml",
            fix="point at a folder that holds pack.toml, or name a pack in "
            + ", ".join(config.display_path(d) for d in searched),
            details={"pack": text},
        )
    for folder in searched:
        candidate = folder / text
        if (candidate / "pack.toml").is_file():
            return candidate.resolve()
    known = sorted(
        {
            p.parent.name
            for folder in searched
            if folder.is_dir()
            for p in folder.glob("*/pack.toml")
        }
    )
    raise NotFound(
        f"there is no pack named {text!r} in "
        + ", ".join(config.display_path(d) for d in searched),
        code="not_found",
        fix=("use one of: " + ", ".join(known))
        if known
        else "create packs/<name>/pack.toml, or add a pack folder under [roots] packs in cutscene.toml",
        details={
            "pack": text,
            "searched": [config.display_path(d) for d in searched],
            "known": known,
        },
    )


# ---------------------------------------------------------------- loading


def _issues_for(
    model: type[BaseModel], data: Any, exc: ValidationError, *where: str | int
) -> list[Issue]:
    found = issues_from_error(model, data, exc)
    prefix = pointer(*where)
    return [
        Issue(
            path=prefix + (i.path if i.path not in ("", "/") else ""),
            rule=i.rule,
            message=f"{'/'.join(str(w) for w in where)}: {i.message}",
            fix=i.fix,
            severity=i.severity,
        )
        for i in found
    ]


def _parse_issue(where: tuple[str, ...], message: str, fix: str) -> Issue:
    return Issue(path=pointer(*where), rule="schema.parse", message=message, fix=fix)


def _read_toml(path: Path, where: tuple[str, ...], issues: list[Issue]) -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as exc:
        issues.append(
            _parse_issue(
                where,
                f"{'/'.join(where)} is not valid TOML: {exc}",
                "correct the TOML syntax; every table and key is described in the pack/1 schema",
            )
        )
        return None
    return data


def _read_json(path: Path, where: tuple[str, ...], issues: list[Issue]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        issues.append(
            _parse_issue(
                where,
                f"{'/'.join(where)} is not valid JSON: {exc}",
                "correct the JSON syntax",
            )
        )
        return None


def _validate(
    model: type[BaseModel], data: Any, where: tuple[str, ...], issues: list[Issue]
) -> Any:
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        issues.extend(_issues_for(model, data, exc, *where))
        return None


def load_pack(name_or_path: str | Path, config: Config) -> PackBundle:
    """Read a pack folder into a :class:`PackBundle` whose ``root`` is the real path.

    Reads ``pack.toml`` (:class:`Pack`, required), ``style.json``
    (:class:`StyleTargets`, empty when absent), ``assets.json``
    (:class:`AssetManifest`, empty when absent), ``rules.md`` (empty when
    absent) and every ``notes/*.json`` (:class:`Notes`, in file-name order).
    Every problem in every file is collected first; then
    :class:`InvalidInput` (code ``pack_invalid``) is raised with
    ``details["issues"]``. The pack's ``name`` must equal its folder's name.
    Raises :class:`NotFound` as :func:`find_pack` does.
    """
    root = find_pack(str(name_or_path), config)
    issues: list[Issue] = []

    raw = _read_toml(root / "pack.toml", ("pack.toml",), issues)
    pack = _validate(Pack, raw, ("pack.toml",), issues)
    if pack is not None and pack.name != root.name:
        issues.append(
            Issue(
                path=pointer("pack.toml", "name"),
                rule="pack_name_folder",
                message=f"pack.toml names the pack {pack.name!r} but its folder is {root.name!r}",
                fix=f'set name = "{root.name}" in pack.toml, or rename the folder to {pack.name}',
            )
        )

    style = StyleTargets()
    if (root / "style.json").is_file():
        found = _validate(
            StyleTargets,
            _read_json(root / "style.json", ("style.json",), issues),
            ("style.json",),
            issues,
        )
        style = found if found is not None else style

    assets: list[AssetEntry] = []
    if (root / "assets.json").is_file():
        manifest = _validate(
            AssetManifest,
            _read_json(root / "assets.json", ("assets.json",), issues),
            ("assets.json",),
            issues,
        )
        assets = list(manifest.assets) if manifest is not None else []

    rules_md = ""
    if (root / "rules.md").is_file():
        try:
            rules_md = (root / "rules.md").read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            issues.append(
                _parse_issue(
                    ("rules.md",), f"rules.md is not UTF-8 text: {exc}", "save rules.md as UTF-8"
                )
            )

    notes: list[Notes] = []
    notes_dir = root / "notes"
    if notes_dir.is_dir():
        for path in sorted(notes_dir.glob("*.json")):
            where = ("notes", path.name)
            found = _validate(Notes, _read_json(path, where, issues), where, issues)
            if found is not None:
                notes.append(found)

    if issues or pack is None:
        first = issues[0] if issues else None
        raise InvalidInput(
            f"pack {root.name} has {len(issues)} problem(s)"
            + (f"; first: {first.path} {first.message}" if first else ""),
            code="pack_invalid",
            fix=first.fix if first else "add a pack.toml that matches pack/1",
            details={"pack": root.name, "issues": [i.to_json_dict() for i in issues]},
        )
    return PackBundle(
        root=root, pack=pack, style=style, assets=assets, rules_md=rules_md, notes=notes
    )


def pack_for(doc: Edl | Post, config: Config) -> PackBundle | None:
    """The pack an edit list or a post names in its ``pack`` field, loaded; ``None`` when it names none."""
    name = doc.pack
    if name is None:
        return None
    return load_pack(name, config)


# ---------------------------------------------------------------- checking


def file_sha256(path: Path) -> str:
    """sha256 of a file, remembered for this process by real path, size and modification time."""
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    known = _HASH_MEMO.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    value = digest.hexdigest()
    _HASH_MEMO[key] = value
    return value


def _referenced_files(bundle: PackBundle) -> list[tuple[str, str]]:
    """``(pointer, path)`` of every file pack.toml names."""
    pack = bundle.pack
    refs: list[tuple[str, str]] = []
    if pack.brand.logo is not None:
        refs.append((pointer("pack.toml", "brand", "logo", "file"), pack.brand.logo.file))
    for key, path in sorted(pack.brand.fonts.items()):
        refs.append((pointer("pack.toml", "brand", "fonts", key), path))
    if pack.captions.template is not None:
        refs.append((pointer("pack.toml", "captions", "template"), pack.captions.template))
    font = pack.captions.font
    if font not in pack.brand.fonts and font.lower().endswith((".ttf", ".otf", ".ttc", ".woff2")):
        refs.append((pointer("pack.toml", "captions", "font"), font))
    return refs


def _normal(rel: str) -> str:
    text = rel.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def check_pack(bundle: PackBundle) -> list[Issue]:
    """Compare ``assets.json`` with the pack's files.

    Errors: a listed file that is missing (``asset_missing``), whose sha256
    differs (``asset_sha256``), whose license is blank or unknown
    (``asset_license``), that leaves the pack folder (``asset_outside_pack``)
    or that is listed twice (``asset_duplicate``); a file ``pack.toml`` names
    that the manifest does not list (``asset_unlisted``). Warning: a file in
    one of :data:`ASSET_FOLDERS` that the manifest does not list
    (``asset_unlisted``). Issues come in manifest order, then the rest.
    """
    issues: list[Issue] = []
    root = bundle.root.resolve()
    listed: set[str] = set()
    for index, entry in enumerate(bundle.assets):
        where = ("assets.json", "assets", index)
        rel = _normal(entry.path)
        if rel in listed:
            issues.append(
                Issue(
                    path=pointer(*where, "path"),
                    rule="asset_duplicate",
                    message=f"{rel} is listed more than once in assets.json",
                    fix=f"keep one entry for {rel}",
                )
            )
            continue
        listed.add(rel)
        if entry.license.strip().lower() in _UNKNOWN_LICENSES:
            issues.append(
                Issue(
                    path=pointer(*where, "license"),
                    rule="asset_license",
                    message=f"{rel} has no known license ({entry.license!r})",
                    fix='set license to the SPDX id the file is used under, such as "CC0-1.0", '
                    "or remove the file from the pack",
                )
            )
        try:
            real = bundle.resolve(rel, must_exist=False)
        except PathRefused as exc:
            issues.append(
                Issue(
                    path=pointer(*where, "path"),
                    rule="asset_outside_pack",
                    message=exc.message,
                    fix="list files by their path inside the pack folder, such as sfx/tick.wav",
                )
            )
            continue
        if not real.is_file():
            issues.append(
                Issue(
                    path=pointer(*where, "path"),
                    rule="asset_missing",
                    message=f"{rel} is listed in assets.json but does not exist in pack {bundle.pack.name}",
                    fix=f"add {rel} to the pack folder, or remove its entry from assets.json",
                )
            )
            continue
        actual = file_sha256(real)
        if actual != entry.sha256:
            issues.append(
                Issue(
                    path=pointer(*where, "sha256"),
                    rule="asset_sha256",
                    message=f"{rel} has sha256 {actual[:12]}..., and assets.json records {entry.sha256[:12]}...",
                    fix=f'if the new file is intended, set sha256 to "{actual}"; otherwise restore the original file',
                )
            )
    for ref_pointer, rel in _referenced_files(bundle):
        if _normal(rel) not in listed:
            issues.append(
                Issue(
                    path=ref_pointer,
                    rule="asset_unlisted",
                    message=f"pack.toml names {rel}, which assets.json does not list",
                    fix=f"add {rel} to assets.json with its sha256, role and license",
                )
            )
    for folder in ASSET_FOLDERS:
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(root).as_posix()
            if rel not in listed:
                issues.append(
                    Issue(
                        path=pointer("assets.json", "assets"),
                        rule="asset_unlisted",
                        message=f"{rel} is in the pack folder but not in assets.json, so it may not be used",
                        fix=f"add {rel} to assets.json with its sha256, role and license, or delete it",
                        severity="warning",
                    )
                )
    return issues


# ---------------------------------------------------------------- the tool


def _resolve_task(task_id: str | None) -> Any:
    if task_id is None:
        return None
    from cutscene.schemas.task import find_task, load_task

    return load_task(find_task(task_id))


def _warning_lines(issues: list[Issue], pack: str) -> list[str]:
    """One line per warning, at most :data:`MAX_WARNING_LINES`; a summary line when they take too many tokens."""
    lines = [
        f"{i.path} {i.rule}: {i.message}"[:MAX_WARNING_CHARS]
        for i in issues[: MAX_WARNING_LINES - 1]
    ]
    if len(issues) == MAX_WARNING_LINES:
        lines.append(
            f"{issues[-1].path} {issues[-1].rule}: {issues[-1].message}"[:MAX_WARNING_CHARS]
        )
    elif len(issues) > MAX_WARNING_LINES:
        lines.append(
            f"{len(issues) - (MAX_WARNING_LINES - 1)} more pack warnings; run cutscene pack check {pack}"
        )
    if _guard_tokens(json.dumps(lines, ensure_ascii=False)) <= WARNING_ALLOWANCE:
        return lines
    rules = sorted({i.rule for i in issues})
    return [
        f"pack {pack} has {len(issues)} warning(s) ({', '.join(rules)}); "
        f"run cutscene pack check {pack} for the list"
    ]


def _guard_tokens(text: str) -> int:
    """An upper bound on the ``o200k_base`` tokens of ``text`` for the result-size guard.

    ``estimate_tokens`` reads at most :data:`ESTIMATE_MARGIN` times low on
    mostly ASCII text, but it counts three non-ASCII letters as one token,
    and CJK text runs near one token per character. When more than 2 % of
    the characters are non-ASCII, the guard counts with tiktoken when it is
    installed, else it counts every non-ASCII character as one token.
    """
    base = estimate_tokens(text)
    wide = sum(1 for ch in text if ord(ch) > 0x7F)
    if wide * 50 <= len(text):
        return math.ceil(base * ESTIMATE_MARGIN)
    if importlib.util.find_spec("tiktoken") is not None:
        return count_tokens(text)
    return math.ceil((base + wide) * ESTIMATE_MARGIN)


@tool(name="load_context")
def load_context_tool(args: LoadContextInput, ctx: ToolContext) -> ToolResult[LoadContextOutput]:
    """Load a pack, render its brief within ``budget_tokens`` and write the ``context/1`` file.

    An unknown pack raises :class:`NotFound`; a pack file that does not parse
    raises :class:`InvalidInput` (``pack_invalid``); an ``assets.json`` that
    disagrees with the files raises :class:`InvalidInput` (``pack_assets``)
    with the issues. Unlisted files come back as warnings.
    """
    from cutscene.packs.brief import render_brief, write_context_file

    bundle = load_pack(args.pack, ctx.config)
    issues = check_pack(bundle)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        first = errors[0]
        raise InvalidInput(
            f"pack {bundle.pack.name}: assets.json disagrees with the files in {len(errors)} place(s); "
            f"first: {first.path} {first.message}",
            code="pack_assets",
            fix=first.fix,
            details={"pack": bundle.label, "issues": [i.to_json_dict() for i in errors]},
        )
    task = _resolve_task(args.task)
    warnings = _warning_lines(issues, bundle.pack.name)
    usable = sum(1 for a in bundle.assets if a.role not in ("note", "reference"))
    # The brief is cut by the estimate; the envelope's limit is budget_tokens + 200 o200k
    # tokens. The brief is cut further only when an upper bound on the whole envelope
    # (_guard_tokens) could pass the limit. The detail path is measured at its real length.
    limit = args.budget_tokens + RESULT_ALLOWANCE
    budget = args.budget_tokens
    # A cache name in hex tokenizes into more tokens than sixteen zeros, so the guard
    # measures a real-looking name and keeps GUARD_SLACK tokens for the digits it cannot know.
    sample_detail = ctx.config.display_path(
        ctx.config.cache_path("context", cache_key("context", bundle.label), ".json")
    )
    while True:
        brief = render_brief(bundle, task=task, budget_tokens=budget)
        frames = [ctx.config.display_path(p) for p in brief.reference_frames]
        probe = _output(brief, usable, frames, detail=sample_detail)
        if budget <= MIN_BRIEF_BUDGET or _envelope_tokens(probe, warnings) <= limit - GUARD_SLACK:
            break
        budget = max(MIN_BRIEF_BUDGET, budget - max(25, budget // 20))
    full = (
        render_brief(bundle, task=task, budget_tokens=FULL_BRIEF_BUDGET)
        if brief.truncated
        else brief
    )
    detail = write_context_file(brief, ctx.config, full_text=full.text)
    result = _output(brief, usable, frames, detail=ctx.config.display_path(detail))
    return ToolResult(result=result, warnings=warnings)


def _output(brief: Any, assets: int, frames: list[str], *, detail: str) -> LoadContextOutput:
    return LoadContextOutput(
        pack=brief.pack,
        brief=brief.text,
        tokens=brief.tokens,
        truncated=bool(brief.truncated),
        targets=len(brief.targets),
        assets=assets,
        reference_frames=frames,
        detail=detail,
    )


def _envelope_tokens(result: LoadContextOutput, warnings: list[str]) -> int:
    envelope: dict[str, Any] = {
        "status": "ok",
        "result": result.to_json_dict(),
        "elapsed_ms": 99999,
    }
    if warnings:
        envelope["warnings"] = warnings
    return _guard_tokens(json.dumps(envelope, separators=(",", ":"), ensure_ascii=False))

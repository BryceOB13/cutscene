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

Every pack file is read only when its real path is inside the pack folder,
and the pack folder only when it is inside a read root or the packs that ship
with cutscene. A link that leads out is reported, never followed, and the
open follows no link at all, so a link swapped in after the test is refused.

Error codes this module adds: ``pack_invalid`` (a pack file does not parse,
does not match its format or leads out of the pack folder) and
``pack_assets`` (``assets.json`` disagrees with the files). Both list at most
:data:`ISSUES_LISTED` issues in ``details["issues"]``, count the rest in
``issues_left_out`` and, when anything was cut, write every issue to a
``pack_issues/1`` file in the cache namespace ``context`` named by
``details["detail"]``. Load rules: ``schema.parse``, ``pack_name_folder``,
``pack_file_outside``. Check rules ``check_pack`` reports: ``asset_missing``,
``asset_sha256``, ``asset_license``, ``asset_outside_pack``,
``asset_duplicate``, ``asset_unlisted``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import BaseModel, Field, ValidationError

from cutscene import safefs
from cutscene.config import Config, cache_key
from cutscene.core.edl import Edl
from cutscene.errors import CutsceneError, InvalidInput, NotFound, PathRefused
from cutscene.safefs import short_path
from cutscene.schemas.base import Model, pointer
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.notes import Notes
from cutscene.schemas.pack import AssetEntry, AssetManifest, Pack, PackBundle, StyleTargets
from cutscene.schemas.post import Post
from cutscene.schemas.tools import LINE_LIMIT, LoadContextInput, LoadContextOutput
from cutscene.schemas.validation import Issue
from cutscene.tokens import count_tokens, estimate_tokens, json_tokens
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
    "ISSUES_LISTED",
    "MAX_WARNING_CHARS",
    "MAX_WARNING_LINES",
    "MIN_BRIEF_BUDGET",
    "PACK_NAME_PATTERN",
    "RESULT_ALLOWANCE",
    "WARNING_ALLOWANCE",
    "PackIssues",
    "check_pack",
    "file_sha256",
    "find_pack",
    "issue_details",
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
"""Tokens the load_context envelope may take beyond budget_tokens (docs/internals/contracts.md section 2)."""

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
"""Longest warning line, as the registry clips it (docs/internals/contracts.md section 2, rule 8)."""

ISSUES_LISTED = LINE_LIMIT
"""Most issues a ``pack_invalid`` or ``pack_assets`` error lists; the rest are counted and go to a detail file."""

ISSUES_FILE_VERSION = 1
"""Part of the cache key of a ``pack_issues/1`` detail file."""

NAME_SHOWN = 64
"""Longest pack or folder name an error shows (a pack name is at most 64 characters)."""

FOLDER_SHOWN = 120
"""Longest search folder path an error shows."""

NAMES_CHARS = 240
"""Most characters of known pack names an unknown-pack error lists, so its fix stays under the registry's 300-character clip."""

POINTER_CHARS = 60
RULE_CHARS = 40
MESSAGE_CHARS = 120
FIX_CHARS = 100
"""Longest pointer, rule, message and fix of an issue listed in an error, before the token cut below."""

ISSUE_TOKENS = 64
"""Most ``o200k_base`` tokens of one issue listed in an error.

The error budget is 500 tokens, or 60 plus 90 per listed issue when that is
more (``cutscene.profiles.error_budget``). With the message, fix and the
other keys held to :data:`HEADER_TOKENS`, 64 per issue fits that budget for
any count from 1 to :data:`ISSUES_LISTED`.
"""

MESSAGE_TOKENS = 70
FIX_TOKENS = 40
"""Most tokens of a pack error's own message and fix."""

HEADER_TOKENS = 170
"""Most tokens of a pack error envelope apart from its listed issues (status, code, message, fix, counts, detail path)."""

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


def _pack_folder(candidate: Path, config: Config) -> Path:
    """The real path of a pack folder, tested against the read roots and the packs that ship with cutscene.

    A pack folder that is a link leading out of those folders raises
    :class:`PathRefused`, so its files are never read.
    """
    return config.resolve_read(candidate, kind="dir", builtin_packs=True)


def _where_searched(searched: tuple[Path, ...], config: Config) -> str:
    """The pack folders searched, as one short phrase: the first by name, the rest by count."""
    if not searched:
        return "no pack folder"
    first = short_path(config.display_path(searched[0]), FOLDER_SHOWN)
    if len(searched) == 1:
        return first
    return f"{first} and {len(searched) - 1} other pack folder(s)"


def _known_packs(searched: tuple[Path, ...], config: Config) -> list[str]:
    """Names of the packs in the search folders, sorted; a folder that leads out of the roots is left out."""
    names: set[str] = set()
    for folder in searched:
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if not os.path.lexists(os.path.join(entry.path, "pack.toml")):
                continue
            try:
                _pack_folder(Path(entry.path), config)
            except (PathRefused, NotFound):
                continue
            names.add(entry.name)
    return sorted(names)


def _capped_names(names: list[str]) -> tuple[list[str], int]:
    """At most :data:`LINE_LIMIT` names within :data:`NAMES_CHARS` characters, and how many were left out."""
    listed: list[str] = []
    used = 0
    for name in names[:LINE_LIMIT]:
        shown = short_path(name, NAME_SHOWN)
        if listed and used + len(shown) + 2 > NAMES_CHARS:
            break
        listed.append(shown)
        used += len(shown) + 2
    return listed, len(names) - len(listed)


def find_pack(name: str, config: Config) -> Path:
    """The real path of a pack folder: by name in ``config.pack_search_dirs()``, or a path to one.

    A name matches a folder of that name holding ``pack.toml``; the first
    search folder that has it wins. A path is accepted when it points at a
    folder holding ``pack.toml`` inside a read root or the packs that ship
    with cutscene. A pack folder that is a link leading out of those folders
    raises :class:`PathRefused`. An unknown name raises :class:`NotFound`
    naming the first folder searched, the count of the rest and at most
    :data:`LINE_LIMIT` known packs.
    """
    text = str(name).strip()
    searched = config.pack_search_dirs()
    if not text:
        raise InvalidInput("the pack name is empty", fix='name a pack, such as "example-studio"')
    shown = short_path(text, NAME_SHOWN)
    if _looks_like_path(text):
        candidate = Path(os.path.expanduser(text))
        if not candidate.is_absolute():
            candidate = config.base_dir / candidate
        real = _pack_folder(candidate, config)
        if os.path.lexists(real / "pack.toml"):
            return real
        raise NotFound(
            f"{shown} is not a pack folder: it holds no pack.toml",
            fix="point at a folder that holds pack.toml, or name a pack in "
            + _where_searched(searched, config),
            details={"pack": shown},
        )
    for folder in searched:
        candidate = folder / text
        if os.path.lexists(candidate / "pack.toml"):
            return _pack_folder(candidate, config)
    known = _known_packs(searched, config)
    listed, left_out = _capped_names(known)
    if listed:
        fix = "use one of: " + ", ".join(listed) + (f", and {left_out} more" if left_out else "")
    else:
        fix = "create packs/<name>/pack.toml, or add a pack folder under [roots] packs in cutscene.toml"
    details: dict[str, Any] = {"pack": shown, "searched": len(searched), "known": listed}
    if left_out:
        details["known_left_out"] = left_out
    raise NotFound(
        f"there is no pack named {shown!r} in {_where_searched(searched, config)}",
        code="not_found",
        fix=fix,
        details=details,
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


def _open_checked(real: Path, config: Config) -> BinaryIO:
    """Open the pack file at the canonical path ``real``, and only that file.

    ``config`` decides that ``real`` may be read (the read roots and the packs
    that ship with cutscene). If ``real`` became a link since it was checked,
    it now resolves elsewhere and is refused; the open itself follows no link
    on the whole path, so a link swapped in after this test is refused too.
    """
    allowed = config.resolve_read(real, kind="file", builtin_packs=True)
    if not safefs.same_location(allowed, real):
        shown = short_path(config.display_path(real), FOLDER_SHOWN)
        raise PathRefused(
            f"{shown} changed after it was checked: it is now a link",
            code="link_in_the_way",
            fix="keep links out of the pack folder",
            details={"path": shown},
        )
    return safefs.open_read(real)


class _PackFiles:
    """Reads the files of one pack folder, never outside it.

    ``root`` is the pack folder's real path, already tested against the read
    roots. A file is read only when its real path is inside ``root``: a link
    that leads out of the pack (even to another readable folder) is reported
    as a ``pack_file_outside`` issue and its content is never read. The read
    itself goes through ``Config.read_text``, which opens the real path
    without following a link swapped in after the test.
    """

    def __init__(self, root: Path, config: Config, issues: list[Issue]) -> None:
        self.root = root
        self.config = config
        self.issues = issues

    def present(self, *parts: str) -> bool:
        """True when something (a file, a folder or a link) has this name inside the pack."""
        return os.path.lexists(self.root.joinpath(*parts))

    def _outside(self, parts: tuple[str, ...], why: str) -> None:
        rel = "/".join(parts)
        self.issues.append(
            Issue(
                path=pointer(*parts),
                rule="pack_file_outside",
                message=f"{rel} {why}, so it is not read",
                fix=f"replace {rel} with the file itself, inside the pack folder",
            )
        )

    def inside(self, *parts: str) -> Path | None:
        """The real path of ``parts`` when it stays inside the pack; else an issue and None."""
        real = safefs.canonical(Path(os.path.realpath(self.root.joinpath(*parts))))
        if safefs.inside(real, self.root):
            return real
        self._outside(parts, f"is a link that leads out of pack folder {self.root.name}")
        return None

    def text(self, *parts: str) -> str | None:
        """The UTF-8 text of a pack file, or None with an issue when it cannot be read."""
        real = self.inside(*parts)
        if real is None:
            return None
        rel = "/".join(parts)
        try:
            with _open_checked(real, self.config) as handle:
                return handle.read().decode("utf-8")
        except PathRefused:
            self._outside(parts, "leads out of the allowed folders")
        except NotFound:
            self.issues.append(
                _parse_issue(parts, f"{rel} is not a regular file", f"make {rel} a plain file")
            )
        except UnicodeDecodeError as exc:
            self.issues.append(
                _parse_issue(parts, f"{rel} is not UTF-8 text: {exc}", f"save {rel} as UTF-8")
            )
        except CutsceneError as exc:
            self.issues.append(
                _parse_issue(parts, f"{rel} cannot be read: {exc.message}", f"check {rel}")
            )
        return None


def _parse_toml(text: str | None, where: tuple[str, ...], issues: list[Issue]) -> Any:
    if text is None:
        return None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        issues.append(
            _parse_issue(
                where,
                f"{'/'.join(where)} is not valid TOML: {exc}",
                "correct the TOML syntax; every table and key is described in the pack/1 schema",
            )
        )
        return None


def _parse_json(text: str | None, where: tuple[str, ...], issues: list[Issue]) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        issues.append(
            _parse_issue(
                where,
                f"{'/'.join(where)} is not valid JSON: {exc}",
                "correct the JSON syntax",
            )
        )
        return None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _fit(text: str, tokens: int) -> str:
    """``text`` cut at the end until it measures at most ``tokens`` (``json_tokens``, as the budgets are measured)."""
    while len(text) > 12 and json_tokens(text) > tokens:
        text = _clip(text, max(12, len(text) * 3 // 4))
    return text


def _clipped(issue: Issue) -> dict[str, Any]:
    """An issue as an error envelope lists it: cut until it measures at most :data:`ISSUE_TOKENS`.

    Repetitive or non-Latin text can take a token per character or two, so
    the cut is measured, not counted in characters. The longest of the
    message, fix and pointer is shortened by a quarter at a time.
    """
    data = issue.to_json_dict()
    data["path"] = short_path(issue.path, POINTER_CHARS)
    data["rule"] = _clip(issue.rule, RULE_CHARS)
    data["message"] = _clip(issue.message, MESSAGE_CHARS)
    data["fix"] = _clip(issue.fix, FIX_CHARS)
    while json_tokens(data) > ISSUE_TOKENS:
        key = max(("message", "fix", "path"), key=lambda k: len(data[k]))
        text = data[key]
        if len(text) <= 12:
            break
        keep = max(12, len(text) * 3 // 4)
        data[key] = short_path(text, keep) if key == "path" else _clip(text, keep)
    return data


def _error_message(head: str, first: Issue | None) -> str:
    """A pack error's message: what is wrong and the first problem, within :data:`MESSAGE_TOKENS`."""
    if first is None:
        return head
    line = f"{short_path(first.path, POINTER_CHARS)} {_clip(first.message, MESSAGE_CHARS)}"
    return _fit(f"{head}; first: {line}", MESSAGE_TOKENS)


def _error_fix(first: Issue | None, default: str) -> str:
    return _fit(_clip(first.fix, FIX_CHARS), FIX_TOKENS) if first is not None else default


class PackIssues(Model):
    """``pack_issues/1``: every problem found in a pack, the detail file a capped error points to."""

    schema_: Literal["pack_issues/1"] = Field(
        default="pack_issues/1", alias="schema", description="Format name and major version."
    )
    pack: str = Field(description="The pack, as name@version or its folder's name.")
    issues: list[Issue] = Field(description="Every problem, uncut, in the order found.")


def _write_issue_file(pack: str, issues: Sequence[Issue], config: Config) -> Path:
    doc = PackIssues(pack=pack, issues=list(issues))
    text = doc.to_json(indent=2)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path = config.cache_path(
        "context", cache_key("pack_issues", pack, digest, ISSUES_FILE_VERSION), ".json"
    )
    return config.write_text(path, text)


def issue_details(pack: str, issues: Sequence[Issue], config: Config | None) -> dict[str, Any]:
    """``details`` for a ``pack_invalid`` or ``pack_assets`` error, within the error budget.

    At most :data:`ISSUES_LISTED` issues are listed, each field cut to a few
    lines' worth. When any issue is left out or cut and ``config`` is given,
    every issue, uncut, goes to a ``pack_issues/1`` file in the cache
    namespace ``context``, and ``details["detail"]`` names it. A detail file
    that cannot be written is left out; the error itself still stands.
    """
    listed = [_clipped(i) for i in issues[:ISSUES_LISTED]]
    details: dict[str, Any] = {"pack": _fit(short_path(pack, NAME_SHOWN), 24), "issues": listed}
    left_out = len(issues) - len(listed)
    if left_out:
        details["issues_left_out"] = left_out
    cut = left_out > 0 or any(
        row != issue.to_json_dict() for row, issue in zip(listed, issues, strict=False)
    )
    if cut and config is not None:
        try:
            details["detail"] = config.display_path(_write_issue_file(pack, issues, config))
        except (CutsceneError, OSError):
            pass
    return details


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
    files = _PackFiles(root, config, issues)

    raw = _parse_toml(files.text("pack.toml"), ("pack.toml",), issues)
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
    if files.present("style.json"):
        found = _validate(
            StyleTargets,
            _parse_json(files.text("style.json"), ("style.json",), issues),
            ("style.json",),
            issues,
        )
        style = found if found is not None else style

    assets: list[AssetEntry] = []
    if files.present("assets.json"):
        manifest = _validate(
            AssetManifest,
            _parse_json(files.text("assets.json"), ("assets.json",), issues),
            ("assets.json",),
            issues,
        )
        assets = list(manifest.assets) if manifest is not None else []

    rules_md = ""
    if files.present("rules.md"):
        rules_md = files.text("rules.md") or ""

    notes: list[Notes] = []
    if files.present("notes"):
        notes_real = files.inside("notes")
        if notes_real is not None and os.path.isdir(notes_real):
            for name in sorted(n for n in os.listdir(notes_real) if n.endswith(".json")):
                where = ("notes", name)
                found = _validate(
                    Notes, _parse_json(files.text(*where), where, issues), where, issues
                )
                if found is not None:
                    notes.append(found)

    if issues or pack is None:
        first = issues[0] if issues else None
        raise InvalidInput(
            _error_message(
                f"pack {short_path(root.name, NAME_SHOWN)} has {len(issues)} problem(s)", first
            ),
            code="pack_invalid",
            fix=_error_fix(first, "add a pack.toml that matches pack/1"),
            details=issue_details(root.name, issues, config),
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


def file_sha256(path: Path, *, config: Config | None = None) -> str:
    """sha256 of a pack file, remembered for this process by real path, size and modification time.

    ``path`` is a real path :meth:`PackBundle.resolve` returned. With
    ``config`` it must be inside the read roots or the packs that ship with
    cutscene, and must not have become a link since it was resolved. Either
    way no link on the path is followed when the file is opened, so the bytes
    hashed are the bytes of the file that was checked.
    """
    real = safefs.canonical(Path(os.path.abspath(path)))
    handle = _open_checked(real, config) if config is not None else safefs.open_read(real)
    with handle:
        st = os.fstat(handle.fileno())
        key = (str(real), st.st_size, st.st_mtime_ns)
        known = _HASH_MEMO.get(key)
        if known is not None:
            return known
        digest = hashlib.sha256()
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


def check_pack(bundle: PackBundle, *, config: Config | None = None) -> list[Issue]:
    """Compare ``assets.json`` with the pack's files.

    With ``config``, each listed file is opened through ``Config.open_read``
    (the read roots and the packs that ship with cutscene).

    Errors: a listed file that is missing (``asset_missing``), whose sha256
    differs (``asset_sha256``), whose license is blank or unknown
    (``asset_license``), that leaves the pack folder (``asset_outside_pack``)
    or that is listed twice (``asset_duplicate``); a file ``pack.toml`` names
    that the manifest does not list (``asset_unlisted``). Warning: a file in
    one of :data:`ASSET_FOLDERS` that the manifest does not list
    (``asset_unlisted``). Issues come in manifest order, then the rest.
    """
    issues: list[Issue] = []
    root = safefs.canonical(Path(os.path.realpath(bundle.root)))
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
        missing = Issue(
            path=pointer(*where, "path"),
            rule="asset_missing",
            message=f"{rel} is listed in assets.json but does not exist in pack {bundle.pack.name}",
            fix=f"add {rel} to the pack folder, or remove its entry from assets.json",
        )
        if not os.path.isfile(real):
            issues.append(missing)
            continue
        try:
            actual = file_sha256(real, config=config)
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
        except NotFound:
            issues.append(missing)
            continue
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
    for rel in _asset_folder_files(root):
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


def _asset_folder_files(root: Path) -> list[str]:
    """Paths, inside the pack, of the files under :data:`ASSET_FOLDERS`, sorted.

    The walk never follows a link to a folder. A link to a file is counted
    only when its real path stays inside the pack, and an asset folder that is
    itself a link leading out of the pack is skipped, so no name from outside
    the pack reaches a warning.
    """
    found: list[Path] = []
    for folder in ASSET_FOLDERS:
        base = root / folder
        if not os.path.lexists(base):
            continue
        real_base = safefs.canonical(Path(os.path.realpath(base)))
        if not safefs.inside(real_base, root) or not os.path.isdir(real_base):
            continue
        for dirpath, _dirnames, filenames in os.walk(real_base, followlinks=False):
            here = Path(dirpath)
            for name in filenames:
                if name.startswith("."):
                    continue
                path = here / name
                if os.path.islink(path):
                    target = safefs.canonical(Path(os.path.realpath(path)))
                    if not safefs.inside(target, root) or not os.path.isfile(target):
                        continue
                elif not os.path.isfile(path):
                    continue
                found.append(Path(folder) / path.relative_to(real_base))
    return [p.as_posix() for p in sorted(found)]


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
    issues = check_pack(bundle, config=ctx.config)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        first = errors[0]
        raise InvalidInput(
            _error_message(
                f"pack {bundle.pack.name}: assets.json disagrees with the files "
                f"in {len(errors)} place(s)",
                first,
            ),
            code="pack_assets",
            fix=_error_fix(first, ""),
            details=issue_details(bundle.label, errors, ctx.config),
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
    from cutscene.profiles import current

    profile = current(ctx.config)
    evidence = [ctx.config.display_path(p) for p in evidence_sheets(bundle, ctx.config)]
    while True:
        brief = render_brief(bundle, task=task, budget_tokens=budget, profile=profile)
        frames = [ctx.config.display_path(p) for p in brief.reference_frames] + evidence
        probe = _output(brief, usable, frames, detail=sample_detail)
        if budget <= MIN_BRIEF_BUDGET or _envelope_tokens(probe, warnings) <= limit - GUARD_SLACK:
            break
        budget = max(MIN_BRIEF_BUDGET, budget - max(25, budget // 20))
    full = (
        render_brief(bundle, task=task, budget_tokens=FULL_BRIEF_BUDGET, profile=profile)
        if brief.truncated
        else brief
    )
    detail = write_context_file(brief, ctx.config, full_text=full.text)
    result = _output(brief, usable, frames, detail=ctx.config.display_path(detail))
    return ToolResult(result=result, warnings=warnings)


def evidence_sheets(bundle: PackBundle, config: Config) -> list[Path]:
    """Evidence sheets of the pack's references that the person allowed the agent to see.

    A reference joins a pack as a ``reference:<id>`` source of its
    ``style.json``. Its sheet is listed only when the reference was measured
    with ``--own`` or ``--show-agent`` (docs/internals/contracts.md 8.0 item 9) and the sheet
    is still in the cache; otherwise it never reaches a result.
    """
    refs = [
        s.file.split(":", 1)[1] for s in bundle.style.sources if s.file.startswith("reference:")
    ]
    if not refs:
        return []
    try:
        from cutscene.reference.measure import reference_dir
        from cutscene.reference.models import ReferenceProfile
    except ImportError:
        return []
    out: list[Path] = []
    for ref in refs:
        folder = reference_dir(config, ref)
        sheet = folder / "evidence" / "sheet.jpg"
        try:
            profile = ReferenceProfile.from_json(config.read_text(folder / "profile.json"))
        except (CutsceneError, OSError, ValueError):
            continue
        if (profile.source.own or profile.source.show_agent) and sheet.is_file():
            out.append(sheet)
    return out[:_MAX_EVIDENCE_SHEETS]


_MAX_EVIDENCE_SHEETS = 4
"""Most evidence sheets one load_context result lists."""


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

"""Exports from edl/1 to other formats: the dispatcher and the ``export`` tool.

Module C1 (docs/internals/contracts.md section 7). :func:`export` is the only entry point.
It loads the edit, validates it (M4), probes its sources once (M1), checks
the output folder against the output root, asks the target module which
files it would write and refuses to replace any without ``overwrite``, calls
the target module, writes ``export.json`` (``export/1``) and reads back every
file it lists: each must exist with the sha256 recorded for it, and the
target's own round trip must hold.

Targets and their modules (``cutscene.schemas.export.EXPORT_TARGETS``):
``srt`` and ``vtt`` (:mod:`cutscene.connectors.srt`), ``otio``
(:mod:`cutscene.connectors.otio`, needs the ``otio`` extra),
``fcpxml`` (:mod:`cutscene.connectors.fcpxml`), ``capcut`` (module C3) and
``remotion`` (module C2). Each module is imported when its target is asked
for.

Files. Every read and write goes through the configuration's file methods
(``Config.write_bytes``, ``Config.open_read`` and the rest, which
:mod:`cutscene.safefs` carries out): a file is written to a fresh temporary
name and renamed onto its own, no link is followed at the file or on the way
to it, and a planned name that is already a symbolic link or a hard link is
refused before anything is written. The export deletes nothing. With
``overwrite`` it replaces the files it plans to write and nothing else.

Error codes: ``invalid_input`` (an unknown target or option, an edit that
does not validate, with the issues in ``details["issues"]``), ``exists``
(refused: a file the export would write is there and ``overwrite`` is
false; at most ``LINE_LIMIT`` names in ``details["paths"]``, the count of the
rest in ``paths_left_out`` and the full list in the file ``details["detail"]``
names), ``link_in_the_way`` (refused: a planned name is a symbolic link or a
hard link), ``readback_mismatch`` (contradiction: a written file is missing,
changed or replaced by a link, or the round trip disagrees), ``unavailable``
(a target whose extra or module is missing, or a pack loader that is
missing), the path refusals of ``cutscene.config`` and the target modules'
own codes.
"""

from __future__ import annotations

import importlib
import json
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from cutscene.connectors._plan import merge_lines, sha256_file
from cutscene.core.edl import Edl, load_edl
from cutscene.errors import (
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    PathRefused,
    Refused,
    Unavailable,
    install_hint,
    reinstall_hint,
)
from cutscene.safefs import short_path
from cutscene.schemas.export import EXPORT_TARGETS, ExportRequest, ExportResult
from cutscene.schemas.tools import ISSUE_LIMIT, LINE_LIMIT, ExportInput, ExportOutput
from cutscene.tools.registry import ToolContext, ToolResult, tool

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = ["available_targets", "export", "export_tool", "output_name"]

_INSTALL = {"otio": install_hint("otio")}
_FULL_INSTALL = f"install the complete cutscene package ({reinstall_hint()})"
_TOOL_NOTES = 3
_OPTION_NAMES_SHOWN = 8
"""Unknown option names an error names; the rest are counted."""
_OPTION_NAME_CHARS = 40
_NAME_CHARS = 80
"""A file name in an error is cut to this many characters."""
_NAMES_IN_MESSAGE = 4
_DETAIL_VERSION = 1
"""Raised when the layout of the ``export`` cache namespace's detail files changes."""


def output_name(edl: Edl, name: str | None = None) -> str:
    """The stem of the files an export writes: ``name``, else the edit's title, in lowercase letters, digits and underscores, at most 40 characters; ``edit`` when nothing is left."""
    import re

    raw = name if name is not None else (edl.title or "")
    stem = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")[:40].strip("_")
    return stem or "edit"


def _module_for(target: str) -> ModuleType:
    if target not in EXPORT_TARGETS:
        raise InvalidInput(
            f"target {target!r} is not an export target",
            fix=f"set target to one of: {', '.join(EXPORT_TARGETS)}",
        )
    name = EXPORT_TARGETS[target]
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise Unavailable(
            f"the {target} target is handled by {name}, which is not in this install: {exc}",
            feature=target,
            fix=_FULL_INSTALL,
        ) from None


def _reason(module: ModuleType) -> str:
    check = getattr(module, "unavailable_reason", None)
    return str(check()) if callable(check) else ""


def available_targets() -> dict[str, str]:
    """Each export target with an empty string when it works here, else why it does not."""
    out: dict[str, str] = {}
    for target in EXPORT_TARGETS:
        try:
            module = _module_for(target)
        except Unavailable as exc:
            out[target] = exc.message
            continue
        out[target] = _reason(module)
    return out


def _named(names: Sequence[str], shown: int, chars: int) -> str:
    """At most ``shown`` names, each cut to ``chars`` characters, then a count of the rest."""
    cut = [short_path(str(n), chars) for n in names[:shown]]
    rest = len(names) - len(cut)
    return ", ".join(cut) + (f" and {rest} more" if rest > 0 else "")


def _check_options(module: ModuleType, target: str, options: Mapping[str, Any]) -> None:
    known = getattr(module, "OPTIONS", None)
    if not isinstance(known, Mapping):
        return
    unknown = sorted(str(k) for k in options if k not in known)
    if unknown:
        allowed = ", ".join(sorted(known)) or "none"
        named = _named(unknown, _OPTION_NAMES_SHOWN, _OPTION_NAME_CHARS)
        raise InvalidInput(
            f"{len(unknown)} option(s) are not options of the {target} target: {named}",
            fix=f"remove {named}; the {target} target takes: {allowed}",
            details={"unknown_options": len(unknown)},
        )


def _pack_for(edl: Edl, config: Config) -> PackBundle | None:
    if edl.pack is None:
        return None
    try:
        loader = importlib.import_module("cutscene.packs.load")
    except ImportError as exc:
        raise Unavailable(
            f"the edit names pack {edl.pack}, and cutscene.packs.load, which loads packs, is not in this install: {exc}",
            feature="packs",
            fix=_FULL_INSTALL,
        ) from None
    pack_for = getattr(loader, "pack_for", None)
    if not callable(pack_for):
        raise Unavailable(
            f"the edit names pack {edl.pack}, and this install's cutscene.packs.load has no pack_for",
            feature="packs",
            fix=_FULL_INSTALL,
        )
    bundle: PackBundle | None = pack_for(edl, config)
    return bundle


def _validate(edl: Edl, config: Config, pack: PackBundle | None) -> None:
    from cutscene.core.validate import validate

    report = validate(edl, config=config, pack=pack)
    if report.ok:
        return
    first = report.errors[0]
    details: dict[str, Any] = {
        "issues": [i.to_json_dict() for i in report.errors[:ISSUE_LIMIT]],
    }
    left_out = len(report.errors) - len(details["issues"])
    if left_out > 0:
        details["issues_left_out"] = left_out
    try:
        from cutscene.core.validate import compact_output

        detail = compact_output(report, config).detail
    except (ImportError, CutsceneError, OSError, ValueError):
        detail = None
    if detail:
        details["detail"] = detail
    raise InvalidInput(
        f"the edit has {len(report.errors)} error(s) and is not exported; first: {first.path or '/'} {first.rule}: {first.message}",
        fix=first.fix,
        details=details,
    )


def _media(edl: Edl, config: Config, pack: PackBundle | None) -> dict[str, Any]:
    from cutscene.core.probe import media_for_edl

    return dict(media_for_edl(edl, config, pack))


def _real(display: str, config: Config) -> Path:
    path = Path(display)
    return path if path.is_absolute() else config.base_dir / path


def _file_state(path: Path, sha256: str, config: Config) -> str:
    """``ok``, ``missing`` or ``changed`` for one listed file, read through the read roots.

    A file that became a symbolic link counts as changed and is not followed;
    so does a file whose path now leads outside the roots.
    """
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "changed"
    if stat.S_ISLNK(st.st_mode):
        return "changed"
    try:
        digest = sha256_file(path, config)
    except NotFound:
        return "missing"
    except (PathRefused, OSError):
        return "changed"
    return "ok" if digest == sha256 else "changed"


def _readback(result: ExportResult, report: Path, config: Config) -> dict[str, Any]:
    missing: list[str] = []
    changed: list[str] = []
    for f in result.files:
        state = _file_state(_real(f.path, config), f.sha256, config)
        if state == "missing":
            missing.append(f.path)
        elif state == "changed":
            changed.append(f.path)
    verified: dict[str, Any] = {
        "files": len(result.files),
        "missing": len(missing),
        "changed": len(changed),
        "round_trip": result.round_trip.ok,
    }
    try:
        again = ExportResult.from_json(config.read_text(report))
        report_ok = again == result
    except (CutsceneError, OSError, ValueError):
        report_ok = False
    if missing or changed or not report_ok:
        what = []
        if missing:
            what.append(f"missing: {_named(missing, _NAMES_IN_MESSAGE, _NAME_CHARS)}")
        if changed:
            what.append(f"changed since written: {_named(changed, _NAMES_IN_MESSAGE, _NAME_CHARS)}")
        if not report_ok:
            what.append(f"{short_path(config.display_path(report))} does not read back as written")
        raise Contradiction(
            f"the export finished but its files do not read back: {'; '.join(what)}",
            result=result,
            verified=verified,
            fix="export again with overwrite true into a folder nothing else writes to",
        )
    if result.round_trip.ok is False:
        raise Contradiction(
            f"the {result.target} files were written but do not read back as the edit: {result.round_trip.detail}",
            result=result,
            verified=verified,
            fix="report this edit and the files; the export.json beside them lists what differs",
        )
    return verified


def export(
    edl: str | Mapping[str, Any] | Edl,
    target: str,
    out_dir: Path | str,
    *,
    config: Config,
    pack: PackBundle | None = None,
    overwrite: bool = False,
    options: Mapping[str, Any] | None = None,
    name: str | None = None,
) -> ExportResult:
    """Export an edit to ``target`` in ``out_dir`` and return what was written and how faithful it is.

    ``edl`` is a path inside the roots, an inline object or an ``Edl``.
    ``pack`` is loaded from the edit's ``pack`` key when not given. ``name``
    is the stem of the files written (default: from the edit's title).
    Raises ``InvalidInput`` for an unknown target or option and for an edit
    with validation errors, ``Refused`` (code ``exists``) when a file would
    be replaced without ``overwrite``, ``Unavailable`` when the target cannot
    run here, and ``Contradiction`` (with the ``ExportResult`` as ``result``)
    when a written file is missing, changed or does not read back.
    """
    module = _module_for(target)
    reason = _reason(module)
    if reason:
        raise Unavailable(reason, feature=target, fix=_INSTALL.get(target, _FULL_INSTALL))
    opts = dict(options or {})
    _check_options(module, target, opts)
    doc = load_edl(edl, config)
    if pack is None:
        pack = _pack_for(doc, config)
    _validate(doc, config, pack)
    media = _media(doc, config, pack)
    out = config.resolve_write(out_dir)
    try:
        out_st: os.stat_result | None = os.lstat(out)
    except FileNotFoundError:
        out_st = None
    if out_st is not None and not stat.S_ISDIR(out_st.st_mode):
        raise InvalidInput(
            f"out_dir {short_path(config.display_path(out))} is a file, not a folder",
            fix="set out_dir to a folder inside the output root",
        )
    request = ExportRequest(
        edl=doc,
        target=target,
        out_dir=out,
        config=config,
        media=media,
        name=output_name(doc, name),
        pack=pack,
        overwrite=overwrite,
        options=opts,
    )
    planned = list(module.planned_files(request))
    report = out / "export.json"
    for path in [*planned, report]:
        # A link planted where a file will go must not carry the write outside the output root.
        config.resolve_write(path)
    _refuse_links([*planned, report], out, config)
    existing = [p for p in planned if os.path.lexists(p)]
    if existing and not overwrite:
        raise _exists(existing, out, target, config)
    config.make_dirs(out)
    result: ExportResult = module.export(request)
    # A second export into the same out_dir replaces export.json; a link there is refused.
    config.write_text(report, result.to_json(), overwrite=True)
    _readback(result, report, config)
    return result


def _shown_in(path: Path, folder: Path) -> str:
    """``path`` relative to ``folder`` when inside it, cut to ``_NAME_CHARS`` characters."""
    try:
        text = path.relative_to(folder).as_posix()
    except ValueError:
        text = str(path)
    return short_path(text, _NAME_CHARS)


def _refuse_links(paths: Sequence[Path], out: Path, config: Config) -> None:
    """Refuse, before anything is written, a planned name that is a symbolic link or a hard link.

    The writes refuse these too (``cutscene.safefs``); checking first keeps
    an export from stopping halfway with some of its files replaced.
    """
    for path in paths:
        try:
            st = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            continue
        linked = stat.S_ISLNK(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink > 1)
        if linked:
            shown = _shown_in(path, out)
            kind = "a symbolic link" if stat.S_ISLNK(st.st_mode) else "a hard link to another file"
            raise PathRefused(
                f"{shown} in {short_path(config.display_path(out))} is {kind}; cutscene does not write through links",
                code="link_in_the_way",
                fix="delete it, then export again, or choose another out_dir",
                details={"path": shown},
            )


def _exists(existing: Sequence[Path], out: Path, target: str, config: Config) -> Refused:
    """The ``exists`` refusal: a few names in the message, at most ``LINE_LIMIT`` in details, all of them in a detail file."""
    names = [_shown_in(p, out) for p in existing]
    details: dict[str, Any] = {
        "out_dir": short_path(config.display_path(out)),
        "paths": names[:LINE_LIMIT],
    }
    if len(names) > LINE_LIMIT:
        details["paths_left_out"] = len(names) - LINE_LIMIT
        detail = _exists_detail(existing, out, target, config)
        if detail is not None:
            details["detail"] = detail
    return Refused(
        f"{len(existing)} file(s) the {target} export would write are already there: "
        + _named(names, _NAMES_IN_MESSAGE, _NAME_CHARS),
        code="exists",
        fix="set overwrite to true to replace them, or choose another out_dir",
        details=details,
    )


def _exists_detail(existing: Sequence[Path], out: Path, target: str, config: Config) -> str | None:
    """Write every file in the way to ``<cache>/export/<key>.exists.json`` and return its display path.

    The refusal still stands when the detail file cannot be written; it then
    names no detail file.
    """
    from cutscene.config import cache_key

    text = json.dumps(
        {
            "target": target,
            "out_dir": config.display_path(out),
            "existing": [config.display_path(p) for p in existing],
        },
        indent=1,
        ensure_ascii=False,
    )
    try:
        path = config.cache_path(
            "export", cache_key("exists", text, _DETAIL_VERSION), ".exists.json"
        )
        config.write_text(path, text + "\n")
    except (CutsceneError, OSError, ValueError):
        return None
    return config.display_path(path)


def _relative(path: Path, folder: Path, shown: str) -> str:
    try:
        return str(path.relative_to(folder))
    except ValueError:
        return shown


# Roles an agent opens first; they stay listed by name when their folder is folded.
_GUIDE_ROLES = ("readme", "timeline", "project", "captions")
# A subfolder holding at least this many files is printed as one line.
_FOLD_AT = 4
_FOLD_KEEP = 1


def _fold_files(entries: list[tuple[str, str]]) -> tuple[list[str], bool]:
    """Print a subfolder of many files as one line, keeping its guide files by name.

    ``entries`` are ``(path relative to out_dir, role)`` in the connector's
    order. A subfolder with ``_FOLD_AT`` or more files becomes its first
    ``_FOLD_KEEP`` files whose role is in ``_GUIDE_ROLES``, named inside one
    line ``"<folder>/ (N files: a, b, +K more)"``; ``export.json`` lists every
    file. Every path repeats the folder name, so a project of eight files costs
    about 100 tokens unfolded and about 25 folded.
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    for path, role in entries:
        head, sep, _ = path.replace("\\", "/").partition("/")
        if sep and not Path(path).is_absolute():
            groups.setdefault(head, []).append((path, role))
    big = {head for head, members in groups.items() if len(members) >= _FOLD_AT}
    if not big:
        return [path for path, _ in entries], False
    out: list[str] = []
    done: set[str] = set()
    for path, _role in entries:
        head = path.replace("\\", "/").partition("/")[0]
        if head not in big:
            out.append(path)
            continue
        if head in done:
            continue
        done.add(head)
        members = groups[head]
        keep = [p.replace("\\", "/").partition("/")[2] for p, r in members if r in _GUIDE_ROLES]
        keep = keep[:_FOLD_KEEP]
        rest = len(members) - len(keep)
        names = ", ".join(keep + ([f"+{rest} more"] if rest else []))
        out.append(f"{head}/ ({len(members)} files: {names})")
    return out, True


def _output(result: ExportResult, report: Path, config: Config) -> ExportOutput:
    fidelity = result.fidelity
    notes: list[str] = []
    folder = report.parent
    files, _folded = _fold_files(
        [(_relative(_real(f.path, config), folder, f.path), f.role) for f in result.files]
    )
    if len(files) > LINE_LIMIT:
        notes.append(f"{len(files) - LINE_LIMIT} more file(s) are listed in export.json")
    approximated = merge_lines(fidelity.approximated)
    dropped = merge_lines(fidelity.dropped)
    for label, lines in (("approximated", approximated), ("dropped", dropped)):
        if len(lines) > LINE_LIMIT:
            notes.append(f"{len(lines) - LINE_LIMIT} more {label} line(s) are in export.json")
    room = max(_TOOL_NOTES - len(notes), 0)
    notes.extend(result.notes[:room])
    if len(result.notes) > room:
        notes.append(f"{len(result.notes) - room} more note(s) are in export.json")
    return ExportOutput(
        target=result.target,
        files=files[:LINE_LIMIT],
        kept=len(fidelity.kept),
        approximated=approximated[:LINE_LIMIT],
        dropped=dropped[:LINE_LIMIT],
        round_trip=result.round_trip.ok,
        round_trip_detail=result.round_trip.detail,
        report=config.display_path(report),
        notes=notes,
    )


@tool(name="export")
def export_tool(args: ExportInput, ctx: ToolContext) -> ToolResult[ExportOutput]:
    """Export an edit list and return the files, the fidelity lines and the readback.

    ``files`` are relative to the folder that holds ``report`` (the ``out_dir``),
    so the result stays small when the output root lies outside the project
    folder. Fidelity lines that share an explanation are merged into one line;
    ``export.json`` holds every line in full.
    """
    ctx.check_cancelled()
    ctx.report(0, 2, f"exporting to {args.target}")
    try:
        result = export(
            args.edl,
            args.target,
            args.out_dir,
            config=ctx.config,
            overwrite=args.overwrite,
            options=args.options,
        )
    except Contradiction as exc:
        if isinstance(exc.result, ExportResult):
            report = ctx.config.resolve_write(args.out_dir) / "export.json"
            exc.result = _output(exc.result, report, ctx.config)
        raise
    report = ctx.config.resolve_write(args.out_dir) / "export.json"
    ctx.report(2, 2, "read back")
    verified = {"files": len(result.files)}
    return ToolResult(result=_output(result, report, ctx.config), verified=verified)

"""Exports from edl/1 to other formats: the dispatcher and the ``export`` tool.

Module C1 (CONTRACTS.md section 7). :func:`export` is the only entry point.
It loads the edit, validates it (M4), probes its sources once (M1), checks
the output folder against the output root, asks the target module which
files it would write and refuses to replace any without ``overwrite``, calls
the target module, writes ``export.json`` (``export/1``) and reads back every
file it lists: each must exist with the sha256 recorded for it, and the
target's own round trip must hold.

Targets and their modules (``cutscene.schemas.export.EXPORT_TARGETS``):
``srt`` and ``vtt`` (:mod:`cutscene.connectors.srt`), ``otio``
(:mod:`cutscene.connectors.otio`, needs ``pip install 'cutscene[otio]'``),
``fcpxml`` (:mod:`cutscene.connectors.fcpxml`), ``capcut`` (module C3) and
``remotion`` (module C2). Each module is imported when its target is asked
for.

Error codes: ``invalid_input`` (an unknown target or option, an edit that
does not validate, with the issues in ``details["issues"]``), ``exists``
(refused: a file the export would write is there and ``overwrite`` is
false), ``readback_mismatch`` (contradiction: a written file is missing or
changed, or the round trip disagrees), ``unavailable`` (a target whose extra
or module is missing, or a pack loader that is missing), the path refusals
of ``cutscene.config`` and the target modules' own codes.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from cutscene.connectors._plan import merge_lines, sha256_file
from cutscene.core.edl import Edl, load_edl
from cutscene.errors import Contradiction, InvalidInput, Refused, Unavailable
from cutscene.schemas.export import EXPORT_TARGETS, ExportRequest, ExportResult
from cutscene.schemas.tools import ISSUE_LIMIT, LINE_LIMIT, ExportInput, ExportOutput
from cutscene.tools.registry import ToolContext, ToolResult, tool

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = ["available_targets", "export", "export_tool", "output_name"]

_INSTALL = {"otio": "pip install 'cutscene[otio]'"}
_FULL_INSTALL = "install the complete cutscene package (pip install --upgrade cutscene)"
_TOOL_NOTES = 3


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


def _check_options(module: ModuleType, target: str, options: Mapping[str, Any]) -> None:
    known = getattr(module, "OPTIONS", None)
    if not isinstance(known, Mapping):
        return
    unknown = sorted(k for k in options if k not in known)
    if unknown:
        allowed = ", ".join(sorted(known)) or "none"
        raise InvalidInput(
            f"options {', '.join(unknown)} are not options of the {target} target",
            fix=f"remove {', '.join(unknown)}; the {target} target takes: {allowed}",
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
    raise InvalidInput(
        f"the edit has {len(report.errors)} error(s) and is not exported; first: {first.path or '/'} {first.rule}: {first.message}",
        fix=first.fix,
        details={"issues": [i.to_json_dict() for i in report.errors[:ISSUE_LIMIT]]},
    )


def _media(edl: Edl, config: Config, pack: PackBundle | None) -> dict[str, Any]:
    from cutscene.core.probe import media_for_edl

    return dict(media_for_edl(edl, config, pack))


def _real(display: str, config: Config) -> Path:
    path = Path(display)
    return path if path.is_absolute() else config.base_dir / path


def _readback(result: ExportResult, report: Path, config: Config) -> dict[str, Any]:
    missing: list[str] = []
    changed: list[str] = []
    for f in result.files:
        path = _real(f.path, config)
        if not path.is_file():
            missing.append(f.path)
        elif sha256_file(path) != f.sha256:
            changed.append(f.path)
    verified: dict[str, Any] = {
        "files": len(result.files),
        "missing": len(missing),
        "changed": len(changed),
        "round_trip": result.round_trip.ok,
    }
    try:
        again = ExportResult.from_json(report.read_text(encoding="utf-8"))
        report_ok = again == result
    except (OSError, ValueError):
        report_ok = False
    if missing or changed or not report_ok:
        what = []
        if missing:
            what.append(f"missing: {', '.join(missing[:4])}")
        if changed:
            what.append(f"changed since written: {', '.join(changed[:4])}")
        if not report_ok:
            what.append(f"{config.display_path(report)} does not read back as written")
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
    if out.exists() and not out.is_dir():
        raise InvalidInput(
            f"out_dir {config.display_path(out)} is a file, not a folder",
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
    existing = [p for p in planned if p.exists() or p.is_symlink()]
    if existing and not overwrite:
        shown = ", ".join(config.display_path(p) for p in existing[:4])
        raise Refused(
            f"{len(existing)} file(s) the {target} export would write are already there: {shown}",
            code="exists",
            fix="set overwrite to true to replace them, or choose another out_dir",
            details={"paths": [config.display_path(p) for p in existing]},
        )
    out.mkdir(parents=True, exist_ok=True)
    result: ExportResult = module.export(request)
    report.write_bytes(result.to_json().encode("utf-8"))
    _readback(result, report, config)
    return result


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

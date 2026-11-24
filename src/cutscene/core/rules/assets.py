"""Rules on file references: inside the roots, present on disk, declared and licensed in the pack.

Rules: ``asset_inside_roots``, ``asset_exists``, ``pack_declared``,
``pack_asset_licensed``. Every reference the edit makes (``Edl.asset_paths``)
is resolved here, the way the renderer resolves it
(``cutscene.schemas.pack.resolve_asset`` for files, ``PackBundle.resolve``
for ``pack:`` files), and the real path of each one that resolves is kept in
``RuleContext.resolved`` for the later stages. A text style written
``pack:captions/<name>`` names the file ``captions/<name>.json`` in the pack.
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path, PurePosixPath

from cutscene.core.rules.base import RuleContext
from cutscene.errors import CutsceneError, NotFound, PathRefused

__all__ = ["run", "source_id_of"]


def source_id_of(path: str) -> str | None:
    """The source id of a pointer such as ``/sources/talk/path``."""
    parts = path.split("/")
    if len(parts) >= 3 and parts[1] == "sources":
        return parts[2].replace("~1", "/").replace("~0", "~")
    return None


def _field(path: str) -> str:
    return path.rsplit("/", 1)[-1] or "path"


def _close_file(folder: Path, name: str) -> str | None:
    try:
        names = sorted(
            entry.name for entry in os.scandir(folder) if entry.is_file() or entry.is_symlink()
        )
    except OSError:
        return None
    match = difflib.get_close_matches(name, names, n=1, cutoff=0.6)
    return match[0] if match else None


def _missing(ctx: RuleContext, path: str, ref: str, folder: Path | None, where: str) -> None:
    field = _field(path)
    rel = PurePosixPath(ref[len("pack:") :] if ref.startswith("pack:") else ref)
    suggestion = _close_file(folder, rel.name) if folder is not None else None
    if suggestion is not None:
        shown = str(rel.parent / suggestion) if str(rel.parent) != "." else suggestion
        if ref.startswith("pack:"):
            shown = "pack:" + shown
        if field == "style" and shown.endswith(".json"):
            shown = shown[: -len(".json")]
        fix = f'set {field} to "{shown}"'
    else:
        fix = f"put the file at {ref}, or set {field} to a file that exists"
    ctx.error(path, "asset_exists", f"{ref} does not exist{where}", fix)


def _style_file(path: str, ref: str) -> str:
    if path.endswith("/style") and not ref.lower().endswith(".json"):
        return ref + ".json"
    return ref


def _check_pack_ref(ctx: RuleContext, path: str, ref: str) -> None:
    edl = ctx.edl
    if edl.pack is None:
        ctx.error(
            path,
            "pack_declared",
            f"{ref} is a pack file and the edit names no pack",
            'add "pack": "<pack name>" at the top of the edit, for example "pack": "example-studio"',
        )
        if (sid := source_id_of(path)) is not None:
            ctx.bad_sources.add(sid)
        return
    bundle = ctx.pack
    if bundle is None:
        if (sid := source_id_of(path)) is not None:
            ctx.bad_sources.add(sid)
        return
    file_ref = _style_file(path, ref)
    rel = file_ref[len("pack:") :]
    try:
        real = bundle.resolve(file_ref)
    except PathRefused as exc:
        ctx.error(
            path,
            "asset_inside_roots",
            exc.message,
            f"use a file inside the folder of pack {bundle.pack.name}",
        )
        if (sid := source_id_of(path)) is not None:
            ctx.bad_sources.add(sid)
        return
    except NotFound:
        root = bundle.root.resolve()
        folder = (root / rel).parent
        _missing(
            ctx, path, file_ref, folder if folder.is_dir() else None, f" in pack {bundle.pack.name}"
        )
        if (sid := source_id_of(path)) is not None:
            ctx.bad_sources.add(sid)
        return
    ctx.resolved[path] = real
    try:
        rel_posix = real.relative_to(bundle.root.resolve()).as_posix()
    except ValueError:
        rel_posix = rel
    if bundle.asset(rel_posix) is None:
        ctx.error(
            path,
            "pack_asset_licensed",
            f"{rel_posix} is not listed in the assets.json of pack {bundle.pack.name}",
            f"list {rel_posix} in assets.json with its sha256, role, license and source, or use a listed file",
        )


def _check_file_ref(ctx: RuleContext, path: str, ref: str) -> None:
    config = ctx.config
    try:
        real = config.resolve_read(ref, kind="file")
    except PathRefused as exc:
        if exc.code == "link_in_the_way":
            # A hard-linked file inside a root: its other name may lie outside every
            # root, so it is refused, and the message says so instead of "outside".
            ctx.error(
                path,
                "asset_inside_roots",
                exc.message,
                exc.fix or "copy the file into the footage folder instead of linking it",
            )
        else:
            roots = ", ".join(config.display_path(r) for r in config.footage_roots[:3]) or "none"
            ctx.error(
                path,
                "asset_inside_roots",
                f"{ref} resolves outside the allowed roots (footage roots: {roots})",
                exc.fix or "use a file inside a footage root, or add its folder with --root",
            )
    except NotFound:
        folder = (
            Path(os.path.expanduser(ref))
            if os.path.isabs(os.path.expanduser(ref))
            else config.base_dir / ref
        ).parent
        usable = folder.is_dir() and config.can_read(folder)
        _missing(ctx, path, ref, folder if usable else None, "")
    except CutsceneError as exc:
        ctx.error(
            path,
            "asset_exists",
            f"{ref} cannot be read: {exc.message}",
            exc.fix or "use a file that exists",
        )
    else:
        ctx.resolved[path] = real
        return
    if (sid := source_id_of(path)) is not None:
        ctx.bad_sources.add(sid)


def run(ctx: RuleContext) -> None:
    """Resolve every file reference and report the ones that do not resolve."""
    for path, ref in ctx.edl.asset_paths():
        if ref.startswith("pack:"):
            _check_pack_ref(ctx, path, ref)
        else:
            _check_file_ref(ctx, path, ref)

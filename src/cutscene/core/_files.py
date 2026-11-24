"""File access for the core modules: every read, write and delete goes through the roots.

Each function takes the run's :class:`cutscene.config.Config` and calls its
file methods, which resolve the path against the roots and then reach it
through :mod:`cutscene.safefs` without following a link. A few public helpers
(``load_receipt``, ``read_provenance`` and the like) are also called by other
modules without a configuration; for them ``config=None`` still writes through
an unguessable temporary file renamed onto the target, refuses a target that
is a symbolic or hard link, and never follows a link at the file being read.
With no configuration there are no roots to test against, so the folder is
taken as the caller gave it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import stat
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from PIL import Image

from cutscene import safefs
from cutscene.errors import CutsceneError
from cutscene.safefs import WriteLog

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "WriteLog",
    "extend_manifest",
    "image_bytes",
    "make_dirs",
    "open_image",
    "open_read",
    "open_write",
    "read_bytes",
    "read_text",
    "readable",
    "sha256_of",
    "staged_arg",
    "staged_output",
    "write_bytes",
    "write_text",
]


def _plain_target(path: Path) -> Path:
    """Where ``path`` lands without a configuration: its folder's real path, its own name kept."""
    path = Path(os.path.abspath(os.fspath(path)))
    return safefs.canonical(Path(os.path.realpath(path.parent))) / path.name


def _plain_source(path: Path) -> Path:
    """The file ``path`` names without a configuration; the last name itself is never followed."""
    return _plain_target(path)


@contextlib.contextmanager
def open_write(
    path: Path,
    *,
    config: Config | None,
    log: WriteLog | None = None,
    overwrite: bool = True,
) -> Iterator[BinaryIO]:
    """A binary file whose bytes land at ``path`` only when the block finishes."""
    if config is not None:
        with config.open_write(path, overwrite=overwrite, log=log) as handle:
            yield handle
        return
    target = _plain_target(path)
    with safefs.open_write(target, overwrite=overwrite, log=log) as handle:
        yield handle


def write_bytes(
    path: Path,
    data: bytes,
    *,
    config: Config | None,
    log: WriteLog | None = None,
    overwrite: bool = True,
) -> Path:
    """Write ``data`` to ``path`` by temporary file and rename. Returns the path written."""
    if config is not None:
        return config.write_bytes(path, data, overwrite=overwrite, log=log)
    target = _plain_target(path)
    with safefs.open_write(target, overwrite=overwrite, log=log) as handle:
        handle.write(data)
    return target


def write_text(
    path: Path,
    text: str,
    *,
    config: Config | None,
    log: WriteLog | None = None,
    overwrite: bool = True,
) -> Path:
    """:func:`write_bytes` for UTF-8 text."""
    return write_bytes(path, text.encode("utf-8"), config=config, log=log, overwrite=overwrite)


@contextlib.contextmanager
def staged_output(
    path: Path,
    *,
    config: Config | None,
    log: WriteLog | None = None,
    overwrite: bool = True,
) -> Iterator[Path]:
    """A fresh temporary path with ``path``'s suffix for ffmpeg or Chrome to write; moved onto ``path`` at the end.

    The temporary file's folder is checked again right before the block
    starts, so a folder swapped for a link since the path was resolved is
    refused before the program opens anything.
    """
    if config is not None:
        with config.staged_output(path, overwrite=overwrite, log=log) as temp:
            config.recheck(temp.parent, write=True)
            yield temp
        return
    target = _plain_target(path)
    with safefs.staged_output(target, overwrite=overwrite, log=log) as temp:
        yield temp


@contextlib.contextmanager
def staged_arg(
    path: Path,
    *,
    config: Config | None,
    log: WriteLog | None = None,
    overwrite: bool = True,
    finish: Callable[[BinaryIO, BinaryIO], None] | None = None,
) -> Iterator[safefs.FileArg]:
    """A fresh file for ffmpeg to write by descriptor (``/dev/fd/N``); it lands at ``path`` at the end.

    The program writes through the descriptor, so no link or moved folder
    can carry the bytes elsewhere (``Config.staged_arg``).
    """
    if config is not None:
        with config.staged_arg(path, overwrite=overwrite, log=log, finish=finish) as arg:
            yield arg
        return
    target = _plain_target(path)
    with safefs.staged_arg(target, overwrite=overwrite, log=log, finish=finish) as arg:
        yield arg


def make_dirs(path: Path, *, config: Config | None, log: WriteLog | None = None) -> Path:
    """Create a folder and its missing parents without following a link on the way."""
    if config is not None:
        return config.make_dirs(path, log=log)
    target = _plain_target(path)
    safefs.make_dirs(target, log=log)
    return target


def open_read(path: Path, *, config: Config | None, builtin_packs: bool = False) -> BinaryIO:
    """Open a regular file inside the read roots; no link is followed after the check."""
    if config is not None:
        return config.open_read(path, builtin_packs=builtin_packs)
    return safefs.open_read(_plain_source(path))


def read_bytes(
    path: Path,
    *,
    config: Config | None,
    limit: int | None = None,
    builtin_packs: bool = False,
) -> bytes:
    """The bytes of a file inside the read roots (at most ``limit`` when given)."""
    with open_read(path, config=config, builtin_packs=builtin_packs) as handle:
        return handle.read() if limit is None else handle.read(limit)


def read_text(path: Path, *, config: Config | None, builtin_packs: bool = False) -> str:
    """The UTF-8 text of a file inside the read roots."""
    return read_bytes(path, config=config, builtin_packs=builtin_packs).decode("utf-8")


def readable(path: Path, config: Config | None) -> Path | None:
    """The real path of a regular file a tool may read, or None when it is refused or missing.

    For files found by listing a folder or matching a pattern: a link that
    leads out of the roots, or anything that is not a file, is skipped
    rather than read.
    """
    if config is None:
        try:
            st = os.lstat(path)
        except OSError:
            return None
        return Path(path) if stat.S_ISREG(st.st_mode) else None
    try:
        return config.resolve_read(path, kind="file")
    except CutsceneError:
        return None


def sha256_of(path: Path, *, config: Config | None, builtin_packs: bool = False) -> str:
    """sha256 of a file, streamed in 1 MB blocks through :func:`open_read`."""
    h = hashlib.sha256()
    with open_read(path, config=config, builtin_packs=builtin_packs) as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_image(path: Path, *, config: Config | None, builtin_packs: bool = False) -> Image.Image:
    """An image read fully into memory from a file inside the read roots.

    The file is opened through :func:`open_read`, so Pillow never opens it by
    name, and the returned image no longer holds the file.
    """
    with open_read(path, config=config, builtin_packs=builtin_packs) as handle:
        data = handle.read()
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def image_bytes(image: Image.Image, format: str = "PNG", **options: Any) -> bytes:
    """An image encoded in memory, ready for :func:`write_bytes`."""
    buffer = io.BytesIO()
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def extend_manifest(config: Config, folder: Path, log: WriteLog) -> Path | None:
    """Write ``folder``'s manifest with this run's files plus the earlier entries that still hold.

    A run that adds a file beside an earlier run's outputs (``plan.json`` from
    a plan-only render, ``checks.json`` from ``run_checks``) must not drop the
    earlier entries, or the next render could no longer clear them. Only a
    manifest this cache signed for this folder is read (``Config.read_manifest``).
    An earlier entry is carried forward only when its file is still a regular
    file with one link and the same inode, size and modification time (or,
    for a link, the same inode and target text). Returns the manifest's path,
    or None when there is nothing to list or the folder is refused.
    """
    try:
        real = config.resolve_write(folder)
    except CutsceneError:
        return None
    try:
        entries: list[Any] = config.read_manifest(real) or []
    except CutsceneError:
        entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel or rel.startswith("/") or "\x00" in rel:
            continue
        parts = rel.split("/")
        if any(p in ("", ".", "..") for p in parts):
            continue
        path = real.joinpath(*parts)
        if log.created(path):
            continue
        try:
            config.recheck(path.parent, write=True)
            st = os.lstat(path)
        except (CutsceneError, OSError):
            continue
        link = entry.get("link")
        if isinstance(link, str):
            try:
                same = (
                    stat.S_ISLNK(st.st_mode)
                    and st.st_ino == entry.get("ino")
                    and (os.readlink(path) == link)
                )
            except OSError:
                same = False
            if same:
                log.record(path, st, link=link)
            continue
        if (
            stat.S_ISREG(st.st_mode)
            and st.st_nlink == 1
            and st.st_ino == entry.get("ino")
            and st.st_size == entry.get("size")
            and st.st_mtime_ns == entry.get("mtime_ns")
        ):
            log.record(path, st)
    if not log.paths(under=real):
        return None
    try:
        return config.write_manifest(real, log)
    except CutsceneError:
        return None

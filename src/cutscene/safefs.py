"""File operations that cannot be redirected out of a root.

:class:`cutscene.config.Config` decides which folders a tool may read and write.
This module carries out the reads, writes, folder creation and deletion so that
nothing between that decision and the system call can move them elsewhere:

- Every operation walks to its folder one name at a time from ``/``, opening
  each folder with ``O_NOFOLLOW`` relative to the one before (``dir_fd``). A
  symbolic link planted anywhere on the path after the check fails the walk
  with ``ELOOP``, and the operation is refused. The path the check approved is
  the only path the operation can reach.
- A file is written to a fresh temporary name created with ``O_CREAT | O_EXCL |
  O_NOFOLLOW`` in the target folder, then renamed onto its name. A rename
  replaces the directory entry and never writes through it, so a symbolic link
  or a hard link at the target name cannot carry the bytes to another file.
  An existing target that is a link of either kind is refused outright.
- After a write, the folder's descriptor is asked where it now is (``F_GETPATH``
  on macOS, ``/proc/self/fd`` on Linux). If the folder was moved out of the
  root while the write ran, the new file is removed and the write is refused.
- A run removes only what it created. :class:`WriteLog` records the device,
  inode, size and modification time of each file and folder a run creates, and
  :func:`remove_file` and :func:`remove_tree` refuse anything not in it. A
  manifest file (:data:`MANIFEST_NAME`) carries that record to the next run, so
  a draft folder can be cleared of the previous draft's files and nothing else.

The functions take canonical real paths that ``Config`` has already tested
against its roots. Tools call the ``Config`` methods (``write_bytes``,
``open_write``, ``staged_output``, ``make_dirs``, ``read_bytes``,
``open_read``, ``remove``, ``clear_written``) rather than these directly.

Error codes: ``path_outside_roots`` (a folder on the way was replaced by a link,
or moved out of the root), ``link_in_the_way`` (the target name is a symbolic
link or a hard link), ``exists`` (the target exists and ``overwrite`` is off),
``not_created_here`` (a removal of something this run did not create) and
``io_error``.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import json
import os
import secrets
import stat
import sys
import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from cutscene.errors import NotFound, PathRefused, Refused, ToolError

__all__ = [
    "MANIFEST_NAME",
    "MANIFEST_SCHEMA",
    "ClearResult",
    "FileArg",
    "PrivateDir",
    "WriteLog",
    "canonical",
    "clear_written",
    "fd_path",
    "fd_paths",
    "hard_link_refusal",
    "inside",
    "make_dirs",
    "make_fresh_dir",
    "make_link",
    "open_append",
    "open_arg",
    "open_folder",
    "open_read",
    "open_write",
    "path_key",
    "read_manifest",
    "remove_file",
    "remove_tree",
    "same_location",
    "short_path",
    "staged_arg",
    "staged_output",
    "write_manifest",
]

MANIFEST_NAME = ".cutscene-written.json"
"""File in an output folder that lists what the last run in it wrote."""

MANIFEST_SCHEMA = "cutscene.written/1"

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_NEW_FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
_PROBE_FLAGS = getattr(os, "O_EVTONLY", os.O_RDONLY) | os.O_NOFOLLOW | os.O_NONBLOCK
_DARWIN = sys.platform == "darwin"
_PC_CASE_SENSITIVE = 11  # darwin <sys/unistd.h>; Python has no name for it
_MAX_NAME = 80


# ---------------------------------------------------------------- display


def short_path(text: str | os.PathLike[str], limit: int = 160) -> str:
    """A path shortened in the middle to at most ``limit`` characters, for messages."""
    value = os.fspath(text)
    if len(value) <= limit:
        return value
    keep = max(limit - 3, 2)
    head = keep // 3
    return value[:head] + "..." + value[len(value) - (keep - head) :]


# ---------------------------------------------------------------- canonical paths


def fd_path(fd: int) -> str | None:
    """Where an open descriptor's file or folder is now, or None when the platform cannot say."""
    if _DARWIN:
        import fcntl

        try:
            raw = fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), b"\0" * 1024)
        except OSError:
            return None
        return raw.split(b"\0", 1)[0].decode("utf-8", "surrogateescape") or None
    if sys.platform.startswith("linux"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return None
        return None if target.endswith(" (deleted)") else target
    else:
        # mypy on Linux treats code after the platform check as unreachable,
        # so the fallback sits in an else branch.
        return None


def _probe_path(path: Path) -> str | None:
    try:
        fd = os.open(path, _PROBE_FLAGS)
    except OSError:
        return None
    try:
        return fd_path(fd)
    finally:
        os.close(fd)


_case_cache: dict[int, bool] = {}


def _case_insensitive(folder: Path) -> bool:
    """True when ``folder`` sits on a volume that ignores case (APFS and HFS+ default)."""
    if not _DARWIN:
        return False
    try:
        dev = folder.stat().st_dev
    except OSError:
        return False
    found = _case_cache.get(dev)
    if found is None:
        try:
            found = os.pathconf(folder, _PC_CASE_SENSITIVE) == 0
        except (OSError, ValueError):
            found = False
        _case_cache[dev] = found
    return found


def path_key(path: Path, *, fold_case: bool) -> str:
    """The string two paths are compared by: NFD on macOS (its file systems ignore the form), case-folded on a volume that ignores case."""
    text = path.as_posix()
    if _DARWIN:
        text = unicodedata.normalize("NFD", text)
    return text.casefold() if fold_case else text


def _folds_case(path: Path) -> bool:
    anchor = _deepest_existing(path)
    return _case_insensitive(anchor if anchor.is_dir() else anchor.parent)


def same_location(a: Path, b: Path) -> bool:
    """True when two canonical paths name the same place, allowing for case and Unicode form where the volume ignores them."""
    if a == b:
        return True
    if not _DARWIN:
        return False
    fold = _folds_case(a)
    return path_key(a, fold_case=fold) == path_key(b, fold_case=fold)


def inside(path: Path, folder: Path) -> bool:
    """True when canonical ``path`` is ``folder`` or inside it, allowing for case and Unicode form where the volume ignores them."""
    if path == folder or folder in path.parents:
        return True
    if not _DARWIN:
        return False
    fold = _folds_case(folder)
    path_text = path_key(path, fold_case=fold)
    folder_text = path_key(folder, fold_case=fold).rstrip("/")
    return path_text == folder_text or path_text.startswith(folder_text + "/")


def _deepest_existing(path: Path) -> Path:
    current = path
    while not os.path.lexists(current):
        if current.parent == current:
            return current
        current = current.parent
    return current


def canonical(real: Path) -> Path:
    """``real`` (already free of symbolic links) with the spelling the file system stores.

    On macOS a path can name an existing file in another case or Unicode form.
    The deepest existing folder is asked for its stored path; an existing file
    keeps the name it was given unless the system reports the same name in
    another spelling in the same folder (a hard link elsewhere is never taken).
    Components that do not exist yet are kept as written. On other systems the
    path is returned unchanged.
    """
    if not _DARWIN:
        return real
    existing = _deepest_existing(real)
    if existing == Path(existing.anchor):
        return real
    tail = real.relative_to(existing).parts if existing != real else ()
    if existing.is_dir() and not existing.is_symlink():
        stored = _probe_path(existing)
        base = Path(stored) if stored else existing
        return base.joinpath(*tail)
    folder = existing.parent
    stored_folder = _probe_path(folder)
    base = Path(stored_folder) if stored_folder else folder
    name = existing.name
    if existing.is_file() and not existing.is_symlink():
        stored_file = _probe_path(existing)
        if stored_file:
            candidate = Path(stored_file)
            if path_key(candidate.parent, fold_case=True) == path_key(
                base, fold_case=True
            ) and path_key(Path(candidate.name), fold_case=True) == path_key(
                Path(name), fold_case=True
            ):
                name = candidate.name
    return (base / name).joinpath(*tail)


# ---------------------------------------------------------------- the walk


def _refuse_link(display: str, what: str) -> PathRefused:
    return PathRefused(
        f"{short_path(display)}: {what} is a symbolic link or changed after the path was checked",
        fix="remove the link, or pass the real folder inside the roots",
        details={"path": short_path(display)},
    )


def _open_dir(path: Path, *, create: bool, log: WriteLog | None = None) -> int:
    """Open folder ``path`` by walking from ``/`` with ``O_NOFOLLOW`` at every step.

    Missing folders are created when ``create`` is true (and recorded in
    ``log``). Returns a descriptor the caller closes.
    """
    if not path.is_absolute() or any(part in (".", "..") for part in path.parts):
        raise ValueError(f"_open_dir needs an absolute path without . or .., not {path}")
    fd = os.open(path.anchor or "/", _DIR_FLAGS)
    walked = Path(path.anchor or "/")
    try:
        for part in path.parts[1:]:
            walked = walked / part
            try:
                nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise NotFound(
                        f"{short_path(str(walked))} does not exist",
                        details={"path": short_path(str(walked))},
                    ) from None
                try:
                    os.mkdir(part, 0o777, dir_fd=fd)
                except FileExistsError:
                    pass
                else:
                    if log is not None:
                        log.record(walked, os.stat(part, dir_fd=fd, follow_symlinks=False))
                try:
                    nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
                except OSError as exc:
                    raise _walk_error(exc, walked, fd, part) from None
            except OSError as exc:
                raise _walk_error(exc, walked, fd, part) from None
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def _walk_error(exc: OSError, walked: Path, parent_fd: int, part: str) -> Exception:
    if exc.errno in (errno.ELOOP, errno.EMLINK):
        return _refuse_link(str(walked), "a folder on the way")
    if exc.errno == errno.ENOTDIR:
        # macOS answers ENOTDIR, not ELOOP, for a link opened with O_DIRECTORY | O_NOFOLLOW.
        st = _lstat_at(parent_fd, part)
        if st is not None and stat.S_ISLNK(st.st_mode):
            return _refuse_link(str(walked), "a folder on the way")
        return ToolError(
            f"{short_path(str(walked))} is a file where a folder is needed",
            code="io_error",
            fix="pick an output folder whose path does not pass through a file",
            details={"path": short_path(str(walked))},
        )
    return ToolError(
        f"cannot open {short_path(str(walked))}: {exc.strerror or exc}",
        code="io_error",
        details={"path": short_path(str(walked))},
    )


def _confirm_folder(fd: int, expected: Path) -> bool:
    """True when the folder behind ``fd`` is still at ``expected`` (or the platform cannot say)."""
    now = fd_path(fd)
    if now is None:
        return True
    return same_location(Path(now), expected)


def _lstat_at(fd: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _check_target(st: os.stat_result | None, display: str, *, overwrite: bool) -> None:
    if st is None:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PathRefused(
            f"{short_path(display)} is a symbolic link; cutscene does not write through links",
            code="link_in_the_way",
            fix="delete the link, then run again",
            details={"path": short_path(display)},
        )
    if stat.S_ISDIR(st.st_mode):
        raise Refused(
            f"{short_path(display)} is a folder where a file would be written",
            code="exists",
            fix="move the folder away or pick another output folder",
            details={"path": short_path(display)},
        )
    if not stat.S_ISREG(st.st_mode):
        raise PathRefused(
            f"{short_path(display)} is not a regular file",
            code="link_in_the_way",
            fix="remove it, then run again",
            details={"path": short_path(display)},
        )
    if st.st_nlink > 1:
        raise PathRefused(
            f"{short_path(display)} has {st.st_nlink} hard links; replacing it could look like "
            "changing a file elsewhere",
            code="link_in_the_way",
            fix="delete this name (the other links keep the data), then run again",
            details={"path": short_path(display)},
        )
    if not overwrite:
        raise Refused(
            f"{short_path(display)} exists",
            code="exists",
            fix="pass overwrite: true, or pick another output folder",
            details={"path": short_path(display)},
        )


def _temp_name(name: str, suffix: str) -> str:
    stem = name[:_MAX_NAME]
    return f".{stem}.{secrets.token_hex(6)}.part{suffix}"


def _create_temp(fd: int, name: str, suffix: str) -> tuple[str, int]:
    """Create a new, empty temporary file in folder ``fd``; returns its name and an open descriptor.

    ``O_EXCL | O_NOFOLLOW`` means anything already at the name, a link
    included, makes the attempt fail rather than be opened; another random
    name is then tried.
    """
    for _ in range(16):
        tmp = _temp_name(name, suffix)
        try:
            return tmp, os.open(tmp, _NEW_FILE_FLAGS, 0o666, dir_fd=fd)
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                continue
            raise
    raise ToolError(
        f"could not create a temporary file next to {short_path(name)}",
        code="io_error",
        fix="clear stray .part files out of the output folder",
    )


_Ident = tuple[int, int]


def _ident(st: os.stat_result) -> _Ident:
    return (st.st_dev, st.st_ino)


def _unlink_if_ours(fd: int, name: str, ident: _Ident | None) -> None:
    """Remove ``name`` from folder ``fd`` only if it is still the file this run created."""
    if ident is None:
        return
    st = _lstat_at(fd, name)
    if st is not None and stat.S_ISREG(st.st_mode) and _ident(st) == ident:
        with contextlib.suppress(OSError):
            os.unlink(name, dir_fd=fd)


def _publish(
    fd: int,
    tmp: str,
    ident: _Ident,
    name: str,
    *,
    overwrite: bool,
    folder: Path,
    display: str,
) -> os.stat_result:
    """Move temporary file ``tmp`` (identity ``ident``) onto ``name`` in folder ``fd``; refuse if the folder moved."""
    if overwrite:
        _check_target(_lstat_at(fd, name), display, overwrite=True)
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
    else:
        try:
            os.link(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        except FileExistsError:
            _check_target(_lstat_at(fd, name), display, overwrite=False)
            raise
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
                raise
            # A file system without hard links (exFAT, some network shares).
            _check_target(_lstat_at(fd, name), display, overwrite=False)
            os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        else:
            _unlink_if_ours(fd, tmp, ident)
    st = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not _confirm_folder(fd, folder):
        _unlink_if_ours(fd, name, ident)
        raise PathRefused(
            f"{short_path(display)}: its folder was moved while the file was written",
            fix="keep the output folder in place while a tool runs",
            details={"path": short_path(display)},
        )
    return st


# ---------------------------------------------------------------- the run's record


@dataclass(frozen=True)
class _Made:
    dev: int
    ino: int
    is_dir: bool
    size: int
    mtime_ns: int
    link: str | None = None


class WriteLog:
    """What one run created: files and folders, by real path, device and inode.

    Pass one to the ``Config`` write methods and every file and folder they
    create is recorded. :func:`remove_file`, :func:`remove_tree` and
    ``Config.remove`` delete only what is recorded here and is still the same
    file (inode, and for a file also size and modification time), so a run
    never deletes a file it did not make. Safe to share between
    threads.
    """

    def __init__(self) -> None:
        self._made: dict[Path, _Made] = {}
        self._lock = threading.Lock()

    def record(self, path: Path, st: os.stat_result, *, link: str | None = None) -> None:
        """Record that this run created ``path`` (its ``lstat`` result is ``st``; ``link`` is a link's target text)."""
        made = _Made(
            dev=st.st_dev,
            ino=st.st_ino,
            is_dir=stat.S_ISDIR(st.st_mode),
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            link=link,
        )
        with self._lock:
            self._made[path] = made

    def forget(self, path: Path) -> None:
        with self._lock:
            self._made.pop(path, None)

    def created(self, path: Path, st: os.stat_result | None = None) -> bool:
        """True when this run created ``path`` and, if ``st`` is given, it is still the same file.

        The same file means the same device and inode and, for anything but a
        folder, the same size and modification time as when it was recorded.
        """
        with self._lock:
            made = self._made.get(path)
        if made is None:
            return False
        if st is None:
            return True
        if (made.dev, made.ino) != (st.st_dev, st.st_ino):
            return False
        if made.is_dir or stat.S_ISDIR(st.st_mode):
            # A folder's size and time change as files go in; its inode is its identity.
            return made.is_dir and stat.S_ISDIR(st.st_mode)
        # Linux hands a freed inode number to the next new file at once, so a
        # file put in place of the run's can carry the same device and inode.
        # The size and modification time recorded at the write tell them apart.
        return (made.size, made.mtime_ns) == (st.st_size, st.st_mtime_ns)

    def paths(self, under: Path | None = None) -> list[Path]:
        """Recorded paths, sorted; only those inside ``under`` when it is given."""
        with self._lock:
            items = list(self._made)
        if under is not None:
            items = [p for p in items if p == under or under in p.parents]
        return sorted(items)

    def entry(self, path: Path) -> _Made | None:
        with self._lock:
            return self._made.get(path)


# ---------------------------------------------------------------- writing


def open_folder(path: Path) -> int:
    """A descriptor for existing folder ``path``, reached without following a link at any step.

    For a program that must run inside a folder (``os.fchdir`` in the child)
    and be given names relative to it. The caller closes it.
    """
    return _open_dir(path, create=False)


def make_dirs(path: Path, *, log: WriteLog | None = None) -> None:
    """Create ``path`` and any missing parents without following a link on the way."""
    os.close(_open_dir(path, create=True, log=log))


def make_link(
    path: Path, target: str, *, log: WriteLog | None = None, display: str | None = None
) -> None:
    """Create symbolic link ``path`` pointing at ``target`` (text); nothing may already be at ``path``.

    The folder is reached without following links. A name that is taken raises
    ``Refused`` (code ``exists``): the caller clears what an earlier run made
    with :func:`clear_written` first, so a person's file is never replaced.
    """
    shown = display or str(path)
    fd = _open_dir(path.parent, create=True, log=log)
    try:
        try:
            os.symlink(target, path.name, dir_fd=fd)
        except FileExistsError:
            raise Refused(
                f"{short_path(shown)} exists where a link would go",
                code="exists",
                fix="move it out of the way, or export to another folder",
                details={"path": short_path(shown)},
            ) from None
        st = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
        if not _confirm_folder(fd, path.parent):
            os.unlink(path.name, dir_fd=fd)
            raise PathRefused(
                f"{short_path(shown)}: its folder was moved while the link was made",
                fix="keep the output folder in place while a tool runs",
                details={"path": short_path(shown)},
            )
    finally:
        os.close(fd)
    if log is not None:
        log.record(path, st, link=target)


def make_fresh_dir(parent: Path, prefix: str, log: WriteLog) -> Path:
    """Create a new folder with an unguessable name inside ``parent`` and record it in ``log``.

    The name is ``<prefix>-<16 hex>``, created with ``mkdir`` (which fails if
    anything is there), so the folder and what the run puts in it are the
    run's own and :func:`remove_tree` may delete them.
    """
    fd = _open_dir(parent, create=True, log=log)
    try:
        for _ in range(8):
            name = f"{prefix}-{secrets.token_hex(8)}"
            try:
                os.mkdir(name, 0o700, dir_fd=fd)
            except FileExistsError:
                continue
            log.record(parent / name, os.stat(name, dir_fd=fd, follow_symlinks=False))
            return parent / name
    finally:
        os.close(fd)
    raise ToolError(
        f"could not create a fresh folder in {short_path(str(parent))}",
        code="io_error",
        details={"path": short_path(str(parent))},
    )


@contextlib.contextmanager
def open_write(
    path: Path,
    *,
    overwrite: bool = True,
    log: WriteLog | None = None,
    display: str | None = None,
) -> Iterator[BinaryIO]:
    """A binary file whose bytes land at ``path`` only when the block finishes without error.

    The data goes to a temporary name created with ``O_EXCL | O_NOFOLLOW`` in
    the target folder and is renamed onto ``path`` at the end. On an error the
    temporary file is removed and ``path`` is untouched.
    """
    shown = display or str(path)
    fd = _open_dir(path.parent, create=True, log=log)
    tmp = ""
    ident: _Ident | None = None
    try:
        _check_target(_lstat_at(fd, path.name), shown, overwrite=overwrite)
        tmp, file_fd = _create_temp(fd, path.name, "")
        ident = _ident(os.fstat(file_fd))
        with os.fdopen(file_fd, "wb") as handle:
            yield handle
        st = _publish(
            fd, tmp, ident, path.name, overwrite=overwrite, folder=path.parent, display=shown
        )
        tmp = ""
        if log is not None:
            log.record(path, st)
    finally:
        if tmp:
            _unlink_if_ours(fd, tmp, ident)
        os.close(fd)


@contextlib.contextmanager
def staged_output(
    path: Path,
    *,
    overwrite: bool = True,
    log: WriteLog | None = None,
    display: str | None = None,
) -> Iterator[Path]:
    """A fresh temporary path for a program that writes by name (ffmpeg, Chrome, node).

    The temporary file exists, empty, when the block starts; it has an
    unguessable name and the target's suffix, so ffmpeg picks the same muxer.
    When the block finishes the temporary file must still be a regular file
    with one link, and it is renamed onto ``path``. On an error it is removed.
    """
    shown = display or str(path)
    fd = _open_dir(path.parent, create=True, log=log)
    tmp = ""
    ident: _Ident | None = None
    try:
        _check_target(_lstat_at(fd, path.name), shown, overwrite=overwrite)
        tmp, file_fd = _create_temp(fd, path.name, path.suffix)
        ident = _ident(os.fstat(file_fd))
        os.close(file_fd)
        try:
            yield path.parent / tmp
        except BaseException:
            st = _lstat_at(fd, tmp)
            if st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                ident = _ident(st)
            raise
        st = _lstat_at(fd, tmp)
        if st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            # The program may have replaced the file it was given (write and
            # rename); a regular file with one link at this unguessable name is its output.
            ident = _ident(st)
        else:
            # A link or nothing now sits at the temporary name. It is not this run's, so it stays.
            tmp = ""
            raise PathRefused(
                f"{short_path(shown)}: the temporary output was replaced while it was written",
                code="link_in_the_way",
                fix="keep other programs out of the output folder while a tool runs",
                details={"path": short_path(shown)},
            )
        st = _publish(
            fd, tmp, ident, path.name, overwrite=overwrite, folder=path.parent, display=shown
        )
        tmp = ""
        if log is not None:
            log.record(path, st)
    finally:
        if tmp:
            _unlink_if_ours(fd, tmp, ident)
        os.close(fd)


def open_append(
    path: Path,
    *,
    log: WriteLog | None = None,
    display: str | None = None,
    walk: bool = True,
) -> BinaryIO:
    """Open file ``path`` to append to, creating it when missing; never through a link.

    With ``walk`` (the default) every folder on the way is opened without
    following links, as for the other writers. ``walk=False`` is for an
    operator-configured file such as the call log, whose folders may be links
    the operator chose; the file itself is still opened with ``O_NOFOLLOW``.
    The file must be a regular file with one link.
    """
    shown = display or str(path)
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = _open_dir(path.parent, create=True, log=log) if walk else None
    try:
        existed = (_lstat_at(fd, path.name) if fd is not None else _lstat_path(path)) is not None
        try:
            if fd is not None:
                file_fd = os.open(path.name, flags | os.O_NONBLOCK, 0o666, dir_fd=fd)
            else:
                file_fd = os.open(path, flags | os.O_NONBLOCK, 0o666)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise PathRefused(
                    f"{short_path(shown)} is a symbolic link; cutscene does not write through links",
                    code="link_in_the_way",
                    fix="delete the link, then run again",
                    details={"path": short_path(shown)},
                ) from None
            raise
    finally:
        if fd is not None:
            os.close(fd)
    st = os.fstat(file_fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(file_fd)
        raise PathRefused(
            f"{short_path(shown)} is not a plain file with one link",
            code="link_in_the_way",
            fix="remove it, then run again",
            details={"path": short_path(shown)},
        )
    os.set_blocking(file_fd, True)
    if log is not None and not existed:
        log.record(path, st)
    return os.fdopen(file_fd, "ab")


def _lstat_path(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------- reading


def hard_link_refusal(display: str, links: int) -> PathRefused:
    """The refusal for reading a file that has more than one hard link."""
    shown = short_path(display)
    return PathRefused(
        f"{shown} has {links} hard links; cutscene does not read a file that is also reachable "
        "under another name, which may lie outside the roots",
        code="link_in_the_way",
        fix="copy the file into the folder (a copy has one link), then run again",
        details={"path": shown},
    )


def open_read(path: Path, *, allow_hard_links: bool = False) -> BinaryIO:
    """Open regular file ``path`` for reading; no component, the file included, may be a link.

    A file with more than one hard link is refused (code ``link_in_the_way``)
    unless ``allow_hard_links``: the other name can sit outside every root,
    and a hard link made there by anyone would otherwise carry that file's
    bytes into a tool's result. cutscene's own shipped data passes
    ``allow_hard_links``, because package installers hard-link it.
    """
    fd = _open_dir(path.parent, create=False)
    try:
        try:
            file_fd = os.open(path.name, _READ_FLAGS, dir_fd=fd)
        except FileNotFoundError:
            raise NotFound(
                f"{short_path(str(path))} does not exist",
                details={"path": short_path(str(path))},
            ) from None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise _refuse_link(str(path), "the file") from None
            raise ToolError(
                f"cannot read {short_path(str(path))}: {exc.strerror or exc}",
                code="io_error",
                details={"path": short_path(str(path))},
            ) from None
    finally:
        os.close(fd)
    st = os.fstat(file_fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(file_fd)
        raise NotFound(
            f"{short_path(str(path))} is not a regular file",
            details={"path": short_path(str(path))},
        )
    if st.st_nlink > 1 and not allow_hard_links:
        os.close(file_fd)
        raise hard_link_refusal(str(path), st.st_nlink)
    os.set_blocking(file_fd, True)
    return os.fdopen(file_fd, "rb")


# ---------------------------------------------------------------- files handed to other programs


_FD_PATH_PREFIX = "/dev/fd/"


class FileArg(os.PathLike[str]):
    """A file cutscene opened itself, handed to another program as ``/dev/fd/N``.

    ffmpeg, ffprobe and the filters they run open a path by name, later, and
    follow links when they do. A ``FileArg`` holds a descriptor that was
    opened without following any link (:func:`open_arg`) or created fresh
    with ``O_EXCL`` (:func:`staged_arg`); the program receives that descriptor
    (``pass_fds``) and the name ``/dev/fd/N`` that reopens it, so no rename,
    link or swapped folder between the check and the program's open can
    change which file it reads or writes. ``display`` is the path as tools
    print it. Use it as a context manager, or call :meth:`close`.
    """

    __slots__ = ("display", "fd", "suffix", "writable")

    def __init__(self, fd: int, *, display: str, suffix: str = "", writable: bool = False) -> None:
        self.fd = fd
        self.display = display
        self.suffix = suffix.lower()
        self.writable = writable

    def __fspath__(self) -> str:
        if self.fd < 0:
            raise ValueError(f"{short_path(self.display)} was closed before it was handed over")
        return f"{_FD_PATH_PREFIX}{self.fd}"

    def __str__(self) -> str:
        return self.__fspath__()

    def __repr__(self) -> str:
        return f"FileArg({self.fd}, {short_path(self.display, 60)!r})"

    def rewind(self) -> None:
        """Move the shared file offset back to the start, as a program opening the file expects."""
        if self.fd >= 0:
            os.lseek(self.fd, 0, os.SEEK_SET)

    def close(self) -> None:
        fd, self.fd = self.fd, -1
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    def __enter__(self) -> FileArg:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def fd_paths(text: str) -> list[int]:
    """The descriptor numbers named as ``/dev/fd/N`` in one argument."""
    found: list[int] = []
    start = text.find(_FD_PATH_PREFIX)
    while start >= 0:
        end = start + len(_FD_PATH_PREFIX)
        digits = ""
        while end < len(text) and text[end].isdigit():
            digits += text[end]
            end += 1
        if digits:
            found.append(int(digits))
        start = text.find(_FD_PATH_PREFIX, end)
    return found


def open_arg(path: Path, *, display: str | None = None, allow_hard_links: bool = False) -> FileArg:
    """Open regular file ``path`` (no link anywhere on the way) for another program to read."""
    handle = open_read(path, allow_hard_links=allow_hard_links)
    fd = os.dup(handle.fileno())
    handle.close()
    return FileArg(fd, display=display or str(path), suffix=path.suffix)


@contextlib.contextmanager
def staged_arg(
    path: Path,
    *,
    overwrite: bool = True,
    log: WriteLog | None = None,
    display: str | None = None,
    finish: Callable[[BinaryIO, BinaryIO], None] | None = None,
) -> Iterator[FileArg]:
    """A fresh file for another program to write through its descriptor; it lands at ``path`` at the end.

    The file is created with ``O_EXCL | O_NOFOLLOW`` under an unguessable name
    in the walked target folder and handed over as ``/dev/fd/N``, so the
    program writes into this file whatever happens to names on the way. When
    the block finishes, the file must still sit at its temporary name (same
    inode, one link) and is renamed onto ``path``. With ``finish`` the bytes
    are instead copied through ``finish(source, target)`` into a second
    temporary file that is renamed onto ``path``, and the first is removed
    (for a post-processing step such as moving an MP4's index to the front).
    On an error nothing lands at ``path`` and the temporary files are removed.
    """
    shown = display or str(path)
    fd = _open_dir(path.parent, create=True, log=log)
    tmp = ""
    ident: _Ident | None = None
    arg: FileArg | None = None
    try:
        _check_target(_lstat_at(fd, path.name), shown, overwrite=overwrite)
        flags = (_NEW_FILE_FLAGS & ~os.O_WRONLY) | os.O_RDWR
        for _ in range(16):
            tmp = _temp_name(path.name, path.suffix)
            try:
                file_fd = os.open(tmp, flags, 0o666, dir_fd=fd)
                break
            except FileExistsError:
                tmp = ""
                continue
        else:
            raise ToolError(
                f"could not create a temporary file next to {short_path(shown)}",
                code="io_error",
                fix="clear stray .part files out of the output folder",
            )
        ident = _ident(os.fstat(file_fd))
        arg = FileArg(file_fd, display=shown, suffix=path.suffix, writable=True)
        yield arg
        st = _lstat_at(fd, tmp)
        if st is None or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or _ident(st) != ident:
            tmp = ""
            raise PathRefused(
                f"{short_path(shown)}: the temporary output was replaced while it was written",
                code="link_in_the_way",
                fix="keep other programs out of the output folder while a tool runs",
                details={"path": short_path(shown)},
            )
        if finish is None:
            published = _publish(
                fd, tmp, ident, path.name, overwrite=overwrite, folder=path.parent, display=shown
            )
            tmp = ""
            if _ident(published) != ident:
                raise PathRefused(
                    f"{short_path(shown)}: the output was replaced while it was moved into place",
                    code="link_in_the_way",
                    fix="keep other programs out of the output folder while a tool runs",
                    details={"path": short_path(shown)},
                )
            if log is not None:
                log.record(path, published)
        else:
            with os.fdopen(os.dup(arg.fd), "rb") as source:
                source.seek(0)
                with open_write(path, overwrite=overwrite, log=log, display=shown) as target:
                    finish(source, target)
    finally:
        if arg is not None:
            arg.close()
        if tmp:
            _unlink_if_ours(fd, tmp, ident)
        os.close(fd)


# ---------------------------------------------------------------- removing


def remove_file(path: Path, log: WriteLog, *, display: str | None = None) -> bool:
    """Delete ``path`` if this run created it and it is still that file. Returns whether it was deleted.

    A name this run did not create raises ``Refused`` (code ``not_created_here``);
    a name that is already gone returns False.
    """
    shown = display or str(path)
    try:
        fd = _open_dir(path.parent, create=False)
    except NotFound:
        return False
    try:
        st = _lstat_at(fd, path.name)
        if st is None:
            log.forget(path)
            return False
        if not log.created(path, st) or stat.S_ISDIR(st.st_mode):
            raise Refused(
                f"{short_path(shown)} was not created by this run; it is left in place",
                code="not_created_here",
                fix="move it away by hand if it should go",
                details={"path": short_path(shown)},
            )
        os.unlink(path.name, dir_fd=fd)
        log.forget(path)
        return True
    finally:
        os.close(fd)


def remove_tree(path: Path, log: WriteLog, *, display: str | None = None) -> bool:
    """Delete folder ``path`` and everything in it, if this run created the folder.

    The folder must be in ``log`` with the same inode; its contents are then the
    run's own (a work folder with a fresh name). Links inside are removed, never
    followed. Returns False when the folder is already gone.
    """
    shown = display or str(path)
    try:
        fd = _open_dir(path.parent, create=False)
    except NotFound:
        return False
    try:
        st = _lstat_at(fd, path.name)
        if st is None:
            log.forget(path)
            return False
        if not stat.S_ISDIR(st.st_mode) or not log.created(path, st):
            raise Refused(
                f"{short_path(shown)} was not created by this run; it is left in place",
                code="not_created_here",
                fix="move it away by hand if it should go",
                details={"path": short_path(shown)},
            )
        _remove_contents_at(fd, path.name)
        os.rmdir(path.name, dir_fd=fd)
    finally:
        os.close(fd)
    for recorded in log.paths(under=path):
        log.forget(recorded)
    return True


def _remove_contents_at(parent_fd: int, name: str) -> None:
    """Empty folder ``name`` inside ``parent_fd``, never following a link."""
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            return
        raise
    try:
        with os.scandir(fd) as entries:
            children = [(e.name, e.is_dir(follow_symlinks=False)) for e in entries]
        for child, is_dir in children:
            if is_dir:
                _remove_contents_at(fd, child)
                try:
                    os.rmdir(child, dir_fd=fd)
                except NotADirectoryError:
                    os.unlink(child, dir_fd=fd)
            else:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(child, dir_fd=fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------- private folders


class PrivateDir:
    """A fresh folder only this user can enter, outside every folder a tool may write.

    For a program that opens files by name inside a folder it is given (a
    Chrome profile, ``whisper-cli``'s working folder, ``lut3d``'s copies): a
    folder under the output root or the cache could have a link planted in it
    while the program runs, and the program would write or read through it.
    This folder is made with ``tempfile.mkdtemp`` (mode 0700, an unguessable
    name) in the system's temporary folder, which must not lie inside any of
    ``avoid`` (pass ``Config.write_roots()``), so no tool call can name it or
    put anything in it. :meth:`remove` deletes it with a walk that follows no
    link, and only while the name still holds the folder that was made.
    """

    def __init__(self, prefix: str, *, avoid: Sequence[Path] = ()) -> None:
        import tempfile

        base = canonical(Path(os.path.realpath(tempfile.gettempdir())))
        blocked = [canonical(Path(os.path.realpath(folder))) for folder in avoid]
        if any(inside(base, folder) for folder in blocked):
            raise Refused(
                f"the temporary folder {short_path(str(base))} is inside a folder tools write, "
                "so a program's private files cannot be kept apart from them",
                code="temp_inside_roots",
                fix="set TMPDIR to a folder outside the output and cache folders",
            )
        made = Path(tempfile.mkdtemp(prefix=f"cutscene-{prefix}-", dir=str(base)))
        self.path = base / made.name
        st = os.lstat(self.path)
        if not stat.S_ISDIR(st.st_mode):
            raise ToolError(f"{short_path(str(self.path))} is not a folder", code="io_error")
        self._ident = (st.st_dev, st.st_ino)
        self._removed = False

    def __enter__(self) -> PrivateDir:
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()

    def remove(self) -> None:
        """Delete the folder and everything in it, never following a link; leave a swapped name alone."""
        if self._removed:
            return
        self._removed = True
        try:
            fd = _open_dir(self.path.parent, create=False)
        except (NotFound, PathRefused, OSError):
            return
        try:
            st = _lstat_at(fd, self.path.name)
            if st is None or not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != self._ident:
                return
            _remove_contents_at(fd, self.path.name)
            with contextlib.suppress(OSError):
                os.rmdir(self.path.name, dir_fd=fd)
        finally:
            os.close(fd)

    def same_folder(self) -> bool:
        """Whether the name still holds the folder that was made (not a link, not another folder)."""
        try:
            st = os.lstat(self.path)
        except OSError:
            return False
        return stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == self._ident


# ---------------------------------------------------------------- the manifest


@dataclass
class ClearResult:
    """What :func:`clear_written` did in a folder."""

    removed: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


def _manifest_rel(folder: Path, path: Path) -> str | None:
    try:
        rel = path.relative_to(folder)
    except ValueError:
        return None
    if not rel.parts or rel.as_posix() == MANIFEST_NAME:
        return None
    return rel.as_posix()


def _manifest_mac(key: bytes, folder_id: Sequence[int], files: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        {"schema": MANIFEST_SCHEMA, "folder": list(folder_id), "files": files},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def _folder_id(path: Path) -> tuple[int, int]:
    fd = _open_dir(path, create=False)
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    return (st.st_dev, st.st_ino)


def write_manifest(folder: Path, log: WriteLog, *, key: bytes, display: str | None = None) -> Path:
    """Write ``<folder>/.cutscene-written.json``: every file ``log`` created inside ``folder``.

    The entry for each file holds its path relative to ``folder``, size,
    ``mtime_ns`` and inode, which :func:`clear_written` compares before it
    deletes anything. The document also holds the folder's device and inode
    and an HMAC-SHA256 over all of it under ``key`` (a secret kept in the
    cache, ``Config.manifest_key``), so a manifest written by anyone else, or
    copied from another folder, is not trusted.
    """
    files: list[dict[str, Any]] = []
    for path in log.paths(under=folder):
        made = log.entry(path)
        rel = _manifest_rel(folder, path)
        if made is None or rel is None or made.is_dir:
            continue
        if made.link is not None:
            files.append({"path": rel, "link": made.link, "ino": made.ino})
            continue
        files.append({"path": rel, "size": made.size, "mtime_ns": made.mtime_ns, "ino": made.ino})
    folder_id = _folder_id(folder)
    document = {
        "schema": MANIFEST_SCHEMA,
        "folder": list(folder_id),
        "files": files,
        "mac": _manifest_mac(key, folder_id, files),
    }
    target = folder / MANIFEST_NAME
    with open_write(target, overwrite=True, display=display) as handle:
        handle.write((json.dumps(document, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return target


def read_manifest(folder: Path, *, key: bytes) -> list[dict[str, Any]] | None:
    """The entries of ``folder``'s manifest, or None when there is none or it cannot be trusted.

    A manifest is trusted only when its HMAC verifies under ``key`` and it
    names this folder's device and inode. Anything else (a file someone
    wrote by hand, a copy from another folder, a manifest from before the
    HMAC) returns None, and the caller then removes nothing.
    """
    try:
        with open_read(folder / MANIFEST_NAME) as handle:
            raw = handle.read(4 * 1024 * 1024)
    except NotFound:
        return None
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict) or document.get("schema") != MANIFEST_SCHEMA:
        return None
    entries = document.get("files")
    folder_id = document.get("folder")
    mac = document.get("mac")
    if not isinstance(entries, list) or not isinstance(mac, str) or not isinstance(folder_id, list):
        return None
    if [int(v) if isinstance(v, int) else -1 for v in folder_id] != list(_folder_id(folder)):
        return None
    if not hmac.compare_digest(mac, _manifest_mac(key, folder_id, entries)):
        return None
    return [e for e in entries if isinstance(e, dict)]


def _safe_rel(text: object) -> tuple[str, ...] | None:
    if not isinstance(text, str) or not text or "\x00" in text or text.startswith("/"):
        return None
    parts = tuple(text.split("/"))
    if any(p in ("", ".", "..") for p in parts):
        return None
    return parts


def clear_written(
    folder: Path, *, key: bytes, select: Callable[[str], bool] | None = None
) -> ClearResult:
    """Delete the files the previous run listed in ``folder``'s manifest, and only those.

    The manifest must verify (:func:`read_manifest`); one that does not is
    ignored and nothing is removed. A listed file is deleted only when it is
    still a regular file with one link and the same size, ``mtime_ns`` and
    inode the manifest recorded, and, with ``select``, only when
    ``select(path relative to folder)`` is true (a render passes the names it
    writes). Anything else that was listed (changed since, replaced by a
    link, or not selected) is kept and named in ``kept``. Folders that end up
    empty are removed, and the manifest goes last unless ``select`` passed
    over an entry (the caller then writes a new one). A file the manifest
    does not list is never touched.
    """
    result = ClearResult()
    try:
        folder_fd = _open_dir(folder, create=False)
    except NotFound:
        return result
    os.close(folder_fd)
    entries = read_manifest(folder, key=key)
    if entries is None:
        return result
    parents: set[tuple[str, ...]] = set()
    unselected = 0
    for entry in entries:
        parts = _safe_rel(entry.get("path"))
        if parts is None:
            continue
        rel = "/".join(parts)
        if select is not None and not select(rel):
            result.kept.append(rel)
            unselected += 1
            continue
        try:
            fd = _open_dir(folder.joinpath(*parts[:-1]), create=False)
        except (NotFound, PathRefused, ToolError):
            result.kept.append(rel)
            continue
        try:
            st = _lstat_at(fd, parts[-1])
            if st is None:
                continue
            if isinstance(entry.get("link"), str):
                same = (
                    stat.S_ISLNK(st.st_mode)
                    and st.st_ino == entry.get("ino")
                    and os.readlink(parts[-1], dir_fd=fd) == entry["link"]
                )
            else:
                same = (
                    stat.S_ISREG(st.st_mode)
                    and st.st_nlink == 1
                    and st.st_size == entry.get("size")
                    and st.st_mtime_ns == entry.get("mtime_ns")
                    and st.st_ino == entry.get("ino")
                )
            if not same:
                result.kept.append(rel)
                continue
            os.unlink(parts[-1], dir_fd=fd)
            result.removed.append(rel)
            for depth in range(1, len(parts)):
                parents.add(parts[:depth])
        finally:
            os.close(fd)
    for parent in sorted(parents, key=len, reverse=True):
        try:
            fd = _open_dir(folder.joinpath(*parent[:-1]), create=False)
        except (NotFound, PathRefused, ToolError):
            continue
        try:
            st = _lstat_at(fd, parent[-1])
            if st is not None and stat.S_ISDIR(st.st_mode):
                with contextlib.suppress(OSError):
                    os.rmdir(parent[-1], dir_fd=fd)
        finally:
            os.close(fd)
    if not unselected:
        fd = _open_dir(folder, create=False)
        try:
            st = _lstat_at(fd, MANIFEST_NAME)
            if st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                os.unlink(MANIFEST_NAME, dir_fd=fd)
        finally:
            os.close(fd)
    result.removed.sort()
    result.kept.sort()
    return result

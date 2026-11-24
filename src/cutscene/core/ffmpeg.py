"""Run ffmpeg and ffprobe, and report what this machine's build can do.

Every ffmpeg and ffprobe call in cutscene goes through this module. Commands are
argument lists handed to ``subprocess`` directly; nothing here passes a string
through a shell.

Binary lookup order:

1. paths set with :func:`set_binaries` (the config loader calls this),
2. the ``CUTSCENE_FFMPEG`` and ``CUTSCENE_FFPROBE`` environment variables,
3. ``PATH``,
4. ``/opt/homebrew/bin`` and ``/usr/local/bin``, because a GUI app that starts
   the MCP server on macOS often runs with a ``PATH`` that leaves Homebrew out.

A configured path or environment variable that does not name an executable
raises :class:`FFmpegNotFound` instead of falling through to ``PATH``, so a
wrong setting is never silently replaced by another build.

:func:`capabilities` asks the selected ffmpeg for its version, build
configuration, filters, encoders, decoders and hardware acceleration methods.
The result is cached per binary path. :func:`require` raises
:class:`Unavailable` naming the missing feature, what provides it and the
command that installs it, so a tool can return the ``unavailable`` envelope
with a message a person can act on.

Helpers for the renderer and the checks: :func:`bitexact_output_args` (flags
that keep output bytes stable for one ffmpeg build), :func:`count_frames` (a
full decode), :func:`framemd5` (per-frame digests of the decoded pixels),
:func:`decode_raw` (decoded frames as bytes) and :func:`iter_raw_frames` (the
same, one frame at a time, so memory stays at one frame for any length).

Files by descriptor. A path handed to ffmpeg by name is opened later, by
ffmpeg, and a link or a swapped folder in between would send the read or the
write elsewhere. Callers therefore pass :class:`cutscene.safefs.FileArg`
objects (``Config.open_arg`` for a file to read, ``Config.staged_arg`` for a
file to write) where a path goes. Every runner here hands each one's
descriptor to the child (``pass_fds``) and puts ``/dev/fd/N`` in its place,
rewinds the ones being read, and puts ``-f <muxer>`` before an output that
has none (the name carries no suffix). A ``/dev/fd/N`` inside a filter
argument must be listed in ``files``; a LUT, whose filter needs a ``.cube``
name, goes through :func:`bound_luts` instead. A descriptor named
twice, or named without being handed over, raises ``ValueError``, as does
``+faststart`` on a descriptor output: on macOS the second open of
``/dev/fd/N`` shares its offset, so ffmpeg's faststart pass would corrupt the
file; :func:`faststart_copy` does that step instead.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, ClassVar

from pydantic import BaseModel, ConfigDict

from cutscene import errors, safefs
from cutscene.safefs import FileArg, fd_paths

__all__ = [
    "Capabilities",
    "FFResult",
    "FFmpegError",
    "FFmpegNotFound",
    "FFmpegTimeout",
    "FrameDigest",
    "Unavailable",
    "FEATURES",
    "FileArg",
    "HDR_ROUTES",
    "bitexact_output_args",
    "LutBinding",
    "bound_luts",
    "capabilities",
    "check_popen",
    "RawFrames",
    "count_frames",
    "decode_raw",
    "faststart_copy",
    "ffmpeg_path",
    "ffprobe_path",
    "framemd5",
    "framemd5_sha256",
    "has",
    "iter_raw_frames",
    "opened",
    "popen_ffmpeg",
    "require",
    "reset_cache",
    "run_ffmpeg",
    "run_ffprobe_json",
    "set_binaries",
    "stop_popen",
]

STDERR_TAIL_LINES = 20
"""Lines of stderr kept in :attr:`FFResult.stderr_tail` and in error messages."""

_FALLBACK_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
_configured: dict[str, str | None] = {"ffmpeg": None, "ffprobe": None}


# ---------------------------------------------------------------- errors


class FFmpegNotFound(errors.Unavailable):
    """ffmpeg or ffprobe is not installed where cutscene looked. Maps to ``unavailable``."""

    default_code: ClassVar[str] = "ffmpeg_not_found"

    def __init__(self, name: str, searched: Sequence[str]) -> None:
        self.name = name
        self.searched = list(searched)
        super().__init__(
            f"{name} not found (looked in: {', '.join(self.searched)})",
            feature=name,
            fix=(
                "install ffmpeg (macOS: brew install ffmpeg; Debian or Ubuntu: apt install ffmpeg), "
                f"or set CUTSCENE_{name.upper()} to the binary's path"
            ),
            details={"searched": self.searched},
        )

    def __str__(self) -> str:
        return f"{self.message}. Fix: {self.fix}."


class FFmpegError(errors.ToolError):
    """An ffmpeg or ffprobe process exited non-zero. Maps to ``error``.

    ``stderr_tail`` holds the last useful stderr lines, with progress lines and
    blank lines removed, so the message says what went wrong. ``argv`` is the
    full command, binary first.
    """

    default_code: ClassVar[str] = "ffmpeg_failed"

    def __init__(
        self,
        tool: str,
        args: Sequence[str],
        returncode: int,
        stderr: str,
        elapsed_s: float,
        *,
        message: str | None = None,
    ) -> None:
        self.tool = tool
        self.argv = list(args)
        self.returncode = returncode
        self.stderr = stderr
        self.stderr_tail = _useful_tail(stderr)
        self.elapsed_s = elapsed_s
        detail = self.stderr_tail or "(no stderr output)"
        super().__init__(
            message or f"{tool} exited with code {returncode} after {elapsed_s:.2f} s: {detail}",
            details={"tool": tool, "returncode": returncode, "stderr_tail": self.stderr_tail},
        )


class FFmpegTimeout(FFmpegError):
    """An ffmpeg or ffprobe process ran past its timeout and was killed."""

    default_code: ClassVar[str] = "ffmpeg_timeout"

    def __init__(
        self, tool: str, args: Sequence[str], stderr: str, elapsed_s: float, timeout_s: float
    ) -> None:
        self.timeout_s = timeout_s
        tail = _useful_tail(stderr) or "(no stderr output)"
        super().__init__(
            tool,
            args,
            -9,
            stderr,
            elapsed_s,
            message=f"{tool} killed after the {timeout_s:.1f} s timeout: {tail}",
        )


class Unavailable(errors.Unavailable):
    """A feature this ffmpeg build lacks. Maps to ``unavailable``.

    ``feature`` is the name that was asked for, ``provided_by`` says what
    supplies it (a configure flag, a library or a platform) and ``fix`` is the
    command that installs a build with it.
    """

    default_code: ClassVar[str] = "ffmpeg_feature_missing"

    def __init__(
        self, feature: str, provided_by: str, detail: str = "", *, fix: str | None = None
    ) -> None:
        self.provided_by = provided_by
        self.detail = detail
        msg = f"this ffmpeg build has no {feature}; it comes from {provided_by}"
        if detail:
            msg += f". {detail}"
        super().__init__(
            msg,
            feature=feature,
            fix=fix or f"install an ffmpeg build with {provided_by}",
            details={"provided_by": provided_by},
        )


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class FFResult:
    """The outcome of one ffmpeg or ffprobe run."""

    args: list[str]
    returncode: int
    stderr: str
    elapsed_s: float
    stdout: bytes = b""

    @property
    def stderr_tail(self) -> str:
        """The last useful stderr lines, joined with newlines."""
        return _useful_tail(self.stderr)


@dataclass(frozen=True)
class FrameDigest:
    """One line of ffmpeg's framemd5 output."""

    stream: int
    dts: int
    pts: int
    duration: int
    size: int
    md5: str


class Capabilities(BaseModel):
    """What one ffmpeg build offers, as reported by the build itself."""

    model_config = ConfigDict(frozen=True)

    ffmpeg_path: str
    ffprobe_path: str
    version: str
    """Version token from ``ffmpeg -version``, for example ``8.1``."""
    version_line: str
    configuration: str
    """The ``configuration:`` line, the flags the build was configured with."""
    configuration_sha256: str
    filters: frozenset[str]
    encoders: frozenset[str]
    decoders: frozenset[str]
    hwaccels: frozenset[str]
    hdr_routes: tuple[str, ...]
    """HDR to SDR conversion routes found, in the renderer's order of preference."""

    def has_filter(self, name: str) -> bool:
        return name in self.filters

    def has_encoder(self, name: str) -> bool:
        return name in self.encoders

    def has_decoder(self, name: str) -> bool:
        return name in self.decoders

    def summary(self) -> dict[str, Any]:
        """A small JSON-ready view for ``cutscene doctor`` and receipts."""
        return {
            "ffmpeg": self.ffmpeg_path,
            "ffprobe": self.ffprobe_path,
            "version": self.version,
            "configuration_sha256": self.configuration_sha256,
            "filters": len(self.filters),
            "encoders": len(self.encoders),
            "decoders": len(self.decoders),
            "hwaccels": sorted(self.hwaccels),
            "hdr_routes": list(self.hdr_routes),
            "missing": [f for f in sorted(FEATURES) if not _feature_present(self, f)],
        }


# ---------------------------------------------------------------- feature table


_FIX_STOCK = "install ffmpeg (macOS: brew install ffmpeg; Debian or Ubuntu: apt install ffmpeg)"
"""Fix for a feature every common ffmpeg package has."""


def _fix_full(flag: str) -> str:
    """Fix for a library Homebrew's plain ffmpeg formula leaves out and ffmpeg-full includes."""
    return (
        "macOS: brew install ffmpeg-full, then set CUTSCENE_FFMPEG and CUTSCENE_FFPROBE to the "
        "ffmpeg and ffprobe in $(brew --prefix ffmpeg-full)/bin (the formula is keg-only); "
        f"other systems: install an ffmpeg configured with {flag}"
    )


_FIX_VIDEOTOOLBOX = (
    "VideoToolbox exists only on macOS: install ffmpeg with brew install ffmpeg, which is "
    "configured with --enable-videotoolbox; on other systems use the zscale or libplacebo route"
)


@dataclass(frozen=True)
class _Feature:
    kind: str  # "filter", "encoder", "decoder", "hwaccel" or "route"
    names: tuple[str, ...]
    provided_by: str
    fix: str = _FIX_STOCK


FEATURES: dict[str, _Feature] = {
    # filters
    "drawtext": _Feature(
        "filter",
        ("drawtext",),
        "libfreetype (configure --enable-libfreetype)",
        _fix_full("--enable-libfreetype"),
    ),
    "zscale": _Feature(
        "filter", ("zscale",), "libzimg (configure --enable-libzimg)", _fix_full("--enable-libzimg")
    ),
    "tonemap": _Feature("filter", ("tonemap",), "ffmpeg's built-in filters"),
    "libplacebo": _Feature(
        "filter",
        ("libplacebo",),
        "libplacebo with Vulkan (configure --enable-libplacebo)",
        _fix_full("--enable-libplacebo"),
    ),
    "scale_vt": _Feature(
        "filter",
        ("scale_vt",),
        "VideoToolbox on macOS (configure --enable-videotoolbox)",
        _FIX_VIDEOTOOLBOX,
    ),
    "loudnorm": _Feature("filter", ("loudnorm",), "ffmpeg's built-in filters"),
    "ebur128": _Feature("filter", ("ebur128",), "ffmpeg's built-in filters"),
    "sidechaincompress": _Feature("filter", ("sidechaincompress",), "ffmpeg's built-in filters"),
    "lut3d": _Feature("filter", ("lut3d",), "ffmpeg's built-in filters"),
    "overlay": _Feature("filter", ("overlay",), "ffmpeg's built-in filters"),
    "subtitles": _Feature(
        "filter",
        ("subtitles",),
        "libass (configure --enable-libass)",
        _fix_full("--enable-libass"),
    ),
    # encoders
    "libx264": _Feature("encoder", ("libx264",), "x264 (configure --enable-gpl --enable-libx264)"),
    "libx265": _Feature("encoder", ("libx265",), "x265 (configure --enable-gpl --enable-libx265)"),
    "h264_videotoolbox": _Feature(
        "encoder", ("h264_videotoolbox",), "VideoToolbox on macOS", _FIX_VIDEOTOOLBOX
    ),
    "ffv1": _Feature("encoder", ("ffv1",), "ffmpeg's built-in encoders"),
    "aac": _Feature("encoder", ("aac",), "ffmpeg's built-in encoders"),
    "png": _Feature("encoder", ("png",), "ffmpeg's built-in encoders (zlib)"),
    # decoders
    "hevc": _Feature("decoder", ("hevc",), "ffmpeg's built-in decoders"),
    "prores": _Feature("decoder", ("prores",), "ffmpeg's built-in decoders"),
    # hardware acceleration
    "videotoolbox": _Feature(
        "hwaccel",
        ("videotoolbox",),
        "macOS with configure --enable-videotoolbox",
        _FIX_VIDEOTOOLBOX,
    ),
    # HDR routes (each needs every listed name)
    "hdr:zscale": _Feature(
        "route",
        ("zscale", "tonemap"),
        "libzimg (configure --enable-libzimg) plus the built-in tonemap filter",
        _fix_full("--enable-libzimg"),
    ),
    "hdr:libplacebo": _Feature(
        "route",
        ("libplacebo",),
        "libplacebo with Vulkan (configure --enable-libplacebo)",
        _fix_full("--enable-libplacebo"),
    ),
    "hdr:scale_vt": _Feature(
        "route",
        ("scale_vt",),
        "VideoToolbox on macOS (configure --enable-videotoolbox), filter scale_vt and hwaccel videotoolbox",
        _FIX_VIDEOTOOLBOX,
    ),
    "hdr": _Feature(
        "route",
        (),
        "one of: libzimg (zscale with tonemap), libplacebo, or VideoToolbox scale_vt on macOS",
        "macOS: brew install ffmpeg gives the scale_vt route; other systems: install an ffmpeg "
        "configured with --enable-libzimg (the zscale route) or --enable-libplacebo",
    ),
}
"""Features :func:`require` knows by name, with what supplies each one and the command that installs it."""

HDR_ROUTES: tuple[str, ...] = ("zscale", "libplacebo", "scale_vt")
"""HDR to SDR routes in the renderer's order of preference (DESIGN.md section 5.7)."""


def _route_present(filters: frozenset[str], hwaccels: frozenset[str], route: str) -> bool:
    if route == "zscale":
        return "zscale" in filters and "tonemap" in filters
    if route == "libplacebo":
        return "libplacebo" in filters
    if route == "scale_vt":
        return "scale_vt" in filters and "videotoolbox" in hwaccels
    return False


def _feature_present(caps: Capabilities, name: str) -> bool:
    feat = FEATURES.get(name)
    if feat is None:
        return (
            name in caps.filters
            or name in caps.encoders
            or name in caps.decoders
            or name in caps.hwaccels
        )
    if feat.kind == "filter":
        return all(n in caps.filters for n in feat.names)
    if feat.kind == "encoder":
        return all(n in caps.encoders for n in feat.names)
    if feat.kind == "decoder":
        return all(n in caps.decoders for n in feat.names)
    if feat.kind == "hwaccel":
        return all(n in caps.hwaccels for n in feat.names)
    if name == "hdr":
        return bool(caps.hdr_routes)
    return name.split(":", 1)[1] in caps.hdr_routes


# ---------------------------------------------------------------- binaries


def set_binaries(
    ffmpeg: str | os.PathLike[str] | None = None, ffprobe: str | os.PathLike[str] | None = None
) -> None:
    """Point cutscene at specific ffmpeg and ffprobe binaries. ``None`` clears a setting."""
    _configured["ffmpeg"] = os.fspath(ffmpeg) if ffmpeg is not None else None
    _configured["ffprobe"] = os.fspath(ffprobe) if ffprobe is not None else None
    reset_cache()


def reset_cache() -> None:
    """Forget cached binary paths and capabilities."""
    _find_binary.cache_clear()
    _capabilities_for.cache_clear()


@functools.lru_cache(maxsize=8)
def _find_binary(name: str, configured: str | None, env_value: str | None) -> str:
    searched: list[str] = []
    for candidate, label in ((configured, "config"), (env_value, f"CUTSCENE_{name.upper()}")):
        if candidate:
            searched.append(f"{label}={candidate}")
            resolved = shutil.which(candidate) if os.sep not in candidate else candidate
            if resolved and os.path.isfile(resolved) and os.access(resolved, os.X_OK):
                return str(Path(resolved).resolve())
            raise FFmpegNotFound(name, searched)
    searched.append("PATH")
    found = shutil.which(name)
    if found:
        return str(Path(found).resolve())
    for d in _FALLBACK_DIRS:
        p = os.path.join(d, name)
        searched.append(d)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return str(Path(p).resolve())
    raise FFmpegNotFound(name, searched)


def ffmpeg_path() -> str:
    """Absolute path of the ffmpeg binary cutscene uses."""
    return _find_binary("ffmpeg", _configured["ffmpeg"], os.environ.get("CUTSCENE_FFMPEG"))


def ffprobe_path() -> str:
    """Absolute path of the ffprobe binary cutscene uses."""
    return _find_binary("ffprobe", _configured["ffprobe"], os.environ.get("CUTSCENE_FFPROBE"))


# ---------------------------------------------------------------- running


_PROGRESS = re.compile(r"^\s*(frame=|size=|video:|\[.*\]\s*(frame|size)=)")


def _useful_tail(stderr: str, n: int = STDERR_TAIL_LINES) -> str:
    lines = []
    for raw in stderr.replace("\r", "\n").splitlines():
        line = raw.rstrip()
        if not line or _PROGRESS.match(line):
            continue
        lines.append(line)
    return "\n".join(lines[-n:])


MUXERS = {
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mov",
    ".m4a": "ipod",
    ".aac": "adts",
    ".mkv": "matroska",
    ".nut": "nut",
    ".wav": "wav",
    ".flac": "flac",
    ".png": "image2",
    ".jpg": "image2",
}
"""The muxer named before an output descriptor, by the suffix of the file it lands at."""

Arg = str | os.PathLike[str]


@dataclass
class _Argv:
    argv: list[str]
    files: list[FileArg]

    @property
    def fds(self) -> tuple[int, ...]:
        return tuple(f.fd for f in self.files)


def _check_args(args: Sequence[Arg], files: Iterable[FileArg] = ()) -> _Argv:
    """Strings for ``args``, with every :class:`FileArg` turned into ``/dev/fd/N`` and collected."""
    if isinstance(args, (str, bytes)):
        raise TypeError("pass ffmpeg arguments as a list of strings, not one string")
    out: list[str] = []
    handed: dict[int, FileArg] = {}

    def hand(arg: FileArg) -> None:
        if arg.fd < 0:
            raise ValueError(f"{arg!r} was closed before ffmpeg started")
        if arg.fd in handed and handed[arg.fd] is not arg:
            raise ValueError(f"two files share descriptor {arg.fd}")
        handed[arg.fd] = arg

    for a in args:
        if isinstance(a, FileArg):
            hand(a)
            if a.writable and not (len(out) >= 2 and out[-2] == "-f"):
                muxer = MUXERS.get(a.suffix)
                if muxer is None:
                    raise ValueError(
                        f"name the muxer with -f before {a!r}: its suffix {a.suffix!r} has no default"
                    )
                out += ["-f", muxer]
            out.append(os.fspath(a))
            continue
        if isinstance(a, os.PathLike):
            a = os.fspath(a)
        if not isinstance(a, str):
            raise TypeError(f"ffmpeg argument {a!r} is {type(a).__name__}, expected str")
        out.append(a)
    for f in files:
        hand(f)
    named: dict[int, int] = {}
    for text in out:
        for fd in fd_paths(text):
            named[fd] = named.get(fd, 0) + 1
    for fd, times in named.items():
        if fd not in handed:
            raise ValueError(f"/dev/fd/{fd} is named but no open file was handed over for it")
        if times > 1:
            raise ValueError(
                f"/dev/fd/{fd} is named {times} times; open the file once for each use, "
                "because the opens share one file offset"
            )
    if any(f.writable for f in handed.values()):
        for i, text in enumerate(out[:-1]):
            if text == "-movflags" and "faststart" in out[i + 1]:
                raise ValueError(
                    "+faststart cannot run on a descriptor output; pass finish=faststart_copy "
                    "to Config.staged_arg instead"
                )
    for f in handed.values():
        if not f.writable:
            f.rewind()
    return _Argv(out, list(handed.values()))


def _in_folder(cwd: int | None) -> Callable[[], None] | None:
    """A function the child runs before ffmpeg starts, entering folder descriptor ``cwd`` (one system call)."""
    if cwd is None:
        return None
    folder = cwd

    def enter() -> None:
        os.fchdir(folder)

    return enter


def _run(
    tool: str,
    argv: list[str],
    *,
    timeout_s: float | None,
    stdin: bytes | None,
    check: bool,
    fds: tuple[int, ...] = (),
    cwd: int | None = None,
) -> FFResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(  # noqa: S603, PLW1509 - argument list, no shell; one fchdir
            argv,
            input=stdin,
            stdin=None if stdin is not None else subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
            pass_fds=fds + ((cwd,) if cwd is not None else ()),
            preexec_fn=_in_folder(cwd),
        )
    except subprocess.TimeoutExpired as exc:
        err = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        raise FFmpegTimeout(tool, argv, err, time.monotonic() - t0, float(timeout_s or 0)) from None
    elapsed = time.monotonic() - t0
    stderr = proc.stderr.decode("utf-8", "replace")
    if check and proc.returncode != 0:
        raise FFmpegError(tool, argv, proc.returncode, stderr, elapsed)
    return FFResult(
        args=argv, returncode=proc.returncode, stderr=stderr, elapsed_s=elapsed, stdout=proc.stdout
    )


def run_ffmpeg(
    args: Sequence[Arg],
    *,
    timeout_s: float | None = None,
    quiet: bool = True,
    stdin: bytes | None = None,
    check: bool = True,
    files: Iterable[FileArg] = (),
    cwd: int | None = None,
) -> FFResult:
    """Run ffmpeg with ``args`` (everything after the binary name).

    ``-hide_banner`` and ``-nostdin`` are added. ``quiet=True`` adds
    ``-loglevel error`` so stderr holds only errors; pass ``quiet=False`` when
    the caller parses filter output such as ``ebur128`` or ``loudnorm``.
    stdout is captured, so ``-f rawvideo -`` style outputs come back in
    :attr:`FFResult.stdout`. A :class:`FileArg` in ``args`` (or in ``files``,
    for one named inside a filter) is handed over by descriptor. ``cwd`` is a
    folder descriptor ffmpeg starts in (:func:`bound_luts`). Raises
    :class:`FFmpegError` on a non-zero exit when ``check`` is true and
    :class:`FFmpegTimeout` past ``timeout_s``.
    """
    argv = [ffmpeg_path(), "-hide_banner"]
    if stdin is None:
        argv.append("-nostdin")
    if quiet:
        argv += ["-loglevel", "error"]
    checked = _check_args(args, files)
    argv += checked.argv
    return _run(
        "ffmpeg", argv, timeout_s=timeout_s, stdin=stdin, check=check, fds=checked.fds, cwd=cwd
    )


def run_ffprobe_json(
    args: Sequence[Arg], *, timeout_s: float | None = 60.0, files: Iterable[FileArg] = ()
) -> dict[str, Any]:
    """Run ffprobe with ``-v error -of json`` plus ``args`` and parse its output."""
    checked = _check_args(args, files)
    argv = [ffprobe_path(), "-hide_banner", "-v", "error", "-of", "json", *checked.argv]
    res = _run("ffprobe", argv, timeout_s=timeout_s, stdin=None, check=True, fds=checked.fds)
    try:
        data = json.loads(res.stdout.decode("utf-8", "replace") or "{}")
    except json.JSONDecodeError as exc:
        raise FFmpegError(
            "ffprobe", argv, 0, f"ffprobe printed output that is not JSON: {exc}", res.elapsed_s
        ) from None
    if not isinstance(data, dict):
        raise FFmpegError("ffprobe", argv, 0, "ffprobe JSON output is not an object", res.elapsed_s)
    return data


def popen_ffmpeg(
    args: Sequence[Arg],
    *,
    stdin_pipe: bool = False,
    stdout_pipe: bool = False,
    quiet: bool = True,
    files: Iterable[FileArg] = (),
    cwd: int | None = None,
) -> subprocess.Popen[bytes]:
    """Start ffmpeg for streaming use: frames piped in, or decoded frames piped out.

    stderr goes to a pipe that nothing reads while the process runs. With
    ``quiet=True`` ffmpeg prints only errors, which for generated media and
    the renderer's own intermediates stay far under the 64 KB pipe buffer; to
    decode untrusted files of any length use :func:`iter_raw_frames`, which
    drains stderr as it goes. The caller owns the process: finish with
    :func:`check_popen`, which waits and turns a failed exit into
    :class:`FFmpegError`, or with :func:`stop_popen` on an error path.
    :class:`FileArg` objects are handed over as for :func:`run_ffmpeg`; the
    caller may close them once this returns.
    """
    argv = [ffmpeg_path(), "-hide_banner"]
    if not stdin_pipe:
        argv.append("-nostdin")
    if quiet:
        argv += ["-loglevel", "error"]
    checked = _check_args(args, files)
    argv += checked.argv
    return subprocess.Popen(  # noqa: S603, PLW1509 - argument list, no shell; one fchdir
        argv,
        stdin=subprocess.PIPE if stdin_pipe else subprocess.DEVNULL,
        stdout=subprocess.PIPE if stdout_pipe else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        pass_fds=checked.fds + ((cwd,) if cwd is not None else ()),
        preexec_fn=_in_folder(cwd),
    )


def check_popen(
    proc: subprocess.Popen[bytes], started: float, timeout_s: float | None = None
) -> FFResult:
    """Wait for a process from :func:`popen_ffmpeg` and raise on failure."""
    argv = [str(a) for a in proc.args] if isinstance(proc.args, list) else [str(proc.args)]
    if proc.stdin is not None and proc.stdin.closed:
        proc.stdin = None
    if proc.stdout is not None and proc.stdout.closed:
        proc.stdout = None
    try:
        _, err_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, err_b = proc.communicate()
        raise FFmpegTimeout(
            "ffmpeg",
            argv,
            err_b.decode("utf-8", "replace"),
            time.monotonic() - started,
            float(timeout_s or 0),
        ) from None
    err = (err_b or b"").decode("utf-8", "replace")
    elapsed = time.monotonic() - started
    if proc.returncode != 0:
        raise FFmpegError("ffmpeg", argv, proc.returncode, err, elapsed)
    return FFResult(args=argv, returncode=0, stderr=err, elapsed_s=elapsed)


# ---------------------------------------------------------------- capabilities


_LIST_LINE = re.compile(r"^\s*([A-Z.|]{2,8})\s+(\S+)\s")


def _parse_codec_list(text: str) -> frozenset[str]:
    """Parse ``-encoders`` or ``-decoders``: six flag columns, then the name."""
    names: set[str] = set()
    started = False
    for line in text.splitlines():
        if line.strip().startswith("------"):
            started = True
            continue
        if not started:
            continue
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[VASDFXB.]{6}", parts[0]):
            names.add(parts[1])
    return frozenset(names)


def _parse_filter_list(text: str) -> frozenset[str]:
    """Parse ``-filters``: flag column, name, ``in->out``, description."""
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "->" in parts[2] and re.fullmatch(r"[TSC.]{2,3}", parts[0]):
            names.add(parts[1])
    return frozenset(names)


def _parse_hwaccels(text: str) -> frozenset[str]:
    out: set[str] = set()
    seen_header = False
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("hardware acceleration methods"):
            seen_header = True
            continue
        if seen_header:
            out.add(s)
    return frozenset(out)


@functools.lru_cache(maxsize=4)
def _capabilities_for(ffmpeg: str, ffprobe: str) -> Capabilities:
    def ask(flag: str) -> str:
        res = _run(
            "ffmpeg",
            [ffmpeg, "-hide_banner", "-nostdin", flag],
            timeout_s=30.0,
            stdin=None,
            check=True,
        )
        return res.stdout.decode("utf-8", "replace") + res.stderr

    version_text = ask("-version")
    first = version_text.splitlines()[0] if version_text else ""
    m = re.match(r"\s*ffmpeg version (\S+)", first)
    version = m.group(1) if m else "unknown"
    conf = ""
    for line in version_text.splitlines():
        if line.startswith("configuration:"):
            conf = line.split(":", 1)[1].strip()
            break
    filters = _parse_filter_list(ask("-filters"))
    encoders = _parse_codec_list(ask("-encoders"))
    decoders = _parse_codec_list(ask("-decoders"))
    hwaccels = _parse_hwaccels(ask("-hwaccels"))
    routes = tuple(r for r in HDR_ROUTES if _route_present(filters, hwaccels, r))
    return Capabilities(
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
        version=version,
        version_line=first.strip(),
        configuration=conf,
        configuration_sha256=hashlib.sha256(conf.encode("utf-8")).hexdigest(),
        filters=filters,
        encoders=encoders,
        decoders=decoders,
        hwaccels=hwaccels,
        hdr_routes=routes,
    )


def capabilities() -> Capabilities:
    """What the selected ffmpeg build offers. Cached; :func:`reset_cache` clears it."""
    return _capabilities_for(ffmpeg_path(), ffprobe_path())


def has(feature: str) -> bool:
    """True when this build has ``feature`` (a name from :data:`FEATURES`, or any filter, codec or hwaccel name)."""
    return _feature_present(capabilities(), feature)


def require(feature: str) -> None:
    """Raise :class:`Unavailable` unless this build has ``feature``.

    ``feature`` is a key of :data:`FEATURES` (``"drawtext"``, ``"zscale"``,
    ``"hdr"``, ``"hdr:scale_vt"``, ``"libx264"``) or any filter, encoder,
    decoder or hwaccel name ffmpeg reports.
    """
    caps = capabilities()
    if _feature_present(caps, feature):
        return
    feat = FEATURES.get(feature)
    if feat is not None:
        provided_by, fix = feat.provided_by, feat.fix
    else:
        provided_by = (
            "an ffmpeg build that lists it under -filters, -encoders, -decoders or -hwaccels"
        )
        fix = f"install an ffmpeg build whose ffmpeg -filters, -encoders, -decoders or -hwaccels lists {feature}"
    detail = f"ffmpeg {caps.version} at {caps.ffmpeg_path}"
    if feature.startswith("hdr"):
        found = ", ".join(caps.hdr_routes) or "none"
        detail += f"; HDR routes found: {found}"
    raise Unavailable(feature, provided_by, detail, fix=fix)


# ---------------------------------------------------------------- renderer helpers


def bitexact_output_args(*, threads: int = 4) -> list[str]:
    """Output options that keep encoded bytes stable for one ffmpeg build.

    Drops encoder and muxer version strings and all metadata, and pins the
    encoder thread count (x264 output is deterministic for a fixed thread
    count, not across thread counts). Put these after the inputs and before
    the output path. Bytes still change across ffmpeg, x264 and zlib versions;
    decoded pixels from a lossless codec (FFV1, PNG) do not.
    """
    if threads < 1:
        raise ValueError("threads must be at least 1")
    return [
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-threads",
        str(threads),
    ]


def count_frames(path: Arg, *, stream: str = "v:0", timeout_s: float | None = 600.0) -> int:
    """Count frames by decoding the whole stream (``ffprobe -count_frames``).

    Container frame counts can be wrong or missing; this number is what a
    player shows.
    """
    with opened(path) as arg:
        data = run_ffprobe_json(
            [
                "-count_frames",
                "-select_streams",
                stream,
                "-show_entries",
                "stream=nb_read_frames",
                arg,
            ],
            timeout_s=timeout_s,
        )
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError(
            "ffprobe", [_shown(path)], 0, f"no stream {stream} in {_shown(path)}", 0.0
        )
    value = streams[0].get("nb_read_frames")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise FFmpegError(
            "ffprobe",
            [_shown(path)],
            0,
            f"ffprobe returned no frame count for stream {stream}",
            0.0,
        ) from None


def framemd5(
    path: Arg,
    *,
    stream: str = "v:0",
    pix_fmt: str | None = None,
    autorotate: bool = False,
    timeout_s: float | None = 600.0,
) -> list[FrameDigest]:
    """MD5 of every decoded frame of one stream, in decode order.

    ``pix_fmt`` converts before hashing (``None`` hashes the decoder's native
    format). ``autorotate`` is off by default so the digests describe the
    stored pixels. Two files with equal digest lists decode to identical
    pixels, whatever their container bytes.
    """
    args: list[Arg] = []
    if not autorotate:
        args.append("-noautorotate")
    args += ["-i", path, "-map", f"0:{stream}", "-fflags", "+bitexact"]
    if pix_fmt:
        args += ["-pix_fmt", pix_fmt]
    args += ["-f", "framemd5", "-"]
    with opened(path) as arg:
        res = run_ffmpeg([arg if a is path else a for a in args], timeout_s=timeout_s)
    out: list[FrameDigest] = []
    for line in res.stdout.decode("utf-8", "replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        out.append(
            FrameDigest(
                stream=int(parts[0]),
                dts=int(parts[1]),
                pts=int(parts[2]),
                duration=int(parts[3]),
                size=int(parts[4]),
                md5=parts[5],
            )
        )
    return out


def framemd5_sha256(path: Arg, *, stream: str = "v:0", pix_fmt: str | None = None) -> str:
    """One sha256 over a stream's framemd5 lines (pts, size and md5 of each frame)."""
    h = hashlib.sha256()
    for d in framemd5(path, stream=stream, pix_fmt=pix_fmt):
        h.update(f"{d.pts},{d.size},{d.md5}\n".encode())
    return h.hexdigest()


@dataclass
class RawFrames:
    """Decoded frames as packed bytes, all ``width`` x ``height`` in ``pix_fmt``."""

    width: int
    height: int
    pix_fmt: str
    frames: list[bytes] = field(default_factory=list)


_BYTES_PER_PIXEL = {"rgb24": 3, "bgr24": 3, "gray": 1, "rgba": 4, "gray16le": 2}


def _raw_args(
    path: Arg,
    width: int,
    height: int,
    *,
    pix_fmt: str,
    vf: str | None,
    start_frame: int,
    max_frames: int | None,
    autorotate: bool,
) -> tuple[list[Arg], int]:
    """The ffmpeg arguments that decode to raw frames, and the bytes in one frame."""
    bpp = _BYTES_PER_PIXEL.get(pix_fmt)
    if bpp is None:
        raise ValueError(f"raw decoding supports {sorted(_BYTES_PER_PIXEL)}, not {pix_fmt}")
    if width < 1 or height < 1:
        raise ValueError(f"frame size must be positive, not {width}x{height}")
    chain = []
    if start_frame > 0:
        chain.append(f"select=gte(n\\,{int(start_frame)})")
    if vf:
        chain.append(vf)
    chain.append(f"scale={int(width)}:{int(height)}:flags=bicubic")
    args: list[Arg] = []
    if not autorotate:
        args.append("-noautorotate")
    args += [
        "-i",
        path,
        "-map",
        "0:v:0",
        "-vf",
        ",".join(chain),
        "-fps_mode",
        "passthrough",
    ]
    if max_frames is not None:
        args += ["-frames:v", str(int(max_frames))]
    args += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    return args, int(width) * int(height) * bpp


def decode_raw(
    path: Arg,
    width: int,
    height: int,
    *,
    pix_fmt: str = "rgb24",
    vf: str | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
    autorotate: bool = True,
    timeout_s: float | None = 300.0,
) -> RawFrames:
    """Decode video frames to packed bytes at ``width`` x ``height``.

    ``vf`` runs before a final ``scale`` to the requested size; it is a filter
    chain the caller builds, never text from an agent or a pack. Frames before
    ``start_frame`` are dropped with ``select``. With ``autorotate`` on (the
    default) frames come out in display orientation. Every frame is held in
    memory (one minute of 30 fps video at 360x640 in ``rgb24`` is 1.24 GB);
    use :func:`iter_raw_frames` for long files or large sizes.
    """
    args, size = _raw_args(
        path,
        width,
        height,
        pix_fmt=pix_fmt,
        vf=vf,
        start_frame=start_frame,
        max_frames=max_frames,
        autorotate=autorotate,
    )
    with opened(path) as arg:
        res = run_ffmpeg([arg if a is path else a for a in args], timeout_s=timeout_s)
    data = res.stdout
    frames = [data[i : i + size] for i in range(0, len(data) - size + 1, size)]
    return RawFrames(width=width, height=height, pix_fmt=pix_fmt, frames=frames)


def iter_raw_frames(
    path: Arg,
    width: int,
    height: int,
    *,
    pix_fmt: str = "rgb24",
    vf: str | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
    autorotate: bool = True,
) -> Iterator[bytes]:
    """Yield decoded frames one at a time, each ``width`` x ``height`` in ``pix_fmt``.

    The arguments mean what they mean for :func:`decode_raw`, and the frames
    are the same bytes, but only one frame is held in memory at a time.
    ffmpeg's stderr goes to a temporary file rather than a pipe, so a file
    that logs thousands of decode errors cannot fill a pipe and stall the
    decode. When the caller stops early (``break``, or the generator is closed
    or collected), ffmpeg is stopped and reaped. A failed decode raises
    :class:`FFmpegError` after the last good frame.
    """
    args, size = _raw_args(
        path,
        width,
        height,
        pix_fmt=pix_fmt,
        vf=vf,
        start_frame=start_frame,
        max_frames=max_frames,
        autorotate=autorotate,
    )
    with opened(path) as arg:
        checked = _check_args([arg if a is path else a for a in args])
        argv = [ffmpeg_path(), "-hide_banner", "-nostdin", "-loglevel", "error", *checked.argv]
        started = time.monotonic()
        proc = subprocess.Popen(  # noqa: S603 - argument list, no shell
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=checked.fds,
        )
    stderr = _Drain(proc.stderr)
    stdout = proc.stdout
    assert stdout is not None
    finished = False
    try:
        while True:
            buf = stdout.read(size)
            if len(buf) < size:
                break
            yield buf
        finished = True
    finally:
        if not finished:
            stop_popen(proc)
            stderr.join()
    stdout.close()
    try:
        returncode = proc.wait(timeout=60.0)
    except subprocess.TimeoutExpired:
        stop_popen(proc)
        raise FFmpegTimeout(
            "ffmpeg", argv, stderr.join(), time.monotonic() - started, 60.0
        ) from None
    text = stderr.join()
    if returncode != 0:
        raise FFmpegError("ffmpeg", argv, returncode, text, time.monotonic() - started)


class _Drain:
    """Read a pipe on a thread so the writer never blocks; keeps the last 64 KB."""

    _KEEP = 64 * 1024

    def __init__(self, pipe: IO[bytes] | None) -> None:
        self._pipe = pipe
        self._chunks: list[bytes] = []
        self._kept = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._pipe is None:
            return
        try:
            for chunk in iter(lambda: self._pipe.read(8192) if self._pipe else b"", b""):
                self._chunks.append(chunk)
                self._kept += len(chunk)
                while self._kept > self._KEEP and len(self._chunks) > 1:
                    self._kept -= len(self._chunks.pop(0))
        except (OSError, ValueError):
            return

    def join(self) -> str:
        self._thread.join(timeout=10.0)
        return b"".join(self._chunks).decode("utf-8", "replace")


@contextlib.contextmanager
def opened(path: Arg) -> Iterator[FileArg]:
    """``path`` as a file to hand ffmpeg or ffprobe by descriptor; closed when the block ends.

    A :class:`FileArg` is used as it is (and left open). A path is opened
    here without following a link at any step
    (:func:`cutscene.safefs.open_arg`), so the program reads the file this
    path names now. A canonical path (what ``Config.resolve_read`` returns)
    is opened exactly as given, and a link swapped into it after the caller
    checked it is refused. A path that still holds links (``/tmp`` on
    macOS, say) is resolved first; checking it against the roots is the
    caller's job, as it was for the name.
    """
    if isinstance(path, FileArg):
        yield path
        return
    given = Path(os.path.abspath(os.fspath(path)))
    real = safefs.canonical(Path(os.path.realpath(given)))
    arg = safefs.open_arg(given if safefs.same_location(real, given) else real, display=str(given))
    try:
        yield arg
    finally:
        arg.close()


_LUT_ENTRY = re.compile(r"lut3d=file=(?P<path>(?:\\.|[^:\\])+):interp=tetrahedral")
_ESCAPED = re.compile(r"\\(.)", flags=re.DOTALL)


def unescape_filter_value(text: str) -> str:
    """A value with both levels of filtergraph escaping removed (the inverse of ``looks.escape_filter_value``)."""
    return _ESCAPED.sub(r"\1", _ESCAPED.sub(r"\1", text))


@dataclass
class LutBinding:
    """A look's filter strings ready to run, and the folder ffmpeg must run in for them."""

    filters: list[str]
    cwd: int | None = None
    """A descriptor for the folder that holds the LUT copies, or None when the chain has no LUT."""


@contextlib.contextmanager
def bound_luts(chain: Sequence[str], config: Any) -> Iterator[LutBinding]:
    """Filter strings whose ``lut3d`` files cannot be swapped between the check and ffmpeg's open.

    ``lut3d`` opens its file by name and picks the format from the name's
    suffix, so it cannot read ``/dev/fd/N``. Each LUT is read here through
    the configuration (``Config.read_bytes``: inside the roots, no link
    followed, one hard link) and copied with ``O_EXCL`` into a
    :class:`cutscene.safefs.PrivateDir`: a fresh 0700 folder in the system's
    temporary folder, outside every folder a tool writes, which no tool call
    can name or plant a link in. The folder is then made read-only, the
    filter names each copy relative to it, and the runner starts ffmpeg
    inside it through a descriptor (``cwd``), so no link or moved folder on
    the way can change the file read. When the block ends without an error
    the folder and every copy must still be the ones made (same inode, a
    regular file with one link), or the call is refused; the folder is
    deleted either way with a walk that follows no link. With no
    configuration (``config`` None) the strings are returned unchanged, as
    before this check existed.
    """
    if config is None or not any(_LUT_ENTRY.fullmatch(entry) for entry in chain):
        yield LutBinding(list(chain))
        return
    log = safefs.WriteLog()
    private = safefs.PrivateDir("looks", avoid=config.write_roots())
    folder = private.path
    out: list[str] = []
    made: dict[str, tuple[int, int]] = {}
    fd: int | None = None
    try:
        for index, entry in enumerate(chain):
            match = _LUT_ENTRY.fullmatch(entry)
            if match is None:
                out.append(entry)
                continue
            source = Path(unescape_filter_value(match.group("path")))
            name = f"lut{index:02d}.cube"
            data = config.read_bytes(source, builtin_packs=True)
            with safefs.open_write(folder / name, overwrite=False, log=log) as handle:
                handle.write(data)
            st = os.lstat(folder / name)
            made[name] = (st.st_dev, st.st_ino)
            out.append(f"lut3d=file={name}:interp=tetrahedral")
        fd = safefs.open_folder(folder)
        os.fchmod(fd, 0o500)
        yield LutBinding(out, fd)
        changed = [name for name, ident in made.items() if not _same_copy(folder / name, ident)]
        if changed or not private.same_folder():
            raise errors.Refused(
                f"the LUT copies ffmpeg read were replaced while it ran ({', '.join(changed) or 'the folder'})",
                code="link_in_the_way",
                fix="run the render again; nothing else may write into cutscene's temporary folders",
            )
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o700)
            os.close(fd)
        private.remove()


def _same_copy(path: Path, ident: tuple[int, int]) -> bool:
    """True when ``path`` is still the regular file with one link that was written."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and (st.st_dev, st.st_ino) == ident


def _shown(path: Arg) -> str:
    return path.display if isinstance(path, FileArg) else os.fspath(path)


# ---------------------------------------------------------------- faststart


_CONTAINERS = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl"})


def _boxes(data: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int, int]]:
    """``(type, start, header size, total size)`` of each box in ``data[start:end]``."""
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", data[pos : pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            raise ValueError(f"box {kind!r} at {pos} runs past its parent")
        yield kind, pos, header, size
        pos += size


def _shift_offsets(moov: bytearray, delta: int) -> None:
    """Add ``delta`` to every chunk offset (``stco`` and ``co64``) inside ``moov``, in place."""

    def walk(start: int, end: int) -> None:
        for kind, pos, header, size in _boxes(bytes(moov), start, end):
            body = pos + header
            if kind in _CONTAINERS:
                walk(body, pos + size)
            elif kind in (b"stco", b"co64"):
                count = struct.unpack(">I", moov[body + 4 : body + 8])[0]
                width, fmt = (4, ">I") if kind == b"stco" else (8, ">Q")
                for i in range(count):
                    at = body + 8 + i * width
                    value = struct.unpack(fmt, moov[at : at + width])[0] + delta
                    if kind == b"stco" and value >= 1 << 32:
                        raise ValueError("a chunk offset passes 4 GB after the index moves")
                    moov[at : at + width] = struct.pack(fmt, value)

    _, _, header, size = next(_boxes(bytes(moov), 0, len(moov)))
    walk(header, size)


def faststart_copy(source: IO[bytes], target: IO[bytes]) -> None:
    """Copy an MP4 or MOV from ``source`` to ``target`` with its ``moov`` box moved before the media data.

    The step ffmpeg's ``-movflags +faststart`` does, done here for an output
    ffmpeg wrote through a descriptor: the boxes before the first ``mdat``
    are copied, then ``moov`` with every chunk offset moved by its own size,
    then the remaining boxes in order. A file whose ``moov`` already comes
    first is copied unchanged. Raises ``ValueError`` for a file that is not
    a plain MP4 (no ``moov``, no ``mdat``, or a box that runs past the end).
    """
    data = source.read()
    top = list(_boxes(data, 0, len(data)))
    kinds = [kind for kind, *_ in top]
    if b"moov" not in kinds or b"mdat" not in kinds:
        raise ValueError("the file has no moov or no mdat box")
    moov_at = kinds.index(b"moov")
    first_mdat = kinds.index(b"mdat")
    if moov_at < first_mdat:
        target.write(data)
        return
    _, moov_pos, _, moov_size = top[moov_at]
    moov = bytearray(data[moov_pos : moov_pos + moov_size])
    _shift_offsets(moov, moov_size)
    for index, (_, pos, _, size) in enumerate(top):
        if index == first_mdat:
            target.write(moov)
        if index != moov_at:
            target.write(data[pos : pos + size])


def stop_popen(proc: subprocess.Popen[bytes]) -> None:
    """Kill a process from :func:`popen_ffmpeg` if it still runs, reap it and close its pipes.

    Call it on every error path that leaves a started process behind, so no
    ffmpeg is left blocked on a full pipe.
    """
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None and not pipe.closed:
            try:
                pipe.close()
            except OSError:
                pass

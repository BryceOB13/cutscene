"""Configuration lookup, allowed roots and symlink-safe path resolution.

Lookup order, first match wins:

1. an explicit path (``cutscene --config PATH``, or ``load_config(path)``),
2. the ``CUTSCENE_CONFIG`` environment variable,
3. ``./cutscene.toml`` in the working directory,
4. defaults: the working directory is the one footage root, ``./out`` is the
   output root, packs are looked up in ``./local/packs`` then ``./packs``.

A config file::

    [roots]
    footage = ["footage"]          # read-only; any number of folders
    output = "out"                 # the one writable folder
    packs = ["local/packs", "packs"]

    [cache]
    dir = "out/.cache"             # default: <output>/.cache

    [ffmpeg]
    ffmpeg = "/opt/homebrew/bin/ffmpeg"
    ffprobe = "/opt/homebrew/bin/ffprobe"

    [chrome]
    path = "/usr/bin/chromium"

    [asr]
    engine = "faster-whisper"
    model = "large-v3-turbo"

    [run]
    profile = "quality"            # lean, quality or max (or token_min, quality_max, token_max)

    [budget]
    total_tokens = 2000000         # a run's token budget; none by default

    [reference]
    ytdlp = "/usr/local/bin/yt-dlp"  # the person's own yt-dlp; default: the one on PATH
    max_height = 720
    max_seconds = 60

Relative paths in the file resolve against the file's folder. The
``CUTSCENE_CACHE_DIR`` environment variable overrides the cache folder. The
profile is ``[run] profile`` when the file sets it, else ``CUTSCENE_PROFILE``,
else ``quality``.

The MCP server and the benchmark do not use the defaults. They build a
configuration from explicit roots with :func:`explicit_config` (``cutscene mcp
--root DIR --out DIR``). With no roots given, every path is refused and the
message names the flag to add.

Path policy. Every path a tool receives goes through :meth:`Config.resolve_read`
or :meth:`Config.resolve_write`. Both expand ``~``, resolve symlinks and ``..``
first, take the spelling the file system stores (case and Unicode form on
macOS), and then test the real path against the roots, so a link inside a root
that points outside it is refused. Reads are allowed inside the footage roots,
the pack folders, the output root and the cache folder. Writes are allowed
inside the output root and the cache folder only. A path outside the roots
raises :class:`cutscene.errors.PathRefused`. cutscene's own data folders
(schemas, prices, tasks, examples) are not read roots: modules that need them
call :func:`data_dir`, and a caller-supplied path never reaches a task's
reference solution.

Each root's real path is pinned when the configuration is built. A root that
is later replaced by a link (an output folder, or a ``.cache`` folder planted
before first use) no longer matches its pin, so every path under it is
refused with code ``link_in_the_way``, and the refusal names the root. The
default cache, ``<output>/.cache``, is pinned as a plain folder inside the
output root and must never be a link.

Every refusal fits the 500-token budget of an envelope that is not ``ok``: a
caller's path is cut in the middle by characters and by estimated tokens, and
a refusal names only the roots that fit. When roots are left out, all of them
are written to ``<cache>/config/<key>.roots.json`` and the refusal's
``detail`` names that file. A broken config file is reported before any root
exists, so its error names the first problems and counts the rest.

Resolution answers where a path leads at the moment it is asked. Opening the
file is a second step, and a link swapped in between could redirect it. The
``Config`` file methods close that gap: :meth:`Config.read_bytes`,
:meth:`Config.open_read`, :meth:`Config.write_bytes`, :meth:`Config.write_text`,
:meth:`Config.open_write`, :meth:`Config.staged_output`,
:meth:`Config.make_dirs`, :meth:`Config.work_dir`, :meth:`Config.remove`,
:meth:`Config.remove_tree`, :meth:`Config.write_manifest` and
:meth:`Config.clear_written` resolve the path and then reach it through
:mod:`cutscene.safefs`, which never follows a link and writes by renaming a
fresh temporary file. A path that must go to another program by name (ffmpeg)
goes through :meth:`Config.recheck` immediately before the call. A run deletes
only files it created, recorded in a :class:`cutscene.safefs.WriteLog`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import stat
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from cutscene import safefs
from cutscene.errors import CutsceneError, InvalidInput, NotFound, PathRefused, Refused, ToolError
from cutscene.safefs import ClearResult, WriteLog, short_path
from cutscene.schemas.cost import DEFAULT_PROFILE, PROFILE_NAMES, Profile
from cutscene.tokens import estimate_tokens

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

__all__ = [
    "CACHE_KEY_LENGTH",
    "CONFIG_FILENAME",
    "DATA_NAMES",
    "ENV_CACHE_DIR",
    "ENV_CONFIG",
    "ENV_PROFILE",
    "ROOTS_LISTED",
    "ClearResult",
    "Config",
    "ReferenceSettings",
    "WriteLog",
    "cache_key",
    "data_dir",
    "default_config",
    "explicit_config",
    "load_config",
    "user_cache_dir",
]

ENV_CONFIG = "CUTSCENE_CONFIG"
ENV_CACHE_DIR = "CUTSCENE_CACHE_DIR"
ENV_PROFILE = "CUTSCENE_PROFILE"
CONFIG_FILENAME = "cutscene.toml"

DATA_NAMES: tuple[str, ...] = ("schema", "prices", "packs", "tasks", "examples")
"""Top-level data folders that ship inside the wheel under ``cutscene/_data``."""

CACHE_KEY_LENGTH = 16
"""Hex characters in a cache key. Short on purpose: cache paths appear in tool results, and a 32-character hex name costs an agent about twice the tokens of a 16-character one."""

_MANIFEST_KEY_BYTES = 32
"""Length of the secret in ``<cache>/manifest/key`` that signs output-folder manifests."""
ROOTS_LISTED = 20
"""Roots named in a refusal's details at most; the rest are counted (``LINE_LIMIT`` of section 2)."""

PATH_SHOWN = 160
"""Characters of a caller's path shown in an error message; longer paths are cut in the middle."""

PATH_TOKENS = 80
"""Estimated tokens of a caller's path shown in an error message. A path in another script costs about a token a character, so 160 characters can be 160 tokens; this cuts it further."""

ROOT_SHOWN = 80
"""Characters of one root named in a refusal."""

ROOT_TOKENS = 40
"""Estimated tokens of one root named in a refusal."""

ROOTS_TOKENS = 120
"""Estimated tokens of all the roots named in one refusal. With the path shown twice, the fix and the envelope, a refusal stays inside the 500-token budget for an envelope that is not ``ok`` (section 2)."""

PROBLEMS_LISTED = 8
"""Problems with a config file named in its error, at most; the rest are counted."""

PROBLEM_SHOWN = 120
"""Characters of one config-file problem named in its error."""

PROBLEMS_TOKENS = 160
"""Estimated tokens of all the config-file problems named in one error."""

PathLike = str | os.PathLike[str]


def _cut(text: object, chars: int = PATH_SHOWN, tokens: int = PATH_TOKENS) -> str:
    """``text`` cut in the middle to at most ``chars`` characters and about ``tokens`` estimated tokens."""
    full = os.fspath(text) if isinstance(text, (str, os.PathLike)) else str(text)
    value = short_path(full, chars)
    limit = len(value)
    while estimate_tokens(value) > tokens and limit > 12:
        limit = max(12, limit * 3 // 4)
        value = short_path(full, limit)
    return value


def _capped(
    items: Sequence[str], *, count: int, each_chars: int, each_tokens: int, total_tokens: int
) -> tuple[list[str], int]:
    """The first ``items`` that fit: at most ``count``, each cut, all within ``total_tokens``. Returns them and how many were left out."""
    shown: list[str] = []
    used = 0
    for item in items:
        text = _cut(item, each_chars, each_tokens)
        cost = estimate_tokens(text) + 1
        if len(shown) >= count or used + cost > total_tokens:
            break
        shown.append(text)
        used += cost
    return shown, len(items) - len(shown)


def data_dir(name: str) -> Path:
    """Folder of one of cutscene's own data sets: schema, prices, packs, tasks or examples.

    In a source checkout this is the top-level folder of that name. In an
    installed wheel it is ``cutscene/_data/<name>``. The folder may be missing
    when that data set has not been built; callers check ``is_dir()``.
    """
    if name not in DATA_NAMES:
        raise ValueError(f"data_dir name must be one of {DATA_NAMES}, not {name!r}")
    package = Path(__file__).resolve().parent
    checkout = package.parents[1]
    if (checkout / "pyproject.toml").is_file() and (checkout / name).is_dir():
        return checkout / name
    return package / "_data" / name


class _Roots(BaseModel):
    model_config = ConfigDict(extra="forbid")

    footage: list[str] = Field(default_factory=lambda: ["."])
    output: str = "out"
    packs: list[str] = Field(default_factory=lambda: ["local/packs", "packs"])


class _Cache(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dir: str | None = None


class _Ffmpeg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ffmpeg: str | None = None
    ffprobe: str | None = None


class _Chrome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str | None = None


class _Asr(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: str | None = None
    model: str | None = None


class _Run(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str | None = None


class _Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_tokens: int | None = Field(default=None, gt=0)


class ReferenceSettings(BaseModel):
    """The ``[reference]`` table: the person's own yt-dlp and the limits of a reference analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ytdlp: Path | None = Field(
        default=None,
        description="The yt-dlp binary the person installed. None: the one on PATH.",
    )
    max_height: int = Field(
        default=720, ge=144, le=4320, description="Tallest picture a fetch asks for, in pixels."
    )
    max_seconds: int = Field(
        default=60,
        ge=1,
        le=3600,
        description="Longest span of a reference that is analyzed, in seconds.",
    )


class _Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ytdlp: str | None = None
    max_height: int = Field(default=720, ge=144, le=4320)
    max_seconds: int = Field(default=60, ge=1, le=3600)


class _ConfigFile(BaseModel):
    """The shape of ``cutscene.toml``. Unknown tables and keys are errors."""

    model_config = ConfigDict(extra="forbid")

    roots: _Roots = Field(default_factory=_Roots)
    cache: _Cache = Field(default_factory=_Cache)
    ffmpeg: _Ffmpeg = Field(default_factory=_Ffmpeg)
    chrome: _Chrome = Field(default_factory=_Chrome)
    asr: _Asr = Field(default_factory=_Asr)
    run: _Run = Field(default_factory=_Run)
    budget: _Budget = Field(default_factory=_Budget)
    reference: _Reference = Field(default_factory=_Reference)


def _profile(text: str | None, origin: str) -> Profile | None:
    """The canonical profile for one of its six spellings, ``None`` for an empty value."""
    if text is None or not str(text).strip():
        return None
    key = str(text).strip().lower()
    if key in PROFILE_NAMES:
        return PROFILE_NAMES[key]
    raise InvalidInput(
        f"{origin} names an unknown profile {_cut(str(text), 40, 20)!r}",
        fix="use lean, quality or max (or token_min, quality_max, token_max)",
    )


def _absolute(path: PathLike, base: Path) -> Path:
    text = os.fspath(path)
    if "\x00" in text:
        raise PathRefused("the path contains a NUL byte", fix="pass a plain file path")
    if not text.strip():
        raise InvalidInput("the path is empty", fix="pass a file or folder path")
    p = Path(text).expanduser()
    return p if p.is_absolute() else base / p


def _real(path: Path) -> Path:
    """Resolve symlinks and take the stored spelling. Components that do not exist yet are kept as written."""
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError):  # a symlink loop raises RuntimeError before 3.13
        raise PathRefused(
            f"{_cut(path)} cannot be resolved: it passes through a symlink loop",
            fix="remove the symlink loop",
            details={"path": _cut(path)},
        ) from None
    return safefs.canonical(resolved)


_within = safefs.inside


@dataclass(frozen=True)
class _Pins:
    """The real paths of the roots, taken once when the configuration was built."""

    key: tuple[Any, ...]
    read: tuple[Path, ...]
    write: tuple[Path, ...]
    builtin_packs: Path
    pairs: tuple[tuple[Path, Path], ...]
    """Each configured root with its pin, in the order of :meth:`Config.read_roots`."""


def _real_or_same(path: Path) -> Path:
    try:
        return _real(path)
    except PathRefused:
        return path


_pin = _real_or_same


def user_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    """The per-user cache folder used when no output root is configured: ``$XDG_CACHE_HOME/cutscene`` or ``~/.cache/cutscene``."""
    environ = os.environ if env is None else env
    base = environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "cutscene"


class Config(BaseModel):
    """Resolved configuration: where cutscene may read, where it may write, and its cache.

    All paths are absolute. Build one with :func:`load_config` or
    :func:`default_config`; tests build one directly from temporary folders.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Path | None = Field(
        default=None, description="The config file this was loaded from, or None for defaults."
    )
    base_dir: Path = Field(
        description="Folder that relative paths in tool inputs and edit lists resolve against."
    )
    footage_roots: tuple[Path, ...] = Field(
        description="Read-only folders that hold footage, photos and music. Empty: every read outside the output root, the packs and the cache is refused."
    )
    output_root: Path | None = Field(
        description="The one folder tools may write renders, exports and reports into. None: every write outside the cache is refused."
    )
    cache_dir: Path = Field(
        description="Folder for proxies, transcripts, contact sheets and other derived files."
    )
    pack_dirs: tuple[Path, ...] = Field(
        description="Folders searched, in order, for a context pack by name."
    )
    ffmpeg: str | None = Field(
        default=None, description="ffmpeg binary to use instead of the one on PATH."
    )
    ffprobe: str | None = Field(
        default=None, description="ffprobe binary to use instead of the one on PATH."
    )
    chrome: str | None = Field(
        default=None, description="Chrome or Chromium binary for HTML templates."
    )
    asr_engine: str | None = Field(default=None, description="Speech recognition engine to prefer.")
    asr_model: str | None = Field(default=None, description="Speech recognition model to prefer.")
    profile: Profile = Field(
        default=DEFAULT_PROFILE,
        description="The run profile, chosen once at start: token_min, quality_max (default) or token_max.",
    )
    budget_tokens: int | None = Field(
        default=None,
        gt=0,
        description="A run's token budget from [budget] total_tokens. None: no budget.",
    )
    reference: ReferenceSettings = Field(
        default_factory=ReferenceSettings,
        description="The [reference] table: yt-dlp and the limits of a reference analysis.",
    )

    _pins: _Pins | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any, /) -> None:
        self._pinned()

    # ------------------------------------------------------------ roots

    def read_roots(self) -> tuple[Path, ...]:
        """Every folder a tool may read from, in the order they are tested."""
        seen: list[Path] = []
        candidates = (*self.footage_roots, *self.pack_dirs, self.output_root, self.cache_dir)
        for root in candidates:
            if root is not None and root not in seen:
                seen.append(root)
        return tuple(seen)

    def write_roots(self) -> tuple[Path, ...]:
        """Every folder a tool may write into: the output root (when there is one) and the cache."""
        if self.output_root is None:
            return (self.cache_dir,)
        return (self.output_root, self.cache_dir)

    def pack_search_dirs(self) -> tuple[Path, ...]:
        """Folders searched for a pack by name, in order.

        The configured pack folders, then ``<output root>/packs`` (where a
        session pack lands), then the packs that ship with cutscene.
        """
        found: list[Path] = list(self.pack_dirs)
        if self.output_root is not None and self.output_root / "packs" not in found:
            found.append(self.output_root / "packs")
        builtin = data_dir("packs")
        if builtin not in found:
            found.append(builtin)
        return tuple(found)

    def _cache_is_derived(self) -> bool:
        return self.output_root is not None and self.cache_dir == self.output_root / ".cache"

    def _pinned(self) -> _Pins:
        """The roots' real paths as they were when this configuration was built.

        A copy made with ``model_copy`` and new roots pins its own on first use.
        The default cache (``<output>/.cache``) is pinned as a plain child of
        the pinned output root, so a link planted there is never followed.
        """
        key = (self.footage_roots, self.pack_dirs, self.output_root, self.cache_dir)
        pins = self._pins
        if pins is not None and pins.key == key:
            return pins
        output_pin = _pin(self.output_root) if self.output_root is not None else None
        if output_pin is not None and self._cache_is_derived():
            cache_pin = output_pin / ".cache"
        else:
            cache_pin = _pin(self.cache_dir)
        read: list[Path] = []
        pairs: list[tuple[Path, Path]] = []
        for root in self.read_roots():
            if root == self.cache_dir:
                pin = cache_pin
            elif root == self.output_root and output_pin is not None:
                pin = output_pin
            else:
                pin = _pin(root)
            pairs.append((root, pin))
            if pin not in read:
                read.append(pin)
        write = (cache_pin,) if output_pin is None else (output_pin, cache_pin)
        pins = _Pins(
            key=key,
            read=tuple(read),
            write=write,
            builtin_packs=_pin(data_dir("packs")),
            pairs=tuple(pairs),
        )
        self._pins = pins
        return pins

    def with_roots(self, footage_roots: Sequence[PathLike], output_root: PathLike | None) -> Config:
        """A copy with the roots replaced, as ``--root`` and ``--out`` do.

        Relative paths resolve against ``base_dir`` and ``~`` is expanded. The
        cache moves to ``<output_root>/.cache`` unless it was set outside the
        old output root (by ``[cache] dir`` or ``CUTSCENE_CACHE_DIR``). The new
        roots are pinned here.
        """
        new_out = _absolute(output_root, self.base_dir) if output_root is not None else None
        default_cache = self.output_root / ".cache" if self.output_root else None
        if self.cache_dir == default_cache or default_cache is None:
            cache = new_out / ".cache" if new_out is not None else self.cache_dir
        else:
            cache = self.cache_dir
        copy = self.model_copy(
            update={
                "footage_roots": tuple(_absolute(p, self.base_dir) for p in footage_roots),
                "output_root": new_out,
                "cache_dir": cache,
            }
        )
        copy._pinned()
        return copy

    def _inside_any(self, real: Path, pins: Sequence[Path]) -> bool:
        return self._rebased(real, pins) is not None

    @staticmethod
    def _rebased(real: Path, pins: Sequence[Path]) -> Path | None:
        """``real`` with its root part spelled as the root's pin, or None when it is under no pin.

        On a volume that ignores case, ``OUT/x`` is inside the root ``out``; the
        result is ``out/x``, so a folder created for it takes the root's spelling.
        """
        for pin in pins:
            if real == pin or pin in real.parents:
                return real
        for pin in pins:
            if _within(real, pin):
                return pin.joinpath(*real.parts[len(pin.parts) :])
        return None

    def can_read(self, path: PathLike) -> bool:
        """True when ``path`` resolves inside a read root. Does not test existence."""
        try:
            real = _real(_absolute(path, self.base_dir))
        except (PathRefused, InvalidInput):
            return False
        return self._inside_any(real, self._pinned().read)

    def can_write(self, path: PathLike) -> bool:
        """True when ``path`` resolves inside the output root or the cache."""
        try:
            real = _real(_absolute(path, self.base_dir))
        except (PathRefused, InvalidInput):
            return False
        return self._inside_any(real, self._pinned().write)

    # ------------------------------------------------------------ resolution

    def resolve_read(
        self,
        path: PathLike,
        *,
        must_exist: bool = True,
        kind: Literal["any", "file", "dir"] = "any",
        builtin_packs: bool = False,
    ) -> Path:
        """Return the real path of a file or folder a tool may read.

        Relative paths resolve against ``base_dir``. Symlinks are resolved and
        the stored spelling taken before the root test. Raises
        :class:`PathRefused` when the real path is outside every read root, and
        :class:`NotFound` when ``must_exist`` is true and nothing is there (or
        it is the wrong kind). ``builtin_packs`` also allows the packs that
        ship with cutscene (M10's pack lookup); no other data folder is ever
        readable this way.

        A regular file with more than one hard link is refused (code
        ``link_in_the_way``): its other name may lie outside every root, and
        anyone who can read a file can make a hard link to it inside a root.
        The packs that ship with cutscene are exempt, because package
        installers hard-link installed files.
        """
        shown = _cut(path)
        given = _absolute(path, self.base_dir)
        real = _real(given)
        pins = self._pinned()
        allowed = pins.read + ((pins.builtin_packs,) if builtin_packs else ())
        rebased = self._rebased(real, allowed)
        if rebased is None:
            self._refuse_if_root_moved(given, shown, write=False)
            if not self.footage_roots:
                raise PathRefused(
                    f"{shown} is refused: no footage root is configured",
                    code="no_roots",
                    fix="start the server with --root <folder> (repeatable) and --out <folder>, "
                    "or list folders under [roots] footage in cutscene.toml",
                    details={"path": shown, "roots": []},
                )
            details: dict[str, Any] = {"path": shown, **self._roots_details()}
            raise PathRefused(
                f"{shown} resolves outside the allowed roots",
                fix="use a path inside a footage root, a pack folder or the output root, "
                "or add the folder with --root or under [roots] footage in cutscene.toml",
                details=details,
            )
        real = rebased
        if must_exist:
            if not os.path.exists(real):
                raise NotFound(f"{shown} does not exist", details={"path": shown})
            if kind == "file" and not os.path.isfile(real):
                raise NotFound(f"{shown} is not a file", details={"path": shown})
            if kind == "dir" and not os.path.isdir(real):
                raise NotFound(f"{shown} is not a folder", details={"path": shown})
        if not self._shipped(real, pins.builtin_packs):
            try:
                st = os.lstat(real)
            except OSError:
                st = None
            if st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
                raise safefs.hard_link_refusal(shown, st.st_nlink)
        return real

    @staticmethod
    def _shipped(real: Path, builtin_packs: Path) -> bool:
        """True for a file in the packs that ship with cutscene, which installers may hard-link."""
        return real == builtin_packs or builtin_packs in real.parents

    def resolve_write(self, path: PathLike) -> Path:
        """Return the real path of a file or folder a tool may write.

        Relative paths resolve against ``base_dir``. Symlinks in the existing
        part of the path are resolved before the root test, so a link inside
        the output root that points elsewhere is refused. Nothing is created.
        Raises :class:`PathRefused` outside the output root and the cache.
        """
        shown = _cut(path)
        given = _absolute(path, self.base_dir)
        rebased = self._rebased(_real(given), self._pinned().write)
        if rebased is None:
            self._refuse_if_root_moved(given, shown, write=True)
            if self.output_root is None:
                raise PathRefused(
                    f"{shown} is refused: no output root is configured",
                    code="no_output_root",
                    fix="start the server with --out <folder>, or set [roots] output in cutscene.toml",
                    details={"path": shown, "output_root": None},
                )
            out = _cut(self.display_path(self.output_root), ROOT_SHOWN, ROOT_TOKENS)
            raise PathRefused(
                f"{shown} is outside the writable output root",
                fix="write under the output root, "
                "or set the output root with --out or [roots] output in cutscene.toml",
                details={"path": shown, "output_root": out},
            )
        return rebased

    def _refuse_if_root_moved(self, given: Path, shown: str, *, write: bool) -> None:
        """Raise a clear refusal when ``given`` lies under a root that no longer leads to its pin.

        A root replaced by a link after the configuration was built (an output
        folder, or a ``.cache`` planted before first use) refuses every path
        under it. Saying which root moved tells the caller what to remove,
        where "outside the roots" would only puzzle them.
        """
        lexical = Path(os.path.normpath(given))
        writable = self.write_roots()
        for root, pin in self._pinned().pairs:
            if write and root not in writable:
                continue
            plain = Path(os.path.normpath(root))
            if lexical != plain and plain not in lexical.parents:
                continue
            try:
                now: Path | None = _real(plain)
            except PathRefused:
                now = None
            if now is not None and safefs.same_location(now, pin):
                continue
            where = _cut(self.display_path(root), ROOT_SHOWN, ROOT_TOKENS)
            raise PathRefused(
                f"{shown} is refused: the root {where} has been replaced by a link "
                "since cutscene started, and cutscene does not follow links at its roots",
                code="link_in_the_way",
                fix="delete that link (cutscene creates its output and cache folders itself), "
                "or start cutscene again with the folder the link leads to as a root",
                details={"path": shown, "root": where},
            )

    def _roots_details(self) -> dict[str, Any]:
        """The read roots for a refusal's details, capped to fit the error budget.

        When some are left out, every root is written to a detail file in the
        cache (best effort) and its path is given as ``detail``.
        """
        roots = self.read_roots()
        shown, left_out = _capped(
            [self.display_path(r) for r in roots],
            count=ROOTS_LISTED,
            each_chars=ROOT_SHOWN,
            each_tokens=ROOT_TOKENS,
            total_tokens=ROOTS_TOKENS,
        )
        details: dict[str, Any] = {"roots": shown}
        if left_out:
            details["roots_left_out"] = left_out
            detail = self._write_roots_detail()
            if detail is not None:
                details["detail"] = detail
        return details

    def _write_roots_detail(self) -> str | None:
        """Write every read and write root to ``<cache>/config/<key>.roots.json``; its display path, or None when it cannot be written."""
        body = {
            "read_roots": [os.fspath(r) for r in self.read_roots()],
            "write_roots": [os.fspath(r) for r in self.write_roots()],
        }
        text = json.dumps(body, indent=1, ensure_ascii=False) + "\n"
        try:
            path = self.cache_path("config", cache_key("roots", text), ".roots.json")
            self.write_text(path, text)
        except (CutsceneError, OSError, ValueError):
            return None
        return _cut(self.display_path(path), ROOT_SHOWN, ROOT_TOKENS)

    def recheck(self, real: Path, *, write: bool = False) -> Path:
        """Resolve ``real`` again and refuse if it no longer leads to itself.

        Call this immediately before handing a path to another program by name
        (ffmpeg, ffprobe, Chrome, node), which opens it later and follows links.
        ``real`` is a path ``resolve_read`` or ``resolve_write`` returned. If a
        component was replaced by a link since then, the path now resolves
        somewhere else and the call is refused.
        """
        again = self.resolve_write(real) if write else self.resolve_read(real, must_exist=False)
        if not safefs.same_location(again, real):
            shown = _cut(real)
            raise PathRefused(
                f"{shown} changed after it was checked: it now leads elsewhere",
                code="path_outside_roots",
                fix="keep links out of the footage and output folders while a tool runs",
                details={"path": shown},
            )
        return again

    def display_path(self, path: PathLike) -> str:
        """A path as tools print it: relative to ``base_dir`` when inside it, else absolute.

        Tool results use this for every path, so results and transcripts do not
        carry home-folder prefixes when the work happens inside the project.
        """
        p = Path(os.fspath(path))
        if not p.is_absolute():
            return p.as_posix()
        for base in (self.base_dir, _real_or_same(self.base_dir)):
            try:
                return p.relative_to(base).as_posix() or "."
            except ValueError:
                continue
        try:
            return _real_or_same(p).relative_to(_real_or_same(self.base_dir)).as_posix() or "."
        except ValueError:
            return p.as_posix()

    # ------------------------------------------------------------ files

    def _write_target(self, path: PathLike) -> Path:
        """The real path to write ``path`` at; refused when the name itself is a link."""
        given = _absolute(path, self.base_dir)
        real = self.resolve_write(given)
        if os.path.islink(given) or os.path.islink(real):
            shown = _cut(path)
            raise PathRefused(
                f"{shown} is a symbolic link; cutscene does not write through links",
                code="link_in_the_way",
                fix="delete the link, then run again",
                details={"path": shown},
            )
        return real

    def make_dirs(self, path: PathLike, *, log: WriteLog | None = None) -> Path:
        """Create a folder (and missing parents) inside the write roots. Returns its real path.

        Each folder on the way is opened without following links, so a link
        planted after the check is refused, not followed. Folders created are
        recorded in ``log``.
        """
        real = self.resolve_write(path)
        safefs.make_dirs(real, log=log)
        return real

    def make_link(self, link: PathLike, target: PathLike, *, log: WriteLog | None = None) -> Path:
        """Create symbolic link ``link`` (inside the write roots) to ``target`` (inside the read roots).

        For exports that point at footage instead of copying it (a Remotion
        project's ``public/`` folder). Nothing may be at ``link`` already
        (code ``exists``); clear what an earlier export made with
        :meth:`clear_written`. The link is recorded in ``log``, so the next
        run's :meth:`clear_written` removes it and only it. Returns the link's
        real location.
        """
        real_target = self.resolve_read(target)
        entry = self._entry(link)
        safefs.make_link(entry, os.fspath(real_target), log=log, display=self.display_path(entry))
        return entry

    def work_dir(self, namespace: str, log: WriteLog) -> Path:
        """A fresh, empty folder under ``<cache>/<namespace>/`` that belongs to this run.

        Its name is unguessable and it is recorded in ``log``, so
        :meth:`remove_tree` may delete it and everything the run put in it.
        """
        parent = self._cache_folder(namespace)
        return safefs.make_fresh_dir(parent, "work", log)

    def write_bytes(
        self,
        path: PathLike,
        data: bytes,
        *,
        overwrite: bool = True,
        log: WriteLog | None = None,
    ) -> Path:
        """Write ``data`` to ``path`` inside the write roots, by temporary file and rename.

        Refused when the path resolves outside the output root and the cache,
        when the name is a symbolic link or has more than one hard link, and
        (code ``exists``) when it exists and ``overwrite`` is false. Returns the
        real path written.
        """
        real = self._write_target(path)
        with safefs.open_write(
            real, overwrite=overwrite, log=log, display=self.display_path(real)
        ) as handle:
            handle.write(data)
        return real

    def write_text(
        self,
        path: PathLike,
        text: str,
        *,
        overwrite: bool = True,
        log: WriteLog | None = None,
        encoding: str = "utf-8",
    ) -> Path:
        """:meth:`write_bytes` for text."""
        return self.write_bytes(path, text.encode(encoding), overwrite=overwrite, log=log)

    @contextlib.contextmanager
    def open_write(
        self,
        path: PathLike,
        *,
        overwrite: bool = True,
        log: WriteLog | None = None,
    ) -> Iterator[BinaryIO]:
        """A binary file to write; its bytes land at ``path`` only if the block finishes.

        The same refusals as :meth:`write_bytes`. Wrap it in
        ``io.TextIOWrapper`` for text, CSV or ``json.dump``.
        """
        real = self._write_target(path)
        with safefs.open_write(
            real, overwrite=overwrite, log=log, display=self.display_path(real)
        ) as handle:
            yield handle

    @contextlib.contextmanager
    def staged_output(
        self,
        path: PathLike,
        *,
        overwrite: bool = True,
        log: WriteLog | None = None,
    ) -> Iterator[Path]:
        """A fresh temporary path, with ``path``'s suffix, for ffmpeg or another program to write.

        Hand the yielded path to the program; when the block finishes the file
        is moved onto ``path``. The same refusals as :meth:`write_bytes`.
        """
        real = self._write_target(path)
        with safefs.staged_output(
            real, overwrite=overwrite, log=log, display=self.display_path(real)
        ) as temp:
            yield temp

    def open_append(self, path: PathLike, *, log: WriteLog | None = None) -> BinaryIO:
        """A file inside the write roots opened to append (a ledger, a log), created when missing.

        Refused when the path resolves outside the write roots, or the file is
        a link or has more than one hard link.
        """
        real = self._write_target(path)
        return safefs.open_append(real, log=log, display=self.display_path(real))

    def open_read(self, path: PathLike, *, builtin_packs: bool = False) -> BinaryIO:
        """Open a regular file inside the read roots for reading, without following a link swapped in after the check.

        A file with more than one hard link is refused, as :meth:`resolve_read` says.
        """
        real = self.resolve_read(path, kind="file", builtin_packs=builtin_packs)
        return safefs.open_read(
            real, allow_hard_links=self._shipped(real, self._pinned().builtin_packs)
        )

    def open_arg(self, path: PathLike, *, builtin_packs: bool = False) -> safefs.FileArg:
        """A file inside the read roots, opened for ffmpeg or ffprobe to read as ``/dev/fd/N``.

        The file is opened here without following any link, so the program
        reads this file however names change before it starts. Pass the
        result in the argument list of :mod:`cutscene.core.ffmpeg`'s runners,
        which hand the descriptor over; close it afterwards (it is a context
        manager).
        """
        real = self.resolve_read(path, kind="file", builtin_packs=builtin_packs)
        return safefs.open_arg(
            real,
            display=self.display_path(real),
            allow_hard_links=self._shipped(real, self._pinned().builtin_packs),
        )

    @contextlib.contextmanager
    def staged_arg(
        self,
        path: PathLike,
        *,
        overwrite: bool = True,
        log: WriteLog | None = None,
        finish: Callable[[BinaryIO, BinaryIO], None] | None = None,
    ) -> Iterator[safefs.FileArg]:
        """A fresh file for ffmpeg to write as ``/dev/fd/N``; it lands at ``path`` when the block finishes.

        The same refusals as :meth:`write_bytes`. The program writes through
        the descriptor, so no link or swapped folder can carry its bytes
        elsewhere (:func:`cutscene.safefs.staged_arg`). ``finish`` copies the
        bytes through a post-processing step on the way to ``path``.
        """
        real = self._write_target(path)
        with safefs.staged_arg(
            real, overwrite=overwrite, log=log, display=self.display_path(real), finish=finish
        ) as arg:
            yield arg

    def read_bytes(
        self, path: PathLike, *, limit: int | None = None, builtin_packs: bool = False
    ) -> bytes:
        """The bytes of a file inside the read roots (at most ``limit`` when given)."""
        with self.open_read(path, builtin_packs=builtin_packs) as handle:
            return handle.read() if limit is None else handle.read(limit)

    def read_text(
        self, path: PathLike, *, encoding: str = "utf-8", builtin_packs: bool = False
    ) -> str:
        """The text of a file inside the read roots."""
        return self.read_bytes(path, builtin_packs=builtin_packs).decode(encoding)

    def _entry(self, path: PathLike) -> Path:
        """The real path of the entry ``path`` names, without resolving the entry itself."""
        given = _absolute(path, self.base_dir)
        parent = self.resolve_write(given.parent)
        return parent / given.name

    def remove(self, path: PathLike, log: WriteLog) -> bool:
        """Delete a file this run created (it is in ``log`` with the same inode).

        Anything else raises :class:`cutscene.errors.Refused` with code
        ``not_created_here``. A link is removed, never followed. Returns False
        when the file is already gone.
        """
        entry = self._entry(path)
        return safefs.remove_file(entry, log, display=self.display_path(entry))

    def remove_tree(self, path: PathLike, log: WriteLog) -> bool:
        """Delete a folder this run created (a :meth:`work_dir`) and everything in it."""
        entry = self._entry(path)
        return safefs.remove_tree(entry, log, display=self.display_path(entry))

    def manifest_key(self) -> bytes:
        """The secret that signs this cache's manifests: 32 random bytes in ``<cache>/manifest/key``.

        Made on first use with ``O_EXCL``, read back on every later call. A
        manifest signed under another key (or under none) is not trusted, so
        a file listed in a manifest someone else wrote is never deleted.
        """
        path = self.cache_path("manifest", "key")
        try:
            data = self._read_key(path)
        except NotFound:
            data = b""
        if len(data) == _MANIFEST_KEY_BYTES:
            return data
        if data:
            raise ToolError(
                f"{_cut(self.display_path(path))} is not a manifest key cutscene wrote",
                code="io_error",
                fix="delete that file; cutscene makes a new key, and earlier outputs are then kept, not cleared",
            )
        try:
            self.write_bytes(path, secrets.token_bytes(_MANIFEST_KEY_BYTES), overwrite=False)
        except Refused as exc:
            # Another call made the key first: "exists", or "link_in_the_way"
            # while that call is still between its link and its unlink.
            if exc.code not in ("exists", "link_in_the_way"):
                raise
        data = self._read_key(path)
        if len(data) != _MANIFEST_KEY_BYTES:
            raise ToolError(
                f"{_cut(self.display_path(path))} is not a manifest key cutscene wrote",
                code="io_error",
                fix="delete that file; cutscene makes a new key",
            )
        return data

    def _read_key(self, path: Path) -> bytes:
        """Read the manifest key, waiting out another call that is publishing it.

        A file written without overwrite is published by a hard link and then
        the temporary name is removed, so for a moment it has two links and a
        read refuses it (``link_in_the_way``). Two calls that make the key at
        once (three profiles of one session) meet in that moment; the read is
        tried again for up to 0.5 s before the refusal stands.
        """
        import time

        for _ in range(50):
            try:
                return self.read_bytes(path, limit=256)
            except Refused as exc:
                if exc.code != "link_in_the_way":
                    raise
                time.sleep(0.01)
        return self.read_bytes(path, limit=256)

    def write_manifest(self, folder: PathLike, log: WriteLog) -> Path:
        """Record in ``<folder>/.cutscene-written.json`` every file ``log`` created in ``folder``.

        The manifest is signed with :meth:`manifest_key` and bound to the
        folder's device and inode. The next run in the same folder calls
        :meth:`clear_written`, which deletes those files (if unchanged) and
        nothing else.
        """
        real = self.resolve_write(folder)
        target = safefs.write_manifest(
            real, log, key=self.manifest_key(), display=self.display_path(real)
        )
        return target

    def read_manifest(self, folder: PathLike) -> list[dict[str, Any]] | None:
        """The entries of ``folder``'s manifest when it verifies, else None (:func:`cutscene.safefs.read_manifest`)."""
        return safefs.read_manifest(self.resolve_write(folder), key=self.manifest_key())

    def clear_written(
        self, folder: PathLike, *, select: Callable[[str], bool] | None = None
    ) -> ClearResult:
        """Delete what the previous run in ``folder`` listed in its manifest, if unchanged since.

        Only a manifest this cache signed for this very folder is trusted.
        ``select`` limits the deletion to the paths (relative to ``folder``)
        it accepts, such as the names a render writes. A file the manifest
        does not list is never touched; a listed file that changed, became a
        link or was not selected is kept and named in ``kept``. A caller that
        needs the folder empty then refuses with code ``exists`` for anything
        still in the way.
        """
        real = self.resolve_write(folder)
        return safefs.clear_written(real, key=self.manifest_key(), select=select)

    # ------------------------------------------------------------ cache

    def _cache_folder(self, namespace: str) -> Path:
        if not namespace or not namespace.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                f"cache namespace must be letters, digits, '-' or '_', not {namespace!r}"
            )
        pins = self._pinned()
        cache_pin = pins.write[-1]
        folder = cache_pin / namespace
        safefs.make_dirs(folder)
        return folder

    def cache_path(self, namespace: str, key: str, suffix: str = "") -> Path:
        """Path of one cache entry: ``<cache>/<namespace>/<key><suffix>``.

        ``namespace`` is the owning module's name (``probe``, ``transcribe``,
        ``sheets``, ``beats``, ``proxy``, ``text``, ``audio``, ``validate``,
        ``context``, ``estimate``, ``reference``). ``key`` is a hex digest from
        :func:`cache_key`. The folder is created under the pinned cache root,
        and every folder on the way is opened without following links, so a
        cache or namespace folder replaced by a link raises
        :class:`PathRefused`. Write the entry with :meth:`write_bytes`,
        :meth:`open_write` or :meth:`staged_output`, which never write through a
        link at the entry's name. Names are kept short because these paths are
        printed in tool results.
        """
        if not key or not key.isalnum():
            raise ValueError(f"cache key must be alphanumeric, not {key!r}")
        if suffix and ("/" in suffix or "\x00" in suffix or ".." in suffix):
            raise ValueError(f"cache suffix must be a plain file suffix, not {suffix!r}")
        return self._cache_folder(namespace) / f"{key}{suffix}"

    def describe(self) -> dict[str, Any]:
        """A JSON-ready summary for ``cutscene doctor``."""
        return {
            "source": self.display_path(self.source) if self.source else None,
            "base_dir": self.base_dir.as_posix(),
            "footage_roots": [self.display_path(p) for p in self.footage_roots],
            "output_root": self.display_path(self.output_root) if self.output_root else None,
            "cache_dir": self.display_path(self.cache_dir),
            "pack_dirs": [self.display_path(p) for p in self.pack_dirs],
            "ffmpeg": self.ffmpeg,
            "ffprobe": self.ffprobe,
            "chrome": self.chrome,
            "asr_engine": self.asr_engine,
            "asr_model": self.asr_model,
        }


def cache_key(*parts: object) -> str:
    """A stable 16-character hex key from the given parts (sha256, truncated to 64 bits).

    Pass everything the cached result depends on: the source's fingerprint
    (sha256, or path, size and ``mtime_ns``), the parameters, and the producing
    module's cache version. A cache entry also stores the values it was keyed
    on, and a reader compares them before trusting the entry.
    """
    h = hashlib.sha256()
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:CACHE_KEY_LENGTH]


def _build(
    file: _ConfigFile,
    *,
    base: Path,
    source: Path | None,
    env: Mapping[str, str],
) -> Config:
    def under_base(text: str) -> Path:
        return _absolute(text, base)

    output_root = under_base(file.roots.output)
    origin = f"[run] profile in {source.name}" if source is not None else "[run] profile"
    profile = _profile(file.run.profile, origin) or _profile(
        env.get(ENV_PROFILE), f"${ENV_PROFILE}"
    )
    env_cache = env.get(ENV_CACHE_DIR, "").strip()
    if env_cache:
        cache_dir = _absolute(env_cache, base)
    elif file.cache.dir:
        cache_dir = under_base(file.cache.dir)
    else:
        cache_dir = output_root / ".cache"
    config = Config(
        source=source,
        base_dir=base,
        footage_roots=tuple(under_base(p) for p in file.roots.footage),
        output_root=output_root,
        cache_dir=cache_dir,
        pack_dirs=tuple(under_base(p) for p in file.roots.packs),
        ffmpeg=file.ffmpeg.ffmpeg,
        ffprobe=file.ffmpeg.ffprobe,
        chrome=file.chrome.path,
        asr_engine=file.asr.engine,
        asr_model=file.asr.model,
        profile=profile or DEFAULT_PROFILE,
        budget_tokens=file.budget.total_tokens,
        reference=ReferenceSettings(
            ytdlp=under_base(file.reference.ytdlp) if file.reference.ytdlp else None,
            max_height=file.reference.max_height,
            max_seconds=file.reference.max_seconds,
        ),
    )
    if config.ffmpeg or config.ffprobe:
        from cutscene.core import ffmpeg as ff

        ff.set_binaries(config.ffmpeg, config.ffprobe)
    return config


def default_config(
    base_dir: PathLike | None = None, *, env: Mapping[str, str] | None = None
) -> Config:
    """The configuration used when no config file is found.

    ``base_dir`` (the working directory by default) is the one footage root,
    ``<base_dir>/out`` is the output root and the cache sits inside it.
    """
    base = Path(os.fspath(base_dir)).expanduser().absolute() if base_dir is not None else Path.cwd()
    return _build(_ConfigFile(), base=base, source=None, env=os.environ if env is None else env)


def explicit_config(
    footage_roots: Sequence[PathLike] = (),
    output_root: PathLike | None = None,
    *,
    base_dir: PathLike | None = None,
    cache_dir: PathLike | None = None,
    pack_dirs: Sequence[PathLike] = (),
    env: Mapping[str, str] | None = None,
    profile: str | None = None,
) -> Config:
    """A configuration from explicit roots, with no config file read.

    This is what ``cutscene mcp --root DIR --out DIR --no-user-config`` and
    the benchmark runner use. ``footage_roots`` may be empty and
    ``output_root`` may be ``None``; reads and writes are then refused with a
    message that names the flag to add. Relative paths resolve against
    ``base_dir`` (the working directory by default) and ``~`` is expanded. The
    cache is ``cache_dir``, else ``CUTSCENE_CACHE_DIR``, else
    ``<output_root>/.cache``, else the per-user cache folder. The profile is
    ``profile`` (any of its six spellings), else ``CUTSCENE_PROFILE``, else
    ``quality``.
    """
    environ = os.environ if env is None else env
    chosen = _profile(profile, "the profile") or _profile(
        environ.get(ENV_PROFILE), f"${ENV_PROFILE}"
    )
    base = Path(os.fspath(base_dir)).expanduser().absolute() if base_dir is not None else Path.cwd()
    out = _absolute(output_root, base) if output_root is not None else None
    env_cache = environ.get(ENV_CACHE_DIR, "").strip()
    if cache_dir is not None:
        cache = _absolute(cache_dir, base)
    elif env_cache:
        cache = _absolute(env_cache, base)
    elif out is not None:
        cache = out / ".cache"
    else:
        cache = user_cache_dir(environ)
    return Config(
        source=None,
        base_dir=base,
        footage_roots=tuple(_absolute(p, base) for p in footage_roots),
        output_root=out,
        cache_dir=cache,
        pack_dirs=tuple(_absolute(p, base) for p in pack_dirs),
        profile=chosen or DEFAULT_PROFILE,
    )


def load_config(
    path: PathLike | None = None,
    *,
    cwd: PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Find and load the configuration (see the module docstring for the order).

    Raises :class:`NotFound` when an explicit path or ``CUTSCENE_CONFIG`` names
    a file that does not exist, and :class:`InvalidInput` when the file is not
    valid TOML or holds an unknown table or key.
    """
    environ = os.environ if env is None else env
    here = Path(os.fspath(cwd)).expanduser().absolute() if cwd is not None else Path.cwd()

    source: Path | None = None
    origin = ""
    if path is not None:
        source, origin = _absolute(path, here), "the --config path"
    elif environ.get(ENV_CONFIG, "").strip():
        source, origin = _absolute(environ[ENV_CONFIG].strip(), here), f"${ENV_CONFIG}"
    elif (here / CONFIG_FILENAME).is_file():
        source, origin = here / CONFIG_FILENAME, f"./{CONFIG_FILENAME}"
    if source is None:
        return default_config(here, env=environ)
    # A config error is raised before any root exists, so there is no folder
    # cutscene may write a detail file into: the error itself is capped and
    # says how many problems it left out.
    name = _cut(source.name, ROOT_SHOWN, ROOT_TOKENS)
    shown = _cut(source.as_posix())
    try:
        present = source.is_file()
        why = "does not exist"
    except OSError as exc:  # a name too long for the file system, a folder that cannot be searched
        present, why = False, f"cannot be opened ({exc.strerror or type(exc).__name__})"
    if not present:
        raise NotFound(
            f"config file {name} from {origin} {why}",
            fix=f"create it, or unset {ENV_CONFIG} to use ./{CONFIG_FILENAME} or the defaults",
            details={"path": shown},
        )
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise InvalidInput(
            f"config file {name} cannot be read ({exc.strerror or type(exc).__name__})",
            fix="check the file's permissions",
            details={"path": shown},
        ) from None
    except UnicodeDecodeError:
        raise InvalidInput(
            f"{name} is not valid TOML: it is not UTF-8 text",
            fix="save the file as UTF-8",
            details={"path": shown},
        ) from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InvalidInput(
            f"{name} is not valid TOML: {_cut(exc, PROBLEM_SHOWN, PROBLEMS_TOKENS)}",
            details={"path": shown},
        ) from None
    try:
        file = _ConfigFile.model_validate(data)
    except ValidationError as exc:
        found = [
            f"{'.'.join(str(part) for part in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        problems, left_out = _capped(
            found,
            count=PROBLEMS_LISTED,
            each_chars=PROBLEM_SHOWN,
            each_tokens=PROBLEMS_TOKENS // 2,
            total_tokens=PROBLEMS_TOKENS,
        )
        details: dict[str, Any] = {"path": shown, "problems": problems}
        if left_out:
            details["problems_left_out"] = left_out
        first = problems[0] if problems else _cut(found[0], 60, 30)
        raise InvalidInput(
            f"{name} has {len(found)} problem(s), the first: {first}",
            fix="known tables are [roots] (footage, output, packs), [cache] (dir), "
            "[ffmpeg] (ffmpeg, ffprobe), [chrome] (path), [asr] (engine, model), [run] (profile), "
            "[budget] (total_tokens) and [reference] (ytdlp, max_height, max_seconds)"
            + ("; fix the listed problems and run again to see the rest" if left_out else ""),
            details=details,
        ) from None
    return _build(file, base=source.parent.absolute(), source=source, env=environ)

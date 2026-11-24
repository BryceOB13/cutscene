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

Relative paths in the file resolve against the file's folder. The
``CUTSCENE_CACHE_DIR`` environment variable overrides the cache folder.

The MCP server and the benchmark do not use the defaults. They build a
configuration from explicit roots with :func:`explicit_config` (``cutscene mcp
--root DIR --out DIR``). With no roots given, every path is refused and the
message names the flag to add.

Path policy. Every path a tool receives goes through :meth:`Config.resolve_read`
or :meth:`Config.resolve_write`. Both expand ``~``, resolve symlinks and ``..``
first and then test the real path against the roots, so a link inside a root
that points outside it is refused. Reads are allowed inside the footage roots,
the pack folders, the output root and the cache folder. Writes are allowed
inside the output root and the cache folder only. A path outside the roots
raises :class:`cutscene.errors.PathRefused`. cutscene's own data folders
(schemas, prices, tasks, examples) are not read roots: modules that need them
call :func:`data_dir`, and a caller-supplied path never reaches a task's
reference solution.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cutscene.errors import InvalidInput, NotFound, PathRefused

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
    "Config",
    "cache_key",
    "data_dir",
    "default_config",
    "explicit_config",
    "load_config",
    "user_cache_dir",
]

ENV_CONFIG = "CUTSCENE_CONFIG"
ENV_CACHE_DIR = "CUTSCENE_CACHE_DIR"
CONFIG_FILENAME = "cutscene.toml"

DATA_NAMES: tuple[str, ...] = ("schema", "prices", "packs", "tasks", "examples")
"""Top-level data folders that ship inside the wheel under ``cutscene/_data``."""

CACHE_KEY_LENGTH = 16
"""Hex characters in a cache key. Short on purpose: cache paths appear in tool results, and a 32-character hex name costs an agent about twice the tokens of a 16-character one."""

PathLike = str | os.PathLike[str]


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


class _ConfigFile(BaseModel):
    """The shape of ``cutscene.toml``. Unknown tables and keys are errors."""

    model_config = ConfigDict(extra="forbid")

    roots: _Roots = Field(default_factory=_Roots)
    cache: _Cache = Field(default_factory=_Cache)
    ffmpeg: _Ffmpeg = Field(default_factory=_Ffmpeg)
    chrome: _Chrome = Field(default_factory=_Chrome)
    asr: _Asr = Field(default_factory=_Asr)


def _absolute(path: PathLike, base: Path) -> Path:
    text = os.fspath(path)
    if "\x00" in text:
        raise PathRefused("the path contains a NUL byte", fix="pass a plain file path")
    if not text.strip():
        raise InvalidInput("the path is empty", fix="pass a file or folder path")
    p = Path(text).expanduser()
    return p if p.is_absolute() else base / p


def _real(path: Path) -> Path:
    """Resolve symlinks. Components that do not exist yet are kept as written."""
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:  # a symlink loop raises RuntimeError before 3.13
        raise PathRefused(
            f"{path} cannot be resolved: {exc}", fix="remove the symlink loop"
        ) from None


def _within(real: Path, root: Path) -> bool:
    root_real = _real(root)
    return real == root_real or root_real in real.parents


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
        """Folders searched for a pack by name: the configured ones, then the packs that ship with cutscene."""
        builtin = data_dir("packs")
        return (*self.pack_dirs, builtin) if builtin not in self.pack_dirs else self.pack_dirs

    def with_roots(self, footage_roots: Sequence[PathLike], output_root: PathLike | None) -> Config:
        """A copy with the roots replaced, as ``--root`` and ``--out`` do.

        Relative paths resolve against ``base_dir`` and ``~`` is expanded. The
        cache moves to ``<output_root>/.cache`` unless it was set outside the
        old output root (by ``[cache] dir`` or ``CUTSCENE_CACHE_DIR``).
        """
        new_out = _absolute(output_root, self.base_dir) if output_root is not None else None
        default_cache = self.output_root / ".cache" if self.output_root else None
        if self.cache_dir == default_cache or default_cache is None:
            cache = new_out / ".cache" if new_out is not None else self.cache_dir
        else:
            cache = self.cache_dir
        return self.model_copy(
            update={
                "footage_roots": tuple(_absolute(p, self.base_dir) for p in footage_roots),
                "output_root": new_out,
                "cache_dir": cache,
            }
        )

    def can_read(self, path: PathLike) -> bool:
        """True when ``path`` resolves inside a read root. Does not test existence."""
        real = _real(_absolute(path, self.base_dir))
        return any(_within(real, root) for root in self.read_roots())

    def can_write(self, path: PathLike) -> bool:
        """True when ``path`` resolves inside the output root or the cache."""
        real = _real(_absolute(path, self.base_dir))
        return any(_within(real, root) for root in self.write_roots())

    # ------------------------------------------------------------ resolution

    def resolve_read(
        self,
        path: PathLike,
        *,
        must_exist: bool = True,
        kind: Literal["any", "file", "dir"] = "any",
    ) -> Path:
        """Return the real path of a file or folder a tool may read.

        Relative paths resolve against ``base_dir``. Symlinks are resolved
        before the root test. Raises :class:`PathRefused` when the real path is
        outside every read root, and :class:`NotFound` when ``must_exist`` is
        true and nothing is there (or it is the wrong kind).
        """
        real = _real(_absolute(path, self.base_dir))
        if not any(_within(real, root) for root in self.read_roots()):
            if not self.footage_roots:
                raise PathRefused(
                    f"{os.fspath(path)} is refused: no footage root is configured",
                    code="no_roots",
                    fix="start the server with --root <folder> (repeatable) and --out <folder>, "
                    "or list folders under [roots] footage in cutscene.toml",
                    details={"path": os.fspath(path), "roots": []},
                )
            raise PathRefused(
                f"{os.fspath(path)} resolves outside the allowed roots",
                fix="use a path inside a footage root, a pack folder or the output root, "
                "or add the folder with --root or under [roots] footage in cutscene.toml",
                details={
                    "path": os.fspath(path),
                    "roots": [self.display_path(r) for r in self.read_roots()],
                },
            )
        if must_exist:
            if not real.exists():
                raise NotFound(
                    f"{os.fspath(path)} does not exist", details={"path": os.fspath(path)}
                )
            if kind == "file" and not real.is_file():
                raise NotFound(
                    f"{os.fspath(path)} is not a file", details={"path": os.fspath(path)}
                )
            if kind == "dir" and not real.is_dir():
                raise NotFound(
                    f"{os.fspath(path)} is not a folder", details={"path": os.fspath(path)}
                )
        return real

    def resolve_write(self, path: PathLike) -> Path:
        """Return the real path of a file or folder a tool may write.

        Relative paths resolve against ``base_dir``. Symlinks in the existing
        part of the path are resolved before the root test, so a link inside
        the output root that points elsewhere is refused. Nothing is created.
        Raises :class:`PathRefused` outside the output root and the cache.
        """
        real = _real(_absolute(path, self.base_dir))
        if not any(_within(real, root) for root in self.write_roots()):
            if self.output_root is None:
                raise PathRefused(
                    f"{os.fspath(path)} is refused: no output root is configured",
                    code="no_output_root",
                    fix="start the server with --out <folder>, or set [roots] output in cutscene.toml",
                    details={"path": os.fspath(path), "output_root": None},
                )
            raise PathRefused(
                f"{os.fspath(path)} is outside the writable output root",
                fix=f"write under {self.display_path(self.output_root)}, "
                "or set the output root with --out or [roots] output in cutscene.toml",
                details={
                    "path": os.fspath(path),
                    "output_root": self.display_path(self.output_root),
                },
            )
        return real

    def display_path(self, path: PathLike) -> str:
        """A path as tools print it: relative to ``base_dir`` when inside it, else absolute.

        Tool results use this for every path, so results and transcripts do not
        carry home-folder prefixes when the work happens inside the project.
        """
        p = Path(os.fspath(path))
        if not p.is_absolute():
            return p.as_posix()
        for base in (self.base_dir, _real(self.base_dir)):
            try:
                return p.relative_to(base).as_posix() or "."
            except ValueError:
                continue
        try:
            return _real(p).relative_to(_real(self.base_dir)).as_posix() or "."
        except ValueError:
            return p.as_posix()

    # ------------------------------------------------------------ cache

    def cache_path(self, namespace: str, key: str, suffix: str = "") -> Path:
        """Path of one cache entry: ``<cache>/<namespace>/<key><suffix>``.

        ``namespace`` is the owning module's name (``probe``, ``transcribe``,
        ``sheets``, ``beats``, ``proxy``, ``text``, ``audio``, ``validate``,
        ``context``, ``estimate``, ``reference``). ``key`` is a hex digest from
        :func:`cache_key`. The parent folder is created. Names are kept short
        because these paths are printed in tool results.
        """
        if not namespace or not namespace.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                f"cache namespace must be letters, digits, '-' or '_', not {namespace!r}"
            )
        if not key or not key.isalnum():
            raise ValueError(f"cache key must be alphanumeric, not {key!r}")
        folder = self.cache_dir / namespace
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{key}{suffix}"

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
) -> Config:
    """A configuration from explicit roots, with no config file read.

    This is what ``cutscene mcp --root DIR --out DIR --no-user-config`` and
    the benchmark runner use. ``footage_roots`` may be empty and
    ``output_root`` may be ``None``; reads and writes are then refused with a
    message that names the flag to add. Relative paths resolve against
    ``base_dir`` (the working directory by default) and ``~`` is expanded. The
    cache is ``cache_dir``, else ``CUTSCENE_CACHE_DIR``, else
    ``<output_root>/.cache``, else the per-user cache folder.
    """
    environ = os.environ if env is None else env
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
    if not source.is_file():
        raise NotFound(
            f"config file {source.name} from {origin} does not exist",
            fix=f"create it, or unset {ENV_CONFIG} to use ./{CONFIG_FILENAME} or the defaults",
            details={"path": source.as_posix()},
        )
    try:
        data = tomllib.loads(source.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise InvalidInput(
            f"{source.name} is not valid TOML: {exc}", details={"path": source.as_posix()}
        ) from None
    try:
        file = _ConfigFile.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise InvalidInput(
            f"{source.name} has {len(problems)} problem(s): " + "; ".join(problems),
            fix="known tables are [roots] (footage, output, packs), [cache] (dir), "
            "[ffmpeg] (ffmpeg, ffprobe), [chrome] (path) and [asr] (engine, model)",
            details={"path": source.as_posix(), "problems": problems},
        ) from None
    return _build(file, base=source.parent.absolute(), source=source, env=environ)

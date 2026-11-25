"""Footage sets for the benchmark: a frozen, fingerprinted copy of the files a run draws from.

Module B1 (docs/internals/contracts.md section 8). A set is a folder with a ``manifest.json``
in ``set/1``. ``prep_set`` freezes one from a person's footage: it clones every
source into the set folder (an APFS clone on macOS, so a set of camera
originals costs no disk space until a file changes), makes the clones
read-only, probes them, and writes 960 px proxies, transcripts and beat grids
beside them. ``synthetic_set`` wraps the generated test set of
``cutscene.core.synth`` and ``sample_set`` the committed sample set under
``examples/media``. ``verify_set`` re-reads every file and names the ones whose
sha256 changed, which is how the ``originals_untouched`` rule is held after a
run.

Layout of a prepared set::

    <sets root>/<name>/
      manifest.json             set/1
      <source folder>/...       the clones, read-only, at their paths relative to the source's parent
      proxies/<path>.mp4        960 px H.264 proxies (M5's ensure_proxy), for video that needs one
      transcripts/<path>.json   transcript/1 (M2), for files with speech
      beats/<path>.json         beats/1 (M3), for music
    <sets root>/<name>.quality.json   the quality map (bench/quality.py), never inside the set folder

The manifest's ``sha256()`` covers the canonical JSON of everything but
``root``, so the same files give the same hash wherever the set sits. Run
records pin it as ``footage_manifest_sha256``.

Error codes: ``not_found``, ``invalid_input``, ``exists``, ``sample_set_missing``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from cutscene.config import Config, data_dir, explicit_config
from cutscene.errors import InvalidInput, NotFound, Refused, Unavailable
from cutscene.schemas.base import Model
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "MANIFEST_NAME",
    "SetFile",
    "SetManifest",
    "clone_file",
    "load_manifest",
    "prep_set",
    "sample_set",
    "synthetic_set",
    "verify_set",
]

MANIFEST_NAME = "manifest.json"
"""File name of a set's manifest inside the set folder."""

DERIVED_ROLES = frozenset({"proxy", "transcript", "beats"})
"""Roles of files the harness made from the sources. They are never counted in the pool."""

_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".mxf", ".avi", ".webm"})
_AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff", ".ogg"})
_IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp", ".dng", ".arw"}
)
_SKIP_NAMES = frozenset({".DS_Store", "Thumbs.db", MANIFEST_NAME})
_CHUNK = 8 * 1024 * 1024

log = logging.getLogger(__name__)


class SetFile(Model):
    """One file of a footage set."""

    path: str = Field(description="Path relative to the set folder, with forward slashes.")
    size_bytes: int = Field(ge=0, description="File size in bytes.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="sha256 of the whole file, as hex.")
    duration_s: float | None = Field(default=None, description="Length in seconds, for media.")
    fps: str | None = Field(default=None, description="Rational frame rate, for video.")
    codec: str | None = Field(default=None, description="Video codec, else audio codec.")
    transfer: str | None = Field(
        default=None,
        description="Transfer characteristic of the video, such as bt709 or arib-std-b67.",
    )
    role: str = Field(
        description="What the file is: clip, music, photo, data, proxy, transcript, beats, or a generated-set role."
    )


class SetManifest(Model):
    """set/1: the files of a frozen footage set, written as ``manifest.json`` in the set folder."""

    schema_: Literal["set/1"] = Field(
        default="set/1", alias="schema", description="Format name and version."
    )
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$", description="Set name, the folder's name.")
    root: str = Field(description="Absolute path of the set folder. Left out of sha256().")
    files: list[SetFile] = Field(description="Every file of the set, sorted by path.")
    proxies: bool = Field(default=False, description="True when proxies were made.")
    transcripts: bool = Field(default=False, description="True when transcripts were made.")
    beats: bool = Field(default=False, description="True when beat grids were made.")

    def sha256(self) -> str:
        """sha256 of the canonical JSON without ``root``; run records pin it."""
        data = self.model_dump(mode="json", by_alias=True)
        data.pop("root", None)
        text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def clips(self) -> int:
        """Video files a run can cut from: files with a frame rate, derived files left out."""
        return sum(1 for f in self.pool())

    def minutes(self) -> float:
        """Total length of the clips in minutes, rounded to 3 decimals."""
        return round(sum(f.duration_s or 0.0 for f in self.pool()) / 60.0, 3)

    def pool(self) -> list[SetFile]:
        """The clips: video files that are not proxies."""
        return [f for f in self.files if f.fps is not None and f.role not in DERIVED_ROLES]

    def file(self, path: str) -> SetFile | None:
        """The entry for a path relative to the set folder."""
        for entry in self.files:
            if entry.path == path:
                return entry
        return None


# ---------------------------------------------------------------- helpers


def file_sha256(path: Path) -> str:
    """sha256 of a whole file, read in 8 MB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def clone_file(src: Path, dst: Path) -> None:
    """Copy one file, as an APFS clone on macOS (no extra disk) and a plain copy elsewhere.

    The copy keeps the modification time. ``dst``'s folder is created. An
    existing ``dst`` is replaced.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not os.access(dst, os.W_OK):
            os.chmod(dst, 0o644)
        dst.unlink()
    if sys.platform == "darwin":
        done = subprocess.run(
            ["/bin/cp", "-c", "-p", str(src), str(dst)],
            capture_output=True,
            check=False,
            timeout=600,
        )
        if done.returncode == 0:
            return
    shutil.copy2(src, dst)


def _role_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _VIDEO_SUFFIXES:
        return "clip"
    if suffix in _AUDIO_SUFFIXES:
        return "music"
    if suffix in _IMAGE_SUFFIXES:
        return "photo"
    return "data"


def _media_suffix(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in _VIDEO_SUFFIXES or suffix in _AUDIO_SUFFIXES or suffix in _IMAGE_SUFFIXES


def _walk(folder: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith(".") or name in _SKIP_NAMES:
                continue
            out.append(Path(dirpath) / name)
    return out


def _probe_facts(paths: Sequence[Path], config: Config) -> dict[str, dict[str, Any]]:
    """Duration, fps, codec and transfer per real path, from M1's probe. Files probe cannot read get nothing."""
    media = [p for p in paths if _media_suffix(p)]
    if not media:
        return {}
    from cutscene.core.probe import probe_paths

    report = probe_paths([str(p) for p in media], config)
    facts: dict[str, dict[str, Any]] = {}
    for info in report.files:
        real = str(Path(info.path).resolve()) if Path(info.path).is_absolute() else None
        if real is None:
            real = str(config.resolve_read(info.path))
        video = info.video
        codec = video.codec if video is not None else (info.audio.codec if info.audio else None)
        facts[real] = {
            "duration_s": round(info.duration_s, 3) if info.duration_s is not None else None,
            "fps": video.fps if video is not None and info.kind == "video" else None,
            "codec": codec,
            "transfer": video.color_transfer if video is not None else None,
            "kind": info.kind,
            "info": info,
        }
    return facts


def _entry(root: Path, path: Path, role: str, facts: dict[str, dict[str, Any]]) -> SetFile:
    fact = facts.get(str(path.resolve()), {})
    return SetFile(
        path=path.relative_to(root).as_posix(),
        size_bytes=path.stat().st_size,
        sha256=file_sha256(path),
        duration_s=fact.get("duration_s"),
        fps=fact.get("fps"),
        codec=fact.get("codec"),
        transfer=fact.get("transfer"),
        role=role,
    )


def _write_manifest(manifest: SetManifest, folder: Path) -> Path:
    target = folder / MANIFEST_NAME
    if target.exists() and not os.access(target, os.W_OK):
        os.chmod(target, 0o644)
    scratch = folder / (MANIFEST_NAME + ".tmp")
    scratch.write_text(manifest.to_json() + "\n", encoding="utf-8")
    os.replace(scratch, target)
    return target


def load_manifest(path: Path) -> SetManifest:
    """Read a set's ``manifest.json`` (or the set folder that holds it). Raises NotFound or InvalidInput."""
    file = Path(path)
    if file.is_dir():
        file = file / MANIFEST_NAME
    if not file.is_file():
        raise NotFound(
            f"no set manifest at {file.name}",
            fix="run cutscene bench prep NAME SOURCE... to freeze a set first",
        )
    try:
        return SetManifest.model_validate_json(file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InvalidInput(f"{file.name} is not a set/1 manifest: {exc}") from None


def _set_config(root: Path, config: Config | None) -> Config:
    """A configuration that can read the set folder, keeping the caller's cache and engines."""
    if config is None:
        return explicit_config([root], None, base_dir=root)
    roots = [*config.footage_roots, root]
    out = config.with_roots(roots, config.output_root)
    return out


# ---------------------------------------------------------------- the public functions


def prep_set(
    name: str,
    sources: Sequence[Path],
    out_root: Path,
    *,
    config: Config,
    proxies: bool = True,
    transcripts: bool = True,
    beats: bool = True,
) -> SetManifest:
    """Freeze a footage set: clone the sources read-only, probe them, make proxies, transcripts and beats.

    ``sources`` are files and folders inside the configuration's read roots. A
    folder keeps its own name as the top folder in the set; a file lands at the
    top level. Two sources that would land on one path raise InvalidInput. The
    set goes to ``out_root/name``, which must be writable (``resolve_write``)
    and must not exist yet. Video gets a proxy when M5 says it needs one;
    clips and audio with speech get a transcript from M2 (a file with no speech
    gets none); music gets a beat grid from M3. Every clone is chmod 0444.
    Returns the manifest, also written as ``manifest.json``.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,39}", name or ""):
        raise InvalidInput(
            f"set name {name!r} must be 2 to 40 lowercase letters, digits and underscores, starting with a letter",
            fix='use a name such as "selects_small"',
        )
    folder = config.resolve_write(Path(out_root) / name)
    if folder.exists() and any(folder.iterdir()):
        raise Refused(
            f"set folder {config.display_path(folder)} already exists",
            code="exists",
            fix="choose another set name, or delete that folder first",
        )
    plan: dict[str, Path] = {}
    for given in sources:
        src = config.resolve_read(given)
        files = _walk(src) if src.is_dir() else [src]
        for f in files:
            rel = (Path(src.name) / f.relative_to(src)) if src.is_dir() else Path(f.name)
            key = rel.as_posix()
            if key in plan and plan[key] != f:
                raise InvalidInput(
                    f"two sources would land on {key} in the set",
                    fix="rename one of them, or give their folders instead",
                )
            plan[key] = f
    if not plan:
        raise InvalidInput(
            "the sources hold no files", fix="give at least one media file or folder"
        )
    folder.mkdir(parents=True, exist_ok=True)
    for key, src_file in sorted(plan.items()):
        clone_file(src_file, folder / key)
    reader = _set_config(folder, config)
    copies = [folder / key for key in sorted(plan)]
    facts = _probe_facts(copies, reader)
    entries: list[SetFile] = []
    derived: list[tuple[Path, str]] = []
    for key in sorted(plan):
        path = folder / key
        role = _role_for(path)
        fact = facts.get(str(path.resolve()), {})
        if role in ("clip", "music") and not fact:
            role = "data"
        if role == "music" and fact.get("kind") == "video":
            role = "clip"
        entries.append(_entry(folder, path, role, facts))
        info = fact.get("info")
        if role == "clip" and proxies and info is not None:
            derived += _make_proxy(path, key, info, folder, reader)
        if (
            role in ("clip", "music")
            and transcripts
            and info is not None
            and info.audio is not None
        ):
            if role == "clip":
                derived += _make_transcript(path, key, folder, reader)
        if role == "music" and beats:
            derived += _make_beats(path, key, folder, reader)
    if derived:
        derived_facts = _probe_facts([p for p, _ in derived], reader)
        for path, role in derived:
            entries.append(_entry(folder, path, role, derived_facts))
    for path in [folder / e.path for e in entries]:
        os.chmod(path, 0o444)
    manifest = SetManifest(
        name=name,
        root=str(folder),
        files=sorted(entries, key=lambda e: e.path),
        proxies=proxies,
        transcripts=transcripts,
        beats=beats,
    )
    _write_manifest(manifest, folder)
    return manifest


def _make_proxy(
    path: Path, key: str, info: Any, folder: Path, config: Config
) -> list[tuple[Path, str]]:
    from cutscene.core.render.encode import ensure_proxy

    made = ensure_proxy(path, info, config)
    if Path(made).resolve() == path.resolve():
        return []
    target = folder / "proxies" / (Path(key).with_suffix("").as_posix() + ".mp4")
    clone_file(Path(made), target)
    return [(target, "proxy")]


def _make_transcript(path: Path, key: str, folder: Path, config: Config) -> list[tuple[Path, str]]:
    from cutscene.core.transcribe import transcribe_file

    try:
        transcript = transcribe_file(path, config=config)
    except (NotFound, Unavailable, InvalidInput) as exc:
        log.info("no transcript for %s: %s", key, exc.message)
        return []
    words = transcript.all_words() if hasattr(transcript, "all_words") else []
    if not words:
        return []
    target = folder / "transcripts" / (Path(key).with_suffix("").as_posix() + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = transcript.to_json_dict()
    data["source"] = key
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return [(target, "transcript")]


def _make_beats(path: Path, key: str, folder: Path, config: Config) -> list[tuple[Path, str]]:
    from cutscene.core.beats import beat_grid

    grid = beat_grid(path, config=config, click=False)
    target = folder / "beats" / (Path(key).with_suffix("").as_posix() + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = grid.to_json_dict()
    if "source" in data:
        data["source"] = key
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return [(target, "beats")]


def synthetic_set(out_root: Path, *, seed: int = 0, profile: str = "small") -> SetManifest:
    """The generated test set as a footage set named ``synthetic``, in ``out_root/synthetic``.

    The set is built by ``cutscene.core.synth.build_set`` and keeps its layout
    (``clips/``, ``audio/``, ``photos/``, ``fixtures/``) and its roles. The
    generator's own ``manifest.json`` is replaced by the set/1 manifest. An
    existing synthetic set in the folder is rebuilt.
    """
    from cutscene.core import synth

    if profile not in ("small", "full"):
        raise InvalidInput(f"profile {profile!r} is not small or full", fix='use "small"')
    folder = Path(out_root).resolve() / "synthetic"
    if folder.exists():
        _unlock(folder)
        shutil.rmtree(folder)
    built = synth.build_set(folder, seed=seed, profile=profile)  # type: ignore[arg-type]
    roles = {f.path: f.role for f in built.files}
    own = folder / MANIFEST_NAME
    if own.exists():
        own.unlink()
    files = _walk(folder)
    facts = _probe_facts(files, explicit_config([folder], None, base_dir=folder))
    entries = [
        _entry(folder, p, roles.get(p.relative_to(folder).as_posix(), _role_for(p)), facts)
        for p in files
    ]
    for p in files:
        os.chmod(p, 0o444)
    manifest = SetManifest(
        name="synthetic",
        root=str(folder),
        files=sorted(entries, key=lambda e: e.path),
        proxies=False,
        transcripts=any(e.role == "transcript" for e in entries),
        beats=any(e.role == "beats" for e in entries),
    )
    _write_manifest(manifest, folder)
    return manifest


def sample_set(config: Config) -> SetManifest:
    """The committed sample set (``examples/media``) as a footage set named ``sample``.

    Raises Unavailable with code ``sample_set_missing`` until a later job
    commits the set with its ``manifest.json`` in ``sample/1``.
    """
    from cutscene.schemas.media import SampleManifest

    root = data_dir("examples") / "media"
    source = root / MANIFEST_NAME
    if not source.is_file():
        raise Unavailable(
            "the sample set is not in this build: examples/media/manifest.json is missing",
            feature="sample_set",
            code="sample_set_missing",
            fix="run on the generated set (--set synthetic) or on your own footage (cutscene bench prep)",
        )
    try:
        sample = SampleManifest.model_validate_json(source.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InvalidInput(f"examples/media/manifest.json is not sample/1: {exc}") from None
    reader = explicit_config([root], None, base_dir=root, cache_dir=config.cache_dir)
    paths = [root / f.path for f in sample.files if f.kind != "json"]
    facts = _probe_facts(paths, reader)
    entries = []
    for f in sample.files:
        path = root / f.path
        if not path.is_file():
            raise NotFound(f"the sample set lists {f.path}, which is missing")
        role = {"video": "clip", "audio": "music", "image": "photo", "json": "data"}[f.kind]
        entries.append(_entry(root, path, f.role or role, facts))
    return SetManifest(
        name="sample",
        root=str(root),
        files=sorted(entries, key=lambda e: e.path),
        proxies=False,
        transcripts=any(e.role == "transcript" for e in entries),
        beats=any(e.role == "beats" for e in entries),
    )


def verify_set(manifest: SetManifest) -> list[str]:
    """Paths of files whose size or sha256 changed, or that are missing. ``[]`` when the set is untouched."""
    root = Path(manifest.root)
    changed: list[str] = []
    for entry in manifest.files:
        path = root / entry.path
        if not path.is_file():
            changed.append(entry.path)
            continue
        if path.stat().st_size != entry.size_bytes or file_sha256(path) != entry.sha256:
            changed.append(entry.path)
    return changed


def _unlock(folder: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(folder):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                os.chmod(p, 0o644)
        for name in dirnames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                os.chmod(p, 0o755)


_BUILD_LOCK = threading.Lock()


def resolve_set(ref: str, config: Config, sets_root: Path | None = None) -> SetManifest:
    """A set by name or path: ``synthetic`` (built under the sets root when missing), ``sample``, a set folder, or a name under the sets root."""
    root = sets_root if sets_root is not None else _default_sets_root(config)
    if ref == "sample":
        return sample_set(config)
    candidate = Path(ref).expanduser()
    if candidate.is_dir() or candidate.suffix == ".json":
        return load_manifest(candidate)
    if ref == "synthetic":
        with _BUILD_LOCK:
            existing = root / "synthetic" / MANIFEST_NAME
            if existing.is_file():
                manifest = load_manifest(existing)
                if not verify_set(manifest):
                    return manifest
            return synthetic_set(root)
    return load_manifest(root / ref)


def _default_sets_root(config: Config) -> Path:
    if config.output_root is None:
        raise Refused(
            "no output root is set, so there is no default sets folder",
            code="no_output_root",
            fix="pass --out DIR, or --sets DIR",
        )
    return Path(config.output_root) / "sets"


# ---------------------------------------------------------------- command


@command(
    "bench prep",
    summary="Freeze a footage set: read-only clones, a manifest, proxies, transcripts, beats.",
)
def bench_prep(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench prep NAME SOURCE... [--sets DIR] [--no-proxies] [--no-transcripts] [--no-beats]``.

    ``cutscene bench prep synthetic`` builds the generated set instead. Prints
    one JSON line: the set's name, file and clip counts, minutes and manifest path.
    """
    parser = argparse.ArgumentParser(prog="cutscene bench prep")
    parser.add_argument("name", help="Set name: lowercase letters, digits and underscores.")
    parser.add_argument("sources", nargs="*", help="Files or folders inside the footage roots.")
    parser.add_argument("--sets", help="Folder that holds the sets. Default: <output root>/sets.")
    parser.add_argument("--no-proxies", action="store_true", help="Make no proxies.")
    parser.add_argument("--no-transcripts", action="store_true", help="Make no transcripts.")
    parser.add_argument("--no-beats", action="store_true", help="Make no beat grids.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the generated set.")
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    config = ctx.config
    root = Path(ns.sets).expanduser() if ns.sets else _default_sets_root(config)
    if ns.name == "synthetic" and not ns.sources:
        manifest = synthetic_set(config.resolve_write(root), seed=ns.seed)
    else:
        if not ns.sources:
            parser.print_usage(sys.stderr)
            sys.stderr.write("cutscene bench prep: give at least one SOURCE\n")
            return 2
        manifest = prep_set(
            ns.name,
            [Path(s) for s in ns.sources],
            root,
            config=config,
            proxies=not ns.no_proxies,
            transcripts=not ns.no_transcripts,
            beats=not ns.no_beats,
        )
    line = {
        "set": manifest.name,
        "files": len(manifest.files),
        "clips": manifest.clips(),
        "minutes": manifest.minutes(),
        "manifest": config.display_path(Path(manifest.root) / MANIFEST_NAME),
    }
    sys.stdout.write(json.dumps(line, separators=(",", ":")) + "\n")
    return 0

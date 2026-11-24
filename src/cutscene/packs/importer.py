"""Derive a pack's style targets from a past timeline, and the ``pack import`` command.

:func:`import_timeline` reads one past edit with the reader for its kind,
measures it with :func:`cutscene.packs.derive.measure_edl_style` (or, for an
SRT file, the caption targets only; for a rendered file, the loudness targets
only), and with ``write`` merges the result into the pack's ``style.json``
with :func:`cutscene.packs.derive.merge_style`, which counts each file once.

Readers, each imported inside the call (CONTRACTS.md section 9):

| kind | reader | needs |
|---|---|---|
| ``otio`` | ``cutscene.connectors.otio.read_otio`` | ``pip install 'cutscene[otio]'`` |
| ``fcpxml`` | ``cutscene.connectors.fcpxml.read_fcpxml`` (FCP 7 XML) | nothing extra |
| ``capcut`` | ``cutscene.connectors.capcut.read_draft`` (a draft folder) | nothing extra |
| ``srt`` | ``cutscene.connectors.srt.parse_srt`` | nothing extra |
| ``render`` | ``cutscene.core.loudness.measure_loudness`` | ffmpeg |

Error codes this module adds: ``pack_read_only`` (``write`` on a pack that
ships with cutscene), ``reader_missing`` (the reader module is not part of
this install), ``nothing_measured`` (the file gave no target). ``write`` on a
pack outside the output root is refused with ``path_outside_roots``: an
import writes only inside the output root and the cache, like every tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, cast

from cutscene import safefs
from cutscene.config import Config, data_dir
from cutscene.errors import (
    Contradiction,
    InvalidInput,
    NotFound,
    PathRefused,
    Refused,
    ToolError,
    Unavailable,
)
from cutscene.packs.derive import (
    derive_from_measurements,
    measure_cues,
    measure_edl_style,
    measure_loudness_report,
    merge_style,
)
from cutscene.packs.load import load_pack
from cutscene.schemas.pack import PackBundle, StyleSource, StyleTargets
from cutscene.tools.registry import ToolContext, command

__all__ = ["IMPORT_KINDS", "import_timeline", "source_label"]

ImportKind = Literal["otio", "fcpxml", "capcut", "srt", "render"]

IMPORT_KINDS: dict[str, str] = {
    "otio": "an OpenTimelineIO file (.otio)",
    "fcpxml": "a Final Cut Pro 7 XML file (xmeml), as Premiere and Resolve export it",
    "capcut": "a CapCut draft folder",
    "srt": "an SRT subtitle file: caption targets only",
    "render": "a rendered video or audio file: loudness targets only",
}
"""What each import kind reads."""

_INSTALL = {
    "otio": ("otio", "pip install 'cutscene[otio]'"),
}
_DRAFT_FILES = ("draft_content.json", "draft_info.json")


def _reader(module: str, name: str, kind: str) -> Any:
    """Import a reader inside the call; a missing extra becomes ``Unavailable`` with its install command."""
    import importlib

    try:
        found = importlib.import_module(module)
    except ImportError as exc:
        missing = (exc.name or "").split(".")[0]
        if kind in _INSTALL and missing not in ("cutscene", ""):
            feature, fix = _INSTALL[kind]
            raise Unavailable(
                f"reading {IMPORT_KINDS[kind]} needs {missing}, which is not installed",
                feature=feature,
                fix=fix,
            ) from None
        raise ToolError(
            f"the {kind} reader ({module}) is not part of this install: {exc}",
            code="reader_missing",
            fix="reinstall cutscene (pip install --force-reinstall cutscene), or import another kind",
        ) from None
    reader = getattr(found, name, None)
    if reader is None:
        raise ToolError(
            f"{module} has no {name}",
            code="reader_missing",
            fix="reinstall cutscene (pip install --force-reinstall cutscene)",
        )
    return reader


def _file_sha256(path: Path, config: Config) -> str:
    digest = hashlib.sha256()
    with config.open_read(path) as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_label(path: Path, pack: PackBundle) -> str:
    """How a source file is named in ``style.json``: its path inside the pack, else its file name.

    A file kept outside the pack is named by its base name only, so a pack
    never records a folder from the machine it was built on.
    """
    root = pack.root.resolve()
    real = path.resolve()
    try:
        return real.relative_to(root).as_posix()
    except ValueError:
        return real.name


def _hash_of(path: Path, config: Config) -> str | None:
    """sha256 of an imported file, or of a CapCut draft's main file; read through the read roots.

    A draft file that is a link leading out of the read roots is skipped, so
    nothing outside them is read.
    """
    if os.path.isfile(path):
        return _file_sha256(path, config)
    for name in _DRAFT_FILES:
        if not os.path.lexists(path / name):
            continue
        try:
            return _file_sha256(path / name, config)
        except (PathRefused, NotFound):
            continue
    return None


def _measure(kind: str, real: Path, config: Config) -> dict[str, float]:
    if kind == "otio":
        edl = _reader("cutscene.connectors.otio", "read_otio", kind)(real, config=config)
        return measure_edl_style(edl)
    if kind == "fcpxml":
        edl = _reader("cutscene.connectors.fcpxml", "read_fcpxml", kind)(real, config=config)
        return measure_edl_style(edl)
    if kind == "capcut":
        edl = _reader("cutscene.connectors.capcut", "read_draft", kind)(real, config=config)
        return measure_edl_style(edl)
    if kind == "srt":
        parse_srt = _reader("cutscene.connectors.srt", "parse_srt", kind)
        try:
            text = config.read_text(real, encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidInput(
                f"{real.name} is not UTF-8 text: {exc}", fix="save the SRT file as UTF-8"
            ) from None
        return measure_cues(parse_srt(text))
    if kind == "render":
        measure_loudness = _reader("cutscene.core.loudness", "measure_loudness", kind)
        return measure_loudness_report(measure_loudness(config.recheck(real)))
    raise InvalidInput(
        f"import kind {kind!r} is not one of {', '.join(IMPORT_KINDS)}",
        fix='use "otio", "fcpxml", "capcut", "srt" or "render"',
    )


def _writable(pack: PackBundle, config: Config) -> Path:
    """The pack's style.json, when this pack may be written.

    Refuses a pack that ships with cutscene (``pack_read_only``) and a pack
    whose folder is outside the output root and the cache
    (``path_outside_roots``): an import writes only where every tool may.
    """
    root = safefs.canonical(Path(os.path.realpath(pack.root)))
    builtin = safefs.canonical(Path(os.path.realpath(data_dir("packs"))))
    if safefs.inside(root, builtin):
        raise Refused(
            f"pack {pack.pack.name} ships with cutscene and is not changed by an import",
            code="pack_read_only",
            fix="copy it to a folder inside the output root and import into that copy, or "
            "measure without writing (write=False; --dry-run on the command line)",
        )
    target = root / "style.json"
    if not config.can_write(target):
        raise PathRefused(
            f"pack {pack.pack.name} is outside the output root, and an import writes only there",
            fix="measure without writing (write=False; --dry-run on the command line), or set "
            "[roots] output in cutscene.toml to a folder that holds the pack folder",
            details={"pack": pack.pack.name},
        )
    config.resolve_write(target)
    return target


def _write_style(path: Path, style: StyleTargets, config: Config) -> None:
    """Write style.json through ``Config.write_text`` (never through a link at it) and read it back."""
    text = style.to_json(indent=2) + "\n"
    written = config.write_text(path, text)
    back = StyleTargets.from_json(config.read_text(written))
    if back != style:
        raise Contradiction(
            f"{path.name} reads back different from what was written",
            result=style.to_json_dict(),
            fix="check that nothing else writes the pack's style.json, then import again",
        )


def import_timeline(
    pack: str | Path,
    file: Path,
    kind: Literal["otio", "fcpxml", "capcut", "srt", "render"],
    *,
    config: Config,
    write: bool = True,
) -> StyleTargets:
    """Measure one past timeline and return its style targets; with ``write``, merge them into the pack.

    ``file`` goes through ``config.resolve_read`` (a folder for ``capcut``,
    a file otherwise). The returned targets are this file's own, each with
    ``n=1``, and name the file in ``sources``. With ``write`` the pack's
    ``style.json`` becomes ``merge_style(existing, new)``, written atomically
    and read back; a file already imported (same sha256) changes nothing.
    Raises :class:`Unavailable` for a missing extra, :class:`Refused` for a
    pack that ships with cutscene or (with ``write``) lies outside the output
    root and the cache, and :class:`ToolError`
    (``nothing_measured``) when the file shows no target.
    """
    if kind not in IMPORT_KINDS:
        raise InvalidInput(
            f"import kind {kind!r} is not one of {', '.join(IMPORT_KINDS)}",
            fix='use "otio", "fcpxml", "capcut", "srt" or "render"',
        )
    bundle = load_pack(pack, config)
    target_path = _writable(bundle, config) if write else None
    real = config.resolve_read(file, kind="dir" if kind == "capcut" else "file")
    measured = _measure(kind, real, config)
    if not measured:
        raise ToolError(
            f"{real.name} gave no style target",
            code="nothing_measured",
            fix="import a timeline with at least one clip, an SRT with cues, or a render with sound",
        )
    source = StyleSource(file=source_label(real, bundle), kind=kind, sha256=_hash_of(real, config))
    new = derive_from_measurements([measured], sources=[source])
    if target_path is not None:
        _write_style(target_path, merge_style(bundle.style, new), config)
    return new


@command(
    "pack import",
    summary="Measure a past timeline, SRT or render and merge its style targets into a pack's style.json.",
)
def pack_import_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene pack import PACK (--otio|--fcpxml|--capcut|--srt|--render) FILE [--dry-run] [--json]``."""
    parser = argparse.ArgumentParser(prog="cutscene pack import")
    parser.add_argument("pack", help="Pack name, or the path of a pack folder.")
    group = parser.add_mutually_exclusive_group(required=True)
    for kind, what in IMPORT_KINDS.items():
        group.add_argument(f"--{kind}", metavar="FILE", help=f"Import {what}.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Measure and print; do not change style.json."
    )
    parser.add_argument("--json", action="store_true", help="Print the targets as style/1 JSON.")
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    kind = cast(ImportKind, next(k for k in IMPORT_KINDS if getattr(ns, k) is not None))
    found = import_timeline(
        ns.pack, Path(getattr(ns, kind)), kind, config=ctx.config, write=not ns.dry_run
    )
    if ns.json:
        sys.stdout.write(json.dumps(found.to_json_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        for t in found.targets:
            sys.stdout.write(f"{t.name}: {t.value:g} +/- {t.tolerance:g} {t.unit}\n")
        sys.stdout.write(
            f"{len(found.targets)} targets from {found.sources[0].file}"
            + ("; style.json unchanged (dry run)\n" if ns.dry_run else "; merged into style.json\n")
        )
    return 0

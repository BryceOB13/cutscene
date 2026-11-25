"""The renderer's calls into other modules, each imported when it is first needed.

The renderer depends on probe (M1), loudness and beats (M3), the validator
(M4), text, captions, overlays and looks (M6), the audio graph (M7) and the
pack loader (M10). Section 9 of docs/internals/contracts.md lists every call. Each wrapper
imports its module inside the call, so ``cutscene.core.render`` imports on its
own, and a module that is missing from this install turns into an
``unavailable`` error that names it instead of an ``ImportError`` at start.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cutscene.errors import Unavailable

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.core.edl import CardSegment, Edl, Look, Timeline
    from cutscene.safefs import FileArg, WriteLog
    from cutscene.schemas.audio import BeatGrid, LoudnessReport
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle
    from cutscene.schemas.render import (
        AudioResult,
        OverlayLayers,
        PlacedCutaway,
        PlannedRendition,
        RenderPlan,
    )
    from cutscene.schemas.validation import ValidationReport

__all__ = [
    "beat_grid",
    "build_layers",
    "file_fingerprint",
    "look_filters",
    "measure_loudness",
    "media_for_edl",
    "pack_for",
    "probe_file",
    "render_audio",
    "render_card",
    "validate",
]


def _attr(module: str, name: str) -> Any:
    """``module.name``, or :class:`Unavailable` naming the module when it is not installed."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        raise Unavailable(
            f"the renderer needs {module}.{name}, and {module} is not in this install: {exc}",
            feature=module.rsplit(".", 1)[-1],
            fix="install the complete cutscene package (pip install --upgrade cutscene)",
        ) from None
    value = getattr(mod, name, None)
    if value is None:
        raise Unavailable(
            f"the renderer needs {module}.{name}, which this install does not define",
            feature=module.rsplit(".", 1)[-1],
            fix="install the complete cutscene package (pip install --upgrade cutscene)",
        )
    return value


# ---------------------------------------------------------------- M1 probe


def media_for_edl(edl: Edl, config: Config, pack: PackBundle | None) -> dict[str, MediaInfo]:
    """M1: probe every source of an edit. ``{source id: MediaInfo}``."""
    fn = _attr("cutscene.core.probe", "media_for_edl")
    return cast("dict[str, MediaInfo]", fn(edl, config, pack))


def probe_file(path: Path, config: Config) -> MediaInfo:
    """M1: probe one resolved file."""
    fn = _attr("cutscene.core.probe", "probe_file")
    return cast("MediaInfo", fn(path, config=config))


def file_fingerprint(path: Path, config: Config) -> tuple[str, str]:
    """M1: a file's sha256 (or head-and-tail hash above 2 GB) and which kind it is."""
    fn = _attr("cutscene.core.probe", "file_fingerprint")
    sha, kind = fn(path, config)
    return str(sha), str(kind)


# ---------------------------------------------------------------- M3 loudness and beats


def measure_loudness(path: Path | FileArg) -> LoudnessReport:
    """M3: integrated loudness, range and peaks of a file's audio."""
    fn = _attr("cutscene.core.loudness", "measure_loudness")
    return cast("LoudnessReport", fn(path))


def beat_grid(track: Path, config: Config) -> BeatGrid:
    """M3: the beats of a music track (cached by M3)."""
    fn = _attr("cutscene.core.beats", "beat_grid")
    return cast("BeatGrid", fn(track, config=config))


# ---------------------------------------------------------------- M4 validate


def validate(
    edl: Edl, config: Config, pack: PackBundle | None, media: Mapping[str, MediaInfo]
) -> ValidationReport:
    """M4: every problem in the edit, before anything renders."""
    fn = _attr("cutscene.core.validate", "validate")
    return cast("ValidationReport", fn(edl, config=config, pack=pack, media=media))


# ---------------------------------------------------------------- M6 text, overlays, looks


def look_filters(look: Look, config: Config, pack: PackBundle | None) -> list[str]:
    """M6: the ffmpeg filter strings of a look, after the allowlist check."""
    fn = _attr("cutscene.core.looks", "look_filters")
    return [str(f) for f in fn(look, config=config, pack=pack)]


def render_card(
    seg: CardSegment, timeline: Timeline, pack: PackBundle | None, config: Config, out: Path
) -> Path:
    """M6: a full-frame card PNG at master size."""
    fn = _attr("cutscene.core.text", "render_card")
    return Path(fn(seg, timeline=timeline, pack=pack, config=config, out=out))


def build_layers(
    edl: Edl,
    plan: RenderPlan,
    rendition: PlannedRendition,
    config: Config,
    pack: PackBundle | None,
    media: Mapping[str, MediaInfo],
    work_dir: Path,
) -> OverlayLayers:
    """M6: every overlay, cutaway and caption of one rendition, placed in its pixels and frames."""
    fn = _attr("cutscene.core.overlays", "build_layers")
    return cast(
        "OverlayLayers",
        fn(edl, plan, rendition, config=config, pack=pack, media=media, work_dir=work_dir),
    )


# ---------------------------------------------------------------- M7 audio


def render_audio(
    edl: Edl,
    plan: RenderPlan,
    config: Config,
    pack: PackBundle | None,
    media: Mapping[str, MediaInfo],
    work_dir: Path,
    out_dir: Path,
    cutaways: list[PlacedCutaway],
    draft: bool,
    log: WriteLog | None = None,
) -> AudioResult:
    """M7: the whole audio graph, mastered, with its stems (recorded in ``log``)."""
    fn = _attr("cutscene.core.audio", "render_audio")
    return cast(
        "AudioResult",
        fn(
            edl,
            plan,
            config=config,
            pack=pack,
            media=media,
            work_dir=work_dir,
            out_dir=out_dir,
            cutaways=cutaways,
            draft=draft,
            log=log,
        ),
    )


# ---------------------------------------------------------------- M10 packs


def pack_for(edl: Edl, config: Config) -> PackBundle | None:
    """M10: the pack an edit names, or None when it names none."""
    fn = _attr("cutscene.packs.load", "pack_for")
    return cast("PackBundle | None", fn(edl, config))

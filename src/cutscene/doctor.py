"""``cutscene doctor``: what this machine can and cannot do.

The report lists each thing cutscene needs or can use, whether it is here, and
what to install when it is not. Required rows decide the exit code; optional
rows only inform. The report downloads nothing and touches no network.

Two flags do more, and each is its own action: ``--fetch-models`` downloads
speech recognition weights (the only place cutscene does), and ``--ping`` runs
the benchmark's capability probes inside each agent CLI's sandbox, which costs
a few tokens per CLI.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from cutscene import __version__
from cutscene.config import Config
from cutscene.errors import Unavailable
from cutscene.schemas.base import Model

if TYPE_CHECKING:
    from cutscene.tools.registry import ToolContext

__all__ = [
    "REQUIRED_FFMPEG",
    "DoctorCheck",
    "DoctorReport",
    "fetch_models",
    "find_chrome",
    "format_report",
    "ping",
    "run_doctor",
]

REQUIRED_FFMPEG: tuple[str, ...] = (
    "libx264",
    "aac",
    "ffv1",
    "png",
    "overlay",
    "lut3d",
    "loudnorm",
    "ebur128",
    "sidechaincompress",
)
"""ffmpeg features the renderer and the audio graph cannot work without."""

_OPTIONAL_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("mcp", "mcp", "the MCP server (cutscene mcp)"),
    ("opentimelineio", "otio", "OTIO and Final Cut Pro 7 XML export"),
    ("otio_fcp_adapter", "otio", "the Final Cut Pro 7 XML adapter"),
    ("faster_whisper", "asr", "speech recognition on any platform"),
    ("mlx_whisper", "asr-mlx", "speech recognition on Apple Silicon"),
    ("cv2", "reference", "reference-edit analysis"),
    ("yt_dlp", "fetch", "reference videos given as URLs"),
    ("pillow_heif", "photo", "HEIC photos"),
)

_CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
_CHROME_APPS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


class DoctorCheck(Model):
    """One row of the doctor report."""

    name: str = Field(description="What was looked for.", examples=["ffmpeg"])
    ok: bool = Field(description="True when it is present and usable.")
    required: bool = Field(description="True when cutscene cannot do its core job without it.")
    detail: str = Field(description="What was found.", examples=["8.1 at /opt/homebrew/bin/ffmpeg"])
    fix: str | None = Field(default=None, description="What to do when it is missing.")


class DoctorReport(Model):
    """The whole doctor report."""

    ok: bool = Field(description="True when every required row is ok.")
    version: str = Field(description="cutscene's version.")
    python: str = Field(description="Python version.")
    platform: str = Field(description="Operating system and machine type.")
    checks: list[DoctorCheck] = Field(description="Every row, in the order printed.")
    ffmpeg: dict[str, Any] = Field(
        default_factory=dict,
        description="The ffmpeg build's summary: version, configuration hash, HDR routes, missing features.",
    )
    config: dict[str, Any] = Field(default_factory=dict, description="The configuration in force.")
    tools: dict[str, str] = Field(
        default_factory=dict, description="Each tool's state: loaded, or why it did not load."
    )


def find_chrome(config: Config | None = None) -> str | None:
    """Path of a Chrome or Chromium binary: the config's, ``CUTSCENE_CHROME``, ``PATH``, then the usual macOS app folders."""
    candidates: list[str] = []
    if config is not None and config.chrome:
        candidates.append(config.chrome)
    if os.environ.get("CUTSCENE_CHROME"):
        candidates.append(os.environ["CUTSCENE_CHROME"])
    for candidate in candidates:
        resolved = candidate if os.sep in candidate else shutil.which(candidate)
        if resolved and os.path.isfile(resolved) and os.access(resolved, os.X_OK):
            return resolved
    for name in _CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for app in _CHROME_APPS:
        if os.path.isfile(app) and os.access(app, os.X_OK):
            return app
    return None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _writable(folder: Path) -> tuple[bool, str]:
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    if not probe.is_dir():
        return False, f"{probe} is not a folder"
    if not os.access(probe, os.W_OK | os.X_OK):
        return False, f"{probe} is not writable"
    return True, "exists" if folder.exists() else f"will be created under {probe}"


def _ffmpeg_checks(report_ffmpeg: dict[str, Any]) -> list[DoctorCheck]:
    from cutscene.core import ffmpeg as ff

    rows: list[DoctorCheck] = []
    try:
        caps = ff.capabilities()
    except ff.FFmpegNotFound as exc:
        rows.append(
            DoctorCheck(name="ffmpeg", ok=False, required=True, detail="not found", fix=str(exc))
        )
        return rows
    except ff.FFmpegError as exc:
        rows.append(
            DoctorCheck(
                name="ffmpeg",
                ok=False,
                required=True,
                detail=f"found, but it does not run: {exc}",
                fix="reinstall ffmpeg",
            )
        )
        return rows
    report_ffmpeg.update(caps.summary())
    rows.append(
        DoctorCheck(
            name="ffmpeg",
            ok=True,
            required=True,
            detail=f"{caps.version} at {caps.ffmpeg_path} (configuration {caps.configuration_sha256[:12]})",
        )
    )
    missing = [f for f in REQUIRED_FFMPEG if not ff.has(f)]
    rows.append(
        DoctorCheck(
            name="ffmpeg features",
            ok=not missing,
            required=True,
            detail="all of " + ", ".join(REQUIRED_FFMPEG)
            if not missing
            else "missing " + ", ".join(missing),
            fix=None
            if not missing
            else "install a full ffmpeg build (macOS: brew install ffmpeg; Debian or Ubuntu: apt install ffmpeg)",
        )
    )
    routes = list(caps.hdr_routes)
    rows.append(
        DoctorCheck(
            name="HDR to SDR route",
            ok=bool(routes),
            required=False,
            detail=", ".join(routes)
            if routes
            else "none: HLG and PQ sources cannot be rendered on this machine",
            fix=None
            if routes
            else "use an ffmpeg build with libzimg (zscale) or libplacebo, or VideoToolbox on macOS",
        )
    )
    rows.append(
        DoctorCheck(
            name="drawtext",
            ok=True,
            required=False,
            detail=("present" if ff.has("drawtext") else "absent")
            + "; not needed, text is drawn with Pillow or Chrome",
        )
    )
    return rows


def _text_checks(config: Config) -> list[DoctorCheck]:
    rows: list[DoctorCheck] = []
    try:
        import PIL
        from PIL import features

        freetype = bool(features.check("freetype2"))
        rows.append(
            DoctorCheck(
                name="Pillow",
                ok=freetype,
                required=True,
                detail=f"{PIL.__version__}, FreeType {'yes' if freetype else 'no'}",
                fix=None
                if freetype
                else "install a Pillow wheel built with FreeType (pip install --upgrade pillow)",
            )
        )
    except ImportError as exc:
        rows.append(
            DoctorCheck(
                name="Pillow",
                ok=False,
                required=True,
                detail=f"not importable: {exc}",
                fix="pip install pillow",
            )
        )
    chrome = find_chrome(config)
    rows.append(
        DoctorCheck(
            name="Chrome",
            ok=chrome is not None,
            required=False,
            detail=chrome
            or "not found: HTML card and caption templates cannot be drawn; plain text still works",
            fix=None
            if chrome
            else "install Chrome or Chromium, or set [chrome] path in cutscene.toml",
        )
    )
    node, npm = shutil.which("node"), shutil.which("npm")
    rows.append(
        DoctorCheck(
            name="node and npm",
            ok=bool(node and npm),
            required=False,
            detail=f"node at {node}, npm at {npm}"
            if node and npm
            else "not found: the Remotion export cannot be checked by rendering",
            fix=None if node and npm else "install Node.js 20 or newer",
        )
    )
    return rows


def _asr_checks(config: Config, offline: bool) -> list[DoctorCheck]:
    rows: list[DoctorCheck] = []
    status_fn = None
    try:
        transcribe = importlib.import_module("cutscene.core.transcribe")
        status_fn = getattr(transcribe, "engine_status", None)
    except Exception as exc:  # noqa: BLE001 - the report must still print
        absent = isinstance(exc, ModuleNotFoundError) and exc.name == "cutscene.core.transcribe"
        if not absent:
            rows.append(
                DoctorCheck(
                    name="speech recognition",
                    ok=False,
                    required=False,
                    detail=f"the transcribe module did not load: {type(exc).__name__}: {exc}",
                )
            )
            return rows
    if status_fn is None:
        engines = [
            name
            for name, module in (
                ("mlx-whisper", "mlx_whisper"),
                ("faster-whisper", "faster_whisper"),
            )
            if _has_module(module)
        ]
        if shutil.which("whisper-cli") or shutil.which("whisper-cpp"):
            engines.append("whisper.cpp")
        rows.append(
            DoctorCheck(
                name="speech recognition",
                ok=bool(engines),
                required=False,
                detail=("engines installed: " + ", ".join(engines))
                if engines
                else "no engine installed",
                fix=None
                if engines
                else "pip install 'cutscene[asr]' (or 'cutscene[asr-mlx]' on Apple Silicon)",
            )
        )
        return rows
    try:
        statuses = status_fn(config=config, offline=offline)
    except Exception as exc:  # noqa: BLE001 - the report must still print
        rows.append(
            DoctorCheck(
                name="speech recognition",
                ok=False,
                required=False,
                detail=f"engine status failed: {type(exc).__name__}: {exc}",
            )
        )
        return rows
    any_ready = False
    for st in statuses:
        available = bool(getattr(st, "available", False))
        cached = getattr(st, "model_cached", None)
        ready = available and (cached is not False if offline else True)
        any_ready = any_ready or ready
        bits = [str(getattr(st, "detail", "") or ("installed" if available else "not installed"))]
        if getattr(st, "default", False):
            bits.append("default")
        if offline and available:
            bits.append(
                "model weights cached"
                if cached
                else "model weights not cached: the first run would download them"
            )
        rows.append(
            DoctorCheck(
                name=f"speech recognition: {getattr(st, 'engine', '?')}",
                ok=ready,
                required=False,
                detail="; ".join(b for b in bits if b),
                fix=getattr(st, "fix", None),
            )
        )
    if not any_ready:
        rows.append(
            DoctorCheck(
                name="speech recognition",
                ok=False,
                required=False,
                detail="no engine is ready" + (" without a download" if offline else ""),
                fix="pip install 'cutscene[asr]' (or 'cutscene[asr-mlx]' on Apple Silicon)",
            )
        )
    return rows


def _package_checks() -> list[DoctorCheck]:
    rows = []
    for module, extra, purpose in _OPTIONAL_PACKAGES:
        if module == "mlx_whisper" and not (
            sys.platform == "darwin" and platform.machine() == "arm64"
        ):
            continue
        present = _has_module(module)
        rows.append(
            DoctorCheck(
                name=f"extra: {extra} ({module})",
                ok=present,
                required=False,
                detail=("installed" if present else "not installed") + f"; used for {purpose}",
                fix=None if present else f"pip install 'cutscene[{extra}]'",
            )
        )
    return rows


def _config_checks(config: Config) -> list[DoctorCheck]:
    rows = [
        DoctorCheck(
            name="config",
            ok=True,
            required=True,
            detail=f"loaded from {config.source}"
            if config.source
            else "defaults (no cutscene.toml found)",
        )
    ]
    missing = [config.display_path(p) for p in config.footage_roots if not p.is_dir()]
    rows.append(
        DoctorCheck(
            name="footage roots",
            ok=not missing,
            required=False,
            detail=", ".join(config.display_path(p) for p in config.footage_roots)
            + (f" (missing: {', '.join(missing)})" if missing else ""),
            fix=None
            if not missing
            else "create the folder, or fix [roots] footage in cutscene.toml",
        )
    )
    if config.output_root is None:
        rows.append(
            DoctorCheck(
                name="output root",
                ok=False,
                required=True,
                detail="none configured: every render, export and report is refused",
                fix="pass --out <folder>, or set [roots] output in cutscene.toml",
            )
        )
    else:
        ok, why = _writable(config.output_root)
        rows.append(
            DoctorCheck(
                name="output root",
                ok=ok,
                required=True,
                detail=f"{config.display_path(config.output_root)}: {why}",
                fix=None if ok else "choose a writable folder with [roots] output in cutscene.toml",
            )
        )
    ok, why = _writable(config.cache_dir)
    rows.append(
        DoctorCheck(
            name="cache",
            ok=ok,
            required=True,
            detail=f"{config.display_path(config.cache_dir)}: {why}",
            fix=None
            if ok
            else "set [cache] dir in cutscene.toml or CUTSCENE_CACHE_DIR to a writable folder",
        )
    )
    return rows


def run_doctor(config: Config, *, offline: bool = False) -> DoctorReport:
    """Build the doctor report for a configuration.

    ``offline`` also asks whether everything a run needs is already on the
    machine: speech recognition weights in particular, which are downloaded on
    first use.
    """
    from cutscene.tools.registry import load_tools
    from cutscene.tools.table import TOOL_TABLE

    ffmpeg_summary: dict[str, Any] = {}
    checks: list[DoctorCheck] = [
        DoctorCheck(
            name="python",
            ok=sys.version_info >= (3, 10),
            required=True,
            detail=platform.python_version(),
            fix=None if sys.version_info >= (3, 10) else "use Python 3.10 or newer",
        )
    ]
    checks += _ffmpeg_checks(ffmpeg_summary)
    checks += _text_checks(config)
    checks += _asr_checks(config, offline)
    checks += _package_checks()
    checks += _config_checks(config)
    failed = load_tools()
    tools = {row.name: failed.get(row.name, "loaded") for row in TOOL_TABLE}
    loaded = sum(1 for state in tools.values() if state == "loaded")
    checks.append(
        DoctorCheck(
            name="tools",
            ok=loaded == len(tools),
            required=False,
            detail=f"{loaded} of {len(tools)} loaded"
            + (
                ""
                if loaded == len(tools)
                else "; not in this build: "
                + ", ".join(n for n, s in tools.items() if s != "loaded")
            ),
        )
    )
    return DoctorReport(
        ok=all(c.ok for c in checks if c.required),
        version=__version__,
        python=platform.python_version(),
        platform=f"{platform.system()} {platform.release()} {platform.machine()}",
        checks=checks,
        ffmpeg=ffmpeg_summary,
        config=config.describe(),
        tools=tools,
    )


def format_report(report: DoctorReport) -> str:
    """The report as text for a terminal."""
    lines = [f"cutscene {report.version} on Python {report.python}, {report.platform}", ""]
    width = max(len(c.name) for c in report.checks)
    for c in report.checks:
        mark = "ok  " if c.ok else ("FAIL" if c.required else "--  ")
        lines.append(f"  {mark} {c.name.ljust(width)}  {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"       {' ' * width}  fix: {c.fix}")
    lines.append("")
    not_ok = [c for c in report.checks if c.required and not c.ok]
    if not_ok:
        lines.append(
            f"{len(not_ok)} required item(s) missing: " + ", ".join(c.name for c in not_ok)
        )
    else:
        optional = sum(1 for c in report.checks if not c.required and not c.ok)
        lines.append(
            "Ready."
            + (
                f" {optional} optional item(s) are not available; see the rows marked --."
                if optional
                else ""
            )
        )
    return "\n".join(lines) + "\n"


def fetch_models(ctx: ToolContext) -> int:
    """``cutscene doctor --fetch-models``: download the default engine's speech recognition weights.

    The download itself belongs to the transcribe module
    (``cutscene.core.transcribe.fetch_models``). Returns a process exit code
    and raises :class:`cutscene.errors.Unavailable` when that module is not in
    this build.
    """
    try:
        transcribe = importlib.import_module("cutscene.core.transcribe")
    except ImportError as exc:
        raise Unavailable(
            f"speech recognition is not in this build: {exc}",
            feature="transcribe",
            fix="install a build of cutscene that includes cutscene.core.transcribe",
        ) from None
    fetch = getattr(transcribe, "fetch_models", None)
    if fetch is None:
        raise Unavailable(
            "this build's transcribe module cannot fetch model weights",
            feature="transcribe.fetch_models",
            fix="update cutscene",
        )
    statuses = fetch(config=ctx.config)
    ready = False
    for st in statuses:
        cached = bool(getattr(st, "model_cached", False))
        ready = ready or cached
        sys.stdout.write(
            f"{getattr(st, 'engine', '?')}: {getattr(st, 'model', None) or 'default model'}: "
            f"{'weights on disk' if cached else getattr(st, 'detail', 'not fetched')}\n"
        )
    return 0 if ready else 1


def ping(ctx: ToolContext) -> int:
    """``cutscene doctor --ping``: run the benchmark's capability probes.

    The probes belong to the benchmark (``cutscene.bench.isolation.ping``):
    a real image-tool call, the HDR route, plate rendering and the MCP read
    fence, inside each agent CLI's sandbox, plus the measured token overhead
    of the MCP tool list per client. Returns a process exit code and raises
    :class:`cutscene.errors.Unavailable` when the benchmark is not in this build.
    """
    try:
        isolation = importlib.import_module("cutscene.bench.isolation")
    except ImportError as exc:
        raise Unavailable(
            f"the capability probes ship with the benchmark, which is not in this build: {exc}",
            feature="bench.isolation",
            fix="install a build of cutscene that includes cutscene.bench",
        ) from None
    run = getattr(isolation, "ping", None)
    if run is None:
        raise Unavailable(
            "this build's benchmark has no capability probes",
            feature="bench.isolation.ping",
            fix="update cutscene",
        )
    return int(run(ctx))

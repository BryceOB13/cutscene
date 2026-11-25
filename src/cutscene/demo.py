"""The demo: the whole editing loop on the committed sample set, with no API key and no network. Owned by module D1.

``cutscene demo [--out DIR] [--json]`` runs the steps an agent would run, in
the guide's order, through the same tool registry an agent calls:

1. ``probe`` on every media folder of the set.
2. ``transcribe`` with the fixture engine, on each file a transcript fixture
   (``fixtures/*.words.json``) names. A set with no fixture skips the step.
3. ``beat_grid`` on the music the edits use.
4. ``load_context`` on the ``example-studio`` pack.
5. One ``contact_sheet`` overview of every video file.
6. For each edit list: ``render`` with the spec when ``RenderInput`` has the
   compound fields (``task`` and ``spec``), which validates, renders and checks
   in one call; otherwise ``validate_edl``, ``render`` and ``run_checks``. Every
   render is a final at the edit's own small size.
7. ``export`` of one edit to SRT (when it has captions), Final Cut Pro 7 XML
   and OpenTimelineIO (when the ``otio`` extra is installed).
8. ``estimate_cost`` for one model.

Every call goes through :func:`cutscene.tools.registry.call_tool` with a
``ToolContext`` whose ``call_log`` is ``<out>/calls.jsonl``, so the demo shows
the envelopes, and the token counts, an agent would receive. Each step's
compact envelope is measured with :func:`cutscene.tokens.json_tokens` and held
to its budget from :mod:`cutscene.profiles`; a step over budget is a failed
step. No model runs, so the demo spends no model tokens.

The sample set is ``examples/media/`` with a ``sample/1`` manifest. Until it is
committed, the demo raises ``Unavailable`` with code ``sample_set_missing``. It
never falls back to the generated test set: generated footage is for automated
tests only. ``media_root`` and ``edits_dir`` exist for those tests and for
measurements on other folders.

The demo works in a project folder at ``out``: the set's files are hard-linked
there (copied when a link is not possible), renders go to ``out/out/``, and
result paths print relative to ``out``, the layout the default configuration
uses. The set itself is only read.

Error codes: ``sample_set_missing`` (unavailable), ``invalid_input`` (an
output folder inside the media folder, an output folder that already holds
files an earlier demo did not make, or an edits folder with no edit list).

A contact sheet's image is held to the profile's ``sheet_image_budget`` as
well as its result budget; an image over it is a failed step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import Field

from cutscene.config import Config, data_dir, explicit_config
from cutscene.errors import (
    CutsceneError,
    InvalidInput,
    Status,
    ToolError,
    Unavailable,
    reinstall_hint,
)
from cutscene.schemas.base import Model
from cutscene.schemas.cost import Profile
from cutscene.schemas.media import SampleManifest
from cutscene.tokens import json_tokens
from cutscene.tools.registry import Envelope, ToolContext, call_tool, command, load_tools

__all__ = [
    "DEMO_LIMIT_S",
    "DEMO_MODEL",
    "DEMO_PACK",
    "DemoReport",
    "DemoStep",
    "demo_command",
    "format_report",
    "run_demo",
]

DEMO_LIMIT_S = 60.0
"""The demo must finish within this many seconds on GitHub's runners; the CI step enforces it."""

DEMO_PACK = "example-studio"
"""The context pack the demo loads."""

DEMO_MODEL = "claude-sonnet-5-5"
"""The model the demo's ``estimate_cost`` step prices. The newest snapshot's first model stands in when it is absent."""

MODEL_TOKENS_LINE = "model tokens: 0 (no model runs in the demo)"

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mxf"})
AUDIO_SUFFIXES = frozenset({".wav", ".m4a", ".mp3", ".aac", ".flac", ".aif", ".aiff", ".ogg"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff", ".webp"})
MEDIA_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES | IMAGE_SUFFIXES

SPEC_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("talking_head", "talking_head"),
    ("interview", "talking_head"),
    ("event_recap", "talking_head"),
    ("lineup", "lineup"),
    ("ramp", "ramp"),
    ("grade", "grade"),
)
"""Edit file name prefix to spec format. An edit whose name matches none is checked as ``free``."""

_SYNTH_GENERATOR = "cutscene.core.synth"
_SKIP_DIRS = frozenset({"out", ".cache", "__pycache__"})


class DemoStep(Model):
    """One tool call of the demo."""

    name: str = Field(description="The step: the tool, then the edit or target it ran on.")
    status: Status = Field(
        description="The envelope's status; error for an ok envelope whose result says ok is false or that is over budget."
    )
    elapsed_ms: int = Field(ge=0, description="Wall time of the call.")
    summary: str = Field(description="One line on what the step returned.")
    tokens: int = Field(ge=0, description="json_tokens of the step's compact envelope.")
    image_tokens: int = Field(
        default=0, ge=0, description="Estimated image tokens of a contact sheet, for Anthropic."
    )


class DemoReport(Model):
    """What one demo run did and what it handed over."""

    steps: list[DemoStep] = Field(description="Every step, in the guide's order.")
    outputs: list[str] = Field(description="Paths of the files the demo made.")
    elapsed_s: float = Field(ge=0.0, description="Wall time of the whole run.")
    ok: bool = Field(description="True when every step is ok.")
    profile: Profile = Field(description="The profile the run used.")
    handed_tokens: int = Field(ge=0, description="Sum of the steps' tokens.")
    image_tokens: int = Field(ge=0, description="Sum of the steps' image tokens.")
    call_log: str = Field(description="Path of calls.jsonl, one line per tool call.")
    skipped: list[str] = Field(
        default_factory=list,
        description="Steps left out because the set has nothing for them, one line each.",
    )


@dataclass
class _Media:
    """The set the demo runs on."""

    root: Path
    files: list[str]
    sample: bool
    generated: bool
    edits: list[Path] = field(default_factory=list)


@dataclass
class _Run:
    """Shared state of one demo run."""

    ctx: ToolContext
    profiles: ModuleType
    generated: bool
    project: Path
    progress: Callable[[float, float | None, str], None] | None
    total: int
    done: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def tick(self, message: str) -> None:
        with self.lock:
            self.done += 1
            done = self.done
        if self.progress is not None:
            self.progress(float(done), float(self.total), message)


# ---------------------------------------------------------------- helpers


def _import_profiles() -> ModuleType:
    """T1's module, imported when the demo runs."""
    try:
        import cutscene.profiles as profiles
    except ImportError as exc:  # pragma: no cover - T1 ships in the same package
        raise ToolError(
            f"cutscene.profiles did not import ({exc}); the demo reads its budgets and profile there",
            code="internal",
            fix="reinstall cutscene: " + reinstall_hint(),
        ) from exc
    return profiles


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _sample_root() -> Path:
    return data_dir("examples") / "media"


def _missing(message: str) -> Unavailable:
    return Unavailable(
        message,
        code="sample_set_missing",
        fix="the sample set ships as examples/media/ with manifest.json in sample/1; reinstall cutscene, or pass a media folder to run_demo",
    )


def _sample_media() -> _Media:
    """The committed sample set, checked file by file against its manifest."""
    root = _sample_root()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise _missing(
            "the sample set is missing: examples/media/manifest.json does not exist in this build"
        )
    doc = _read_json(manifest_path)
    try:
        manifest = SampleManifest.model_validate(doc)
    except ValueError as exc:
        raise _missing(
            f"examples/media/manifest.json is not a sample/1 manifest ({str(exc).splitlines()[0]})"
        ) from None
    files: list[str] = []
    for entry in manifest.files:
        path = root / entry.path
        if not path.is_file():
            raise _missing(f"the sample set file {entry.path} is missing")
        if path.stat().st_size != entry.size_bytes or _sha256(path) != entry.sha256:
            raise _missing(f"the sample set file {entry.path} does not match its manifest")
        files.append(entry.path)
    for extra in (manifest.license, "manifest.json"):
        if (root / extra).is_file():
            files.append(extra)
    files.extend(_fixture_files(root))
    edits = [(root / rel).resolve() for rel in manifest.edits]
    return _Media(root=root, files=sorted(set(files)), sample=True, generated=False, edits=edits)


def _fixture_files(root: Path) -> list[str]:
    folder = root / "fixtures"
    if not folder.is_dir():
        return []
    return [p.relative_to(root).as_posix() for p in sorted(folder.glob("*.words.json"))]


def _folder_media(root: Path, project: Path) -> _Media:
    """Every regular file of a media folder, for tests and measurements."""
    if not root.is_dir():
        raise InvalidInput(
            f"the media folder {root} does not exist",
            fix="pass a folder of clips, audio and photos",
        )
    files: list[str] = []
    real_project = project.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in _SKIP_DIRS
            and (here / d).resolve() != real_project
        )
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = here / name
            if path.is_file():
                files.append(path.relative_to(root).as_posix())
    manifest = _read_json(root / "manifest.json")
    generated = isinstance(manifest, dict) and manifest.get("generator") == _SYNTH_GENERATOR
    sample = isinstance(manifest, dict) and manifest.get("schema") == "sample/1"
    edits: list[Path] = []
    if sample:
        try:
            edits = [
                (root / rel).resolve() for rel in SampleManifest.model_validate(manifest).edits
            ]
        except ValueError:
            edits = []
    return _Media(root=root, files=files, sample=sample, generated=generated, edits=edits)


def _stage(media: _Media, project: Path) -> None:
    """Copy the set's files into the project folder, keeping their relative paths.

    Copies, not hard links: cutscene refuses to read a file with more than one
    link (docs/internals/contracts.md section 4.2), because another name for it may lie
    outside the roots. A file already there with the same bytes is kept.
    """
    for rel in media.files:
        src = media.root / rel
        dest = project / rel
        try:
            if dest.exists():
                same = dest.samefile(src)
                if (
                    not same
                    and dest.stat().st_nlink == 1
                    and dest.stat().st_size == src.stat().st_size
                    and _sha256(dest) == _sha256(src)
                ):
                    continue
                dest.unlink()
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        except OSError as exc:
            raise ToolError(
                f"could not place {rel} in the demo folder: {exc.strerror or exc}",
                code="io_error",
                fix="pass --out with a folder you can write to",
            ) from exc


def _project_config(config: Config, project: Path) -> Config:
    """The demo's own configuration: the project folder as footage root, ``out/`` as output root."""
    pack_dirs: list[Path] = list(config.pack_dirs)
    shipped = data_dir("packs")
    if shipped.is_dir() and shipped not in pack_dirs:
        pack_dirs.append(shipped)
    built = explicit_config(
        [project],
        project / "out",
        base_dir=project,
        cache_dir=project / "out" / ".cache",
        pack_dirs=pack_dirs,
    )
    update: dict[str, Any] = {"asr_engine": "fixture"}
    for name in ("ffmpeg", "ffprobe", "chrome", "asr_model", "profile", "budget_tokens"):
        if name in type(config).model_fields and name in type(built).model_fields:
            update[name] = getattr(config, name)
    return built.model_copy(update=update)


def _spec_for(name: str) -> dict[str, Any]:
    stem = name.lower()
    for prefix, fmt in SPEC_BY_PREFIX:
        if stem.startswith(prefix):
            return {"format": fmt}
    return {"format": "free"}


def _load_edits(paths: Iterable[Path]) -> list[tuple[str, dict[str, Any]]]:
    edits: list[tuple[str, dict[str, Any]]] = []
    for path in paths:
        doc = _read_json(path)
        if isinstance(doc, dict) and doc.get("schema") == "edl/1":
            edits.append((path.stem, doc))
    return edits


def _edit_paths(media: _Media, edits_dir: Path | None) -> list[Path]:
    if edits_dir is not None:
        if not edits_dir.is_dir():
            raise InvalidInput(
                f"the edits folder {edits_dir} does not exist",
                fix="pass a folder of edl/1 files",
            )
        return sorted(edits_dir.glob("*.json"))
    if media.edits:
        return media.edits
    return sorted((data_dir("examples") / "demo").glob("*.json"))


def _default_of(model: type[Model], name: str) -> Any:
    info = model.model_fields.get(name)
    return None if info is None else info.default


def _render_is_compound() -> bool:
    from cutscene.schemas.tools import RenderInput

    fields = RenderInput.model_fields
    return "task" in fields and "spec" in fields


def _clip(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------- budgets and summaries


def _budget(run: _Run, tool: str, result: Mapping[str, Any], payload: Mapping[str, Any]) -> int:
    """The step's budget from T1's ``budget_for``, sized by what the result holds."""
    profiles = run.profiles
    budget_for = profiles.budget_for
    if tool == "probe":
        return int(
            budget_for("probe", generated_set=run.generated, rows=len(result.get("rows", [])))
        )
    if tool == "transcribe":
        from cutscene.schemas.tools import TranscribeInput

        tokens = payload.get("budget_tokens") or _default_of(TranscribeInput, "budget_tokens")
        if tokens is None:
            tokens = profiles.settings(run.ctx.config).transcript_budget_tokens
        return int(budget_for("transcribe", budget_tokens=int(tokens)))
    if tool == "contact_sheet":
        return int(
            budget_for(
                "contact_sheet",
                generated_set=run.generated,
                files=len(result.get("files", [])),
            )
        )
    if tool == "load_context":
        from cutscene.schemas.tools import LoadContextInput

        tokens = payload.get("budget_tokens") or _default_of(LoadContextInput, "budget_tokens")
        return int(budget_for("load_context", budget_tokens=int(tokens or 1500)))
    if tool == "validate_edl":
        return int(budget_for("validate_edl", issues=len(result.get("issues", []))))
    if tool == "render":
        return int(budget_for("render", issues=len(result.get("problems", []))))
    if tool == "run_checks":
        listed = 0
        if profiles.settings(run.ctx.config).checks_detail == "all":
            listed = int(result.get("passed", 0))
        return int(
            budget_for("run_checks", issues=len(result.get("problems", [])), checks_listed=listed)
        )
    return int(budget_for(tool))


def _image_budget(run: _Run, tool: str) -> int | None:
    """The profile's ``sheet_image_budget`` for a contact sheet's image, else ``None``."""
    if tool != "contact_sheet":
        return None
    value = getattr(run.profiles.settings(run.ctx.config), "sheet_image_budget", None)
    return int(value) if isinstance(value, int) else None


def _error_budget(run: _Run, envelope: Envelope) -> int:
    """T1's budget for an envelope that is not ``ok``: 500 tokens, or per issue for an invalid payload."""
    issues = 0
    if envelope.error is not None and envelope.error.details:
        listed = envelope.error.details.get("issues")
        issues = len(listed) if isinstance(listed, list) else 0
    error_budget = getattr(run.profiles, "error_budget", None)
    if callable(error_budget):
        return int(error_budget(issues))
    budget = int(run.profiles.ERROR_BUDGET)
    if issues:
        budget = max(budget, int(run.profiles.budget_for("validate_edl", issues=issues)))
    return budget


def _count_kinds(rows: Sequence[Sequence[Any]], columns: Sequence[str]) -> str:
    try:
        index = list(columns).index("kind")
    except ValueError:
        return f"{len(rows)} files"
    counts: dict[str, int] = {}
    for row in rows:
        kind = str(row[index]) if index < len(row) else "other"
        counts[kind] = counts.get(kind, 0) + 1
    return ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))


def _check_split(report: Any, base: Path | None) -> str | None:
    """``hard checks 18 of 18, style targets 9 of 13`` from a ``checks.json``, or None.

    A render's result counts every check together. The demo prints the hard
    ones apart from the soft ones, so that a pack's style targets, which an
    edit may leave on purpose, do not read as a failed render.
    """
    if not isinstance(report, str) or base is None:
        return None
    try:
        rows = json.loads((base / report).read_text(encoding="utf-8")).get("checks")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(rows, list) or not all(isinstance(r, Mapping) for r in rows):
        return None
    hard = [r for r in rows if r.get("hard")]
    soft = [r for r in rows if not r.get("hard")]
    text = f"hard checks {sum(1 for r in hard if r.get('ok'))} of {len(hard)}"
    if soft:
        name = "style targets" if all(r.get("layer") == "style" for r in soft) else "soft checks"
        text += f", {name} {sum(1 for r in soft if r.get('ok'))} of {len(soft)}"
    return text


def _summary(
    tool: str,
    result: Mapping[str, Any],
    *,
    base: Path | None = None,
    payload: Mapping[str, Any] | None = None,
) -> str:
    """One line on what a tool returned.

    ``base`` is the project folder, for reading a render's check report.
    ``payload`` is what the tool was called with.
    """
    if tool == "probe":
        kinds = _count_kinds(result.get("rows", []), result.get("columns", []))
        return f"{result.get('count', 0)} media files ({kinds})"
    if tool == "transcribe":
        return (
            f"{result.get('words', 0)} words from {result.get('count', 0)} file(s), "
            f"{result.get('text_tokens', 0)} tokens of text, engine {result.get('engine')}"
        )
    if tool == "beat_grid":
        return (
            f"{float(result.get('bpm', 0.0)):.1f} BPM, {result.get('beat_count', 0)} beats, "
            f"first beat {float(result.get('first_beat_s', 0.0)):.3f} s, "
            f"bar {float(result.get('bar_length_s', 0.0)):.2f} s"
        )
    if tool == "load_context":
        return (
            f"{result.get('pack')}: brief of {result.get('tokens', 0)} tokens, "
            f"{result.get('targets', 0)} style targets, {result.get('assets', 0)} assets"
        )
    if tool == "contact_sheet":
        anthropic = (result.get("image_tokens") or {}).get("anthropic", 0)
        return (
            f"{len(result.get('times', []))} tiles, {result.get('width')}x{result.get('height')} px, "
            f"about {anthropic} image tokens"
        )
    if tool == "validate_edl":
        if result.get("ok"):
            return (
                f"valid: {result.get('frames', 0)} frames, "
                f"{float(result.get('duration_s') or 0.0):.2f} s, {result.get('warnings', 0)} warnings"
            )
        first = (result.get("issues") or [{}])[0]
        return _clip(
            f"{result.get('errors', 0)} errors; first: {first.get('path', '')} {first.get('message', '')}"
        )
    if tool == "render":
        if result.get("ok") is False:
            problems = result.get("problems") or [{}]
            first = problems[0]
            return _clip(
                f"stopped at {result.get('stage')}: {len(problems)} problem(s); first: "
                f"{first.get('name') or first.get('path', '')} {first.get('detail') or first.get('message', '')}"
            )
        parts = [
            f"{len(result.get('files', []))} file(s)",
            f"{result.get('frames', 0)} frames",
            f"{float(result.get('duration_s', 0.0)):.2f} s",
        ]
        if result.get("lufs") is not None:
            parts.append(f"{float(result['lufs']):.1f} LUFS")
        if result.get("on_beat") is not None:
            parts.append(f"{result['on_beat']} of {result.get('cuts', 0)} cuts on the beat")
        if result.get("provenance"):
            parts.append("provenance written")
        checks = result.get("checks")
        if isinstance(checks, Mapping):
            parts.append(
                _check_split(checks.get("report"), base)
                or f"checks {checks.get('passed', 0)} of {checks.get('total', 0)} passed"
            )
        return ", ".join(parts)
    if tool == "run_checks":
        if result.get("ok"):
            soft = len(result.get("problems", []))
            tail = f", {soft} soft notes" if soft else ""
            return (
                f"{result.get('passed', 0)} of {result.get('total', 0)} passed "
                f"({result.get('check_set')}){tail}"
            )
        names = sorted(
            {str(p.get("name")) for p in result.get("problems", []) if not p.get("soft")}
        )
        return _clip(
            f"{result.get('failed', 0)} failed, {result.get('skipped', 0)} skipped of "
            f"{result.get('total', 0)}: {', '.join(names)}"
        )
    if tool == "export":
        trip = result.get("round_trip")
        reading = (
            "reads back the same"
            if trip is True
            else "reads back different"
            if trip is False
            else "no readback here"
        )
        return (
            f"{len(result.get('files', []))} file(s), {result.get('kept', 0)} parts kept, "
            f"{len(result.get('approximated', []))} approximated, {len(result.get('dropped', []))} dropped, {reading}"
        )
    if tool == "estimate_cost":
        total = result.get("total_tokens") or {}
        usd = result.get("list_usd") or {}
        dollars = (
            f", ${float(usd.get('low', 0.0)):.2f} to ${float(usd.get('high', 0.0)):.2f}"
            if usd
            else ", price n/a"
        )
        model = (payload or {}).get("model")
        priced = f" at {model} list prices" if model and usd else ""
        return _clip(
            f"{result.get('label')}: {int(total.get('low', 0)):,} to {int(total.get('high', 0)):,} tokens{dollars}{priced}"
        )
    return "ok"


def _result_failed(tool: str, result: Mapping[str, Any]) -> bool:
    if tool in ("validate_edl", "run_checks", "render"):
        return result.get("ok") is False
    if tool == "export":
        return result.get("round_trip") is False
    return False


# ---------------------------------------------------------------- one step


def _step(
    run: _Run, name: str, tool: str, payload: dict[str, Any]
) -> tuple[DemoStep, dict[str, Any] | None]:
    """Call one tool, measure its envelope and hold it to its budget."""
    started = time.perf_counter()
    envelope = call_tool(tool, payload, run.ctx)
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    compact = envelope.to_compact_dict()
    tokens = int(json_tokens(compact))
    result: dict[str, Any] | None = None
    image_tokens = 0
    status: Status = envelope.status
    if envelope.status == "ok" and isinstance(envelope.result, dict):
        result = envelope.result
        summary = _summary(tool, result, base=run.ctx.config.base_dir, payload=payload)
        budget = _budget(run, tool, result, payload)
        image = result.get("image_tokens")
        if isinstance(image, Mapping):
            image_tokens = int(image.get("anthropic", 0) or 0)
        if _result_failed(tool, result):
            status = "error"
    else:
        error = envelope.error
        code = error.code if error is not None else envelope.status
        message = error.message if error is not None else ""
        summary = _clip(f"{code}: {message}")
        budget = _error_budget(run, envelope)
    if tokens > budget:
        status = "error"
        summary = _clip(f"over budget: {tokens} tokens against {budget}; {summary}")
    image_budget = _image_budget(run, tool)
    if image_budget is not None and image_tokens > image_budget:
        status = "error"
        summary = _clip(
            f"image over budget: {image_tokens} image tokens against {image_budget}; {summary}"
        )
    step = DemoStep(
        name=name,
        status=status,
        elapsed_ms=elapsed_ms,
        summary=summary,
        tokens=tokens,
        image_tokens=image_tokens,
    )
    run.tick(f"{name}: {status}")
    return step, result


# ---------------------------------------------------------------- the edits


@dataclass
class _EditRun:
    steps: list[DemoStep] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)


def _rendered_outputs(run: _Run, result: Mapping[str, Any]) -> tuple[list[str], str | None]:
    outputs: list[str] = []
    folder: str | None = None
    for item in result.get("files", []):
        path = str(item.get("path", ""))
        if not path:
            continue
        outputs.append(str(run.project / path))
        folder = Path(path).parent.as_posix()
    return outputs, folder


def _one_edit(run: _Run, name: str, doc: dict[str, Any], compound: bool) -> _EditRun:
    spec = _spec_for(name)
    out = f"out/{name}"
    done = _EditRun()
    render_payload: dict[str, Any] = {"edl": doc, "out_dir": out, "draft": False, "overwrite": True}
    if compound:
        render_payload["spec"] = spec
        step, result = _step(run, f"render {name}", "render", render_payload)
        done.steps.append(step)
        if result is not None:
            files, _ = _rendered_outputs(run, result)
            done.outputs.extend(files)
            sheet = result.get("review_sheet")
            if isinstance(sheet, str) and sheet:
                done.outputs.append(str(run.project / sheet))
        return done

    step, valid = _step(run, f"validate_edl {name}", "validate_edl", {"edl": doc, "spec": spec})
    done.steps.append(step)
    if step.status != "ok" or valid is None:
        return done
    step, rendered = _step(run, f"render {name}", "render", render_payload)
    done.steps.append(step)
    if step.status != "ok" or rendered is None:
        return done
    files, folder = _rendered_outputs(run, rendered)
    done.outputs.extend(files)
    if folder is None:
        return done
    checks_payload: dict[str, Any] = {"out_dir": folder, "spec": spec}
    if isinstance(doc.get("pack"), str):
        checks_payload["pack"] = doc["pack"]
    step, checked = _step(run, f"run_checks {name}", "run_checks", checks_payload)
    done.steps.append(step)
    report = (checked or {}).get("report")
    if isinstance(report, str) and report:
        done.outputs.append(str(run.project / report))
    return done


def _music_of(edits: Sequence[tuple[str, dict[str, Any]]], media: _Media) -> str | None:
    """The music the edits use, else the set's first audio file."""
    for _, doc in edits:
        audio = doc.get("audio")
        music = audio.get("music") if isinstance(audio, dict) else None
        if isinstance(music, dict) and isinstance(music.get("file"), str):
            path = music["file"]
            if path in media.files:
                return str(path)
    for rel in media.files:
        if Path(rel).suffix.lower() in AUDIO_SUFFIXES:
            return rel
    return None


def _transcript_sources(media: _Media) -> list[str]:
    """Media files that a transcript fixture names as its source."""
    sources: list[str] = []
    for rel in media.files:
        if not (rel.startswith("fixtures/") and rel.endswith(".words.json")):
            continue
        doc = _read_json(media.root / rel)
        source = doc.get("source") if isinstance(doc, dict) else None
        if isinstance(source, str) and source in media.files and source not in sources:
            sources.append(source)
    return sorted(sources)


def _estimate_model() -> str:
    try:
        from cutscene.cost.prices import load_snapshot

        snapshot = load_snapshot()
    except (CutsceneError, ImportError):
        return DEMO_MODEL
    names = [m.id for m in snapshot.models]
    if DEMO_MODEL in names or not names:
        return DEMO_MODEL
    return str(names[0])


# ---------------------------------------------------------------- run_demo


def run_demo(
    out_dir: Path,
    *,
    config: Config,
    media_root: Path | None = None,
    edits_dir: Path | None = None,
    progress: Callable[[float, float | None, str], None] | None = None,
) -> DemoReport:
    """Run the whole loop and return what each step did and handed over.

    ``out_dir`` becomes the demo's project folder. ``config`` supplies the
    profile, the ffmpeg and Chrome binaries and extra pack folders; the demo
    builds its own roots inside ``out_dir``. Without ``media_root`` the demo
    runs on the committed sample set and raises ``Unavailable`` with code
    ``sample_set_missing`` when it is absent or does not match its manifest.
    ``progress`` is called after every step with (done, total, message).
    """
    started = time.perf_counter()
    profiles = _import_profiles()
    project = Path(os.fspath(out_dir)).expanduser()
    if not project.is_absolute():
        project = (config.base_dir / project).absolute()
    if media_root is None:
        media = _sample_media()
    else:
        media = _folder_media(Path(os.fspath(media_root)).expanduser().absolute(), project)
    real_root, real_project = media.root.resolve(), project.resolve()
    if real_project == real_root or real_root in real_project.parents:
        raise InvalidInput(
            "the demo folder must be outside the media folder, because the demo writes into it",
            fix="pass --out out/demo",
        )
    edits = _load_edits(_edit_paths(media, edits_dir))
    if not edits:
        raise InvalidInput(
            "no edl/1 edit list was found for the demo",
            fix="pass edits_dir with at least one edl/1 file",
        )

    if project.exists() and not project.is_dir():
        raise InvalidInput(
            f"the demo folder {project} is a file",
            fix="pass --out with a new or empty folder, such as out/demo",
        )
    if project.is_dir() and any(project.iterdir()) and not (project / "calls.jsonl").is_file():
        raise InvalidInput(
            f"the demo folder {project} already holds files and no earlier demo made it; "
            "the demo replaces files there",
            fix="pass --out with a new or empty folder, such as out/demo",
        )
    project.mkdir(parents=True, exist_ok=True)
    # The call log is written first: it marks the folder as the demo's, so a
    # run stopped while staging can be run again in the same folder.
    call_log = project / "calls.jsonl"
    call_log.write_text("", encoding="utf-8")
    _stage(media, project)
    demo_config = _project_config(config, project)
    (project / "out").mkdir(parents=True, exist_ok=True)
    load_tools()
    ctx = ToolContext.create(demo_config, call_log=call_log, surface="python")
    profile = profiles.current(demo_config)

    compound = _render_is_compound()
    transcripts = _transcript_sources(media)
    music = _music_of(edits, media)
    videos = [r for r in media.files if Path(r).suffix.lower() in VIDEO_SUFFIXES]
    folders = sorted(
        {
            r.split("/", 1)[0] if "/" in r else r
            for r in media.files
            if Path(r).suffix.lower() in MEDIA_SUFFIXES
        }
    )
    captioned = [(n, d) for n, d in edits if isinstance(d.get("captions"), dict)]
    primary_name, primary = (captioned or edits)[0]
    targets = ["srt"] if captioned else []
    targets.append("fcpxml")
    if importlib.util.find_spec("opentimelineio") is not None:
        targets.append("otio")

    skipped: list[str] = []
    if not transcripts:
        skipped.append("transcribe: no transcript fixture names a file of the set")
    if music is None:
        skipped.append("beat_grid: the set has no audio file")
    if not videos:
        skipped.append("contact_sheet: the set has no video file")
    if not captioned:
        skipped.append("export srt: no edit list has captions")

    per_edit = 1 if compound else 3
    total = (
        1
        + int(bool(transcripts))
        + int(music is not None)
        + 1
        + int(bool(videos))
        + per_edit * len(edits)
        + len(targets)
        + 1
    )
    run = _Run(
        ctx=ctx,
        profiles=profiles,
        generated=media.generated,
        project=project,
        progress=progress,
        total=total,
    )

    steps: list[DemoStep] = []
    outputs: list[str] = []

    step, _ = _step(run, "probe", "probe", {"paths": folders or ["."]})
    steps.append(step)
    if transcripts:
        step, _ = _step(
            run, "transcribe", "transcribe", {"paths": transcripts, "engine": "fixture"}
        )
        steps.append(step)
    if music is not None:
        step, _ = _step(run, "beat_grid", "beat_grid", {"track": music})
        steps.append(step)
    step, _ = _step(run, "load_context", "load_context", {"pack": DEMO_PACK})
    steps.append(step)
    if videos:
        step, sheet = _step(run, "contact_sheet", "contact_sheet", {"paths": videos})
        steps.append(step)
        if sheet is not None and isinstance(sheet.get("png"), str):
            outputs.append(str(project / sheet["png"]))

    workers = max(1, min(len(edits), os.cpu_count() or 2, 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one_edit, run, name, doc, compound) for name, doc in edits]
        for future in futures:
            edit_run = future.result()
            steps.extend(edit_run.steps)
            outputs.extend(edit_run.outputs)

    for target in targets:
        export_dir = f"out/{primary_name}_export/{target}"
        step, exported = _step(
            run,
            f"export {target}",
            "export",
            {"edl": primary, "target": target, "out_dir": export_dir, "overwrite": True},
        )
        steps.append(step)
        for rel in (exported or {}).get("files", []):
            outputs.append(str(project / export_dir / str(rel).split(" ", 1)[0]))

    step, _ = _step(
        run, "estimate_cost", "estimate_cost", {"model": _estimate_model(), "edl": primary}
    )
    steps.append(step)
    outputs.append(str(call_log))

    return DemoReport(
        steps=steps,
        outputs=outputs,
        elapsed_s=round(time.perf_counter() - started, 3),
        ok=all(s.status == "ok" for s in steps),
        profile=profile,
        handed_tokens=sum(s.tokens for s in steps),
        image_tokens=sum(s.image_tokens for s in steps),
        call_log=str(call_log),
        skipped=skipped,
    )


# ---------------------------------------------------------------- printing and the command


def _shown(path: str, cwd: Path) -> str:
    p = Path(path)
    try:
        return p.relative_to(cwd).as_posix()
    except ValueError:
        return p.as_posix()


def format_report(report: DemoReport, *, cwd: Path | None = None) -> str:
    """The demo's printout: one line per step, then the totals and the files it made."""
    profiles = _import_profiles()
    here = cwd if cwd is not None else Path.cwd()
    width = max([len(s.name) for s in report.steps] + [12])
    lines = []
    for s in report.steps:
        lines.append(
            f"{s.name:<{width}}  {s.status:<11}  {s.elapsed_ms / 1000:7.2f} s  {s.tokens:6,d} tokens  {s.summary}"
        )
    for note in report.skipped:
        lines.append(f"skipped: {note}")
    lines.append("")
    lines.append(f"tokens handed: {report.handed_tokens:,}")
    lines.append(f"image tokens: {report.image_tokens:,}")
    lines.append(MODEL_TOKENS_LINE)
    lines.append(f"profile: {profiles.label(report.profile)}")
    timing = f"elapsed: {report.elapsed_s:.1f} s"
    if report.elapsed_s >= DEMO_LIMIT_S:
        timing += f" (over the {DEMO_LIMIT_S:.0f} s limit)"
    lines.append(timing)
    failed = [s.name for s in report.steps if s.status != "ok"]
    lines.append(
        "result: ok" if report.ok else f"result: {len(failed)} step(s) failed: {', '.join(failed)}"
    )
    lines.append("made:")
    lines.extend(f"  {_shown(p, here)}" for p in report.outputs)
    lines.append(f"call log: {_shown(report.call_log, here)}")
    return "\n".join(lines) + "\n"


def _stderr_progress(done: float, total: float | None, message: str) -> None:
    count = f"{int(done)}/{int(total)}" if total else f"{int(done)}"
    sys.stderr.write(f"demo [{count}] {message}\n")
    sys.stderr.flush()


@command("demo", summary="Run the whole loop on the sample set, with no API key and no network.")
def demo_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene demo [--out DIR] [--json]``. Exit 0 when every step is ok, 1 otherwise."""
    parser = argparse.ArgumentParser(
        prog="cutscene demo",
        description="Run probe, transcribe, beat_grid, load_context, contact_sheet, render, "
        "run_checks, export and estimate_cost on the committed sample set.",
    )
    parser.add_argument(
        "--out",
        help="The demo's folder. Default: demo/ inside the configured output root (./out/demo).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the report as one JSON line instead of a table."
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    config = ctx.config
    if ns.out:
        out = Path(ns.out).expanduser()
        if not out.is_absolute():
            out = Path.cwd() / out
    else:
        out = (config.output_root or (Path.cwd() / "out")) / "demo"
    report = run_demo(out, config=config, progress=_stderr_progress)
    if ns.json:
        sys.stdout.write(
            json.dumps(report.to_json_dict(), separators=(",", ":"), ensure_ascii=False) + "\n"
        )
    else:
        sys.stdout.write(format_report(report))
    return 0 if report.ok else 1

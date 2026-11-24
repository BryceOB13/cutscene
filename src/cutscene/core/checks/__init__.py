"""Checks that run on rendered files, and the ``run_checks`` tool. Owned by module M8 (see CONTRACTS.md).

``run_checks`` takes a render's output folder (it holds ``receipt.json``:
cutscene rendered it) or one or more video files (an agent rendered them),
runs a check set on them and writes ``checks.json`` (``checks/1``). Each check
reports what it measured, what would pass, and one sentence a person can act
on. A check that cannot run is reported as skipped with the reason; a hard
check that is skipped keeps the run from passing, so nothing passes on a
check that did not run.

The layers: delivery (``delivery.py``: the file itself), content
(``content.py``: the cut against the edit, the receipt, the stems and the
transcripts), brief (``brief.py``: what the task asked for in words) and
style (``style.py``: a pack's targets). Sets are in ``sets.py``.

Error codes: ``check_set_loosened`` (a revision task's set drops or loosens a
base check) and ``check_set_unknown`` (a set label with no file).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.config import Config, cache_key
from cutscene.core.checks import base
from cutscene.core.checks import brief as _brief  # noqa: F401  (registers the brief checks)
from cutscene.core.checks import content as _content  # noqa: F401  (registers the content checks)
from cutscene.core.checks import delivery as _delivery  # noqa: F401  (registers the delivery checks)
from cutscene.core.checks import style as _style  # noqa: F401  (registers the style checks)
from cutscene.core.checks.base import (
    NO_RECEIPT,
    CheckContext,
    CheckFn,
    CheckInfo,
    Skip,
    skipped_result,
)
from cutscene.core.checks.sets import (
    check_set_for,
    house_check_set,
    inherit_check_set,
    load_check_set,
    style_entries,
)
from cutscene.errors import Cancelled, CutsceneError, InvalidInput, NotFound, Unavailable
from cutscene.schemas.checks import CheckReport, CheckResult
from cutscene.schemas.results import CheckOutcome
from cutscene.schemas.task import CheckSet, CheckSetEntry, Spec, Task, check_set_sha256
from cutscene.schemas.tools import LINE_LIMIT, CheckProblem, RunChecksInput, RunChecksOutput
from cutscene.tools.registry import ToolContext, ToolResult, tool

if TYPE_CHECKING:
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "CHECKS",
    "VIDEO_EXTENSIONS",
    "CheckContext",
    "CheckFn",
    "CheckInfo",
    "check_set_for",
    "house_check_set",
    "inherit_check_set",
    "load_check_set",
    "problems_of",
    "report_path",
    "run_checks",
    "run_checks_tool",
    "style_entries",
    "to_outcomes",
]

log = logging.getLogger("cutscene.checks")

CHECKS: dict[str, CheckInfo] = base.registered()
"""Every check by name: each name in ``CHECK_NAMES`` and ``style_<target>`` for every style target."""

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v"})
"""File types a folder without a receipt is searched for."""

FOLD_NAMES = 6
"""Most check names one folded skip problem lists, so it stays within 80 tokens; the rest are in checks.json."""

RUNS_ON_MIX = frozenset({"speech_at_start"})
"""Checks that measure the delivered mix, as soft results, when there is no receipt and no stems."""


# ---------------------------------------------------------------- target


class _Target:
    """What ``run_checks`` was pointed at, resolved."""

    def __init__(self, folder: Path | None, files: dict[str, Path], receipt: Path | None) -> None:
        self.folder = folder
        self.files = files
        self.receipt = receipt

    @property
    def home(self) -> Path | None:
        """The folder the deliverables sit in: the receipt's folder, else the files' common folder."""
        if self.folder is not None:
            return self.folder
        parents = {p.parent for p in self.files.values()}
        return parents.pop() if len(parents) == 1 else None


def _resolve_target(target: Path | Sequence[Path], config: Config) -> _Target:
    if isinstance(target, (str, os.PathLike)):
        path = config.resolve_read(target)
        if path.is_dir():
            if (path / "receipt.json").is_file():
                return _Target(path, {}, path / "receipt.json")
            videos = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not videos:
                raise NotFound(
                    f"{config.display_path(path)} holds neither receipt.json nor a video file",
                    fix="give the render's output folder (the one with receipt.json) or the video files",
                    details={"path": config.display_path(path)},
                )
            return _Target(None, {f"file{i + 1}": p for i, p in enumerate(videos)}, None)
        return _Target(None, {"file1": path}, None)
    paths = [config.resolve_read(p, kind="file") for p in target]
    if not paths:
        raise InvalidInput("no files to check", fix="give at least one video file")
    return _Target(None, {f"file{i + 1}": p for i, p in enumerate(paths)}, None)


def report_path(target: Path | Sequence[Path], config: Config) -> Path:
    """Where ``run_checks`` writes ``checks.json`` for a target.

    Beside ``receipt.json`` for a render folder inside the output root. For
    files, and for a render folder that cannot be written (a saved render in a
    read-only footage root), under the output root at
    ``checks/<cache_key(paths)>/checks.json``.
    """
    resolved = _resolve_target(target, config)
    return _report_file(resolved, config)


def _report_file(resolved: _Target, config: Config) -> Path:
    if resolved.receipt is not None and resolved.folder is not None:
        beside = resolved.folder / "checks.json"
        if config.can_write(beside) or config.output_root is None:
            return config.resolve_write(beside)
        key = cache_key(str(resolved.folder))
    else:
        key = cache_key(*sorted(str(p) for p in resolved.files.values()))
    if config.output_root is None:
        return config.resolve_write(Path("checks") / key / "checks.json")
    return config.resolve_write(config.output_root / "checks" / key / "checks.json")


# ---------------------------------------------------------------- context


class _State:
    """Why some inputs are missing, so the checks that need them can say so."""

    def __init__(self) -> None:
        self.edl_error: str | None = None
        self.pack_error: str | None = None
        self.transcript_error: str | None = None


def _find_output(folder: Path, recorded: str, config: Config) -> Path | None:
    p = Path(recorded)
    candidates = [p] if p.is_absolute() else []
    candidates += [folder.joinpath(*p.parts[i:]) for i in range(len(p.parts))]
    candidates.append(config.base_dir / p)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_edl(path: Path, state: _State) -> Any:
    from cutscene.core import edl as edlmod

    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return edlmod.load_edl(data)
    except (ValueError, CutsceneError) as exc:
        state.edl_error = f"{path.name} does not parse: {str(exc)[:160]}"
        return None


def _voice_sources(edl: Any) -> list[str]:
    from cutscene.core import edl as edlmod

    out: list[str] = []
    for seg in edl.video:
        if seg.kind == "clip" and edlmod.clip_audio_bus(seg) == "voice" and seg.source not in out:
            out.append(seg.source)
    return out


def _transcripts(edl: Any, config: Config, pack: Any, state: _State) -> dict[str, Any]:
    from cutscene.schemas.pack import resolve_asset

    found: dict[str, Any] = {}
    for sid in _voice_sources(edl):
        try:
            path = resolve_asset(edl.sources[sid].path, config, pack)
            tr = base.cached_transcript(path, config)
            if tr is None:
                tr = base.transcribe_file(path, config)
        except Cancelled:
            raise
        except Unavailable as exc:
            state.transcript_error = f"no transcript for source {sid!r}: {exc.message}"
            return {}
        except CutsceneError as exc:
            state.transcript_error = f"no transcript for source {sid!r}: {exc.message}"
            return {}
        found[sid] = tr
    return found


def _needs_transcript(check_set: CheckSet) -> bool:
    for entry in check_set.checks:
        info = CHECKS.get(entry.name)
        if info is not None and "transcript" in info.needs:
            return True
        if entry.name in ("style_first_word_s", "style_caption_coverage_share"):
            return True
    return False


def _missing(info: CheckInfo, ctx: CheckContext, state: _State) -> tuple[str, bool | None] | None:
    """Why a check cannot run here, and whether the skip is hard (None keeps the entry's)."""
    needs = info.needs
    files_mode = ctx.receipt is None
    if files_mode and info.name in RUNS_ON_MIX:
        return None
    if "receipt" in needs and ctx.receipt is None:
        return NO_RECEIPT, False
    if "stems" in needs:
        if files_mode:
            return NO_RECEIPT, False
        assert ctx.receipt is not None
        if not ctx.receipt.stems and not (ctx.out_dir and (ctx.out_dir / "stems").is_dir()):
            return "the receipt lists no stems", None
    if "edl" in needs and ctx.edl is None:
        if state.edl_error is not None:
            return state.edl_error, None
        if files_mode:
            return NO_RECEIPT, False
        return "edl.json is missing beside the receipt", None
    if "transcript" in needs:
        if ctx.edl is None:
            if files_mode:
                return NO_RECEIPT, False
            return state.edl_error or "edl.json is missing beside the receipt", None
        if state.transcript_error is not None:
            return state.transcript_error, None
    if "pack" in needs and ctx.pack is None:
        return (state.pack_error or "no context pack: name one with pack or in the edit list"), None
    return None


# ---------------------------------------------------------------- running


def _rendition_ids(info: CheckInfo | None, ctx: CheckContext) -> list[str | None]:
    if info is not None and info.per_rendition and ctx.files:
        return list(ctx.files)
    return [None]


def _run_one(ctx: CheckContext, entry: CheckSetEntry, state: _State) -> list[CheckResult]:
    info = CHECKS.get(entry.name)
    if info is None:
        return [skipped_result(entry, f"check {entry.name} is not in this build of cutscene")]
    rids = _rendition_ids(info, ctx)
    if entry.version != info.version:
        reason = f"the set pins {entry.name} version {entry.version}; this build has version {info.version}"
        return [skipped_result(entry, reason, rendition=r) for r in rids]
    missing = _missing(info, ctx, state)
    if missing is not None:
        reason, hard = missing
        return [skipped_result(entry, reason, rendition=r, hard=hard) for r in rids]
    try:
        results = info.fn(ctx, entry)
    except Skip as exc:
        return [skipped_result(entry, exc.reason, rendition=r, hard=exc.hard) for r in rids]
    except Cancelled:
        raise
    except Unavailable as exc:
        reason = exc.message + (f"; {exc.fix}" if exc.fix else "")
        return [skipped_result(entry, reason[:300], rendition=r) for r in rids]
    except Exception as exc:
        log.exception("check %s crashed", entry.name)
        return [
            CheckResult(
                name=entry.name,
                version=entry.version,
                layer=info.layer,
                ok=False,
                hard=entry.hard,
                rendition=r,
                detail=f"check crashed: {type(exc).__name__}",
            )
            for r in rids
        ]
    return [
        r.model_copy(update={"name": entry.name, "version": entry.version, "layer": info.layer})
        for r in results
    ]


def run_checks(
    target: Path | Sequence[Path],
    *,
    config: Config,
    spec: Spec | None = None,
    task: Task | None = None,
    check_set: CheckSet | None = None,
    pack: PackBundle | None = None,
    progress: Callable[[float, float | None, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    write: bool = True,
) -> CheckReport:
    """Run a check set on a render folder or on video files and return the ``checks/1`` report.

    The set is ``check_set`` when given, else :func:`check_set_for` (the
    task's set, else the house set for the spec, plus the pack's entries).
    The spec is ``spec``, else the task's, else the defaults. With ``write``
    the report goes to :func:`report_path`. Raises :class:`NotFound` for a
    folder with neither a receipt nor a video, :class:`PathRefused` for a path
    outside the roots, :class:`InvalidInput` (``not_media``) for a given file
    that probe cannot read as media, and :class:`Cancelled` when
    ``cancelled`` turns true.
    """
    resolved = _resolve_target(target, config)
    state = _State()
    the_spec = spec if spec is not None else (task.spec if task is not None else Spec())
    receipt = base.load_receipt(resolved.receipt) if resolved.receipt is not None else None
    files = dict(resolved.files)
    if receipt is not None and resolved.folder is not None:
        for out in receipt.outputs:
            found = _find_output(resolved.folder, out.path, config)
            if found is not None:
                files[out.rendition] = found
            else:
                log.warning("output %s of rendition %s is missing", out.path, out.rendition)
        if not files:
            raise NotFound(
                f"none of the {len(receipt.outputs)} files the receipt lists is in "
                f"{config.display_path(resolved.folder)}",
                fix="render again, or check the files that were moved",
            )
    if receipt is None:
        for path in files.values():
            try:
                base.probe_file(path)
            except base.SeamMissing:
                break
    home = resolved.home
    edl = _load_edl(home / "edl.json", state) if home is not None else None
    the_pack = pack
    if the_pack is None and edl is not None and edl.pack:
        try:
            the_pack = base.pack_for(edl, config)
        except CutsceneError as exc:
            state.pack_error = f"pack {edl.pack} did not load: {exc.message}"
    chosen = check_set if check_set is not None else check_set_for(task, the_spec, the_pack)
    media: Mapping[str, Any] = {}
    if edl is not None:
        try:
            media = base.media_for_edl(edl, config, the_pack)
        except CutsceneError as exc:
            log.warning("source facts unavailable: %s", exc.message)
    transcripts: dict[str, Any] = {}
    if edl is not None and _needs_transcript(chosen):
        transcripts = _transcripts(edl, config, the_pack, state)
    ctx = CheckContext(
        config=config,
        out_dir=resolved.folder,
        files=files,
        spec=the_spec,
        receipt=receipt,
        edl=edl,
        pack=the_pack,
        media=media,
        transcripts=transcripts,
        task=task,
    )
    results: list[CheckResult] = []
    total = len(chosen.checks)
    for i, entry in enumerate(chosen.checks):
        if cancelled is not None and cancelled():
            raise Cancelled("run_checks was cancelled", details={"done": i, "total": total})
        if progress is not None:
            progress(float(i), float(total), entry.name)
        results.extend(_run_one(ctx, entry, state))
    if progress is not None:
        progress(float(total), float(total), "done")
    report = CheckReport(
        check_set=chosen.label,
        check_set_sha256=check_set_sha256(chosen, the_spec),
        out_dir=config.display_path(home) if home is not None else ".",
        ok=all(r.ok is True for r in results if r.hard),
        passed=sum(1 for r in results if r.ok is True),
        failed=sum(1 for r in results if r.ok is False),
        skipped=sum(1 for r in results if r.ok is None),
        total=len(results),
        checks=results,
        receipt=config.display_path(resolved.receipt) if resolved.receipt is not None else None,
    )
    if write:
        _write(_report_file(resolved, config), report.to_json())
    return report


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".checks.", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def to_outcomes(report: CheckReport) -> list[CheckOutcome]:
    """The per-check outcomes a ``results/1`` record stores."""
    return [
        CheckOutcome(
            name=r.name,
            version=r.version,
            layer=r.layer,
            hard=r.hard,
            ok=r.ok,
            rendition=r.rendition,
        )
        for r in report.checks
    ]


def problems_of(report: CheckReport) -> list[CheckProblem]:
    """Every result that did not pass, as compact problems: failed hard checks, then skipped, then soft failures.

    Soft skips that share one reason (files without a receipt skip a dozen
    checks for the same reason) are folded into one problem that names them
    all, so the reason is sent once.
    """
    failed_hard = [r for r in report.checks if r.ok is False and r.hard]
    hard_skips = [r for r in report.checks if r.ok is None and r.hard]
    soft_skips = [r for r in report.checks if r.ok is None and not r.hard]
    soft = [r for r in report.checks if r.ok is False and not r.hard]
    out = [_problem(r) for r in failed_hard + hard_skips]
    groups: dict[str, list[CheckResult]] = {}
    for r in soft_skips:
        groups.setdefault(r.skipped or r.detail, []).append(r)
    for reason, members in groups.items():
        if len(members) == 1:
            out.append(_problem(members[0]))
            continue
        names = list(dict.fromkeys(m.name for m in members))
        shown = ", ".join(names[:FOLD_NAMES])
        if len(names) > FOLD_NAMES:
            shown += f" and {len(names) - FOLD_NAMES} more listed in checks.json"
        out.append(
            CheckProblem(
                name=names[0],
                detail=f"{reason}; {len(names)} checks skipped: {shown}",
                skipped=True,
                soft=True,
            )
        )
    out.extend(_problem(r) for r in soft)
    return out


def _problem(r: CheckResult) -> CheckProblem:
    return CheckProblem(
        name=r.name,
        rendition=r.rendition,
        measured=r.measured,
        wanted=r.wanted if r.ok is not None else None,
        detail=r.skipped or r.detail,
        skipped=r.ok is None,
        soft=not r.hard,
    )


# ---------------------------------------------------------------- tool


@tool(name="run_checks")
def run_checks_tool(args: RunChecksInput, ctx: ToolContext) -> ToolResult[RunChecksOutput]:
    """Run the check set on a render folder or on files, write checks.json and return the problems."""
    from cutscene.schemas.task import find_task, load_spec, load_task

    config = ctx.config
    if (args.out_dir is None) == (not args.files):
        raise InvalidInput(
            "give out_dir or files, and not both",
            fix='{"out_dir": "out/edit"} or {"files": ["out/edit_9x16.mp4"]}',
        )
    target: Path | list[Path]
    if args.out_dir is not None:
        target = config.resolve_read(args.out_dir, kind="dir")
    else:
        target = [config.resolve_read(f, kind="file") for f in args.files or []]
    spec = load_spec(args.spec, config) if args.spec is not None else None
    task = load_task(find_task(args.task)) if args.task else None
    pack = base.load_pack(args.pack, config) if args.pack else None
    report = run_checks(
        target,
        config=config,
        spec=spec,
        task=task,
        pack=pack,
        progress=ctx.report,
        cancelled=ctx.cancelled,
    )
    path = report_path(target, config)
    problems = problems_of(report)
    warnings = []
    if len(problems) > LINE_LIMIT:
        warnings.append(
            f"{len(problems) - LINE_LIMIT} more problems are listed in {config.display_path(path)}"
        )
    return ToolResult(
        result=RunChecksOutput(
            ok=report.ok,
            passed=report.passed,
            failed=report.failed,
            skipped=report.skipped,
            total=report.total,
            check_set=report.check_set,
            problems=problems[:LINE_LIMIT],
            report=config.display_path(path),
        ),
        warnings=warnings,
    )

"""Regrading saved outputs, verifying a submitted results folder, and the leaderboard.

``regrade`` reruns M8's checks on the outputs a run saved, with the check set
the run pinned and the run's own spec, never the current defaults. No agent
runs. For the house set it rebuilds the resolved set (``house_check_set`` of
the spec plus the pack's entries through ``check_set_for``) and compares
``check_set_sha256`` with the record's, because ``load_check_set("house@1")``
returns the raw file, whose params would override the spec. For any other
set it loads ``name@version`` and compares the same hash. A record whose
rebuilt hash differs is refused: the checks it ran can no longer be rebuilt,
so a regrade would compare different thresholds.

With ``style`` (a ``style.json`` path, a reference id or a pack name) each
output is also scored with R1's ``match`` and the record gains
``style_within``, ``style_applicable``, ``style_closeness``,
``style_worst_group`` and ``style_weights``. Fields ``results/1`` does not
carry yet go under ``record.extra`` (docs/internals/contracts.md section 8.0).

Where a run's outputs are. ``RunRecord.outputs[].name`` is a path inside the
run's output folder. That folder is ``record.extra["out_dir"]`` when the
runner stored it (absolute, or relative to one of the search roots), else
``record.extra["run_dir"]/out``, else the first of ``<root>/<run_id>/out``,
``<root>/<run_id>``, ``<root>/runs/<run_id>/out`` and
``<root>/work/<run_id>/out`` that holds the first output, for each root the
caller gives (the ledger's folder, for the commands).

``verify_submission`` reads every ledger in a results folder, checks each
output's sha256 against its record, then regrades and compares the checks.

Error codes: ``not_found`` (no ledger, a missing output folder or task),
``invalid_input`` (a record with no check set or no outputs, a style file
that does not parse), ``check_set_mismatch`` (refused: the rebuilt set's hash
differs from the record's), ``unavailable`` with feature ``reference`` when
``style`` is given and R1 is not installed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from cutscene.config import Config
from cutscene.errors import CutsceneError, InvalidInput, NotFound, Refused, Unavailable
from cutscene.schemas.base import Model
from cutscene.schemas.results import CheckOutcome, CheckSetRef, OutputHash, RunRecord
from cutscene.schemas.task import CheckSet, Spec, Task
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "STYLE_FIELDS",
    "VerifyReport",
    "file_sha256",
    "leaderboard",
    "output_folder",
    "output_groups",
    "ledger_line",
    "regrade",
    "resolve_style",
    "rewrite_ledger",
    "set_field",
    "verify_submission",
]

STYLE_FIELDS: tuple[str, ...] = (
    "style_within",
    "style_applicable",
    "style_closeness",
    "style_worst_group",
    "style_weights",
)
"""The record fields ``regrade --style`` fills."""

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


# ---------------------------------------------------------------- record helpers


def set_field(record: RunRecord, name: str, value: Any) -> RunRecord:
    """A copy of ``record`` with ``name`` set: the field when ``results/1`` has it, else ``extra[name]``."""
    if name in RunRecord.model_fields:
        data = record.model_dump(by_alias=True)
        data[RunRecord.model_fields[name].alias or name] = value
        return RunRecord.model_validate(data)
    extra = dict(record.extra)
    extra[name] = value
    return record.model_copy(update={"extra": extra})


def file_sha256(path: Path) -> str:
    """sha256 of a file, read in 1 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _candidates(record: RunRecord, roots: Sequence[Path]) -> list[Path]:
    extra = record.extra if isinstance(record.extra, dict) else {}
    found: list[Path] = []
    for key, suffix in (("out_dir", ""), ("run_dir", "out"), ("run_dir", "")):
        value = extra.get(key)
        if not isinstance(value, str) or not value:
            continue
        base = Path(value).expanduser()
        places = [base] if base.is_absolute() else [root / base for root in roots]
        found += [p / suffix if suffix else p for p in places]
    for root in roots:
        found += [
            root / record.run_id / "out",
            root / record.run_id,
            root / "runs" / record.run_id / "out",
            root / "work" / record.run_id / "out",
        ]
    return found


def output_folder(record: RunRecord, roots: Sequence[Path] = ()) -> Path | None:
    """The folder that holds a record's outputs, or None when none of the candidates does (module docstring)."""
    first = record.outputs[0].name if record.outputs else None
    for folder in _candidates(record, [Path(r) for r in roots]):
        if not folder.is_dir():
            continue
        if first is None or (folder / first).is_file():
            return folder.resolve()
    return None


def output_groups(record: RunRecord) -> list[tuple[str, list[OutputHash]]]:
    """A record's outputs grouped into deliverables: one group per subfolder (``1/``, ``2/`` of a batch), else one.

    Returns ``(group name, outputs)`` pairs in order; a single-output run
    gives one group named ``""`` that holds every rendition.
    """
    groups: dict[str, list[OutputHash]] = {}
    for out in record.outputs:
        parent = Path(out.name).parent.as_posix()
        groups.setdefault("" if parent == "." else parent, []).append(out)

    def order(name: str) -> tuple[int, int, str]:
        return (0, int(name), "") if name.isdigit() else (1, 0, name)

    return [(name, groups[name]) for name in sorted(groups, key=order)]


def ledger_line(record: RunRecord) -> str:
    """One ledger line for a record, with every check's ``ok`` written even when it is null.

    ``read_ledger`` reads a skipped check either way (``CheckOutcome.ok``
    defaults to None); writing the null keeps the line explicit for readers
    outside cutscene.
    """
    data = record.to_json_dict()
    data["checks"] = [o.model_dump(mode="json", exclude_none=False) for o in record.checks]
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n"


def rewrite_ledger(path: Path, records: Sequence[RunRecord]) -> None:
    """Replace a ledger with these records, one :func:`ledger_line` each, written beside it and renamed over it."""
    import os

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(target.name + ".tmp")
    with scratch.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(ledger_line(record))
    os.replace(scratch, target)


# ---------------------------------------------------------------- spec, task, check set


def _task_of(record: RunRecord, config: Config) -> Task | None:
    from cutscene.schemas.task import find_task, load_task

    extra = record.extra if isinstance(record.extra, dict) else {}
    folder = extra.get("task_dir")
    if isinstance(folder, str) and (Path(folder) / "task.toml").is_file():
        return load_task(Path(folder))
    try:
        return load_task(find_task(record.task))
    except NotFound:
        return None


def _spec_of(record: RunRecord, task: Task | None) -> Spec:
    extra = record.extra if isinstance(record.extra, dict) else {}
    raw = extra.get("spec")
    if isinstance(raw, dict):
        try:
            return Spec.model_validate(raw)
        except ValueError as exc:
            raise InvalidInput(
                f"run {record.run_id} stores a spec that does not parse: {exc}",
                fix="store the task's spec as a Spec object in record.extra['spec']",
            ) from None
    if task is not None:
        return task.spec
    raise NotFound(
        f"run {record.run_id} names task {record.task!r}, which is not installed, and stores no spec",
        fix="install the task folder, or store its spec in record.extra['spec']",
        details={"run_id": record.run_id, "task": record.task},
    )


def _pack_of(record: RunRecord, config: Config) -> Any:
    if not record.pack:
        return None
    from cutscene.packs.load import load_pack

    name = record.pack.split("@", 1)[0]
    return load_pack(name, config)


def _check_set_of(record: RunRecord, spec: Spec, task: Task | None, pack: Any) -> CheckSet:
    """Rebuild the check set the record pinned and confirm its hash, or refuse."""
    from cutscene.core.checks import check_set_for, house_check_set, load_check_set
    from cutscene.schemas.task import check_set_sha256

    ref = record.check_set
    if ref is None:
        raise InvalidInput(
            f"run {record.run_id} has no check set, so there is nothing to regrade",
            fix="regrade runs whose checks ran in the harness",
        )
    candidates: list[CheckSet] = []
    if ref.name == "house":
        if task is not None:
            try:
                candidates.append(check_set_for(task, spec, pack))
            except InvalidInput:
                pass
        candidates.append(check_set_for(None, spec, pack))
        candidates.append(house_check_set(spec))
    raw = load_check_set(ref.label)
    candidates.append(raw)
    if pack is not None:
        from cutscene.core.checks import style_entries

        names = {e.name for e in raw.checks}
        extra = [e for e in style_entries(pack) if e.name not in names]
        candidates.append(raw.model_copy(update={"checks": [*raw.checks, *extra]}))
    for candidate in candidates:
        if check_set_sha256(candidate, spec) == ref.sha256:
            return candidate
    raise Refused(
        f"run {record.run_id} was scored with {ref.label} at hash {ref.sha256[:8]}, and no set rebuilt "
        "from its spec has that hash",
        code="check_set_mismatch",
        fix="regrade with the cutscene version and task folder the run used",
        details={"run_id": record.run_id, "check_set": ref.label, "sha256": ref.sha256},
    )


# ---------------------------------------------------------------- style


def resolve_style(style: str, config: Config) -> Any:
    """A ``StyleTargets`` from a ``style.json`` path, a reference id under the cache, or a pack name."""
    from cutscene.schemas.pack import StyleTargets

    def read(path: Path) -> Any:
        try:
            return StyleTargets.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise InvalidInput(
                f"{path.name} is not a style/1 file: {str(exc).splitlines()[0]}",
                fix="pass a style.json written by cutscene reference or pack import",
            ) from None

    if style.lower().endswith(".json"):
        return read(config.resolve_read(style, kind="file"))
    cached = config.cache_dir / "reference" / style / "style.json"
    if cached.is_file():
        return read(cached)
    from cutscene.packs.load import load_pack

    try:
        return load_pack(style, config).style
    except NotFound:
        raise NotFound(
            f"no style named {style!r}: it is not a style.json path, a reference id or a pack",
            fix="pass a style.json path, a reference id from cutscene refs list, or a pack name",
        ) from None


def _match(video: Path, style_targets: Any, config: Config) -> Any:
    try:
        module = importlib.import_module("cutscene.reference.match")
    except ImportError as exc:
        raise Unavailable(
            f"scoring a style needs the reference module, which did not import: {exc}",
            feature="reference",
            fix="install cutscene with the reference module",
        ) from None
    return module.match(video, style_targets, config=config)


def _style_fields(matches: Sequence[Any]) -> dict[str, Any]:
    weights = "prior-1"
    try:
        weights = str(importlib.import_module("cutscene.reference.match").WEIGHTS)
    except (ImportError, AttributeError):
        pass
    within = sum(int(round(float(m.score) * int(m.measured))) for m in matches)
    applicable = sum(int(m.measured) for m in matches)
    closeness = [float(m.closeness) for m in matches if getattr(m, "closeness", None) is not None]
    worst = [str(m.worst_group) for m in matches if getattr(m, "worst_group", None)]
    return {
        "style_within": within,
        "style_applicable": applicable,
        "style_closeness": round(sum(closeness) / len(closeness), 3) if closeness else None,
        "style_worst_group": worst[0] if worst else None,
        "style_weights": weights,
    }


# ---------------------------------------------------------------- regrade


def _outcomes_for(
    record: RunRecord, folder: Path, *, config: Config, spec: Spec, check_set: CheckSet, pack: Any
) -> tuple[list[CheckOutcome], str]:
    from cutscene.core.checks import run_checks, to_outcomes

    outcomes: list[CheckOutcome] = []
    sha = ""
    for name, outs in output_groups(record):
        home = folder / name if name else folder
        if (home / "receipt.json").is_file():
            target: Path | list[Path] = home
        else:
            target = [
                folder / o.name for o in outs if Path(o.name).suffix.lower() in VIDEO_SUFFIXES
            ]
            if not target:
                raise InvalidInput(
                    f"run {record.run_id} saved no receipt and no video in {name or 'its output folder'}",
                    fix="regrade runs whose outputs are cutscene renders or video files",
                )
        report = run_checks(
            target, config=config, spec=spec, check_set=check_set, pack=pack, write=False
        )
        outcomes += to_outcomes(report)
        sha = report.check_set_sha256 or sha
    return outcomes, sha


def regrade(
    records: Sequence[RunRecord],
    *,
    config: Config,
    style: str | None = None,
    roots: Sequence[Path] = (),
) -> list[RunRecord]:
    """Rerun the checks each record pinned on its saved outputs and return copies with the new checks.

    Records without outputs (outages, crashes) are returned unchanged. The
    harness's own outcomes that M8 does not produce (``clip_quality``,
    ``framing``, the revision checks) are kept as recorded, after M8's.
    ``roots`` are where run folders are searched (module docstring).
    """
    style_targets = resolve_style(style, config) if style else None
    out: list[RunRecord] = []
    for record in records:
        if not record.outputs:
            out.append(record)
            continue
        folder = output_folder(record, roots)
        if folder is None:
            raise NotFound(
                f"the outputs of run {record.run_id} are not in any searched folder",
                fix="pass the folder that holds the run folders, or store record.extra['out_dir']",
                details={"run_id": record.run_id},
            )
        task = _task_of(record, config)
        spec = _spec_of(record, task)
        pack = _pack_of(record, config)
        chosen = _check_set_of(record, spec, task, pack)
        outcomes, sha = _outcomes_for(
            record, folder, config=config, spec=spec, check_set=chosen, pack=pack
        )
        names = {o.name for o in outcomes}
        kept = [o for o in record.checks if o.name not in names and not _is_check(o.name)]
        checks = outcomes + kept
        assert record.check_set is not None
        updated = record.model_copy(
            update={
                "checks": checks,
                "checks_passed": sum(1 for o in checks if o.ok is True),
                "checks_total": len(checks),
                "hard_ok": all(o.ok is True for o in checks if o.hard) if checks else None,
                "check_set": CheckSetRef(
                    name=record.check_set.name,
                    version=record.check_set.version,
                    sha256=sha or record.check_set.sha256,
                    origin=record.check_set.origin,
                ),
            }
        )
        if style_targets is not None:
            matches = []
            for out_hash in record.outputs:
                path = folder / out_hash.name
                if path.suffix.lower() in VIDEO_SUFFIXES:
                    matches.append(_match(path, style_targets, config))
            for name, value in _style_fields(matches).items():
                updated = set_field(updated, name, value)
        out.append(RunRecord.model_validate(updated.model_dump(by_alias=True)))
    return out


def _is_check(name: str) -> bool:
    from cutscene.core.checks import CHECKS

    return name in CHECKS or name.startswith("style_")


# ---------------------------------------------------------------- verify


class VerifyReport(Model):
    """What ``verify_submission`` found in a results folder."""

    ok: bool = Field(
        description="True when every output's hash and every rerun check match the records."
    )
    records: int = Field(ge=0, description="Records read.")
    outputs: int = Field(ge=0, description="Output files whose hashes were compared.")
    regraded: int = Field(ge=0, description="Records whose checks were rerun.")
    problems: list[str] = Field(
        default_factory=list, description="Every mismatch, one sentence each."
    )


def _outcome_key(o: CheckOutcome) -> tuple[str, str]:
    return (o.name, o.rendition or "")


def verify_submission(folder: Path, *, config: Config) -> VerifyReport:
    """Check a submitted results folder: every output's sha256, then a regrade compared check by check.

    The folder holds one or more ``ledger.jsonl`` files and the run folders
    beside them. An output whose hash differs from its record, that is
    missing, or that lies outside ``folder`` (an absolute ``out_dir`` or a
    name with ``..``) is a problem, and that record is not regraded. A record
    whose checks cannot be rebuilt (``check_set_mismatch``, a missing spec)
    is a problem of that record. Raises ``NotFound`` when the folder holds no
    ledger and ``Unavailable`` when a tool the checks need is missing.
    """
    from cutscene.bench.results import load_results

    root = config.resolve_read(folder, kind="dir")
    ledgers = sorted(p for p in root.rglob("ledger.jsonl") if p.is_file())
    if not ledgers:
        raise NotFound(
            f"{config.display_path(root)} holds no ledger.jsonl",
            fix="pass the results folder that holds ledger.jsonl and the run folders",
        )
    records = load_results(ledgers)
    roots = sorted({p.parent for p in ledgers} | {root})
    problems: list[str] = []
    compared = 0
    clean: list[RunRecord] = []
    real_root = root.resolve()
    for record in records:
        if not record.outputs:
            continue
        found = output_folder(record, roots)
        if found is None:
            problems.append(f"{record.run_id}: its output folder is missing")
            continue
        if not found.is_relative_to(real_root):
            # A submission is checked on what it holds; a record that points elsewhere proves nothing.
            problems.append(f"{record.run_id}: its output folder is outside the submitted folder")
            continue
        bad = False
        for out in record.outputs:
            path = found / out.name
            compared += 1
            if not path.resolve().is_relative_to(real_root):
                problems.append(f"{record.run_id}: {out.name} is outside the submitted folder")
                bad = True
            elif not path.is_file():
                problems.append(f"{record.run_id}: {out.name} is missing")
                bad = True
            elif file_sha256(path) != out.sha256:
                problems.append(
                    f"{record.run_id}: {out.name} does not match the hash in its record"
                )
                bad = True
        if not bad:
            clean.append(record)
    pairs: list[tuple[RunRecord, RunRecord]] = []
    for record in clean:
        try:
            (after,) = regrade([record], config=config, roots=roots)
        except Unavailable:
            raise
        except CutsceneError as exc:
            # One record whose checks cannot be rebuilt is a problem of that record, not of the whole folder.
            problems.append(f"{record.run_id}: not regraded ({exc.code}): {exc.message}")
            continue
        pairs.append((record, after))
    regraded = [after for _, after in pairs]
    for before, after in pairs:
        old = {_outcome_key(o): o.ok for o in before.checks}
        new = {_outcome_key(o): o.ok for o in after.checks}
        changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if changed:
            names = ", ".join(n + (f" ({r})" if r else "") for n, r in changed[:6])
            more = f" and {len(changed) - 6} more" if len(changed) > 6 else ""
            problems.append(
                f"{before.run_id}: the rerun disagrees with its record on {names}{more}"
            )
    return VerifyReport(
        ok=not problems,
        records=len(records),
        outputs=compared,
        regraded=len(regraded),
        problems=problems,
    )


# ---------------------------------------------------------------- leaderboard


def leaderboard(records: Sequence[RunRecord], out: Path) -> Path:
    """Write the leaderboard: per family and task, rows grouped by vendor and sorted by dollars per passing edit.

    ``out`` is a file (``.md`` or ``.json``) or a folder, which gets
    ``leaderboard.md``. Tokens are printed beside each row and never ranked
    across vendors; pass counts under 10 runs print as counts. Raises
    ``InvalidInput`` with no records.
    """
    from cutscene.bench import report as rep

    recs = list(records)
    if not recs:
        raise InvalidInput(
            "there are no run records for a leaderboard", fix="pass a ledger with --ledger"
        )
    target = Path(out)
    if target.suffix.lower() not in (".md", ".json"):
        target = target / "leaderboard.md"
    fields = ("task", "vendor", "harness", "model", "variant", "guide", "profile")
    groups = rep._group(recs, fields)
    entries: list[dict[str, Any]] = []
    for key, members in groups.items():
        named = dict(zip(fields, key, strict=True))
        row = rep._row(members)
        entries.append(
            {
                "family": members[0].family or "",
                **named,
                "passed": row.passed,
                "reps": row.reps,
                "rate": row.rate_text,
                "would_post": row.would_post if row.reviewed else None,
                "reviewed": row.reviewed,
                "tokens_per_passing_edit": row.per_passing,
                "list_usd_per_passing_edit": row.usd_per_passing,
                "minutes_per_passing_edit": row.minutes_per_passing,
                "check_sets": sorted(
                    {
                        f"{r.check_set.label} ({r.check_set.sha256[:8]})"
                        for r in members
                        if r.check_set
                    }
                ),
                "_row": row,
            }
        )

    def order(e: Mapping[str, Any]) -> tuple[Any, ...]:
        # Dollars per passing edit already charge failed attempts to the passes,
        # so it is the one sort key inside a vendor group (docs/internals/contracts.md B2, rules for every table).
        usd = e["list_usd_per_passing_edit"]
        return (
            e["family"],
            e["task"],
            e["vendor"] == "baseline",
            e["vendor"],
            usd is None,
            usd or 0.0,
            e["model"],
            e["variant"],
            e["guide"],
            rep._profile_rank(e["profile"]),
        )

    entries.sort(key=order)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        payload = [{k: v for k, v in e.items() if k != "_row"} for e in entries]
        target.write_text(
            json.dumps({"schema": "leaderboard/1", "rows": payload}, indent=2) + "\n",
            encoding="utf-8",
        )
        return target
    parts = [
        "# Leaderboard\n\nRows are grouped by vendor inside a task and ordered by list dollars per passing "
        "edit, which charges failed attempts to the edits that passed. Token counts sit beside each row and are "
        "never ranked across vendors.\n"
    ]
    for family in sorted({e["family"] for e in entries}):
        title = rep.FAMILY_TITLES.get(family, "No family recorded")
        parts.append(f"\n## {title}\n")
        for task in sorted({e["task"] for e in entries if e["family"] == family}):
            chosen = [e for e in entries if e["family"] == family and e["task"] == task]
            members = [r for e in chosen for r in e["_row"].records]
            body = [
                [
                    e["vendor"],
                    f"{e['model']}, {e['harness']}",
                    rep.arm_label(e["variant"], e["guide"] == "on"),
                    rep.profile_label(e["profile"]),
                    e["rate"],
                    e["_row"].would_post_text(),
                    e["_row"].passing_text(),
                    e["_row"].usd_text,
                    "n/a"
                    if e["minutes_per_passing_edit"] is None
                    else f"{e['minutes_per_passing_edit']:.1f}",
                ]
                for e in chosen
            ]
            parts.append(
                f"\n### {task}\n\n{rep.check_set_line(members)}\n\n"
                + rep._md_table(
                    [
                        "Vendor",
                        "Model, CLI",
                        "Arm",
                        "Profile",
                        "Passed",
                        "Would post",
                        "Tokens per passing edit",
                        "List $ per passing edit",
                        "Minutes per passing edit",
                    ],
                    body,
                )
            )
    parts.append(
        "\n## Notes\n\n" + rep._footnote_block(rep._snapshot_notes(recs) + [rep.TOKENIZER_NOTE])
    )
    target.write_text("".join(parts), encoding="utf-8")
    return target


# ---------------------------------------------------------------- commands


def _ledger_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ledger",
        action="append",
        default=[],
        help="A ledger.jsonl to read (repeatable). Default: every ledger under the output root and CUTSCENE_LEDGER.",
    )
    parser.add_argument("--suite", help="Only records of this suite.")
    parser.add_argument("--task", help="Only records of this task.")


def load_ledgers(ctx: ToolContext, ns: argparse.Namespace) -> tuple[list[RunRecord], list[Path]]:
    """The records the command's ``--ledger``, ``--suite`` and ``--task`` options select, and the ledger paths."""
    from cutscene.bench.results import find_ledgers, load_results

    extra = [ctx.config.resolve_read(p, kind="file") for p in ns.ledger]
    paths = extra if extra else find_ledgers(ctx.config)
    if not paths:
        raise NotFound(
            "no ledger was found",
            fix="pass --ledger runs/<suite>/ledger.jsonl, or set CUTSCENE_LEDGER",
        )
    records = load_results(paths)
    if ns.suite:
        records = [r for r in records if r.suite == ns.suite]
    if ns.task:
        records = [r for r in records if r.task == ns.task]
    return records, paths


def _parse(prog: str, argv: list[str], build: Any) -> argparse.Namespace | int:
    parser = argparse.ArgumentParser(prog=prog)
    build(parser)
    try:
        return parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


@command(
    "bench regrade",
    summary="Rerun the pinned checks on saved run outputs, with no agent, and write the new records.",
)
def bench_regrade(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench regrade [--ledger PATH ...] [--style STYLE] [--out DIR]``."""
    from cutscene.bench.report import emit

    def build(p: argparse.ArgumentParser) -> None:
        _ledger_args(p)
        p.add_argument(
            "--style",
            help="A style.json path, a reference id or a pack name to score outputs against.",
        )
        p.add_argument(
            "--out",
            help="Folder for regraded.jsonl and regrade.json. Default: <output root>/regrade.",
        )

    ns = _parse("cutscene bench regrade", argv, build)
    if isinstance(ns, int):
        return ns

    def body() -> dict[str, Any]:
        records, paths = load_ledgers(ctx, ns)
        out = ctx.config.resolve_write(
            ns.out or (ctx.config.output_root or Path("out")) / "regrade"
        )
        roots = sorted({p.parent for p in paths})
        new = regrade(records, config=ctx.config, style=ns.style, roots=roots)
        changed: list[dict[str, Any]] = []
        for before, after in zip(records, new, strict=True):
            old = {_outcome_key(o): o.ok for o in before.checks}
            now = {_outcome_key(o): o.ok for o in after.checks}
            diff = sorted(
                f"{n}" + (f" ({r})" if r else "")
                for n, r in set(old) | set(now)
                if old.get((n, r)) != now.get((n, r))
            )
            if diff or before.hard_ok != after.hard_ok:
                changed.append(
                    {
                        "run_id": before.run_id,
                        "attempt": before.attempt,
                        "checks": diff,
                        "hard_ok": after.hard_ok,
                    }
                )
        rewrite_ledger(out / "regraded.jsonl", new)
        (out / "regrade.json").write_text(
            json.dumps({"schema": "regrade/1", "records": len(new), "changed": changed}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return {
            "records": len(new),
            "changed": len(changed),
            "passed": sum(1 for r in new if r.passed),
            "ledger": ctx.config.display_path(out / "regraded.jsonl"),
            "detail": ctx.config.display_path(out / "regrade.json"),
        }

    return emit("bench regrade", body)


@command(
    "bench verify",
    summary="Check a submitted results folder: output hashes against records, then a regrade.",
)
def bench_verify(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench verify FOLDER``."""
    from cutscene.bench.report import emit

    def build(p: argparse.ArgumentParser) -> None:
        p.add_argument("folder", help="The results folder: ledger.jsonl and the run folders.")

    ns = _parse("cutscene bench verify", argv, build)
    if isinstance(ns, int):
        return ns

    def body() -> dict[str, Any]:
        report = verify_submission(Path(ns.folder), config=ctx.config)
        result: dict[str, Any] = {
            "ok": report.ok,
            "records": report.records,
            "outputs": report.outputs,
            "regraded": report.regraded,
        }
        if report.problems:
            result["problems"] = report.problems[:20]
            if len(report.problems) > 20:
                result["problems_left_out"] = len(report.problems) - 20
        return result

    return emit("bench verify", body)


@command(
    "bench leaderboard",
    summary="Write the leaderboard: per task, rows grouped by vendor and sorted by dollars per passing edit.",
)
def bench_leaderboard(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench leaderboard [--ledger PATH ...] [--out FILE]``."""
    from cutscene.bench.report import emit

    def build(p: argparse.ArgumentParser) -> None:
        _ledger_args(p)
        p.add_argument(
            "--out",
            help="A .md or .json file, or a folder. Default: <output root>/reports/leaderboard.md.",
        )

    ns = _parse("cutscene bench leaderboard", argv, build)
    if isinstance(ns, int):
        return ns

    def body() -> dict[str, Any]:
        records, _ = load_ledgers(ctx, ns)
        default = (ctx.config.output_root or Path("out")) / "reports" / "leaderboard.md"
        path = leaderboard(records, ctx.config.resolve_write(ns.out or default))
        return {"records": len(records), "leaderboard": ctx.config.display_path(path)}

    return emit("bench leaderboard", body)

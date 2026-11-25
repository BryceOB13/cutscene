"""Reading, writing and grouping benchmark results (``results/1`` ledgers).

A ledger is ``ledger.jsonl``: one :class:`cutscene.schemas.results.RunRecord`
per line, one line per attempt, outage attempts included. This module finds
the ledgers on a machine, reads them without double counting, appends to them
safely while several runs finish at once, groups attempts into report cells,
and writes ``runs.csv``.

Where ledgers are found. :func:`find_ledgers` returns every
``<output_root>/runs/*/ledger.jsonl`` and every path in ``CUTSCENE_LEDGER``
(separated by ``os.pathsep``, a colon on macOS and Linux), plus any paths the
caller adds, sorted and without repeats.

Cells. :func:`cells` groups attempts by identity fields (family, task, model,
variant and profile by default). Inside a cell, an attempt with outcome
``aborted_outage`` counts in ``outages`` and never in ``reps``; an attempt that
is unscored for another reason (a pilot on an old brief) counts in
``unscored``; every other attempt is a rep. When a rep was attempted more than
once without an outage (which the runner does not do, but a merged ledger
can hold), its latest attempt is the one that counts.

Error codes: ``invalid_input`` for a grouping field that ``RunRecord`` does
not have, and for a damaged ledger line (raised by ``read_ledger``, naming
the line).
"""

from __future__ import annotations

import csv
import io
import os
import statistics
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import Field

from cutscene.bench import stats
from cutscene.config import Config
from cutscene.errors import InvalidInput
from cutscene.schemas.base import Model
from cutscene.schemas.cost import TOKEN_TYPES, TokenCounts
from cutscene.schemas.results import RunRecord, append_ledger, read_ledger

__all__ = [
    "DEFAULT_CELL_KEYS",
    "LEDGER_ENV",
    "RUNS_CSV_COLUMNS",
    "Cell",
    "cells",
    "find_ledgers",
    "latest_attempts",
    "load_results",
    "write_result",
    "write_runs_csv",
]

LEDGER_ENV = "CUTSCENE_LEDGER"
"""Environment variable naming extra ledgers, separated by ``os.pathsep``."""

DEFAULT_CELL_KEYS: tuple[str, ...] = ("family", "task", "model", "variant", "profile")
"""The fields a report cell is keyed on unless the caller names others."""

_REP_IDENTITY: tuple[str, ...] = (
    "suite",
    "task",
    "task_version",
    "family",
    "model",
    "harness",
    "effort",
    "variant",
    "profile",
    "pack",
    "pool_clips",
    "rep",
)
"""Fields that name one rep. Two attempts that agree on all of them are attempts at the same rep.

``pool_clips`` (docs/internals/contracts.md 8.0 item 7) keeps runs at two footage pool sizes
apart when they share a suite and rep number (B2 contract note 2).
"""

_IDENTITY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "suite",
    "task",
    "task_version",
    "family",
    "model",
    "harness",
    "cli_version",
    "effort",
    "variant",
    "profile",
    "rendered_by",
    "pack",
    "rep",
    "attempt",
)

RUNS_CSV_COLUMNS: tuple[str, ...] = (
    *_IDENTITY_COLUMNS,
    "outcome",
    "capped_by",
    "scored",
    "passed",
    "tokens_total",
    *(f"tokens_{name}" for name in TOKEN_TYPES),
    "list_usd",
    "plan_share_pct",
    "wall_minutes",
    "checks_passed",
    "checks_total",
    "hard_ok",
    "check_set",
)
"""The columns of ``runs.csv``, in order."""


# ---------------------------------------------------------------- finding and reading


def _absolute(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else Path.cwd() / expanded


def find_ledgers(config: Config, extra: Sequence[Path] = ()) -> list[Path]:
    """Every ledger this configuration knows of, sorted, each listed once.

    That is ``<output_root>/runs/*/ledger.jsonl`` when an output root is set,
    each path in ``CUTSCENE_LEDGER``, and each path in ``extra``. Paths from
    the environment and from ``extra`` are listed whether or not the file
    exists yet; reading a missing ledger gives no records.
    """
    found: set[Path] = set()
    if config.output_root is not None:
        runs = config.output_root / "runs"
        if runs.is_dir():
            found.update(path for path in runs.glob("*/ledger.jsonl") if path.is_file())
    for part in os.environ.get(LEDGER_ENV, "").split(os.pathsep):
        if part.strip():
            found.add(_absolute(Path(part.strip())))
    for path in extra:
        found.add(_absolute(Path(path)))
    return sorted(found)


def load_results(paths: Sequence[Path]) -> list[RunRecord]:
    """Read every ledger in ``paths``, in order, and keep one record per ``(run_id, attempt)``.

    The same ledger listed twice, or a copy of a ledger beside its original,
    adds nothing. When two records share a ``(run_id, attempt)`` but differ
    (a ledger rewritten after scores were imported, say), the one read last
    is kept, at the position the key first appeared. A damaged line raises
    ``InvalidInput`` naming the file and line, so a broken ledger is never
    read as a shorter one.
    """
    order: list[tuple[str, int]] = []
    kept: dict[tuple[str, int], RunRecord] = {}
    for path in paths:
        for record in read_ledger(path):
            key = (record.run_id, record.attempt)
            if key not in kept:
                order.append(key)
            kept[key] = record
    return [kept[key] for key in order]


# ---------------------------------------------------------------- writing


@contextmanager
def _locked(ledger: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``<ledger>.lock`` while the block runs."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger.with_name(ledger.name + ".lock")
    with lock_path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_result(record: RunRecord, ledger: Path) -> None:
    """Append one record to a ledger as one line, under a file lock.

    Several runs finish at once (``bench run --parallel``), so the append is
    serialized through an exclusive lock on ``<ledger>.lock`` beside the
    ledger. The ledger and its folder are created when missing. The record
    is validated again before writing, so a record changed after it was built
    cannot put a line in the ledger that ``read_ledger`` would reject.
    """
    checked = RunRecord.model_validate(record.model_dump(by_alias=True))
    path = Path(ledger)
    with _locked(path):
        append_ledger(path, checked)


# ---------------------------------------------------------------- grouping


def _rep_key(record: RunRecord) -> tuple[Any, ...]:
    return tuple(getattr(record, name) for name in _REP_IDENTITY)


def latest_attempts(records: Iterable[RunRecord]) -> list[RunRecord]:
    """The latest attempt of every rep, one record per rep.

    A rep is named by suite, task and task version, family, model, harness,
    effort, variant, profile, pack, footage pool size and rep number. Of its attempts the one with
    the highest ``attempt`` is kept (the last one read when two share a
    number). The result is sorted by those fields, so it does not depend on
    the order of the input.
    """
    best: dict[tuple[Any, ...], RunRecord] = {}
    for record in records:
        key = _rep_key(record)
        current = best.get(key)
        if current is None or record.attempt >= current.attempt:
            best[key] = record
    return [best[key] for key in sorted(best, key=_sortable)]


def _sortable(key: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    """A sort key that orders None before any value and never compares None with a value."""
    return tuple((0, "") if value is None else (1, value) for value in key)


class Cell(Model):
    """One report cell: the attempts that share the grouping fields, counted and summarized."""

    key: dict[str, str] = Field(
        description="The grouping fields and their values. A field with no value is an empty string.",
        examples=[
            {
                "family": "talking_head",
                "task": "talking_head",
                "model": "claude-opus-5-5",
                "variant": "guided",
                "profile": "quality_max",
            }
        ],
    )
    reps: int = Field(
        ge=0, description="Scored reps, one per rep number and identity.", examples=[3]
    )
    passed: int = Field(ge=0, description="Reps that passed every hard check.", examples=[2])
    outages: int = Field(
        ge=0,
        description="Attempts that ended in an outage. They are retried and never count as reps.",
        examples=[1],
    )
    unscored: int = Field(
        default=0,
        ge=0,
        description="Attempts marked unscored for a reason other than an outage, such as a pilot on an old brief.",
        examples=[0],
    )
    per_rep: list[bool] = Field(
        description="Whether each rep passed, in rep order.", examples=[[True, False, True]]
    )
    rate_text: str = Field(
        description="The pass rate as stats.rate_text prints it.", examples=["2 of 3"]
    )
    total_tokens_median: float | None = Field(
        default=None, description="Median of tokens.total over the reps.", examples=[35132544.0]
    )
    tokens_by_type_median: TokenCounts | None = Field(
        default=None,
        description="Median of each token type over the reps. Its total is the sum of those medians, which can differ from total_tokens_median.",
    )
    list_usd_median: float | None = Field(
        default=None,
        description="Median list-price dollars over the reps. None when any rep has no known price.",
        examples=[12.61],
    )
    minutes_median: float | None = Field(
        default=None, description="Median wall minutes over the reps.", examples=[48.2]
    )


def _key_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    label = getattr(value, "label", None)
    if isinstance(label, str):
        return label
    return str(value)


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _tokens_median(records: Sequence[RunRecord]) -> TokenCounts | None:
    if not records:
        return None
    counts = [record.tokens for record in records]

    def required(name: str) -> int:
        values: list[int] = [getattr(c, name) for c in counts]
        return round(statistics.median(values))

    def optional(name: str) -> int | None:
        present: list[int] = [getattr(c, name) for c in counts if getattr(c, name) is not None]
        return round(statistics.median(present)) if present else None

    inside = {c.reasoning_in_output for c in counts if c.reasoning is not None}
    return TokenCounts(
        input=required("input"),
        cache_read=required("cache_read"),
        cache_write=required("cache_write"),
        output=required("output"),
        reasoning=optional("reasoning"),
        reasoning_in_output=inside.pop() if len(inside) == 1 else None,
        image=optional("image"),
    )


def _cell(key: dict[str, str], records: Sequence[RunRecord]) -> Cell:
    outages = sum(1 for r in records if r.outcome == "aborted_outage")
    unscored = sum(1 for r in records if r.outcome != "aborted_outage" and not r.scored)
    scored = latest_attempts(r for r in records if r.outcome != "aborted_outage" and r.scored)
    scored.sort(key=lambda r: (r.rep, _sortable(_rep_key(r))))
    per_rep = [r.passed for r in scored]
    passed = sum(per_rep)
    usd = [r.list_usd for r in scored]
    return Cell(
        key=key,
        reps=len(scored),
        passed=passed,
        outages=outages,
        unscored=unscored,
        per_rep=per_rep,
        rate_text=stats.rate_text(passed, len(scored)),
        total_tokens_median=_median([r.tokens.total for r in scored]),
        tokens_by_type_median=_tokens_median(scored),
        list_usd_median=(
            _median([u for u in usd if u is not None])
            if usd and all(u is not None for u in usd)
            else None
        ),
        minutes_median=_median([r.wall_minutes for r in scored]),
    )


def cells(
    records: Iterable[RunRecord],
    *,
    by: Sequence[str] = DEFAULT_CELL_KEYS,
) -> dict[tuple[str, ...], Cell]:
    """Group attempts into report cells keyed by the values of the ``by`` fields, sorted by key.

    Outage attempts count in ``outages``, unscored attempts in ``unscored``, and
    neither in ``reps``. A rep attempted more than once counts once, by its
    latest scored attempt. Medians are over the reps.
    """
    # A bare string is one field name, not a sequence of one-letter names.
    fields = (by,) if isinstance(by, str) else tuple(by)
    if not fields:
        raise InvalidInput(
            "cells needs at least one field to group by", fix='use by=("task", "model")'
        )
    unknown = [name for name in fields if name not in RunRecord.model_fields]
    if unknown:
        raise InvalidInput(
            f"RunRecord has no field {', '.join(repr(n) for n in unknown)}",
            fix=f"group by fields of RunRecord, for example {DEFAULT_CELL_KEYS!r}",
        )
    groups: dict[tuple[str, ...], list[RunRecord]] = {}
    for record in records:
        key = tuple(_key_value(getattr(record, name)) for name in fields)
        groups.setdefault(key, []).append(record)
    return {key: _cell(dict(zip(fields, key, strict=True)), groups[key]) for key in sorted(groups)}


# ---------------------------------------------------------------- runs.csv


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _row(record: RunRecord) -> list[str]:
    tokens = record.tokens
    values: list[Any] = [getattr(record, name) for name in _IDENTITY_COLUMNS]
    values += [record.outcome, record.capped_by, record.scored, record.passed, tokens.total]
    values += [getattr(tokens, name) for name in TOKEN_TYPES]
    values += [
        record.list_usd,
        record.plan_share_pct,
        record.wall_minutes,
        record.checks_passed,
        record.checks_total,
        record.hard_ok,
        record.check_set.label if record.check_set is not None else None,
    ]
    return [_csv_value(v) for v in values]


def _row_order(record: RunRecord) -> tuple[Any, ...]:
    return (*_sortable(_rep_key(record)), record.attempt, record.run_id)


def write_runs_csv(records: Iterable[RunRecord], path: Path) -> Path:
    """Write ``runs.csv``: one row per attempt, outages included, in a stable order.

    Columns are ``RUNS_CSV_COLUMNS``: the identity fields, outcome, ``capped_by``,
    ``scored``, ``passed``, ``tokens.total`` and each type in ``TOKEN_TYPES``
    order, ``list_usd``, ``plan_share_pct``, wall minutes, checks passed and
    total, ``hard_ok`` and the check set label. An empty field means no value
    (an unpriced model's ``list_usd`` is empty, never 0). The file is written
    beside the target and renamed over it. Returns the path written.
    """
    rows = sorted(records, key=_row_order)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(RUNS_CSV_COLUMNS)
    for record in rows:
        writer.writerow(_row(record))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(target.name + ".tmp")
    scratch.write_text(buffer.getvalue(), encoding="utf-8")
    os.replace(scratch, target)
    return target

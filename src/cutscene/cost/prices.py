"""Dated price snapshots and list-price dollars from token counts.

Module M9 (docs/internals/contracts.md section 6). A snapshot is ``prices/<date>.json`` in
``prices/1`` form (:class:`cutscene.schemas.cost.PriceSnapshot`). Run records
pin the snapshot their dollars came from, so a snapshot is never edited after
it is written: ``cutscene prices update`` writes a new dated file.

Pricing rules, the same for every provider:

- Every token type with a nonzero count needs its price. When one is missing
  the breakdown has ``priced=False`` and every dollar field ``None``; reports
  print ``n/a``, never ``$0``.
- Cache writes are always priced. Counts split by lifetime are priced at the
  short and long rates; an unsplit count is priced at the short rate and an
  assumption says so.
- Reasoning tokens that are billed outside output (``reasoning_in_output`` is
  false) are priced at the output rate on top of output.
- A model with a long-context tier (requests above ``threshold_tokens`` of
  input cost more) is priced request by request. With the tokens of each
  request (``request_tokens``) every request is billed at its own tier and
  the sum is exact. With only the input size of each request
  (``request_input_tokens``) the run's input types are split between the
  tiers by the input share of the long requests and its output by their share
  of the request count, because the counts do not say which request each
  output token belongs to; ``per_request`` is then false unless every request
  falls in one tier, and an assumption says so. Without either, the
  short-context tier is used and an assumption says so. A model with one
  tier needs no per-request counts.

Commands: ``cutscene prices show`` prints the newest snapshot as a table and
``cutscene prices update --from FILE`` validates pasted rows and writes a new
snapshot into ``--dir`` (inside the output root; default
``<output root>/prices``). Neither fetches a page. No command writes the
snapshots that ship with cutscene; a new shipped snapshot is a commit.

Error codes: ``not_found`` (no such snapshot), ``invalid_input`` (a snapshot
or pasted rows that do not match ``prices/1``), ``exists`` (a different
snapshot already holds the date), ``no_output_root`` and
``path_outside_roots`` (where the snapshot would be written).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

from cutscene import safefs
from cutscene.config import Config, cache_key, data_dir
from cutscene.errors import InvalidInput, NotFound, PathRefused, Refused
from cutscene.schemas.cost import CostBreakdown, ModelPrice, PriceSnapshot, TokenCounts, Usage
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "PROBLEMS_SHOWN",
    "credits_for",
    "format_snapshot",
    "list_snapshots",
    "load_snapshot",
    "merge_rows",
    "price",
    "row_problems",
    "write_snapshot",
]

_SNAPSHOT_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")
_PER_MILLION = 1_000_000.0
_DIGITS = 6

PROBLEMS_SHOWN = 8
"""Problems an error keeps in its message and details; the rest are counted and, with a configuration, written to a detail file."""

_PROBLEM_CHARS = 160
_DETAIL_NAMESPACE = "estimate"


# ---------------------------------------------------------------- problem lists


def _cut(text: str, limit: int = _PROBLEM_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _problems_error(
    head: str,
    problems: Sequence[str],
    *,
    fix: str,
    config: Config | None,
) -> InvalidInput:
    """``InvalidInput`` for a list of problems, kept within the error budget.

    The message names the count and the first three problems; ``details``
    keeps the first :data:`PROBLEMS_SHOWN`, each cut to 160 characters, and
    counts the rest. When the list is longer and a configuration is given, the
    whole list goes to ``<cache>/estimate/<key>.problems.json`` and
    ``details["detail"]`` names it.
    """
    shown = [_cut(p) for p in problems[:PROBLEMS_SHOWN]]
    details: dict[str, Any] = {"problems": shown}
    left_out = len(problems) - len(shown)
    if left_out > 0:
        details["problems_left_out"] = left_out
        if config is not None:
            target = config.cache_path(
                _DETAIL_NAMESPACE, cache_key("price-problems", head, *problems), ".problems.json"
            )
            body = {"schema": "price-problems/1", "about": head, "problems": list(problems)}
            config.write_text(target, json.dumps(body, indent=2, ensure_ascii=False) + "\n")
            details["detail"] = config.display_path(target)
    message = f"{head}: {len(problems)} problem(s): " + "; ".join(_cut(p, 120) for p in shown[:3])
    if len(problems) > 3:
        message += f"; and {len(problems) - 3} more"
    return InvalidInput(message, fix=fix, details=details)


# ---------------------------------------------------------------- snapshots


def _snapshot_ids(folder: Path) -> list[str]:
    """Snapshot ids in one of cutscene's own data folders. Links are skipped, never followed."""
    if not folder.is_dir():
        return []
    ids = []
    with os.scandir(folder) as entries:
        for entry in entries:
            match = _SNAPSHOT_NAME.match(entry.name)
            if match and entry.is_file(follow_symlinks=False):
                ids.append(match.group(1))
    return sorted(ids)


def _folder_ids(folder: Path, config: Config) -> list[str]:
    """Snapshot ids in a folder inside the configuration's roots. Links are skipped, never followed."""
    try:
        real = config.resolve_read(folder, kind="dir")
    except NotFound:
        return []
    return _snapshot_ids(real)


def _snapshot_from_bytes(raw: bytes, name: str, config: Config | None) -> PriceSnapshot:
    try:
        return PriceSnapshot.model_validate_json(raw)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise _problems_error(
            f"{name} is not a prices/1 snapshot",
            problems,
            fix="write the snapshot again with: cutscene prices update --from rows.json",
            config=config,
        ) from None


def _read_data_snapshot(path: Path) -> PriceSnapshot:
    """A snapshot that ships with cutscene, opened without following a link at any step."""
    with safefs.open_read(path) as handle:
        raw = handle.read()
    return _snapshot_from_bytes(raw, path.name, None)


def list_snapshots() -> list[str]:
    """Ids of the snapshots in ``data_dir("prices")``, oldest first. An id is the snapshot's date."""
    return _snapshot_ids(data_dir("prices"))


def _check_id(snapshot: PriceSnapshot, snapshot_id: str) -> PriceSnapshot:
    if snapshot.id != snapshot_id:
        raise InvalidInput(
            f"{snapshot_id}.json holds id {snapshot.id!r}; a snapshot's id is its file's date",
            fix=f'set "id" to "{snapshot_id}"',
        )
    return snapshot


def _pick_id(ids: list[str], snapshot_id: str | None) -> str:
    if snapshot_id is None:
        if not ids:
            raise NotFound(
                "no price snapshot is installed",
                fix="write one with: cutscene prices update --from rows.json",
            )
        return ids[-1]
    if snapshot_id not in ids:
        shown = ids[-20:]
        raise NotFound(
            f"there is no price snapshot {snapshot_id!r}",
            fix=("use one of: " + ", ".join(shown)) if shown else "no snapshots are installed",
            details={"snapshot": _cut(snapshot_id, 40), "known": shown},
        )
    return snapshot_id


def load_snapshot(snapshot_id: str | None = None) -> PriceSnapshot:
    """A price snapshot by id, the newest when ``snapshot_id`` is None. Raises ``NotFound``."""
    folder = data_dir("prices")
    chosen = _pick_id(_snapshot_ids(folder), snapshot_id)
    return _check_id(_read_data_snapshot(folder / f"{chosen}.json"), chosen)


def _load_from_folder(folder: Path, snapshot_id: str, config: Config) -> PriceSnapshot:
    raw = config.read_bytes(folder / f"{snapshot_id}.json")
    return _check_id(_snapshot_from_bytes(raw, f"{snapshot_id}.json", config), snapshot_id)


# ---------------------------------------------------------------- pricing


def _usd(tokens: float, rate: float) -> float:
    return tokens * rate / _PER_MILLION


def _fmt_tokens(n: int) -> str:
    return f"{n:,}"


def _write_split(tokens: TokenCounts) -> tuple[int, int, bool]:
    """Short and long cache-write counts, and whether the counts carried the split."""
    if tokens.cache_write_short is not None or tokens.cache_write_long is not None:
        return tokens.cache_write_short or 0, tokens.cache_write_long or 0, True
    return tokens.cache_write, 0, False


def _billed_output(tokens: TokenCounts) -> int:
    return tokens.output + ((tokens.reasoning or 0) if tokens.reasoning_in_output is False else 0)


def _required_rates(tokens: TokenCounts, entry: ModelPrice) -> list[str]:
    """Names of the price fields a nonzero count needs but the entry lacks."""
    missing: list[str] = []
    if tokens.input and entry.input is None:
        missing.append("input")
    if tokens.cache_read and entry.cache_read is None:
        missing.append("cache_read")
    short_count, long_count, _ = _write_split(tokens)
    if short_count and entry.cache_write_short is None:
        missing.append("cache_write_short")
    if long_count and entry.cache_write_long is None:
        missing.append("cache_write_long")
    if _billed_output(tokens) and entry.output is None:
        missing.append("output")
    return missing


class _Rates:
    """The rates of one tier, with the short-context rate standing in where a tier leaves one out."""

    def __init__(self, entry: ModelPrice, long: bool) -> None:
        tier = entry.long_context if long else None

        def pick(name: str) -> float:
            value = getattr(tier, name) if tier is not None else None
            if value is None:
                value = getattr(entry, name)
            return float(value or 0.0)

        self.input = pick("input")
        self.cache_read = pick("cache_read")
        self.cache_write_short = pick("cache_write_short")
        self.cache_write_long = pick("cache_write_long")
        self.output = pick("output")


def _cost_parts(
    tokens: TokenCounts,
    rates: _Rates,
    input_share: float = 1.0,
    output_share: float = 1.0,
) -> list[float]:
    """Dollars for input, cache reads, cache writes and output, each scaled by its share."""
    short_count, long_count, _ = _write_split(tokens)
    return [
        _usd(tokens.input * input_share, rates.input),
        _usd(tokens.cache_read * input_share, rates.cache_read),
        _usd(short_count * input_share, rates.cache_write_short)
        + _usd(long_count * input_share, rates.cache_write_long),
        _usd(_billed_output(tokens) * output_share, rates.output),
    ]


def _add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b, strict=True)]


def _requests_match(requests: Sequence[TokenCounts], tokens: TokenCounts) -> bool:
    """True when the per-request counts add up to the run's counts, type by type."""
    if not requests:
        return False
    return (
        sum(r.input for r in requests) == tokens.input
        and sum(r.cache_read for r in requests) == tokens.cache_read
        and sum(r.cache_write for r in requests) == tokens.cache_write
        and sum(_billed_output(r) for r in requests) == _billed_output(tokens)
    )


def _unsplit_note(count: int, entry: ModelPrice) -> str:
    lifetime = entry.cache_lifetimes[0] if entry.cache_lifetimes else "short"
    return (
        f"{_fmt_tokens(count)} cache-write tokens have no lifetime split; "
        f"priced at the {lifetime} rate"
    )


def price(
    tokens: TokenCounts,
    model: str,
    snapshot: PriceSnapshot,
    *,
    request_input_tokens: Sequence[int] | None = None,
    request_tokens: Sequence[TokenCounts] | None = None,
) -> CostBreakdown:
    """List-price dollars for ``tokens`` of ``model`` under ``snapshot``.

    ``request_tokens`` holds the tokens of each model request and
    ``request_input_tokens`` the input size of each (fresh + cache read +
    cache write), when the transcript gives them. See the module docstring for
    the rules. The breakdown never prints ``$0`` for an unknown price:
    ``priced`` is false and the amounts are ``None``.
    """
    entry = snapshot.find(model)
    if entry is None:
        return CostBreakdown(
            snapshot=snapshot.id,
            model=model,
            priced=False,
            assumptions=[f"snapshot {snapshot.id} has no price for {_cut(model, 80)}"],
        )
    missing = _required_rates(tokens, entry)
    if missing:
        return CostBreakdown(
            snapshot=snapshot.id,
            model=entry.id,
            priced=False,
            assumptions=[
                f"snapshot {snapshot.id} has no {', '.join(missing)} price for {entry.id}"
            ],
        )
    assumptions: list[str] = []
    short_rates = _Rates(entry, long=False)
    tier = entry.long_context
    requests = list(request_tokens or [])
    exact = tier is not None and _requests_match(requests, tokens)
    if requests and tier is not None and not exact:
        assumptions.append(
            f"the {len(requests)} per-request counts do not add up to the run's counts; "
            "only their input sizes were used"
        )

    per_request = True
    long_requests: int | None = None
    if exact and tier is not None:
        long_rates = _Rates(entry, long=True)
        parts = [0.0, 0.0, 0.0, 0.0]
        long_requests = 0
        unsplit = 0
        for request in requests:
            above = request.total_input > tier.threshold_tokens
            long_requests += int(above)
            parts = _add(parts, _cost_parts(request, long_rates if above else short_rates))
            if not _write_split(request)[2]:
                unsplit += request.cache_write
        if unsplit:
            assumptions.append(_unsplit_note(unsplit, entry))
        if long_requests:
            assumptions.append(
                f"{long_requests} of {len(requests)} requests were above "
                f"{_fmt_tokens(tier.threshold_tokens)} input tokens and priced at the "
                "long-context tier"
            )
    else:
        if tokens.cache_write and not _write_split(tokens)[2]:
            assumptions.append(_unsplit_note(tokens.cache_write, entry))
        input_share_long = output_share_long = 0.0
        if tier is not None:
            sizes = [int(n) for n in request_input_tokens or [] if n is not None]
            if not sizes and requests:
                sizes = [r.total_input for r in requests]
            if sizes:
                above_sizes = [n for n in sizes if n > tier.threshold_tokens]
                long_requests = len(above_sizes)
                total_in = sum(sizes)
                input_share_long = sum(above_sizes) / total_in if total_in else 0.0
                output_share_long = len(above_sizes) / len(sizes)
                mixed = 0 < len(above_sizes) < len(sizes)
                per_request = not mixed
                if mixed:
                    assumptions.append(
                        f"{len(above_sizes)} of {len(sizes)} requests were above "
                        f"{_fmt_tokens(tier.threshold_tokens)} input tokens; without each "
                        "request's tokens, input is split between the tiers by input share "
                        "and output by share of requests, so the long-context share is estimated"
                    )
                elif above_sizes:
                    assumptions.append(
                        f"all {len(sizes)} requests were above "
                        f"{_fmt_tokens(tier.threshold_tokens)} input tokens and priced at the "
                        "long-context tier"
                    )
            else:
                per_request = False
                if tokens.total:
                    assumptions.append(
                        "no per-request input sizes: priced at the short-context tier; requests "
                        f"above {_fmt_tokens(tier.threshold_tokens)} input tokens cost more"
                    )
        parts = _cost_parts(tokens, short_rates, 1.0 - input_share_long, 1.0 - output_share_long)
        if input_share_long or output_share_long:
            parts = _add(
                parts,
                _cost_parts(tokens, _Rates(entry, long=True), input_share_long, output_share_long),
            )

    input_usd, cache_read_usd, cache_write_usd, output_usd = parts
    total = input_usd + cache_read_usd + cache_write_usd + output_usd
    return CostBreakdown(
        snapshot=snapshot.id,
        model=entry.id,
        priced=True,
        input_usd=round(input_usd, _DIGITS),
        cache_read_usd=round(cache_read_usd, _DIGITS),
        cache_write_usd=round(cache_write_usd, _DIGITS),
        output_usd=round(output_usd, _DIGITS),
        total_usd=round(total, _DIGITS),
        per_request=per_request,
        long_context_requests=long_requests,
        assumptions=assumptions,
    )


# ---------------------------------------------------------------- show and update


def credits_for(usage: Usage, snapshot: PriceSnapshot) -> float | None:
    """Plan credits a run used, from the Codex rate card in ``snapshot``.

    Fresh input and cache writes are billed at the input rate, cache reads at
    the cached rate, and output with reasoning at the output rate, all per
    million tokens. ``None`` when the run names no model, the snapshot has no
    entry for it, or the entry has no credit rate card (every Claude model).
    """
    if not usage.model:
        return None
    entry = snapshot.find(usage.model)
    if entry is None or entry.credits is None:
        return None
    t = usage.tokens
    rates = entry.credits
    total = (
        (t.input + t.cache_write) * rates.input
        + t.cache_read * rates.cache_read
        + _billed_output(t) * rates.output
    ) / _PER_MILLION
    return round(total, _DIGITS)


def _rate_text(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}".rstrip("0").rstrip(".") if value < 1 else f"{value:.2f}"


def format_snapshot(snapshot: PriceSnapshot) -> str:
    """The snapshot as a plain-text table, dollars per million tokens."""
    header = [
        "model",
        "id",
        "input",
        "cache read",
        "cache write short",
        "cache write long",
        "output",
        "long context",
        "read on",
    ]
    rows: list[list[str]] = []
    for m in snapshot.models:
        if m.long_context is not None:
            t = m.long_context
            tier = (
                f"> {t.threshold_tokens:,}: in {_rate_text(t.input)}, "
                f"read {_rate_text(t.cache_read)}, out {_rate_text(t.output)}"
            )
        else:
            tier = "-"
        lifetimes = m.cache_lifetimes or ("short", "long")
        rows.append(
            [
                m.name,
                m.id,
                _rate_text(m.input),
                _rate_text(m.cache_read),
                f"{_rate_text(m.cache_write_short)} ({lifetimes[0]})",
                f"{_rate_text(m.cache_write_long)} ({lifetimes[1]})",
                _rate_text(m.output),
                tier,
                m.read_on,
            ]
        )
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()

    out = [
        f"price snapshot {snapshot.id}, {snapshot.currency} per million tokens",
        line(header),
        line(["-" * w for w in widths]),
        *(line(r) for r in rows),
    ]
    if snapshot.notes:
        out += ["", snapshot.notes]
    return "\n".join(out) + "\n"


def _parse_rows(raw: bytes, name: str) -> dict[str, Any]:
    """The pasted rows of a JSON or TOML file, by the file's suffix."""
    toml = name.lower().endswith(".toml")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InvalidInput(
            f"{_cut(name, 80)} is not UTF-8 text",
            fix="save the pasted rows as UTF-8 JSON or TOML",
        ) from None
    try:
        data: Any = tomllib.loads(text) if toml else json.loads(text)
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        raise InvalidInput(
            f"{_cut(name, 80)} is not valid {'TOML' if toml else 'JSON'}: {_cut(str(exc), 200)}",
            fix="paste the rows as a prices/1 object with a models list",
        ) from None
    if isinstance(data, list):
        data = {"models": data}
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise InvalidInput(
            f"{_cut(name, 80)} holds no models list",
            fix='write {"models": [{"id": ..., "name": ..., "provider": ..., "input": ..., '
            '"source_url": ..., "read_on": "YYYY-MM-DD"}]}',
        )
    return data


_ROWS_FIX = (
    "every row needs id, name, provider, source_url and read_on (YYYY-MM-DD); "
    "rates are dollars per million tokens"
)


def row_problems(rows: dict[str, Any]) -> tuple[list[ModelPrice], list[str]]:
    """The pasted rows that are valid ``ModelPrice`` objects, and every problem with the rest."""
    problems: list[str] = []
    pasted: list[ModelPrice] = []
    for index, row in enumerate(rows.get("models") or []):
        try:
            pasted.append(ModelPrice.model_validate(row))
        except ValidationError as exc:
            name = row.get("id", f"row {index}") if isinstance(row, dict) else f"row {index}"
            for err in exc.errors():
                where = ".".join(str(p) for p in err["loc"]) or "(row)"
                problems.append(f"{_cut(str(name), 60)}: {where}: {err['msg']}")
    ids = [m.id for m in pasted]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"{_cut(dup, 60)}: appears more than once")
    return pasted, problems


def merge_rows(
    base: PriceSnapshot | None,
    rows: dict[str, Any],
    snapshot_id: str,
    *,
    config: Config | None = None,
) -> PriceSnapshot:
    """A new snapshot: ``base`` with the pasted rows replacing rows of the same id and the rest added.

    Each pasted row is a full ``ModelPrice``. ``rows`` may also carry
    ``notes``. Raises ``InvalidInput`` listing the problems: the first
    :data:`PROBLEMS_SHOWN` in the error, and with ``config`` all of them in a
    detail file in the cache.
    """
    pasted, problems = row_problems(rows)
    if problems:
        raise _problems_error(
            "the pasted rows are not valid", problems, fix=_ROWS_FIX, config=config
        )
    by_id: dict[str, ModelPrice] = {m.id: m for m in (base.models if base else [])}
    for m in pasted:
        by_id[m.id] = m
    order = [m.id for m in (base.models if base else [])]
    order += [m.id for m in pasted if m.id not in order]
    notes = str(rows.get("notes") or (base.notes if base else ""))
    try:
        return PriceSnapshot(id=snapshot_id, models=[by_id[i] for i in order], notes=notes)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise _problems_error(
            "the merged snapshot is not valid prices/1", problems, fix=_ROWS_FIX, config=config
        ) from None


def _snapshot_text(snapshot: PriceSnapshot) -> str:
    return json.dumps(snapshot.to_json_dict(), indent=2, ensure_ascii=False) + "\n"


def write_snapshot(snapshot: PriceSnapshot, folder: Path, *, config: Config) -> Path:
    """Write ``<folder>/<id>.json`` inside the configuration's write roots. Returns the real path.

    The folder must exist. An identical snapshot already there is left alone;
    a different one is refused with code ``exists``, because run records may
    pin it. The file is written by temporary file and rename, never through a
    link, and never over a file that appears in the meantime.
    """
    target = folder / f"{snapshot.id}.json"
    try:
        existing_raw: bytes | None = config.read_bytes(target)
    except NotFound:
        existing_raw = None
    if existing_raw is not None:
        existing = _snapshot_from_bytes(existing_raw, target.name, config)
        if existing == snapshot:
            return config.resolve_write(target)
        raise Refused(
            f"snapshot {snapshot.id} already exists and differs; run records may pin it",
            code="exists",
            fix="write the change on another day with --date, or keep the snapshot as it is",
            details={"snapshot": snapshot.id},
        )
    return config.write_text(target, _snapshot_text(snapshot), overwrite=False)


def _update_folder(config: Config, given: str | None) -> Path:
    """Where ``prices update`` writes: ``--dir`` or ``<output root>/prices``, inside the write roots."""
    if given:
        return config.resolve_write(given)
    if config.output_root is None:
        raise PathRefused(
            "prices update has nowhere to write: no output root is configured",
            code="no_output_root",
            fix="pass --dir <folder> inside the output root, or set the output root with --out "
            "or [roots] output in cutscene.toml",
            details={"output_root": None},
        )
    return config.resolve_write(config.output_root / "prices")


@command("prices show", summary="Print the newest price snapshot, or one by date, as a table.")
def prices_show(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene prices show [SNAPSHOT] [--json]``."""
    parser = argparse.ArgumentParser(prog="cutscene prices show")
    parser.add_argument("snapshot", nargs="?", help="Snapshot date (YYYY-MM-DD). Default: newest.")
    parser.add_argument("--json", action="store_true", help="Print the snapshot as JSON.")
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    snapshot = load_snapshot(ns.snapshot)
    if ns.json:
        sys.stdout.write(_snapshot_text(snapshot))
    else:
        sys.stdout.write(format_snapshot(snapshot))
    return 0


@command(
    "prices update",
    summary="Validate pasted price rows and write them as a new dated snapshot. Fetches nothing.",
)
def prices_update(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene prices update --from FILE [--date YYYY-MM-DD] [--dir FOLDER]``."""
    parser = argparse.ArgumentParser(prog="cutscene prices update")
    parser.add_argument(
        "--from",
        dest="source",
        required=True,
        help="JSON or TOML file with a models list in prices/1 row shape.",
    )
    parser.add_argument("--date", help="Snapshot date (YYYY-MM-DD). Default: today.")
    parser.add_argument(
        "--dir",
        help="Folder to write into, inside the output root. Default: <output root>/prices.",
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    snapshot_id = ns.date or _dt.date.today().isoformat()
    try:
        valid = bool(re.match(r"^\d{4}-\d{2}-\d{2}$", snapshot_id)) and bool(
            _dt.date.fromisoformat(snapshot_id)
        )
    except ValueError:
        valid = False
    if not valid:
        raise InvalidInput(
            f"--date {_cut(snapshot_id, 40)!r} is not a calendar date in YYYY-MM-DD form",
            fix="--date 2026-11-24",
        )
    config = ctx.config
    rows = _parse_rows(config.read_bytes(ns.source), Path(ns.source).name)
    folder = _update_folder(config, ns.dir)
    base: PriceSnapshot | None = None
    earlier = [i for i in _folder_ids(folder, config) if i < snapshot_id]
    if earlier:
        base = _load_from_folder(folder, earlier[-1], config)
    else:
        shipped = [i for i in list_snapshots() if i < snapshot_id]
        if shipped:
            base = load_snapshot(shipped[-1])
    merged = merge_rows(base, rows, snapshot_id, config=config)
    config.make_dirs(folder)
    path = write_snapshot(merged, folder, config=config)
    changed = [m.id for m in merged.models if base is None or base.find(m.id) != m]
    listed = ", ".join(_cut(c, 60) for c in changed[:20])
    if len(changed) > 20:
        listed += f" and {len(changed) - 20} more"
    sys.stdout.write(
        f"wrote {config.display_path(path)}: {len(merged.models)} models, "
        f"{len(changed)} new or changed" + (f" ({listed})" if changed else "") + "\n"
    )
    return 0

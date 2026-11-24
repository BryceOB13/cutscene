"""Dated price snapshots and list-price dollars from token counts.

Module M9 (CONTRACTS.md section 6). A snapshot is ``prices/<date>.json`` in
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
  input cost more) is priced request by request when per-request input sizes
  are known. The input token types are split between the tiers by the input
  share of the requests above the threshold and output by their share of the
  request count, because aggregate counts do not say which request each token
  belongs to. Without per-request sizes the short-context tier is used and an
  assumption says so. A model with one tier needs no per-request sizes.

Commands: ``cutscene prices show`` prints the newest snapshot as a table and
``cutscene prices update --from FILE`` validates pasted rows and writes a new
snapshot dated today. Neither fetches a page.

Error codes: ``not_found`` (no such snapshot), ``invalid_input`` (a snapshot
or pasted rows that do not match ``prices/1``), ``exists`` (a different
snapshot already holds today's date).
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

from cutscene.config import data_dir
from cutscene.errors import InvalidInput, NotFound, Refused
from cutscene.schemas.cost import CostBreakdown, ModelPrice, PriceSnapshot, TokenCounts
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "format_snapshot",
    "list_snapshots",
    "load_snapshot",
    "merge_rows",
    "price",
    "write_snapshot",
]

_SNAPSHOT_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")
_PER_MILLION = 1_000_000.0
_DIGITS = 6


def _snapshot_ids(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    ids = []
    for entry in folder.iterdir():
        match = _SNAPSHOT_NAME.match(entry.name)
        if match and entry.is_file():
            ids.append(match.group(1))
    return sorted(ids)


def _read_snapshot_file(path: Path) -> PriceSnapshot:
    try:
        return PriceSnapshot.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise InvalidInput(
            f"{path.name} is not a prices/1 snapshot: " + "; ".join(problems[:5]),
            details={"problems": problems},
        ) from None


def list_snapshots() -> list[str]:
    """Ids of the snapshots in ``data_dir("prices")``, oldest first. An id is the snapshot's date."""
    return _snapshot_ids(data_dir("prices"))


def _load_from(folder: Path, snapshot_id: str | None) -> PriceSnapshot:
    ids = _snapshot_ids(folder)
    if snapshot_id is None:
        if not ids:
            raise NotFound(
                "no price snapshot is installed",
                fix="write one with: cutscene prices update --from rows.json",
            )
        snapshot_id = ids[-1]
    if snapshot_id not in ids:
        raise NotFound(
            f"there is no price snapshot {snapshot_id!r}",
            fix=("use one of: " + ", ".join(ids)) if ids else "no snapshots are installed",
            details={"snapshot": snapshot_id, "known": ids},
        )
    snapshot = _read_snapshot_file(folder / f"{snapshot_id}.json")
    if snapshot.id != snapshot_id:
        raise InvalidInput(
            f"{snapshot_id}.json holds id {snapshot.id!r}; a snapshot's id is its file's date",
            fix=f'set "id" to "{snapshot_id}"',
        )
    return snapshot


def load_snapshot(snapshot_id: str | None = None) -> PriceSnapshot:
    """A price snapshot by id, the newest when ``snapshot_id`` is None. Raises ``NotFound``."""
    return _load_from(data_dir("prices"), snapshot_id)


def _usd(tokens: float, rate: float) -> float:
    return tokens * rate / _PER_MILLION


def _fmt_tokens(n: int) -> str:
    return f"{n:,}"


def _required_rates(tokens: TokenCounts, entry: ModelPrice) -> list[str]:
    """Names of the price fields a nonzero count needs but the entry lacks."""
    missing: list[str] = []
    if tokens.input and entry.input is None:
        missing.append("input")
    if tokens.cache_read and entry.cache_read is None:
        missing.append("cache_read")
    split = tokens.cache_write_short is not None or tokens.cache_write_long is not None
    short_count = (tokens.cache_write_short or 0) if split else tokens.cache_write
    long_count = (tokens.cache_write_long or 0) if split else 0
    if short_count and entry.cache_write_short is None:
        missing.append("cache_write_short")
    if long_count and entry.cache_write_long is None:
        missing.append("cache_write_long")
    billed_reasoning = (tokens.reasoning or 0) if tokens.reasoning_in_output is False else 0
    if (tokens.output or billed_reasoning) and entry.output is None:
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
    input_share: float,
    output_share: float,
    short_count: int,
    long_count: int,
) -> tuple[float, float, float, float]:
    billed_output = tokens.output + (
        (tokens.reasoning or 0) if tokens.reasoning_in_output is False else 0
    )
    return (
        _usd(tokens.input * input_share, rates.input),
        _usd(tokens.cache_read * input_share, rates.cache_read),
        _usd(short_count * input_share, rates.cache_write_short)
        + _usd(long_count * input_share, rates.cache_write_long),
        _usd(billed_output * output_share, rates.output),
    )


def price(
    tokens: TokenCounts,
    model: str,
    snapshot: PriceSnapshot,
    *,
    request_input_tokens: Sequence[int] | None = None,
) -> CostBreakdown:
    """List-price dollars for ``tokens`` of ``model`` under ``snapshot``.

    ``request_input_tokens`` holds the input size of each model request
    (fresh + cache read + cache write) when the transcript gives it. See the
    module docstring for the rules. The breakdown never prints ``$0`` for an
    unknown price: ``priced`` is false and the amounts are ``None``.
    """
    entry = snapshot.find(model)
    if entry is None:
        return CostBreakdown(
            snapshot=snapshot.id,
            model=model,
            priced=False,
            assumptions=[f"snapshot {snapshot.id} has no price for {model}"],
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
    split = tokens.cache_write_short is not None or tokens.cache_write_long is not None
    if split:
        short_count, long_count = tokens.cache_write_short or 0, tokens.cache_write_long or 0
    else:
        short_count, long_count = tokens.cache_write, 0
        if tokens.cache_write:
            lifetime = entry.cache_lifetimes[0] if entry.cache_lifetimes else "short"
            assumptions.append(
                f"{_fmt_tokens(tokens.cache_write)} cache-write tokens have no lifetime split; "
                f"priced at the {lifetime} rate"
            )

    tier = entry.long_context
    per_request = tier is None
    long_requests: int | None = None
    input_share_long = 0.0
    output_share_long = 0.0
    if tier is not None:
        sizes = [int(n) for n in request_input_tokens or [] if n is not None]
        if sizes:
            per_request = True
            above = [n for n in sizes if n > tier.threshold_tokens]
            long_requests = len(above)
            total_in = sum(sizes)
            input_share_long = sum(above) / total_in if total_in else 0.0
            output_share_long = len(above) / len(sizes)
            if above:
                assumptions.append(
                    f"{len(above)} of {len(sizes)} requests were above "
                    f"{_fmt_tokens(tier.threshold_tokens)} input tokens and priced at the "
                    "long-context tier; input split by their input share, output by their "
                    "share of requests"
                )
        elif tokens.total:
            assumptions.append(
                "no per-request input sizes: priced at the short-context tier; requests above "
                f"{_fmt_tokens(tier.threshold_tokens)} input tokens cost more"
            )

    short_rates = _Rates(entry, long=False)
    parts = list(
        _cost_parts(
            tokens,
            short_rates,
            1.0 - input_share_long,
            1.0 - output_share_long,
            short_count,
            long_count,
        )
    )
    if input_share_long or output_share_long:
        long_rates = _Rates(entry, long=True)
        extra = _cost_parts(
            tokens, long_rates, input_share_long, output_share_long, short_count, long_count
        )
        parts = [a + b for a, b in zip(parts, extra, strict=True)]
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


def _read_rows_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise InvalidInput(
            f"{path.name} is not UTF-8 text",
            fix="save the pasted rows as UTF-8 JSON or TOML",
        ) from None
    try:
        if path.suffix.lower() == ".toml":
            data: Any = tomllib.loads(text)
        else:
            data = json.loads(text)
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        raise InvalidInput(
            f"{path.name} is not valid {'TOML' if path.suffix.lower() == '.toml' else 'JSON'}: {exc}",
            fix="paste the rows as a prices/1 object with a models list",
        ) from None
    if isinstance(data, list):
        data = {"models": data}
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise InvalidInput(
            f"{path.name} holds no models list",
            fix='write {"models": [{"id": ..., "name": ..., "provider": ..., "input": ..., '
            '"source_url": ..., "read_on": "YYYY-MM-DD"}]}',
        )
    return data


def merge_rows(base: PriceSnapshot | None, rows: dict[str, Any], snapshot_id: str) -> PriceSnapshot:
    """A new snapshot: ``base`` with the pasted rows replacing rows of the same id and the rest added.

    Each pasted row is a full ``ModelPrice``. ``rows`` may also carry
    ``notes``. Raises ``InvalidInput`` listing every row problem.
    """
    problems: list[str] = []
    pasted: list[ModelPrice] = []
    for index, row in enumerate(rows.get("models") or []):
        try:
            pasted.append(ModelPrice.model_validate(row))
        except ValidationError as exc:
            name = row.get("id", f"row {index}") if isinstance(row, dict) else f"row {index}"
            for err in exc.errors():
                where = ".".join(str(p) for p in err["loc"]) or "(row)"
                problems.append(f"{name}: {where}: {err['msg']}")
    ids = [m.id for m in pasted]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"{dup}: appears more than once")
    if problems:
        raise InvalidInput(
            f"the pasted rows have {len(problems)} problem(s): " + "; ".join(problems[:8]),
            fix="every row needs id, name, provider, source_url and read_on (YYYY-MM-DD); "
            "rates are dollars per million tokens",
            details={"problems": problems},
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
        raise InvalidInput(f"the merged snapshot is not valid prices/1: {exc}") from None


def write_snapshot(snapshot: PriceSnapshot, folder: Path) -> Path:
    """Write ``<folder>/<id>.json``. Refuses to replace a different snapshot of the same date."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{snapshot.id}.json"
    text = json.dumps(snapshot.to_json_dict(), indent=2, ensure_ascii=False) + "\n"
    if target.exists():
        existing = _read_snapshot_file(target)
        if existing == snapshot:
            return target
        raise Refused(
            f"snapshot {snapshot.id} already exists and differs; run records may pin it",
            code="exists",
            fix="write the change on another day with --date, or keep the snapshot as it is",
            details={"snapshot": snapshot.id},
        )
    scratch = target.with_name(target.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, target)
    return target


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
        sys.stdout.write(json.dumps(snapshot.to_json_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(format_snapshot(snapshot))
    return 0


@command(
    "prices update",
    summary="Validate pasted price rows and write them as a new snapshot dated today. Fetches nothing.",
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
        help="Folder to write into, inside the output root. Default: cutscene's prices folder.",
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
            f"--date {snapshot_id!r} is not a calendar date in YYYY-MM-DD form",
            fix="--date 2026-11-24",
        )
    source = ctx.config.resolve_read(ns.source, kind="file")
    rows = _read_rows_file(source)
    folder = ctx.config.resolve_write(ns.dir) if ns.dir else data_dir("prices")
    base: PriceSnapshot | None = None
    for candidate in (folder, data_dir("prices")):
        earlier = [i for i in _snapshot_ids(candidate) if i < snapshot_id]
        if earlier:
            base = _load_from(candidate, earlier[-1])
            break
    merged = merge_rows(base, rows, snapshot_id)
    path = write_snapshot(merged, folder)
    changed = [m.id for m in merged.models if base is None or base.find(m.id) != m]
    sys.stdout.write(
        f"wrote {ctx.config.display_path(path)}: {len(merged.models)} models, "
        f"{len(changed)} new or changed" + (f" ({', '.join(changed)})" if changed else "") + "\n"
    )
    return 0

"""Put usage and dollars into run records, and sum them per cell of a results table.

Module M9 (docs/internals/contracts.md section 6). :func:`apply_usage` copies what a parsed
transcript says into a ``results/1`` record. :func:`cost_rows` sums records
into one row per cell (by family, task, model, variant and profile unless the
caller groups otherwise), with the two headline numbers per finished edit:
total tokens and list-price dollars.

Definitions, used by every report:

- Dollars per passing edit: list-price spend on every attempt in the cell
  that was not an outage, failed attempts included, divided by the passing
  edits. With no passing edit it prints ``n/a (0 of k)``, where ``k`` is the
  number of attempts that were not outages.
- Tokens and minutes per passing edit are defined the same way.
- Outage spend (usage caps, rate limits, lost logins) is its own number, so
  it neither disappears nor counts against a model.
- An attempt without a list price makes the cell's dollars ``None``, printed
  ``n/a (unpriced)``, never ``$0``.
- Plan share is the mean over the attempts that have it. :func:`apply_usage`
  fills it only for a run whose ``extra["ran_alone"]`` is true, because runs
  that overlap on one CLI share the plan's rate-limit window.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import Field

from cutscene.cost.prices import price
from cutscene.schemas.base import Model, unit
from cutscene.schemas.cost import CostBreakdown, PriceSnapshot, TokenCounts, Usage
from cutscene.schemas.results import RunRecord

__all__ = ["CostRow", "apply_usage", "cost_rows", "price_usage"]

DEFAULT_GROUPING: tuple[str, ...] = ("family", "task", "model", "variant", "profile")


def _priced_models(usage: Usage) -> dict[str, TokenCounts]:
    counts: dict[str, TokenCounts] = {}
    for name, value in (usage.by_model or {}).items():
        if not isinstance(value, dict):
            continue
        try:
            counts[str(name)] = TokenCounts.model_validate(value)
        except ValueError:
            return {}
    return counts


def price_usage(usage: Usage, model: str, snapshot: PriceSnapshot) -> CostBreakdown:
    """List-price dollars for one run, pricing each model the transcript shows at its own rates.

    A Claude Code run can use more than one model (a smaller model for side
    tasks, or fast mode, which is billed at other rates and shows up as
    ``<model> (fast)``). ``usage.tokens`` is priced as ``model``, with the
    per-request counts the transcript gave, only when ``usage.by_model`` is
    empty or every name in it resolves to the same snapshot row as
    ``model``. Otherwise each name is priced on its own under its own row and
    the sum is returned, so a run made only of fast requests is priced at the
    fast rates, never the standard ones. A name the snapshot does not know
    (``claude-opus-5-5 (fast)`` in a snapshot without fast rows) makes the
    whole run unpriced.
    """
    per_model = _priced_models(usage)
    main = snapshot.find(model)
    distinct: set[str] = set()
    for name in per_model:
        entry = snapshot.find(name)
        distinct.add(entry.id if entry is not None else f"unknown:{name}")
    if not per_model or (main is not None and distinct == {main.id}):
        return price(
            usage.tokens,
            model,
            snapshot,
            request_input_tokens=usage.request_input_tokens,
            request_tokens=usage.request_tokens,
        )
    parts = [(name, price(counts, name, snapshot)) for name, counts in sorted(per_model.items())]
    assumptions = [f"{name}: {a}" for name, b in parts for a in b.assumptions]
    if not all(b.priced for _, b in parts):
        return CostBreakdown(
            snapshot=snapshot.id, model=model, priced=False, assumptions=assumptions
        )

    def total(field: str) -> float:
        return round(sum(float(getattr(b, field) or 0.0) for _, b in parts), 6)

    return CostBreakdown(
        snapshot=snapshot.id,
        model=model,
        priced=True,
        input_usd=total("input_usd"),
        cache_read_usd=total("cache_read_usd"),
        cache_write_usd=total("cache_write_usd"),
        output_usd=total("output_usd"),
        total_usd=total("total_usd"),
        per_request=all(b.per_request for _, b in parts),
        assumptions=[f"priced per model: {', '.join(n for n, _ in parts)}", *assumptions],
    )


def _counts_unknown(usage: Usage) -> bool:
    return usage.partial and usage.tokens.total == 0


def apply_usage(record: RunRecord, usage: Usage, snapshot: PriceSnapshot) -> RunRecord:
    """A copy of ``record`` with the usage, the dollars and any outage filled in.

    Copies tokens, turns, tool calls, permission denials, ``cli_usd``,
    ``list_usd``, ``price_snapshot`` and ``priced_per_request``. An outage
    turns the record into ``aborted_outage`` with ``scored`` false and the
    outage's kind and text. ``plan_share_pct`` is set only when
    ``record.extra["ran_alone"]`` is true. When the transcript reported no
    counts at all (a run killed before the CLI printed usage), ``list_usd``
    stays ``None``. Price assumptions go to ``extra["cost_assumptions"]``.
    """
    breakdown = price_usage(usage, record.model, snapshot)
    unknown = _counts_unknown(usage)
    data: dict[str, Any] = record.model_dump(by_alias=True)
    data["tokens"] = usage.tokens.model_dump()
    data["turns"] = usage.turns
    data["tool_calls"] = usage.tool_calls
    data["permission_denials"] = usage.permission_denials
    data["cli_usd"] = usage.cli_cost_usd
    data["price_snapshot"] = snapshot.id
    if breakdown.priced and not unknown:
        data["list_usd"] = breakdown.total_usd
        data["priced_per_request"] = breakdown.per_request
    else:
        data["list_usd"] = None
        data["priced_per_request"] = None
    if usage.cli_version and not record.cli_version:
        data["cli_version"] = usage.cli_version
    extra = dict(record.extra)
    notes = list(breakdown.assumptions)
    if unknown:
        notes.append("the transcript reported no token counts; dollars are unknown")
    if notes:
        extra["cost_assumptions"] = notes
    else:
        extra.pop("cost_assumptions", None)
    data["extra"] = extra
    data["plan_share_pct"] = (
        usage.plan_used_percent_delta if record.extra.get("ran_alone") is True else None
    )
    if usage.outage is not None:
        data["outcome"] = "aborted_outage"
        data["capped_by"] = "none"
        data["scored"] = False
        data["outage_kind"] = usage.outage.kind
        data["error"] = usage.outage.detail
    elif usage.error and record.error is None and data["outcome"] != "finished":
        data["error"] = usage.error
    return RunRecord.model_validate(data)


class CostRow(Model):
    """Tokens, dollars and minutes for one cell of a results table."""

    key: dict[str, str] = Field(description="The grouping fields and their values.")
    attempts: int = Field(ge=0, description="Every attempt in the cell, outages included.")
    scored: int = Field(ge=0, description="Attempts that count toward the score.")
    passed: int = Field(ge=0, description="Finished, scored attempts that passed every hard check.")
    outages: int = Field(
        ge=0, description="Attempts stopped by a usage cap, rate limit, lost login or outage."
    )
    tokens: TokenCounts = Field(
        description="Tokens summed over the attempts that were not outages."
    )
    tokens_per_passing_edit: float | None = Field(
        default=None,
        description="Total tokens of the non-outage attempts over passing edits. None with no passing edit.",
        json_schema_extra=unit("tokens"),
    )
    list_usd: float | None = Field(
        default=None,
        description="List-price dollars of the non-outage attempts. None when any of them is unpriced.",
        json_schema_extra=unit("USD"),
    )
    usd_per_passing_edit: float | None = Field(
        default=None,
        description="list_usd over passing edits. None with no passing edit or no price.",
        json_schema_extra=unit("USD"),
    )
    outage_usd: float | None = Field(
        default=None,
        description="List-price dollars spent on outage attempts. None when one of them is unpriced.",
        json_schema_extra=unit("USD"),
    )
    minutes_per_passing_edit: float | None = Field(
        default=None,
        description="Wall minutes of the non-outage attempts over passing edits.",
        json_schema_extra=unit("minutes"),
    )
    plan_share_pct: float | None = Field(
        default=None,
        description="Mean plan share over the attempts that have it.",
        json_schema_extra=unit("percentage points"),
    )

    def usd_text(self) -> str:
        """Dollars per passing edit as a report prints them: ``$12.61``, ``n/a (0 of 3)`` or ``n/a (unpriced)``."""
        if self.passed == 0:
            return f"n/a (0 of {self.attempts - self.outages})"
        if self.usd_per_passing_edit is None:
            return "n/a (unpriced)"
        return f"${self.usd_per_passing_edit:,.2f}"


def _key_value(record: RunRecord, field: str) -> str:
    value = getattr(record, field, None)
    if value is None:
        value = record.extra.get(field) if isinstance(record.extra, dict) else None
    return "none" if value is None else str(value)


def _sum_usd(records: Sequence[RunRecord]) -> float | None:
    if any(r.list_usd is None for r in records):
        return None
    return round(sum(float(r.list_usd or 0.0) for r in records), 6)


def cost_rows(
    records: Iterable[RunRecord],
    *,
    by: Sequence[str] = DEFAULT_GROUPING,
) -> list[CostRow]:
    """One row per cell, sorted by key. ``by`` names ``RunRecord`` fields (or keys of ``extra``)."""
    cells: dict[tuple[str, ...], list[RunRecord]] = {}
    for record in records:
        cells.setdefault(tuple(_key_value(record, f) for f in by), []).append(record)
    rows: list[CostRow] = []
    for key in sorted(cells):
        cell = cells[key]
        outage = [r for r in cell if r.outcome == "aborted_outage"]
        spent = [r for r in cell if r.outcome != "aborted_outage"]
        passed = sum(1 for r in cell if r.passed)
        tokens = TokenCounts.sum(r.tokens for r in spent)
        list_usd = _sum_usd(spent)
        minutes = sum(r.wall_minutes for r in spent)
        shares = [r.plan_share_pct for r in cell if r.plan_share_pct is not None]
        rows.append(
            CostRow(
                key=dict(zip(by, key, strict=True)),
                attempts=len(cell),
                scored=sum(1 for r in cell if r.scored),
                passed=passed,
                outages=len(outage),
                tokens=tokens,
                tokens_per_passing_edit=round(tokens.total / passed, 1) if passed else None,
                list_usd=list_usd,
                usd_per_passing_edit=round(list_usd / passed, 6)
                if passed and list_usd is not None
                else None,
                outage_usd=_sum_usd(outage),
                minutes_per_passing_edit=round(minutes / passed, 3) if passed else None,
                plan_share_pct=round(statistics.fmean(shares), 3) if shares else None,
            )
        )
    return rows

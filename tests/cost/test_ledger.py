"""Tests for cutscene.cost.ledger: run records and dollars per passing edit (M9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cutscene.cost.ledger import apply_usage, cost_rows, price_usage
from cutscene.cost.prices import load_snapshot
from cutscene.cost.usage import parse_claude_code, parse_codex
from cutscene.schemas.cost import TokenCounts, Usage
from cutscene.schemas.results import RunRecord

FIXTURES = Path(__file__).parent / "fixtures"


def record(run_id: str = "r1", **over: Any) -> RunRecord:
    data: dict[str, Any] = {
        "run_id": run_id,
        "suite": "test",
        "task": "talking_head",
        "task_version": 1,
        "family": "talking_head",
        "model": "claude-opus-5-5",
        "harness": "claude-code",
        "variant": "guided",
        "rep": 1,
        "started_utc": "2026-11-20T10:00:00Z",
        "ended_utc": "2026-11-20T10:30:00Z",
        "wall_minutes": 30.0,
        "outcome": "finished",
    }
    data.update(over)
    return RunRecord.model_validate(data)


def test_apply_usage_copies_tokens_and_dollars() -> None:
    snap = load_snapshot("2026-11-23")
    usage = parse_claude_code(FIXTURES / "claude_stream.jsonl")
    out = apply_usage(record(), usage, snap)
    assert out.tokens == usage.tokens
    assert out.turns == 3
    assert out.tool_calls == 2
    assert out.cli_usd == pytest.approx(0.0123)
    assert out.price_snapshot == "2026-11-23"
    assert out.priced_per_request is True
    expected = (6 * 4.0 + 3500 * 0.2 + 250 * 5.0 + 50 * 8.0 + 120 * 20.0) / 1e6
    assert out.list_usd == pytest.approx(expected)
    assert out.plan_share_pct is None
    assert out.outcome == "finished"
    assert out.cli_version == "2.1.0"


def test_plan_share_only_for_a_run_that_ran_alone() -> None:
    snap = load_snapshot()
    usage = parse_codex(FIXTURES / "codex_rollout.jsonl")
    shared = apply_usage(record(model="gpt-6.1-sol", harness="codex"), usage, snap)
    assert shared.plan_share_pct is None
    alone = apply_usage(
        record(model="gpt-6.1-sol", harness="codex", extra={"ran_alone": True}), usage, snap
    )
    assert alone.plan_share_pct == pytest.approx(2.5)
    # Per-request pricing: one request was above the long-context threshold.
    assert alone.priced_per_request is True
    assert alone.list_usd is not None


def test_outage_makes_an_unscored_aborted_attempt() -> None:
    snap = load_snapshot()
    usage = parse_claude_code(FIXTURES / "claude_limit.jsonl")
    out = apply_usage(record(), usage, snap)
    assert out.outcome == "aborted_outage"
    assert out.scored is False
    assert out.capped_by == "none"
    assert out.outage_kind == "usage_limit"
    assert out.passed is False
    assert out.list_usd is not None


def test_unknown_counts_are_not_zero_dollars() -> None:
    snap = load_snapshot()
    usage = parse_codex(FIXTURES / "codex_killed.jsonl", model="gpt-6-astra")
    out = apply_usage(record(model="gpt-6-astra", harness="codex", outcome="crashed"), usage, snap)
    assert out.list_usd is None
    assert "cost_assumptions" in out.extra


def test_unpriced_model_gives_no_dollars() -> None:
    snap = load_snapshot()
    usage = Usage(harness="codex", tokens=TokenCounts(input=10, output=10), completed=True)
    out = apply_usage(record(model="unknown-model", harness="codex"), usage, snap)
    assert out.list_usd is None
    rows = cost_rows([out.model_copy(update={"hard_ok": True})])
    assert rows[0].usd_text() == "n/a (unpriced)"


def test_price_usage_prices_each_model() -> None:
    snap = load_snapshot()
    opus = TokenCounts(input=1_000_000)
    sonnet = TokenCounts(output=1_000_000)
    usage = Usage(
        harness="claude-code",
        tokens=opus.plus(sonnet),
        by_model={
            "claude-opus-5-5": opus.to_json_dict(),
            "claude-sonnet-5-5": sonnet.to_json_dict(),
        },
    )
    cost = price_usage(usage, "claude-opus-5-5", snap)
    assert cost.priced is True
    assert cost.total_usd == pytest.approx(4.0 + 10.0)
    fast = Usage(
        harness="claude-code",
        tokens=opus.plus(sonnet),
        by_model={
            "claude-opus-5-5": opus.to_json_dict(),
            "claude-opus-5-5 (fast)": sonnet.to_json_dict(),
        },
    )
    # A snapshot without fast rows leaves the run unpriced; one with them prices fast output at $40.
    assert price_usage(fast, "claude-opus-5-5", load_snapshot("2026-11-23")).priced is False
    mixed = price_usage(fast, "claude-opus-5-5", load_snapshot("2026-11-24"))
    assert mixed.priced is True
    assert mixed.total_usd == pytest.approx(4.0 + 40.0)


def _fast_transcript(folder: Path) -> Path:
    """The review's reproduction: one fast-mode request of 1,000 input and 1,000 output tokens."""
    path = folder / "fast.jsonl"
    events = [
        {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
        {
            "type": "assistant",
            "message": {
                "id": "m1",
                "model": "claude-opus-5-5",
                "content": [],
                "usage": {"input_tokens": 1000, "output_tokens": 1000, "speed": "fast"},
            },
        },
        {"type": "result", "num_turns": 1, "result": "done"},
    ]
    path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    return path


def test_a_run_made_only_of_fast_requests_is_never_priced_at_the_standard_rate(
    tmp_path: Path,
) -> None:
    usage = parse_claude_code(_fast_transcript(tmp_path))
    assert list(usage.by_model) == ["claude-opus-5-5 (fast)"]
    # Before the fix this priced at the standard $4 / $20: $0.024, priced true.
    old = price_usage(usage, usage.model or "", load_snapshot("2026-11-23"))
    assert old.priced is False and old.total_usd is None
    assert any("no price for claude-opus-5-5 (fast)" in a for a in old.assumptions)
    record_out = apply_usage(record(), usage, load_snapshot("2026-11-23"))
    assert record_out.list_usd is None
    # The 2026-11-24 snapshot carries the fast rows: $8 / $40, twice the standard rate.
    new = price_usage(usage, usage.model or "", load_snapshot("2026-11-24"))
    assert new.priced is True
    assert new.total_usd == pytest.approx((1000 * 8.0 + 1000 * 40.0) / 1e6)


def test_dollars_per_passing_edit_counts_failed_attempts() -> None:
    attempts = [
        record("a1", rep=1, list_usd=2.0, hard_ok=True, tokens={"input": 100}),
        record("a2", rep=2, list_usd=2.0, hard_ok=False, tokens={"input": 100}),
        record("a3", rep=3, list_usd=2.0, hard_ok=False, tokens={"input": 100}),
    ]
    rows = cost_rows(attempts)
    assert len(rows) == 1
    row = rows[0]
    assert row.key == {
        "family": "talking_head",
        "task": "talking_head",
        "model": "claude-opus-5-5",
        "variant": "guided",
        "profile": "quality_max",
    }
    assert row.attempts == 3 and row.passed == 1 and row.outages == 0
    assert row.list_usd == pytest.approx(6.0)
    assert row.usd_per_passing_edit == pytest.approx(6.0)
    assert row.usd_text() == "$6.00"
    assert row.tokens.total == 300
    assert row.tokens_per_passing_edit == pytest.approx(300.0)
    assert row.minutes_per_passing_edit == pytest.approx(90.0)


def test_zero_passes_prints_n_a_with_the_count() -> None:
    attempts = [record(f"z{i}", rep=i, list_usd=2.0, hard_ok=False) for i in range(1, 4)]
    row = cost_rows(attempts)[0]
    assert row.passed == 0
    assert row.usd_per_passing_edit is None
    assert row.tokens_per_passing_edit is None
    assert row.usd_text() == "n/a (0 of 3)"


def test_outage_spend_is_its_own_number() -> None:
    attempts = [
        record("o1", rep=1, list_usd=2.0, hard_ok=True, plan_share_pct=4.0),
        record(
            "o2",
            rep=2,
            list_usd=0.5,
            outcome="aborted_outage",
            scored=False,
            outage_kind="usage_limit",
            plan_share_pct=1.0,
        ),
    ]
    row = cost_rows(attempts)[0]
    assert row.outages == 1
    assert row.scored == 1
    assert row.list_usd == pytest.approx(2.0)
    assert row.outage_usd == pytest.approx(0.5)
    assert row.usd_text() == "$2.00"
    assert row.plan_share_pct == pytest.approx(2.5)


def test_cost_rows_group_by_the_fields_asked_for() -> None:
    attempts = [
        record("g1", model="claude-opus-5-5", list_usd=1.0, hard_ok=True),
        record("g2", model="gpt-6-astra", harness="codex", list_usd=3.0, hard_ok=True),
        record("g3", model="gpt-6-astra", harness="codex", profile="token_min", list_usd=1.0),
    ]
    rows = cost_rows(attempts, by=("model",))
    assert [r.key["model"] for r in rows] == ["claude-opus-5-5", "gpt-6-astra"]
    assert rows[1].attempts == 2
    by_profile = cost_rows(attempts)
    assert len(by_profile) == 3

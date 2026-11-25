"""Tests for the token budget and the dollar reserve (module B1: bench/runner.py, TOKEN_EFFICIENCY.md section 2.12)."""

from __future__ import annotations

from typing import Any

import pytest
from _b1_fixtures import HAS_FFMPEG, BenchEnv, make_env, profiles_module

from cutscene.bench.runner import RunSpec, effective_outcome, record_field, run_budget, run_one
from cutscene.errors import Refused
from cutscene.schemas.cost import Estimate, Range
from cutscene.schemas.results import RunRecord
from cutscene.schemas.task import Limits

__all__ = ["profiles_module"]


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> BenchEnv:
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    return make_env(tmp_path_factory.mktemp("bench_budget"))


def _estimate(high: float) -> Estimate:
    return Estimate(
        basis="reference_range",
        label="range from 3 reference jobs (min, max), not a forecast",
        runs=3,
        total_tokens=Range(low=high / 4, high=high),
        minutes=Range(low=1.0, high=4.0),
        price_snapshot="2026-11-23",
    )


def _spec(**kw: Any) -> RunSpec:
    base: dict[str, Any] = {
        "suite": "b",
        "task": "talking_head",
        "model": "mock",
        "harness": "mock",
        "variant": "tooled",
        "rep": 1,
        "footage": "synthetic",
    }
    base.update(kw)
    return RunSpec(**base)


def test_profile_rules_for_the_budget(profiles_module: Any) -> None:
    est = _estimate(3_000_000)
    assert run_budget(_spec(profile="token_min"), est) == 6_000_000
    assert run_budget(_spec(profile="quality_max"), est) is None
    assert run_budget(_spec(profile="quality_max", token_budget=500_000), est) == 500_000
    assert run_budget(_spec(profile="token_max", token_budget=9_000_000), est) == 9_000_000
    with pytest.raises(Refused) as caught:
        run_budget(_spec(profile="token_max"), est)
    assert caught.value.code == "budget_required"
    assert "3,000,000" in (caught.value.fix or "")


def _mock_run(env: BenchEnv, monkeypatch: pytest.MonkeyPatch, budget: int, suite: str) -> RunRecord:
    monkeypatch.setenv("CUTSCENE_MOCK_EVENTS", "12")
    monkeypatch.setenv("CUTSCENE_MOCK_TOKENS", "1000")
    monkeypatch.setenv("CUTSCENE_MOCK_DELAY_S", "0.5")
    spec = _spec(
        suite=suite, token_budget=budget, limits=Limits(minutes=5), footage=str(env.synthetic)
    )
    return run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )


def test_a_mock_run_stops_within_one_usage_event(
    env: BenchEnv, profiles_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _mock_run(env, monkeypatch, 2500, "stop")
    assert effective_outcome(record) == "token_limit"
    capped = record.capped_by if record.capped_by != "none" else record.extra.get("capped_by")
    assert capped == "tokens"
    assert 2500 < record.tokens.total <= 2500 + 1000
    assert record_field(record, "budget_tokens") == 2500
    assert record.passed is False and record.hard_ok is None
    assert "token budget" in (record.error or "")
    assert record.wall_minutes < 0.3


def test_the_record_names_token_limit_as_its_outcome(
    env: BenchEnv, profiles_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _mock_run(env, monkeypatch, 2500, "stop_field")
    assert str(record.outcome) == "token_limit"
    assert str(record.capped_by) == "tokens"
    assert getattr(record.limits, "tokens", None) == 2500


def _decline(asked: list[str]) -> Any:
    def ask(question: str) -> bool:
        asked.append(question)
        return False

    return ask


def test_an_over_budget_estimate_is_refused_without_a_terminal(
    env: BenchEnv, profiles_module: Any
) -> None:
    spec = _spec(suite="over", token_budget=10, footage=str(env.synthetic))
    with pytest.raises(Refused) as caught:
        run_one(
            spec,
            config=env.config,
            work_root=env.work,
            ledger=env.ledger,
            sets_root=env.sets,
            say=lambda _: None,
        )
    assert caught.value.code == "over_budget"
    assert "--yes" in (caught.value.fix or "")
    assert not (env.work / "runs" / spec.run_id()).exists()
    asked: list[str] = []
    with pytest.raises(Refused):
        run_one(
            spec,
            config=env.config,
            work_root=env.work,
            ledger=env.ledger,
            sets_root=env.sets,
            say=lambda _: None,
            ask=_decline(asked),
        )
    assert asked and "over the budget" in asked[0]


def test_the_dollar_reserve_is_checked_before_the_start(
    env: BenchEnv, profiles_module: Any
) -> None:
    spec = _spec(suite="cap", model="claude-opus-5-5", footage=str(env.synthetic))
    with pytest.raises(Refused) as caught:
        run_one(
            spec,
            config=env.config,
            work_root=env.work,
            ledger=env.ledger,
            sets_root=env.sets,
            cap_usd=0.01,
            say=lambda _: None,
        )
    assert caught.value.code == "over_cap"
    assert not (env.work / "runs" / spec.run_id()).exists()


def test_max_without_a_budget_is_refused_before_the_start(
    env: BenchEnv, profiles_module: Any
) -> None:
    spec = _spec(suite="max", profile="token_max", footage=str(env.synthetic))
    with pytest.raises(Refused) as caught:
        run_one(
            spec,
            config=env.config,
            work_root=env.work,
            ledger=env.ledger,
            sets_root=env.sets,
            say=lambda _: None,
        )
    assert caught.value.code == "budget_required"

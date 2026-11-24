"""Tests for cutscene.cost.estimate: the reference range, the fitted estimate and the estimate_cost tool (M9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cutscene.core.edl import load_edl
from cutscene.cost.estimate import (
    REFERENCE_JOBS,
    REFERENCE_LABEL,
    calibration,
    estimate,
    features_for,
    record_features,
    relevant_history,
)
from cutscene.cost.prices import load_snapshot
from cutscene.schemas.cost import EstimateFeatures
from cutscene.schemas.results import RunRecord
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

REPO = Path(__file__).resolve().parents[2]


def run(
    i: int, model: str = "claude-opus-5-5", *, total: int, minutes: float, **over: Any
) -> RunRecord:
    data: dict[str, Any] = {
        "run_id": f"run-{model}-{i:03d}",
        "suite": "test",
        "task": "talking_head",
        "task_version": 1,
        "family": "talking_head",
        "model": model,
        "harness": "claude-code" if model.startswith("claude") else "codex",
        "variant": "guided",
        "rep": i,
        "started_utc": "2026-11-20T10:00:00Z",
        "ended_utc": "2026-11-20T11:00:00Z",
        "wall_minutes": minutes,
        "outcome": "finished",
        "hard_ok": True,
        "tokens": {
            "input": total // 1000,
            "cache_read": total - total // 1000 - total // 100 - total // 200,
            "cache_write": total // 200,
            "cache_write_short": total // 200,
            "cache_write_long": 0,
            "output": total // 100,
        },
        "extra": {
            "features": {
                "output_seconds": 20.0 + i,
                "clip_count": 3 + i % 4,
                "footage_minutes": 2.0 + i % 3,
            }
        },
    }
    data.update(over)
    return RunRecord.model_validate(data)


def history(n: int) -> list[RunRecord]:
    """``n`` deterministic runs of one model, tokens growing with output length."""
    return [
        run(i, total=10_000_000 + 400_000 * i + (i % 5) * 300_000, minutes=20.0 + i)
        for i in range(1, n + 1)
    ]


FEATURES = EstimateFeatures(
    output_seconds=30.0, rendition_count=2, clip_count=4, footage_minutes=3.0
)


def test_no_history_gives_a_reference_range_that_is_not_a_forecast() -> None:
    est = estimate("claude-opus-5-5", features=FEATURES)
    assert est.basis == "reference_range"
    assert est.label == REFERENCE_LABEL
    assert "not a forecast" in est.label
    assert est.runs == 3
    assert est.tokens is None
    assert est.total_tokens.mid is None
    assert est.list_usd is not None and est.list_usd.mid is None
    assert est.p90 is None
    per_second = sorted(j.tokens_per_output_second for j in REFERENCE_JOBS)
    assert est.total_tokens.low == pytest.approx(per_second[0] * 30.0, rel=0.001)
    assert est.total_tokens.high == pytest.approx(per_second[-1] * 30.0, rel=0.001)
    assert est.list_usd.low < est.list_usd.high
    assert 0 < est.minutes.low < est.minutes.high
    # Scaling the timed job to its own length gives back its own price and time.
    own = estimate("claude-opus-5-5", features=EstimateFeatures(output_seconds=29.3))
    assert own.list_usd is not None and own.list_usd.high == pytest.approx(12.61, abs=0.01)
    assert own.minutes.high == pytest.approx(48.2, abs=0.1)


def test_reference_range_without_a_length_scales_per_deliverable() -> None:
    est = estimate("gpt-6-astra", harness="codex", features=EstimateFeatures())
    assert est.basis == "reference_range"
    assert any("per deliverable" in n for n in est.notes)
    assert est.total_tokens.high == pytest.approx(REFERENCE_JOBS[2].tokens.total, rel=0.001)


def test_unknown_model_has_tokens_but_no_dollars() -> None:
    est = estimate("some-model-9", features=FEATURES)
    assert est.list_usd is None
    assert any("no list price" in n for n in est.notes)
    assert est.total_tokens.high > 0


def test_over_cap_uses_the_high_end() -> None:
    est = estimate("claude-opus-5-5", features=FEATURES, cap_usd=1.0)
    assert est.over_cap is True
    est = estimate("claude-opus-5-5", features=FEATURES, cap_usd=10_000.0)
    assert est.over_cap is False


def test_history_gives_a_fitted_median_within_the_observed_range() -> None:
    hist = history(8)
    est = estimate(
        "claude-opus-5-5",
        features=EstimateFeatures(output_seconds=24.0, clip_count=4, footage_minutes=3.0),
        history=hist,
    )
    assert est.basis == "fitted"
    assert est.runs == 8
    assert est.p90 is None
    totals = [r.tokens.total for r in hist]
    assert est.total_tokens.mid is not None
    assert min(totals) <= est.total_tokens.mid <= max(totals)
    assert est.total_tokens.low == pytest.approx(min(totals), abs=1000)
    assert est.total_tokens.high == pytest.approx(max(totals), abs=1000)
    assert est.tokens is not None and est.tokens.cache_read > est.tokens.output
    assert est.list_usd is not None and est.list_usd.mid is not None
    assert est.minutes.mid is not None
    # Another model with no runs still gets the reference range.
    other = estimate("claude-sonnet-5-5", features=FEATURES, history=hist)
    assert other.basis == "reference_range"


def test_a_fitted_median_outside_the_runs_leaves_low_and_high_observed() -> None:
    hist = history(8)
    far = EstimateFeatures(output_seconds=2.0, clip_count=1, footage_minutes=0.1)
    est = estimate("claude-opus-5-5", features=far, history=hist)
    totals = [r.tokens.total for r in hist]
    assert est.total_tokens.low == pytest.approx(min(totals), abs=1000)
    assert est.total_tokens.high == pytest.approx(max(totals), abs=1000)
    assert est.total_tokens.mid is not None and est.total_tokens.mid < min(totals)
    assert any("outside the observed range" in n for n in est.notes)
    assert est.list_usd is not None and est.list_usd.mid is not None
    capped = estimate("claude-opus-5-5", features=far, history=hist, cap_usd=est.list_usd.mid)
    assert capped.over_cap is True


def test_pooled_fit_keeps_one_intercept_per_model() -> None:
    hist = history(6) + [
        run(i, "claude-sonnet-5-5", total=3 * (10_000_000 + 400_000 * i), minutes=30.0)
        for i in range(1, 4)
    ]
    opus = estimate("claude-opus-5-5", features=FEATURES, history=hist)
    sonnet = estimate("claude-sonnet-5-5", features=FEATURES, history=hist)
    assert opus.total_tokens.mid is not None and sonnet.total_tokens.mid is not None
    assert sonnet.total_tokens.mid > 2 * opus.total_tokens.mid
    assert "3 runs of this model" in sonnet.label


def test_p90_needs_twenty_runs() -> None:
    nineteen = estimate("claude-opus-5-5", features=FEATURES, history=history(19))
    assert nineteen.basis == "fitted"
    assert nineteen.p90 is None
    twenty = estimate("claude-opus-5-5", features=FEATURES, history=history(20))
    assert twenty.basis == "fitted_p90"
    assert twenty.p90 is not None
    assert twenty.p90.n == 20
    assert twenty.total_tokens.mid is not None
    assert twenty.p90.total_tokens >= twenty.total_tokens.mid
    assert 0.0 <= twenty.p90.coverage <= 1.0
    assert twenty.p90.list_usd is not None
    assert "split-conformal" in twenty.label


def test_outages_and_other_harnesses_are_not_history() -> None:
    hist = history(3)
    outage = run(
        9, total=99_000_000, minutes=5.0, outcome="aborted_outage", scored=False, hard_ok=None
    )
    assert relevant_history([*hist, outage]) == hist
    assert relevant_history(hist, family="aesthetic") == []
    est = estimate("claude-opus-5-5", harness="codex", features=FEATURES, history=hist)
    assert est.basis == "reference_range"


def test_record_features_from_extra_or_from_the_record() -> None:
    r = run(1, total=1_000_000, minutes=10.0)
    assert record_features(r).clip_count == 4
    data = r.model_dump(by_alias=True)
    data.update(
        extra={},
        variant="mcp",
        outputs=[
            {"name": "a_9x16.mp4", "sha256": "0" * 64, "rendition": "9x16", "duration_s": 29.0},
            {"name": "a_4x5.mp4", "sha256": "1" * 64, "rendition": "4x5", "duration_s": 29.0},
        ],
    )
    bare = RunRecord.model_validate(data)
    f = record_features(bare)
    assert f.output_seconds == 29.0 and f.rendition_count == 2 and f.mcp is True


def test_calibration_reports_error_and_coverage() -> None:
    rows = [
        run(
            1,
            total=10_000_000,
            minutes=10.0,
            list_usd=5.0,
            estimate={
                "basis": "fitted",
                "runs": 9,
                "total_tokens_low": 8e6,
                "total_tokens_mid": 9e6,
                "total_tokens_high": 12e6,
                "list_usd_mid": 4.0,
                "list_usd_p90": 6.0,
            },
        ),
        run(
            2,
            total=20_000_000,
            minutes=10.0,
            list_usd=8.0,
            estimate={
                "basis": "fitted",
                "runs": 9,
                "total_tokens_low": 8e6,
                "total_tokens_mid": 10e6,
                "total_tokens_high": 12e6,
                "list_usd_mid": 4.0,
                "list_usd_p90": 6.0,
            },
        ),
        run(3, total=10_000_000, minutes=10.0),
    ]
    cal = calibration(rows)
    assert cal.n == 2
    assert cal.mdape == pytest.approx((0.1 + 0.5) / 2)
    assert cal.in_range == pytest.approx(0.5)
    assert cal.p90_coverage == pytest.approx(0.5)
    assert cal.p90_n == 2


# ---------------------------------------------------------------- the tool


def _talking_head() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (REPO / "examples" / "edl" / "talking_head.json").read_text(encoding="utf-8")
    )
    return data


@pytest.mark.needs_ffmpeg
def test_features_for_an_edit_list(tool_ctx: ToolContext) -> None:
    edl = load_edl(_talking_head(), tool_ctx.config)
    f = features_for(edl=edl, config=tool_ctx.config)
    assert f.rendition_count == 2
    assert f.clip_count == len(edl.sources)
    assert f.output_seconds > 0
    assert f.footage_minutes > 0
    assert f.variant == "guided" and f.mcp is False
    assert features_for(edl=edl, config=tool_ctx.config, variant="mcp").mcp is True


@pytest.mark.needs_ffmpeg
def test_estimate_cost_tool_result_is_compact(tool_ctx: ToolContext) -> None:
    env = call_tool("estimate_cost", {"model": "claude-opus-5-5", "edl": _talking_head()}, tool_ctx)
    assert env.status == "ok", env.error
    assert env.result is not None
    assert env.result["basis"] == "reference_range"
    assert "not a forecast" in env.result["label"]
    assert json_tokens(env.to_compact_dict()) <= 250
    codex = call_tool(
        "estimate_cost",
        {"model": "gpt-6-astra", "harness": "codex", "edl": _talking_head(), "variant": "mcp"},
        tool_ctx,
    )
    assert codex.status == "ok", codex.error
    assert json_tokens(codex.to_compact_dict()) <= 250


@pytest.mark.needs_ffmpeg
@pytest.mark.parametrize("model", ["\u5b57" * 400, "x" * 3000, "\U00013000" * 300])
def test_an_unpriced_model_id_is_quoted_within_the_budget(
    tool_ctx: ToolContext, model: str
) -> None:
    """A long model id is cut by tokens in the note that quotes it, so the result stays at 250."""
    env = call_tool("estimate_cost", {"model": model, "edl": _talking_head()}, tool_ctx)
    assert env.status == "ok", env.error
    assert env.result is not None
    note = next(n for n in env.result["notes"] if n.startswith("no list price"))
    assert "..." in note
    assert json_tokens(env.to_compact_dict()) <= 250
    bad = call_tool(
        "estimate_cost", {"model": "m", "harness": model, "edl": _talking_head()}, tool_ctx
    )
    assert bad.status == "error"
    assert json_tokens(bad.to_compact_dict()) <= 500


@pytest.mark.needs_ffmpeg
def test_estimate_cost_tool_with_ledger_history_is_compact_and_repeatable(
    tool_ctx: ToolContext,
) -> None:
    pytest.importorskip("cutscene.bench.results")
    assert tool_ctx.config.output_root is not None
    ledger = tool_ctx.config.output_root / "runs" / "suite" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    records = history(25) + [
        run(i, "claude-sonnet-5-5", total=30_000_000 + i, minutes=30.0) for i in range(1, 4)
    ]
    ledger.write_text(
        "".join(json.dumps(r.to_json_dict()) + "\n" for r in records), encoding="utf-8"
    )
    payload = {"model": "claude-opus-5-5", "edl": _talking_head()}
    first = call_tool("estimate_cost", payload, tool_ctx)
    second = call_tool("estimate_cost", payload, tool_ctx)
    assert first.status == "ok", first.error
    assert first.result is not None and first.result["basis"] == "fitted_p90"
    assert first.result == second.result
    assert json_tokens(first.to_compact_dict()) <= 250


def test_estimate_cost_tool_errors(tool_ctx: ToolContext) -> None:
    none = call_tool("estimate_cost", {"model": "claude-opus-5-5"}, tool_ctx)
    assert none.status == "error"
    assert none.error is not None and none.error.code == "invalid_input"
    assert none.error.fix
    task = call_tool(
        "estimate_cost", {"model": "claude-opus-5-5", "task": "no_such_task"}, tool_ctx
    )
    assert task.status == "error"
    assert task.error is not None and task.error.code == "not_found"
    harness = call_tool(
        "estimate_cost", {"model": "m", "harness": "other", "edl": _talking_head()}, tool_ctx
    )
    assert harness.error is not None and harness.error.code == "invalid_input"
    variant = call_tool(
        "estimate_cost", {"model": "m", "edl": _talking_head(), "variant": "fast"}, tool_ctx
    )
    assert variant.error is not None and variant.error.code == "invalid_input"
    blank = call_tool("estimate_cost", {"model": " ", "edl": _talking_head()}, tool_ctx)
    assert blank.error is not None and blank.error.code == "invalid_input"


def test_estimate_cost_refuses_an_edit_list_outside_the_roots(
    tool_ctx: ToolContext, tmp_path: Path
) -> None:
    outside = tmp_path.parent / "elsewhere.json"
    env = call_tool("estimate_cost", {"model": "claude-opus-5-5", "edl": str(outside)}, tool_ctx)
    assert env.status == "refused"


def test_snapshot_is_pinned_in_every_estimate() -> None:
    assert estimate("claude-opus-5-5", features=FEATURES).price_snapshot == load_snapshot().id


def test_history_never_reads_a_ledger_outside_the_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ledger link planted under <out>/runs, or a CUTSCENE_LEDGER path outside the roots, is skipped."""
    pytest.importorskip("cutscene.bench.results")
    from cutscene.config import explicit_config
    from cutscene.cost.estimate import _history

    footage = tmp_path / "footage"
    outside = tmp_path / "outside"
    footage.mkdir()
    outside.mkdir()
    secret = outside / "ledger.jsonl"
    secret.write_text(
        "".join(json.dumps(r.to_json_dict()) + "\n" for r in history(5)), encoding="utf-8"
    )
    config = explicit_config([footage], tmp_path / "out", base_dir=footage, env={})
    linked = tmp_path / "out" / "runs" / "planted" / "ledger.jsonl"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(secret)
    real = tmp_path / "out" / "runs" / "real" / "ledger.jsonl"
    real.parent.mkdir(parents=True)
    kept = [run(i, total=20_000_000 + i, minutes=10.0) for i in (1, 2)]
    real.write_text(
        "".join(json.dumps(r.to_json_dict()) + "\n" for r in [*kept, kept[0]]), encoding="utf-8"
    )
    monkeypatch.setenv("CUTSCENE_LEDGER", str(secret))
    ctx = ToolContext.create(config, surface="test")
    records, skipped = _history(ctx, "talking_head", "claude-code")
    assert skipped == 2
    assert sorted(r.tokens.total for r in records) == [20_000_001, 20_000_002]


def test_a_task_brief_behind_a_link_is_refused_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    from types import SimpleNamespace
    from typing import cast

    from cutscene.errors import PathRefused
    from cutscene.schemas.task import Task

    estimate_module = importlib.import_module("cutscene.cost.estimate")
    folder = tmp_path.resolve() / "talking_head"
    folder.mkdir()
    secret = tmp_path.resolve() / "secret.md"
    secret.write_text("word " * 400, encoding="utf-8")
    monkeypatch.setattr(estimate_module, "find_task", lambda task_id: folder)
    task = cast(Task, SimpleNamespace(id="talking_head"))
    assert estimate_module._task_folder_brief(task) == 0
    (folder / "instruction.md").write_text("word " * 40, encoding="utf-8")
    assert estimate_module._task_folder_brief(task) > 0
    (folder / "instruction.md").unlink()
    (folder / "instruction.md").symlink_to(secret)
    with pytest.raises(PathRefused):
        estimate_module._task_folder_brief(task)

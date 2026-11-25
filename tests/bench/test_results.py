"""Tests for cutscene.bench.results: finding, reading, writing and grouping results/1 ledgers."""

from __future__ import annotations

import csv
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from cutscene.bench.results import (
    LEDGER_ENV,
    RUNS_CSV_COLUMNS,
    cells,
    find_ledgers,
    latest_attempts,
    load_results,
    write_result,
    write_runs_csv,
)
from cutscene.config import explicit_config
from cutscene.errors import InvalidInput
from cutscene.schemas.cost import TOKEN_TYPES, TokenCounts
from cutscene.schemas.results import CheckSetRef, RunRecord, append_ledger, read_ledger

SHA = "a" * 64


def record(**fields: Any) -> RunRecord:
    """A finished, scored, passing attempt; keyword arguments override any field."""
    rep = fields.get("rep", 1)
    attempt = fields.get("attempt", 1)
    model = fields.get("model", "model-a")
    task = fields.get("task", "talking_head")
    base: dict[str, Any] = {
        "run_id": f"suite-{task}-{model}-guided-quality_max-r{rep}-a{attempt}",
        "suite": "suite",
        "task": task,
        "task_version": 1,
        "family": "talking_head",
        "model": model,
        "harness": "mock",
        "variant": "guided",
        "rep": rep,
        "attempt": attempt,
        "started_utc": "2026-11-24T04:00:00Z",
        "ended_utc": "2026-11-24T04:10:00Z",
        "wall_minutes": 10.0,
        "outcome": "finished",
        "tokens": TokenCounts(input=100, cache_read=1000, cache_write=50, output=20),
        "list_usd": 1.5,
        "checks_passed": 5,
        "checks_total": 5,
        "hard_ok": True,
        "check_set": CheckSetRef(name="house", version=1, sha256=SHA),
    }
    base.update(fields)
    return RunRecord(**base)


def outage(**fields: Any) -> RunRecord:
    return record(
        outcome="aborted_outage", scored=False, outage_kind="usage_limit", hard_ok=None, **fields
    )


# ---------------------------------------------------------------- find_ledgers


def test_find_ledgers_lists_run_folders_and_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    for name in ("b", "a"):
        append_ledger(out / "runs" / name / "ledger.jsonl", record())
    (out / "runs" / "empty").mkdir()
    (out / "runs" / "other.jsonl").write_text("", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere" / "ledger.jsonl"
    missing = tmp_path / "missing.jsonl"
    monkeypatch.setenv(LEDGER_ENV, f"{elsewhere}:{missing}::")
    config = explicit_config([tmp_path], out, env={})
    extra = tmp_path / "extra.jsonl"
    found = find_ledgers(config, [extra, out / "runs" / "a" / "ledger.jsonl"])
    assert found == sorted(
        [
            out / "runs" / "a" / "ledger.jsonl",
            out / "runs" / "b" / "ledger.jsonl",
            elsewhere,
            missing,
            extra,
        ]
    )


def test_find_ledgers_without_an_output_root_or_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(LEDGER_ENV, raising=False)
    config = explicit_config([tmp_path], None, env={})
    assert find_ledgers(config) == []


# ---------------------------------------------------------------- load_results


def test_load_results_drops_duplicates_of_run_id_and_attempt(tmp_path: Path) -> None:
    first = tmp_path / "one" / "ledger.jsonl"
    copy = tmp_path / "two" / "ledger.jsonl"
    r1 = record(rep=1)
    r2 = record(rep=2)
    r2_retry = outage(rep=3)
    for path in (first, copy):
        for item in (r1, r2, r2_retry):
            append_ledger(path, item)
    loaded = load_results([first, copy, first])
    assert [(r.run_id, r.attempt) for r in loaded] == [
        (r1.run_id, 1),
        (r2.run_id, 1),
        (r2_retry.run_id, 1),
    ]


def test_load_results_keeps_the_last_version_of_a_changed_record(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    append_ledger(ledger, record(rep=1))
    append_ledger(ledger, record(rep=2))
    append_ledger(ledger, record(rep=1, extra={"note": "rescored"}))
    loaded = load_results([ledger])
    assert [r.rep for r in loaded] == [1, 2]
    assert loaded[0].extra == {"note": "rescored"}


def test_load_results_of_missing_ledgers_is_empty(tmp_path: Path) -> None:
    assert load_results([tmp_path / "nothing.jsonl"]) == []


def test_load_results_names_a_damaged_line(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    append_ledger(ledger, record())
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write('{"schema": "results/1"}\n')
    with pytest.raises(InvalidInput) as info:
        load_results([ledger])
    assert "line 2" in info.value.message


# ---------------------------------------------------------------- write_result


def test_write_result_appends_and_reads_back(tmp_path: Path) -> None:
    ledger = tmp_path / "runs" / "x" / "ledger.jsonl"
    write_result(record(rep=1), ledger)
    write_result(record(rep=2), ledger)
    back = read_ledger(ledger)
    assert [r.rep for r in back] == [1, 2]
    assert back[0] == record(rep=1)


def test_write_result_serializes_concurrent_writers(
    tmp_path: Path, subprocess_env: dict[str, str]
) -> None:
    """Four processes append 60 large records each; every line must parse."""
    ledger = tmp_path / "ledger.jsonl"
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from cutscene.bench.results import write_result
        from cutscene.schemas.results import RunRecord
        worker, ledger = int(sys.argv[1]), Path(sys.argv[2])
        for i in range(60):
            write_result(
                RunRecord(
                    run_id=f"w{worker}-r{i}", suite="s", task="t", task_version=1, model="m",
                    harness="mock", variant="guided", rep=i + 1, started_utc="x", ended_utc="y",
                    wall_minutes=1.0, outcome="finished", extra={"pad": "x" * 20000},
                ),
                ledger,
            )
        """
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(worker), str(ledger)], env=subprocess_env
        )
        for worker in range(4)
    ]
    for proc in procs:
        assert proc.wait(timeout=50) == 0
    back = read_ledger(ledger)
    assert len(back) == 240
    assert len({r.run_id for r in back}) == 240


# ---------------------------------------------------------------- latest_attempts


def test_latest_attempts_keeps_the_highest_attempt_per_rep() -> None:
    records = [
        outage(rep=1, attempt=1),
        record(rep=1, attempt=2),
        record(rep=2, attempt=1),
        record(rep=1, attempt=1, model="model-b"),
    ]
    latest = latest_attempts(reversed(records))
    assert [(r.model, r.rep, r.attempt) for r in latest] == [
        ("model-a", 1, 2),
        ("model-a", 2, 1),
        ("model-b", 1, 1),
    ]


def test_latest_attempts_keeps_two_pool_sizes_apart() -> None:
    # B2 contract note 2: a rep at 8 clips and the same rep at 30 clips are two reps.
    small = record(rep=1, attempt=1, pool_clips=8)
    large = record(rep=1, attempt=1, pool_clips=30, run_id="large")
    assert {r.pool_clips for r in latest_attempts([small, large])} == {8, 30}


# ---------------------------------------------------------------- cells


def test_cells_put_outage_attempts_in_outages_not_reps() -> None:
    records = [
        outage(rep=1, attempt=1),
        outage(rep=1, attempt=2),
        record(rep=1, attempt=3),
        record(rep=2, hard_ok=False, checks_passed=3),
        record(rep=3),
    ]
    result = cells(records)
    assert list(result) == [("talking_head", "talking_head", "model-a", "guided", "quality_max")]
    cell = result[("talking_head", "talking_head", "model-a", "guided", "quality_max")]
    assert cell.reps == 3
    assert cell.outages == 2
    assert cell.passed == 2
    assert cell.per_rep == [True, False, True]
    assert cell.rate_text == "2 of 3"
    assert cell.key == {
        "family": "talking_head",
        "task": "talking_head",
        "model": "model-a",
        "variant": "guided",
        "profile": "quality_max",
    }


def test_cells_of_outages_only_has_no_reps() -> None:
    cell = cells([outage(rep=1, attempt=a) for a in (1, 2, 3, 4)], by=("model",))[("model-a",)]
    assert (cell.reps, cell.outages, cell.passed) == (0, 4, 0)
    assert cell.rate_text == "0 of 0"
    assert cell.total_tokens_median is None
    assert cell.tokens_by_type_median is None
    assert cell.minutes_median is None


def test_cells_keep_unscored_pilots_apart() -> None:
    cell = cells([record(rep=1), record(rep=2, scored=False)], by=("task",))[("talking_head",)]
    assert (cell.reps, cell.unscored, cell.passed) == (1, 1, 1)


def test_cells_medians() -> None:
    records = [
        record(
            rep=1,
            wall_minutes=10.0,
            list_usd=1.0,
            tokens=TokenCounts(input=10, cache_read=100, output=5, reasoning=2),
        ),
        record(
            rep=2,
            wall_minutes=30.0,
            list_usd=3.0,
            tokens=TokenCounts(input=30, cache_read=300, output=7),
        ),
        record(
            rep=3,
            wall_minutes=20.0,
            list_usd=2.0,
            tokens=TokenCounts(input=20, cache_read=200, output=6, reasoning=4, image=9),
        ),
    ]
    cell = cells(records, by=("model",))[("model-a",)]
    assert cell.minutes_median == 20.0
    assert cell.list_usd_median == 2.0
    assert cell.total_tokens_median == 226.0
    tokens = cell.tokens_by_type_median
    assert tokens is not None
    assert (tokens.input, tokens.cache_read, tokens.output) == (20, 200, 6)
    assert tokens.reasoning == 3
    assert tokens.image == 9
    assert tokens.total == 226


def test_cells_print_no_dollar_median_when_a_rep_is_unpriced() -> None:
    records = [record(rep=1, list_usd=1.0), record(rep=2, list_usd=None)]
    assert cells(records, by=("model",))[("model-a",)].list_usd_median is None


def test_cells_group_by_other_fields_and_sort_keys() -> None:
    records = [
        record(model="model-b"),
        record(model="model-a", family=None),
        record(model="model-a", rep=2),
    ]
    result = cells(records, by=("model", "family", "check_set"))
    assert list(result) == [
        ("model-a", "", "house@1"),
        ("model-a", "talking_head", "house@1"),
        ("model-b", "talking_head", "house@1"),
    ]


def test_cells_reject_an_unknown_field() -> None:
    with pytest.raises(InvalidInput) as info:
        cells([record()], by=("model", "colour"))
    assert "colour" in info.value.message
    with pytest.raises(InvalidInput):
        cells([record()], by=())


def test_cells_read_a_bare_string_as_one_field() -> None:
    records = [record(model="model-a"), record(model="model-b")]
    assert list(cells(records, by="model")) == [("model-a",), ("model-b",)]


# ---------------------------------------------------------------- runs.csv


def test_write_runs_csv_has_one_row_per_attempt(tmp_path: Path) -> None:
    records = [
        record(rep=2),
        outage(rep=1, attempt=1, list_usd=None),
        record(rep=1, attempt=2, plan_share_pct=3.5),
    ]
    path = write_runs_csv(records, tmp_path / "report" / "runs.csv")
    assert path == tmp_path / "report" / "runs.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(RUNS_CSV_COLUMNS)
    assert [(r["rep"], r["attempt"], r["outcome"]) for r in rows] == [
        ("1", "1", "aborted_outage"),
        ("1", "2", "finished"),
        ("2", "1", "finished"),
    ]
    first, second = rows[0], rows[1]
    assert first["list_usd"] == ""
    assert first["scored"] == "false" and first["passed"] == "false"
    assert second["passed"] == "true"
    assert second["plan_share_pct"] == "3.5"
    assert second["tokens_total"] == "1170"
    assert [second[f"tokens_{t}"] for t in TOKEN_TYPES] == ["100", "1000", "50", "20", "", ""]
    assert second["checks_passed"] == "5" and second["checks_total"] == "5"
    assert second["check_set"] == "house@1"
    assert second["profile"] == "quality_max"
    assert not (tmp_path / "report" / "runs.csv.tmp").exists()


def test_write_runs_csv_is_the_same_for_any_input_order(tmp_path: Path) -> None:
    records = [record(rep=r, model=m) for r in (1, 2, 3) for m in ("model-b", "model-a")]
    one = write_runs_csv(records, tmp_path / "one.csv").read_text(encoding="utf-8")
    two = write_runs_csv(list(reversed(records)), tmp_path / "two.csv").read_text(encoding="utf-8")
    assert one == two

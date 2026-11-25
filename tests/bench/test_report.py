"""B2 reports: the scoreboard, per-profile and per-pool tables, token ratios, the grid and the bench report command."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from cutscene.bench import report
from cutscene.bench.report import (
    permutation_p,
    record_field,
    token_ratio,
    tokens_at_prefix,
    write_report,
)
from cutscene.errors import InvalidInput
from cutscene.schemas.cost import TokenCounts
from cutscene.schemas.results import (
    CheckOutcome,
    CheckSetRef,
    OutputHash,
    Review,
    RunRecord,
    write_ledger,
)

SHA = "2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b"
OUT_SHA = "5be1c2d39a7f4e6b8c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"


def rec(
    run_id: str,
    *,
    task: str = "talking_head",
    family: str | None = "talking_head",
    model: str = "claude-opus-5-5",
    harness: str = "claude-code",
    variant: str = "tooled",
    profile: str = "quality_max",
    rep: int = 1,
    total: int = 1_000_000,
    passed: bool = True,
    outcome: str = "finished",
    usd: float | None = 2.0,
    would_post: bool | None = None,
    extra: dict[str, Any] | None = None,
    **kw: Any,
) -> RunRecord:
    """A finished record with tokens split 2% fresh input, 96% cache read, 2% output."""
    cache_read = int(total * 0.96)
    output = total // 50
    fresh = total - cache_read - output
    data: dict[str, Any] = {
        "run_id": run_id,
        "suite": "s1",
        "task": task,
        "task_version": 1,
        "family": family,
        "model": model,
        "harness": harness,
        "variant": variant,
        "profile": profile,
        "rep": rep,
        "started_utc": "2026-11-24T04:00:00Z",
        "ended_utc": "2026-11-24T04:20:00Z",
        "wall_minutes": 20.0,
        "outcome": outcome,
        "scored": outcome != "aborted_outage",
        "tokens": TokenCounts(input=fresh, cache_read=cache_read, cache_write=0, output=output),
        "list_usd": usd,
        "price_snapshot": "2026-11-23",
        "check_set": CheckSetRef(name="house", version=1, sha256=SHA),
        "checks": [CheckOutcome(name="loudness", layer="delivery", ok=passed)],
        "checks_passed": 1 if passed else 0,
        "checks_total": 1,
        "hard_ok": passed,
        "outputs": [OutputHash(name="edit_9x16.mp4", sha256=OUT_SHA, rendition="9x16")],
        "extra": extra or {},
    }
    if would_post is not None:
        data["reviews"] = [Review(judge="judge_a", blind_code="AAAA", would_post=would_post)]
    data.update(kw)
    return RunRecord.model_validate(data)


def test_scoreboard_counts_sections_and_vendor_groups(tmp_path: Path) -> None:
    records = [
        rec("a1", rep=1, passed=True),
        rec("a2", rep=2, passed=True),
        rec("a3", rep=3, passed=False),
        rec(
            "x1",
            task="lineup_reel",
            family="aesthetic",
            model="gpt-6-luna",
            harness="codex",
            usd=0.5,
        ),
        rec("x2", task="lineup_reel", family="aesthetic", usd=9.0),
        rec("x3", task="lineup_reel", family="aesthetic", model="claude-sonnet-5-5", usd=1.0),
    ]
    files = write_report(records, tmp_path / "rep")
    board = Path(files.scoreboard_md).read_text(encoding="utf-8")
    assert "2 of 3" in board
    for heading in ("## Talking-head", "## Aesthetic", "## Overall"):
        assert heading in board
    assert "house@1 (2a3b4c5d)" in board
    assert "not measurable" in board
    assert "quality (quality_max)" in board
    assert "variant tooled" in board
    profiles = Path(files.profiles_md).read_text(encoding="utf-8")
    assert "## lean (token_min) against quality (quality_max)" in profiles
    assert "## max (token_max) against quality (quality_max)" in profiles
    with open(files.scoreboard_csv, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["section"] == "aesthetic"]
    vendors = [r["vendor"] for r in rows]
    # The Codex row is cheapest but the two Claude Code rows stay together, sorted by dollars inside their group.
    assert vendors == ["Claude Code", "Claude Code", "Codex"]
    assert [r["model"] for r in rows][:2] == ["claude-sonnet-5-5", "claude-opus-5-5"]
    for name in ("runs_csv", "failures_md", "cost_md", "readme_table_md", "pools_md"):
        assert Path(getattr(files, name)).is_file()
    assert files.dial_svg is None and files.batch_svg is None


def test_tokens_per_finished_and_passing_edit_and_no_pass_cell(tmp_path: Path) -> None:
    good = [
        rec(f"g{i}", rep=i, total=t) for i, t in enumerate((1_000_000, 1_200_000, 3_000_000), 1)
    ]
    bad = [rec(f"b{i}", rep=i, model="claude-sonnet-5-5", passed=False) for i in (1, 2, 3)]
    row = report._row(good)
    assert row.per_finished == pytest.approx(5_200_000 / 3)
    assert row.per_passing == pytest.approx(5_200_000 / 3, abs=0.1)
    assert row.finished_text().startswith("1.73M")
    assert row.passing_text() == "1.73M"
    assert row.spread_text() == "median 1.20M, 1.00M to 3.00M, n = 3"
    assert report._row(bad).passing_text() == "n/a (0 of 3)"
    board = Path(write_report(good + bad, tmp_path).scoreboard_md).read_text(encoding="utf-8")
    assert "1.73M (96.0%)" in board
    assert "n/a (0 of 3)" in board


def test_lean_without_quality_is_left_out_and_counted(tmp_path: Path) -> None:
    records = [
        rec("q1", profile="quality_max"),
        rec("l1", profile="token_min"),
        rec("l2", model="claude-sonnet-5-5", profile="token_min"),
    ]
    text = Path(write_report(records, tmp_path).profiles_md).read_text(encoding="utf-8")
    assert "1 lean or max rows were left out" in text
    assert "claude-sonnet-5-5, claude-code | lean" not in text
    assert "claude-opus-5-5, claude-code | lean (token_min)" in text


@pytest.mark.parametrize(
    ("max_yes", "expect"),
    [
        (1, "max bought quality (Fisher p = 0.015)"),
        (2, "no detectable gain at this n (Fisher p = 0.061)"),
    ],
)
def test_max_bought_quality_only_with_fisher_below_005(
    tmp_path: Path, max_yes: int, expect: str
) -> None:
    records = [
        rec(f"m{i}", profile="token_max", rep=i, total=3_000_000, would_post=True)
        for i in range(1, 7)
    ]
    records += [
        rec(f"q{i}", profile="quality_max", rep=i, total=1_000_000 + i, would_post=i <= max_yes)
        for i in range(1, 7)
    ]
    text = Path(write_report(records, tmp_path).profiles_md).read_text(encoding="utf-8")
    assert expect in text
    assert "max (token_max) used 3.00 times quality's tokens" in text
    assert "a blind judge would post 6 of 6 against" in text


def test_token_ratio_fixtures() -> None:
    wide = token_ratio([[0.5e6, 1e6, 2e6]], [[1e6, 2e6, 4e6]])
    assert (round(wide.ratio, 3), round(wide.low, 3), round(wide.high, 3)) == (0.5, 0.104, 2.407)
    assert not wide.detectable
    assert wide.text(a="cli", b="shell").startswith("no detectable difference at this n")
    tight = token_ratio(
        [[1.0e6, 1.2e6, 1.1e6], [0.9e6, 1.0e6, 1.3e6]],
        [[3.0e6, 2.6e6, 3.4e6], [2.8e6, 3.3e6, 2.9e6]],
    )
    assert (round(tight.ratio, 3), round(tight.low, 3), round(tight.high, 3)) == (
        0.36,
        0.302,
        0.429,
    )
    assert tight.detectable and tight.df == 8
    assert tight.text(a="cli", b="shell").startswith(
        "cli over shell 0.36 (0.30 to 0.43), 6 runs against 6"
    )
    with pytest.raises(InvalidInput):
        token_ratio([[1e6]], [[2e6]])


def test_permutation_p() -> None:
    assert permutation_p([[1e6, 1.1e6, 1.2e6]], [[3e6, 3.1e6, 3.2e6]]) is None
    two = permutation_p(
        [[1.0e6, 1.2e6, 1.1e6], [0.9e6, 1.0e6, 1.3e6]],
        [[3.0e6, 2.6e6, 3.4e6], [2.8e6, 3.3e6, 2.9e6]],
    )
    assert two is not None and two == pytest.approx(2 / 400)


def test_dial_draws_no_line_through_two_pool_sizes(tmp_path: Path) -> None:
    two = [
        rec(
            f"p{c}{i}",
            rep=i,
            extra={"pool_clips": c, "pool_minutes": c * 0.4},
            total=c * 100_000 + i,
        )
        for c in (3, 12)
        for i in (1, 2)
    ]
    files = write_report(two, tmp_path / "two")
    assert files.dial_svg is not None
    svg = Path(files.dial_svg).read_text(encoding="utf-8")
    assert "<polyline" not in svg and svg.count("<circle") >= 2
    three = two + [rec("p48", extra={"pool_clips": 48, "pool_minutes": 20.7}, total=9_000_000)]
    svg3 = Path(write_report(three, tmp_path / "three").dial_svg or "").read_text(encoding="utf-8")
    assert "<polyline" in svg3
    pools = Path(files.pools_md).read_text(encoding="utf-8")
    assert "3 clips, 1.2 min" in pools and "12 clips, 4.8 min" in pools


def test_batch_rows_and_chart(tmp_path: Path) -> None:
    records = [
        rec("one", extra={"outputs_planned": 1, "outputs_finished": 1, "outputs_passing": 1}),
        rec(
            "four",
            total=2_000_000,
            extra={
                "outputs_planned": 4,
                "outputs_finished": 4,
                "outputs_passing": 3,
                "pool_clips": 48,
            },
        ),
    ]
    files = write_report(records, tmp_path)
    pools = Path(files.pools_md).read_text(encoding="utf-8")
    assert "4 of 4 finished, 3 passed, not reviewed" in pools
    assert "667k" in pools  # 2.0M tokens over 3 passing outputs
    assert files.batch_svg is not None


def test_helpers_read_extra_and_project_a_prefix() -> None:
    r = rec("p", extra={"requests": 40, "first_request_input_tokens": 20_000})
    assert record_field(r, "requests") == 40
    assert record_field(r, "outputs_planned", 1) == 1
    assert tokens_at_prefix(r, 100_000) == 1_000_000 + 80_000 * 40
    assert tokens_at_prefix(rec("q"), 100_000) is None
    board = report._scoreboard([r], "t", 100_000)[0]
    assert "4.20M (expected)" in board


def test_no_records_is_invalid(tmp_path: Path) -> None:
    with pytest.raises(InvalidInput):
        write_report([], tmp_path)


def test_report_is_deterministic(tmp_path: Path) -> None:
    records = [rec("a", rep=1), rec("b", rep=2, passed=False), rec("c", profile="token_min")]
    first = write_report(records, tmp_path / "a")
    second = write_report(list(reversed(records)), tmp_path / "b")
    for name in ("scoreboard_md", "profiles_md", "cost_md", "readme_table_md"):
        assert Path(getattr(first, name)).read_bytes() == Path(getattr(second, name)).read_bytes()


def test_bench_report_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_LEDGER", raising=False)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    write_ledger(tmp_path / "runs" / "s1" / "ledger.jsonl", [rec("a"), rec("b", rep=2)])
    code = main(["bench", "report", "--ledger", "runs/s1/ledger.jsonl", "--out", "out/reports"])
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    envelope = json.loads(out[-1])
    assert envelope["status"] == "ok"
    assert envelope["result"]["records"] == 2
    assert envelope["result"]["scoreboard"] == "out/reports/scoreboard.md"
    assert (tmp_path / "out" / "reports" / "runs.csv").is_file()
    code = main(["bench", "report", "--ledger", "missing.jsonl"])
    envelope = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and envelope["error"]["code"] == "not_found"


def test_grid_puts_a_row_per_output(tmp_path: Path, synth_set: Any) -> None:
    from PIL import Image

    from cutscene.bench.grid import TILE_HEIGHT, build_grid
    from cutscene.config import explicit_config

    root = tmp_path / "runs"
    records = []
    for rep, (run_id, clip) in enumerate((("r1", "wide"), ("r2", "rotated")), 1):
        out = root / run_id / "out"
        out.mkdir(parents=True)
        source = synth_set.path(clip)
        target = out / f"edit{source.suffix}"
        target.write_bytes(source.read_bytes())
        records.append(
            rec(
                run_id,
                rep=rep,
                outputs=[OutputHash(name=target.name, sha256=OUT_SHA, rendition="master")],
            )
        )
    config = explicit_config([synth_set.root, tmp_path], tmp_path / "out")
    png = build_grid(records, tmp_path / "out", config=config, roots=[root], times=(0.0, 0.5))
    with Image.open(png) as image:
        assert image.height == 2 * (TILE_HEIGHT + 8) + 8 + 36
        # The rotated clip shows upright (portrait), so its two tiles are narrower than the wide clip's.
        assert image.width > 360 + 2 * 320
    with pytest.raises(InvalidInput):
        build_grid(records, tmp_path / "out", config=config, roots=[root], times=(1.5,))

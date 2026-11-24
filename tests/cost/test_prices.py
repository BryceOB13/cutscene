"""Tests for cutscene.cost.prices: snapshots, list-price dollars and the prices commands (M9)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from cutscene.cli import main
from cutscene.config import data_dir
from cutscene.cost.prices import list_snapshots, load_snapshot, merge_rows, price
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.cost import PriceSnapshot, TokenCounts

# DESIGN.md section 10.2: the edit agent of one talking-head job, Claude Opus 5.5.
WORKED = TokenCounts(
    input=256,
    cache_read=34_520_454,
    cache_write=435_237,
    cache_write_short=435_237,
    cache_write_long=0,
    output=176_597,
)

DESIGN_ROWS = {
    # id: (input, cache read, short write, long write, output)
    "claude-fable-5-2": (8.00, 0.20, 10.00, 16.00, 40.00),
    "claude-opus-5-5": (4.00, 0.20, 5.00, 8.00, 20.00),
    "claude-sonnet-5-5": (2.00, 0.10, 2.50, 4.00, 10.00),
    "claude-fable-5-1": (10.00, 0.25, 12.50, 20.00, 50.00),
    "claude-opus-5": (5.00, 0.50, 6.25, 10.00, 25.00),
    "gpt-6-astra": (10.00, 1.00, 12.50, 25.00, 50.00),
    "gpt-6.1-sol": (2.00, 0.10, 2.50, 5.00, 10.00),
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.25, 0.50),
}


def test_worked_example_prices_to_12_61() -> None:
    snap = load_snapshot("2026-11-23")
    cost = price(WORKED, "claude-opus-5-5", snap)
    assert cost.priced is True
    assert cost.total_usd == pytest.approx(12.61, abs=0.005)
    assert cost.cache_read_usd == pytest.approx(6.90, abs=0.005)
    assert cost.cache_write_usd == pytest.approx(2.18, abs=0.005)
    assert cost.output_usd == pytest.approx(3.53, abs=0.005)
    assert cost.per_request is True
    assert cost.assumptions == []


def test_worked_example_without_the_cache_write_line_is_10_44() -> None:
    snap = load_snapshot("2026-11-23")
    no_write = TokenCounts(input=256, cache_read=34_520_454, output=176_597)
    cost = price(no_write, "claude-opus-5-5", snap)
    assert cost.total_usd == pytest.approx(10.44, abs=0.005)


def test_unknown_model_is_unpriced_never_zero() -> None:
    snap = load_snapshot()
    cost = price(WORKED, "some-model-9", snap)
    assert cost.priced is False
    assert cost.total_usd is None
    assert cost.input_usd is None
    assert cost.assumptions and "no price" in cost.assumptions[0]


def test_missing_needed_rate_is_unpriced() -> None:
    snap = load_snapshot()
    data = snap.to_json_dict()
    for row in data["models"]:
        if row["id"] == "claude-opus-5-5":
            row["cache_read"] = None
    broken = PriceSnapshot.model_validate(data)
    assert price(WORKED, "claude-opus-5-5", broken).priced is False
    # A count of zero needs no rate.
    assert price(TokenCounts(input=10, output=10), "claude-opus-5-5", broken).priced is True


def test_unsplit_cache_writes_are_priced_short_with_an_assumption() -> None:
    snap = load_snapshot()
    tokens = TokenCounts(input=0, cache_write=1_000_000, output=0)
    cost = price(tokens, "claude-opus-5-5", snap)
    assert cost.cache_write_usd == pytest.approx(5.0)
    assert any("5m rate" in a for a in cost.assumptions)
    split = TokenCounts(cache_write=1_000_000, cache_write_short=0, cache_write_long=1_000_000)
    assert price(split, "claude-opus-5-5", snap).cache_write_usd == pytest.approx(8.0)


def test_reasoning_outside_output_is_billed_on_top() -> None:
    snap = load_snapshot()
    inside = TokenCounts(output=1_000_000, reasoning=500_000, reasoning_in_output=True)
    outside = TokenCounts(output=1_000_000, reasoning=500_000, reasoning_in_output=False)
    assert price(inside, "gpt-6.1-sol", snap).output_usd == pytest.approx(10.0)
    assert price(outside, "gpt-6.1-sol", snap).output_usd == pytest.approx(15.0)


def test_long_context_tier_is_priced_per_request() -> None:
    snap = load_snapshot()
    tokens = TokenCounts(input=400_000, output=2_000)
    flagged = price(tokens, "gpt-6.1-sol", snap)
    assert flagged.per_request is False
    assert any("short-context tier" in a for a in flagged.assumptions)
    assert flagged.total_usd == pytest.approx(0.4 * 2.0 + 0.002 * 10.0)
    # One request of 100k and one of 300k: 3/4 of the input and 1/2 of the output are long-context.
    # Sizes alone leave the output split by share of requests: an estimate, so per_request is false.
    per = price(tokens, "gpt-6.1-sol", snap, request_input_tokens=[100_000, 300_000])
    assert per.per_request is False
    assert any("estimated" in a for a in per.assumptions)
    assert per.long_context_requests == 1
    expected_input = 0.1 * 2.0 + 0.3 * 4.0
    expected_output = 0.001 * 10.0 + 0.001 * 15.0
    assert per.input_usd == pytest.approx(expected_input)
    assert per.output_usd == pytest.approx(expected_output)
    assert per.total_usd == pytest.approx(expected_input + expected_output)
    below = price(tokens, "gpt-6.1-sol", snap, request_input_tokens=[200_000, 200_000])
    assert below.long_context_requests == 0
    assert below.total_usd == pytest.approx(flagged.total_usd)


def test_snapshot_holds_every_design_row() -> None:
    snap = load_snapshot("2026-11-23")
    assert snap.id == "2026-11-23"
    for model_id, (inp, read, short, long_, out) in DESIGN_ROWS.items():
        row = snap.find(model_id)
        assert row is not None, model_id
        assert (
            row.input,
            row.cache_read,
            row.cache_write_short,
            row.cache_write_long,
            row.output,
        ) == (
            inp,
            read,
            short,
            long_,
            out,
        )
        assert row.source_url.startswith("https://")
        assert row.read_on
    for model_id in ("gpt-6-astra", "gpt-6.1-sol", "gpt-6-luna"):
        row = snap.find(model_id)
        assert row is not None and row.long_context is not None
        assert row.long_context.threshold_tokens == 272_000
    astra = snap.find("astra-6")
    assert astra is not None and astra.long_context is not None
    assert (astra.long_context.input, astra.long_context.cache_read, astra.long_context.output) == (
        20.0,
        2.0,
        75.0,
    )


def test_list_and_load_snapshots() -> None:
    ids = list_snapshots()
    assert "2026-11-23" in ids
    assert ids == sorted(ids)
    assert load_snapshot().id == ids[-1]
    with pytest.raises(NotFound):
        load_snapshot("1999-01-01")


def test_merge_rows_replaces_and_adds() -> None:
    base = load_snapshot("2026-11-23")
    rows = {
        "models": [
            {
                "id": "claude-opus-5-5",
                "name": "Claude Opus 5.5",
                "provider": "anthropic",
                "input": 3.0,
                "cache_read": 0.2,
                "cache_write_short": 3.75,
                "cache_write_long": 6.0,
                "output": 15.0,
                "source_url": "https://example.com/pricing",
                "read_on": "2026-12-01",
            },
            {
                "id": "new-model",
                "name": "New Model",
                "provider": "example",
                "input": 1.0,
                "output": 2.0,
                "source_url": "https://example.com/pricing",
                "read_on": "2026-12-01",
            },
        ]
    }
    merged = merge_rows(base, rows, "2026-12-01")
    assert merged.id == "2026-12-01"
    assert len(merged.models) == len(base.models) + 1
    opus = merged.find("claude-opus-5-5")
    assert opus is not None and opus.input == 3.0
    with pytest.raises(InvalidInput) as info:
        merge_rows(base, {"models": [{"id": "x", "input": -1}]}, "2026-12-01")
    assert info.value.details["problems"]


@pytest.fixture
def cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> Callable[[list[str]], tuple[int, str, str]]:
    """Run the command line in this process, from a fresh working folder, and capture its output."""
    monkeypatch.chdir(tmp_path)
    for name in ("CUTSCENE_CONFIG", "CUTSCENE_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)

    def run(args: list[str]) -> tuple[int, str, str]:
        code = main(args)
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_prices_show_prints_a_table(cli: Callable[[list[str]], tuple[int, str, str]]) -> None:
    code, out, err = cli(["prices", "show"])
    assert code == 0, err
    assert "claude-opus-5-5" in out
    assert "gpt-6-astra" in out
    code, out, _ = cli(["prices", "show", "2026-11-23", "--json"])
    assert code == 0
    assert json.loads(out)["id"] == "2026-11-23"
    code, _, err = cli(["prices", "show", "1999-01-01"])
    assert code == 1
    assert "no price snapshot" in err


def test_prices_update_writes_a_new_dated_snapshot(
    cli: Callable[[list[str]], tuple[int, str, str]], tmp_path: Path
) -> None:
    rows = {
        "models": [
            {
                "id": "gpt-6-luna",
                "name": "GPT-6 Luna",
                "provider": "openai",
                "input": 0.12,
                "cache_read": 0.012,
                "cache_write_short": 0.15,
                "cache_write_long": 0.3,
                "cache_lifetimes": ["30m", "12h"],
                "output": 0.6,
                "source_url": "https://developers.openai.com/api/docs/pricing.md",
                "read_on": "2026-12-02",
            }
        ]
    }
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    args = [
        "prices",
        "update",
        "--from",
        "rows.json",
        "--date",
        "2026-12-02",
        "--dir",
        "out/prices",
    ]
    code, out, err = cli(args)
    assert code == 0, err
    written = tmp_path / "out" / "prices" / "2026-12-02.json"
    snap = PriceSnapshot.model_validate_json(written.read_bytes())
    luna = snap.find("gpt-6-luna")
    assert luna is not None and luna.input == 0.12
    assert snap.find("claude-opus-5-5") is not None
    assert "1 new or changed" in out
    # The same rows again change nothing; different rows for the same date are refused.
    assert cli(args)[0] == 0
    rows["models"][0]["input"] = 0.13
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    code, _, err = cli(args)
    assert code == 3
    assert "already exists" in err
    # A folder outside the output root is refused, and the shipped snapshot folder is untouched.
    code, _, err = cli(
        [
            "prices",
            "update",
            "--from",
            "rows.json",
            "--date",
            "2026-12-04",
            "--dir",
            str(tmp_path.parent),
        ]
    )
    assert code == 3
    assert not (data_dir("prices") / "2026-12-02.json").exists()


def test_prices_update_rejects_bad_rows(
    cli: Callable[[list[str]], tuple[int, str, str]], tmp_path: Path
) -> None:
    (tmp_path / "rows.json").write_text(json.dumps({"models": [{"id": "x"}]}), encoding="utf-8")
    code, _, err = cli(
        ["prices", "update", "--from", "rows.json", "--date", "2026-12-03", "--dir", "out/prices"]
    )
    assert code == 1
    assert "problem" in err
    code, _, _ = cli(["prices", "update", "--date", "2026-12-03"])
    assert code == 2


def test_prices_update_rejects_an_impossible_date_and_non_utf8_rows(
    cli: Callable[[list[str]], tuple[int, str, str]], tmp_path: Path
) -> None:
    (tmp_path / "rows.json").write_text(json.dumps({"models": []}), encoding="utf-8")
    code, _, err = cli(
        ["prices", "update", "--from", "rows.json", "--date", "2026-13-45", "--dir", "out/p"]
    )
    assert code == 1
    assert "calendar date" in err
    (tmp_path / "bad.json").write_bytes(b"\xff\xfe\x00rows")
    code, _, err = cli(
        ["prices", "update", "--from", "bad.json", "--date", "2026-12-03", "--dir", "out/p"]
    )
    assert code == 1
    assert "not UTF-8" in err
    assert not (tmp_path / "out" / "p").exists()


def test_prices_commands_run_in_a_subprocess(run_cli: Callable[..., CompletedProcess[str]]) -> None:
    proc = run_cli(["prices", "show"])
    assert proc.returncode == 0, proc.stderr
    assert "claude-opus-5-5" in proc.stdout


# ---------------------------------------------------------------- review regressions (Nov 24)


def test_long_context_requests_are_each_billed_at_their_own_tier() -> None:
    """The review's reproduction: (1,000 in, 100,000 out) and (272,001 in, 1 out) on gpt-6-astra.

    Splitting output by share of requests billed 50,000 output tokens at the
    long rate and reported $11.700083 with per_request true. Each request at
    its own tier sums to $10.450095.
    """
    snap = load_snapshot("2026-11-23")
    row = snap.find("gpt-6-astra")
    assert row is not None and row.long_context is not None
    threshold = row.long_context.threshold_tokens
    short = TokenCounts(input=1000, output=100_000)
    long = TokenCounts(input=threshold + 1, output=1)
    alone = sum(
        float(price(t, "gpt-6-astra", snap, request_input_tokens=[t.input]).total_usd or 0.0)
        for t in (short, long)
    )
    assert alone == pytest.approx(10.450095)
    both = short.plus(long)
    exact = price(both, "gpt-6-astra", snap, request_tokens=[short, long])
    assert exact.total_usd == pytest.approx(10.450095)
    assert exact.per_request is True
    assert exact.long_context_requests == 1
    # Sizes alone cannot say where the output went: the estimate is labeled as one.
    sizes = price(both, "gpt-6-astra", snap, request_input_tokens=[1000, threshold + 1])
    assert sizes.per_request is False
    assert sizes.total_usd == pytest.approx(11.700083)
    assert any("estimated" in a for a in sizes.assumptions)


def test_request_counts_that_do_not_add_up_fall_back_to_sizes() -> None:
    snap = load_snapshot("2026-11-23")
    run = TokenCounts(input=300_000, output=10)
    stale = [TokenCounts(input=1000, output=5)]
    cost = price(run, "gpt-6-astra", snap, request_tokens=stale)
    assert any("do not add up" in a for a in cost.assumptions)
    assert cost.per_request is True  # one request, below the threshold: one tier, so exact
    assert cost.long_context_requests == 0


def test_mixed_cache_lifetimes_are_priced_per_request() -> None:
    snap = load_snapshot("2026-11-23")
    a = TokenCounts(cache_read=280_000, cache_write=1000, output=100)
    b = TokenCounts(input=10, cache_write=500, cache_write_short=500, cache_write_long=0)
    # The run's total has no split, because one request did not report it (as usage.py sums them).
    run = TokenCounts(input=10, cache_read=280_000, cache_write=1500, output=100)
    cost = price(run, "gpt-6-astra", snap, request_tokens=[a, b])
    assert cost.priced and cost.per_request and cost.long_context_requests == 1
    assert any("1,000 cache-write tokens have no lifetime split" in x for x in cost.assumptions)
    expected = (280_000 * 2.0 + 1000 * 12.5 + 100 * 75.0 + 10 * 10.0 + 500 * 12.5) / 1e6
    assert cost.total_usd == pytest.approx(expected)


def test_prices_update_writes_under_the_output_root_by_default(
    cli: Callable[[list[str]], tuple[int, str, str]], tmp_path: Path
) -> None:
    """Without --dir the snapshot goes to <output root>/prices, never cutscene's own data folder."""
    shipped = sorted(p.name for p in data_dir("prices").iterdir())
    rows = {"models": [_row("gpt-6-luna", 0.12)]}
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    code, out, err = cli(["prices", "update", "--from", "rows.json", "--date", "2026-12-05"])
    assert code == 0, err
    assert (tmp_path / "out" / "prices" / "2026-12-05.json").is_file()
    assert "out/prices/2026-12-05.json" in out
    assert sorted(p.name for p in data_dir("prices").iterdir()) == shipped
    # The scratch file of the old writer (<id>.json.tmp) is never left behind.
    assert sorted(p.name for p in (tmp_path / "out" / "prices").iterdir()) == ["2026-12-05.json"]


def test_prices_update_refuses_without_an_output_root(tmp_path: Path) -> None:
    from cutscene.config import explicit_config
    from cutscene.cost.prices import prices_update
    from cutscene.errors import PathRefused
    from cutscene.tools.registry import ToolContext

    (tmp_path / "rows.json").write_text(json.dumps({"models": [_row("x", 1.0)]}), "utf-8")
    config = explicit_config(
        [tmp_path], None, base_dir=tmp_path, cache_dir=tmp_path / "cache", env={}
    )
    ctx = ToolContext.create(config, surface="test")
    with pytest.raises(PathRefused) as info:
        prices_update(["--from", "rows.json", "--date", "2026-12-06"], ctx)
    assert info.value.code == "no_output_root"
    assert not (data_dir("prices") / "2026-12-06.json").exists()


def _row(model_id: str, rate: float) -> dict[str, object]:
    return {
        "id": model_id,
        "name": model_id,
        "provider": "example",
        "input": rate,
        "output": rate * 5,
        "source_url": "https://example.com/pricing",
        "read_on": "2026-12-01",
    }


def test_prices_update_never_reads_or_writes_through_a_link(
    cli: Callable[[list[str]], tuple[int, str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot link planted in --dir is neither merged nor written through."""
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    planted = load_snapshot("2026-11-23").model_copy(update={"id": "2026-12-01"})
    canary = PriceSnapshot.model_validate(
        {**planted.to_json_dict(), "models": [_row("canary-model", 9.0)]}
    )
    secret = outside / "2026-12-01.json"
    secret.write_text(json.dumps(canary.to_json_dict()), encoding="utf-8")
    folder = work / "out" / "prices"
    folder.mkdir(parents=True)
    (folder / "2026-12-01.json").symlink_to(secret)
    (work / "rows.json").write_text(json.dumps({"models": [_row("gpt-6-luna", 0.2)]}), "utf-8")
    monkeypatch.chdir(work)
    code, _, err = cli(
        ["prices", "update", "--from", "rows.json", "--date", "2026-12-02", "--dir", "out/prices"]
    )
    assert code == 0, err
    written = PriceSnapshot.model_validate_json((folder / "2026-12-02.json").read_bytes())
    assert written.find("canary-model") is None
    # A link at the target itself, pointing outside: refused, and the outside file is untouched.
    before = secret.read_bytes()
    (folder / "2026-12-03.json").symlink_to(secret)
    code, _, err = cli(
        ["prices", "update", "--from", "rows.json", "--date", "2026-12-03", "--dir", "out/prices"]
    )
    assert code == 3
    assert "already exists" not in err
    assert secret.read_bytes() == before
    assert (folder / "2026-12-03.json").is_symlink()


def test_row_problems_are_capped_with_the_full_list_in_a_detail_file(tmp_path: Path) -> None:
    from cutscene.config import explicit_config
    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import envelope_for_exception

    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    rows = {"models": [{"id": f"bad-model-{i:02d}-" + "x" * 300, "input": -1} for i in range(40)]}
    with pytest.raises(InvalidInput) as info:
        merge_rows(load_snapshot("2026-11-23"), rows, "2026-12-01", config=config)
    details = info.value.details
    assert len(details["problems"]) == 8
    assert details["problems_left_out"] > 100
    detail = tmp_path / details["detail"]
    full = json.loads(detail.read_text(encoding="utf-8"))
    assert len(full["problems"]) == 8 + details["problems_left_out"]
    envelope = envelope_for_exception(info.value)
    assert json_tokens(envelope.to_compact_dict()) <= 500
    assert len(info.value.message) < 700

"""Tests for cutscene.bench.stats, including the fixtures of DESIGN.md section 11.5."""

from __future__ import annotations

import math
import time

import pytest

from cutscene.bench import stats
from cutscene.bench.stats import (
    MIN_KAPPA_N,
    MIN_N_FOR_RATE,
    MIN_TASKS,
    agreement,
    cohen_kappa,
    compare,
    compare_text,
    fisher_exact,
    paired_bootstrap,
    pass_at_1,
    pass_hat_k,
    rate_text,
    wilson,
)
from cutscene.errors import InvalidInput

# ---------------------------------------------------------------- the design fixtures


def test_wilson_two_of_three_matches_the_design_fixture() -> None:
    low, high = wilson(2, 3)
    assert (round(low, 3), round(high, 3)) == (0.208, 0.939)


def test_three_of_three_against_none_is_not_a_detectable_difference() -> None:
    assert fisher_exact(3, 3, 0, 3) == pytest.approx(0.1, abs=1e-12)
    text = compare_text(3, 3, 0, 3, alpha=0.05)
    assert text.startswith("no detectable difference at alpha 0.05")
    assert "3 of 3" in text and "0 of 3" in text
    assert "p = 0.10" in text


def _suite(n_tasks: int, reps: int, pattern: list[float]) -> dict[str, list[float]]:
    return {
        f"task{t:02d}": [pattern[(t + r) % len(pattern)] for r in range(reps)]
        for t in range(n_tasks)
    }


def test_two_identical_models_give_no_detectable_difference() -> None:
    results = _suite(12, 3, [1.0, 0.0, 1.0, 1.0, 0.0])
    boot = paired_bootstrap(results, dict(results), resamples=10_000, seed=0)
    assert boot is not None
    assert boot.diff == 0.0
    assert boot.low <= 0.0 <= boot.high
    assert not boot.detectable
    assert boot.text().startswith("no detectable difference at this n")


def test_pass_hat_k_of_a_one_task_suite_is_withheld() -> None:
    assert pass_hat_k({"talking_head": [True, True, True]}, 3) is None
    assert pass_at_1({"talking_head": [True, True, True]}) is None


def test_agreement_below_twenty_labels_gives_counts_and_no_kappa() -> None:
    a = [True] * 10 + [False] * 8
    b = [True] * 8 + [False] * 2 + [False] * 6 + [True] * 2
    result = agreement(a, b)
    assert result.n == 18
    assert result.agreed == 14
    assert result.kappa is None
    assert result.text() == "agreed on 14 of 18"


def test_rate_text_under_ten_is_a_count() -> None:
    assert rate_text(2, 3) == "2 of 3"
    assert rate_text(0, 0) == "0 of 0"
    assert rate_text(9, 9) == "9 of 9"


# ---------------------------------------------------------------- wilson and rate_text


def test_wilson_edges() -> None:
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(3, 3)
    assert high == 1.0 and round(low, 3) == 0.439
    low, high = wilson(0, 3)
    assert low == 0.0 and round(high, 3) == 0.561
    # The README fact: with 3 reps, 2 of 3 is 21% to 94% and 3 of 3 is 44% to 100%.
    assert [round(v * 100) for v in wilson(2, 3)] == [21, 94]
    assert [round(v * 100) for v in wilson(3, 3)] == [44, 100]


def test_wilson_matches_the_closed_form_on_many_counts() -> None:
    z = 1.959963984540054
    for n in range(1, 60):
        for k in range(n + 1):
            p = k / n
            centre = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            low, high = wilson(k, n)
            assert low == pytest.approx(max(0.0, centre - half), abs=1e-12)
            assert high == pytest.approx(min(1.0, centre + half), abs=1e-12)
            assert 0.0 <= low <= p <= high <= 1.0


def test_wilson_with_another_z_is_narrower_or_wider() -> None:
    narrow = wilson(5, 10, z=1.0)
    wide = wilson(5, 10, z=2.576)
    assert wide[0] < narrow[0] < 0.5 < narrow[1] < wide[1]


@pytest.mark.parametrize(("k", "n"), [(-1, 3), (4, 3), (1, -1)])
def test_bad_counts_are_invalid_input(k: int, n: int) -> None:
    with pytest.raises(InvalidInput) as info:
        wilson(k, n)
    assert info.value.code == "invalid_input"
    assert info.value.fix


def test_counts_must_be_whole_numbers() -> None:
    with pytest.raises(InvalidInput):
        rate_text(1.5, 3)  # type: ignore[arg-type]
    with pytest.raises(InvalidInput):
        rate_text(True, 3)


def test_rate_text_from_ten_has_a_percentage_interval_and_n() -> None:
    assert MIN_N_FOR_RATE == 10
    assert rate_text(9, 12) == "75% (95% CI 47 to 91%, n = 12)"
    assert rate_text(8, 12) == "67% (95% CI 39 to 86%, n = 12)"
    assert rate_text(10, 10) == "100% (95% CI 72 to 100%, n = 10)"
    assert rate_text(0, 10) == "0% (95% CI 0 to 28%, n = 10)"


def test_rate_text_rounds_every_half_percent_up() -> None:
    # 0.145 and 0.285 are stored just below the half as floats; both still round up.
    assert rate_text(29, 200).startswith("15% ")
    assert rate_text(57, 200).startswith("29% ")
    assert rate_text(1, 200).startswith("1% ")
    assert rate_text(3, 200).startswith("2% ")


# ---------------------------------------------------------------- fisher


def _fisher_reference(a_pass: int, a_n: int, b_pass: int, b_n: int) -> float:
    """Fisher's two-sided p with floats and scipy's relative tolerance, as an independent check."""
    passes = a_pass + b_pass
    total = a_n + b_n
    fails = total - passes

    def prob(x: int) -> float:
        return math.comb(passes, x) * math.comb(fails, a_n - x) / math.comb(total, a_n)

    observed = prob(a_pass)
    lo, hi = max(0, passes - b_n), min(passes, a_n)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= observed * (1 + 1e-7)))


def test_fisher_matches_known_values() -> None:
    # 10 of 10 against 0 of 10: the two extreme tables of C(20, 10) = 184756.
    assert fisher_exact(10, 10, 0, 10) == pytest.approx(2 / 184756, rel=1e-12)
    # 8 of 10 against 2 of 10: tables x = 0, 1, 2, 8, 9, 10 weigh C(10, x) squared.
    assert fisher_exact(8, 10, 2, 10) == pytest.approx(4252 / 184756, rel=1e-12)
    assert fisher_exact(1, 3, 1, 3) == 1.0
    assert fisher_exact(3, 3, 3, 3) == 1.0
    assert fisher_exact(0, 0, 2, 3) == 1.0


def test_fisher_agrees_with_a_float_reference_on_every_small_table() -> None:
    for a_n in range(1, 7):
        for b_n in range(1, 7):
            for a_pass in range(a_n + 1):
                for b_pass in range(b_n + 1):
                    got = fisher_exact(a_pass, a_n, b_pass, b_n)
                    want = _fisher_reference(a_pass, a_n, b_pass, b_n)
                    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
                    assert got == fisher_exact(b_pass, b_n, a_pass, a_n)


def test_compare_names_the_side_that_passed_more() -> None:
    result = compare(10, 10, 2, 10, a="model x", b="model y")
    assert result.detectable
    text = result.text()
    assert text.startswith("model x passed more often than model y at alpha 0.05")
    assert "p < 0.001" in text or "p = 0.00" in text
    reverse = compare(2, 10, 10, 10, a="model x", b="model y").text()
    assert reverse.startswith("model y passed more often than model x")


def test_compare_rejects_a_bad_alpha() -> None:
    with pytest.raises(InvalidInput):
        compare_text(1, 3, 2, 3, alpha=1.5)


# ---------------------------------------------------------------- pass@1 and pass^k


def test_pass_at_1_and_pass_hat_k_on_eight_tasks() -> None:
    per_task = {f"t{i}": [True, True, True] for i in range(6)}
    per_task["t6"] = [True, False, True]
    per_task["t7"] = [False, False, False]
    assert MIN_TASKS == 8
    assert pass_at_1(per_task) == pytest.approx((6 + 2 / 3) / 8)
    assert pass_hat_k(per_task, 3) == pytest.approx(6 / 8)
    assert pass_hat_k(per_task, 1) == pytest.approx(pass_at_1(per_task) or 0)


def test_pass_hat_k_uses_the_unbiased_estimate_with_more_reps_than_k() -> None:
    per_task = {f"t{i}": [True] * 5 for i in range(7)}
    per_task["t7"] = [True, True, True, True, False]  # C(4,3)/C(5,3) = 4/10
    assert pass_hat_k(per_task, 3) == pytest.approx((7 + 0.4) / 8)


def test_pass_hat_k_leaves_out_tasks_with_too_few_reps() -> None:
    per_task = {f"t{i}": [True, True, True] for i in range(8)}
    per_task["short"] = [False]
    assert pass_hat_k(per_task, 3) == 1.0
    per_task = {f"t{i}": [True, True, True] for i in range(7)}
    per_task["short"] = [True]
    assert pass_hat_k(per_task, 3) is None
    assert pass_at_1(per_task) == 1.0


def test_pass_hat_k_rejects_bad_input() -> None:
    with pytest.raises(InvalidInput):
        pass_hat_k({"t": [True]}, 0)
    with pytest.raises(InvalidInput):
        pass_at_1({"t": [1]})  # type: ignore[list-item]


# ---------------------------------------------------------------- paired bootstrap


def test_bootstrap_is_withheld_under_eight_shared_tasks() -> None:
    a = _suite(10, 3, [1.0])
    b = {k: v for k, v in list(a.items())[:7]}
    assert paired_bootstrap(a, b) is None


def test_bootstrap_finds_a_large_difference() -> None:
    a = _suite(12, 3, [1.0, 1.0, 1.0, 0.0])
    b = _suite(12, 3, [0.0, 0.0, 0.0, 1.0])
    boot = paired_bootstrap(a, b, resamples=5_000, seed=1)
    assert boot is not None
    assert boot.diff == pytest.approx(0.5, abs=1e-9)
    assert 0.0 < boot.low < boot.diff < boot.high <= 1.0
    assert boot.detectable
    assert boot.text(a="x", b="y").startswith("x higher than y")
    assert "points" in boot.text(percent=True)
    flipped = paired_bootstrap(b, a, resamples=5_000, seed=1)
    assert flipped is not None and flipped.high < 0.0
    assert flipped.text(a="y", b="x").startswith("x higher than y")


def test_bootstrap_reproduces_with_the_same_seed_and_ignores_input_order() -> None:
    a = _suite(9, 3, [12.5, 9.25, 14.0, 11.75, 10.5])
    b = _suite(9, 3, [10.0, 13.5, 9.75])
    first = paired_bootstrap(a, b, resamples=2_000, seed=7)
    second = paired_bootstrap(dict(reversed(list(a.items()))), b, resamples=2_000, seed=7)
    other = paired_bootstrap(a, b, resamples=2_000, seed=8)
    assert first is not None and second is not None and other is not None
    assert first == second
    assert (first.low, first.high) != (other.low, other.high)


def test_bootstrap_resamples_reps_inside_tasks() -> None:
    """With every task's mean equal across tasks, task resampling alone gives a zero-width interval."""
    a = {f"t{i}": [1.0, 0.0] for i in range(8)}
    b = {f"t{i}": [0.5, 0.5] for i in range(8)}
    boot = paired_bootstrap(a, b, resamples=4_000, seed=0)
    assert boot is not None
    assert boot.diff == 0.0
    assert boot.low < 0.0 < boot.high


def test_bootstrap_handles_uneven_reps_and_minutes() -> None:
    a = {f"t{i}": [10.0 + i, 12.0 + i, 11.0 + i][: 1 + i % 3] for i in range(10)}
    b = {f"t{i}": [20.0 + i, 22.0 + i] for i in range(10)}
    b["only_b"] = [1.0]
    boot = paired_bootstrap(a, b, resamples=3_000, seed=0)
    assert boot is not None
    assert boot.n_tasks == 10
    assert boot.high < 0.0
    assert boot.text(a="a", b="b").startswith("b higher than a")


def test_bootstrap_rejects_non_finite_values_and_bad_resamples() -> None:
    a = _suite(8, 2, [1.0])
    b = _suite(8, 2, [1.0])
    b["task03"] = [float("nan"), 1.0]
    with pytest.raises(InvalidInput) as info:
        paired_bootstrap(a, b)
    assert "task03" in info.value.message
    with pytest.raises(InvalidInput):
        paired_bootstrap(a, a, resamples=0)


@pytest.mark.parametrize("bad", ["1", "x", None, [1.0]])
def test_bootstrap_rejects_values_that_are_not_numbers(bad: object) -> None:
    a = _suite(8, 2, [1.0])
    b = _suite(8, 2, [1.0])
    b["task05"] = [bad, 1.0]  # type: ignore[list-item]
    with pytest.raises(InvalidInput) as info:
        paired_bootstrap(a, b)
    assert "task05" in info.value.message


def test_bootstrap_rejects_a_bad_seed() -> None:
    a = _suite(8, 2, [1.0])
    for seed in (None, -1, 1.5, True):
        with pytest.raises(InvalidInput):
            paired_bootstrap(a, a, seed=seed)  # type: ignore[arg-type]


def test_ten_thousand_resamples_take_under_a_second() -> None:
    a = _suite(40, 3, [1.0, 0.0, 1.0])
    b = _suite(40, 3, [0.0, 1.0, 1.0, 1.0])
    started = time.perf_counter()
    boot = paired_bootstrap(a, b, resamples=10_000, seed=0)
    elapsed = time.perf_counter() - started
    assert boot is not None and boot.resamples == 10_000
    assert elapsed < 1.0


# ---------------------------------------------------------------- kappa and agreement


def test_cohen_kappa_matches_a_worked_example() -> None:
    # 50 items: both yes 20, a yes b no 5, a no b yes 10, both no 15.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    # observed 0.7, chance 0.5 * 0.6 + 0.5 * 0.4 = 0.5, kappa 0.4
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_edges() -> None:
    assert cohen_kappa([True] * 5, [True] * 5) == 1.0
    assert cohen_kappa([1, 2, 3], [1, 2, 3]) == 1.0
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
    with pytest.raises(InvalidInput):
        cohen_kappa([True], [True, False])
    with pytest.raises(InvalidInput):
        cohen_kappa([], [])


def test_agreement_from_twenty_labels_has_kappa() -> None:
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    result = agreement(a, b)
    assert MIN_KAPPA_N == 20
    assert result.kappa == pytest.approx(0.4)
    assert result.text() == "agreed on 35 of 50, Cohen's kappa 0.40 (n = 50)"
    nineteen = agreement(a[:19], b[:19])
    assert nineteen.kappa is None


def test_public_names() -> None:
    for name in stats.__all__:
        assert hasattr(stats, name)

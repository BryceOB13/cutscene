"""Statistics for benchmark results: intervals, exact tests, pass^k, a paired bootstrap and judge agreement.

The unit that supports a claim about editing ability is the task, not the rep.
Reps of one task measure run-to-run noise on that task. Every rule here follows
from that and from how small benchmark cells are:

- A cell with fewer than ``MIN_N_FOR_RATE`` (10) reps prints as a count, "2 of 3",
  with no percentage and no interval. From 10 reps up it prints a percentage
  with a Wilson 95% interval and n beside it.
- Two models on one task are compared with Fisher's exact test on the two by two
  table of passes and failures. With 3 reps each, 3 of 3 against 0 of 3 gives a
  two-sided p of 0.10, so even the most extreme split at that size is "no
  detectable difference at alpha 0.05". A bootstrap is not used for this case:
  resampling 3 of 3 against 0 of 3 returns a difference of exactly 1 every time.
- pass@1 and pass^k are printed only for a suite of at least ``MIN_TASKS`` (8)
  tasks. Below that the functions return ``None``.
- Two models across tasks are compared with a paired bootstrap over shared
  tasks, reps resampled inside each resampled task, again only with 8 or more
  shared tasks. When the interval of the difference contains zero the text says
  "no detectable difference at this n" instead of ranking the two.
- Two judges: raw agreement below ``MIN_KAPPA_N`` (20) shared labels, Cohen's
  kappa from 20 up.

Every function is deterministic. The bootstrap takes a seed, so a report
reproduces exactly. Nothing here reads or writes files.

Error codes: ``invalid_input`` for counts or labels that cannot describe a
result (a negative count, more passes than attempts, label lists of different
lengths, a value that is not a finite number).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from fractions import Fraction

import numpy as np
from pydantic import Field

from cutscene.errors import InvalidInput
from cutscene.schemas.base import Model

__all__ = [
    "MIN_KAPPA_N",
    "MIN_N_FOR_RATE",
    "MIN_TASKS",
    "Agreement",
    "BootstrapResult",
    "Comparison",
    "agreement",
    "cohen_kappa",
    "compare",
    "compare_text",
    "fisher_exact",
    "pass_at_1",
    "pass_hat_k",
    "paired_bootstrap",
    "rate_text",
    "wilson",
]

MIN_N_FOR_RATE = 10
"""Below this many attempts a rate prints as "k of n", with no percentage and no interval."""

MIN_TASKS = 8
"""pass@1, pass^k and the paired bootstrap need at least this many tasks."""

MIN_KAPPA_N = 20
"""Below this many shared labels agreement prints as raw counts, without kappa."""

_Z95 = 1.959963984540054
_CONFIDENCE = 0.95
_BOOTSTRAP_CHUNK = 2_000
_MAX_RESAMPLES = 1_000_000


# ---------------------------------------------------------------- validation


def _check_counts(k: int, n: int, what: str = "") -> None:
    label = f"{what} " if what else ""
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, int)
        or not isinstance(n, int)
    ):
        raise InvalidInput(
            f"{label}counts must be whole numbers, got k={k!r} and n={n!r}",
            fix="pass the number of passing attempts and the number of attempts, for example 2 and 3",
        )
    if n < 0 or k < 0:
        raise InvalidInput(
            f"{label}counts cannot be negative, got {k} of {n}",
            fix="pass counts of 0 or more, for example 2 of 3",
        )
    if k > n:
        raise InvalidInput(
            f"{label}passes ({k}) cannot exceed attempts ({n})",
            fix=f"pass at most {n} passes for {n} attempts",
        )


def _finite(value: object, where: str) -> float:
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (int, float, np.integer, np.floating, np.bool_)
    ):
        raise InvalidInput(
            f"{where} is {value!r}, not a number",
            fix=f"replace {where} with a number such as 1.0 for a pass, 0.0 for a fail, or a count of minutes",
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidInput(
            f"{where} is {value!r}, not a finite number",
            fix=f"replace {where} with a finite number such as 0.0, or leave that rep out",
        )
    return number


# ---------------------------------------------------------------- rates


def wilson(k: int, n: int, *, z: float = _Z95) -> tuple[float, float]:
    """The Wilson score interval for ``k`` passes in ``n`` attempts, as (low, high) shares from 0 to 1.

    The default ``z`` gives a 95% interval. ``wilson(2, 3)`` is about
    (0.208, 0.939) and ``wilson(3, 3)`` about (0.439, 1.0). With ``n`` of 0
    there is no information and the interval is (0.0, 1.0). The low end is
    exactly 0.0 when ``k`` is 0 and the high end exactly 1.0 when ``k`` is ``n``.
    """
    _check_counts(k, n)
    if not math.isfinite(z) or z <= 0:
        raise InvalidInput(f"z must be a positive finite number, got {z!r}", fix="use z=1.96")
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denominator
    low = 0.0 if k == 0 else max(0.0, center - half)
    high = 1.0 if k == n else min(1.0, center + half)
    return (low, high)


def _pct(share: float) -> int:
    """A share from 0 to 1 as a whole percentage, halves rounded up so 0.5% prints as 1%.

    A tolerance of 1e-9 keeps a half that float arithmetic stores just below
    itself (0.145 * 100 is 14.499999999999998) rounding up like every other half.
    """
    return math.floor(share * 100.0 + 0.5 + 1e-9)


def _pct_of(k: int, n: int) -> int:
    """``k`` of ``n`` as a whole percentage, halves rounded up, in exact integer arithmetic."""
    return (200 * k + n) // (2 * n)


def rate_text(k: int, n: int) -> str:
    """A pass rate as people should read it at this n.

    Under ``MIN_N_FOR_RATE`` attempts: ``"2 of 3"``. From 10 up: the percentage
    with its Wilson 95% interval and n, for example
    ``"75% (95% CI 47 to 91%, n = 12)"``.
    """
    _check_counts(k, n)
    if n < MIN_N_FOR_RATE:
        return f"{k} of {n}"
    low, high = wilson(k, n)
    return f"{_pct_of(k, n)}% (95% CI {_pct(low)} to {_pct(high)}%, n = {n})"


# ---------------------------------------------------------------- two rates


def fisher_exact(a_pass: int, a_n: int, b_pass: int, b_n: int) -> float:
    """Two-sided p of Fisher's exact test on the two by two table of passes and failures.

    The p value is the probability, with the margins fixed, of every table
    whose probability is at most the observed table's. It is computed with
    exact integer arithmetic, so ties are found without a tolerance.
    3 of 3 against 0 of 3 gives 0.1. An empty side (``a_n`` or ``b_n`` of 0)
    or a table with no passes or no failures at all gives 1.0.
    """
    _check_counts(a_pass, a_n, "a")
    _check_counts(b_pass, b_n, "b")
    total = a_n + b_n
    passes = a_pass + b_pass
    if a_n == 0 or b_n == 0 or passes == 0 or passes == total:
        return 1.0
    fails = total - passes
    low = max(0, passes - b_n)
    high = min(passes, a_n)
    weights = {x: math.comb(passes, x) * math.comb(fails, a_n - x) for x in range(low, high + 1)}
    observed = weights[a_pass]
    tail = sum(w for w in weights.values() if w <= observed)
    p = Fraction(tail, math.comb(total, a_n))
    return float(min(p, Fraction(1)))


class Comparison(Model):
    """Two pass rates side by side with Fisher's exact test, and the sentence a table prints for them."""

    a: str = Field(description="Label of the first side.", examples=["model a"])
    b: str = Field(description="Label of the second side.", examples=["model b"])
    a_pass: int = Field(ge=0, description="Passing attempts of the first side.", examples=[3])
    a_n: int = Field(ge=0, description="Attempts of the first side.", examples=[3])
    b_pass: int = Field(ge=0, description="Passing attempts of the second side.", examples=[0])
    b_n: int = Field(ge=0, description="Attempts of the second side.", examples=[3])
    p: float = Field(ge=0.0, le=1.0, description="Two-sided Fisher p.", examples=[0.1])
    alpha: float = Field(gt=0.0, lt=1.0, description="Significance level.", examples=[0.05])
    detectable: bool = Field(description="True when p is below alpha.", examples=[False])

    def text(self) -> str:
        """One sentence: either no detectable difference, or which side passed more, with both rates and p."""
        rates = f"{self.a} {rate_text(self.a_pass, self.a_n)}, {self.b} {rate_text(self.b_pass, self.b_n)}"
        p = f"Fisher p {_p_text(self.p)}"
        if not self.detectable:
            return f"no detectable difference at alpha {self.alpha:g} ({rates}; {p})"
        first, second = (self.a, self.b) if self._share_a() > self._share_b() else (self.b, self.a)
        return f"{first} passed more often than {second} at alpha {self.alpha:g} ({rates}; {p})"

    def _share_a(self) -> float:
        return self.a_pass / self.a_n if self.a_n else 0.0

    def _share_b(self) -> float:
        return self.b_pass / self.b_n if self.b_n else 0.0


def _p_text(p: float) -> str:
    if p < 0.001:
        return "< 0.001"
    if p < 0.01:
        return f"= {p:.3f}"
    return f"= {p:.2f}"


def compare(
    a_pass: int,
    a_n: int,
    b_pass: int,
    b_n: int,
    *,
    alpha: float = 0.05,
    a: str = "a",
    b: str = "b",
) -> Comparison:
    """Compare two pass rates on one task with Fisher's exact test, with labels for the sentence."""
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise InvalidInput(f"alpha must be between 0 and 1, got {alpha!r}", fix="use alpha=0.05")
    p = fisher_exact(a_pass, a_n, b_pass, b_n)
    return Comparison(
        a=a,
        b=b,
        a_pass=a_pass,
        a_n=a_n,
        b_pass=b_pass,
        b_n=b_n,
        p=p,
        alpha=alpha,
        detectable=p < alpha,
    )


def compare_text(a_pass: int, a_n: int, b_pass: int, b_n: int, *, alpha: float = 0.05) -> str:
    """The sentence for two pass rates on one task, from Fisher's exact test.

    ``compare_text(3, 3, 0, 3)`` is "no detectable difference at alpha 0.05
    (a 3 of 3, b 0 of 3; Fisher p = 0.10)". Use :func:`compare` to put model
    names in place of "a" and "b".
    """
    return compare(a_pass, a_n, b_pass, b_n, alpha=alpha).text()


# ---------------------------------------------------------------- across tasks


def _task_reps(per_task: Mapping[str, Sequence[bool]]) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for task in sorted(per_task):
        reps = list(per_task[task])
        for index, value in enumerate(reps):
            if not isinstance(value, (bool, np.bool_)):
                raise InvalidInput(
                    f"rep {index + 1} of task {task!r} is {value!r}, not true or false",
                    fix="pass one true or false per rep: true when the rep passed every hard check",
                )
        if reps:
            out[task] = [bool(value) for value in reps]
    return out


def pass_at_1(per_task: Mapping[str, Sequence[bool]]) -> float | None:
    """pass@1: the mean over tasks of each task's share of passing reps.

    Each task weighs the same whatever its rep count. Tasks with no reps are
    left out. Returns ``None`` with fewer than ``MIN_TASKS`` tasks, because a
    suite that small does not support a claim across tasks.
    """
    tasks = _task_reps(per_task)
    if len(tasks) < MIN_TASKS:
        return None
    return float(sum(sum(reps) / len(reps) for reps in tasks.values()) / len(tasks))


def pass_hat_k(per_task: Mapping[str, Sequence[bool]], k: int) -> float | None:
    """pass^k: the share of tasks where k reps all pass every hard check.

    A task with exactly ``k`` reps counts 1 when all of them passed and 0
    otherwise. A task with ``n`` reps above ``k`` and ``c`` passes counts
    C(c, k) / C(n, k), the chance that ``k`` reps drawn from its ``n`` all
    passed, which is the unbiased estimate from more reps than ``k``. A task
    with fewer than ``k`` reps cannot say anything about ``k`` and is left out.
    Returns ``None`` when fewer than ``MIN_TASKS`` tasks remain.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise InvalidInput(f"k must be a whole number of 1 or more, got {k!r}", fix="use k=3")
    tasks = {task: reps for task, reps in _task_reps(per_task).items() if len(reps) >= k}
    if len(tasks) < MIN_TASKS:
        return None
    total = Fraction(0)
    for reps in tasks.values():
        total += Fraction(math.comb(sum(reps), k), math.comb(len(reps), k))
    return float(total / len(tasks))


class BootstrapResult(Model):
    """The difference a minus b across shared tasks, with its 95% paired bootstrap interval."""

    diff: float = Field(
        description="Observed difference: the mean over shared tasks of a's rep mean minus b's.",
        examples=[0.125],
    )
    low: float = Field(description="Low end of the 95% percentile interval.", examples=[-0.05])
    high: float = Field(description="High end of the 95% percentile interval.", examples=[0.3])
    n_tasks: int = Field(ge=1, description="Shared tasks resampled.", examples=[12])
    resamples: int = Field(ge=1, description="Bootstrap resamples drawn.", examples=[10000])
    seed: int = Field(description="Seed of the random generator.", examples=[0])

    @property
    def detectable(self) -> bool:
        """True when the interval excludes zero."""
        return self.low > 0.0 or self.high < 0.0

    def text(self, *, a: str = "a", b: str = "b", percent: bool = False, digits: int = 3) -> str:
        """One sentence for a table cell.

        It says "no detectable difference at this n" when the interval contains
        zero, and otherwise which side is higher and by how much. With
        ``percent`` the values are shares and print as percentage points.
        """
        if percent:
            unit = " points"

            def fmt(v: float) -> str:
                return f"{v * 100.0:+.1f}"
        else:
            unit = ""

            def fmt(v: float) -> str:
                return f"{v:+.{digits}g}" if v else "0"

        span = (
            f"{a} minus {b} {fmt(self.diff)}{unit}, 95% CI {fmt(self.low)} to {fmt(self.high)}{unit}, "
            f"{self.n_tasks} shared tasks, {self.resamples} resamples"
        )
        if not self.detectable:
            return f"no detectable difference at this n ({span})"
        higher, lower = (a, b) if self.low > 0.0 else (b, a)
        return f"{higher} higher than {lower} ({span})"


def _values(task: str, side: str, reps: Sequence[float]) -> list[float]:
    return [_finite(value, f"{side}[{task!r}] rep {index + 1}") for index, value in enumerate(reps)]


def paired_bootstrap(
    a: Mapping[str, Sequence[float]],
    b: Mapping[str, Sequence[float]],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapResult | None:
    """Paired bootstrap of a minus b over the tasks both sides ran, reps nested.

    ``a`` and ``b`` map a task id to that side's per-rep values: 1.0 and 0.0
    (or true and false) for pass rate, or minutes, or dollars. Only tasks with
    at least one rep on both sides are used, in sorted order, so the input's
    order never changes the answer. Returns ``None`` with fewer than
    ``MIN_TASKS`` shared tasks.

    Each resample draws the shared tasks with replacement, then for every
    drawn task draws a's reps and b's reps with replacement from that task's
    own reps, and takes the mean over drawn tasks of (a's rep mean minus b's).
    The interval is the 2.5th and 97.5th percentile of those differences. The
    random generator is numpy's PCG64 seeded with ``seed``, so the same input
    and seed give the same interval.
    """
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise InvalidInput(
            f"resamples must be a whole number of 1 or more, got {resamples!r}",
            fix="use resamples=10000",
        )
    if resamples > _MAX_RESAMPLES:
        raise InvalidInput(
            f"resamples is {resamples}, above the limit of {_MAX_RESAMPLES}",
            fix="use resamples=10000",
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidInput(
            f"seed must be a whole number of 0 or more, got {seed!r}",
            fix="use seed=0, and keep the same seed so a report reproduces",
        )
    shared = sorted(task for task in set(a) & set(b) if len(a[task]) and len(b[task]))
    if len(shared) < MIN_TASKS:
        return None
    a_rows = [_values(task, "a", a[task]) for task in shared]
    b_rows = [_values(task, "b", b[task]) for task in shared]
    observed = float(
        np.mean([np.mean(ra) - np.mean(rb) for ra, rb in zip(a_rows, b_rows, strict=True)])
    )

    rng = np.random.default_rng(seed)
    a_vals, a_n = _padded(a_rows)
    b_vals, b_n = _padded(b_rows)
    n_tasks = len(shared)
    diffs = np.empty(resamples, dtype=np.float64)
    done = 0
    while done < resamples:
        size = min(_BOOTSTRAP_CHUNK, resamples - done)
        picks = rng.integers(0, n_tasks, size=(size, n_tasks))
        mean_a = _nested_means(rng, a_vals, a_n, picks)
        mean_b = _nested_means(rng, b_vals, b_n, picks)
        diffs[done : done + size] = (mean_a - mean_b).mean(axis=1)
        done += size
    tail = (1.0 - _CONFIDENCE) / 2.0
    low, high = np.quantile(diffs, [tail, 1.0 - tail])
    # A difference that is the same in every resample (identical constant
    # sides) must give an interval of exactly that value, not one off by the
    # last bit of a float sum.
    if np.all(diffs == diffs[0]):
        low = high = diffs[0]
    return BootstrapResult(
        diff=_clean(observed),
        low=_clean(float(low)),
        high=_clean(float(high)),
        n_tasks=n_tasks,
        resamples=resamples,
        seed=seed,
    )


def _clean(value: float) -> float:
    """Round away float noise below 1e-12 so a zero difference prints and compares as zero."""
    rounded = round(value, 12)
    return 0.0 if rounded == 0 else rounded


def _padded(rows: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    width = max(len(row) for row in rows)
    values = np.zeros((len(rows), width), dtype=np.float64)
    counts = np.empty(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        values[index, : len(row)] = row
        counts[index] = len(row)
    return values, counts


def _nested_means(
    rng: np.random.Generator, values: np.ndarray, counts: np.ndarray, picks: np.ndarray
) -> np.ndarray:
    """For each drawn task, the mean of its reps drawn with replacement; shape (resamples, tasks)."""
    n = counts[picks]  # (size, tasks)
    width = values.shape[1]
    draws = (rng.random((*picks.shape, width)) * n[..., None]).astype(np.int64)
    # Index the padded table as one flat array: row * width + rep.
    draws += (picks * width)[..., None]
    gathered = np.take(values.ravel(), draws)
    if counts.min() != width:
        # Tasks with fewer reps than the widest one: drop the padding slots.
        gathered *= np.arange(width) < n[..., None]
    result: np.ndarray = gathered.sum(axis=2) / n
    return result


# ---------------------------------------------------------------- judges


def _check_labels(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise InvalidInput(
            f"the two judges gave {len(a)} and {len(b)} labels; agreement needs one pair per item",
            fix="pass both judges' labels for the same items in the same order",
        )
    if not a:
        raise InvalidInput(
            "no labels were given",
            fix="pass at least one label from each judge, for example [True] and [True]",
        )


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two judges' labels on the same items, in the same order.

    Kappa is (observed agreement minus chance agreement) over (1 minus chance
    agreement), with chance taken from each judge's own label shares. When
    both judges used one and the same label for every item, chance agreement
    is 1 and the formula is undefined; agreement is then complete and the
    function returns 1.0. Use :func:`agreement` for what a report prints,
    which withholds kappa below ``MIN_KAPPA_N`` items.
    """
    _check_labels(a, b)
    n = len(a)
    observed = Fraction(sum(1 for x, y in zip(a, b, strict=True) if x == y), n)
    count_a = Counter(a)
    count_b = Counter(b)
    chance = Fraction(sum(count_a[label] * count_b[label] for label in count_a), n * n)
    if chance == 1:
        return 1.0
    return float((observed - chance) / (1 - chance))


class Agreement(Model):
    """How often two judges agreed, with kappa only when there are enough shared labels."""

    agreed: int = Field(ge=0, description="Items both judges labeled the same.", examples=[14])
    n: int = Field(ge=1, description="Items both judges labeled.", examples=[18])
    kappa: float | None = Field(
        default=None,
        description="Cohen's kappa. None below MIN_KAPPA_N items.",
        examples=[0.62],
    )

    def text(self) -> str:
        """``"agreed on 14 of 18"``, with kappa added from 20 items up."""
        base = f"agreed on {self.agreed} of {self.n}"
        if self.kappa is None:
            return base
        return f"{base}, Cohen's kappa {self.kappa:.2f} (n = {self.n})"


def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> Agreement:
    """Raw agreement between two judges, and Cohen's kappa when they share ``MIN_KAPPA_N`` or more labels."""
    _check_labels(a, b)
    agreed = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    kappa = cohen_kappa(a, b) if len(a) >= MIN_KAPPA_N else None
    return Agreement(agreed=agreed, n=len(a), kappa=kappa)

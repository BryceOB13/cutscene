"""Benchmark reports: the scoreboard, tokens by type, profiles, pools and batches, and token ratios.

``write_report`` turns ``results/1`` records into the files a reader opens:

- ``scoreboard.md`` and ``scoreboard.csv``: one row per model, task, arm and
  profile, printed per family (talking-head, aesthetic) and then overall.
- ``runs.csv``: one row per attempt (S1's ``write_runs_csv``).
- ``failures.md``: every attempt that did not pass, with its failed hard checks.
- ``cost.md``: tokens by type for the scoreboard's rows, cache writes split by
  lifetime, and how past estimates compared with what the runs used.
- ``readme_table.md``: the table the README carries.
- ``profiles.md``: quality and tokens per profile side by side.
- ``pools.md``, ``dial.svg`` and ``batch.svg``: tokens against the size of the
  footage pool and against the number of outputs per run.

Definitions (TOKEN_EFFICIENCY.md section 3.1). A finished edit is an attempt
that ended on its own (outcome ``finished``) with its deliverables present
(output hashes or a check report). A passing edit is a finished, scored edit
whose hard checks pass in the harness's rerun (``RunRecord.passed``). Tokens
per finished edit is the finished attempts' total tokens divided by their
number, printed with the median, the range and n. Tokens per passing edit is
the total tokens of every attempt in the cell that was not an outage, failed
and capped ones included, divided by the passing edits (M9's ``cost_rows``),
or "n/a (0 of k)". Tokens per would-post edit divides the same total by the
edits a blind judge would post. Uncached tokens are total minus cache reads;
the cached share is cache reads over total.

Rules every table follows. A cell under 10 runs prints counts through
``stats.rate_text``. Rows are grouped by vendor and sorted by list dollars
per passing edit inside a task; no column ranks tokens across vendors. An
empty plan-share cell reads "not measurable", never 0. Every table names its
check set as ``name@version`` with the first 8 characters of its hash, and
the raw arm's label where the variant is ``raw``. Profiles print as
"lean (token_min)" and variants as "variant lean".

Token comparisons (TOKEN_EFFICIENCY.md section 4.7). ``token_ratio`` works on
log totals with a cell-means model, pools the within-cell standard deviation
over every cell of both sides, and returns the ratio of geometric means with
a two-sided t interval on the pooled degrees of freedom. ``permutation_p`` is
the repeat check: it shuffles arm labels inside each stratum.

Run-record fields that ``results/1`` does not carry yet (docs/internals/contracts.md section
8.0 item 7) are read through :func:`record_field`, which takes the field and
falls back to ``record.extra``.

Error codes: ``invalid_input`` (no records, or token totals that cannot give
a ratio).
"""

from __future__ import annotations

import csv
import importlib
import io
import math
import os
import random
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from pydantic import Field

from cutscene.bench import stats
from cutscene.bench.results import cells, latest_attempts, write_runs_csv
from cutscene.errors import InvalidInput
from cutscene.schemas.base import Model
from cutscene.schemas.cost import TokenCounts
from cutscene.schemas.results import RunRecord
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "FAMILY_TITLES",
    "PROFILE_ORDER",
    "ReportFiles",
    "TokenRatio",
    "arm_label",
    "check_set_line",
    "is_finished",
    "permutation_p",
    "profile_label",
    "record_field",
    "token_ratio",
    "tokens_at_prefix",
    "vendor_of",
    "would_post_counts",
    "write_report",
]

FAMILY_TITLES: dict[str, str] = {"talking_head": "Talking-head", "aesthetic": "Aesthetic"}
"""Families in the order the scoreboard prints them, with their headings."""

PROFILE_ORDER: tuple[str, ...] = ("quality_max", "token_min", "token_max")
"""Profiles in the order every profile table prints them."""

RAW_ARM_LABEL = "raw arm: agent + shell + ffmpeg"
"""The label every table carries where a row's variant is ``raw``."""

TOKENIZER_NOTE = (
    "Claude 4.7 and later count about 30% more tokens than earlier Claude models for the same "
    "text, so token counts are compared inside one model only."
)
INPUT_FIELDS_NOTE = (
    "Claude's input tokens exclude cache reads and cache writes; Codex's input tokens include "
    "cached input. Totals here are fresh input + cache read + cache write + output."
)
PREFIX_RULE = (
    "tokens at another prefix P = total + (P - first-request input) x requests; it holds turns "
    "and caching fixed, so it is expected, not measured"
)
PERMUTATION_RESAMPLES = 10_000
"""Random arrangements drawn when the exact count of arrangements is larger than this."""

_SHORT_PROFILE = {"token_min": "lean", "quality_max": "quality", "token_max": "max"}
_VENDOR_BY_HARNESS = {"claude-code": "Claude Code", "codex": "Codex"}
_CAPPED = frozenset({"timeout", "turn_limit", "token_limit"})


# ---------------------------------------------------------------- record helpers


def record_field(record: RunRecord, name: str, default: Any = None) -> Any:
    """A run-record field, falling back to ``record.extra[name]`` for fields ``results/1`` does not have yet.

    docs/internals/contracts.md section 8.0: a field B1 cannot write yet goes under
    ``record.extra``; B2 reads the field first and ``extra`` second. A field
    that exists but holds None also falls back to ``extra``.
    """
    if name in RunRecord.model_fields:
        value = getattr(record, name)
        if value is not None:
            return value
    extra = record.extra if isinstance(record.extra, dict) else {}
    value = extra.get(name)
    return default if value is None else value


def _number(record: RunRecord, name: str) -> float | None:
    value = record_field(record, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def profile_label(profile: str) -> str:
    """A profile as every report prints it: "lean (token_min)".

    Uses T1's ``cutscene.profiles.label``; when that module is not in the
    build, the same text is built from the three canonical names.
    """
    try:
        module = importlib.import_module("cutscene.profiles")
    except ImportError:
        short = _SHORT_PROFILE.get(profile, profile)
        return f"{short} ({profile})"
    return str(module.label(profile))


def vendor_of(record: RunRecord) -> str:
    """The vendor group a row prints in: the agent CLI, or "baseline" for the oracle, mock and other non-model arms."""
    return _VENDOR_BY_HARNESS.get(record.harness, "baseline")


def guide_on(record: RunRecord) -> bool:
    """True when the handoff carried the agent guide (``guide_sha256`` set)."""
    return bool(record_field(record, "guide_sha256"))


def arm_label(variant: str, guide: bool | None = None) -> str:
    """An arm as tables print it: "variant raw (raw arm: agent + shell + ffmpeg), guide off"."""
    text = f"variant {variant}"
    if variant == "raw":
        text += f" ({RAW_ARM_LABEL})"
    if guide is not None:
        text += f", guide {'on' if guide else 'off'}"
    return text


def is_finished(record: RunRecord) -> bool:
    """A finished edit: outcome ``finished`` with its deliverables present (output hashes or a check report)."""
    return record.outcome == "finished" and (bool(record.outputs) or record.checks_total > 0)


def would_post_counts(record: RunRecord) -> tuple[int, int]:
    """``(outputs a judge would post, outputs reviewed)`` from the record's blind reviews.

    Reviews of a duplicate showing (``duplicate_of`` set) do not count. For a
    single-output run every answer is about the one output, and it counts as
    would-post when more than half of the answers say yes. For a batch run
    (``outputs_planned`` above 1) each blind code is one output and is
    decided the same way.
    """
    answers: dict[str, list[bool]] = {}
    batch = (_number(record, "outputs_planned") or 1) > 1
    for review in record.reviews:
        if review.would_post is None or review.duplicate_of:
            continue
        key = (review.blind_code or "") if batch else ""
        answers.setdefault(key, []).append(review.would_post)
    yes = sum(1 for given in answers.values() if 2 * sum(given) > len(given))
    return yes, len(answers)


def check_set_line(records: Iterable[RunRecord]) -> str:
    """The check sets a table's rows were scored with: "house@1 (2a3b4c5d)", the raw arm's label where it applies."""
    sets = sorted(
        {
            f"{r.check_set.label} ({r.check_set.sha256[:8]})"
            + (f", origin {r.check_set.origin}" if r.check_set.origin else "")
            for r in records
            if r.check_set is not None
        }
    )
    raw = any(r.variant == "raw" for r in records)
    text = "Check set: " + ("; ".join(sets) if sets else "none recorded") + "."
    if raw:
        text += f" Rows with variant raw are the {RAW_ARM_LABEL}."
    return text


def tokens_at_prefix(record: RunRecord, prefix_tokens: int) -> int | None:
    """Total tokens had the session started at ``prefix_tokens``: total + (P - first request input) x requests.

    None when the record lacks ``requests`` or ``first_request_input_tokens``.
    The figure holds turns and caching fixed, so reports label it expected.
    """
    requests = _number(record, "requests")
    first = _number(record, "first_request_input_tokens")
    if requests is None or first is None:
        return None
    return int(round(record.tokens.total + (prefix_tokens - first) * requests))


# ---------------------------------------------------------------- the t distribution


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (tiny if abs(d) < tiny else d)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (tiny if abs(d) < tiny else d)
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (tiny if abs(d) < tiny else d)
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        step = d * c
        h *= step
        if abs(step - 1.0) < 3e-16:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: int) -> float:
    tail = 0.5 * _ibeta(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: int) -> float:
    """The ``p`` quantile of Student's t with ``df`` degrees of freedom, for p in (0.5, 1), by bisection."""
    low, high = 0.0, 1.0
    while _t_cdf(high, df) < p:
        high *= 2.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if _t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


# ---------------------------------------------------------------- token ratios


class TokenRatio(Model):
    """The ratio of two arms' geometric mean total tokens, with its 95% t interval."""

    ratio: float = Field(description="Geometric mean of side a over geometric mean of side b.")
    low: float = Field(description="Lower end of the two-sided interval.")
    high: float = Field(description="Upper end of the two-sided interval.")
    df: int = Field(ge=1, description="Pooled degrees of freedom: runs minus cells.")
    s: float = Field(ge=0.0, description="Pooled within-cell standard deviation of log totals.")
    n_a: int = Field(ge=1, description="Runs on side a.")
    n_b: int = Field(ge=1, description="Runs on side b.")
    detectable: bool = Field(description="False when the interval includes 1.")
    requests_a: float | None = Field(default=None, description="Median requests per run, side a.")
    requests_b: float | None = Field(default=None, description="Median requests per run, side b.")
    first_request_a: float | None = Field(
        default=None, description="Median first-request input tokens, side a."
    )
    first_request_b: float | None = Field(
        default=None, description="Median first-request input tokens, side b."
    )

    def text(self, *, a: str, b: str) -> str:
        """One line: "0.36 (0.30 to 0.43), 6 runs against 6, ...", or "no detectable difference at this n: ..."."""
        core = (
            f"{a} over {b} {self.ratio:.2f} ({self.low:.2f} to {self.high:.2f}), "
            f"{self.n_a} runs against {self.n_b}"
        )
        behind = (
            f"median requests {_plain(self.requests_a)} against {_plain(self.requests_b)}, "
            f"median first-request input {_tok(self.first_request_a)} against "
            f"{_tok(self.first_request_b)}"
        )
        if not self.detectable:
            return f"no detectable difference at this n: {core}; {behind}"
        return f"{core}; {behind}"


def _log_cells(side: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    out: list[list[float]] = []
    for cell in side:
        values: list[float] = []
        for value in cell:
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise InvalidInput(
                    f"side {name} holds a total of {value!r}; token totals must be positive numbers",
                    fix="leave out runs with no tokens (outages, crashes before the first request)",
                )
            values.append(math.log(number))
        if values:
            out.append(values)
    if not out:
        raise InvalidInput(
            f"side {name} has no runs", fix="give each side at least one cell of runs"
        )
    return out


def token_ratio(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], *, alpha: float = 0.05
) -> TokenRatio:
    """Ratio of geometric means of run totals, side a over side b, with a two-sided t interval.

    Each side is a list of cells, each cell the run totals of one stratum (a
    model and guide setting, say). Each side's estimate is the mean of its
    cell means of log totals; s pools the within-cell variation over every
    cell of both sides, with the runs minus the cells as degrees of freedom.
    Totals of 0.5M, 1M and 2M against 1M, 2M and 4M give 0.500 with an
    interval of 0.104 to 2.407, which includes 1, so ``detectable`` is false.
    Raises ``InvalidInput`` when no cell has two runs (no degrees of freedom).
    """
    if not 0.0 < alpha < 1.0:
        raise InvalidInput(f"alpha must be between 0 and 1, got {alpha!r}", fix="use alpha=0.05")
    la = _log_cells(a, "a")
    lb = _log_cells(b, "b")
    every = la + lb
    runs = sum(len(c) for c in every)
    df = runs - len(every)
    if df < 1:
        raise InvalidInput(
            "a token ratio needs at least one cell with two or more runs",
            fix="run a second repetition of one cell",
        )
    ss = sum(sum((v - statistics.fmean(c)) ** 2 for v in c) for c in every)
    s = math.sqrt(ss / df)
    mean_a = statistics.fmean(statistics.fmean(c) for c in la)
    mean_b = statistics.fmean(statistics.fmean(c) for c in lb)
    var_a = sum(1.0 / len(c) for c in la) / len(la) ** 2
    var_b = sum(1.0 / len(c) for c in lb) / len(lb) ** 2
    half = t_quantile(1.0 - alpha / 2.0, df) * s * math.sqrt(var_a + var_b)
    diff = mean_a - mean_b
    low, high = math.exp(diff - half), math.exp(diff + half)
    return TokenRatio(
        ratio=round(math.exp(diff), 6),
        low=round(low, 6),
        high=round(high, 6),
        df=df,
        s=round(s, 6),
        n_a=sum(len(c) for c in la),
        n_b=sum(len(c) for c in lb),
        detectable=not (low <= 1.0 <= high),
    )


def _statistic(groups: Sequence[tuple[Sequence[float], Sequence[float]]]) -> float:
    return sum(statistics.fmean(x) - statistics.fmean(y) for x, y in groups)


def permutation_p(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], *, seed: int = 0
) -> float | None:
    """Two-sided permutation p for side a against side b, shuffling arm labels inside each stratum.

    Stratum i holds the runs of ``a[i]`` and ``b[i]``. The statistic is the
    sum over strata of the difference in mean log totals. When the strata
    allow at most ``PERMUTATION_RESAMPLES`` arrangements they are all counted
    exactly; otherwise that many are drawn with ``seed``. Returns None when
    there are fewer than 40 arrangements, since the smallest two-sided p is
    then at least 0.05: 3 runs against 3 alone has 20 arrangements and a
    smallest p of 0.10.
    """
    if len(a) != len(b):
        raise InvalidInput(
            f"permutation_p needs one cell per stratum on each side, got {len(a)} and {len(b)}",
            fix="pair the cells of the two sides stratum by stratum",
        )
    la = [_log_cells([cell], "a")[0] if cell else [] for cell in a]
    lb = [_log_cells([cell], "b")[0] if cell else [] for cell in b]
    strata = [(x, y) for x, y in zip(la, lb, strict=True) if x and y]
    if not strata:
        return None
    count = 1
    for x, y in strata:
        count *= math.comb(len(x) + len(y), len(x))
    if count < 40:
        return None
    observed = abs(_statistic(strata))
    tolerance = 1e-9 * max(1.0, observed)
    if count <= PERMUTATION_RESAMPLES:
        options = []
        for x, y in strata:
            pooled = list(x) + list(y)
            options.append(
                [
                    (
                        [pooled[i] for i in chosen],
                        [pooled[i] for i in range(len(pooled)) if i not in chosen],
                    )
                    for chosen in (set(c) for c in combinations(range(len(pooled)), len(x)))
                ]
            )
        hits = 0
        total = 0
        for arrangement in _product(options):
            total += 1
            if abs(_statistic(arrangement)) >= observed - tolerance:
                hits += 1
        return hits / total
    rng = random.Random(seed)
    hits = 0
    for _ in range(PERMUTATION_RESAMPLES):
        drawn = []
        for x, y in strata:
            pooled = list(x) + list(y)
            rng.shuffle(pooled)
            drawn.append((pooled[: len(x)], pooled[len(x) :]))
        if abs(_statistic(drawn)) >= observed - tolerance:
            hits += 1
    return (hits + 1) / (PERMUTATION_RESAMPLES + 1)


def _product(options: Sequence[Sequence[Any]]) -> Iterable[list[Any]]:
    if not options:
        yield []
        return
    for head in options[0]:
        for rest in _product(options[1:]):
            yield [head, *rest]


# ---------------------------------------------------------------- formatting


def _tok(value: float | None) -> str:
    if value is None:
        return "n/a"
    v = float(value)
    if abs(v) >= 1e6:
        return f"{v / 1e6:.2f}M"
    if abs(v) >= 1e4:
        return f"{v / 1e3:.0f}k"
    if abs(v) >= 1e3:
        return f"{v / 1e3:.1f}k"
    return f"{v:.0f}"


def _plain(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.{digits}f}"


def _usd(value: float | None) -> str:
    return "n/a (unpriced)" if value is None else f"${value:,.2f}"


def _share(part: float, whole: float) -> str:
    return "n/a" if whole <= 0 else f"{100.0 * part / whole:.1f}%"


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _cell_text(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell_text(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, path)
    return path


# ---------------------------------------------------------------- one row of a table


@dataclass
class _Row:
    """The figures of one table row, computed once from its records."""

    records: list[RunRecord]
    reps: int = 0
    passed: int = 0
    attempts: int = 0
    outages: int = 0
    rate_text: str = "0 of 0"
    spent_tokens: int = 0
    finished: list[RunRecord] = field(default_factory=list)
    reps_records: list[RunRecord] = field(default_factory=list)
    per_passing: float | None = None
    usd_per_passing: float | None = None
    usd_text: str = "n/a"
    minutes_per_passing: float | None = None
    plan_share: float | None = None
    would_post: int = 0
    reviewed: int = 0

    @property
    def per_finished(self) -> float | None:
        if not self.finished:
            return None
        return sum(r.tokens.total for r in self.finished) / len(self.finished)

    @property
    def finished_totals(self) -> list[int]:
        return [r.tokens.total for r in self.finished]

    @property
    def cached_share_text(self) -> str:
        total = sum(r.tokens.total for r in self.finished)
        return _share(sum(r.tokens.cache_read for r in self.finished), total)

    @property
    def uncached_per_finished(self) -> float | None:
        if not self.finished:
            return None
        return sum(r.tokens.uncached for r in self.finished) / len(self.finished)

    @property
    def usd_per_finished(self) -> float | None:
        prices = [r.list_usd for r in self.finished]
        if not prices or any(p is None for p in prices):
            return None
        return sum(float(p or 0.0) for p in prices) / len(prices)

    def median_of(self, name: str) -> float | None:
        return _median([v for v in (_number(r, name) for r in self.reps_records) if v is not None])

    @property
    def images(self) -> float | None:
        values = []
        for r in self.reps_records:
            if r.handed is not None and (r.handed.image_tokens or r.handed.sheets):
                values.append(float(r.handed.image_tokens))
            elif r.tokens.image is not None:
                values.append(float(r.tokens.image))
        return _median(values)

    @property
    def turns(self) -> float | None:
        return _median([float(r.turns) for r in self.reps_records if r.turns is not None])

    @property
    def minutes(self) -> float | None:
        return _median([r.wall_minutes for r in self.reps_records])

    @property
    def credits(self) -> float | None:
        values = [v for v in (_number(r, "codex_credits") for r in self.records) if v is not None]
        return statistics.fmean(values) if values else None

    def finished_text(self) -> str:
        if not self.finished:
            return f"n/a (0 of {self.attempts - self.outages} finished)"
        return f"{_tok(self.per_finished)} ({self.cached_share_text})"

    def spread_text(self) -> str:
        totals = self.finished_totals
        if not totals:
            return "n/a"
        return (
            f"median {_tok(_median(totals))}, {_tok(min(totals))} to {_tok(max(totals))}, "
            f"n = {len(totals)}"
        )

    def passing_text(self) -> str:
        if self.passed == 0 or self.per_passing is None:
            return f"n/a (0 of {self.attempts - self.outages})"
        return _tok(self.per_passing)

    def would_post_text(self) -> str:
        if self.reviewed == 0:
            return "not reviewed"
        text = stats.rate_text(self.would_post, self.reviewed)
        if self.reviewed != self.reps:
            text += f" ({self.reviewed} of {self.reps} reviewed)"
        return text

    def per_would_post_text(self) -> str:
        if self.reviewed == 0:
            return "not reviewed"
        if self.would_post == 0:
            return f"n/a (0 of {self.reviewed})"
        return _tok(self.spent_tokens / self.would_post)

    def usd_finished_passing_text(self) -> str:
        finished = _usd(self.usd_per_finished) if self.finished else "n/a"
        return f"{finished}, {self.usd_text}"

    def plan_text(self) -> str:
        if self.plan_share is not None:
            window = {str(w) for w in (record_field(r, "plan_window") for r in self.records) if w}
            where = f" of the {', '.join(sorted(window))} window" if window else ""
            return f"{self.plan_share:.1f} points{where}"
        text = "not measurable"
        credits = self.credits
        if credits is not None:
            text += f"; {credits:,.2f} credits (computed from published rates)"
        return text

    def outcome_text(self, name: str) -> str:
        found = [
            [o for o in r.checks if o.name == name and o.ok is not None] for r in self.reps_records
        ]
        rows = [outs for outs in found if outs]
        if not rows:
            return "n/a"
        ok = sum(1 for outs in rows if all(o.ok for o in outs))
        soft = all(not o.hard for outs in rows for o in outs)
        return stats.rate_text(ok, len(rows)) + (" (soft)" if soft else "")

    def prefix_text(self, prefix: int) -> str:
        values = [tokens_at_prefix(r, prefix) for r in self.finished]
        if not values or any(v is None for v in values):
            return "n/a"
        return _tok(sum(v or 0 for v in values) / len(values)) + " (expected)"


def _row(records: Sequence[RunRecord]) -> _Row:
    """Compute one row: S1's ``cells`` for the pass count, M9's ``cost_rows`` for per-passing figures."""
    from cutscene.cost.ledger import cost_rows

    recs = list(records)
    cell = next(iter(cells(recs, by=("model",)).values())) if recs else None
    cost = cost_rows(recs, by=("model",))[0] if recs else None
    reps = latest_attempts(r for r in recs if r.outcome != "aborted_outage" and r.scored)
    row = _Row(records=recs, reps_records=reps)
    if cell is not None:
        row.reps, row.passed, row.outages, row.rate_text = (
            cell.reps,
            cell.passed,
            cell.outages,
            cell.rate_text,
        )
    if cost is not None:
        row.attempts = cost.attempts
        row.spent_tokens = cost.tokens.total
        row.per_passing = cost.tokens_per_passing_edit
        row.usd_per_passing = cost.usd_per_passing_edit
        row.usd_text = cost.usd_text()
        row.minutes_per_passing = cost.minutes_per_passing_edit
        row.plan_share = cost.plan_share_pct
    if row.reps == 0:
        parts = []
        if row.outages:
            parts.append(f"{row.outages} outage{'s' if row.outages != 1 else ''}")
        unscored = cell.unscored if cell is not None else 0
        if unscored:
            parts.append(f"{unscored} unscored")
        row.rate_text = "no scored run" + (f" ({', '.join(parts)})" if parts else "")
    row.finished = [r for r in reps if is_finished(r)]
    for r in reps:
        yes, seen = would_post_counts(r)
        if seen:
            row.reviewed += 1
            row.would_post += 1 if yes else 0
    return row


# ---------------------------------------------------------------- grouping


def _profile_rank(profile: str) -> int:
    return PROFILE_ORDER.index(profile) if profile in PROFILE_ORDER else len(PROFILE_ORDER)


_ROW_FIELDS = ("task", "vendor", "harness", "model", "variant", "guide", "profile")


def _row_key(record: RunRecord, fields: Sequence[str] = _ROW_FIELDS) -> tuple[str, ...]:
    values: dict[str, str] = {
        "family": record.family or "",
        "task": record.task,
        "vendor": vendor_of(record),
        "harness": record.harness,
        "model": record.model,
        "variant": record.variant,
        "guide": "on" if guide_on(record) else "off",
        "profile": record.profile,
    }
    return tuple(values[f] for f in fields)


def _group(
    records: Iterable[RunRecord], fields: Sequence[str] = _ROW_FIELDS
) -> dict[tuple[str, ...], list[RunRecord]]:
    groups: dict[tuple[str, ...], list[RunRecord]] = {}
    for record in records:
        groups.setdefault(_row_key(record, fields), []).append(record)
    return groups


def _sorted_rows(
    groups: Mapping[tuple[str, ...], list[RunRecord]], fields: Sequence[str]
) -> list[tuple[tuple[str, ...], _Row]]:
    """Rows grouped by task and vendor, sorted by list dollars per passing edit inside each group."""
    rows = [(key, _row(recs)) for key, recs in groups.items()]
    pos = {f: i for i, f in enumerate(fields)}

    def order(item: tuple[tuple[str, ...], _Row]) -> tuple[Any, ...]:
        key, row = item
        task = key[pos["task"]] if "task" in pos else ""
        vendor = key[pos["vendor"]] if "vendor" in pos else ""
        usd = row.usd_per_passing
        return (
            task,
            vendor == "baseline",
            vendor,
            usd is None,
            usd if usd is not None else 0.0,
            key[pos["model"]] if "model" in pos else "",
            key[pos["variant"]] if "variant" in pos else "",
            key[pos["guide"]] if "guide" in pos else "",
            _profile_rank(key[pos["profile"]]) if "profile" in pos else 0,
        )

    return sorted(rows, key=order)


# ---------------------------------------------------------------- footnotes


def _snapshot_notes(records: Sequence[RunRecord]) -> list[str]:
    from cutscene.cost.prices import load_snapshot

    notes: list[str] = []
    ids = sorted({r.price_snapshot for r in records if r.price_snapshot})
    if ids:
        notes.append(
            "List dollars come from the price snapshot "
            + ", ".join(ids)
            + "; a plan run's dollars are an API-equivalent figure."
        )
    else:
        notes.append("No run names a price snapshot, so no dollars are printed.")
    multipliers: list[str] = []
    for snapshot_id in ids:
        try:
            snapshot = load_snapshot(snapshot_id)
        except Exception:  # an unknown or unreadable snapshot only drops the multiplier note
            continue
        for model in sorted({r.model for r in records if r.price_snapshot == snapshot_id}):
            entry = snapshot.find(model)
            if entry is None or not entry.input:
                continue
            parts = []
            if entry.cache_read is not None:
                parts.append(f"cache read {entry.cache_read / entry.input:.3g}x")
            lifetimes = entry.cache_lifetimes or ("short", "long")
            if entry.cache_write_short is not None:
                parts.append(
                    f"cache write {lifetimes[0]} {entry.cache_write_short / entry.input:.3g}x"
                )
            if entry.cache_write_long is not None:
                parts.append(
                    f"cache write {lifetimes[1]} {entry.cache_write_long / entry.input:.3g}x"
                )
            if parts:
                multipliers.append(f"{model}: " + ", ".join(parts) + " the input price")
    if multipliers:
        notes.append("Cache multipliers: " + "; ".join(multipliers) + ".")
    return notes


def _footnotes(records: Sequence[RunRecord], rows: Sequence[tuple[str, _Row]] = ()) -> list[str]:
    notes = _snapshot_notes(records)
    notes.append(TOKENIZER_NOTE)
    notes.append(INPUT_FIELDS_NOTE)
    resolutions = sorted(
        {
            f"{r.harness} {float(record_field(r, 'plan_resolution_pct')):g} points"
            for r in records
            if _number(r, "plan_resolution_pct") is not None
        }
    )
    notes.append(
        "Plan share is the change in the plan's rate-limit window over a run, read at a resolution of "
        + ("; ".join(resolutions) if resolutions else "1 point on Codex and 0.1 on Claude Code")
        + ". It is not measurable when the CLI does not report the window or another run on the same CLI overlapped."
    )
    overlap = sum(1 for r in records if record_field(r, "plan_overlap") is True)
    concurrent = [r for r in records if r.load is not None and r.load.concurrent_runs > 0]
    loads = [
        r.load.load_avg_1m_start
        for r in records
        if r.load is not None and r.load.load_avg_1m_start is not None
    ]
    flag = []
    if overlap:
        flag.append(f"{overlap} runs overlapped another run on the same CLI")
    if concurrent:
        flag.append(f"{len(concurrent)} runs started while other benchmark runs were in progress")
    if loads:
        flag.append(f"the median 1-minute load average at start was {statistics.median(loads):.1f}")
    if flag:
        notes.append("Concurrency: " + "; ".join(flag) + ". Wall minutes depend on it.")
    firsts = [
        f"{label}: {_tok(row.median_of('first_request_input_tokens'))}"
        for label, row in rows
        if row.median_of("first_request_input_tokens") is not None
    ]
    if firsts:
        notes.append(
            "Median first-request input tokens per row ("
            + PREFIX_RULE
            + "): "
            + "; ".join(firsts)
            + "."
        )
    else:
        notes.append(
            "No run records its first-request input tokens, so figures cannot be projected to "
            "another prefix (" + PREFIX_RULE + ")."
        )
    return notes


def _footnote_block(notes: Sequence[str]) -> str:
    return "\n".join(f"{i}. {note}" for i, note in enumerate(notes, 1)) + "\n"


# ---------------------------------------------------------------- the scoreboard

_SCOREBOARD_HEADERS = (
    "Model, CLI",
    "Arm",
    "Profile",
    "Passed (hard checks)",
    "Would post (blind)",
    "Total tokens per finished edit (cached share)",
    "Median, range, n",
    "Uncached tokens",
    "Tokens per passing edit",
    "Tokens per would-post edit",
    "List $ per finished, per passing",
    "Plan share",
    "Images seen (tokens)",
    "Fix rounds",
    "Requests",
    "Turns",
    "Minutes per passing edit",
)


def _row_cells(
    key: Mapping[str, str], row: _Row, *, aesthetic: bool, prefix: int | None
) -> list[str]:
    minutes = (
        f"{row.minutes_per_passing:.1f}"
        if row.minutes_per_passing is not None
        else f"n/a (0 of {row.attempts - row.outages})"
    )
    out = [
        f"{key['model']}, {key['harness']}",
        arm_label(key["variant"], key["guide"] == "on"),
        profile_label(key["profile"]),
        row.rate_text,
        row.would_post_text(),
        row.finished_text(),
        row.spread_text(),
        _tok(row.uncached_per_finished),
        row.passing_text(),
        row.per_would_post_text(),
        row.usd_finished_passing_text(),
        row.plan_text(),
        _tok(row.images),
        _plain(row.median_of("fix_rounds")),
        _plain(row.median_of("requests")),
        _plain(row.turns),
        minutes,
    ]
    if aesthetic:
        out += [row.outcome_text("clip_quality"), row.outcome_text("framing")]
    if prefix is not None:
        out.append(row.prefix_text(prefix))
    return out


def _scoreboard_table(
    records: Sequence[RunRecord],
    *,
    fields: Sequence[str],
    aesthetic: bool,
    prefix: int | None,
) -> tuple[str, list[tuple[str, _Row]], list[list[Any]]]:
    rows = _sorted_rows(_group(records, fields), fields)
    headers = list(_SCOREBOARD_HEADERS)
    if "task" in fields:
        headers.insert(0, "Task")
    if aesthetic:
        headers += ["Clip quality", "Framing"]
    if prefix is not None:
        headers.append(f"Tokens per finished edit at a {_tok(prefix)} prefix")
    body: list[list[str]] = []
    csv_rows: list[list[Any]] = []
    labelled: list[tuple[str, _Row]] = []
    for key, row in rows:
        named = dict(zip(fields, key, strict=True))
        cells_ = _row_cells(named, row, aesthetic=aesthetic, prefix=prefix)
        if "task" in fields:
            cells_.insert(0, named["task"])
        body.append(cells_)
        labelled.append((" ".join(c for c in cells_[:4] if c), row))
        csv_rows.append(_csv_row(named, row, prefix))
    return _md_table(headers, body), labelled, csv_rows


CSV_COLUMNS: tuple[str, ...] = (
    "section",
    "family",
    "task",
    "vendor",
    "harness",
    "model",
    "variant",
    "guide",
    "profile",
    "reps",
    "passed",
    "outages",
    "would_post",
    "reviewed",
    "finished",
    "tokens_per_finished_edit",
    "cached_share",
    "tokens_median",
    "tokens_min",
    "tokens_max",
    "uncached_per_finished_edit",
    "tokens_per_passing_edit",
    "tokens_per_would_post_edit",
    "list_usd_per_finished_edit",
    "list_usd_per_passing_edit",
    "plan_share_pct",
    "codex_credits",
    "image_tokens_median",
    "fix_rounds_median",
    "requests_median",
    "first_request_input_median",
    "turns_median",
    "minutes_per_passing_edit",
    "tokens_at_prefix",
    "check_sets",
)


def _csv_row(key: Mapping[str, str], row: _Row, prefix: int | None) -> list[Any]:
    totals = row.finished_totals
    total_finished = sum(totals)
    at_prefix: float | None = None
    if prefix is not None and row.finished:
        values = [tokens_at_prefix(r, prefix) for r in row.finished]
        if all(v is not None for v in values):
            at_prefix = sum(v or 0 for v in values) / len(values)
    sets = sorted(
        {f"{r.check_set.label}:{r.check_set.sha256[:8]}" for r in row.records if r.check_set}
    )
    return [
        "",
        key.get("family", ""),
        key.get("task", ""),
        key.get("vendor", ""),
        key.get("harness", ""),
        key.get("model", ""),
        key.get("variant", ""),
        key.get("guide", ""),
        key.get("profile", ""),
        row.reps,
        row.passed,
        row.outages,
        row.would_post if row.reviewed else None,
        row.reviewed,
        len(row.finished),
        row.per_finished,
        (sum(r.tokens.cache_read for r in row.finished) / total_finished)
        if total_finished
        else None,
        _median(totals),
        min(totals) if totals else None,
        max(totals) if totals else None,
        row.uncached_per_finished,
        row.per_passing,
        (row.spent_tokens / row.would_post) if row.would_post else None,
        row.usd_per_finished,
        row.usd_per_passing,
        row.plan_share,
        row.credits,
        row.images,
        row.median_of("fix_rounds"),
        row.median_of("requests"),
        row.median_of("first_request_input_tokens"),
        row.turns,
        row.minutes_per_passing,
        at_prefix,
        ";".join(sets),
    ]


def _family_sections(records: Sequence[RunRecord]) -> list[tuple[str, str, list[RunRecord]]]:
    """(heading, family id, records) per family in scoreboard order; records with no family form their own section."""
    out: list[tuple[str, str, list[RunRecord]]] = []
    for family, title in FAMILY_TITLES.items():
        chosen = [r for r in records if r.family == family]
        if chosen:
            out.append((title, family, chosen))
    rest = [r for r in records if r.family not in FAMILY_TITLES]
    if rest:
        out.append(("No family recorded", "", rest))
    return out


def _comparisons(records: Sequence[RunRecord]) -> str:
    """Pass-count comparisons between models (Fisher, per task) and token ratios between arms (inside one model)."""
    lines: list[str] = []
    by_cell = _group(records, ("task", "variant", "guide", "profile", "model"))
    tasks: dict[tuple[str, str, str, str], dict[str, list[RunRecord]]] = {}
    for (task, variant, guide, profile, model), recs in sorted(by_cell.items()):
        tasks.setdefault((task, variant, guide, profile), {})[model] = recs
    for (task, variant, guide, profile), models in sorted(tasks.items()):
        rows = {name: _row(recs) for name, recs in models.items()}
        names = sorted(name for name, row in rows.items() if row.reps > 0)
        for first, second in combinations(names, 2):
            ra, rb = rows[first], rows[second]
            text = stats.compare(ra.passed, ra.reps, rb.passed, rb.reps, a=first, b=second).text()
            lines.append(
                f"- {task}, {arm_label(variant, guide == 'on')}, {profile_label(profile)}: {text}"
            )
    per_model: dict[tuple[str, str], dict[str, dict[str, list[bool]]]] = {}
    for record in latest_attempts(r for r in records if r.outcome != "aborted_outage" and r.scored):
        arm = (record.variant, "on" if guide_on(record) else "off")
        per_model.setdefault(arm, {}).setdefault(record.model, {}).setdefault(
            record.task, []
        ).append(record.passed)
    for (variant, guide), by_model in sorted(per_model.items()):
        for first, second in combinations(sorted(by_model), 2):
            a = {t: [float(v) for v in vals] for t, vals in by_model[first].items()}
            b = {t: [float(v) for v in vals] for t, vals in by_model[second].items()}
            shared = sorted(set(a) & set(b))
            result = stats.paired_bootstrap(a, b)
            if result is None:
                lines.append(
                    f"- {arm_label(variant, guide == 'on')}, {first} against {second} across tasks: "
                    f"the paired bootstrap needs {stats.MIN_TASKS} shared tasks; these share {len(shared)}."
                )
            else:
                lines.append(
                    f"- {arm_label(variant, guide == 'on')} across {len(shared)} tasks: "
                    + result.text(a=first, b=second, percent=True)
                )
    ratios = _arm_ratios(records)
    out = (
        "### Pass counts\n\n"
        + ("\n".join(lines) if lines else "No two models share a cell.")
        + "\n"
    )
    out += (
        "\n### Tokens between arms, inside one model\n\n"
        + ("\n".join(ratios) if ratios else "No model has two arms with runs to compare.")
        + "\n"
    )
    return out


def _arm_ratios(records: Sequence[RunRecord]) -> list[str]:
    """Each arm of a model against that model's raw arm with the guide off (or its first arm), as token ratios."""
    reps = latest_attempts(
        r for r in records if r.outcome != "aborted_outage" and r.scored and r.tokens.total > 0
    )
    lines: list[str] = []
    models = sorted({(r.harness, r.model) for r in reps})
    for harness, model in models:
        mine = [r for r in reps if (r.harness, r.model) == (harness, model)]
        arms = sorted({(r.variant, guide_on(r)) for r in mine})
        if len(arms) < 2:
            continue
        base = ("raw", False) if ("raw", False) in arms else arms[0]
        for arm in arms:
            if arm == base:
                continue
            strata = sorted({(r.task, r.profile) for r in mine})
            cells_a: list[list[float]] = []
            cells_b: list[list[float]] = []
            side_a: list[RunRecord] = []
            side_b: list[RunRecord] = []
            for stratum in strata:
                ra = [
                    r
                    for r in mine
                    if (r.variant, guide_on(r)) == arm and (r.task, r.profile) == stratum
                ]
                rb = [
                    r
                    for r in mine
                    if (r.variant, guide_on(r)) == base and (r.task, r.profile) == stratum
                ]
                if ra and rb:
                    cells_a.append([float(r.tokens.total) for r in ra])
                    cells_b.append([float(r.tokens.total) for r in rb])
                    side_a += ra
                    side_b += rb
            if not cells_a:
                continue
            a_name, b_name = arm_label(arm[0], arm[1]), arm_label(base[0], base[1])
            try:
                ratio = token_ratio(cells_a, cells_b)
            except InvalidInput as exc:
                lines.append(f"- {model}, {a_name} against {b_name}: {exc.message}.")
                continue
            ratio = ratio.model_copy(
                update={
                    "requests_a": _median_field(side_a, "requests"),
                    "requests_b": _median_field(side_b, "requests"),
                    "first_request_a": _median_field(side_a, "first_request_input_tokens"),
                    "first_request_b": _median_field(side_b, "first_request_input_tokens"),
                }
            )
            p = permutation_p(cells_a, cells_b)
            check = (
                f"; permutation p {p:.3f}"
                if p is not None
                else "; too few arrangements for a permutation test"
            )
            lines.append(f"- {model}, {harness}: " + ratio.text(a=a_name, b=b_name) + check + ".")
    return lines


def _median_field(records: Sequence[RunRecord], name: str) -> float | None:
    return _median([v for v in (_number(r, name) for r in records) if v is not None])


def _scoreboard(
    records: Sequence[RunRecord], title: str, prefix: int | None
) -> tuple[str, list[list[Any]], list[tuple[str, _Row]]]:
    parts = [f"# {title}: scoreboard\n\n"]
    parts.append(
        "One row per model, task, arm and profile. Cells under 10 runs print counts. "
        "Rows are grouped by vendor and sorted by list dollars per passing edit inside a task; "
        "token counts are never ranked across vendors.\n"
    )
    csv_rows: list[list[Any]] = []
    labelled: list[tuple[str, _Row]] = []
    for heading, family, recs in _family_sections(records):
        table, rows, raw = _scoreboard_table(
            recs, fields=_ROW_FIELDS, aesthetic=family == "aesthetic", prefix=prefix
        )
        parts.append(f"\n## {heading}\n\n{check_set_line(recs)}\n\n{table}")
        if family == "aesthetic":
            parts.append(
                "\nClip quality and framing are scored against the footage's quality map and stay "
                "soft until the map's agreement with the footage owner's picks is reported.\n"
            )
        for row in raw:
            row[0] = family or "none"
            row[1] = family
        csv_rows += raw
        labelled += rows
    overall_fields = ("vendor", "harness", "model", "variant", "guide", "profile")
    table, _, raw = _scoreboard_table(
        records, fields=overall_fields, aesthetic=False, prefix=prefix
    )
    parts.append(
        f"\n## Overall\n\nEvery task pooled per model, arm and profile. {check_set_line(records)}\n\n{table}"
    )
    for row in raw:
        row[0] = "overall"
    csv_rows += raw
    parts.append("\n## Comparisons\n\n" + _comparisons(records))
    parts.append("\n## Notes\n\n" + _footnote_block(_footnotes(records, labelled)))
    return "".join(parts), csv_rows, labelled


def _csv_text(rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(
            ["" if v is None else (repr(v) if isinstance(v, float) else v) for v in row]
        )
    return buffer.getvalue()


# ---------------------------------------------------------------- failures and cost


def _failures(records: Sequence[RunRecord], title: str) -> str:
    parts = [
        f"# {title}: failures\n\nEvery attempt that did not pass, by task. Outages are listed apart; they are retried and never scored.\n"
    ]
    failed = [r for r in records if not r.passed and r.outcome != "aborted_outage"]
    outages = [r for r in records if r.outcome == "aborted_outage"]
    for task in sorted({r.task for r in failed}):
        rows = []
        for r in sorted((x for x in failed if x.task == task), key=lambda x: (x.run_id, x.attempt)):
            broken = sorted(
                {
                    f"{o.name}" + (f" ({o.rendition})" if o.rendition else "")
                    for o in r.checks
                    if o.hard and o.ok is False
                }
            )
            why: str = (
                r.outcome if r.outcome != "finished" else ("unscored" if not r.scored else "checks")
            )
            if r.outcome in _CAPPED or r.capped_by != "none":
                why += f", capped by {r.capped_by}"
            rows.append(
                [
                    r.run_id,
                    r.attempt,
                    f"{r.model}, {r.harness}",
                    arm_label(r.variant, guide_on(r)),
                    profile_label(r.profile),
                    why,
                    ", ".join(broken[:12])
                    + (f" and {len(broken) - 12} more" if len(broken) > 12 else "")
                    if broken
                    else ("no checks ran" if r.checks_total == 0 else "none failed"),
                    (r.error or "")[:200],
                ]
            )
        parts.append(
            f"\n## {task}\n\n"
            + _md_table(
                [
                    "Run",
                    "Attempt",
                    "Model, CLI",
                    "Arm",
                    "Profile",
                    "Why it did not pass",
                    "Failed hard checks",
                    "Error",
                ],
                rows,
            )
        )
    if not failed:
        parts.append("\nEvery scored attempt passed.\n")
    if outages:
        rows = [
            [
                r.run_id,
                r.attempt,
                f"{r.model}, {r.harness}",
                r.outage_kind or "",
                _tok(r.tokens.total),
                (r.error or "")[:200],
            ]
            for r in sorted(outages, key=lambda x: (x.run_id, x.attempt))
        ]
        parts.append(
            "\n## Outages\n\n"
            + _md_table(["Run", "Attempt", "Model, CLI", "Kind", "Tokens spent", "Error"], rows)
        )
    return "".join(parts)


def _by_type(records: Sequence[RunRecord]) -> list[str]:
    """Tokens by type per finished edit, in TOKEN_TYPES order with cache writes split by lifetime."""
    if not records:
        return ["n/a"] * 9
    n = len(records)
    total = TokenCounts.sum(r.tokens for r in records)

    def per(value: int | None) -> str:
        return "n/a" if value is None else _plain(value / n)

    reasoning = per(total.reasoning)
    if total.reasoning is not None and total.reasoning_in_output is not None:
        reasoning += " (inside output)" if total.reasoning_in_output else " (outside output)"
    return [
        per(total.input),
        per(total.cache_read),
        per(total.cache_write),
        per(total.cache_write_short),
        per(total.cache_write_long),
        per(total.output),
        reasoning,
        per(total.image),
        per(total.total),
    ]


def _cost(records: Sequence[RunRecord], title: str) -> str:
    from cutscene.cost.estimate import calibration

    parts = [
        f"# {title}: tokens by type\n\nTokens per finished edit by type, in the order fresh input, cache read, "
        "cache write (split by lifetime where the transcript reports it), output, reasoning and image. "
        "Totals are fresh input + cache read + cache write + output.\n"
    ]
    rows = _sorted_rows(_group(records), _ROW_FIELDS)
    body = []
    for key, row in rows:
        named = dict(zip(_ROW_FIELDS, key, strict=True))
        body.append(
            [
                named["task"],
                f"{named['model']}, {named['harness']}",
                arm_label(named["variant"], named["guide"] == "on"),
                profile_label(named["profile"]),
                len(row.finished),
                *_by_type(row.finished),
                row.usd_finished_passing_text(),
                "n/a"
                if row.credits is None
                else f"{row.credits:,.2f} (computed from published rates)",
            ]
        )
    parts.append(
        f"\n{check_set_line(records)}\n\n"
        + _md_table(
            [
                "Task",
                "Model, CLI",
                "Arm",
                "Profile",
                "Finished",
                "Fresh input",
                "Cache read",
                "Cache write",
                "Cache write, short lifetime",
                "Cache write, long lifetime",
                "Output",
                "Reasoning",
                "Image",
                "Total",
                "List $ per finished, per passing",
                "Codex credits per run",
            ],
            body,
        )
    )
    cal = calibration(list(records))
    parts.append("\n## Estimate against actual\n\n")
    if cal.n == 0:
        parts.append("No finished run carries the estimate made before it.\n")
    else:

        def frac(value: float | None) -> str:
            return "n/a" if value is None else f"{100 * value:.1f}%"

        parts.append(
            f"{cal.n} finished runs carry their estimate. Median absolute error of the fitted median: "
            f"tokens {frac(cal.mdape)}, dollars {frac(cal.mdape_usd)}. Share of runs inside the predicted "
            f"range: {frac(cal.in_range)}. Dollar p90 coverage: {frac(cal.p90_coverage)} over {cal.p90_n} runs.\n"
        )
    parts.append(
        "\n## Notes\n\n"
        + _footnote_block(_snapshot_notes(records) + [TOKENIZER_NOTE, INPUT_FIELDS_NOTE])
    )
    return "".join(parts)


# ---------------------------------------------------------------- the README table


def _readme_table(records: Sequence[RunRecord], prefix: int | None) -> str:
    rows = _sorted_rows(_group(records), _ROW_FIELDS)
    body = []
    firsts: list[float] = []
    for key, row in rows:
        named = dict(zip(_ROW_FIELDS, key, strict=True))
        weekly = "not measured"
        windows = {str(record_field(r, "plan_window") or "") for r in row.records}
        if row.plan_share is not None and windows & {"weekly", "seven_day"}:
            weekly = f"{row.plan_share:.1f} points"
        first = row.median_of("first_request_input_tokens")
        if first is not None:
            firsts.append(first)
        cells_ = [
            named["task"],
            f"{named['model']}, {named['harness']}",
            arm_label(named["variant"], named["guide"] == "on"),
            profile_label(named["profile"]),
            row.passing_text(),
            row.finished_text(),
            row.usd_text,
            weekly,
            row.rate_text,
            row.would_post_text(),
        ]
        if prefix is not None:
            cells_.append(row.prefix_text(prefix))
        body.append(cells_)
    headers = [
        "Task",
        "Model, CLI",
        "Arm",
        "Profile",
        "Tokens per passing edit",
        "Tokens per finished edit (cached share)",
        "List $ per passing edit",
        "Weekly window",
        "Passed",
        "Would post",
    ]
    if prefix is not None:
        headers.append(f"Tokens per finished edit at a {_tok(prefix)} prefix (expected)")
    lines = [_md_table(headers, body)]
    lines.append(
        "\nTotal tokens is volume, and most of it is cache reads, which both vendors discount; the cached "
        "share is printed beside it. Tokens per passing edit counts every non-outage attempt, failed ones "
        "included, over the edits that passed."
    )
    if firsts:
        lines.append(
            f" These figures were measured at a median first-request input of {_tok(statistics.median(firsts))} tokens."
        )
    else:
        lines.append(" The runs did not record their first-request input tokens.")
    lines.append(
        " Every figure labeled expected was not measured. " + check_set_line(records) + "\n"
    )
    return "".join(lines)


# ---------------------------------------------------------------- profiles


def _profiles(records: Sequence[RunRecord], title: str) -> str:
    fields = ("task", "harness", "model", "variant", "guide")
    groups = _group(records, (*fields, "profile"))
    by_arm: dict[tuple[str, ...], dict[str, list[RunRecord]]] = {}
    for key, recs in groups.items():
        by_arm.setdefault(key[:-1], {})[key[-1]] = recs
    parts = [
        f"# {title}: profiles\n\nQuality and total tokens per profile, side by side. A lean or max row is printed "
        "only beside the quality row of the same model, task and arm, and every token figure sits on a row with "
        "its pass count and its blind would-post count.\n"
    ]
    left_out = 0
    tables: list[str] = []
    headlines: dict[str, list[str]] = {"token_min": [], "token_max": []}
    for arm_key in sorted(by_arm):
        profiles = by_arm[arm_key]
        named = dict(zip(fields, arm_key, strict=True))
        if "quality_max" not in profiles:
            left_out += sum(1 for p in profiles if p != "quality_max")
            continue
        body = []
        quality = _row(profiles["quality_max"])
        for profile in sorted(profiles, key=_profile_rank):
            row = quality if profile == "quality_max" else _row(profiles[profile])
            body.append(
                [
                    f"{named['model']}, {named['harness']}",
                    profile_label(profile),
                    row.rate_text,
                    row.would_post_text(),
                    row.finished_text(),
                    row.passing_text(),
                    row.per_would_post_text(),
                    row.usd_text,
                    row.plan_text(),
                    _tok(row.images),
                    _plain(row.median_of("fix_rounds")),
                    _plain(row.turns),
                    _plain(row.minutes, 1),
                ]
            )
            if profile in headlines:
                headlines[profile].append(_headline(named, profile, row, quality))
        tables.append(
            f"\n### {named['task']}, {named['model']}, {arm_label(named['variant'], named['guide'] == 'on')}\n\n"
            + check_set_line([r for recs in profiles.values() for r in recs])
            + "\n\n"
            + _md_table(
                [
                    "Model, CLI",
                    "Profile",
                    "Passed (hard checks)",
                    "Would post (blind)",
                    "Total tokens per finished edit (cached share)",
                    "Tokens per passing edit",
                    "Tokens per would-post edit",
                    "List $ per passing edit",
                    "Plan share",
                    "Images seen (tokens)",
                    "Fix rounds",
                    "Turns",
                    "Minutes",
                ],
                body,
            )
        )
    parts.append("\n## Rows\n")
    parts += tables if tables else ["\nNo model and task has a quality row.\n"]
    if left_out:
        parts.append(
            f"\n{left_out} lean or max rows were left out because no quality row of the same model, task and arm exists.\n"
        )
    for profile in ("token_min", "token_max"):
        parts.append(f"\n## {profile_label(profile)} against {profile_label('quality_max')}\n\n")
        lines = headlines[profile]
        parts.append(
            "\n".join(f"- {line}" for line in lines) + "\n" if lines else "No row to compare.\n"
        )
    return "".join(parts)


def _totals(records: Sequence[RunRecord]) -> list[float]:
    reps = latest_attempts(r for r in records if r.outcome != "aborted_outage" and r.scored)
    return [float(r.tokens.total) for r in reps if r.tokens.total > 0]


def _headline(named: Mapping[str, str], profile: str, row: _Row, quality: _Row) -> str:
    who = f"{named['task']}, {named['model']}, {arm_label(named['variant'], named['guide'] == 'on')}: "
    mine, theirs = _totals(row.records), _totals(quality.records)
    try:
        ratio = token_ratio([mine], [theirs])
        used = f"used {ratio.ratio:.2f} times quality's tokens ({ratio.low:.2f} to {ratio.high:.2f}"
        used += ")" if ratio.detectable else "; no detectable difference at this n)"
    except InvalidInput:
        if mine and theirs:
            used = (
                f"used {math.exp(statistics.fmean(map(math.log, mine)) - statistics.fmean(map(math.log, theirs))):.2f} "
                "times quality's tokens (no interval at this n)"
            )
        else:
            used = "has no token totals to compare"
    text = (
        f"{who}{profile_label(profile)} {used}, passed {row.passed} of {row.reps} against "
        f"{quality.passed} of {quality.reps}"
    )
    if row.reviewed and quality.reviewed:
        text += (
            f", and a blind judge would post {row.would_post} of {row.reviewed} against "
            f"{quality.would_post} of {quality.reviewed}"
        )
    else:
        text += ", and no blind review is imported for both rows yet"
    text += "."
    if profile == "token_max" and row.reviewed and quality.reviewed:
        p = stats.fisher_exact(row.would_post, row.reviewed, quality.would_post, quality.reviewed)
        if p < 0.05 and row.would_post / row.reviewed > quality.would_post / quality.reviewed:
            text += f" Result: max bought quality (Fisher p = {p:.3f})."
        else:
            text += f" Result: no detectable gain at this n (Fisher p = {p:.3f})."
    return text


# ---------------------------------------------------------------- pools and batches


def _pools(records: Sequence[RunRecord], title: str) -> str:
    parts = [
        f"# {title}: pools and batches\n\nEvery row carries its footage pool: the clips and minutes the agent was given.\n"
    ]
    pooled = [r for r in records if _number(r, "pool_clips") is not None]
    if not pooled:
        parts.append("\nNo run records its pool size.\n")
    else:
        groups: dict[tuple[Any, ...], list[RunRecord]] = {}
        for r in pooled:
            key = (
                r.task,
                r.harness,
                r.model,
                r.variant,
                "on" if guide_on(r) else "off",
                r.profile,
                int(_number(r, "pool_clips") or 0),
                _number(r, "pool_minutes"),
            )
            groups.setdefault(key, []).append(r)
        body = []
        for key in sorted(
            groups, key=lambda k: (k[0], k[1], k[2], k[3], k[4], _profile_rank(k[5]), k[6])
        ):
            row = _row(groups[key])
            minutes = "n/a" if key[7] is None else f"{key[7]:.1f}"
            body.append(
                [
                    key[0],
                    f"{key[2]}, {key[1]}",
                    arm_label(key[3], key[4] == "on"),
                    profile_label(key[5]),
                    f"{key[6]} clips, {minutes} min",
                    row.rate_text,
                    row.would_post_text(),
                    row.finished_text(),
                    row.passing_text(),
                    row.per_would_post_text(),
                ]
            )
        parts.append(
            "\n## Per pool size\n\n"
            + check_set_line(pooled)
            + "\n\n"
            + _md_table(
                [
                    "Task",
                    "Model, CLI",
                    "Arm",
                    "Profile",
                    "Pool",
                    "Passed",
                    "Would post",
                    "Total tokens per finished edit (cached share)",
                    "Tokens per passing edit",
                    "Tokens per would-post edit",
                ],
                body,
            )
        )
    batches = [
        r
        for r in records
        if (_number(r, "outputs_planned") or 1) > 1 and r.outcome != "aborted_outage"
    ]
    if batches:
        batch_rows: list[list[Any]] = []
        for r in sorted(batches, key=lambda x: (x.task, x.model, x.run_id, x.attempt)):
            planned = int(_number(r, "outputs_planned") or 0)
            finished = int(_number(r, "outputs_finished") or 0)
            passing = int(_number(r, "outputs_passing") or 0)
            yes, seen = would_post_counts(r)
            clips = _number(r, "pool_clips")
            pool_minutes = _number(r, "pool_minutes")
            pool = (
                "n/a"
                if clips is None
                else f"{int(clips)} clips, "
                + ("n/a" if pool_minutes is None else f"{pool_minutes:.1f} min")
            )
            total = r.tokens.total
            batch_rows.append(
                [
                    r.run_id,
                    f"{r.model}, {r.harness}",
                    arm_label(r.variant, guide_on(r)),
                    profile_label(r.profile),
                    pool,
                    planned,
                    f"{finished} of {planned} finished, {passing} passed, "
                    + (f"{yes} would post" if seen else "not reviewed"),
                    _tok(total / finished) if finished else f"n/a (0 of {planned})",
                    _tok(total / passing) if passing else f"n/a (0 of {planned})",
                    (_tok(total / yes) if yes else f"n/a (0 of {seen})")
                    if seen
                    else "not reviewed",
                ]
            )
        parts.append(
            "\n## Per batch\n\n"
            + check_set_line(batches)
            + "\n\n"
            + _md_table(
                [
                    "Run",
                    "Model, CLI",
                    "Arm",
                    "Profile",
                    "Pool",
                    "Outputs per run",
                    "Outputs",
                    "Tokens per finished output",
                    "Tokens per passing output",
                    "Tokens per would-post output",
                ],
                batch_rows,
            )
        )
    else:
        parts.append("\nNo run made more than one output.\n")
    return "".join(parts)


_COLORS = ("#3b6fb6", "#c4572e", "#3d8f5a", "#8a5ab0", "#b08a1f", "#2c8c92", "#a63d6b", "#5d6b7a")


@dataclass
class _Point:
    x: float
    y: float
    label: str


def _svg_chart(
    title: str,
    x_label: str,
    y_label: str,
    series: Mapping[str, list[_Point]],
    *,
    log_x: bool,
    note: str,
) -> str:
    width, height = 760, 460
    left, right, top, bottom = 90, 230, 50, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [p.x for pts in series.values() for p in pts]
    ys = [p.y for pts in series.values() for p in pts]

    def fx(v: float) -> float:
        return math.log2(v) if log_x else v

    x_lo, x_hi = min(fx(x) for x in xs), max(fx(x) for x in xs)
    if x_hi - x_lo < 1e-9:
        x_lo, x_hi = x_lo - 1.0, x_hi + 1.0
    pad = (x_hi - x_lo) * 0.08
    x_lo, x_hi = x_lo - pad, x_hi + pad
    y_hi = max(ys) * 1.15 if ys and max(ys) > 0 else 1.0

    def px(v: float) -> float:
        return left + (fx(v) - x_lo) / (x_hi - x_lo) * plot_w

    def py(v: float) -> float:
        return top + plot_h - v / y_hi * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="15" font-weight="bold">{_esc(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]
    for i in range(5):
        value = y_hi * i / 4
        y = py(value)
        out.append(
            f'<line x1="{left - 4}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e3e3e3"/>'
        )
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{_tok(value)}</text>')
    for x in sorted(set(xs)):
        out.append(
            f'<text x="{px(x):.1f}" y="{top + plot_h + 18}" text-anchor="middle">{x:g}</text>'
        )
    out.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 30}" text-anchor="middle">{_esc(x_label)}</text>'
    )
    out.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {top + plot_h / 2:.1f})">{_esc(y_label)}</text>'
    )
    out.append(f'<text x="{left}" y="{height - 10}" fill="#555">{_esc(note)}</text>')
    for i, (name, points) in enumerate(sorted(series.items())):
        color = _COLORS[i % len(_COLORS)]
        ordered = sorted(points, key=lambda p: p.x)
        if len({p.x for p in ordered}) >= 3:
            path = " ".join(f"{px(p.x):.1f},{py(p.y):.1f}" for p in ordered)
            out.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.5"/>'
            )
        for p in ordered:
            out.append(f'<circle cx="{px(p.x):.1f}" cy="{py(p.y):.1f}" r="4.5" fill="{color}"/>')
            out.append(
                f'<text x="{px(p.x) + 7:.1f}" y="{py(p.y) - 7:.1f}" fill="{color}">{_esc(p.label)}</text>'
            )
        ly = top + 14 + i * 18
        out.append(f'<circle cx="{width - right + 16}" cy="{ly - 4}" r="4.5" fill="{color}"/>')
        out.append(f'<text x="{width - right + 26}" y="{ly}">{_esc(name[:34])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _series_name(record: RunRecord) -> str:
    return f"{record.model}, variant {record.variant}" + (", guide" if guide_on(record) else "")


def _dial(records: Sequence[RunRecord]) -> str | None:
    pooled = [
        r
        for r in records
        if r.outcome != "aborted_outage" and r.scored and _number(r, "pool_clips") is not None
    ]
    if not pooled:
        return None
    # Group by pool before taking each rep's latest attempt: runs at two pool sizes can share a rep number.
    grouped: dict[str, dict[float, list[RunRecord]]] = {}
    for r in pooled:
        grouped.setdefault(_series_name(r), {}).setdefault(
            _number(r, "pool_clips") or 0.0, []
        ).append(r)
    grouped = {
        name: {clips: latest_attempts(recs) for clips, recs in by_pool.items()}
        for name, by_pool in grouped.items()
    }
    series: dict[str, list[_Point]] = {}
    for name, by_pool in grouped.items():
        points = []
        for clips, recs in by_pool.items():
            row = _row(recs)
            wp = f"wp {row.would_post} of {row.reviewed}" if row.reviewed else "not reviewed"
            points.append(
                _Point(
                    x=max(clips, 1.0),
                    y=float(statistics.median([r.tokens.total for r in recs])),
                    label=f"n={len(recs)}, {wp}",
                )
            )
        series[name] = points
    return _svg_chart(
        "Total tokens against pool size",
        "pool clips (log scale)",
        "median total tokens per run",
        series,
        log_x=True,
        note="Points only; a line joins a series only with three or more pool sizes. wp: would post.",
    )


def _batch(records: Sequence[RunRecord]) -> str | None:
    rows = [
        r
        for r in records
        if r.outcome != "aborted_outage" and r.scored and _number(r, "outputs_planned") is not None
    ]
    if not any((_number(r, "outputs_planned") or 1) > 1 for r in rows):
        return None
    grouped: dict[str, dict[float, list[RunRecord]]] = {}
    for r in rows:
        grouped.setdefault(_series_name(r), {}).setdefault(
            _number(r, "outputs_planned") or 1.0, []
        ).append(r)
    series: dict[str, list[_Point]] = {}
    for name, by_size in grouped.items():
        points = []
        for size, recs in by_size.items():
            passing = sum(
                int(_number(r, "outputs_passing") or (1 if r.passed and size <= 1 else 0))
                for r in recs
            )
            total = sum(r.tokens.total for r in recs)
            if passing == 0:
                points.append(_Point(x=size, y=0.0, label=f"n={len(recs)}, 0 passing"))
            else:
                points.append(
                    _Point(x=size, y=total / passing, label=f"n={len(recs)}, {passing} passing")
                )
        series[name] = points
    return _svg_chart(
        "Tokens per passing output against outputs per run",
        "outputs per run",
        "tokens per passing output",
        series,
        log_x=False,
        note="Points only; a line joins a series only with three or more batch sizes.",
    )


# ---------------------------------------------------------------- write_report


class ReportFiles(Model):
    """The files ``write_report`` wrote, as paths."""

    scoreboard_md: str = Field(description="scoreboard.md")
    scoreboard_csv: str = Field(description="scoreboard.csv")
    runs_csv: str = Field(description="runs.csv, one row per attempt")
    failures_md: str = Field(description="failures.md")
    cost_md: str = Field(description="cost.md, tokens by type and estimate against actual")
    readme_table_md: str = Field(description="readme_table.md")
    profiles_md: str = Field(description="profiles.md")
    pools_md: str = Field(description="pools.md")
    dial_svg: str | None = Field(default=None, description="dial.svg, or None with no pool sizes")
    batch_svg: str | None = Field(default=None, description="batch.svg, or None with no batch runs")


def write_report(
    records: Sequence[RunRecord],
    out_dir: Path,
    *,
    title: str = "cutscene results",
    prefix_tokens: int | None = None,
) -> ReportFiles:
    """Write every report file for these records into ``out_dir`` and return their paths.

    The files hold no date or time, so the same records give the same bytes.
    Raises ``InvalidInput`` when there are no records.
    """
    recs = list(records)
    if not recs:
        raise InvalidInput(
            "there are no run records to report on",
            fix="pass a ledger with --ledger, or run cutscene bench run first",
        )
    if prefix_tokens is not None and prefix_tokens < 0:
        raise InvalidInput(
            f"prefix_tokens is {prefix_tokens}", fix="use a prefix of 0 tokens or more"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scoreboard, csv_rows, _ = _scoreboard(recs, title, prefix_tokens)
    paths: dict[str, Path] = {
        "scoreboard_md": _write(out / "scoreboard.md", scoreboard),
        "scoreboard_csv": _write(out / "scoreboard.csv", _csv_text(csv_rows)),
        "runs_csv": write_runs_csv(recs, out / "runs.csv"),
        "failures_md": _write(out / "failures.md", _failures(recs, title)),
        "cost_md": _write(out / "cost.md", _cost(recs, title)),
        "readme_table_md": _write(out / "readme_table.md", _readme_table(recs, prefix_tokens)),
        "profiles_md": _write(out / "profiles.md", _profiles(recs, title)),
        "pools_md": _write(out / "pools.md", _pools(recs, title)),
    }
    optional: dict[str, Callable[[Sequence[RunRecord]], str | None]] = {
        "dial_svg": _dial,
        "batch_svg": _batch,
    }
    written: dict[str, str | None] = {}
    for key, build in optional.items():
        svg = build(recs)
        target = out / f"{key.removesuffix('_svg')}.svg"
        if svg is None:
            if target.exists():
                target.unlink()
            written[key] = None
        else:
            written[key] = str(_write(target, svg))
    return ReportFiles(**{k: str(v) for k, v in paths.items()}, **written)


# ---------------------------------------------------------------- commands


def emit(name: str, body: Callable[[], dict[str, Any]]) -> int:
    """Run a bench command's body and print its compact envelope as one JSON line on stdout.

    The result holds counts and the paths of the files written; the files
    hold the detail. A typed error prints its error envelope instead. When
    stdout is a terminal, a one-line summary also goes to stderr. Returns the
    envelope's exit code.
    """
    import json
    import sys
    import time

    from cutscene.tools.registry import Envelope, envelope_for_exception

    started = time.monotonic()
    try:
        result = body()
        envelope = Envelope(
            status="ok", result=result, elapsed_ms=int((time.monotonic() - started) * 1000)
        )
    except Exception as exc:  # every failure becomes an envelope, as for a tool
        envelope = envelope_for_exception(exc, elapsed_ms=int((time.monotonic() - started) * 1000))
    sys.stdout.write(
        json.dumps(envelope.to_compact_dict(), separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    if sys.stdout.isatty() or envelope.status != "ok":
        sys.stderr.write(envelope.one_line(f"cutscene {name}") + "\n")
    return envelope.exit_code()


@command(
    "bench report",
    summary="Write the scoreboard, runs.csv, failures, tokens by type, profiles, pools and the README table.",
)
def bench_report(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench report [--ledger PATH ...] [--out DIR] [--title T] [--prefix-tokens N]``."""
    import argparse

    from cutscene.bench.regrade import load_ledgers

    parser = argparse.ArgumentParser(prog="cutscene bench report")
    parser.add_argument(
        "--ledger",
        action="append",
        default=[],
        help="A ledger.jsonl to read (repeatable). Default: every ledger found.",
    )
    parser.add_argument("--suite", help="Only records of this suite.")
    parser.add_argument("--task", help="Only records of this task.")
    parser.add_argument(
        "--out", help="Folder for the report files. Default: <output root>/reports."
    )
    parser.add_argument("--title", default="cutscene results", help="Title of every report file.")
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        help="Add a column of tokens at this session prefix, labeled expected.",
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    def body() -> dict[str, Any]:
        records, _ = load_ledgers(ctx, ns)
        out = ctx.config.resolve_write(
            ns.out or (ctx.config.output_root or Path("out")) / "reports"
        )
        files = write_report(records, out, title=ns.title, prefix_tokens=ns.prefix_tokens)
        shown = {
            key: ctx.config.display_path(Path(value))
            for key, value in files.model_dump().items()
            if value is not None
        }
        return {
            "records": len(records),
            "passed": sum(1 for r in records if r.passed),
            "folder": ctx.config.display_path(out),
            "files": sorted(Path(v).name for v in shown.values()),
            "scoreboard": shown["scoreboard_md"],
        }

    return emit("bench report", body)

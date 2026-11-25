"""Estimate tokens, dollars and minutes for an edit before it runs.

Module M9 (docs/internals/contracts.md section 6; DESIGN.md section 10.3). What drives cost
is turns times context: an edit re-reads its whole context on every turn, and
footage minutes alone do not predict the number of turns. So the estimate
depends on how much history exists:

``reference_range``
    No finished run of the model (on the task's family, when the caller
    filters history by family). Low and high are the smallest and the largest
    of the three reference jobs in :data:`REFERENCE_JOBS`, each scaled to the
    deliverable's length by its tokens per output second (or per deliverable
    when the length is unknown). There is no middle and no forecast: the label
    says "range from 3 reference jobs (min, max), not a forecast". Minutes
    come from the one reference job with a measured wall time.
``fitted``
    A pooled ridge regression on log tokens and log minutes: shared slopes for
    the features of :class:`~cutscene.schemas.cost.EstimateFeatures`, one
    intercept per model, and one per profile, so ``token_min`` and
    ``token_max`` runs are fitted with their own intercept. A model with three
    runs borrows the slopes from every other model's runs. The result is the
    fitted median with the minimum and maximum this model actually used.
``fitted_p90``
    With 20 or more finished runs, a 90th-percentile bound is added from
    split-conformal residuals (half the runs fit, the other half calibrate),
    with its coverage measured by cross-fitting: the share of runs that came
    in under a bound computed without them.

A run's features come from ``record.extra["features"]`` (an
``EstimateFeatures`` object the runner stores) when present, and otherwise
from the record itself: output length and renditions from its outputs,
variant and profile from its identity.

The ``estimate_cost`` tool builds the features from a task or an edit list,
reads the ledgers through S1 (``cutscene.bench.results``) when that module is
installed, keeps the runs of the task's family, and returns the estimate. It
never sets a cap. Error codes: ``invalid_input`` (no task and no edit list, an
unknown harness or variant), ``not_found`` (an unknown task or a missing
source file).
"""

from __future__ import annotations

import importlib
import math
import statistics
from collections.abc import Sequence
from typing import Any, cast, get_args

import numpy as np
from pydantic import Field, ValidationError

from cutscene import safefs
from cutscene.config import Config
from cutscene.core.edl import Edl, layout, load_edl
from cutscene.cost.prices import load_snapshot, price
from cutscene.errors import InvalidInput, NotFound, PathRefused
from cutscene.schemas.base import Model, unit
from cutscene.schemas.cost import (
    DEFAULT_PROFILE,
    P90,
    Estimate,
    EstimateFeatures,
    PriceSnapshot,
    Profile,
    Range,
    TokenCounts,
)
from cutscene.schemas.results import RunRecord, read_ledger
from cutscene.schemas.task import FAMILIES, Task, Variant, find_task, load_task
from cutscene.schemas.tools import EstimateCostInput, EstimateCostOutput
from cutscene.tokens import estimate_tokens, fit_tokens
from cutscene.tools.registry import ToolContext, tool

__all__ = [
    "MIN_RUNS_FOR_P90",
    "REFERENCE_JOBS",
    "REFERENCE_LABEL",
    "Calibration",
    "ReferenceJob",
    "calibration",
    "estimate",
    "features_for",
    "record_features",
    "relevant_history",
]

MIN_RUNS_FOR_P90 = 20
"""Finished runs needed before a 90th-percentile bound is printed."""

REFERENCE_LABEL = "range from 3 reference jobs (min, max), not a forecast"
"""The label of every estimate made without history."""

HARNESSES: tuple[str, ...] = ("claude-code", "codex")
VARIANTS: tuple[str, ...] = tuple(get_args(Variant))

RIDGE_LAMBDA = 1.0
"""Penalty on the standardized feature slopes. Model and profile intercepts are not penalized."""

P90_LEVEL = 0.9
CROSS_FOLDS = 10

_BRIEF_BYTES = 1_000_000
"""At most this much of a task's brief is read to size it."""


class ReferenceJob(Model):
    """One measured job the first estimate is scaled from. Described generically, with no names."""

    id: str = Field(description="Short id.", examples=["talking_head_cut"])
    description: str = Field(description="What the job made, in generic words.")
    harness: str = Field(description="The agent CLI that ran it.")
    model: str = Field(description="The model that ran it.")
    sessions: int = Field(ge=1, description="Agent sessions the job took.")
    deliverables: int = Field(ge=1, description="Finished files the job delivered.")
    output_seconds: float = Field(
        gt=0.0, description="Total length of the deliverables.", json_schema_extra=unit("seconds")
    )
    tokens: TokenCounts = Field(description="Tokens by type for the whole job.")
    wall_minutes: float | None = Field(
        default=None,
        description="Wall-clock length, where it was measured.",
        json_schema_extra=unit("minutes"),
    )

    @property
    def tokens_per_output_second(self) -> float:
        """Every token of the job over the seconds it delivered."""
        return self.tokens.total / self.output_seconds


REFERENCE_JOBS: tuple[ReferenceJob, ...] = (
    ReferenceJob(
        id="event_package",
        description="A first package of 23 short exports cut from one event's footage, 2 sessions.",
        harness="codex",
        model="gpt-6-astra",
        sessions=2,
        deliverables=23,
        output_seconds=957.8,
        # 234.9M input tokens with 96.8% read from cache, 535k output.
        tokens=TokenCounts(input=7_516_800, cache_read=227_383_200, output=535_000),
    ),
    ReferenceJob(
        id="three_video_batch",
        description="A batch of 3 videos from event footage, revised through 9 versions, 7 sessions.",
        harness="codex",
        model="gpt-6-astra",
        sessions=7,
        deliverables=3,
        output_seconds=126.5,
        # 53.5M input tokens with 97.0% read from cache, 139k output.
        tokens=TokenCounts(input=1_605_000, cache_read=51_895_000, output=139_000),
    ),
    ReferenceJob(
        id="talking_head_cut",
        description="One talking-head cut in 2 renditions, the edit agent alone (no verification sessions).",
        harness="claude-code",
        model="claude-opus-5-5",
        sessions=1,
        deliverables=1,
        output_seconds=29.3,
        tokens=TokenCounts(
            input=256,
            cache_read=34_520_454,
            cache_write=435_237,
            cache_write_short=435_237,
            cache_write_long=0,
            output=176_597,
        ),
        wall_minutes=48.2,
    ),
)
"""The three reference jobs of DESIGN.md section 10.3. Their input tokens per output second span a factor of five."""


# ---------------------------------------------------------------- features


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise InvalidInput(
            f"variant {variant!r} is not one of {', '.join(VARIANTS)}",
            fix='use "guided"',
            details={"variant": variant},
        )


def _task_folder_brief(task: Task) -> int:
    """Tokens of the brief of a task that ships with cutscene; 0 when it has none.

    The brief is cutscene's own data, outside every read root, so it is opened
    with no link followed at any step: a link planted at ``instruction.md``
    is refused, never read.
    """
    try:
        folder = find_task(task.id)
        with safefs.open_read(folder / "instruction.md") as handle:
            raw = handle.read(_BRIEF_BYTES)
    except NotFound:
        return 0
    return estimate_tokens(raw.decode("utf-8", errors="replace"))


def _edl_footage(edl: Edl, config: Config) -> tuple[float, int, int]:
    """Footage minutes, file count and transcript words of an edit list's sources."""
    from cutscene.core.probe import media_for_edl
    from cutscene.schemas.pack import resolve_asset

    pack = None
    if getattr(edl, "pack", None):
        try:
            from cutscene.packs.load import pack_for

            pack = pack_for(edl, config)
        except ImportError:
            pack = None
    media = media_for_edl(edl, config, pack)
    seconds = sum(
        float(info.duration_s or 0.0) for info in media.values() if info.kind in ("video", "audio")
    )
    words = 0
    try:
        from cutscene.core.transcribe import cached_transcript
    except ImportError:
        return seconds / 60.0, len(media), 0
    for sid, info in media.items():
        if info.kind not in ("video", "audio"):
            continue
        real = resolve_asset(edl.sources[sid].path, config, pack)
        transcript = cached_transcript(real, config)
        if transcript is not None:
            words += len(transcript.all_words())
    return seconds / 60.0, len(media), words


def features_for(
    *,
    task: Task | None = None,
    edl: Edl | None = None,
    config: Config,
    variant: str = "guided",
    profile: Profile = DEFAULT_PROFILE,
    mcp: bool = False,
) -> EstimateFeatures:
    """What the estimator knows about a job before it runs.

    From an edit list (an ``Edl``): the length of the timeline, its renditions,
    the length and count of its sources (probed through M1) and the words of
    any transcript already cached for them (M2's cache; nothing is
    transcribed). From a task: the brief's size (``instruction.md``) and, when
    no edit list is given, the length window and renditions of its spec.
    ``mcp`` is also true for the ``mcp`` variant.
    """
    _check_variant(variant)
    footage_minutes = 0.0
    clip_count = 0
    words = 0
    output_seconds = 0.0
    renditions = 1
    handoff = 0
    if edl is not None:
        footage_minutes, clip_count, words = _edl_footage(edl, config)
        output_seconds = float(layout(edl).duration_s)
        renditions = max(1, len(edl.output_renditions()))
    if task is not None:
        handoff = _task_folder_brief(task)
        if edl is None:
            spec = task.spec
            window = [v for v in (spec.duration_min_s, spec.duration_max_s) if v is not None]
            output_seconds = sum(window) / len(window) if window else 0.0
            renditions = max(1, len(spec.renditions))
    return EstimateFeatures(
        footage_minutes=round(footage_minutes, 3),
        clip_count=clip_count,
        transcript_words=words,
        output_seconds=round(output_seconds, 3),
        rendition_count=renditions,
        handoff_tokens=handoff,
        variant=variant,
        mcp=mcp or variant == "mcp",
        profile=profile,
    )


def record_features(record: RunRecord) -> EstimateFeatures:
    """A past run's features: ``extra["features"]`` when the runner stored it, else what the record shows."""
    stored = record.extra.get("features") if isinstance(record.extra, dict) else None
    if isinstance(stored, dict):
        try:
            return EstimateFeatures.model_validate(stored)
        except ValidationError:
            pass
    durations = [o.duration_s for o in record.outputs if o.duration_s]
    renditions = {o.rendition for o in record.outputs if o.rendition}
    return EstimateFeatures(
        output_seconds=max(durations) if durations else 0.0,
        rendition_count=max(1, len(renditions)),
        variant=record.variant,
        mcp=record.variant == "mcp",
        profile=record.profile,
    )


def relevant_history(
    records: Sequence[RunRecord], *, family: str | None = None, harness: str | None = None
) -> list[RunRecord]:
    """Finished runs with token counts, of one task family and one harness when those are given."""
    out = []
    for r in records:
        if r.outcome != "finished" or r.tokens.total <= 0:
            continue
        if family is not None and r.family != family:
            continue
        if harness is not None and r.harness != harness:
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------- shared helpers


def _same_model(a: str, b: str, snapshot: PriceSnapshot) -> bool:
    if a.strip().lower() == b.strip().lower():
        return True
    ea, eb = snapshot.find(a), snapshot.find(b)
    return ea is not None and eb is not None and ea.id == eb.id


def _scale(tokens: TokenCounts, factor: float) -> TokenCounts:
    def s(v: int | None) -> int | None:
        return None if v is None else int(round(v * factor))

    short, long_ = s(tokens.cache_write_short), s(tokens.cache_write_long)
    write = (
        (short or 0) + (long_ or 0)
        if short is not None or long_ is not None
        else s(tokens.cache_write) or 0
    )
    return TokenCounts(
        input=s(tokens.input) or 0,
        cache_read=s(tokens.cache_read) or 0,
        cache_write=write,
        cache_write_short=short,
        cache_write_long=long_,
        output=s(tokens.output) or 0,
        reasoning=s(tokens.reasoning),
        reasoning_in_output=tokens.reasoning_in_output,
        image=s(tokens.image),
    )


def _round_tokens(value: float) -> float:
    return float(round(value, -3)) if value >= 10_000 else float(round(value))


def _usd(value: float) -> float:
    return round(value, 2)


def _minutes(value: float) -> float:
    return round(value, 1)


def _range(low: float, mid: float | None, high: float, rounder: Any) -> Range:
    """Low and high as given (the observed minimum and maximum), and the middle as fitted.

    The middle is never folded into low or high: the label says they are the
    observed minimum and maximum, so a fitted median outside them stays
    outside, and the caller adds a note.
    """
    lo, hi = min(low, high), max(low, high)
    return Range(low=rounder(lo), mid=rounder(mid) if mid is not None else None, high=rounder(hi))


QUOTE_TOKENS = 16
"""A caller's value quoted back in a note or a message is cut to this many estimated tokens (docs/internals/contracts.md 2, rule 2)."""


def _quote(value: str) -> str:
    return fit_tokens(value, QUOTE_TOKENS)


def _unpriced_note(model: str, snapshot: PriceSnapshot) -> str:
    return f"no list price for {_quote(model)} in snapshot {snapshot.id}"


def _over_cap(list_usd: Range | None, cap_usd: float | None, notes: list[str]) -> bool:
    if cap_usd is None:
        return False
    if list_usd is None:
        notes.append(f"the ${cap_usd:,.2f} cap could not be checked without a price")
        return False
    top = max(list_usd.high, list_usd.mid) if list_usd.mid is not None else list_usd.high
    return top > cap_usd


# ---------------------------------------------------------------- reference range


def _reference_estimate(
    model: str, features: EstimateFeatures, snapshot: PriceSnapshot, cap_usd: float | None
) -> Estimate:
    notes: list[str] = []
    if features.output_seconds > 0:
        factors = [features.output_seconds / job.output_seconds for job in REFERENCE_JOBS]
    else:
        factors = [1.0 / job.deliverables for job in REFERENCE_JOBS]
        notes.append("deliverable length unknown: scaled per deliverable")
    scaled = [_scale(job.tokens, f) for job, f in zip(REFERENCE_JOBS, factors, strict=True)]
    totals = [float(t.total) for t in scaled]
    rate_job = next(j for j in REFERENCE_JOBS if j.wall_minutes)
    tokens_per_minute = rate_job.tokens.total / float(rate_job.wall_minutes or 1.0)
    notes.append(
        f"minutes from one timed job: {rate_job.tokens.total / 1e6:.1f}M tokens in "
        f"{rate_job.wall_minutes:g} min"
    )
    breakdowns = [price(t, model, snapshot) for t in scaled]
    list_usd: Range | None = None
    if all(b.priced and b.total_usd is not None for b in breakdowns):
        dollars = [float(b.total_usd or 0.0) for b in breakdowns]
        list_usd = _range(min(dollars), None, max(dollars), _usd)
        entry = snapshot.find(model)
        if entry is not None and entry.long_context is not None:
            notes.append("long-context surcharges not included")
    else:
        notes.append(_unpriced_note(model, snapshot))
    over = _over_cap(list_usd, cap_usd, notes)
    return Estimate(
        basis="reference_range",
        label=REFERENCE_LABEL,
        runs=len(REFERENCE_JOBS),
        total_tokens=_range(min(totals), None, max(totals), _round_tokens),
        list_usd=list_usd,
        minutes=_range(
            min(totals) / tokens_per_minute, None, max(totals) / tokens_per_minute, _minutes
        ),
        price_snapshot=snapshot.id,
        over_cap=over,
        notes=notes,
    )


# ---------------------------------------------------------------- the pooled fit


def _feature_row(f: EstimateFeatures) -> list[float]:
    return [
        math.log1p(f.footage_minutes),
        math.log1p(f.clip_count),
        math.log1p(f.transcript_words / 100.0),
        math.log1p(f.output_seconds),
        math.log(max(1, f.rendition_count)),
        math.log1p(f.handoff_tokens / 1000.0),
        1.0 if f.mcp else 0.0,
        1.0 if f.variant == "lean" else 0.0,
        1.0 if f.variant == "tooled" else 0.0,
        1.0 if f.variant == "raw" else 0.0,
    ]


_PROFILE_SHIFTS: tuple[str, ...] = ("token_min", "token_max")


class _Fit:
    """Ridge regression with unpenalized model and profile intercepts and penalized, standardized slopes."""

    def __init__(
        self,
        models: Sequence[str],
        rows: Sequence[EstimateFeatures],
        row_models: Sequence[str],
        y: Sequence[float] | np.ndarray,
    ) -> None:
        self.models = list(models)
        x = np.array([_feature_row(f) for f in rows], dtype=float)
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale = np.where(std > 1e-9, std, 1.0)
        self.active = std > 1e-9
        z = np.where(self.active, (x - self.mean) / self.scale, 0.0)
        fixed = self._fixed(rows, row_models)
        n_fixed, n_slopes = fixed.shape[1], z.shape[1]
        design = np.hstack([fixed, z])
        penalty = np.hstack(
            [np.zeros((n_slopes, n_fixed)), math.sqrt(RIDGE_LAMBDA) * np.eye(n_slopes)]
        )
        a = np.vstack([design, penalty])
        b = np.concatenate([np.asarray(y, dtype=float), np.zeros(n_slopes)])
        self.coef, *_ = np.linalg.lstsq(a, b, rcond=None)

    def _fixed(self, rows: Sequence[EstimateFeatures], row_models: Sequence[str]) -> np.ndarray:
        cols = len(self.models) + len(_PROFILE_SHIFTS)
        out = np.zeros((len(rows), cols))
        for i, (f, m) in enumerate(zip(rows, row_models, strict=True)):
            if m in self.models:
                out[i, self.models.index(m)] = 1.0
            if f.profile in _PROFILE_SHIFTS:
                out[i, len(self.models) + _PROFILE_SHIFTS.index(f.profile)] = 1.0
        return out

    def predict(self, rows: Sequence[EstimateFeatures], row_models: Sequence[str]) -> np.ndarray:
        x = np.array([_feature_row(f) for f in rows], dtype=float)
        z = np.where(self.active, (x - self.mean) / self.scale, 0.0)
        design = np.hstack([self._fixed(rows, row_models), z])
        return cast(np.ndarray, design @ self.coef)


def _conformal_quantile(residuals: Sequence[float], level: float = P90_LEVEL) -> float:
    ordered = sorted(residuals)
    k = math.ceil((len(ordered) + 1) * level)
    return ordered[min(k, len(ordered)) - 1]


def _model_key(record: RunRecord, snapshot: PriceSnapshot) -> str:
    entry = snapshot.find(record.model)
    return entry.id if entry is not None else record.model.strip().lower()


def _record_usd(record: RunRecord, model: str, snapshot: PriceSnapshot) -> float | None:
    if record.list_usd is not None and record.price_snapshot == snapshot.id:
        return float(record.list_usd)
    b = price(record.tokens, model, snapshot)
    return float(b.total_usd) if b.priced and b.total_usd is not None else None


def _mix(records: Sequence[RunRecord], total: float) -> TokenCounts:
    """Tokens by type at ``total``, in the proportions these runs used."""
    summed = TokenCounts.sum(r.tokens for r in records)
    if summed.total <= 0:
        return TokenCounts()
    return _scale(summed, total / summed.total)


def _split(records: Sequence[RunRecord], keys: Sequence[str]) -> tuple[list[int], list[int]]:
    """Train and calibration indices: within each model, runs alternate between the halves in run_id order."""
    train: list[int] = []
    cal: list[int] = []
    by_model: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        by_model.setdefault(k, []).append(i)
    for idx in by_model.values():
        idx.sort(key=lambda i: (records[i].run_id, records[i].attempt))
        for j, i in enumerate(idx):
            (train if j % 2 == 0 else cal).append(i)
    return sorted(train), sorted(cal)


def _cross_coverage(
    keys: Sequence[str], feats: Sequence[EstimateFeatures], y: np.ndarray, folds: int
) -> float:
    """Share of runs under a 90% bound computed without them, from cross-fitted residuals."""
    n = len(y)
    residual = np.zeros(n)
    for fold in range(folds):
        test = [i for i in range(n) if i % folds == fold]
        train = [i for i in range(n) if i % folds != fold]
        fit = _Fit(sorted(set(keys)), [feats[i] for i in train], [keys[i] for i in train], y[train])
        residual[test] = y[test] - fit.predict([feats[i] for i in test], [keys[i] for i in test])
    covered = 0
    for i in range(n):
        others = [float(residual[j]) for j in range(n) if j != i]
        if residual[i] <= _conformal_quantile(others):
            covered += 1
    return covered / n


def _fitted_estimate(
    model: str,
    features: EstimateFeatures,
    pooled: Sequence[RunRecord],
    snapshot: PriceSnapshot,
    cap_usd: float | None,
) -> Estimate:
    target = snapshot.find(model)
    target_key = target.id if target is not None else model.strip().lower()
    keys = [_model_key(r, snapshot) for r in pooled]
    mine = [r for r, k in zip(pooled, keys, strict=True) if k == target_key]
    feats = [record_features(r) for r in pooled]
    models = sorted(set(keys))
    y_tokens = np.log(np.array([float(r.tokens.total) for r in pooled]))
    timed = [i for i, r in enumerate(pooled) if r.wall_minutes > 0]
    y_minutes = np.log(np.array([pooled[i].wall_minutes for i in timed]))

    token_fit = _Fit(models, feats, keys, y_tokens)
    mid_tokens = float(np.exp(token_fit.predict([features], [target_key])[0]))
    observed = [float(r.tokens.total) for r in mine]
    total_range = _range(min(observed), mid_tokens, max(observed), _round_tokens)
    notes: list[str] = []
    if not min(observed) <= mid_tokens <= max(observed):
        notes.append("fitted median outside the observed range")

    mid_minutes: float | None = None
    mine_minutes = [r.wall_minutes for r in mine if r.wall_minutes > 0]
    if timed and mine_minutes:
        fit_minutes = _Fit(models, [feats[i] for i in timed], [keys[i] for i in timed], y_minutes)
        mid_minutes = float(np.exp(fit_minutes.predict([features], [target_key])[0]))
        minutes = _range(min(mine_minutes), mid_minutes, max(mine_minutes), _minutes)
    else:
        minutes = Range(low=0.0, high=0.0)
        notes.append("no timed run of this model")

    mid_counts = _mix(mine, mid_tokens)
    list_usd: Range | None = None
    mid_usd: float | None = None
    breakdown = price(mid_counts, model, snapshot)
    dollars = [_record_usd(r, model, snapshot) for r in mine]
    if breakdown.priced and breakdown.total_usd is not None and all(d is not None for d in dollars):
        ratios = []
        for r, d in zip(mine, dollars, strict=True):
            short = price(r.tokens, model, snapshot)
            if d is not None and short.priced and short.total_usd:
                ratios.append(d / float(short.total_usd))
        surcharge = statistics.median(ratios) if ratios else 1.0
        mid_usd = float(breakdown.total_usd) * surcharge
        known = [float(d) for d in dollars if d is not None]
        list_usd = _range(min(known), mid_usd, max(known), _usd)
    else:
        notes.append(_unpriced_note(model, snapshot))

    n = len(pooled)
    p90: P90 | None = None
    if n >= MIN_RUNS_FOR_P90:
        train, cal = _split(pooled, keys)
        half = _Fit(models, [feats[i] for i in train], [keys[i] for i in train], y_tokens[train])
        res = y_tokens[cal] - half.predict([feats[i] for i in cal], [keys[i] for i in cal])
        q = _conformal_quantile([float(v) for v in res])
        bound_tokens = float(np.exp(half.predict([features], [target_key])[0] + q))
        bound_minutes = 0.0
        timed_set = set(timed)
        t_train = [i for i in train if i in timed_set]
        t_cal = [i for i in cal if i in timed_set]
        if t_train and t_cal and mid_minutes is not None:
            ym = np.log(np.array([pooled[i].wall_minutes for i in range(n)]).clip(min=1e-6))
            half_m = _Fit(
                models, [feats[i] for i in t_train], [keys[i] for i in t_train], ym[t_train]
            )
            res_m = ym[t_cal] - half_m.predict([feats[i] for i in t_cal], [keys[i] for i in t_cal])
            q_m = _conformal_quantile([float(v) for v in res_m])
            bound_minutes = float(np.exp(half_m.predict([features], [target_key])[0] + q_m))
        coverage = _cross_coverage(keys, feats, y_tokens, min(CROSS_FOLDS, n))
        p90 = P90(
            total_tokens=_round_tokens(bound_tokens),
            list_usd=_usd(mid_usd * bound_tokens / mid_tokens) if mid_usd is not None else None,
            minutes=_minutes(bound_minutes),
            coverage=round(coverage, 3),
            n=n,
        )

    others = len({k for k in keys if k != target_key})
    label = f"fitted median from {len(mine)} runs of this model"
    if others:
        label += f" and {n - len(mine)} of {others} other model" + ("s" if others > 1 else "")
    label += " (min, max observed)"
    if p90 is not None:
        label += f"; p90 split-conformal, n = {n}"
    over = _over_cap(list_usd, cap_usd, notes)
    return Estimate(
        basis="fitted_p90" if p90 is not None else "fitted",
        label=label,
        runs=n,
        total_tokens=total_range,
        tokens=mid_counts,
        list_usd=list_usd,
        minutes=minutes,
        p90=p90,
        price_snapshot=snapshot.id,
        over_cap=over,
        notes=notes,
    )


def estimate(
    model: str,
    *,
    harness: str = "claude-code",
    features: EstimateFeatures,
    history: Sequence[RunRecord] = (),
    snapshot: PriceSnapshot | None = None,
    cap_usd: float | None = None,
) -> Estimate:
    """Tokens, dollars and minutes for one run of ``model`` through ``harness``, before it starts.

    ``history`` holds past run records; pass the runs of the task's family
    (:func:`relevant_history` filters them). Only finished runs with token
    counts and the same harness are used. With no such run of ``model`` the
    estimate is the reference range; otherwise it is fitted (see the module
    docstring). ``over_cap`` is true when the high end of ``list_usd`` is
    above ``cap_usd``.
    """
    if harness not in HARNESSES:
        raise InvalidInput(
            f"harness {harness!r} is not one of {', '.join(HARNESSES)}", fix='use "claude-code"'
        )
    snap = snapshot if snapshot is not None else load_snapshot()
    pooled = relevant_history(history, harness=harness)
    if not any(_same_model(r.model, model, snap) for r in pooled):
        return _reference_estimate(model, features, snap, cap_usd)
    return _fitted_estimate(model, features, pooled, snap, cap_usd)


# ---------------------------------------------------------------- calibration


class Calibration(Model):
    """How past estimates compared with what the runs used. Reported beside every fitted estimate."""

    n: int = Field(ge=0, description="Finished runs that carry the estimate made before them.")
    mdape: float | None = Field(
        default=None,
        description="Median absolute percentage error of the fitted median total tokens. None without a fitted estimate.",
        json_schema_extra=unit("fraction"),
    )
    mdape_usd: float | None = Field(
        default=None,
        description="The same for list-price dollars, over runs with both a fitted and an actual price.",
        json_schema_extra=unit("fraction"),
    )
    in_range: float | None = Field(
        default=None,
        description="Share of runs whose total tokens fell inside the predicted low and high.",
        json_schema_extra=unit("fraction"),
    )
    p90_coverage: float | None = Field(
        default=None,
        description="Share of runs with a dollar p90 that came in under it. Near 0.9 when the bound is honest.",
        json_schema_extra=unit("fraction"),
    )
    p90_n: int = Field(default=0, ge=0, description="Runs behind p90_coverage.")


def calibration(records: Sequence[RunRecord]) -> Calibration:
    """Compare each finished run with the estimate stored in it (``RunRecord.estimate``)."""
    rows = [r for r in records if r.outcome == "finished" and r.estimate is not None]
    token_errors: list[float] = []
    usd_errors: list[float] = []
    inside: list[bool] = []
    under: list[bool] = []
    for r in rows:
        est = r.estimate
        if est is None:
            continue
        actual = float(r.tokens.total)
        if est.total_tokens_mid and actual > 0:
            token_errors.append(abs(est.total_tokens_mid - actual) / actual)
        if est.list_usd_mid and r.list_usd:
            usd_errors.append(abs(est.list_usd_mid - r.list_usd) / r.list_usd)
        if est.total_tokens_low is not None and est.total_tokens_high is not None:
            inside.append(est.total_tokens_low <= actual <= est.total_tokens_high)
        if est.list_usd_p90 is not None and r.list_usd is not None:
            under.append(r.list_usd <= est.list_usd_p90)
    return Calibration(
        n=len(rows),
        mdape=round(statistics.median(token_errors), 4) if token_errors else None,
        mdape_usd=round(statistics.median(usd_errors), 4) if usd_errors else None,
        in_range=round(sum(inside) / len(inside), 4) if inside else None,
        p90_coverage=round(sum(under) / len(under), 4) if under else None,
        p90_n=len(under),
    )


# ---------------------------------------------------------------- the tool


def _history(ctx: ToolContext, family: str | None, harness: str) -> tuple[list[RunRecord], int]:
    """Past runs from every ledger S1 finds, and how many ledgers were skipped.

    Each ledger is read through the configuration's read roots and never
    through a link (``read_ledger(path, config=...)``), so a ledger listed in
    ``CUTSCENE_LEDGER`` or planted as a link to a file outside the roots is
    skipped, not read. Records are kept once per ``(run_id, attempt)``, the
    last one read winning, as S1's ``load_results`` keeps them.
    """
    try:
        results = importlib.import_module("cutscene.bench.results")
    except ImportError:
        return [], 0
    order: list[tuple[str, int]] = []
    kept: dict[tuple[str, int], RunRecord] = {}
    skipped = 0
    for path in results.find_ledgers(ctx.config):
        try:
            records = read_ledger(path, config=ctx.config)
        except PathRefused:
            skipped += 1
            continue
        for record in records:
            key = (record.run_id, record.attempt)
            if key not in kept:
                order.append(key)
            kept[key] = record
    found = [kept[key] for key in order]
    return relevant_history(found, family=family, harness=harness), skipped


@tool(name="estimate_cost")
def estimate_cost_tool(args: EstimateCostInput, ctx: ToolContext) -> EstimateCostOutput:
    """Estimate one run from a task or an edit list, with the runs already in the ledgers as history."""
    if args.task is None and args.edl is None:
        raise InvalidInput(
            "give a task or an edit list to size the job from",
            fix='add "task": "talking_head", or "edl": "edit.json"',
        )
    if args.harness not in HARNESSES:
        raise InvalidInput(
            f"harness {_quote(args.harness)!r} is not one of {', '.join(HARNESSES)}",
            fix='use "claude-code"',
        )
    _check_variant(args.variant)
    if not args.model.strip():
        raise InvalidInput("model is empty", fix='use a model id such as "claude-opus-5-5"')
    task = load_task(find_task(args.task)) if args.task is not None else None
    edl = load_edl(args.edl, ctx.config) if args.edl is not None else None
    features = features_for(
        task=task, edl=edl, config=ctx.config, variant=args.variant, mcp=args.variant == "mcp"
    )
    family = None
    if task is not None:
        family = task.family or FAMILIES.get(task.spec.format)
    history, skipped = _history(ctx, family, args.harness)
    result = estimate(args.model, harness=args.harness, features=features, history=history)
    if skipped:
        note = (
            f"{skipped} ledger(s) outside the read roots or behind a link were skipped; "
            "add their folder with --root to use them"
        )
        result = result.model_copy(update={"notes": [*result.notes, note]})
    return result

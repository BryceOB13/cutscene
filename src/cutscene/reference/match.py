"""Scoring an edit against a measured style: ``compare``, ``merge``, ``match`` and closeness.

Owned by module R1. docs/reference-edits.md describes the scores for users. The rules:

- ``compare`` is the one definition of "within": ``abs(measured - value) <=
  tolerance``. Distance is ``z = abs(measured - value) / tolerance``.
- A target is applicable when its confidence is at least 0.3 and it was
  measured on the edit, or it belongs to a feature the reference has and the
  edit lacks (then it counts as missed). ``score`` is targets within over
  applicable targets, the number the ``style_<target>`` checks agree with.
  Leaving a feature out never raises it.
- Closeness (0 to 100, labeled unvalidated) is ``100 x (1 - sum(w c D) /
  sum(w c))`` over the twelve groups with a measured target, where a target's
  bounded distance is ``u = z / (z + 2)``, ``D`` is a group's confidence-
  weighted mean of ``u`` (1.0 when the reference has the group's feature and
  the edit does not, or the reverse), ``c`` the mean confidence of its
  targets and ``w`` its prior weight (weight set ``prior-1``).
- Misses are ordered by confidence x z / (z + 2), at most ``MISS_LIMIT``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from cutscene.config import Config, cache_key
from cutscene.core.edl import Edl
from cutscene.errors import ToolError
from cutscene.reference._detect.targets import CLOSENESS_GROUPS, GROUP_LABELS, PRESENCE, TABLE
from cutscene.reference.models import (
    USED_CONFIDENCE,
    GroupDistance,
    Match,
    MatchDoc,
    MatchRow,
    TargetMatch,
    confidence_of,
    has_confidence_field,
    make_target,
    method_of,
)
from cutscene.schemas.pack import StyleSource, StyleTarget, StyleTargets

__all__ = ["GROUP_WEIGHTS", "MISS_LIMIT", "WEIGHTS", "compare", "match", "match_values", "merge"]

WEIGHTS = "prior-1"
"""The name of the weight set every report records. Priors, not fitted values."""

GROUP_WEIGHTS: Mapping[str, int] = {
    "pacing": 4,
    "captions_look": 3,
    "color": 3,
    "captions_cadence": 2,
    "punch_in": 2,
    "rhythm": 2,
    "loudness": 2,
    "music": 2,
    "open_close": 2,
    "graphics": 1,
    "transitions": 1,
    "framing": 1,
}

MISS_LIMIT = 8
_GROUP_PRESENCE = {
    "captions_cadence": "captions_present",
    "captions_look": "captions_present",
    "graphics": "graphic_present",
    "music": "music_present",
}
_EPS = 1e-9


def _miss_limit() -> int:
    from cutscene.schemas import tools as tool_models

    return int(getattr(tool_models, "MISS_LIMIT", MISS_LIMIT))


def compare(target: StyleTarget, measured: float | None) -> TargetMatch:
    """One target against one measured value: within, distance in tolerances and the target's confidence."""
    conf = confidence_of(target)
    if measured is None or not math.isfinite(float(measured)):
        return TargetMatch(
            name=target.name,
            unit=target.unit,
            target=target.value,
            tolerance=target.tolerance,
            measured=None,
            within=None,
            distance=None,
            confidence=conf,
        )
    gap = abs(float(measured) - float(target.value))
    within = gap <= float(target.tolerance) + _EPS
    if target.tolerance > 0:
        z = gap / float(target.tolerance)
    else:
        z = 0.0 if gap <= _EPS else 1e6
    return TargetMatch(
        name=target.name,
        unit=target.unit,
        target=target.value,
        tolerance=target.tolerance,
        measured=float(measured),
        within=within,
        distance=round(z, 4),
        confidence=conf,
    )


def merge(styles: Sequence[StyleTargets]) -> StyleTargets:
    """A house style from several references, by target name.

    Value: the members' median. Tolerance: the larger of the members' median
    tolerance and half their spread. ``n``: the members that have the target.
    Confidence: mean member confidence x 1 / (1 + spread / tolerance) x
    (members with the target / members). A target the references disagree on
    falls under 0.3 and stops driving anything. Without a ``confidence`` field
    on ``StyleTarget``, such targets are left out.
    """
    if not styles:
        return StyleTargets()
    if len(styles) == 1:
        return styles[0]
    names: list[str] = []
    for s in styles:
        for t in s.targets:
            if t.name not in names:
                names.append(t.name)
    keep_low = has_confidence_field()
    out: list[StyleTarget] = []
    for name in names:
        have = [t for s in styles for t in s.targets if t.name == name]
        vals = np.array([t.value for t in have], dtype=float)
        tol = float(np.median([t.tolerance for t in have]))
        spread = float(vals.max() - vals.min()) if len(vals) > 1 else 0.0
        agreement = 1.0 / (1.0 + spread / tol) if tol > 0 else (1.0 if spread == 0 else 0.0)
        conf = (
            float(np.mean([confidence_of(t) for t in have])) * agreement * (len(have) / len(styles))
        )
        if conf < USED_CONFIDENCE and not keep_low:
            continue
        method = method_of(have[0])
        out.append(
            make_target(
                name,
                round(float(np.median(vals)), 4),
                round(max(tol, spread / 2.0), 4),
                have[0].unit,
                n=len(have),
                method=f"{method}; merged from {len(have)} references"
                if method
                else f"merged from {len(have)} references",
                confidence=round(conf, 2),
                hard=any(t.hard for t in have),
            )
        )
    sources: dict[str, StyleSource] = {}
    for s in styles:
        for src in s.sources:
            sources[src.file] = src
    return StyleTargets(targets=out, sources=[sources[k] for k in sorted(sources)])


def _group(name: str) -> str:
    spec = TABLE.get(name)
    return spec.group if spec is not None else "other"


def match_values(
    style: StyleTargets,
    measured: Mapping[str, float],
    reasons: Mapping[str, str] | None = None,
) -> MatchDoc:
    """The ``match/1`` document of an edit's measured values against a style."""
    reasons = reasons or {}
    by_name = {t.name: t for t in style.targets}
    rows: list[MatchRow] = []
    absent_features: set[str] = set()
    for presence, dependents in PRESENCE.items():
        ref = by_name.get(presence)
        got = measured.get(presence)
        if ref is not None and confidence_of(ref) >= USED_CONFIDENCE and got is not None:
            if (ref.value >= 0.5) != (got >= 0.5):
                absent_features.update(dependents)
    unmeasured: dict[str, list[str]] = {}
    for t in style.targets:
        conf = confidence_of(t)
        cm = compare(t, measured.get(t.name))
        applicable = conf >= USED_CONFIDENCE and (
            cm.measured is not None or t.name in absent_features
        )
        within = cm.within
        note = None
        if t.name in absent_features and cm.measured is None:
            within = False
            note = "the reference has this feature and the edit does not, or the reverse"
        if conf >= USED_CONFIDENCE and not applicable:
            reason = reasons.get(t.name, "not measured on the edit")
            unmeasured.setdefault(reason, []).append(t.name)
        rows.append(
            MatchRow(
                name=t.name,
                unit=t.unit,
                target=t.value,
                tolerance=t.tolerance,
                measured=cm.measured,
                within=within if applicable else cm.within,
                distance=cm.distance,
                confidence=conf,
                group=_group(t.name),
                applicable=applicable,
                note=note,
            )
        )
    app = [r for r in rows if r.applicable]
    within_n = sum(1 for r in app if r.within)
    groups: dict[str, GroupDistance] = {}
    possible: list[str] = []
    for g in CLOSENESS_GROUPS:
        grows = [
            r
            for r in rows
            if r.group == g
            and TABLE.get(r.name) is not None
            and TABLE[r.name].closeness
            and r.confidence >= USED_CONFIDENCE
        ]
        if not grows:
            continue
        possible.append(g)
        pres = _GROUP_PRESENCE.get(g)
        prow = next((r for r in rows if r.name == pres), None) if pres else None
        weight = GROUP_WEIGHTS[g]
        if (
            prow is not None
            and prow.applicable
            and prow.measured is not None
            and prow.within is False
        ):
            groups[g] = GroupDistance(
                distance=1.0,
                confidence=round(float(np.mean([r.confidence for r in grows])), 3),
                weight=weight,
                measured=0,
                targets=len(grows),
                note="present on one side only",
            )
            continue
        have = [r for r in grows if r.distance is not None]
        if not have:
            continue
        c = np.array([r.confidence for r in have], dtype=np.float64)
        dists = [float(r.distance or 0.0) for r in have]
        u = np.array([d / (d + 2.0) for d in dists], dtype=np.float64)
        groups[g] = GroupDistance(
            distance=round(float((c * u).sum() / c.sum()), 4),
            confidence=round(float(c.mean()), 3),
            weight=weight,
            measured=len(have),
            targets=len(grows),
        )
    wsum = sum(v.weight * v.confidence for v in groups.values())
    closeness = None
    if wsum > 0:
        dist = sum(v.weight * v.confidence * v.distance for v in groups.values()) / wsum
        closeness = round(100.0 * (1.0 - dist), 1)
    coverage = round(
        sum(GROUP_WEIGHTS[g] for g in groups) / max(1, sum(GROUP_WEIGHTS[g] for g in possible)), 3
    )
    worst = max(groups.items(), key=lambda kv: (kv[1].distance, kv[1].weight), default=None)
    unmeasured_lines = []
    for reason, names in unmeasured.items():
        labels: list[str] = []
        for n in names:
            lab = GROUP_LABELS.get(_group(n), _group(n))
            if lab not in labels:
                labels.append(lab)
        plural = "target" if len(names) == 1 else "targets"
        unmeasured_lines.append(f"{reason}: {len(names)} {plural} ({', '.join(labels)})")
    return MatchDoc(
        score=round(within_n / len(app), 4) if app else 0.0,
        within=within_n,
        applicable=len(app),
        total=len(style.targets),
        closeness=closeness,
        worst_group=GROUP_LABELS.get(worst[0], worst[0]) if worst else None,
        worst_group_distance=worst[1].distance if worst else None,
        coverage=coverage,
        weights=WEIGHTS,
        groups=groups,
        unmeasured=sorted(unmeasured_lines),
        targets=rows,
    )


def ranked_misses(doc: MatchDoc) -> list[TargetMatch]:
    """Applicable misses with confidence 0.3 or more and a measured value, by confidence x z / (z + 2)."""
    out = []
    for r in doc.targets:
        if (
            not r.applicable
            or r.within is not False
            or r.measured is None
            or r.confidence < USED_CONFIDENCE
        ):
            continue
        z = float(r.distance) if r.distance is not None else 1e6
        out.append(
            (
                -(r.confidence * z / (z + 2.0)),
                r.name,
                TargetMatch(
                    name=r.name,
                    unit=r.unit,
                    target=r.target,
                    tolerance=r.tolerance,
                    measured=r.measured,
                    within=False,
                    distance=r.distance,
                    confidence=r.confidence,
                ),
            )
        )
    out.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in out]


def _style_hash(style: StyleTargets) -> str:
    return hashlib.sha256(json.dumps(style.to_json_dict(), sort_keys=True).encode()).hexdigest()[
        :16
    ]


def match(video: Path, style: StyleTargets, *, config: Config, edl: Edl | None = None) -> Match:
    """Measure a rendered edit with the reference analyzer and score it against ``style``.

    With ``edl``, the targets an edit list gives exactly (shot lengths, cuts,
    transitions, punch-ins, captions, the end card) come from it, through
    :func:`cutscene.reference.rules.edl_values`, and the rest from the file.
    """
    return match_with(video, style, config=config, edl=edl)


def match_with(
    video: Path,
    style: StyleTargets,
    *,
    config: Config,
    edl: Edl | None = None,
    progress: object = None,
    cancelled: object = None,
) -> Match:
    """:func:`match` with the progress and cancellation hooks the tool passes."""
    from cutscene.core.probe import file_fingerprint
    from cutscene.reference.measure import measure_with_reasons

    if not style.targets:
        raise ToolError(
            "the style has no targets", code="nothing_measured", fix="analyze a reference first"
        )
    path = config.resolve_read(video, kind="file")
    values, reasons = measure_with_reasons(
        path,
        config=config,
        progress=progress if callable(progress) else None,
        cancelled=cancelled if callable(cancelled) else None,
    )
    edl_key = None
    if edl is not None:
        from cutscene.core.edl import edl_sha256, layout
        from cutscene.reference.rules import edl_values

        values = {**values, **edl_values(edl, layout(edl))}
        edl_key = edl_sha256(edl)
    doc = match_values(style, values, reasons)
    if doc.applicable == 0:
        raise ToolError(
            "no target of the style could be measured on the edit",
            code="nothing_measured",
            fix="score a rendered video with picture and sound",
        )
    sha, _ = file_fingerprint(path, config)
    key = cache_key(sha, _style_hash(style), edl_key, WEIGHTS)
    out = config.cache_path("reference", f"match{key}", ".json")
    out.write_text(
        json.dumps(doc.to_json_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    misses = ranked_misses(doc)
    limit = _miss_limit()
    warnings: list[str] = []
    groups_have = len(doc.groups)
    groups_all = sum(
        1
        for g in CLOSENESS_GROUPS
        if any(r.group == g and r.confidence >= USED_CONFIDENCE for r in doc.targets)
    )
    if doc.coverage < 0.5:
        warnings.append(f"The score rests on {groups_have} of {groups_all} groups.")
    return Match(
        score=doc.score,
        measured=doc.applicable,
        total=doc.total,
        misses=misses[:limit],
        path=config.display_path(out),
        closeness=doc.closeness,
        worst_group=doc.worst_group,
        coverage=doc.coverage,
        unmeasured=doc.unmeasured,
        within=doc.within,
        more_misses=max(0, len(misses) - limit),
        warnings=warnings,
    )

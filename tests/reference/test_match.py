"""Gate (d) on the score: compare, merge, applicability, misses, closeness and the known-answer ladders."""

from __future__ import annotations

from pathlib import Path

import pytest

from cutscene.config import Config
from cutscene.reference._detect.targets import TABLE, tolerance
from cutscene.reference.match import compare, match_values, merge, ranked_misses
from cutscene.reference.models import confidence_of, has_confidence_field, make_target
from cutscene.schemas.pack import StyleSource, StyleTargets


def _style(values: dict[str, float], conf: float = 0.9, ref: str = "a" * 16) -> StyleTargets:
    return StyleTargets(
        targets=[
            make_target(n, v, tolerance(n, v), TABLE[n].unit, confidence=conf)
            for n, v in values.items()
        ],
        sources=[StyleSource(file=f"reference:{ref}", kind="render")],
    )


def _detail(path: str, config: Config) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(config.base_dir) / p


HOUSE = {
    "shot_length_median_s": 2.0,
    "shot_length_iqr_s": 0.6,
    "cuts_per_minute": 28.0,
    "captions_present": 1.0,
    "caption_center_y_share": 0.71,
    "caption_cue_length_median_s": 1.2,
    "caption_words_per_cue_median": 4.0,
    "graphic_present": 1.0,
    "graphic_x_share": 0.05,
    "graphic_y_share": 0.05,
    "graphic_w_share": 0.2,
    "music_present": 1.0,
    "music_under_voice_db": 12.0,
    "integrated_lufs": -14.0,
    "luma_p50": 0.45,
    "end_card_present": 1.0,
    "end_card_length_s": 1.5,
}


def test_compare_is_the_one_definition_of_within() -> None:
    t = make_target("integrated_lufs", -14.0, 1.0, "LUFS", confidence=0.95)
    assert compare(t, -15.0).within is True
    assert compare(t, -15.0001).within is False
    m = compare(t, -16.0)
    assert m.distance == 2.0 and m.within is False
    none = compare(t, None)
    assert none.within is None and none.distance is None


def test_merge_takes_the_median_and_discounts_disagreement() -> None:
    a = _style({"caption_center_y_share": 0.70, "shot_length_median_s": 2.0}, ref="a" * 16)
    b = _style({"caption_center_y_share": 0.71, "shot_length_median_s": 6.0}, ref="b" * 16)
    c = _style({"caption_center_y_share": 0.72, "shot_length_median_s": 9.0}, ref="c" * 16)
    house = merge([a, b, c])
    got = {t.name: t for t in house.targets}
    assert got["caption_center_y_share"].value == pytest.approx(0.71)
    assert got["caption_center_y_share"].n == 3
    assert len(house.sources) == 3
    if has_confidence_field():
        assert confidence_of(got["caption_center_y_share"]) >= 0.3
        assert confidence_of(got["shot_length_median_s"]) < 0.3
    else:
        assert "shot_length_median_s" not in got


def test_a_style_scores_one_against_itself() -> None:
    doc = match_values(_style(HOUSE), dict(HOUSE))
    assert doc.score == 1.0 and doc.closeness == 100.0 and doc.applicable == len(HOUSE)
    assert doc.weights == "prior-1" and doc.closeness_label == "unvalidated"


def test_removing_captions_logo_or_music_never_raises_the_score() -> None:
    style = _style(HOUSE)
    near = dict(HOUSE)
    near["shot_length_median_s"] = 2.4
    near["luma_p50"] = 0.5
    base = match_values(style, near)
    for feature, dependents in (
        (
            "captions_present",
            (
                "caption_center_y_share",
                "caption_cue_length_median_s",
                "caption_words_per_cue_median",
            ),
        ),
        ("graphic_present", ("graphic_x_share", "graphic_y_share", "graphic_w_share")),
        ("music_present", ("music_under_voice_db",)),
    ):
        edit = {k: v for k, v in near.items() if k not in dependents}
        edit[feature] = 0.0
        doc = match_values(style, edit)
        assert doc.score <= base.score, feature
        assert (
            doc.closeness is not None
            and base.closeness is not None
            and doc.closeness <= base.closeness
        )
        assert doc.applicable == base.applicable


def test_misses_skip_low_confidence_and_lead_with_the_farthest() -> None:
    targets = [
        make_target("shot_length_median_s", 2.0, 0.5, "seconds", confidence=0.9),
        make_target("integrated_lufs", -14.0, 1.0, "LUFS", confidence=0.95),
    ]
    if has_confidence_field():
        targets.append(make_target("chroma_mean", 20.0, 3.0, "C*ab", confidence=0.2))
    style = StyleTargets(targets=targets)
    doc = match_values(
        style, {"shot_length_median_s": 4.0, "integrated_lufs": -15.5, "chroma_mean": 60.0}
    )
    misses = ranked_misses(doc)
    names = [m.name for m in misses]
    assert "chroma_mean" not in names
    assert names == ["shot_length_median_s", "integrated_lufs"]


def test_half_shot_length_style_misses_pacing_first() -> None:
    edit = dict(HOUSE)
    style = dict(HOUSE)
    style["shot_length_median_s"] = 1.0
    style["cuts_per_minute"] = 56.0
    doc = match_values(_style(style), edit)
    assert doc.score < 1.0
    assert ranked_misses(doc)[0].name in ("shot_length_median_s", "cuts_per_minute")
    assert doc.worst_group == "pacing"


def test_the_bounded_distance_rises_without_saturating() -> None:
    style = _style({"shot_length_median_s": 0.5, "cuts_per_minute": 120.0})
    last = -1.0
    for interval in (1.0, 2.0, 4.0, 8.0):
        doc = match_values(
            style, {"shot_length_median_s": interval, "cuts_per_minute": 60.0 / interval}
        )
        d = doc.groups["pacing"].distance
        assert d > last
        last = d
    assert last < 1.0

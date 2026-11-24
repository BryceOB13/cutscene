"""M10: measuring an edit list's style, deriving targets from past edits, merging them."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pytest

from cutscene.core.edl import Edl, layout, load_edl
from cutscene.packs.derive import (
    BEAT_TOLERANCE_S,
    derive_from_measurements,
    derive_style,
    measure_cues,
    measure_edl_style,
    merge_style,
    tolerance_for,
)
from cutscene.schemas.audio import LoudnessReport
from cutscene.schemas.pack import STYLE_TARGETS, StyleSource, StyleTarget, StyleTargets
from cutscene.schemas.transcript import TimelineWord

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "edl"


def example(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return data


def edl(name: str) -> Edl:
    return load_edl(example(name))


def test_lineup_shot_lengths_and_cut_count_follow_the_layout() -> None:
    doc = edl("lineup")
    lay = layout(doc)
    shots = [
        s.end_s - s.start_s
        for s, seg in zip(lay.spans, doc.video, strict=True)
        if seg.kind != "card"
    ]
    measured = measure_edl_style(doc)
    assert measured["shot_length_median_s"] == pytest.approx(median(shots))
    assert measured["shot_length_min_s"] == pytest.approx(min(shots))
    assert measured["shot_length_max_s"] == pytest.approx(max(shots))
    assert measured["duration_s"] == pytest.approx(lay.duration_s)
    cuts = len(lay.cut_frames) - 2
    assert cuts == len(doc.video) - 1
    assert measured["cuts_per_minute"] == pytest.approx(cuts * 60.0 / lay.duration_s)
    assert measured["end_card_length_s"] == pytest.approx(
        lay.spans[-1].end_s - lay.spans[-1].start_s
    )
    assert measured["shot_length_iqr_s"] == pytest.approx(0.25)
    assert measured["speed_change_share"] == 0.0


def test_every_measured_name_is_a_style_target() -> None:
    for name in ("lineup", "ramp", "talking_head", "talking_head_pack"):
        assert set(measure_edl_style(edl(name))) <= set(STYLE_TARGETS)


def test_ramp_measures_speed_use_and_punch_in() -> None:
    measured = measure_edl_style(edl("ramp"))
    assert measured["speed_change_share"] == pytest.approx(1.0)
    assert 0.5 < measured["slow_motion_share"] < 1.0
    assert measured["punch_in_median"] == pytest.approx(1.2)
    assert "end_card_length_s" not in measured
    assert "caption_cue_length_median_s" not in measured


def test_talking_head_measures_transitions_card_zoom_and_captions() -> None:
    doc = edl("talking_head_pack")
    measured = measure_edl_style(doc)
    assert measured["dissolve_share"] == pytest.approx(1 / 4)
    assert measured["transition_length_median_s"] == pytest.approx(0.3)
    assert measured["end_card_length_s"] == pytest.approx(1.2)
    assert measured["punch_in_median"] == pytest.approx(1.1)
    assert doc.captions is not None
    lengths = [c.to - c.from_ for c in doc.captions.cues]
    assert measured["caption_cue_length_median_s"] == pytest.approx(median(lengths))
    chars = [len(c.text) for c in doc.captions.cues]
    assert measured["caption_chars_per_line_median"] == pytest.approx(median(chars))


def test_unmeasurable_targets_are_left_out_not_zero() -> None:
    measured = measure_edl_style(edl("lineup"))
    for name in (
        "cuts_on_beat_share",
        "first_word_s",
        "caption_coverage_share",
        "tempo_bpm",
        "integrated_lufs",
        "true_peak_db",
        "music_under_voice_db",
        "opening_luma",
        "punch_in_median",
        "caption_chars_per_line_median",
    ):
        assert name not in measured


def test_beats_give_cuts_on_beat_and_tempo() -> None:
    doc = edl("lineup")
    beats = [0.5 * k for k in range(15)]
    measured = measure_edl_style(doc, beats=beats)
    assert measured["cuts_on_beat_share"] == pytest.approx(1.0)
    assert measured["tempo_bpm"] == pytest.approx(120.0)
    shifted = [b + BEAT_TOLERANCE_S + 0.05 for b in beats]
    assert measure_edl_style(doc, beats=shifted)["cuts_on_beat_share"] == pytest.approx(0.0)


def _word(text: str, start: float, end: float) -> TimelineWord:
    return TimelineWord(
        word=text,
        shown=text,
        start=start,
        end=end,
        segment="v1",
        source="talk",
        source_start=start,
        source_end=end,
    )


def test_words_give_first_word_and_caption_coverage() -> None:
    doc = edl("talking_head")
    words = [
        _word("every", 0.05, 0.3),
        _word("frame", 0.35, 0.6),
        _word("receipt", 1.4, 1.8),
        _word("unshown", 5.5, 5.8),
    ]
    measured = measure_edl_style(doc, words=words)
    assert measured["first_word_s"] == pytest.approx(0.05)
    assert measured["caption_coverage_share"] == pytest.approx(3 / 4)
    data = example("talking_head")
    data.pop("captions")
    assert measure_edl_style(load_edl(data), words=words)["caption_coverage_share"] == 0.0


def test_measure_cues_counts_lines_as_written() -> None:
    from cutscene.core.edl import Cue

    cues = [
        Cue.model_validate({"from": 0.0, "to": 1.0, "text": "twelve chars\nsix ch"}),
        Cue.model_validate({"from": 1.0, "to": 3.0, "text": "ten chars!"}),
    ]
    measured = measure_cues(cues)
    assert measured["caption_chars_per_line_median"] == pytest.approx(10.0)
    assert measured["caption_cue_length_median_s"] == pytest.approx(1.5)
    assert measure_cues([]) == {}


def _lineup_variant() -> Edl:
    data = example("lineup")
    data["video"][0]["duration"] = 1.5
    data["video"][2]["duration"] = 0.8
    return load_edl(data)


def test_derive_style_over_two_edits_gives_n_2_on_each_target() -> None:
    first, second = edl("lineup"), _lineup_variant()
    sources = [
        StyleSource(file="a.edl.json", kind="edl"),
        StyleSource(file="b.edl.json", kind="edl"),
    ]
    style = derive_style([first, second], sources=sources)
    assert style.targets
    assert all(t.n == 2 for t in style.targets)
    assert style.sources == sources
    a, b = measure_edl_style(first), measure_edl_style(second)
    for target in style.targets:
        assert target.unit == STYLE_TARGETS[target.name]
        for value in (a[target.name], b[target.name]):
            assert abs(value - target.value) <= target.tolerance + 1e-3, target.name
    duration = style.get("duration_s")
    assert duration is not None
    assert duration.value == pytest.approx(round((a["duration_s"] + b["duration_s"]) / 2, 3))


def test_derive_style_counts_each_name_by_the_edits_that_show_it() -> None:
    style = derive_style([edl("lineup"), edl("ramp")])
    by_name = {t.name: t for t in style.targets}
    assert by_name["shot_length_median_s"].n == 2
    assert by_name["punch_in_median"].n == 1
    assert by_name["end_card_length_s"].n == 1
    names = [t.name for t in style.targets]
    assert names == sorted(names, key=list(STYLE_TARGETS).index)


def test_renders_add_loudness_targets() -> None:
    reports = [
        LoudnessReport(
            path="a.mp4",
            duration_s=30.0,
            integrated_lufs=-14.2,
            loudness_range_lu=5.0,
            true_peak_db=-1.3,
            sample_peak_db=-1.5,
        ),
        LoudnessReport(
            path="b.mp4",
            duration_s=31.0,
            integrated_lufs=-13.6,
            loudness_range_lu=6.0,
            true_peak_db=-1.1,
            sample_peak_db=-1.2,
        ),
        LoudnessReport(path="c.mp4", duration_s=3.0, digital_silence=True),
    ]
    style = derive_style([], renders=reports)
    by_name = {t.name: t for t in style.targets}
    assert set(by_name) == {"integrated_lufs", "loudness_range_lu", "true_peak_db"}
    assert by_name["integrated_lufs"].value == pytest.approx(-13.9)
    assert by_name["integrated_lufs"].tolerance == pytest.approx(1.0)
    assert by_name["integrated_lufs"].n == 2


def test_tolerance_has_a_floor_a_share_and_covers_every_edit() -> None:
    assert tolerance_for("punch_in_median", 1.1) == pytest.approx(0.03)
    assert tolerance_for("shot_length_median_s", 4.0) == pytest.approx(1.0)
    assert tolerance_for("shot_length_median_s", 1.0, [1.0, 1.0, 3.0]) == pytest.approx(2.0)
    assert tolerance_for("custom_name", 10.0) == pytest.approx(0.5)


def _target(name: str, value: float, tolerance: float, n: int, hard: bool = False) -> StyleTarget:
    return StyleTarget(
        name=name,
        value=value,
        tolerance=tolerance,
        unit=STYLE_TARGETS.get(name, "x"),
        n=n,
        hard=hard,
    )


def test_merge_style_weights_by_n_and_keeps_one_sided_targets() -> None:
    existing = StyleTargets(
        targets=[
            _target("shot_length_median_s", 2.0, 0.5, 3, hard=True),
            _target("punch_in_median", 1.1, 0.03, 2),
        ],
        sources=[StyleSource(file="old.otio", kind="otio", sha256="a" * 64)],
    )
    new = StyleTargets(
        targets=[
            _target("shot_length_median_s", 3.0, 0.3, 1),
            _target("cuts_per_minute", 30.0, 7.5, 1),
        ],
        sources=[StyleSource(file="new.otio", kind="otio", sha256="b" * 64)],
    )
    merged = merge_style(existing, new)
    by_name = {t.name: t for t in merged.targets}
    shot = by_name["shot_length_median_s"]
    assert shot.n == 4 and shot.value == pytest.approx(2.25) and shot.hard
    assert shot.tolerance == pytest.approx(0.75)
    assert by_name["punch_in_median"] == existing.targets[1]
    assert by_name["cuts_per_minute"].n == 1
    assert [s.file for s in merged.sources] == ["old.otio", "new.otio"]
    assert [t.name for t in merged.targets] == [
        "shot_length_median_s",
        "cuts_per_minute",
        "punch_in_median",
    ]


def test_merge_style_counts_a_file_once() -> None:
    source = StyleSource(file="cut.otio", kind="otio", sha256="c" * 64)
    first = derive_from_measurements([{"shot_length_median_s": 2.0}], sources=[source])
    once = merge_style(StyleTargets(), first)
    twice = merge_style(once, first)
    assert twice == once
    assert once.targets[0].n == 1

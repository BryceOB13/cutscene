"""Gate (b): seven transition types from ``xfade`` and the cut ladder."""

from __future__ import annotations

import json
from pathlib import Path

import _r1_fixtures as fx
import numpy as np
import pytest

from cutscene.config import explicit_config
from cutscene.reference import shots
from cutscene.reference._detect import media

pytestmark = pytest.mark.needs_ffmpeg


def _scan(path: Path) -> media.Scan:
    cfg = explicit_config(
        [path.parent],
        path.parent / "out",
        base_dir=path.parent,
        cache_dir=path.parent / "cache",
        env={},
    )
    facts = media.probe_facts(path, cfg)
    return media.scan_video(facts, span=None, active_box=(0, 0, facts.width, facts.height))


def test_seven_transitions_classify_with_windows_within_one_frame(
    transitions: tuple[Path, list[dict[str, object]]],
) -> None:
    clip, truth = transitions
    found = shots.find_boundaries(_scan(clip))
    assert len(found.boundaries) == len(truth) == 7
    lengths, true_lengths = [], []
    for b, t in zip(found.boundaries, truth, strict=True):
        assert b.kind == t["type"], (b, t)
        if t["type"] == "hard_cut":
            assert b.frame == t["start_frame"]
            assert b.frame not in (0, 1)
            continue
        assert b.end_frame is not None
        assert abs(b.frame - int(t["start_frame"])) <= 1, (b, t)  # type: ignore[call-overload]
        assert abs(b.end_frame - int(t["end_frame"])) <= 1, (b, t)  # type: ignore[call-overload]
        lengths.append(b.duration_s)
        true_lengths.append(float(t["end_s"]) - float(t["start_s"]))  # type: ignore[arg-type]
    assert abs(float(np.median(lengths)) - float(np.median(true_lengths))) <= 1.0 / fx.FPS + 1e-6


def test_cut_ladder_finds_every_cut_at_12_and_6_frames(r1_media: Path, tmp_path: Path) -> None:
    counts: dict[str, dict[str, int]] = {}
    for every in (12, 6, 4, 3, 2):
        clip, cuts = fx.cut_ladder_clip(r1_media, every, seconds=2.5)
        found = [h["frame"] for h in shots.find_hard_cuts(_scan(clip))]
        hit = len(set(found) & set(cuts))
        counts[str(every)] = {
            "cuts": len(cuts),
            "found_exact": hit,
            "extra": len(set(found) - set(cuts)),
        }
        if every in (12, 6):
            assert found == cuts, (every, found, cuts)
    # The counts at 4, 3 and 2 frames are recorded, not asserted.
    (tmp_path / "cut_ladder.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print("cut ladder", json.dumps(counts))


def test_no_cut_at_frames_zero_or_one_on_a_clip_that_opens_with_motion(r1_media: Path) -> None:
    clip = fx.interval_clip(r1_media, 2.0, seconds=4.0)
    found = [h["frame"] for h in shots.find_hard_cuts(_scan(clip))]
    assert found == [60]


def test_detect_shots_reads_times_from_timestamps(r1_media: Path) -> None:
    clip = fx.interval_clip(r1_media, 2.0, seconds=4.0)
    times = shots.detect_shots(clip)
    assert len(times) == 1 and abs(times[0] - 2.0) < 0.5 / fx.FPS

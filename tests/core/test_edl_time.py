"""The edl/1 time model: rational rates, frame snapping, layout, speed, frame maps and anchors."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from cutscene.core import edl as e

NTSC = Fraction(30000, 1001)
FILM = Fraction(24000, 1001)


def clip(**kw: object) -> e.ClipSegment:
    base: dict[str, object] = {"id": "c", "kind": "clip", "source": "s", "in": 0.0, "out": 1.0}
    base.update(kw)
    return e.ClipSegment.model_validate(base)


def doc(video: list[dict[str, object]], fps: str = "30/1", **kw: object) -> e.Edl:
    data: dict[str, object] = {
        "schema": "edl/1",
        "timeline": {"fps": fps, "width": 360, "height": 640},
        "sources": {"s": {"path": "clips/s.mp4"}},
        "video": video,
    }
    data.update(kw)
    return e.Edl.model_validate(data)


# ---------------------------------------------------------------- rates and rounding


def test_parse_and_format_fps() -> None:
    assert e.parse_fps("30/1") == 30
    assert e.parse_fps("30000/1001") == NTSC
    assert e.format_fps(NTSC) == "30000/1001"
    assert e.format_fps(Fraction(25)) == "25/1"
    for bad in ("30", "29.97", "0/1", "30/0", "a/b", "-30/1"):
        with pytest.raises(ValueError):
            e.parse_fps(bad)


def test_to_fraction_uses_the_decimal_as_written() -> None:
    assert e.to_fraction(0.55) == Fraction(11, 20)
    assert e.to_fraction(0.1) == Fraction(1, 10)
    assert e.to_fraction(3) == 3
    assert e.to_fraction("24000/1001") == FILM
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            e.to_fraction(bad)


def test_seconds_to_frame_rounds_half_to_even() -> None:
    fps = Fraction(30)
    assert e.seconds_to_frame(0.55, fps) == 16  # 16.5 goes to the even frame
    assert e.seconds_to_frame(0.45, fps) == 14  # 13.5 goes to the even frame
    assert e.seconds_to_frame(0.05, fps) == 2  # 1.5
    assert e.seconds_to_frame(0.0833, fps) == 2
    assert e.seconds_to_frame(1.0, fps) == 30
    assert e.round_half_even(2.5) == 2
    assert e.round_half_even(3.5) == 4


def test_ntsc_rates_stay_exact() -> None:
    assert e.seconds_to_frame(Fraction(1001, 30000) * 900, NTSC) == 900
    assert e.seconds_to_frame(30.03, NTSC) == 900
    assert e.frame_to_seconds(900, NTSC) == pytest.approx(30.03)
    assert e.frame_to_seconds(24000, FILM) == pytest.approx(1001.0)
    for frame in (0, 1, 2, 899, 100000):
        assert e.seconds_to_frame(Fraction(frame) / NTSC, NTSC) == frame


def test_snap_source_frame() -> None:
    assert e.snap_source_frame(1.0, Fraction(120)) == 120
    assert e.snap_source_frame(0.267, Fraction(30)) == 8


# ---------------------------------------------------------------- layout


def test_layout_never_accumulates_rounding() -> None:
    # Thirty segments of 0.0333 s each: the sum is 0.999 s, which is 30 frames, not 30 separate roundings.
    video = [
        {"id": f"c{i}", "kind": "clip", "source": "s", "in": 0.0, "out": 0.0333} for i in range(30)
    ]
    lay = e.layout(doc(video))
    assert lay.total_frames == 30
    assert [s.frames for s in lay.spans] == [1] * 30
    assert lay.cut_frames == tuple(range(31))


def test_layout_boundaries_are_cumulative_sums() -> None:
    video = [
        {"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 1.033},
        {"id": "b", "kind": "card", "duration": 1.067, "text": "x"},
        {"id": "c", "kind": "still", "source": "s", "duration": 1.9},
    ]
    lay = e.layout(doc(video))
    assert lay.cut_frames == (0, 31, 63, 120)
    assert lay.duration_s == pytest.approx(4.0)
    assert lay.span("b").start_s == pytest.approx(31 / 30)
    assert lay.segment_at(62).id == "b"  # type: ignore[union-attr]
    assert lay.segment_at(120) is None
    assert lay.frame_of(2.0) == 60
    assert lay.frame_of(99.0) == 120
    with pytest.raises(KeyError):
        lay.span("zz")


def test_layout_at_an_ntsc_rate() -> None:
    video = [{"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 30.03}]
    lay = e.layout(doc(video, fps="30000/1001"))
    assert lay.total_frames == 900
    assert lay.fps == NTSC


def test_segment_can_snap_to_zero_frames() -> None:
    video = [
        {"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 1.0},
        {"id": "tiny", "kind": "clip", "source": "s", "in": 0.0, "out": 0.01},
    ]
    lay = e.layout(doc(video))
    assert lay.span("tiny").frames == 0


def test_examples_have_the_documented_lengths(repo_root: Path) -> None:
    wanted = {"lineup": 210, "ramp": 225, "talking_head": 189, "talking_head_pack": 189}
    for name, frames in wanted.items():
        data = json.loads((repo_root / "examples" / "edl" / f"{name}.json").read_text())
        assert e.layout(e.Edl.model_validate(data)).total_frames == frames, name


# ---------------------------------------------------------------- speed


def test_speed_keys_cover_zero_to_one() -> None:
    assert e.speed_keys(0.5) == [(0.0, 0.5), (1.0, 0.5)]
    assert e.speed_keys([[0.3, 1.0], [0.6, 0.25]]) == [
        (0.0, 1.0),
        (0.3, 1.0),
        (0.6, 0.25),
        (1.0, 0.25),
    ]


def test_natural_duration_and_its_inverses() -> None:
    assert e.natural_duration(2.0, 0.5) == pytest.approx(4.0)
    assert e.natural_duration(2.0, 2.0) == pytest.approx(1.0)
    ramp = [[0.0, 1.0], [0.3, 1.0], [0.5, 0.25], [1.0, 0.25]]
    total = e.natural_duration(1.5, ramp)
    expected = 0.45 + 0.3 / ((0.25 - 1.0) / math.log(0.25)) + 0.75 / 0.25
    assert total == pytest.approx(expected)
    for offset in (0.0, 0.2, 0.45, 0.6, 0.75, 1.2, 1.5):
        t = e.natural_time(1.5, ramp, offset)
        assert e.source_offset(1.5, ramp, t) == pytest.approx(offset, abs=1e-9)
    assert e.natural_time(1.5, ramp, 1.5) == pytest.approx(total)
    assert e.source_offset(1.5, ramp, total + 5) == pytest.approx(1.5)


def test_clip_duration_and_fit() -> None:
    plain = clip(out=2.0, speed=0.5)
    assert e.clip_duration(plain) == pytest.approx(4.0)
    assert e.speed_scale(plain) == 1.0
    fitted = clip(out=2.0, speed=0.5, duration=2.0)
    assert e.clip_duration(fitted) == 2.0
    assert e.speed_scale(fitted) == pytest.approx(2.0)
    assert e.slowest_speed(fitted) == pytest.approx(1.0)
    ramp = clip(out=1.5, speed=[[0, 1], [0.3, 1], [0.5, 0.25], [1, 0.25]], duration=3.0)
    assert e.slowest_speed(ramp) == pytest.approx(0.25 * e.natural_duration(1.5, ramp.speed) / 3.0)


def test_clip_audio_bus_default() -> None:
    assert e.clip_audio_bus(clip()) == "voice"
    assert e.clip_audio_bus(clip(speed=0.5)) == "none"
    assert e.clip_audio_bus(clip(speed=[[0, 1], [1, 2]])) == "none"
    assert e.clip_audio_bus(clip(duration=2.0)) == "none"
    assert e.clip_audio_bus(clip(speed=0.5, audio="ambience")) == "ambience"


def test_output_and_source_times_are_inverses() -> None:
    seg = clip(
        **{"in": 2.0, "out": 5.0, "speed": [[0, 1], [0.4, 1], [0.6, 3], [1, 3]], "duration": 2.0}
    )
    start = 10.0
    for src in (2.0, 2.5, 3.3, 3.9, 4.99):
        out = e.source_to_output(seg, start, src)
        assert out is not None and start <= out <= start + 2.0 + 1e-9
        assert e.output_to_source(seg, start, out) == pytest.approx(src, abs=1e-6)
    assert e.source_to_output(seg, start, 5.0) is None
    assert e.source_to_output(seg, start, 1.99) is None


def test_speed_pieces_add_up_to_the_clip() -> None:
    seg = clip(
        **{"in": 0.5, "out": 3.5, "speed": [[0, 1], [0.4, 1], [0.6, 3], [1, 3]], "duration": 2.0}
    )
    pieces = e.speed_pieces(seg, steps=6)
    assert len(pieces) == 1 + 6 + 1
    assert pieces[0].source_start_s == pytest.approx(0.5)
    assert pieces[-1].source_end_s == pytest.approx(3.5)
    assert sum(p.duration_s for p in pieces) == pytest.approx(2.0, abs=1e-6)
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert a.source_end_s == pytest.approx(b.source_start_s)
    constant = e.speed_pieces(clip(out=2.0, speed=2.0))
    assert len(constant) == 1 and constant[0].duration_s == pytest.approx(1.0)


# ---------------------------------------------------------------- frame maps


def test_frame_map_at_unit_speed_is_the_identity() -> None:
    seg = clip(**{"in": 1.0, "out": 2.0})
    frames = e.frame_map(seg, out_frames=30, timeline_fps=Fraction(30), source_fps=Fraction(30))
    assert frames == list(range(30, 60))


def test_frame_map_slow_motion_selects_real_frames() -> None:
    # 120 fps at a quarter speed on a 30 fps timeline: every output frame is a new source frame.
    seg = clip(**{"in": 1.0, "out": 1.5, "speed": 0.25})
    frames = e.frame_map(seg, out_frames=60, timeline_fps=Fraction(30), source_fps=Fraction(120))
    assert frames == list(range(120, 180))
    # 30 fps at half speed: each source frame is shown twice, none is invented.
    seg = clip(**{"in": 0.0, "out": 1.0, "speed": 0.5})
    frames = e.frame_map(seg, out_frames=60, timeline_fps=Fraction(30), source_fps=Fraction(30))
    assert frames == [i // 2 for i in range(60)]


def test_frame_map_fast_motion_drops_frames() -> None:
    seg = clip(**{"in": 0.0, "out": 2.0, "speed": 2.0})
    frames = e.frame_map(seg, out_frames=30, timeline_fps=Fraction(30), source_fps=Fraction(30))
    assert frames == [2 * i for i in range(30)]


def test_frame_map_across_rates() -> None:
    # A 30000/1001 source on a 30/1 timeline: indices advance by 0.999 per frame and never pass the span.
    seg = clip(**{"in": 0.5, "out": 1.5})
    frames = e.frame_map(seg, out_frames=30, timeline_fps=Fraction(30), source_fps=NTSC)
    first = e.snap_source_frame(0.5, NTSC)
    assert frames[0] == first == 15
    assert frames == sorted(frames)
    assert frames[-1] <= e.snap_source_frame(1.5, NTSC) - 1
    assert all(b - a in (0, 1) for a, b in zip(frames, frames[1:], strict=False))


def test_frame_map_ramp_is_monotonic_and_clamped() -> None:
    seg = clip(
        **{
            "in": 0.0,
            "out": 1.5,
            "speed": [[0, 1], [0.3, 1], [0.5, 0.25], [1, 0.25]],
            "duration": 3.0,
        }
    )
    frames = e.frame_map(seg, out_frames=90, timeline_fps=Fraction(30), source_fps=Fraction(120))
    assert frames[0] == 0
    assert frames == sorted(frames)
    assert frames[-1] <= 179
    assert frames[-1] >= 170
    limited = e.frame_map(
        seg, out_frames=90, timeline_fps=Fraction(30), source_fps=Fraction(120), source_frames=100
    )
    assert max(limited) == 99


def test_frame_map_with_a_duration_fit() -> None:
    seg = clip(**{"in": 0.0, "out": 1.0, "duration": 0.5})
    frames = e.frame_map(seg, out_frames=15, timeline_fps=Fraction(30), source_fps=Fraction(30))
    assert frames == [2 * i for i in range(15)]
    assert e.frame_map(seg, out_frames=0, timeline_fps=Fraction(30), source_fps=Fraction(30)) == []


# ---------------------------------------------------------------- transitions and anchors


def test_transition_frames() -> None:
    assert e.transition_frames(0.4, Fraction(30)) == (6, 6)
    assert e.transition_frames(0.3, Fraction(30)) == (4, 5)
    assert e.transition_frames(0.01, Fraction(30)) == (1, 1)


def test_parse_anchor() -> None:
    assert e.parse_anchor("cut:3") == e.Anchor("cut", 3, 0.0)
    assert e.parse_anchor("segment:v4+0.5") == e.Anchor("segment", "v4", 0.5)
    assert e.parse_anchor("beat:8-0.1") == e.Anchor("beat", 8, -0.1)
    assert e.parse_anchor("caption:0") == e.Anchor("caption", 0, 0.0)
    assert e.parse_anchor("end-1.5") == e.Anchor("end", None, -1.5)
    assert e.parse_anchor("start") == e.Anchor("start", None, 0.0)
    for bad in ("cut", "cut:-1", "segment:9x", "beat:1.5", "middle", "cut:3+", "cut:03"):
        with pytest.raises(ValueError):
            e.parse_anchor(bad)


def test_resolve_time() -> None:
    video = [
        {"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 1.0},
        {"id": "b", "kind": "clip", "source": "s", "in": 0.0, "out": 2.0},
    ]
    lay = e.layout(doc(video))
    assert e.resolve_time(1.25, lay) == 1.25
    assert e.resolve_time("cut:0", lay) == 0.0
    assert e.resolve_time("cut:1", lay) == pytest.approx(1.0)
    assert e.resolve_time("cut:2", lay) == pytest.approx(3.0)
    assert e.resolve_time("segment:b+0.5", lay) == pytest.approx(1.5)
    assert e.resolve_time("end-0.5", lay) == pytest.approx(2.5)
    assert e.resolve_time("start", lay) == 0.0
    assert e.resolve_time("beat:2", lay, beats=[0.0, 0.5, 1.0]) == 1.0
    assert e.resolve_time("caption:1-0.1", lay, cue_starts=[0.0, 1.05]) == pytest.approx(0.95)
    for ref, kwargs in (
        ("cut:3", {}),
        ("segment:zz", {}),
        ("beat:0", {}),
        ("beat:9", {"beats": [0.0]}),
        ("caption:0", {}),
        ("caption:4", {"cue_starts": [0.0]}),
    ):
        with pytest.raises(e.AnchorError) as err:
            e.resolve_time(ref, lay, **kwargs)  # type: ignore[arg-type]
        assert err.value.fix


def test_timeline_beats() -> None:
    track = [0.1 + 0.5 * k for k in range(16)]
    beats = e.timeline_beats(track, music_in=0.1, music_start=0.0, duration_s=7.0)
    assert beats[0] == 0.0
    assert beats[1] == pytest.approx(0.5)
    assert beats[-1] == pytest.approx(7.0)
    assert len(beats) == 15
    shifted = e.timeline_beats(track, music_in=1.1, music_start=2.0, duration_s=4.0)
    assert shifted[0] == pytest.approx(2.0)
    assert all(0 <= b <= 4.0 for b in shifted)


def test_edl_sha256_ignores_key_order_and_defaults() -> None:
    a = doc([{"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 1.0}])
    b = doc(
        [{"out": 1.0, "in": 0, "source": "s", "kind": "clip", "id": "a", "speed": 1.0, "zoom": 1}]
    )
    assert e.edl_sha256(a) == e.edl_sha256(b)
    c = doc([{"id": "a", "kind": "clip", "source": "s", "in": 0.0, "out": 1.1}])
    assert e.edl_sha256(a) != e.edl_sha256(c)
    assert len(e.edl_sha256(a)) == 64

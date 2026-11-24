"""Captions: cue frames and placement on each rendition."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
from _m6_fixtures import load_example, make_plan, write_pack
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core.captions import caption_graphics, cue_frames, place_captions
from cutscene.core.edl import Cue, graphics_map


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, cache_dir=tmp_path / "cache", env={}
    )


def test_cue_frames_snap_and_clamp() -> None:
    fps = Fraction(30)
    assert cue_frames(Cue(**{"from": 0.0, "to": 1.0, "text": "a"}), fps, 189) == (0, 30)
    # 1.05 s is frame 31.5, which rounds half to even.
    assert cue_frames(Cue(**{"from": 1.05, "to": 2.1, "text": "a"}), fps, 189) == (32, 63)
    assert cue_frames(Cue(**{"from": 6.0, "to": 9.0, "text": "a"}), fps, 189) == (180, 189)
    assert cue_frames(Cue(**{"from": 1.0, "to": 1.01, "text": "a"}), fps, 189) == (30, 30)
    ntsc = Fraction(30000, 1001)
    assert cue_frames(Cue(**{"from": 1.0, "to": 2.0, "text": "a"}), ntsc, 1000) == (30, 60)


def test_the_same_cue_lands_at_the_mapped_position(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    plan = make_plan(edl)
    factor = edl.timeline.width / 1080.0
    centers = {}
    for planned in plan.renditions:
        graphics = caption_graphics(
            edl, plan, planned, config=config, pack=None, work_dir=tmp_path / "out" / "work"
        )
        assert len(graphics) == 4
        gmap = graphics_map(edl.timeline, edl.rendition(planned.id))
        expect_x, expect_y = gmap.point(edl.timeline.width / 2.0, 1350 * factor)
        for graphic in graphics:
            assert abs(graphic.x + graphic.w / 2.0 - expect_x) <= 1.0
            assert abs(graphic.y + graphic.h / 2.0 - expect_y) <= 1.0
            with Image.open(graphic.png) as png:
                assert png.size == (graphic.w, graphic.h)
        centers[planned.id] = [(g.x, g.y, g.w, g.h) for g in graphics]
    # The 4x5 window starts 95 master pixels down; at scale 1 the caption moves up by 95.
    for (x9, y9, w9, h9), (x4, y4, w4, h4) in zip(centers["9x16"], centers["4x5"], strict=True):
        assert (x9, w9, h9) == (x4, w4, h4)
        assert y9 - y4 == 95


def test_caption_frames_text_and_lines(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    plan = make_plan(edl)
    graphics = caption_graphics(
        edl, plan, plan.renditions[0], config=config, pack=None, work_dir=tmp_path / "out"
    )
    assert [(g.start_frame, g.end_frame) for g in graphics] == [
        (0, 30),
        (32, 63),
        (63, 120),
        (120, 153),
    ]
    assert [g.ref for g in graphics] == [f"/captions/cues/{i}" for i in range(4)]
    assert all(g.role == "caption" for g in graphics)
    assert graphics[0].text == "Every frame has"
    assert graphics[2].lines == ["The music sits under the"]


def test_draft_halves_size_and_position(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    final = caption_graphics(
        edl,
        make_plan(edl),
        make_plan(edl).renditions[0],
        config=config,
        pack=None,
        work_dir=tmp_path / "out" / "final",
    )
    draft_plan = make_plan(edl, draft=True)
    draft = caption_graphics(
        edl,
        draft_plan,
        draft_plan.renditions[0],
        config=config,
        pack=None,
        work_dir=tmp_path / "out" / "draft",
    )
    for full, half in zip(final, draft, strict=True):
        assert abs((half.y + half.h / 2) - (full.y + full.h / 2) / 2) <= 1.0
        assert abs((half.x + half.w / 2) - (full.x + full.w / 2) / 2) <= 1.0
        assert half.h < full.h


def test_pack_style_scales_with_the_canvas(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    edl = load_example("talking_head_pack")
    plan = make_plan(edl)
    graphics, warnings = place_captions(
        edl, plan, plan.renditions[0], config=config, pack=pack, work_dir=tmp_path / "out" / "w"
    )
    assert warnings == []
    assert len(graphics) == 4
    # 1350 on the 1080 x 1920 canvas is 450 on the 360 x 640 master.
    assert all(abs(g.y + g.h / 2 - 450) <= 1 for g in graphics)


def test_burn_in_off_gives_no_graphics(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    assert edl.captions is not None
    edl = edl.model_copy(update={"captions": edl.captions.model_copy(update={"burn_in": False})})
    plan = make_plan(edl)
    assert (
        caption_graphics(
            edl, plan, plan.renditions[0], config=config, pack=None, work_dir=tmp_path / "out"
        )
        == []
    )
    no_captions = edl.model_copy(update={"captions": None})
    assert (
        caption_graphics(
            no_captions,
            plan,
            plan.renditions[0],
            config=config,
            pack=None,
            work_dir=tmp_path / "out",
        )
        == []
    )


def test_a_cue_too_short_for_a_frame_is_left_out_with_a_warning(
    config: Config, tmp_path: Path
) -> None:
    edl = load_example("talking_head")
    assert edl.captions is not None
    cues = [*edl.captions.cues, Cue(**{"from": 5.2, "to": 5.21, "text": "blink"})]
    edl = edl.model_copy(update={"captions": edl.captions.model_copy(update={"cues": cues})})
    plan = make_plan(edl)
    graphics, warnings = place_captions(
        edl, plan, plan.renditions[0], config=config, pack=None, work_dir=tmp_path / "out"
    )
    assert len(graphics) == 4
    assert any("caption 4" in w and "no output frame" in w for w in warnings)


def test_a_caption_the_font_cannot_draw_warns(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    assert edl.captions is not None
    cue = edl.captions.cues[0].model_copy(update={"text": "café olé"})
    edl = edl.model_copy(update={"captions": edl.captions.model_copy(update={"cues": [cue]})})
    plan = make_plan(edl)
    graphics, warnings = place_captions(
        edl, plan, plan.renditions[0], config=config, pack=None, work_dir=tmp_path / "out" / "w"
    )
    assert len(graphics) == 1
    assert len(warnings) == 1
    assert "caption 0 has characters the font cannot draw (é)" in warnings[0]
    assert len(warnings[0]) <= 300

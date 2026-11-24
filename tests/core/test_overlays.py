"""Overlay layers: logo, text, cutaways and captions resolved to frames and rendition pixels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _m6_fixtures import LOGO_RGBA, load_example, make_plan, write_pack
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core.edl import Edl, ImageOverlay, TextOverlay, timeline_beats
from cutscene.core.overlays import build_layers
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.media import MediaInfo, VideoInfo


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, cache_dir=tmp_path / "cache", env={}
    )


def _media(synth_set: Any) -> dict[str, MediaInfo]:
    """Probe facts of the generated clips, as M1's media_for_edl would give them."""
    out: dict[str, MediaInfo] = {}
    for item in synth_set.clips():
        out[item.id] = MediaInfo(
            path=str(synth_set.path(item.id)),
            kind="video",
            size_bytes=item.size_bytes,
            container="mov,mp4,m4a,3gp,3g2,mj2",
            duration_s=item.duration_s,
            video=VideoInfo(
                codec="h264",
                stored_width=item.stored_width or item.width,
                stored_height=item.stored_height or item.height,
                width=item.width,
                height=item.height,
                fps=item.fps,
                frames=item.frames,
            ),
        )
    return out


def test_talking_head_pack_layers(config: Config, tmp_path: Path, synth_set: Any) -> None:
    pack = write_pack(tmp_path / "pack")
    edl = load_example("talking_head_pack")
    plan = make_plan(edl)
    media = _media(synth_set)
    for planned in plan.renditions:
        layers = build_layers(
            edl,
            plan,
            planned,
            config=config,
            pack=pack,
            media=media,
            work_dir=tmp_path / "out" / "work",
        )
        assert layers.rendition == planned.id
        roles = [g.role for g in layers.graphics]
        assert roles == ["overlay", "text", "caption", "caption", "caption", "caption"]
        logo = layers.graphics[0]
        assert logo.ref == "/overlays/0"
        assert (logo.start_frame, logo.end_frame) == (0, plan.total_frames) == (0, 189)
        assert (logo.w, logo.h) == (60, 20)
        with Image.open(logo.png) as png:
            assert png.size == (60, 20)
            assert png.convert("RGBA").getpixel((30, 10)) == LOGO_RGBA
        captions = layers.graphics[2:]
        assert [(g.start_frame, g.end_frame) for g in captions] == [
            (0, 30),
            (32, 63),
            (63, 120),
            (120, 153),
        ]
        name = layers.graphics[1]
        assert name.ref == "/overlays/2" and name.text == "Test speaker"
        # From segment:v1+0.2 (frame 6) to segment:v2 (cut 1, frame 31), 0.1 s fades.
        assert (name.start_frame, name.end_frame) == (6, 31)
        assert (name.fade_in_frames, name.fade_out_frames) == (3, 3)
        (broll,) = layers.cutaways
        assert broll.ref == "/overlays/1" and broll.source_id == "wide"
        # From segment:v3+0.5 (2.1 s + 0.5) to segment:v3+1.5.
        assert (broll.start_frame, broll.end_frame) == (78, 108)
        assert broll.crop == (108, 0, 102, 180)
        assert broll.in_s == 1.0 and broll.look == "talk_warm"
        assert broll.w == 360 and broll.h % 2 == 0 and abs(broll.w / broll.h - 102 / 180) < 0.01
    nine = build_layers(
        edl,
        plan,
        plan.renditions[0],
        config=config,
        pack=pack,
        media=media,
        work_dir=tmp_path / "out" / "w9",
    )
    four = build_layers(
        edl,
        plan,
        plan.renditions[1],
        config=config,
        pack=pack,
        media=media,
        work_dir=tmp_path / "out" / "w4",
    )
    # The 4x5 rendition shows master rows 95 to 545: everything moves up by 95 pixels.
    assert nine.graphics[0].x == four.graphics[0].x == 20
    assert nine.graphics[0].y - four.graphics[0].y == 95
    assert nine.cutaways[0].y - four.cutaways[0].y == 95


def test_text_overlay_with_beat_anchors(config: Config, tmp_path: Path, synth_set: Any) -> None:
    edl = load_example("lineup")
    track = [0.1 + 0.5 * k for k in range(16)]
    beats = timeline_beats(track, music_in=0.1, music_start=0.0, duration_s=7.0)
    plan = make_plan(edl, beats=beats)
    layers = build_layers(
        edl,
        plan,
        plan.renditions[0],
        config=config,
        pack=None,
        media=_media(synth_set),
        work_dir=tmp_path / "out",
    )
    (title,) = layers.graphics
    assert title.role == "text" and title.text == "Seven looks"
    assert (title.start_frame, title.end_frame) == (0, 60)
    assert (title.fade_in_frames, title.fade_out_frames) == (0, 6)
    # align center inside x 20 to 340: the block's center is the master's center.
    assert abs(title.x + title.w / 2 - 180) <= 1


def test_beat_anchor_without_beats_names_the_pointer(
    config: Config, tmp_path: Path, synth_set: Any
) -> None:
    edl = load_example("lineup")
    plan = make_plan(edl)
    with pytest.raises(InvalidInput) as info:
        build_layers(
            edl,
            plan,
            plan.renditions[0],
            config=config,
            pack=None,
            media=_media(synth_set),
            work_dir=tmp_path / "out",
        )
    assert info.value.details["path"] == "/overlays/0/from"


def _with_overlays(edl: Edl, overlays: list[Any]) -> Edl:
    return edl.model_copy(update={"overlays": overlays, "captions": None})


def test_image_keeps_its_shape_and_its_own_size(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    edl = load_example("talking_head_pack")
    by_height = ImageOverlay(kind="image", image="pack:logos/bug.png", x=10, y=10, h=30)
    natural = ImageOverlay(kind="image", image="pack:logos/bug.png", x=0, y=0)
    stretched = ImageOverlay(kind="image", image="pack:logos/bug.png", x=0, y=0, w=50, h=50)
    edl = _with_overlays(edl, [by_height, natural, stretched])
    plan = make_plan(edl)
    layers = build_layers(
        edl,
        plan,
        plan.renditions[0],
        config=config,
        pack=pack,
        media={},
        work_dir=tmp_path / "out" / "w",
    )
    assert [(g.w, g.h) for g in layers.graphics] == [(90, 30), (180, 60), (50, 50)]
    draft = make_plan(edl, draft=True)
    small = build_layers(
        edl,
        draft,
        draft.renditions[0],
        config=config,
        pack=pack,
        media={},
        work_dir=tmp_path / "out" / "d",
    )
    assert [(g.x, g.y, g.w, g.h) for g in small.graphics][0] == (5, 5, 45, 15)


def test_empty_and_offscreen_overlays_warn(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    empty = TextOverlay(**{"kind": "text", "text": "gone", "from": 1.0, "to": 1.01})
    offscreen = TextOverlay(**{"kind": "text", "text": "far", "x": 2000, "y": 2000, "w": 100})
    edl = _with_overlays(edl, [empty, offscreen])
    plan = make_plan(edl)
    layers = build_layers(
        edl, plan, plan.renditions[0], config=config, pack=None, media={}, work_dir=tmp_path / "out"
    )
    assert [g.ref for g in layers.graphics] == ["/overlays/1"]
    assert any("/overlays/0" in w and "no output frame" in w for w in layers.warnings)
    assert any("/overlays/1" in w and "outside" in w for w in layers.warnings)


def test_cutaway_needs_its_source_facts(config: Config, tmp_path: Path) -> None:
    edl = load_example("talking_head")
    plan = make_plan(edl)
    with pytest.raises(NotFound) as info:
        build_layers(
            edl,
            plan,
            plan.renditions[0],
            config=config,
            pack=None,
            media={},
            work_dir=tmp_path / "out",
        )
    assert info.value.details["path"] == "/overlays/0/source"


def test_cutaway_without_crop_fills_its_shape(
    config: Config, tmp_path: Path, synth_set: Any
) -> None:
    edl = load_example("talking_head")
    assert edl.overlays[0].kind == "clip"
    square = edl.overlays[0].model_copy(update={"crop": None, "w": 180.0, "h": 180.0})
    edl = _with_overlays(edl, [square])
    plan = make_plan(edl)
    layers = build_layers(
        edl,
        plan,
        plan.renditions[0],
        config=config,
        pack=None,
        media=_media(synth_set),
        work_dir=tmp_path / "out",
    )
    (cut,) = layers.cutaways
    assert (cut.w, cut.h) == (180, 180)
    # The wide clip is 320x180: the largest centered square is 180x180 at x 70.
    assert cut.crop == (70, 0, 180, 180)

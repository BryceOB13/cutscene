"""edl/1 models: what the format accepts and refuses, geometry and the feature table."""

from __future__ import annotations

import copy
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cutscene.core import edl as e
from cutscene.errors import InvalidInput


@pytest.fixture(scope="module")
def examples(repo_root: Path) -> dict[str, dict[str, Any]]:
    folder = repo_root / "examples" / "edl"
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    }


@pytest.fixture
def base(examples: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return copy.deepcopy(examples["talking_head"])


def issues_for(data: dict[str, Any]) -> dict[str, str]:
    """Rule by pointer for a document that must fail the schema stage."""
    found = e.schema_issues(data)
    assert found, "the document was accepted"
    for issue in found:
        assert issue.fix and issue.message
    return {i.path: i.rule for i in found}


# ---------------------------------------------------------------- examples


def test_examples_load_and_round_trip(examples: dict[str, dict[str, Any]]) -> None:
    assert set(examples) == {"lineup", "ramp", "talking_head", "talking_head_pack"}
    for name, data in examples.items():
        edl = e.Edl.model_validate(data)
        assert edl.schema_ == "edl/1", name
        again = e.Edl.model_validate(json.loads(edl.to_json()))
        assert e.edl_sha256(again) == e.edl_sha256(edl), name
        assert e.schema_issues(data) == [], name


def test_to_json_uses_the_file_spellings(examples: dict[str, dict[str, Any]]) -> None:
    text = e.Edl.model_validate(examples["talking_head"]).to_json()
    data = json.loads(text)
    assert data["schema"] == "edl/1"
    assert "in" in data["video"][0] and '"in_"' not in text
    assert "from" in data["captions"]["cues"][0] and '"from_"' not in text
    assert '"schema_"' not in text


def test_load_edl_from_path_object_and_model(
    examples: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    path = tmp_path / "edit.json"
    path.write_text(json.dumps(examples["lineup"]), encoding="utf-8")
    from_path = e.load_edl(str(path))
    assert e.load_edl(examples["lineup"]).video[0].id == from_path.video[0].id == "l1"
    assert e.load_edl(from_path) is from_path
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidInput):
        e.load_edl(str(path))
    with pytest.raises(InvalidInput) as err:
        e.load_edl({"schema": "edl/1"})
    assert err.value.details["issues"]


def test_lookups(examples: dict[str, dict[str, Any]]) -> None:
    edl = e.Edl.model_validate(examples["talking_head"])
    assert edl.segment("v3").id == "v3"
    assert edl.segment_index("v3") == 2
    assert [r.id for r in edl.output_renditions()] == ["9x16", "4x5"]
    assert edl.rendition("4x5").height == 450
    assert edl.transition_into("v5").kind == "dissolve"  # type: ignore[union-attr]
    assert edl.transition_into("v2") is None
    with pytest.raises(KeyError):
        edl.segment("nope")
    plain = e.Edl.model_validate(examples["lineup"])
    only = plain.output_renditions()
    assert [(r.id, r.width, r.height, r.reframe) for r in only] == [
        ("master", 360, 640, "crop_master")
    ]


def test_asset_paths_lists_every_file(examples: dict[str, dict[str, Any]]) -> None:
    edl = e.Edl.model_validate(examples["talking_head_pack"])
    found = dict(edl.asset_paths())
    assert found["/sources/talk/path"] == "clips/talk.mp4"
    assert found["/looks/talk_warm/lut"] == "pack:looks/warm.cube"
    assert found["/video/4/template"] == "pack:templates/card.html"
    assert found["/overlays/0/image"] == "pack:logos/bug.png"
    assert found["/captions/style"] == "pack:captions/plate"
    assert found["/audio/ambience/0/file"] == "pack:sfx/room_tone.wav"
    assert found["/audio/music/file"] == "audio/music.wav"
    assert found["/audio/sfx/1/file"] == "pack:sfx/pop.wav"


# ---------------------------------------------------------------- what is refused


def test_unknown_keys_are_errors_everywhere(base: dict[str, Any]) -> None:
    base["colour"] = "red"
    base["video"][0]["sped"] = 2
    base["audio"]["music"]["volume"] = 3
    base["timeline"]["fpss"] = "30/1"
    rules = issues_for(base)
    assert rules["/colour"] == "schema.extra_forbidden"
    assert rules["/video/0/sped"] == "schema.extra_forbidden"
    assert rules["/audio/music/volume"] == "schema.extra_forbidden"
    assert rules["/timeline/fpss"] == "schema.extra_forbidden"


def test_extra_key_fix_suggests_the_near_name(base: dict[str, Any]) -> None:
    base["video"][0]["sped"] = 2
    fixes = {i.path: i.fix for i in e.schema_issues(base)}
    assert fixes["/video/0/sped"].startswith('rename "sped" to "speed"')


def test_removed_fields_are_not_part_of_the_format(base: dict[str, Any]) -> None:
    """Fields with no renderer support were deleted from edl/1, not kept and refused."""
    base["renditions"][1]["reframe"] = "pad"
    base["video"][4]["fields"] = {"date": "today"}
    base["overlays"][1]["size_px"] = 40
    base["overlays"][1]["template"] = "pack:templates/x.html"
    rules = issues_for(base)
    assert rules["/renditions/1/reframe"] == "schema.literal_error"
    assert rules["/video/4/fields"] == "schema.extra_forbidden"
    assert rules["/overlays/1/size_px"] == "schema.extra_forbidden"
    assert rules["/overlays/1/template"] == "schema.extra_forbidden"


def test_required_keys_and_kinds(base: dict[str, Any]) -> None:
    del base["video"][0]["source"]
    base["video"][1]["kind"] = "movie"
    del base["timeline"]["fps"]
    rules = issues_for(base)
    assert rules["/video/0/source"] == "schema.missing"
    assert rules["/video/1/kind"] == "schema.union_tag_invalid"
    assert rules["/timeline/fps"] == "schema.missing"


@pytest.mark.parametrize(
    ("pointer", "value"),
    [
        (("timeline", "fps"), "29.97"),
        (("timeline", "fps"), "30"),
        (("timeline", "width"), 361),
        (("timeline", "background"), "black"),
        (("video", 0, "speed"), 0.01),
        (("video", 0, "speed"), 25),
        (("video", 0, "zoom"), 0.5),
        (("video", 0, "id"), "1st"),
        (("audio", "voice", "crossfade_ms"), 5),
        (("audio", "voice", "crossfade_ms"), 40),
        (("audio", "master", "true_peak_db"), 1.0),
        (("captions", "cues", 0, "text"), ""),
        (("overlays", 0, "from"), "cut:x"),
        (("overlays", 0, "from"), "frame:3"),
        (("transitions", 0, "duration"), 0),
        (("sources", "talk", "sha256"), "abc"),
    ],
)
def test_bad_values_are_refused(
    base: dict[str, Any], pointer: tuple[str | int, ...], value: Any
) -> None:
    node: Any = base
    for part in pointer[:-1]:
        node = node[part]
    node[pointer[-1]] = value
    with pytest.raises(ValidationError):
        e.Edl.model_validate(base)
    assert e.schema_issues(base)


def test_nan_and_infinity_are_refused(base: dict[str, Any]) -> None:
    base["video"][0]["in"] = float("nan")
    with pytest.raises(ValidationError):
        e.Edl.model_validate(base)


def test_look_filters_come_from_the_allowlist(base: dict[str, Any]) -> None:
    assert set(e.LOOK_FILTERS) == {
        "eq",
        "curves",
        "colorbalance",
        "colortemperature",
        "hue",
        "vibrance",
        "unsharp",
        "vignette",
        "noise",
        "gblur",
    }
    for bad in ("movie", "amovie", "sendcmd", "zmq", "lut3d"):
        doc = copy.deepcopy(base)
        doc["looks"]["talk_warm"]["filters"][0]["name"] = bad
        with pytest.raises(ValidationError):
            e.Edl.model_validate(doc)
    doc = copy.deepcopy(base)
    doc["looks"]["talk_warm"]["filters"][0]["args"] = {"contrast": "1.0;movie=/etc/passwd"}
    with pytest.raises(ValidationError):
        e.Edl.model_validate(doc)
    doc = copy.deepcopy(base)
    doc["looks"]["talk_warm"]["filters"][0]["args"] = {"contrast": "1.0:enable='between(t,0,1)'"}
    with pytest.raises(ValidationError):
        e.Edl.model_validate(doc)


# ---------------------------------------------------------------- crops are even whole numbers


def test_even_crops_are_accepted_as_whole_numbers(base: dict[str, Any]) -> None:
    base["video"][0]["crop"] = [0.0, 0.0, 180.0, 320.0]
    edl = e.Edl.model_validate(base)
    assert edl.video[0].crop == (0, 0, 180, 320)  # type: ignore[union-attr]
    assert all(isinstance(v, int) for v in edl.video[0].crop)  # type: ignore[union-attr]


def test_odd_or_fractional_crop_is_one_issue_with_an_even_fix(base: dict[str, Any]) -> None:
    base["video"][0]["crop"] = [109.375, 0, 101.25, 180]
    found = e.schema_issues(base)
    assert [(i.path, i.rule) for i in found] == [("/video/0/crop", "crop_even_for_420")]
    assert found[0].fix == "set crop to [110, 0, 102, 180]"
    assert "4:2:0" in found[0].message


def test_odd_crop_in_keyframes_overrides_and_overlays(base: dict[str, Any]) -> None:
    base["video"][1]["crop"] = [[0, [0, 0, 180, 320]], [1, [1, 0, 179, 320]]]
    base["renditions"][1]["crops"] = {"v3": [3, 44, 175, 221]}
    base["overlays"][0]["crop"] = [108, 1, 102, 180]
    found = {i.path: i for i in e.schema_issues(base)}
    assert set(found) == {"/video/1/crop/1/1", "/renditions/1/crops/v3", "/overlays/0/crop"}
    assert all(i.rule == "crop_even_for_420" for i in found.values())
    assert found["/video/1/crop/1/1"].fix == "set crop to [0, 0, 180, 320]"
    assert found["/renditions/1/crops/v3"].fix == "set crop to [4, 44, 176, 220]"
    assert found["/overlays/0/crop"].fix == "set crop to [108, 0, 102, 180]"


def test_negative_or_empty_crop(base: dict[str, Any]) -> None:
    base["video"][0]["crop"] = [-2, 0, 0, 320]
    found = e.schema_issues(base)
    assert [(i.path, i.rule) for i in found] == [("/video/0/crop", "crop_even_for_420")]
    assert found[0].fix == "set crop to [0, 0, 2, 320]"


# ---------------------------------------------------------------- geometry


def test_default_crop_and_zoom() -> None:
    r = e.default_crop(1920, 1080, Fraction(9, 16))
    assert (r.x, r.y, r.w, r.h) == pytest.approx((656.25, 0, 607.5, 1080))
    wide = e.default_crop(1080, 1920, Fraction(16, 9))
    assert (wide.w, wide.h) == pytest.approx((1080, 607.5))
    z = e.apply_zoom(e.Rect(0, 0, 2160, 3840), 1.1)
    assert (z.w, z.h) == pytest.approx((2160 / 1.1, 3840 / 1.1))
    assert (z.cx, z.cy) == pytest.approx((1080, 1920))
    assert e.apply_zoom(e.Rect(0, 0, 10, 10), 1.0) == e.Rect(0, 0, 10, 10)


def test_crop_at_interpolates_between_keys() -> None:
    assert e.crop_at([10, 20, 30, 40], 0.7) == e.Rect(10, 20, 30, 40)
    keys = [[0.2, [0, 0, 100, 200]], [0.8, [60, 0, 100, 200]]]
    assert e.crop_at(keys, 0.0) == e.Rect(0, 0, 100, 200)
    assert e.crop_at(keys, 0.5).x == pytest.approx(30)
    assert e.crop_at(keys, 1.0) == e.Rect(60, 0, 100, 200)


def test_reframe_crop_keeps_the_center_and_contains_the_master() -> None:
    master = e.Rect(540, 0, 1080, 1920)  # a 9:16 window of a 2160 x 1920 source
    out = e.reframe_crop(master, 2160, 1920, Fraction(4, 5))
    assert out.w / out.h == pytest.approx(0.8)
    assert (out.cx, out.cy) == pytest.approx((master.cx, master.cy))
    assert out.w >= master.w and out.h >= master.h
    # No room to widen: the result shrinks to fit and stays inside the source.
    tight = e.reframe_crop(e.Rect(0, 0, 180, 320), 180, 320, Fraction(4, 5))
    assert tight.w / tight.h == pytest.approx(0.8)
    assert tight.x >= 0 and tight.y >= 0
    assert tight.x + tight.w <= 180 + 1e-9 and tight.y + tight.h <= 320 + 1e-9


def test_even_round_and_snap_crop() -> None:
    assert [e.even_round(v) for v in (101.25, 109.375, 135, 81, 2.9, 0.9, 3)] == [
        102,
        110,
        136,
        80,
        2,
        0,
        4,
    ]
    assert e.snap_crop(e.Rect(109.375, 0, 101.25, 180), 320, 180) == (110, 0, 102, 180)
    assert e.snap_crop(e.Rect(-5, -5, 9000, 9000), 321, 181) == (0, 0, 320, 180)
    assert e.snap_crop(e.Rect(300, 100, 100, 100), 320, 180) == (220, 80, 100, 100)
    assert e.snap_crop(e.Rect(1, 1, 0.2, 0.2), 320, 180) == (0, 0, 2, 2)
    x, y, w, h = e.snap_crop(e.Rect(98.18, 174.55, 1963.6, 3490.9), 2160, 3840)
    assert (x % 2, y % 2, w % 2, h % 2) == (0, 0, 0, 0)
    assert x + w <= 2160 and y + h <= 3840


def test_effective_crop_for_each_rendition(examples: dict[str, dict[str, Any]]) -> None:
    edl = e.Edl.model_validate(examples["talking_head"])
    v1, v2, v3 = edl.segment("v1"), edl.segment("v2"), edl.segment("v3")
    full, tall = edl.rendition("9x16"), edl.rendition("4x5")
    assert isinstance(v1, e.ClipSegment) and isinstance(v2, e.ClipSegment)
    assert isinstance(v3, e.ClipSegment)
    assert e.effective_crop(edl, v1, full, 0.0, 180, 320) == (0, 0, 180, 320)
    # zoom 1.1 about the center of the full frame, snapped to even pixels
    assert e.effective_crop(edl, v2, full, 0.0, 180, 320) == (8, 14, 164, 290)
    # keep_crop_center in a source with no spare width: a 4:5 window that fits, centered
    x, y, w, h = e.effective_crop(edl, v1, tall, 0.0, 180, 320)
    assert (w, h) == (180, 224) and x == 0 and y == 48
    # the rendition's own override wins over the reframe rule
    assert e.effective_crop(edl, v3, tall, 0.5, 180, 320) == (2, 50, 176, 220)


def test_effective_crop_crop_master_and_default(examples: dict[str, dict[str, Any]]) -> None:
    edl = e.Edl.model_validate(examples["ramp"])
    r1 = edl.segment("r1")
    assert isinstance(r1, e.ClipSegment)
    square = edl.rendition("1x1")
    # the centered square of the 102 x 180 master window
    assert e.effective_crop(edl, r1, square, 0.0, 320, 180) == (108, 40, 102, 102)
    bare = r1.model_copy(update={"crop": None})
    assert e.effective_crop(edl, bare, edl.rendition("9x16"), 0.0, 320, 180) == (110, 0, 102, 180)
    still = edl.segment("r4")
    assert isinstance(still, e.StillSegment)
    start = e.effective_crop(edl, still, edl.rendition("9x16"), 0.0, 640, 426)
    middle = e.effective_crop(edl, still, edl.rendition("9x16"), 0.5, 640, 426)
    assert start == (0, 0, 240, 426) and middle == (200, 0, 240, 426)


def test_graphics_map() -> None:
    timeline = e.Timeline(fps="30/1", width=1080, height=1920)
    same = e.graphics_map(timeline, e.Rendition(id="a", width=1080, height=1920))
    assert (same.scale, same.dx, same.dy) == (1.0, 0.0, 0.0)
    tall = e.graphics_map(timeline, e.Rendition(id="b", width=1080, height=1350))
    assert tall.scale == pytest.approx(1.0)
    assert tall.window == e.Rect(0.0, 285.0, 1080.0, 1350.0)
    assert tall.point(60, 350) == pytest.approx((60, 65))
    half = e.graphics_map(timeline, e.Rendition(id="c", width=540, height=960))
    assert half.rect(60, 350, 180, 64) == e.Rect(30, 175, 90, 32)
    assert half.length(46) == pytest.approx(23)


# ---------------------------------------------------------------- features


def test_features_used_points_at_the_fields(examples: dict[str, dict[str, Any]]) -> None:
    used = e.features_used(e.Edl.model_validate(examples["talking_head_pack"]))
    assert set(used) <= set(e.FEATURES)
    assert used["look.lut"] == ["/looks/talk_warm/lut"]
    assert used["card.template"] == ["/video/4/template"]
    assert used["rendition.crop_overrides"] == ["/renditions/1/crops"]
    assert used["anchor.caption"] == ["/audio/sfx/1/at"]
    assert used["overlay.fades"] == ["/overlays/2"]
    assert "transition.spin" not in used
    plain = e.Edl.model_validate(
        {
            "schema": "edl/1",
            "timeline": {"fps": "30/1", "width": 360, "height": 640},
            "sources": {"s": {"path": "a.mp4"}},
            "video": [{"id": "a", "kind": "clip", "source": "s", "in": 0, "out": 1}],
        }
    )
    assert e.features_used(plain) == {}

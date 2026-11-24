"""Looks: the allowlist, the filter strings, grading stills, and CIEDE2000."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from _m6_fixtures import load_example, write_pack
from PIL import Image

from cutscene.config import explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.edl import LOOK_FILTERS, Look, LookFilter
from cutscene.core.looks import (
    LOOK_OPTIONS,
    apply_look,
    check_look,
    delta_e2000,
    escape_filter_value,
    lab_patch,
    look_filters,
    srgb_to_lab,
)
from cutscene.errors import InvalidInput, Refused

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")


def _identity_cube(path: Path) -> Path:
    lines = ["LUT_3D_SIZE 2"]
    for b in (0, 1):
        for g in (0, 1):
            for r in (0, 1):
                lines.append(f"{r} {g} {b}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _constructed(name: str, args: dict[str, object]) -> Look:
    """A look built without validation, the way a hostile or stale document could reach the renderer."""
    return Look.model_construct(
        intent="test",
        lut=None,
        filters=[LookFilter.model_construct(name=name, args=args)],
    )


def test_options_cover_exactly_the_allowlist() -> None:
    assert set(LOOK_OPTIONS) == set(LOOK_FILTERS)
    assert "psfile" not in LOOK_OPTIONS["curves"]
    assert "plot" not in LOOK_OPTIONS["curves"]
    assert {"contrast", "saturation", "brightness"} <= LOOK_OPTIONS["eq"]


def test_example_looks_build_filter_strings(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    th = load_example("talking_head")
    assert look_filters(th.looks["talk_warm"], config=config, pack=None) == [
        "eq=contrast=1.05:saturation=1.08",
        "colorbalance=rm=0.03:bm=-0.03",
    ]
    lineup = load_example("lineup")
    assert look_filters(lineup.looks["warm"], config=config, pack=None) == [
        "colortemperature=temperature=5200",
        "eq=contrast=1.06",
    ]
    assert look_filters(lineup.looks["mono"], config=config, pack=None) == ["hue=s=0"]
    ramp = load_example("ramp")
    assert look_filters(ramp.looks["punchy"], config=config, pack=None)[1] == (
        "vignette=angle=PI/5"
    )
    for edl in (th, lineup, ramp):
        for look in edl.looks.values():
            assert check_look(look) == []


def test_pack_lut_comes_first(tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    look = load_example("talking_head_pack").looks["talk_warm"]
    chain = look_filters(look, config=config, pack=pack)
    assert chain[0].startswith("lut3d=file=")
    assert chain[0].endswith("warm.cube:interp=tetrahedral")
    assert chain[1] == "eq=contrast=1.03"


def test_movie_is_refused() -> None:
    look = _constructed("movie", {"filename": "x.mp4"})
    problems = check_look(look)
    assert problems and problems[0][0] == "/filters/0/name"
    assert "movie" in problems[0][1]
    with pytest.raises(Refused) as info:
        look_filters(look, config=explicit_config(env={}), pack=None)
    assert info.value.code == "look_not_allowed"


def test_unknown_option_is_refused() -> None:
    look = Look(intent="x", filters=[LookFilter(name="eq", args={"contrastt": 1.1})])
    problems = check_look(look)
    assert [pointer for pointer, _ in problems] == ["/filters/0/args/contrastt"]
    assert "eq takes no option contrastt" in problems[0][1]
    with pytest.raises(Refused) as info:
        look_filters(look, config=explicit_config(env={}), pack=None)
    assert info.value.code == "look_not_allowed"
    assert info.value.details["problems"][0]["path"] == "/filters/0/args/contrastt"


def test_file_reading_option_is_refused() -> None:
    look = Look(intent="x", filters=[LookFilter(name="curves", args={"psfile": "a.acv"})])
    with pytest.raises(Refused):
        look_filters(look, config=explicit_config(env={}), pack=None)


def test_numbers_written_as_text_are_checked_as_numbers() -> None:
    fine = Look(
        intent="x",
        filters=[
            LookFilter(name="colortemperature", args={"temperature": "5600"}),
            LookFilter(name="eq", args={"saturation": "1.2", "eval": "frame"}),
            LookFilter(name="unsharp", args={"lx": "5"}),
        ],
    )
    assert check_look(fine) == []
    assert look_filters(fine, config=explicit_config(env={}), pack=None) == [
        "colortemperature=temperature=5600",
        "eq=saturation=1.2:eval=frame",
        "unsharp=lx=5",
    ]
    wrong = Look(intent="x", filters=[LookFilter(name="eq", args={"saturation": "50"})])
    assert [p for p, _ in check_look(wrong)] == ["/filters/0/args/saturation"]
    with pytest.raises(InvalidInput):
        look_filters(wrong, config=explicit_config(env={}), pack=None)


def test_values_out_of_range_are_invalid_not_refused() -> None:
    look = Look(
        intent="x",
        filters=[
            LookFilter(name="colorbalance", args={"rm": 1.5}),
            LookFilter(name="unsharp", args={"lx": 4}),
            LookFilter(name="colortemperature", args={"temperature": "warm"}),
        ],
    )
    problems = dict(check_look(look))
    assert set(problems) == {
        "/filters/0/args/rm",
        "/filters/1/args/lx",
        "/filters/2/args/temperature",
    }
    assert "from -1 to 1" in problems["/filters/0/args/rm"]
    with pytest.raises(InvalidInput):
        look_filters(look, config=explicit_config(env={}), pack=None)


def test_lut_outside_the_roots_is_refused(tmp_path: Path) -> None:
    inside = tmp_path / "inside"
    inside.mkdir()
    outside = _identity_cube(tmp_path / "outside.cube")
    config = explicit_config([inside], tmp_path / "out", base_dir=inside, env={})
    with pytest.raises(Refused) as info:
        look_filters(Look(intent="x", lut=str(outside)), config=config, pack=None)
    assert info.value.code == "look_not_allowed"
    not_cube = inside / "grade.txt"
    not_cube.write_text("LUT_3D_SIZE 2\n", encoding="utf-8")
    with pytest.raises(Refused):
        look_filters(Look(intent="x", lut=str(not_cube)), config=config, pack=None)
    assert check_look(Look(intent="x", lut="looks/grade.3dl"))[0][0] == "/lut"


def test_escape_keeps_one_value() -> None:
    assert escape_filter_value("plain") == "plain"
    assert escape_filter_value("a:b") == "a\\\\:b"
    assert escape_filter_value("a,b") == "a\\,b"


@needs_ffmpeg
def test_lut_path_with_awkward_characters_runs(tmp_path: Path) -> None:
    folder = tmp_path / "grades: a,b'c [x]"
    folder.mkdir()
    lut = _identity_cube(folder / "id.cube")
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    chain = look_filters(Look(intent="x", lut=str(lut)), config=config, pack=None)
    result = ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=0x336699:s=32x16:d=0.04",
            "-vf",
            ",".join([*chain, "format=rgb24"]),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(result.stdout) == 32 * 16 * 3


@needs_ffmpeg
def test_apply_look_identity_and_grade(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    lut = _identity_cube(tmp_path / "id.cube")
    same = np.asarray(apply_look(image, Look(intent="x", lut=str(lut)), config=config, pack=None))
    assert same.shape == pixels.shape
    assert np.abs(same.astype(int) - pixels).max() <= 1
    brighter = apply_look(
        image,
        Look(intent="x", filters=[LookFilter(name="eq", args={"brightness": 0.1})]),
        config=config,
        pack=None,
    )
    assert np.asarray(brighter).astype(float).mean() > pixels.astype(float).mean() + 10
    unchanged = apply_look(image, Look(intent="x"), config=config, pack=None)
    assert np.array_equal(np.asarray(unchanged), pixels)


@needs_ffmpeg
def test_apply_look_keeps_alpha_and_runs_every_example_look(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    rgba = Image.new("RGBA", (40, 30), (120, 90, 60, 255))
    rgba.putpixel((0, 0), (120, 90, 60, 0))
    for name in ("talking_head", "lineup", "ramp"):
        for look in load_example(name).looks.values():
            graded = apply_look(rgba, look, config=config, pack=None)
            assert graded.mode == "RGBA" and graded.size == (40, 30)
            assert graded.getpixel((0, 0))[3] == 0
            assert graded.getpixel((5, 5))[3] == 255


# Sharma, Wu and Dalal (2005), table 1: pairs 1, 2, 7, 17, 25 and 34.
SHARMA_PAIRS = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize(("lab_a", "lab_b", "expected"), SHARMA_PAIRS)
def test_delta_e2000_matches_published_pairs(
    lab_a: tuple[float, float, float], lab_b: tuple[float, float, float], expected: float
) -> None:
    assert delta_e2000(lab_a, lab_b) == pytest.approx(expected, abs=0.01)
    assert delta_e2000(lab_b, lab_a) == pytest.approx(expected, abs=0.01)


def test_delta_e2000_of_a_color_with_itself_is_zero() -> None:
    assert delta_e2000((41.0, 12.0, -7.0), (41.0, 12.0, -7.0)) == 0.0


def test_lab_patch_known_colors() -> None:
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    image[:, :20] = (255, 255, 255)
    image[:, 20:] = (255, 0, 0)
    white = lab_patch(image, (0, 0, 20, 20))
    red = lab_patch(image, (20, 0, 20, 20))
    assert white == pytest.approx((100.0, 0.0, 0.0), abs=0.01)
    assert red == pytest.approx((53.24, 80.09, 67.20), abs=0.05)
    assert srgb_to_lab((255, 0, 0)) == pytest.approx(red, abs=1e-9)
    rgba = np.dstack([image, np.full((20, 40), 255, dtype=np.uint8)])
    assert lab_patch(rgba, (25, 5, 100, 100)) == pytest.approx(red, abs=1e-9)
    with pytest.raises(InvalidInput):
        lab_patch(image, (50, 50, 4, 4))

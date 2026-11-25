"""The caption style's full model: outline color, shadow, alignment and line height.

Each field has a default that draws the same pixels as before it existed, and
each is checked here on the pixels it changes. The example pack's caption
files are loaded through the pack loader, one test per style.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _m6_fixtures import REPO_ROOT, load_example, make_plan, write_pack
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core.captions import place_captions
from cutscene.core.text import AUTO_SHADOW, render_text, resolve_style
from cutscene.packs.load import load_pack
from cutscene.schemas.pack import PackBundle, PackCaptions, PackPlate, PackShadow

RED = "#FF0000"
GREEN = "#00FF00"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, cache_dir=tmp_path / "cache", env={}
    )


def _draw(
    config: Config,
    tmp_path: Path,
    name: str,
    style: PackCaptions,
    text: str = "Every frame",
    **kw: object,
):  # type: ignore[no-untyped-def]
    return render_text(
        text,
        style,
        pack=None,
        config=config,
        scale=1.0,
        box_width=2000,
        out=tmp_path / "out" / f"{name}.png",
        **kw,  # type: ignore[arg-type]
    )


def _near(png: Path, color: str, tol: int = 40, min_alpha: int = 1) -> np.ndarray:
    rgba = np.asarray(Image.open(png).convert("RGBA")).astype(int)
    target = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    close = np.abs(rgba[:, :, :3] - target).max(axis=2) <= tol
    return close & (rgba[:, :, 3] >= min_alpha)


def _alpha(png: Path) -> np.ndarray:
    return np.asarray(Image.open(png).convert("RGBA"))[:, :, 3].astype(int)


# ---------------------------------------------------------------- defaults


def test_defaults_are_the_old_fixed_values() -> None:
    style = PackCaptions()
    assert style.outline_color == "ground"
    assert style.shadow == "auto"
    assert style.align == "center"
    assert style.line_height == 1.2
    assert AUTO_SHADOW == PackShadow(color="ground", opacity=0.6, dx=0.0, dy=0.04, blur=0.1)


def test_auto_shadow_is_the_explicit_default_shadow_without_a_plate(
    config: Config, tmp_path: Path
) -> None:
    auto = _draw(config, tmp_path, "auto", PackCaptions())
    explicit = _draw(config, tmp_path, "explicit", PackCaptions(shadow=PackShadow()))
    assert auto.sha256 == explicit.sha256


def test_auto_shadow_is_none_with_a_plate(config: Config, tmp_path: Path) -> None:
    auto = _draw(config, tmp_path, "auto", PackCaptions(plate=PackPlate()))
    none = _draw(config, tmp_path, "none", PackCaptions(plate=PackPlate(), shadow=None))
    assert auto.sha256 == none.sha256


# ---------------------------------------------------------------- outline color


def test_outline_color_draws_the_stroke_in_that_color(config: Config, tmp_path: Path) -> None:
    red = _draw(config, tmp_path, "red", PackCaptions(outline_px=6, outline_color=RED, shadow=None))
    ground = _draw(config, tmp_path, "ground", PackCaptions(outline_px=6, shadow=None))
    assert _near(red.png, RED, tol=12, min_alpha=250).sum() > 300
    assert _near(ground.png, RED, tol=12, min_alpha=250).sum() == 0
    assert red.width == ground.width and red.height == ground.height


# ---------------------------------------------------------------- shadow


def test_no_shadow_leaves_only_the_text(config: Config, tmp_path: Path) -> None:
    shadowed = _draw(config, tmp_path, "shadowed", PackCaptions())
    bare = _draw(config, tmp_path, "bare", PackCaptions(shadow=None))
    # The shadow's reach is part of the margin; without it the block is tighter.
    assert bare.width < shadowed.width and bare.height < shadowed.height
    # Every visible pixel of the bare block is ink (white): there is no dark halo.
    alpha = _alpha(bare.png)
    rgb = np.asarray(Image.open(bare.png).convert("RGBA"))[:, :, :3].astype(int)
    assert (rgb[alpha > 0].min(axis=1) >= 200).all()


def test_shadow_color_offset_and_hard_edge(config: Config, tmp_path: Path) -> None:
    style = PackCaptions(shadow=PackShadow(color=GREEN, opacity=1.0, dx=0.0, dy=0.25, blur=0.0))
    drawn = _draw(config, tmp_path, "green", style)
    green = _near(drawn.png, GREEN, tol=12, min_alpha=250)
    assert green.sum() > 200
    white = _near(drawn.png, "#FFFFFF", tol=12, min_alpha=250)
    green_rows = np.where(green.any(axis=1))[0]
    white_rows = np.where(white.any(axis=1))[0]
    # dy 0.25 of a 46 px text: the shadow sits about 12 px lower than the text.
    assert green_rows.max() - white_rows.max() == pytest.approx(round(46 * 0.25), abs=1)
    # blur 0 is a hard shadow: far fewer half-transparent pixels than a blurred one.
    soft = _draw(
        config,
        tmp_path,
        "soft",
        PackCaptions(shadow=PackShadow(color=GREEN, opacity=1.0, dx=0.0, dy=0.25, blur=0.2)),
    )

    def faint(png: Path) -> int:
        alpha = _alpha(png)
        return int(((alpha > 0) & (alpha < 200)).sum())

    assert faint(drawn.png) * 3 < faint(soft.png)


def test_shadow_is_drawn_with_a_plate_when_set(config: Config, tmp_path: Path) -> None:
    style = PackCaptions(
        plate=PackPlate(color="#808080", opacity=1.0, pad_x=4, pad_y=4),
        shadow=PackShadow(color=GREEN, opacity=1.0, dx=0.1, dy=0.1, blur=0.0),
    )
    drawn = _draw(config, tmp_path, "plate_shadow", style)
    assert _near(drawn.png, GREEN, tol=12, min_alpha=250).sum() > 100
    # The plate grows no larger than its padding: the inset holds the shadow's extra room.
    plain = _draw(
        config,
        tmp_path,
        "plate_plain",
        PackCaptions(plate=PackPlate(color="#808080", opacity=1.0, pad_x=4, pad_y=4), shadow=None),
    )
    assert drawn.width - 2 * drawn.inset_x == plain.width - 2 * plain.inset_x
    assert drawn.height - 2 * drawn.inset_y == plain.height - 2 * plain.inset_y


def test_a_negative_offset_moves_the_shadow_up_and_left(config: Config, tmp_path: Path) -> None:
    style = PackCaptions(shadow=PackShadow(color=GREEN, opacity=1.0, dx=-0.2, dy=-0.2, blur=0.0))
    drawn = _draw(config, tmp_path, "up_left", style)
    green = _near(drawn.png, GREEN, tol=12, min_alpha=250)
    white = _near(drawn.png, "#FFFFFF", tol=12, min_alpha=250)
    assert np.where(green.any(axis=1))[0].min() < np.where(white.any(axis=1))[0].min()
    assert np.where(green.any(axis=0))[0].min() < np.where(white.any(axis=0))[0].min()


# ---------------------------------------------------------------- line height


def test_line_height_spaces_the_lines(config: Config, tmp_path: Path) -> None:
    text = "every frame has a receipt and the music sits under"
    tight = _draw(config, tmp_path, "tight", PackCaptions(shadow=None), text=text)
    loose = _draw(config, tmp_path, "loose", PackCaptions(shadow=None, line_height=2.0), text=text)
    assert len(tight.lines) == len(loose.lines) == 2
    # One gap between two lines grows by (2.0 - 1.2) times the 46 px size.
    assert loose.height - tight.height == pytest.approx(46 * 0.8, abs=1)


# ---------------------------------------------------------------- alignment


def _row_edges(png: Path, lines: int) -> list[tuple[int, int]]:
    """Left and right ink columns of each line band, top to bottom."""
    alpha = _alpha(png)
    rows = np.where(alpha.max(axis=1) > 128)[0]
    bands: list[list[int]] = []
    for r in rows:
        if bands and r - bands[-1][-1] <= 3:
            bands[-1].append(int(r))
        else:
            bands.append([int(r)])
    assert len(bands) == lines
    edges = []
    for band in bands:
        cols = np.where(alpha[band[0] : band[-1] + 1].max(axis=0) > 128)[0]
        edges.append((int(cols.min()), int(cols.max())))
    return edges


@pytest.mark.parametrize("align", ["left", "right"])
def test_align_lines_share_an_edge(config: Config, tmp_path: Path, align: str) -> None:
    text = "a\nevery frame has a receipt"
    drawn = _draw(
        config,
        tmp_path,
        align,
        PackCaptions(shadow=None, line_height=1.6),
        text=text,
        align=align,
    )
    (l1, r1), (l2, r2) = _row_edges(drawn.png, 2)
    if align == "left":
        assert abs(l1 - l2) <= 3 and r1 < r2 - 50
    else:
        assert abs(r1 - r2) <= 3 and l1 > l2 + 50


def _left_pack(tmp_path: Path, align: str) -> PackBundle:
    pack = write_pack(tmp_path / "pack")
    (pack.root / "captions" / "plate.json").write_text(
        json.dumps({"align": align, "shadow": None}), encoding="utf-8"
    )
    data = pack.pack.model_dump(mode="json", by_alias=True)
    data["brand"]["safe_area"].update({"left": 90, "right": 990})
    return PackBundle(root=pack.root, pack=type(pack.pack).model_validate(data))


@pytest.mark.parametrize("align", ["left", "right"])
def test_captions_sit_against_the_safe_area_edge(
    config: Config, tmp_path: Path, align: str
) -> None:
    pack = _left_pack(tmp_path, align)
    edl = load_example("talking_head_pack")
    plan = make_plan(edl)
    planned = plan.renditions[0]
    graphics, warnings = place_captions(
        edl, plan, planned, config=config, pack=pack, work_dir=tmp_path / "out" / "w"
    )
    assert warnings == []
    # 90 and 990 on the 1080-wide canvas are 30 and 330 on the 360-wide master.
    for g in graphics:
        cols = np.where(_alpha(Path(g.png)).max(axis=0) > 0)[0]
        if align == "left":
            assert abs(g.x + int(cols.min()) - 30) <= 2
        else:
            assert abs(g.x + int(cols.max()) + 1 - 330) <= 2


# ---------------------------------------------------------------- the example pack's styles


EXAMPLE_PACK = REPO_ROOT / "packs" / "example-studio"
STYLE_FILES = sorted(p.stem for p in (EXAMPLE_PACK / "captions").glob("*.json"))


def test_the_example_pack_has_caption_styles() -> None:
    assert {"plate", "bold", "lower-third"} <= set(STYLE_FILES)


@pytest.mark.parametrize("name", STYLE_FILES)
def test_example_style_file_states_every_field_and_loads(
    name: str, config: Config, tmp_path: Path
) -> None:
    data = json.loads((EXAMPLE_PACK / "captions" / f"{name}.json").read_text(encoding="utf-8"))
    assert set(data) == set(PackCaptions.model_fields), sorted(
        set(PackCaptions.model_fields) ^ set(data)
    )
    pack = load_pack("example-studio", config)
    assert pack.root is not None and pack.root.resolve() == EXAMPLE_PACK.resolve()
    style = resolve_style(f"pack:captions/{name}", pack)
    assert style == PackCaptions.model_validate(data)
    drawn = render_text(
        "Seven looks on one beat",
        style,
        pack=pack,
        config=config,
        scale=0.5,
        box_width=540,
        out=tmp_path / "out" / f"{name}.png",
    )
    assert drawn.missing_glyphs == []
    assert _alpha(drawn.png).max() == 255

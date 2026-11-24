"""Text drawing: styles, casing, wrapping, emphasis, cards and HTML templates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _m6_fixtures import ACCENT, REPO_ROOT, write_pack
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core.edl import CardSegment, Timeline
from cutscene.core.text import (
    BUILTIN_STYLES,
    RenderedText,
    apply_case,
    render_card,
    render_html,
    render_text,
    resolve_color,
    resolve_style,
    wrap_lines,
)
from cutscene.doctor import find_chrome
from cutscene.errors import InvalidInput, NotFound, Unavailable
from cutscene.schemas.pack import PackCaptions, PackPlate

needs_chrome = pytest.mark.skipif(find_chrome() is None, reason="no Chrome or Chromium binary")


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, cache_dir=tmp_path / "cache", env={}
    )


def _accent_pixels(png: Path, color: str = ACCENT) -> np.ndarray:
    rgba = np.asarray(Image.open(png).convert("RGBA")).astype(int)
    target = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    close = np.abs(rgba[:, :, :3] - target).max(axis=2) <= 12
    return close & (rgba[:, :, 3] >= 250)


# ---------------------------------------------------------------- wrapping and case


def test_wrap_at_30_characters_and_2_lines() -> None:
    text = "We started this in a garage and it grew from there"
    lines = wrap_lines(text, 30, 2)
    assert len(lines) == 2
    assert all(len(line) <= 30 for line in lines)
    assert " ".join(lines) == text
    assert abs(len(lines[0]) - len(lines[1])) <= 8


def test_wrap_keeps_short_text_on_one_line_and_reports_overflow() -> None:
    assert wrap_lines("every frame has", 30, 2) == ["every frame has"]
    long = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    lines = wrap_lines(long, 30, 2)
    assert len(lines) == 3
    assert all(len(line) <= 30 for line in lines)


def test_wrap_honors_breaks_and_long_words() -> None:
    assert wrap_lines("first line\nsecond line", 30, 2) == ["first line", "second line"]
    assert wrap_lines("first line\\nsecond", 30, 2) == ["first line", "second"]
    assert wrap_lines("a  supercalifragilisticexpialidocious  b", 10, 3) == [
        "a",
        "supercalifragilisticexpialidocious",
        "b",
    ]
    assert wrap_lines("   ", 30, 2) == []


def test_case_rules() -> None:
    assert apply_case("every frame has", "sentence") == "Every frame has"
    assert apply_case("we met Dana. then we left", "sentence") == "We met Dana. Then we left"
    assert apply_case("THE WHOLE THING", "sentence") == "The whole thing"
    assert apply_case("Mixed Case", "upper") == "MIXED CASE"
    assert apply_case("Mixed Case", "lower") == "mixed case"
    assert apply_case("iPhone at 3.5 mm", "as_written") == "iPhone at 3.5 mm"


# ---------------------------------------------------------------- styles and colors


def test_resolve_style_built_ins_and_pack(tmp_path: Path) -> None:
    assert resolve_style(None, None) == BUILTIN_STYLES["plain"]
    assert resolve_style("plate", None).plate is not None
    pack = write_pack(tmp_path / "pack")
    assert resolve_style(None, pack) == pack.pack.captions
    plate = resolve_style("pack:captions/plate", pack)
    assert plate.plate is not None and plate.plate.color == "ground"
    assert plate.size_px == 46 and plate.center_y == 1350
    assert resolve_style("pack:captions/plate.json", pack) == plate


def test_resolve_style_errors(tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    with pytest.raises(InvalidInput) as info:
        resolve_style("fancy", pack)
    assert "plain" in (info.value.fix or "")
    with pytest.raises(InvalidInput) as info:
        resolve_style("pack:captions/plate", None)
    assert info.value.code == "pack_missing"
    with pytest.raises(NotFound):
        resolve_style("pack:captions/missing", pack)
    (pack.root / "captions" / "bad.json").write_text(json.dumps({"max_lines": 9}), encoding="utf-8")
    with pytest.raises(InvalidInput) as info:
        resolve_style("pack:captions/bad", pack)
    assert info.value.details["issues"]


def test_resolve_color(tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    assert resolve_color("accent", pack) == ACCENT
    assert resolve_color("ink", None) == "#FFFFFF"
    assert resolve_color("#abcdef", None) == "#ABCDEF"
    with pytest.raises(InvalidInput):
        resolve_color("teal", None)


# ---------------------------------------------------------------- drawing


def test_caption_png_matches_rendered_text(config: Config, tmp_path: Path) -> None:
    out = tmp_path / "out" / "cap.png"
    drawn = render_text(
        "every frame has a receipt",
        PackCaptions(),
        pack=None,
        config=config,
        scale=1 / 3,
        box_width=340,
        out=out,
    )
    assert isinstance(drawn, RenderedText)
    with Image.open(out) as png:
        assert png.size == (drawn.width, drawn.height)
        assert png.mode == "RGBA"
    assert drawn.renderer == "pillow"
    assert drawn.lines == ["Every frame has a receipt"]
    assert drawn.font_px == pytest.approx(46 / 3, abs=0.01)
    alpha = np.asarray(Image.open(out))[:, :, 3]
    assert alpha.max() == 255 and alpha[0, 0] == 0


def test_emphasis_pixels_carry_the_accent_color(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    style = resolve_style("pack:captions/plate", pack)
    with_emphasis = render_text(
        "a receipt and",
        style,
        pack=pack,
        config=config,
        scale=1.0,
        box_width=1000,
        emphasis=["receipt"],
        out=tmp_path / "out" / "em.png",
    )
    plain = render_text(
        "a receipt and",
        style,
        pack=pack,
        config=config,
        scale=1.0,
        box_width=1000,
        out=tmp_path / "out" / "plain.png",
    )
    accent = _accent_pixels(with_emphasis.png)
    assert accent.sum() > 200
    assert _accent_pixels(plain.png).sum() == 0
    columns = np.where(accent.any(axis=0))[0]
    # "receipt" sits between "a " and " and": its pixels are away from both ends.
    assert columns.min() > with_emphasis.width * 0.12
    assert columns.max() < with_emphasis.width * 0.80


def test_text_shrinks_to_fit_the_box(config: Config, tmp_path: Path) -> None:
    drawn = render_text(
        "a long single line of text",
        PackCaptions(max_chars_per_line=60),
        pack=None,
        config=config,
        scale=1.0,
        box_width=200,
        out=tmp_path / "out" / "small.png",
    )
    assert drawn.shrunk
    assert drawn.width - 2 * drawn.inset_x <= 200
    assert drawn.font_px < 46


def test_same_inputs_same_bytes_and_cache(config: Config, tmp_path: Path) -> None:
    style = PackCaptions(plate=PackPlate(), outline_px=2)
    first = render_text(
        "Same bytes",
        style,
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "1.png",
    )
    second = render_text(
        "Same bytes",
        style,
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "2.png",
    )
    assert first.sha256 == second.sha256
    assert (tmp_path / "out" / "1.png").read_bytes() == (tmp_path / "out" / "2.png").read_bytes()
    cached = list((config.cache_dir / "text").glob("*.png"))
    assert len(cached) == 1 and len(cached[0].stem) == 16


def test_characters_without_a_glyph_are_reported(config: Config, tmp_path: Path) -> None:
    """Pillow's built-in face has no accented letters or dashes; boxes are never drawn silently."""
    accented = render_text(
        "café for josé",
        PackCaptions(),
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "accented.png",
    )
    assert accented.missing_glyphs == ["é"]
    assert accented.lines == ["Café for josé"]
    dashed = render_text(
        "one — two",
        PackCaptions(),
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "dash.png",
    )
    hyphen = render_text(
        "one - two",
        PackCaptions(),
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "hyphen.png",
    )
    assert dashed.missing_glyphs == []
    assert dashed.lines == ["One — two"]
    assert dashed.sha256 == hyphen.sha256
    plain = render_text(
        "plain ascii, “quoted”",
        PackCaptions(),
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "ascii.png",
    )
    assert plain.missing_glyphs == []
    again = render_text(
        "café for josé",
        PackCaptions(),
        pack=None,
        config=config,
        scale=0.5,
        box_width=500,
        out=tmp_path / "out" / "accented2.png",
    )
    assert again.missing_glyphs == ["é"]


def test_fill_template_escapes_values() -> None:
    from cutscene.core.text import _fill_template

    filled = _fill_template(
        "<p>{{text}}</p><i>{{ sub }}</i>{{unknown}}<div>{{html}}</div>",
        {"text": '<b>A & "B"</b>', "sub": "it's"},
        {"html": "<br>"},
    )
    assert filled == (
        "<p>&lt;b&gt;A &amp; &quot;B&quot;&lt;/b&gt;</p><i>it&#x27;s</i><div><br></div>"
    )


def test_render_card_plain(config: Config, tmp_path: Path) -> None:
    timeline = Timeline(fps="30/1", width=360, height=640, background="#101418")
    card = CardSegment(id="end", kind="card", duration=1.0, text="Seven looks. One beat.")
    out = render_card(
        card, timeline=timeline, pack=None, config=config, out=tmp_path / "out" / "c.png"
    )
    with Image.open(out) as png:
        assert png.size == (360, 640)
        rgb = np.asarray(png.convert("RGB")).astype(int)
    assert tuple(rgb[5, 5]) == (0x10, 0x14, 0x18)
    middle = rgb[300:340, :]
    assert (middle.min(axis=2) > 200).sum() > 50


def test_render_card_uses_pack_colors(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    timeline = Timeline(fps="30/1", width=360, height=640, background="#101418")
    card = CardSegment(id="end", kind="card", duration=1.0, text="Hi", sub="there")
    out = render_card(
        card, timeline=timeline, pack=pack, config=config, out=tmp_path / "out" / "c.png"
    )
    rgb = np.asarray(Image.open(out).convert("RGB"))
    assert tuple(rgb[0, 0]) == (0, 0, 0)


def test_template_without_chrome_is_unavailable(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutscene.doctor

    monkeypatch.setattr(cutscene.doctor, "find_chrome", lambda config=None: None)
    pack = write_pack(tmp_path / "pack")
    with pytest.raises(Unavailable) as info:
        render_html(
            pack.root / "templates" / "card.html",
            {"text": "x"},
            width=100,
            height=100,
            out=tmp_path / "out" / "t.png",
            config=config,
        )
    assert getattr(info.value, "feature", None) == "chrome"


@needs_chrome
@pytest.mark.needs_chrome
def test_render_html_fills_and_escapes(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    out = render_html(
        pack.root / "templates" / "card.html",
        {
            "text": "<b>Bold & loud</b>",
            "sub": "sub",
            "ink": "#FFFFFF",
            "ground": "#204060",
            "accent": ACCENT,
            "width": "240",
            "height": "160",
        },
        width=240,
        height=160,
        out=tmp_path / "out" / "card.png",
        config=config,
    )
    with Image.open(out) as png:
        assert png.size == (240, 160)
        rgb = np.asarray(png.convert("RGB")).astype(int)
    assert tuple(rgb[2, 2]) == (0x20, 0x40, 0x60)
    assert (rgb.min(axis=2) > 200).sum() > 100


@needs_chrome
@pytest.mark.needs_chrome
def test_render_card_from_the_example_pack_template(config: Config, tmp_path: Path) -> None:
    """The card template of the example pack renders; the shared fake pack stands in when the example pack has none yet."""
    real = REPO_ROOT / "packs" / "example-studio" / "templates"
    candidates = sorted(real.glob("card*.html")) if real.is_dir() else []
    pack = write_pack(tmp_path / "pack")
    template = candidates[0] if candidates else pack.root / "templates" / "card.html"
    out = render_html(
        template,
        {
            "text": "Every frame has a receipt.",
            "sub": "cutscene",
            "ink": "#FFFFFF",
            "ground": "#000000",
            "accent": ACCENT,
            "width": "360",
            "height": "640",
        },
        width=360,
        height=640,
        out=tmp_path / "out" / "card.png",
        config=config,
        transparent=False,
    )
    with Image.open(out) as png:
        assert png.size == (360, 640)
        extrema = png.convert("L").getextrema()
    assert extrema[1] - extrema[0] > 64


@needs_chrome
@pytest.mark.needs_chrome
def test_template_caption_style_draws_through_chrome(config: Config, tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack")
    style = PackCaptions(template="templates/caption.html", size_px=30)
    drawn = render_text(
        "a receipt and",
        style,
        pack=pack,
        config=config,
        scale=1.0,
        box_width=600,
        emphasis=["receipt"],
        out=tmp_path / "out" / "tpl.png",
    )
    assert drawn.renderer == "chrome"
    with Image.open(drawn.png) as png:
        assert png.size == (drawn.width, drawn.height)
    assert drawn.width < 600
    assert _accent_pixels(drawn.png, ACCENT).sum() > 20


@needs_chrome
@pytest.mark.needs_chrome
def test_render_html_runs_no_script_and_fetches_nothing(config: Config, tmp_path: Path) -> None:
    """A template's scripts do not run and its http requests never leave the machine."""
    import http.server
    import threading

    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        page = tmp_path / "hostile.html"
        page.write_text(
            "<!doctype html><html><head><style>html, body { margin: 0; background: #0000ff; }</style>"
            f'<link rel="stylesheet" href="http://127.0.0.1:{port}/css"></head><body>'
            f'<img src="http://127.0.0.1:{port}/img"><img src="http://localhost:{port}/img2">'
            f'<script>document.body.style.background = "#ff0000"; fetch("http://127.0.0.1:{port}/js");</script>'
            "<p>{{text}}</p></body></html>",
            encoding="utf-8",
        )
        out = render_html(
            page,
            {"text": "<script>document.body.style.background='#ff0000'</script>"},
            width=120,
            height=80,
            out=tmp_path / "out" / "hostile.png",
            config=config,
            transparent=False,
        )
    finally:
        server.shutdown()
        server.server_close()
    rgb = np.asarray(Image.open(out).convert("RGB")).astype(int)
    red = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 60) & (rgb[:, :, 2] < 60)
    assert red.sum() == 0
    assert tuple(rgb[79, 119]) == (0, 0, 255)
    assert hits == []

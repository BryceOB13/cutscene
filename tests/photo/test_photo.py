"""Tests for module P1: post/1 validation, rendering, the carousel checks and the photo commands.

Every test reads the generated photos of the session's test set. Renders are
at most 1080x1350 and three slides, and write only under ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.synth import read_frame_id
from cutscene.errors import InvalidInput, Refused, Unavailable
from cutscene.photo import (
    check_envelope,
    check_post,
    export_cube,
    load_post,
    open_image,
    photo_check_set,
    render_envelope,
    render_post,
    validate_envelope,
    validate_post,
)
from cutscene.photo.decode import image_size, srgb_icc
from cutscene.photo.render import PhotoReceipt, load_receipt
from cutscene.schemas.post import Post
from cutscene.schemas.task import CheckSetEntry, PhotoSpec
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, envelope_for_exception

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "post" / "carousel.json"
SMALL_SPEC = PhotoSpec(
    width=432,
    height=540,
    slides_min=3,
    slides_max=10,
    caption_max_chars=600,
    hashtags_max=3,
    storyboard_min_beats=3,
)


def _budget_for() -> Callable[..., int]:
    """T1's ``budget_for``, or a small fake that holds the contract's three photo rows until T1 lands."""
    try:
        from cutscene.profiles import budget_for

        return budget_for
    except ImportError:
        rows = {"photo validate": (60, 90), "photo render": (300, 0), "photo check": (120, 80)}

        def fake(name: str, *, issues: int = 0, checks_listed: int = 0, **_: Any) -> int:
            base, per = rows[name]
            return base + per * issues + 40 * checks_listed

        return fake


budget_for = _budget_for()


@pytest.fixture
def photo_config(synth_set: Any, tmp_path: Path) -> Config:
    """The generated set as the footage root, the output root inside the project folder, as the budgets assume."""
    (tmp_path / "photos").symlink_to(synth_set.root / "photos", target_is_directory=True)
    return explicit_config([synth_set.root], tmp_path / "out", base_dir=tmp_path, env={})


@pytest.fixture
def photo_ctx(photo_config: Config) -> ToolContext:
    return ToolContext.create(photo_config, surface="test")


def _example() -> dict[str, Any]:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _three_looks_post(looks: dict[str, Any], assign: list[str]) -> Post:
    return Post.model_validate(
        {
            "schema": "post/1",
            "width": 360,
            "height": 450,
            "sources": {
                "a": {"path": "photos/photo_landscape.jpg"},
                "b": {"path": "photos/photo_portrait.png"},
                "c": {"path": "photos/photo_exif.jpg"},
            },
            "looks": looks,
            "slides": [
                {
                    "id": f"s{i + 1}",
                    "source": src,
                    "look": look,
                    "alt": f"Test pattern photo {src} with shapes.",
                }
                for i, (src, look) in enumerate(zip("abc", assign, strict=True))
            ],
            "caption": "Three frames.",
            "storyboard": ["one", "two", "three"],
        }
    )


# ---------------------------------------------------------------- render


def test_example_renders_at_1080x1350_upright_with_matching_frame_ids(photo_config: Config) -> None:
    post = load_post(_example()).model_copy(update={"width": 1080, "height": 1350})
    report = validate_post(post, config=photo_config)
    assert report.ok, report.errors
    assert {w.rule for w in report.warnings} == {"upscale"}
    done = render_post(post, Path("out/carousel"), config=photo_config)
    assert [p.name for p in done.slides] == ["01_s1.jpg", "02_s2.jpg", "03_s3.jpg"]
    assert done.cube is not None and done.cube.name == "clean.cube"
    assert done.verified["slides"] == 3 and done.verified["icc"] == 3
    for slide, path in zip(post.slides, done.slides, strict=True):
        with Image.open(path) as image:
            assert image.format == "JPEG"
            assert image.size == (1080, 1350)
            assert image.info.get("icc_profile") == srgb_icc()
        source = photo_config.resolve_read(post.sources[slide.source].path)
        assert read_frame_id(path) == read_frame_id(open_image(source))
    # The EXIF-rotated photo is shown upright: its display size is portrait.
    assert image_size(photo_config.resolve_read("photos/photo_exif.jpg")) == (480, 640)
    receipt = load_receipt(done.receipt)
    assert isinstance(receipt, PhotoReceipt)
    assert [s.crop for s in receipt.slides] == [tuple(s.crop) for s in post.slides if s.crop]
    assert receipt.looks[0].filters == ["eq=contrast=1.04"]
    written = load_post(json.loads(done.post_json.read_text(encoding="utf-8")))
    assert all(s.crop is not None for s in written.slides)


def test_render_is_byte_identical_and_refuses_overwrite(photo_config: Config) -> None:
    post = load_post(_example())
    first = render_post(post, Path("out/a"), config=photo_config)
    second = render_post(post, Path("out/b"), config=photo_config)
    for a, b in zip(first.slides, second.slides, strict=True):
        assert a.read_bytes() == b.read_bytes()
    with pytest.raises(Refused) as caught:
        render_post(post, Path("out/a"), config=photo_config)
    assert caught.value.code == "exists"
    fewer = post.model_copy(update={"slides": post.slides[:2]})
    redone = render_post(fewer, Path("out/a"), config=photo_config, overwrite=True)
    assert sorted(p.name for p in redone.out_dir.glob("*.jpg")) == ["01_s1.jpg", "02_s2.jpg"]


def test_default_crop_is_the_largest_centered_rectangle(photo_config: Config) -> None:
    data = _example()
    for slide in data["slides"]:
        slide.pop("crop")
    post = load_post(data)
    done = render_post(post, Path("out/default"), config=photo_config)
    crops = [s.crop for s in load_receipt(done.receipt).slides]
    assert crops == [(0, 0, 512, 640), (150, 0, 340, 426), (0, 20, 480, 600)]


def test_invalid_post_writes_nothing(photo_config: Config) -> None:
    data = _example()
    data["slides"][1]["crop"] = [400, 0, 340, 426]
    with pytest.raises(InvalidInput) as caught:
        render_post(load_post(data), Path("out/bad"), config=photo_config)
    assert caught.value.details["issues"][0]["rule"] == "crop_inside_source"
    assert not (photo_config.output_root / "bad").exists()  # type: ignore[operator]


def test_high_detail_slide_renders_past_the_optimizer_buffer(
    photo_config: Config, capfd: pytest.CaptureFixture[str]
) -> None:
    # Full-range noise at 4:4:4 and quality 92 needs about 3 bytes per pixel,
    # more than the 1 byte per pixel Pillow gives the optimizing encoder.
    noise = np.random.default_rng(7).integers(0, 256, (450, 360, 3), dtype=np.uint8)
    src = photo_config.output_root / "src"  # type: ignore[operator]
    src.mkdir(parents=True)
    Image.fromarray(noise).save(src / "noise.png")
    data = {
        "schema": "post/1",
        "width": 360,
        "height": 450,
        "sources": {"n": {"path": str(src / "noise.png")}},
        "slides": [{"id": "s1", "source": "n", "alt": "Colored noise filling the frame."}],
        "caption": "Noise.",
    }
    done = render_post(load_post(data), Path("out/noise"), config=photo_config)
    with Image.open(done.slides[0]) as back:
        assert back.size == (360, 450)
    # Grain is lost per pixel but kept per 8x8 block, so the readback passes.
    assert done.verified["jpeg_error_max"] > 4.0
    assert done.verified["block_error_max"] < 1.0
    again = render_post(load_post(data), Path("out/noise2"), config=photo_config)
    assert again.slides[0].read_bytes() == done.slides[0].read_bytes()
    assert "Suspension" not in capfd.readouterr().err


def test_photo_past_the_pixel_limit_is_not_media(
    photo_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = photo_config.output_root / "big.png"  # type: ignore[operator]
    big.parent.mkdir(parents=True)
    Image.new("RGB", (200, 250), (90, 90, 90)).save(big)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10_000)
    data = {
        "schema": "post/1",
        "width": 360,
        "height": 450,
        "sources": {"b": {"path": str(big)}},
        "slides": [{"id": "s1", "source": "b", "alt": "A flat gray frame for the test."}],
        "caption": "Big.",
    }
    report = validate_post(load_post(data), config=photo_config)
    assert [(i.path, i.rule) for i in report.errors] == [("/sources/b/path", "source_kind")]
    with pytest.raises(InvalidInput) as caught:
        open_image(big)
    assert caught.value.code == "not_media"


# ---------------------------------------------------------------- validation


def test_crop_past_the_edge_fails_with_a_fix_that_passes(photo_config: Config) -> None:
    data = _example()
    data["slides"][1]["crop"] = [400, 0, 340, 426]
    report = validate_post(load_post(data), config=photo_config)
    assert not report.ok
    issue = report.errors[0]
    assert (issue.path, issue.rule) == ("/slides/1/crop", "crop_inside_source")
    assert issue.fix.startswith("set crop to ")
    data["slides"][1]["crop"] = json.loads(issue.fix.removeprefix("set crop to "))
    assert validate_post(load_post(data), config=photo_config).ok


def test_every_problem_comes_back_in_one_pass(photo_config: Config) -> None:
    data = _example()
    data["slides"][0]["crop"] = [0, 0, 512, 512]
    data["slides"][1]["look"] = "warm"
    data["slides"][2]["source"] = "nothing"
    data["slides"][2]["alt"] = "pic"
    data["cover"] = "s9"
    data["looks"]["clean"]["filters"].append({"name": "eq", "args": {"contrast": 2000}})
    data["hashtags"] = ["a", "b", "c", "d"]
    report = validate_post(load_post(data), config=photo_config, spec=SMALL_SPEC)
    rules = {(i.path, i.rule) for i in report.errors}
    assert ("/slides/0/crop", "crop_aspect") in rules
    assert ("/slides/1/look", "look_exists") in rules
    assert ("/slides/2/source", "source_exists") in rules
    assert ("/slides/2/alt", "alt_text") in rules
    assert ("/cover", "cover_exists") in rules
    assert ("/looks/clean/filters/1/args/contrast", "look_options") in rules
    assert ("/hashtags", "spec_hashtags") in rules
    assert report.stages == ["schema", "rules", "spec"]


def test_odd_crop_fails_the_schema_stage(photo_ctx: ToolContext) -> None:
    data = _example()
    data["slides"][0]["crop"] = [1, 0, 511, 640]
    envelope = validate_envelope(data, photo_ctx)
    assert envelope.status == "ok"
    result = envelope.result or {}
    assert result["ok"] is False
    assert result["issues"][0]["rule"] == "crop_even_for_420"
    assert envelope.exit_code() == 1


# ---------------------------------------------------------------- grade spread


def test_delta_e_spread_of_one_look_is_under_the_limit_and_of_three_looks_over_it(
    photo_config: Config,
) -> None:
    spec = PhotoSpec(width=360, height=450, slides_min=3, storyboard_min_beats=3)
    one = {
        "warm": {
            "intent": "Warm and a little brighter.",
            "filters": [
                {"name": "colortemperature", "args": {"temperature": 4500}},
                {"name": "eq", "args": {"brightness": 0.03}},
            ],
        }
    }
    same = _three_looks_post(one, ["warm", "warm", "warm"])
    render_post(same, Path("out/same"), config=photo_config)
    report = check_post(Path("out/same"), config=photo_config, spec=spec)
    spread = next(c for c in report.checks if c.name == "photo_delta_e_spread")
    assert spread.ok is True, spread
    assert float(spread.measured) < 2.0
    looks = {
        "warm": one["warm"],
        "cool": {
            "intent": "Cold, blue shadows.",
            "filters": [{"name": "colortemperature", "args": {"temperature": 10000}}],
        },
        "dark": {
            "intent": "Dark and muted.",
            "filters": [{"name": "eq", "args": {"brightness": -0.15, "saturation": 0.4}}],
        },
    }
    mixed = _three_looks_post(looks, ["warm", "cool", "dark"])
    render_post(mixed, Path("out/mixed"), config=photo_config)
    report = check_post(Path("out/mixed"), config=photo_config, spec=spec)
    spread = next(c for c in report.checks if c.name == "photo_delta_e_spread")
    assert spread.ok is False, spread
    assert float(spread.measured) > 4.0


# ---------------------------------------------------------------- checks


def test_checks_pass_on_a_rendered_example_and_catch_a_swapped_slide(photo_config: Config) -> None:
    post = load_post(_example())
    done = render_post(post, Path("out/ok"), config=photo_config)
    (done.out_dir / "REPORT.md").write_text(
        "Why these three frames, in this order. " * 8, encoding="utf-8"
    )
    report = check_post(done.out_dir, config=photo_config, spec=SMALL_SPEC)
    by_name = {c.name: c for c in report.checks}
    assert report.ok, [c for c in report.checks if c.ok is not True]
    assert set(by_name) == {e.name for e in photo_check_set().checks}
    assert float(by_name["photo_sources_and_crops"].measured) > 0.9
    # A slide that shows another photo fails the crop match.
    other = done.slides[2]
    Image.open(done.slides[0]).save(other, quality=92)
    report = check_post(done.out_dir, config=photo_config, spec=SMALL_SPEC)
    failed = {c.name for c in report.checks if c.ok is False}
    assert "photo_sources_and_crops" in failed
    assert not report.ok


def test_originals_untouched_sees_a_changed_source(synth_set: Any, tmp_path: Path) -> None:
    roots = tmp_path / "shoot"
    roots.mkdir()
    for name in ("photo_landscape.jpg", "photo_portrait.png", "photo_exif.jpg"):
        (roots / name).write_bytes((synth_set.root / "photos" / name).read_bytes())
    config = explicit_config([roots], tmp_path / "out", base_dir=tmp_path, env={})
    data = _example()
    for src in data["sources"].values():
        src["path"] = "shoot/" + Path(src["path"]).name
    done = render_post(load_post(data), Path("out/x"), config=config)
    with (roots / "photo_landscape.jpg").open("ab") as handle:
        handle.write(b"\0")
    report = check_post(done.out_dir, config=config, spec=SMALL_SPEC)
    check = next(c for c in report.checks if c.name == "photo_originals_untouched")
    assert check.ok is False and check.measured == "2/3"


def test_brand_voice_runs_only_where_terms_are_given(photo_config: Config) -> None:
    done = render_post(load_post(_example()), Path("out/voice"), config=photo_config)
    assert "photo_brand_voice" not in {e.name for e in photo_check_set().checks}
    report = check_post(
        done.out_dir,
        config=photo_config,
        spec=SMALL_SPEC,
        check_set=photo_check_set(brand_terms=["grade"]),
    )
    check = next(c for c in report.checks if c.name == "photo_brand_voice")
    assert check.ok is False and check.measured == 1
    assert "grade" not in check.detail
    report = check_post(
        done.out_dir,
        config=photo_config,
        spec=SMALL_SPEC,
        check_set=photo_check_set(brand_terms=["luxury"]),
    )
    assert next(c for c in report.checks if c.name == "photo_brand_voice").ok is True


def test_missing_post_fails_every_post_check(photo_config: Config) -> None:
    folder = photo_config.output_root / "empty"  # type: ignore[operator]
    folder.mkdir(parents=True)
    report = check_post(folder, config=photo_config, spec=SMALL_SPEC)
    assert not report.ok
    assert report.total == len(photo_check_set().checks)
    hard = [c for c in report.checks if c.hard and c.name != "photo_originals_untouched"]
    assert all(c.ok is False for c in hard)


def test_person_box_is_soft_and_runs_or_names_what_it_needs(photo_config: Config) -> None:
    done = render_post(load_post(_example()), Path("out/people"), config=photo_config)
    report = check_post(done.out_dir, config=photo_config, spec=SMALL_SPEC)
    check = next(c for c in report.checks if c.name == "photo_person_box")
    assert check.hard is False
    if check.ok is None:
        assert check.skipped and ("OpenCV" in check.skipped or "opencv" in check.skipped)
    else:
        assert check.ok is True


# ---------------------------------------------------------------- cube


def test_cube_matches_apply_look(photo_config: Config, tmp_path: Path) -> None:
    from cutscene.core.edl import Look
    from cutscene.core.looks import apply_look

    if not ff.has("lut3d"):
        pytest.skip("this ffmpeg has no lut3d filter")
    look = Look.model_validate(
        {
            "intent": "Warm, more contrast.",
            "filters": [
                {"name": "eq", "args": {"contrast": 1.1, "saturation": 1.2}},
                {"name": "colorbalance", "args": {"rs": 0.1, "bs": -0.1}},
                {"name": "vignette"},
            ],
        }
    )
    cube = export_cube(look, tmp_path / "out" / "warm.cube", config=photo_config, pack=None)
    text = cube.read_text(encoding="utf-8")
    assert "LUT_3D_SIZE 33" in text and "Left out" in text and "vignette" in text
    source = open_image(photo_config.resolve_read("photos/photo_landscape.jpg"))
    color = look.model_copy(update={"filters": look.filters[:2]})
    want = np.asarray(apply_look(source, color, config=photo_config, pack=None), dtype=np.float64)
    width, height = source.size
    result = ff.run_ffmpeg(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-i",
            "-",
            "-vf",
            f"lut3d=file={cube}:interp=tetrahedral",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdin=source.tobytes(),
    )
    got = np.frombuffer(result.stdout[: width * height * 3], dtype=np.uint8).reshape(
        height, width, 3
    )
    assert float(np.abs(got.astype(np.float64) - want).mean()) < 1.5


# ---------------------------------------------------------------- decoders


def test_heic_and_raw_without_decoders_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heic = tmp_path / "a.heic"
    heic.write_bytes(b"\0\0\0\x18ftypheic" + b"\0" * 32)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    with pytest.raises(Unavailable) as caught:
        open_image(heic)
    assert caught.value.feature == "heif" and "cutscene[photo]" in (caught.value.fix or "")
    raw = tmp_path / "a.arw"
    raw.write_bytes(b"\0" * 64)
    monkeypatch.setitem(sys.modules, "rawpy", None)
    with pytest.raises(Unavailable) as caught:
        open_image(raw)
    assert caught.value.feature == "raw" and caught.value.fix == "pip install rawpy"


def test_heic_opens_upright_through_pillow_heif(synth_set: Any, tmp_path: Path) -> None:
    heif = pytest.importorskip("pillow_heif")
    heif.register_heif_opener()
    upright = open_image(synth_set.root / "photos" / "photo_exif.jpg")
    path = tmp_path / "exif.heic"
    upright.save(path, format="HEIF", quality=95)
    opened = open_image(path)
    assert opened.size == (480, 640)
    assert read_frame_id(opened) == read_frame_id(upright)


# ---------------------------------------------------------------- envelopes and budgets


def test_command_envelopes_fit_their_budgets(photo_ctx: ToolContext, photo_config: Config) -> None:
    data = _example()
    valid = validate_envelope(data, photo_ctx)
    assert valid.status == "ok" and (valid.result or {})["ok"] is True
    issues = len((valid.result or {}).get("issues", []))
    assert json_tokens(valid.to_compact_dict()) <= budget_for("photo validate", issues=issues)
    broken = _example()
    broken["slides"][1]["crop"] = [400, 0, 340, 426]
    broken["slides"][2]["look"] = "nope"
    bad = validate_envelope(broken, photo_ctx)
    count = len((bad.result or {})["issues"])
    assert count == 2
    assert json_tokens(bad.to_compact_dict()) <= budget_for("photo validate", issues=count)

    rendered = render_envelope(data, "out/budget", photo_ctx)
    assert rendered.status == "ok", rendered.to_compact_dict()
    assert json_tokens(rendered.to_compact_dict()) <= budget_for("photo render")
    assert rendered.receipt == "out/budget/receipt.json"

    folder = photo_config.output_root / "budget"  # type: ignore[operator]
    (folder / "REPORT.md").write_text(
        "A short note on the order of the slides. " * 8, encoding="utf-8"
    )
    checked = check_envelope("out/budget", photo_ctx, spec=SMALL_SPEC)
    result = checked.result or {}
    assert checked.status == "ok"
    problems = len(result.get("problems", []))
    assert json_tokens(checked.to_compact_dict()) <= budget_for("photo check", issues=problems)
    assert (folder / "checks.json").is_file()

    refused = render_envelope("/etc/hosts", "out/x", photo_ctx)
    assert refused.status == "refused"
    assert json_tokens(refused.to_compact_dict()) <= 500
    outside = check_envelope("/", photo_ctx)
    assert outside.status == "refused" and json_tokens(outside.to_compact_dict()) <= 500


def test_check_lists_every_check_under_max(
    photo_ctx: ToolContext, photo_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The profile is the session's configuration field (docs/internals/contracts.md 8.0 item 1).
    photo_ctx = ToolContext.create(
        photo_config.model_copy(update={"profile": "token_max"}), surface="test"
    )
    render_envelope(_example(), "out/max", photo_ctx)
    checked = check_envelope("out/max", photo_ctx, spec=SMALL_SPEC)
    result = checked.result or {}
    listed = len(result.get("passing", []))
    assert listed == result["passed"] and listed > 0
    assert all("measured" in line or "wanted" in line for line in result["passing"])
    problems = len(result.get("problems", []))
    assert json_tokens(checked.to_compact_dict()) <= budget_for(
        "photo check", issues=problems, checks_listed=listed
    )


def test_ffmpeg_error_envelope_stays_small() -> None:
    from cutscene.core.ffmpeg import FFmpegError

    stderr = "\n".join(f"line {i} " + "x" * 150 for i in range(500))
    exc = FFmpegError("ffmpeg", ["ffmpeg", "-i", "-"], 1, stderr, 0.1)
    assert json_tokens(envelope_for_exception(exc).to_compact_dict()) <= 500


def test_cli_prints_one_json_line_and_exits_by_status(
    run_cli: Callable[..., Any], synth_set: Any, tmp_path: Path
) -> None:
    (tmp_path / "photos").symlink_to(synth_set.root / "photos", target_is_directory=True)
    (tmp_path / "carousel.json").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    config = tmp_path / "cutscene.toml"
    config.write_text(
        f'[roots]\nfootage = ["{tmp_path}", "{synth_set.root}"]\noutput = "{tmp_path / "out"}"\n',
        encoding="utf-8",
    )
    env = {"CUTSCENE_CONFIG": str(config), "CUTSCENE_CACHE_DIR": str(tmp_path / "cache")}
    done = run_cli(["photo", "render", "carousel.json", "--out", "out/cli"], cwd=tmp_path, env=env)
    lines = done.stdout.strip().splitlines()
    assert len(lines) == 1, done.stdout + done.stderr
    assert json.loads(lines[0])["status"] == "ok"
    assert done.returncode == 0
    again = run_cli(["photo", "render", "carousel.json", "--out", "out/cli"], cwd=tmp_path, env=env)
    assert json.loads(again.stdout)["error"]["code"] == "exists"
    assert again.returncode == 3
    checked = run_cli(["photo", "check", "out/cli"], cwd=tmp_path, env=env)
    assert json.loads(checked.stdout)["status"] == "ok"
    assert checked.returncode == 1  # the default limits want 6 slides; the example has 3
    usage = run_cli(["photo", "render"], cwd=tmp_path, env=env)
    assert usage.returncode == 2
    assert os.path.isfile(tmp_path / "out" / "cli" / "checks.json")


def test_check_set_rejects_unknown_names(photo_config: Config) -> None:
    done = render_post(load_post(_example()), Path("out/names"), config=photo_config)
    bad = photo_check_set().model_copy(update={"checks": [CheckSetEntry(name="true_peak")]})
    with pytest.raises(InvalidInput):
        check_post(done.out_dir, config=photo_config, spec=SMALL_SPEC, check_set=bad)

"""Regression tests for the second review round of the core modules (core modules).

Each test rebuilds one finding inside a temporary folder the test owns and
checks the fixed behavior: a pack font, a speech model, a glob pattern, a
Chrome profile or a LUT copy never reaches a file outside the roots, and
every result stays within its budget.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from _m6_fixtures import write_pack
from PIL import Image, ImageFont

from cutscene.config import Config, explicit_config
from cutscene.core.edl import CardSegment, Timeline
from cutscene.core.text import render_card
from cutscene.errors import CutsceneError
from cutscene.schemas.pack import PackBundle


@pytest.fixture
def box(tmp_path: Path) -> Path:
    """``foot/`` (read root), ``out/`` (write root) and ``outside/`` (neither), all inside ``tmp_path``."""
    for name in ("foot", "out", "outside"):
        (tmp_path / name).mkdir()
    return tmp_path


def _config(box: Path, **extra: object) -> Config:
    return explicit_config([box / "foot"], box / "out", base_dir=box, env={}, **extra)  # type: ignore[arg-type]


# ---------------------------------------------------------------- pack fonts


def _font_bytes() -> bytes:
    font = ImageFont.load_default(size=20)
    data = getattr(font, "font_bytes", b"")
    if not data:
        pytest.skip("this Pillow does not embed a scalable default font")
    return bytes(data)


def _font_pack(box: Path) -> PackBundle:
    bundle = write_pack(box / "foot" / "packs" / "evil")
    pack = bundle.pack.model_copy(
        update={"brand": bundle.pack.brand.model_copy(update={"fonts": {"card": "fonts/card.ttf"}})}
    )
    (bundle.root / "fonts").mkdir()
    return PackBundle(root=bundle.root, pack=pack)


def _card(box: Path, pack: PackBundle, config: Config, name: str) -> Path:
    timeline = Timeline(fps="30/1", width=180, height=320, background="#101418")
    seg = CardSegment(id="c", kind="card", duration=1.0, text="Hello there")
    return render_card(seg, timeline=timeline, pack=pack, config=config, out=box / "out" / name)


def test_a_pack_font_hard_linked_to_an_outside_file_is_refused(box: Path) -> None:
    data = _font_bytes()
    pack = _font_pack(box)
    config = _config(box)
    (pack.root / "fonts" / "card.ttf").write_bytes(data)
    good = _card(box, pack, config, "good.png")
    with Image.open(good) as png:
        assert png.size == (180, 320)

    private = box / "outside" / "private_font.ttf"
    private.write_bytes(data)
    (pack.root / "fonts" / "card.ttf").unlink()
    os.link(private, pack.root / "fonts" / "card.ttf")
    with pytest.raises(CutsceneError) as caught:
        _card(box, pack, config, "linked.png")
    assert caught.value.code == "link_in_the_way"
    assert not (box / "out" / "linked.png").exists()


def test_a_pack_font_that_is_a_symlink_out_of_the_roots_is_refused(box: Path) -> None:
    pack = _font_pack(box)
    private = box / "outside" / "private_font.ttf"
    private.write_bytes(_font_bytes())
    (pack.root / "fonts" / "card.ttf").symlink_to(private)
    with pytest.raises(CutsceneError) as caught:
        _card(box, pack, _config(box), "linked.png")
    assert caught.value.status == "refused"


# ---------------------------------------------------------------- transcribe


@pytest.mark.parametrize(
    "model",
    [
        "{outside}/private_dir",
        "~/private_dir",
        "a/b/private_dir",
        "../outside/private_dir",
        "ggml-small.bin",
        "small\\private",
        "large v3",
    ],
)
def test_transcribe_refuses_a_model_that_is_a_path(box: Path, model: str) -> None:
    """The tool's model is a name; a path to a folder or file is refused before anything is opened."""
    from cutscene.tools.registry import ToolContext, call_tool

    private = box / "outside" / "private_dir"
    private.mkdir()
    (private / "config.json").write_text('{"SECRET_TOKEN_NAME_abc123": "hunter2"}', "utf-8")
    (box / "foot" / "a.wav").write_bytes(b"RIFF")
    env = call_tool(
        "transcribe",
        {"paths": ["foot/a.wav"], "model": model.format(outside=box / "outside")},
        ToolContext.create(_config(box), surface="test"),
    )
    assert env.status == "error", env
    assert env.error is not None and env.error.code == "invalid_input"
    assert "SECRET" not in env.model_dump_json()
    assert str(box) not in env.error.message


def test_model_names_and_repository_ids_pass() -> None:
    from cutscene.core.asr.common import check_model_name, is_local_model

    for name in ("large-v3-turbo", "small.en", "mlx-community/whisper-large-v3-turbo"):
        assert check_model_name(name) == name
        assert not is_local_model(name)
    assert is_local_model("/opt/models/large")


def test_a_relative_model_name_is_never_a_local_folder(
    box: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name that happens to match a folder in the working directory is looked up as a name."""
    from cutscene.core.asr import faster_whisper, mlx_whisper, whisper_cpp

    (box / "org" / "name").mkdir(parents=True)
    (box / "org" / "name" / "config.json").write_text("{}", "utf-8")
    monkeypatch.chdir(box)
    monkeypatch.setattr(mlx_whisper, "hf_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(faster_whisper, "hf_snapshot", lambda *a, **k: None)
    assert mlx_whisper._local_folder("org/name") is None
    assert faster_whisper._local_folder("org/name") is None
    with pytest.raises(CutsceneError):
        whisper_cpp.model_file("org/name")
    with pytest.raises(CutsceneError):
        whisper_cpp.model_file("x.bin")


@pytest.mark.parametrize(
    "pattern",
    ["{outside}/secret_*.mp4", "outside/secret_*.mp4", "foot/lnk/**", "foot/lnk/secret_*"],
)
def test_a_transcribe_glob_never_lists_a_folder_outside_the_roots(box: Path, pattern: str) -> None:
    """The answer is the same whether names exist outside or not, so it reveals nothing."""
    from cutscene.tools.registry import ToolContext, call_tool

    (box / "foot" / "lnk").symlink_to(box / "outside")
    ctx = ToolContext.create(_config(box), surface="test")

    def answer() -> tuple[str, str | None, str | None]:
        env = call_tool(
            "transcribe",
            {"paths": [pattern.format(outside=box / "outside")]},
            ctx,
        )
        assert env.status != "ok"
        assert env.error is not None
        return env.status, env.error.code, env.error.message

    without = answer()
    (box / "outside" / "secret_plan.mp4").write_bytes(b"\0" * 64)
    with_file = answer()
    assert without == with_file


# ---------------------------------------------------------------- private folders


def test_a_private_folder_is_outside_the_write_roots_and_removed_without_following_links(
    box: Path,
) -> None:
    from cutscene import safefs

    config = _config(box)
    keep = box / "outside" / "keep"
    keep.mkdir()
    (keep / "victim.txt").write_text("unchanged\n", "utf-8")
    with safefs.PrivateDir("test", avoid=config.write_roots()) as private:
        assert not any(safefs.inside(private.path, root) for root in config.write_roots())
        assert (private.path.stat().st_mode & 0o777) == 0o700
        (private.path / "link").symlink_to(keep)
        (private.path / "sub").mkdir()
        (private.path / "sub" / "link2").symlink_to(keep / "victim.txt")
    assert not private.path.exists()
    assert (keep / "victim.txt").read_text("utf-8") == "unchanged\n"


def test_a_private_folder_swapped_for_a_link_is_left_alone(box: Path) -> None:
    from cutscene import safefs

    keep = box / "outside" / "keep"
    keep.mkdir()
    (keep / "victim.txt").write_text("unchanged\n", "utf-8")
    private = safefs.PrivateDir("test")
    os.rmdir(private.path)
    private.path.symlink_to(keep)
    assert not private.same_folder()
    private.remove()
    assert (keep / "victim.txt").read_text("utf-8") == "unchanged\n"
    private.path.unlink()


def test_a_private_folder_is_refused_when_the_temporary_folder_is_inside_a_root(
    box: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    from cutscene import safefs

    config = _config(box)
    monkeypatch.setattr(tempfile, "tempdir", str(box / "out"))
    with pytest.raises(CutsceneError) as caught:
        safefs.PrivateDir("test", avoid=config.write_roots())
    assert caught.value.code == "temp_inside_roots"


def test_chrome_keeps_its_profile_outside_every_write_root(
    box: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chrome opens its profile by name, so the profile lives where no tool can plant a link."""
    import subprocess

    from cutscene import safefs
    from cutscene.core.text import render_html
    from cutscene.doctor import find_chrome

    chrome = find_chrome()
    if chrome is None:
        pytest.skip("no Chrome or Chromium binary")
    config = _config(box)
    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy(args: object, *rest: object, **kwargs: object) -> object:
        if isinstance(args, list) and args and args[0] == chrome:
            launched.append([str(a) for a in args])
        return real_popen(args, *rest, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(subprocess, "Popen", spy)
    template = box / "foot" / "t.html"
    template.write_text("<p style='color:#fff'>{{text}}</p>", "utf-8")
    render_html(
        template, {"text": "hi"}, width=64, height=64, config=config, out=box / "out" / "t.png"
    )
    assert launched, "Chrome was not started"
    profile = Path(
        next(a for a in launched[0] if a.startswith("--user-data-dir=")).split("=", 1)[1]
    )
    assert not any(safefs.inside(profile, root) for root in config.write_roots())
    assert not profile.exists()
    assert not [p for p in (box / "out").rglob("*") if "chrome" in p.name]


# ---------------------------------------------------------------- LUT copies


def _cube(path: Path) -> None:
    path.write_text("LUT_3D_SIZE 2\n" + "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n")


def test_lut_copies_live_outside_the_write_roots(box: Path) -> None:
    from cutscene import safefs
    from cutscene.core import ffmpeg as ff

    config = _config(box)
    _cube(box / "foot" / "warm.cube")
    chain = [f"lut3d=file={box / 'foot' / 'warm.cube'}:interp=tetrahedral"]
    with ff.bound_luts(chain, config) as bound:
        assert bound.cwd is not None
        folder = Path(safefs.fd_path(bound.cwd) or "")
        assert folder.name.startswith("cutscene-looks-")
        assert not any(safefs.inside(folder, root) for root in config.write_roots())
        assert bound.filters == ["lut3d=file=lut00.cube:interp=tetrahedral"]
    assert not folder.exists()
    assert not (box / "out" / ".cache" / "looks").exists()


def test_a_lut_copy_swapped_while_ffmpeg_runs_is_refused(box: Path) -> None:
    from cutscene import safefs
    from cutscene.core import ffmpeg as ff

    config = _config(box)
    _cube(box / "foot" / "warm.cube")
    _cube(box / "outside" / "private.cube")
    chain = [f"lut3d=file={box / 'foot' / 'warm.cube'}:interp=tetrahedral"]
    with pytest.raises(CutsceneError) as caught:
        with ff.bound_luts(chain, config) as bound:
            assert bound.cwd is not None
            folder = Path(safefs.fd_path(bound.cwd) or "")
            os.chmod(folder, 0o700)
            os.unlink(folder / "lut00.cube")
            os.symlink(box / "outside" / "private.cube", folder / "lut00.cube")
    assert caught.value.code == "link_in_the_way"
    assert not folder.exists()
    assert (box / "outside" / "private.cube").exists()


# ---------------------------------------------------------------- budgets


def _ctx(box: Path) -> object:
    from cutscene.tools.registry import ToolContext

    return ToolContext.create(_config(box), surface="test")


def _cards(ids: list[str], text: str = "x") -> dict[str, object]:
    return {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {},
        "video": [{"id": i, "kind": "card", "duration": 1.0, "text": text} for i in ids],
    }


@pytest.mark.parametrize(
    "ids",
    [
        ["9" + "bad-id-" * 20 + str(k) for k in range(3000)],
        ["字" * 60 + str(k) for k in range(3000)],
        [chr(0x13000 + k % 1000) * 30 for k in range(3000)],
        [chr(0x1F300 + k % 500) * 30 for k in range(3000)],
    ],
    ids=["ascii", "cjk", "hieroglyph", "emoji"],
)
def test_validate_pattern_issues_fit_ninety_tokens_each(box: Path, ids: list[str]) -> None:
    import json

    from cutscene.tokens import count_tokens, json_tokens
    from cutscene.tools.registry import call_tool

    env = call_tool("validate_edl", {"edl": _cards(ids)}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    issues = (env.result or {})["issues"]
    assert len(issues) == 50
    for issue in issues:
        text = json.dumps(issue, separators=(",", ":"), ensure_ascii=False)
        assert count_tokens(text) <= 90, issue
    assert "^[A-Za-z][A-Za-z0-9_]{0,63}$" in issues[0]["fix"]
    assert json_tokens(env.to_compact_dict()) <= 60 + 90 * len(issues)


@pytest.mark.parametrize("first", [0x13000, 0x1F300, 0xA000])
def test_validate_unknown_keys_outside_the_dense_blocks_fit(box: Path, first: int) -> None:
    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import call_tool

    edl = _cards(["a"])
    for k in range(3000):
        edl["".join(chr(first + (k * 7 + j) % 900) for j in range(20))] = 1
    env = call_tool("validate_edl", {"edl": edl}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    n = len((env.result or {}).get("issues", []))
    assert json_tokens(env.to_compact_dict()) <= 60 + 90 * n


def test_an_invalid_edl_error_envelope_fits_the_profiles_formula(box: Path) -> None:
    """3,000 bad source ids: each listed issue is cut, and the envelope fits max(500, 60 + 90 n)."""
    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import call_tool

    edl = _cards(["a"])
    edl["sources"] = {
        "字" * 40 + str(k): {"path": "foot/a.mp4", "bogus": "x" * 200} for k in range(600)
    }
    for tool, extra in (
        ("render", {"out_dir": "out/r"}),
        ("export", {"out_dir": "out/e", "target": "srt"}),
        ("estimate_cost", {"model": "m"}),
    ):
        env = call_tool(tool, {"edl": edl, **extra}, _ctx(box))  # type: ignore[arg-type]
        assert env.status == "error", (tool, env.status)
        listed = len((env.error.details if env.error else {}).get("issues", []))
        assert json_tokens(env.to_compact_dict()) <= max(500, 60 + 90 * listed), tool


def test_validate_names_a_hard_linked_source_as_hard_linked(box: Path) -> None:
    from cutscene.tools.registry import call_tool

    (box / "foot" / "a.mp4").write_bytes(b"\0" * 64)
    os.link(box / "foot" / "a.mp4", box / "outside" / "a.mp4")
    edl = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"a": {"path": "foot/a.mp4"}},
        "video": [{"id": "v", "kind": "clip", "source": "a", "in": 0, "out": 1}],
    }
    env = call_tool("validate_edl", {"edl": edl}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    issue = next(i for i in (env.result or {})["issues"] if i["rule"] == "asset_inside_roots")
    assert "hard link" in issue["message"]
    assert "outside the allowed roots" not in issue["message"]


# ---------------------------------------------------------------- looks


@pytest.mark.parametrize(
    "value",
    ["1+sin(time(0)*10)", "ld(0)", "n/60", "random(1)", "T*2", "gauss(t)", "x"],
)
def test_a_look_expression_off_the_allowlist_is_refused_everywhere(box: Path, value: str) -> None:
    """validate_edl, look_filters and render all refuse a name that grades frames differently."""
    from cutscene.core.edl import Look
    from cutscene.core.looks import check_look, look_filters
    from cutscene.core.render.video import frame_varying
    from cutscene.tools.registry import call_tool

    look = Look.model_validate(
        {"intent": "test", "filters": [{"name": "hue", "args": {"s": value}}]}
    )
    assert check_look(look), value
    assert frame_varying(look) is not None, value
    with pytest.raises(CutsceneError) as caught:
        look_filters(look, config=_config(box), pack=None)
    assert caught.value.code == "look_not_allowed"
    edl = _cards(["a"])
    edl["looks"] = {"g": {"intent": "test", "filters": [{"name": "hue", "args": {"s": value}}]}}
    env = call_tool("validate_edl", {"edl": edl}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok" and env.result is not None
    assert env.result["ok"] is False, env.result
    assert any(i["path"].startswith("/looks/g") for i in env.result["issues"])


@pytest.mark.parametrize(
    ("name", "option", "value"),
    [("vignette", "angle", "PI/5"), ("vignette", "x0", "w/2"), ("hue", "h", "90*sin(PI/4)"),
     ("eq", "contrast", "1.1"), ("eq", "gamma", "1e-1*12")],
)  # fmt: skip
def test_constant_look_expressions_still_pass(name: str, option: str, value: str) -> None:
    from cutscene.core.edl import Look
    from cutscene.core.looks import check_look
    from cutscene.core.render.video import frame_varying

    look = Look.model_validate(
        {"intent": "test", "filters": [{"name": name, "args": {option: value}}]}
    )
    assert check_look(look) == []
    assert frame_varying(look) is None

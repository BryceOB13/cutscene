"""Tests for the validator (M4) and the ``validate_edl`` tool.

The validator calls modules other builders own: probe (M1), beats (M3),
render's ``RENDERED_FEATURES`` (M5), the look and text helpers (M6) and the
pack loader (M10). The ``fakes`` fixture puts small stand-ins for each in
``sys.modules`` for the duration of a test, so these tests pin the
validator's own behavior on the generated set. The ``real`` tests run the
same fixtures through the modules that are installed and are skipped while
any of them is missing.

Each file under ``tests/fixtures/invalid/`` is one change to an example edit
(RFC 6902 operations) and the errors it must produce, by pointer and rule.
Optional keys: ``spec`` (an inline spec), ``missing`` (modules to treat as
not installed), ``not_rendered`` (features the renderer is said to lack) and
``expect_warnings``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import types
import wave
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config
from cutscene.core.edl import FEATURES, Edl, Look, layout
from cutscene.core.validate import RULES, validate
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.audio import BeatGrid
from cutscene.schemas.media import AudioInfo, MediaInfo, VideoInfo
from cutscene.schemas.pack import (
    AssetEntry,
    Pack,
    PackBundle,
    PackCaptions,
    PackPlate,
    resolve_asset,
)
from cutscene.schemas.task import Spec
from cutscene.schemas.tools import ISSUE_LIMIT
from cutscene.schemas.validation import ValidationReport
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "edl"
FIXTURE_DIR = REPO / "tests" / "fixtures" / "invalid"
FIXTURES = sorted(FIXTURE_DIR.glob("*.json"))
EXAMPLE_NAMES = ("talking_head", "talking_head_pack", "lineup", "ramp")
CROP_RULES = ("crop_inside_source", "crop_aspect", "crop_even_for_420")


# ---------------------------------------------------------------- helpers


def _example(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return data


def _fixture(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _tokens(pointer_text: str) -> list[str]:
    if pointer_text == "":
        return []
    return [p.replace("~1", "/").replace("~0", "~") for p in pointer_text[1:].split("/")]


def apply_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:
    """Apply RFC 6902 ``add``, ``replace`` and ``remove`` operations to a copy of ``doc``."""
    out = copy.deepcopy(doc)
    for op in ops:
        parts = _tokens(op["path"])
        parent = out
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        last = parts[-1]
        kind = op["op"]
        if isinstance(parent, list):
            if kind == "add":
                if last == "-":
                    parent.append(copy.deepcopy(op["value"]))
                else:
                    parent.insert(int(last), copy.deepcopy(op["value"]))
            elif kind == "replace":
                parent[int(last)] = copy.deepcopy(op["value"])
            else:
                del parent[int(last)]
        else:
            if kind in ("add", "replace"):
                parent[last] = copy.deepcopy(op["value"])
            else:
                del parent[last]
    return out


def _pairs(items: list[Any]) -> list[tuple[str, str]]:
    return sorted(
        (i["path"], i["rule"]) if isinstance(i, dict) else (i.path, i.rule) for i in items
    )


# ---------------------------------------------------------------- the fake pack


def _wav(path: Path, seconds: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(b"\x00\x00" * int(48000 * seconds))


@pytest.fixture(scope="session")
def fake_pack(tmp_path_factory: pytest.TempPathFactory) -> PackBundle:
    """A pack named example-studio holding every file talking_head_pack.json names, plus one unlisted file."""
    from PIL import Image

    root = tmp_path_factory.mktemp("pack") / "example-studio"
    (root / "logos").mkdir(parents=True)
    Image.new("RGBA", (60, 24), (240, 190, 70, 255)).save(root / "logos" / "bug.png")
    (root / "looks").mkdir()
    (root / "looks" / "warm.cube").write_text(
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n", encoding="utf-8"
    )
    (root / "templates").mkdir()
    (root / "templates" / "card.html").write_text(
        "<html><body><h1>{{text}}</h1><p>{{sub}}</p></body></html>\n", encoding="utf-8"
    )
    (root / "captions").mkdir()
    (root / "captions" / "plate.json").write_text(
        json.dumps({"plate": {"color": "ground", "opacity": 0.6}}), encoding="utf-8"
    )
    for name in ("room_tone", "whoosh", "pop", "unlisted"):
        _wav(root / "sfx" / f"{name}.wav")
    listed = {
        "logos/bug.png": "logo",
        "looks/warm.cube": "look",
        "templates/card.html": "template",
        "captions/plate.json": "caption_style",
        "sfx/room_tone.wav": "sfx",
        "sfx/whoosh.wav": "sfx",
        "sfx/pop.wav": "sfx",
    }
    assets = [
        AssetEntry.model_validate(
            {
                "path": rel,
                "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest(),
                "role": role,
                "license": "MIT",
                "source": "Made by the test.",
            }
        )
        for rel, role in listed.items()
    ]
    pack = Pack.model_validate(
        {
            "schema": "pack/1",
            "name": "example-studio",
            "version": "test",
            "brand": {
                "colors": {"accent": "#F2C14E", "ink": "#FFFFFF", "ground": "#000000"},
                "safe_area": {"top": 220, "bottom": 1500},
            },
            "captions": {"size_px": 46, "center_y": 1350, "max_chars_per_line": 30},
            "copy": {"banned_words": ["synergy"]},
        }
    )
    return PackBundle(root=root.resolve(), pack=pack, assets=assets)


# ---------------------------------------------------------------- the fake modules

FAKE_LOOK_OPTIONS: dict[str, frozenset[str]] = {
    "eq": frozenset({"contrast", "brightness", "saturation", "gamma", "gamma_weight"}),
    "curves": frozenset({"preset", "master", "red", "green", "blue", "all", "interp"}),
    "colorbalance": frozenset({"rs", "gs", "bs", "rm", "gm", "bm", "rh", "gh", "bh", "pl"}),
    "colortemperature": frozenset({"temperature", "mix", "pl"}),
    "hue": frozenset({"h", "s", "b"}),
    "vibrance": frozenset({"intensity", "rbal", "gbal", "bbal", "alternate"}),
    "unsharp": frozenset({"lx", "ly", "la", "cx", "cy", "ca"}),
    "vignette": frozenset({"angle", "x0", "y0", "mode", "aspect"}),
    "noise": frozenset({"alls", "allf", "all_seed"}),
    "gblur": frozenset({"sigma", "steps", "planes"}),
}


def fake_check_look(look: Look) -> list[tuple[str, str]]:
    out = []
    for i, flt in enumerate(look.filters):
        for option in flt.args:
            if option not in FAKE_LOOK_OPTIONS[flt.name]:
                out.append((f"/filters/{i}/args/{option}", f"{flt.name} has no option {option}"))
    return out


def fake_wrap_lines(text: str, max_chars: int, max_lines: int) -> list[str]:
    del max_lines
    out: list[str] = []
    for paragraph in text.replace("\\n", "\n").split("\n"):
        line = ""
        for word in paragraph.split():
            if line and len(line) + 1 + len(word) > max_chars:
                out.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            out.append(line)
    return out


def fake_resolve_style(ref: str | None, pack: PackBundle | None) -> PackCaptions:
    if ref is None:
        return pack.pack.captions if pack is not None else PackCaptions()
    if ref == "plain":
        return PackCaptions()
    if ref == "plate":
        return PackCaptions(plate=PackPlate())
    if not ref.startswith("pack:") or pack is None:
        raise InvalidInput(f"text style {ref!r} is not plain, plate or pack:captions/<name>")
    rel = ref[len("pack:") :]
    rel = rel if rel.endswith(".json") else rel + ".json"
    data = pack.pack.captions.model_dump(mode="json")
    data.update(json.loads(pack.resolve(rel).read_text(encoding="utf-8")))
    return PackCaptions.model_validate(data)


def _media_info(entry: Any, *, hashed: bool) -> MediaInfo:
    kind = entry.kind
    video = None
    if kind in ("video", "image"):
        video = VideoInfo(
            codec="h264" if kind == "video" else "mjpeg",
            stored_width=entry.stored_width,
            stored_height=entry.stored_height,
            width=entry.width,
            height=entry.height,
            rotation=entry.rotation % 360,
            fps=entry.fps,
            frames=entry.frames,
        )
    audio = None
    if kind == "audio" or (kind == "video" and entry.audio not in (None, "none")):
        audio = AudioInfo(codec="aac", sample_rate=48000, channels=2, duration_s=entry.duration_s)
    return MediaInfo(
        path=entry.path,
        kind=kind,
        sha256=entry.sha256 if hashed else None,
        size_bytes=entry.size_bytes,
        container="mov,mp4,m4a,3gp,3g2,mj2",
        duration_s=entry.duration_s if kind != "image" else None,
        video=video,
        audio=audio,
    )


@pytest.fixture
def fakes(
    monkeypatch: pytest.MonkeyPatch, synth_set: Any, fake_pack: PackBundle
) -> Iterator[dict[str, types.ModuleType]]:
    """Stand-ins for the modules the validator calls, installed in ``sys.modules`` for one test."""
    by_path = {Path(synth_set.root / f.path).resolve(): f for f in synth_set.files}

    def media_for_edl(
        edl: Edl, config: Config, pack: PackBundle | None = None, *, hash: bool = False
    ) -> dict[str, MediaInfo]:
        out = {}
        for sid, source in edl.sources.items():
            real = resolve_asset(source.path, config, pack)
            entry = by_path.get(real)
            if entry is None:
                raise InvalidInput(f"{source.path} is not in the generated set", code="not_media")
            out[sid] = _media_info(entry, hashed=hash)
        return out

    def beat_grid(track: Path, *, config: Config, **_: Any) -> BeatGrid:
        del config
        fixture = Path(track).parent.parent / "fixtures" / "music.beats.json"
        return BeatGrid.model_validate_json(fixture.read_text(encoding="utf-8"))

    def pack_for(doc: Edl, config: Config) -> PackBundle | None:
        del config
        if doc.pack is None:
            return None
        if doc.pack == "example-studio":
            return fake_pack
        raise NotFound(f"there is no pack named {doc.pack!r}", fix="use one of: example-studio")

    modules: dict[str, dict[str, Any]] = {
        "cutscene.core.probe": {"media_for_edl": media_for_edl},
        "cutscene.core.beats": {"beat_grid": beat_grid},
        "cutscene.core.looks": {
            "check_look": fake_check_look,
            "LOOK_OPTIONS": FAKE_LOOK_OPTIONS,
        },
        "cutscene.core.text": {
            "wrap_lines": fake_wrap_lines,
            "resolve_style": fake_resolve_style,
        },
        "cutscene.core.render": {"RENDERED_FEATURES": frozenset(FEATURES)},
        "cutscene.packs.load": {"pack_for": pack_for},
    }
    made = {}
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        made[name] = module
    yield made


_CORE_MODULES = {
    "cutscene.core.probe": "media_for_edl",
    "cutscene.core.looks": "check_look",
    "cutscene.core.text": "wrap_lines",
}


def _needed_modules(fx: Mapping[str, Any] | None = None) -> dict[str, str]:
    """The installed modules a fixture runs through: probe, looks and text always; beats and the pack loader when it needs them."""
    wanted = dict(_CORE_MODULES)
    if fx is None:
        wanted["cutscene.core.beats"] = "beat_grid"
        return wanted
    doc = apply_patch(_example(fx["base"]), fx["change"])
    if "beat:" in json.dumps(doc) or "cuts_on_beat_min" in fx.get("spec", {}):
        wanted["cutscene.core.beats"] = "beat_grid"
    if doc.get("pack") not in (None, "example-studio"):
        wanted["cutscene.packs.load"] = "pack_for"
    return wanted


def _real_modules_ready(fx: Mapping[str, Any] | None = None) -> str | None:
    """None when every module a fixture (or the examples) runs through is installed, else what is missing."""
    import importlib

    for module, attr in _needed_modules(fx).items():
        try:
            if not hasattr(importlib.import_module(module), attr):
                return f"{module} has no {attr}"
        except Exception as exc:  # noqa: BLE001 - any failure means not ready
            return f"{module}: {type(exc).__name__}"
    return None


def run_fixture(
    fx: Mapping[str, Any],
    config: Config,
    pack: PackBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> ValidationReport:
    doc = apply_patch(_example(fx["base"]), fx["change"])
    for module in fx.get("missing", []):
        monkeypatch.setitem(sys.modules, module, None)
    spec = Spec.model_validate(fx["spec"]) if "spec" in fx else None
    rendered = set(FEATURES) - set(fx.get("not_rendered", []))
    return validate(
        doc,
        config=config,
        spec=spec,
        pack=pack if doc.get("pack") == "example-studio" else None,
        rendered_features=rendered,
    )


def _check_fixture(fx: Mapping[str, Any], report: ValidationReport) -> None:
    errors = [(i.path, i.rule, i.message) for i in report.errors]
    warnings = [(i.path, i.rule, i.message) for i in report.warnings]
    assert _pairs(report.errors) == _pairs(fx["expect"]), errors
    assert _pairs(report.warnings) == _pairs(fx.get("expect_warnings", [])), warnings
    for issue in [*report.errors, *report.warnings]:
        assert issue.message and issue.fix, issue
        assert chr(0x2014) not in issue.message + issue.fix


# ---------------------------------------------------------------- the examples


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_examples_validate_with_no_errors(
    name: str, fakes: Any, tool_config: Config, fake_pack: PackBundle
) -> None:
    data = _example(name)
    report = validate(data, config=tool_config, pack=fake_pack if data.get("pack") else None)
    assert report.ok, [(i.path, i.rule, i.message) for i in report.errors]
    assert report.errors == [] and report.warnings == []
    assert report.stages == ["schema", "rules"]
    lay = layout(Edl.model_validate(data))
    assert report.frames == lay.total_frames
    assert report.duration_s == pytest.approx(lay.duration_s)


def test_examples_through_the_installed_modules(tool_config: Config, fake_pack: PackBundle) -> None:
    missing = _real_modules_ready()
    if missing is not None:
        pytest.skip(f"not every module the validator calls is installed yet: {missing}")
    for name in EXAMPLE_NAMES:
        data = _example(name)
        report = validate(
            data,
            config=tool_config,
            pack=fake_pack if data.get("pack") else None,
            rendered_features=set(FEATURES),
        )
        assert report.ok, (name, [(i.path, i.rule, i.message) for i in report.errors])


# ---------------------------------------------------------------- the fixtures


def test_there_are_at_least_24_fixtures() -> None:
    assert len(FIXTURES) >= 24


def test_every_rule_has_a_fixture() -> None:
    covered: set[str] = set()
    for path in FIXTURES:
        fx = _fixture(path)
        covered.update(item["rule"] for item in fx["expect"])
        covered.update(item["rule"] for item in fx.get("expect_warnings", []))
    # The style rules need a pack with measured targets, which the fixtures'
    # fake pack does not hold; tests/test_reference_integration.py covers them.
    covered.update({"style.source_is_reference", "style.shot_length_median"})
    for rule in RULES:
        if rule.endswith(".*"):
            prefix = rule[:-1]
            assert any(c.startswith(prefix) for c in covered), rule
        else:
            assert rule in covered, rule


def test_fixtures_are_well_formed() -> None:
    for path in FIXTURES:
        fx = _fixture(path)
        assert set(fx) <= {
            "base",
            "note",
            "change",
            "expect",
            "expect_warnings",
            "spec",
            "missing",
            "not_rendered",
        }, path.name
        assert fx["base"] in EXAMPLE_NAMES, path.name
        assert all(op["op"] in ("add", "replace", "remove") for op in fx["change"]), path.name
        for item in [*fx["expect"], *fx.get("expect_warnings", [])]:
            assert item["rule"] in RULES or item["rule"].startswith("schema."), path.name
            want = RULES.get(item["rule"])
            if want is not None and item in fx["expect"]:
                assert want.severity == "error", path.name


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_fixture_gives_exactly_its_errors(
    path: Path,
    fakes: Any,
    tool_config: Config,
    fake_pack: PackBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(path)
    _check_fixture(fx, run_fixture(fx, tool_config, fake_pack, monkeypatch))


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_fixture_through_the_installed_modules(
    path: Path,
    tool_config: Config,
    fake_pack: PackBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(path)
    missing = _real_modules_ready(fx)
    if missing is not None:
        pytest.skip(f"not every module the validator calls is installed yet: {missing}")
    report = run_fixture(fx, tool_config, fake_pack, monkeypatch)
    assert _pairs(report.errors) == _pairs(fx["expect"]), [
        (i.path, i.rule, i.message) for i in report.errors
    ]


_CROP_IN_FIX = re.compile(r"set crop to (\[[0-9, ]+\])")


def test_every_crop_fix_passes_when_applied(
    fakes: Any, tool_config: Config, fake_pack: PackBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    applied = 0
    for path in FIXTURES:
        fx = _fixture(path)
        if not any(item["rule"] in CROP_RULES for item in fx["expect"]):
            continue
        report = run_fixture(fx, tool_config, fake_pack, monkeypatch)
        doc = apply_patch(_example(fx["base"]), fx["change"])
        for issue in report.errors:
            if issue.rule not in CROP_RULES:
                continue
            match = _CROP_IN_FIX.search(issue.fix)
            assert match is not None, issue.fix
            fixed = apply_patch(
                doc, [{"op": "replace", "path": issue.path, "value": json.loads(match.group(1))}]
            )
            again = validate(
                fixed,
                config=tool_config,
                pack=fake_pack if fixed.get("pack") else None,
                rendered_features=set(FEATURES),
            )
            left = [(i.path, i.rule) for i in again.errors if i.path == issue.path]
            assert left == [], (path.name, issue.fix, left)
            applied += 1
    assert applied >= 5


def test_cut_on_beat_fix_passes_when_applied(
    fakes: Any, tool_config: Config, fake_pack: PackBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _fixture(FIXTURE_DIR / "spec_cut_off_beat.json")
    report = run_fixture(fx, tool_config, fake_pack, monkeypatch)
    doc = apply_patch(_example(fx["base"]), fx["change"])
    ops = []
    for issue in report.errors:
        match = re.search(r"set (duration|out) to ([0-9.]+)", issue.fix)
        assert match is not None, issue.fix
        ops.append({"op": "replace", "path": issue.path, "value": float(match.group(2))})
    fixed = apply_patch(doc, ops)
    again = validate(
        fixed,
        config=tool_config,
        spec=Spec.model_validate(fx["spec"]),
        rendered_features=set(FEATURES),
    )
    assert again.ok, [(i.path, i.rule, i.message) for i in again.errors]
    assert again.stages == ["schema", "rules", "spec"]


# ---------------------------------------------------------------- stages and inputs


def test_schema_errors_stop_before_the_rules(fakes: Any, tool_config: Config) -> None:
    doc = apply_patch(
        _example("talking_head"),
        [
            {"op": "replace", "path": "/video/0/in", "value": "zero"},
            {"op": "replace", "path": "/video/1/source", "value": "nope"},
            {"op": "add", "path": "/video/2/colour", "value": 1},
        ],
    )
    report = validate(doc, config=tool_config)
    assert report.stages == ["schema"]
    assert report.frames is None and report.duration_s is None
    rules = {i.rule for i in report.errors}
    assert "source_exists" not in rules
    assert {i.path for i in report.errors} == {"/video/0/in", "/video/2/colour"}


def test_a_file_that_is_not_json(tool_config: Config) -> None:
    bad = tool_config.base_dir / "broken.json"
    bad.write_text('{"schema": "edl/1",', encoding="utf-8")
    try:
        report = validate("broken.json", config=tool_config)
    finally:
        bad.unlink()
    assert not report.ok
    assert [(i.path, i.rule) for i in report.errors] == [("", "schema.json")]
    assert "line 1" in report.errors[0].message


def test_path_inline_text_and_model_give_the_same_report(
    fakes: Any, tool_config: Config, tmp_path: Path
) -> None:
    data = apply_patch(
        _example("talking_head"), [{"op": "replace", "path": "/video/0/look", "value": "nope"}]
    )
    target = tool_config.base_dir / "edit_under_test.json"
    target.write_text(json.dumps(data), encoding="utf-8")
    try:
        by_path = validate("edit_under_test.json", config=tool_config)
    finally:
        target.unlink()
    by_text = validate(json.dumps(data), config=tool_config)
    by_model = validate(Edl.model_validate(data), config=tool_config)
    by_dict = validate(data, config=tool_config)
    assert by_path == by_text == by_model == by_dict
    assert _pairs(by_dict.errors) == [("/video/0/look", "look_exists")]


def test_spec_stage_waits_for_clean_rules(fakes: Any, tool_config: Config) -> None:
    doc = apply_patch(
        _example("talking_head"), [{"op": "replace", "path": "/video/0/look", "value": "nope"}]
    )
    report = validate(doc, config=tool_config, spec=Spec(duration_min_s=10))
    assert report.stages == ["schema", "rules"]
    assert _pairs(report.errors) == [("/video/0/look", "look_exists")]


def test_all_errors_come_back_in_one_pass(fakes: Any, tool_config: Config) -> None:
    doc = apply_patch(
        _example("talking_head"),
        [
            {"op": "replace", "path": "/video/0/look", "value": "nope"},
            {"op": "replace", "path": "/video/2/crop", "value": [0, 100, 180, 320]},
            {"op": "replace", "path": "/overlays/1/to", "value": "segment:v9"},
            {"op": "replace", "path": "/captions/cues/1/from", "value": 0.9},
            {"op": "replace", "path": "/transitions/0/into", "value": "v9"},
        ],
    )
    report = validate(doc, config=tool_config)
    assert _pairs(report.errors) == sorted(
        [
            ("/video/0/look", "look_exists"),
            ("/video/2/crop", "crop_inside_source"),
            ("/overlays/1/to", "anchor_resolves"),
            ("/captions/cues/1/from", "caption_order"),
            ("/transitions/0/into", "transition_target"),
        ]
    )
    paths = [i.path for i in report.errors]
    assert paths == [
        "/video/0/look",
        "/video/2/crop",
        "/transitions/0/into",
        "/overlays/1/to",
        "/captions/cues/1/from",
    ]


def test_given_media_is_used_without_probe(
    fakes: Any, tool_config: Config, synth_set: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.core.probe", None)
    media = {
        "talk": _media_info(synth_set.file("talk"), hashed=False),
        "wide": _media_info(synth_set.file("wide"), hashed=False),
    }
    doc = apply_patch(
        _example("talking_head"),
        [{"op": "replace", "path": "/video/3/out", "value": 7.5}],
    )
    report = validate(doc, config=tool_config, media=media)
    assert _pairs(report.errors) == [("/video/3/out", "span_inside_source")]
    assert report.warnings == []
    without = validate(doc, config=tool_config)
    assert without.ok
    assert [(i.path, i.rule) for i in without.warnings] == [("", "rule_skipped")]
    assert "span_inside_source" in without.warnings[0].message


def test_rules_table_is_complete() -> None:
    for rule, info in RULES.items():
        assert info.severity in ("error", "warning"), rule
        assert info.stage in ("schema", "rules", "spec"), rule
        assert info.description.endswith("."), rule
    spec_rules = {r for r, info in RULES.items() if info.stage == "spec"}
    assert spec_rules == {
        "spec_fps",
        "spec_renditions",
        "spec_duration",
        "spec_cuts_on_beat",
        "spec_no_repeat_look",
        "spec_min_sources",
        "spec_ramp_share",
        "spec_end_card",
        "spec_loudness",
    }


# ---------------------------------------------------------------- the tool


def test_tool_result_for_a_valid_edit_is_small(fakes: Any, tool_ctx: ToolContext) -> None:
    for name in ("talking_head", "lineup", "ramp"):
        envelope = call_tool("validate_edl", {"edl": _example(name)}, tool_ctx)
        assert envelope.status == "ok", envelope.error
        assert envelope.result is not None and envelope.result["ok"] is True
        assert envelope.exit_code() == 0
        assert json_tokens(envelope.to_compact_dict()) <= 60, envelope.to_compact_dict()


def test_tool_result_grows_at_most_90_tokens_per_issue(
    fakes: Any, tool_ctx: ToolContext, fake_pack: PackBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid = call_tool("validate_edl", {"edl": _example("talking_head")}, tool_ctx)
    base = json_tokens(valid.to_compact_dict())
    for path in FIXTURES:
        fx = _fixture(path)
        if fx["base"] == "talking_head_pack" or "missing" in fx or "not_rendered" in fx:
            continue
        doc = apply_patch(_example(fx["base"]), fx["change"])
        payload: dict[str, Any] = {"edl": doc}
        if "spec" in fx:
            payload["spec"] = fx["spec"]
        envelope = call_tool("validate_edl", payload, tool_ctx)
        assert envelope.status == "ok", (path.name, envelope.error)
        result = envelope.result or {}
        count = len(result.get("issues", []))
        assert count >= 1, path.name
        size = json_tokens(envelope.to_compact_dict())
        assert size - base <= 90 * count, (path.name, size, count, result.get("issues"))


def test_tool_statuses(fakes: Any, tool_ctx: ToolContext) -> None:
    bad = apply_patch(
        _example("talking_head"), [{"op": "replace", "path": "/video/0/look", "value": "nope"}]
    )
    found = call_tool("validate_edl", {"edl": bad}, tool_ctx)
    assert found.status == "ok"
    assert found.result is not None and found.result["ok"] is False
    assert found.result["errors"] == 1
    assert found.exit_code() == 1
    assert found.result["issues"][0]["rule"] == "look_exists"

    malformed = call_tool("validate_edl", {"edl": 5}, tool_ctx)
    assert malformed.status == "error"
    assert malformed.error is not None and malformed.error.code == "invalid_input"

    missing = call_tool("validate_edl", {"edl": "no_such_edit.json"}, tool_ctx)
    assert missing.status == "error"
    assert missing.error is not None and missing.error.code == "not_found"

    outside = call_tool("validate_edl", {"edl": "../../elsewhere/edit.json"}, tool_ctx)
    assert outside.status == "refused"
    assert outside.error is not None and outside.error.code == "path_outside_roots"
    assert outside.exit_code() == 3

    no_task = call_tool(
        "validate_edl", {"edl": _example("talking_head"), "spec": "no_such_task"}, tool_ctx
    )
    assert no_task.status == "error"
    assert no_task.error is not None and no_task.error.code == "not_found"

    with_spec = call_tool(
        "validate_edl",
        {"edl": _example("talking_head"), "spec": {"duration_min_s": 10}},
        tool_ctx,
    )
    assert with_spec.status == "ok"
    assert with_spec.result is not None
    assert [i["rule"] for i in with_spec.result["issues"]] == ["spec_duration"]


def test_tool_writes_the_full_report_when_issues_are_cut(fakes: Any, tool_ctx: ToolContext) -> None:
    doc = _example("talking_head")
    template = doc["video"][0]
    doc["video"] = [
        {**template, "id": f"s{k}", "look": f"missing_{k}"} for k in range(ISSUE_LIMIT + 10)
    ]
    doc["transitions"] = []
    doc["overlays"] = []
    doc["captions"] = None
    doc["renditions"] = doc["renditions"][:1]
    envelope = call_tool("validate_edl", {"edl": doc}, tool_ctx)
    assert envelope.status == "ok", envelope.error
    result = envelope.result or {}
    assert result["errors"] == ISSUE_LIMIT + 10
    assert len(result["issues"]) == ISSUE_LIMIT
    detail = tool_ctx.config.base_dir / result["detail"]
    if not detail.exists():
        detail = Path(result["detail"])
    full = ValidationReport.model_validate_json(detail.read_text(encoding="utf-8"))
    assert len(full.errors) == ISSUE_LIMIT + 10
    assert [i.path for i in full.errors][:3] == ["/video/0/look", "/video/1/look", "/video/2/look"]
    again = call_tool("validate_edl", {"edl": doc}, tool_ctx)
    assert again.result == envelope.result


def test_cli_exit_code_for_an_invalid_edit(run_cli: Any, tmp_path: Path) -> None:
    doc = apply_patch(
        _example("talking_head"), [{"op": "replace", "path": "/video/0/in", "value": "x"}]
    )
    (tmp_path / "edit.json").write_text(json.dumps(doc), encoding="utf-8")
    proc = run_cli(["validate", "edit.json"], cwd=tmp_path)
    assert proc.returncode == 1, proc.stderr
    envelope = json.loads(proc.stdout)
    assert envelope["status"] == "ok"
    assert envelope["result"]["ok"] is False
    assert envelope["result"]["issues"][0]["path"] == "/video/0/in"


# ---------------------------------------------------------------- review additions


def test_cut_on_beat_fix_stays_inside_a_short_source(
    fakes: Any, tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clip whose out point cannot move far enough gets an earlier in point, and the fix passes."""
    spec = Spec.model_validate({"format": "lineup", "cuts_on_beat_min": 1.0})
    doc = apply_patch(
        _example("lineup"),
        [
            {"op": "remove", "path": "/video/3/duration"},
            {"op": "replace", "path": "/video/3/in", "value": 2.7},
            {"op": "replace", "path": "/video/3/out", "value": 3.0},
        ],
    )
    report = validate(doc, config=tool_config, spec=spec, rendered_features=set(FEATURES))
    assert _pairs(report.errors) == [("/video/3/in", "spec_cuts_on_beat")], report.errors
    fix = report.errors[0].fix
    found = dict(re.findall(r"(in|out) to ([0-9.]+)", fix))
    assert set(found) == {"in", "out"}, fix
    assert float(found["out"]) <= 3.003
    fixed = apply_patch(
        doc,
        [
            {"op": "replace", "path": "/video/3/in", "value": float(found["in"])},
            {"op": "replace", "path": "/video/3/out", "value": float(found["out"])},
        ],
    )
    again = validate(fixed, config=tool_config, spec=spec, rendered_features=set(FEATURES))
    assert again.ok, [(i.path, i.rule, i.message) for i in again.errors]


def test_crop_fix_keeps_the_most_picture() -> None:
    """A full-frame crop at the wrong shape is fixed to the tallest crop of the right shape."""
    from cutscene.core.edl import Rect
    from cutscene.core.rules.base import aspect_ok, fit_crop

    x, y, w, h = fit_crop(Rect(0, 0, 320, 180), 320, 180, 9 / 16)
    assert (w, h) == (102, 180)
    assert 0 <= x and x + w <= 320 and y == 0
    assert aspect_ok(w, h, 9 / 16)
    x, y, w, h = fit_crop(Rect(220, 0, 102, 180), 321, 181, 9 / 16)
    assert (x, y, w, h) == (218, 0, 102, 180)


def test_inline_json_that_is_not_an_object(tool_config: Config) -> None:
    report = validate("[1, 2]", config=tool_config)
    assert not report.ok
    assert report.stages == ["schema"]
    assert [i.path for i in report.errors] == [""]
    assert report.errors[0].rule.startswith("schema.")

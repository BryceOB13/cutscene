"""M10: finding, loading and checking packs, the example pack's files, and the load_context tool."""

from __future__ import annotations

import io
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core.edl import load_edl
from cutscene.errors import InvalidInput, NotFound
from cutscene.packs import example
from cutscene.packs.brief import ContextFile
from cutscene.packs.load import check_pack, find_pack, load_pack, pack_for
from cutscene.schemas.pack import AssetManifest, StyleTargets
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

REPO = Path(__file__).resolve().parents[2]
PACKS = REPO / "packs"
EXAMPLE = PACKS / "example-studio"
EXAMPLES = REPO / "examples" / "edl"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, pack_dirs=[PACKS], env={}
    )


@pytest.fixture
def ctx(config: Config) -> ToolContext:
    return ToolContext.create(config, surface="test")


def _copy_pack(tmp_path: Path, name: str = "example-studio") -> tuple[Path, Config]:
    """A writable copy of the example pack in its own pack folder, and a config that finds it first."""
    root = tmp_path / "packs" / name
    shutil.copytree(EXAMPLE, root)
    if name != "example-studio":
        toml = (root / "pack.toml").read_text(encoding="utf-8")
        (root / "pack.toml").write_text(
            toml.replace('name = "example-studio"', f'name = "{name}"'), encoding="utf-8"
        )
    cfg = explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, pack_dirs=[tmp_path / "packs"], env={}
    )
    return root, cfg


# ---------------------------------------------------------------- the example pack


def test_example_studio_loads_and_checks_clean(config: Config) -> None:
    bundle = load_pack("example-studio", config)
    assert bundle.root == EXAMPLE.resolve()
    assert bundle.label == "example-studio@2026.11.23"
    assert bundle.pack.brand.colors == {"accent": "#F2C14E", "ink": "#FFFFFF", "ground": "#000000"}
    assert bundle.pack.brand.logo is not None and bundle.pack.brand.logo.w == 180
    assert bundle.pack.captions.max_chars_per_line == 30
    assert bundle.pack.edit.jump_cut_punch_in == (1.08, 1.12)
    assert bundle.style.targets, "style.json has targets"
    assert len(bundle.notes) == 1
    assert bundle.rules_md.startswith("# House rules")
    assert check_pack(bundle) == []


def test_example_pack_holds_every_file_the_examples_name(config: Config) -> None:
    bundle = load_pack("example-studio", config)
    for path in sorted(EXAMPLES.glob("*.json")):
        edl = load_edl(json.loads(path.read_text(encoding="utf-8")))
        refs = {ref for _, ref in edl.asset_paths() if ref.startswith("pack:")}
        refs |= {
            s
            for s in [edl.captions.style if edl.captions else None]
            + [getattr(o, "style", None) for o in edl.overlays]
            if s and s.startswith("pack:")
        }
        for ref in sorted(refs):
            if ref.startswith("pack:captions/") and not ref.endswith(".json"):
                ref += ".json"
            real = bundle.resolve(ref)
            rel = real.relative_to(bundle.root).as_posix()
            assert bundle.asset(rel) is not None, f"{ref} in {path.name} is not in assets.json"


def test_example_pack_files_are_small_and_licensed(config: Config) -> None:
    bundle = load_pack("example-studio", config)
    assert (EXAMPLE / "logos" / "bug.png").stat().st_size < 20_000
    assert (EXAMPLE / "sfx" / "tick.wav").stat().st_size < 20_000
    cube = (EXAMPLE / "looks" / "warm.cube").read_text(encoding="ascii").splitlines()
    assert "LUT_3D_SIZE 17" in cube
    assert sum(1 for line in cube if line[:1].isdigit()) == 17**3
    with wave.open(str(EXAMPLE / "sfx" / "tick.wav")) as tick:
        assert tick.getframerate() == 48000
        assert abs(tick.getnframes() / 48000 - 0.05) < 1e-6
    assert {a.license for a in bundle.assets} == {example.LICENSE}
    assert not list(EXAMPLE.rglob("*.ttf")) and not list(EXAMPLE.rglob("*.otf"))
    assert bundle.pack.brand.fonts == {}


def _samples(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(int)


def test_generated_files_match_the_committed_pack() -> None:
    """The drawn and generated files rebuild from code: sounds and the LUT exactly, pictures within 2 levels."""
    for rel, data in example.generated_files().items():
        committed = (EXAMPLE / rel).read_bytes()
        if rel.endswith(".wav"):
            a, b = _samples(data), _samples(committed)
            assert a.shape == b.shape and int(np.max(np.abs(a - b))) <= 1, rel
        elif rel.endswith(".png"):
            fresh = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA")).astype(int)
            kept = np.asarray(Image.open(EXAMPLE / rel).convert("RGBA")).astype(int)
            assert fresh.shape == kept.shape and int(np.max(np.abs(fresh - kept))) <= 2, rel
        else:
            assert data == committed, rel
    manifest = AssetManifest.from_json((EXAMPLE / "assets.json").read_text(encoding="utf-8"))
    assert manifest == example.build_assets_manifest(EXAMPLE)
    style = StyleTargets.from_json((EXAMPLE / "style.json").read_text(encoding="utf-8"))
    assert style == example.build_style()


# ---------------------------------------------------------------- finding and loading


def test_find_pack_by_name_and_by_path(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    assert find_pack("example-studio", cfg) == root.resolve()
    assert find_pack(str(root), cfg) == root.resolve()
    assert find_pack("packs/example-studio", cfg) == root.resolve()


def test_find_pack_unknown_names_the_folders_searched(config: Config) -> None:
    with pytest.raises(NotFound) as info:
        find_pack("no-such-pack", config)
    assert "packs" in info.value.message
    assert info.value.details["known"] == ["example-studio"]
    assert info.value.fix == "use one of: example-studio"


def test_find_pack_path_outside_the_roots_is_refused(tmp_path: Path, config: Config) -> None:
    from cutscene.errors import PathRefused

    outside = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    outside.mkdir()
    (outside / "pack.toml").write_text('schema = "pack/1"\n', encoding="utf-8")
    with pytest.raises(PathRefused):
        find_pack(str(outside), config)


def test_invalid_pack_reports_every_problem_with_file_pointers(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    toml = (root / "pack.toml").read_text(encoding="utf-8")
    (root / "pack.toml").write_text(
        toml.replace("size_px = 46", "size_px = -3").replace(
            'name = "example-studio"', 'name = "other"'
        ),
        encoding="utf-8",
    )
    (root / "notes" / "2026-11-21_bad.json").write_text(
        json.dumps(
            {"schema": "notes/1", "notes": [{"id": "n1", "fix": "trim_start", "text": "x"}]}
        ),
        encoding="utf-8",
    )
    (root / "style.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidInput) as info:
        load_pack("example-studio", cfg)
    assert info.value.code == "pack_invalid"
    paths = [i["path"] for i in info.value.details["issues"]]
    assert "/pack.toml/captions/size_px" in paths
    assert "/style.json" in paths
    assert any(p.startswith("/notes/2026-11-21_bad.json") for p in paths)


def test_pack_name_must_match_its_folder(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    toml = (root / "pack.toml").read_text(encoding="utf-8")
    (root / "pack.toml").write_text(
        toml.replace('name = "example-studio"', 'name = "other"'), encoding="utf-8"
    )
    with pytest.raises(InvalidInput) as info:
        load_pack("example-studio", cfg)
    rules = [i["rule"] for i in info.value.details["issues"]]
    assert rules == ["pack_name_folder"]


def test_a_pack_toml_alone_is_a_pack(tmp_path: Path) -> None:
    root = tmp_path / "packs" / "bare"
    root.mkdir(parents=True)
    (root / "pack.toml").write_text(
        'schema = "pack/1"\nname = "bare"\nversion = "1"\n', encoding="utf-8"
    )
    cfg = explicit_config([tmp_path], tmp_path / "out", pack_dirs=[tmp_path / "packs"], env={})
    bundle = load_pack("bare", cfg)
    assert bundle.assets == [] and bundle.style.targets == [] and bundle.notes == []
    assert check_pack(bundle) == []


def test_pack_for_reads_the_documents_pack_field(config: Config) -> None:
    with_pack = load_edl(
        json.loads((EXAMPLES / "talking_head_pack.json").read_text(encoding="utf-8"))
    )
    without = load_edl(json.loads((EXAMPLES / "lineup.json").read_text(encoding="utf-8")))
    bundle = pack_for(with_pack, config)
    assert bundle is not None and bundle.pack.name == "example-studio"
    assert pack_for(without, config) is None


# ---------------------------------------------------------------- check_pack


def test_a_changed_byte_gives_a_sha256_issue(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    data = bytearray((root / "sfx" / "tick.wav").read_bytes())
    data[-1] ^= 0x01
    (root / "sfx" / "tick.wav").write_bytes(bytes(data))
    issues = check_pack(load_pack("example-studio", cfg))
    assert [i.rule for i in issues] == ["asset_sha256"]
    index = [a.path for a in load_pack("example-studio", cfg).assets].index("sfx/tick.wav")
    assert issues[0].path == f"/assets.json/assets/{index}/sha256"
    assert issues[0].severity == "error"


def test_missing_unlicensed_and_unlisted_files(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    (root / "sfx" / "pop.wav").unlink()
    (root / "sfx" / "extra.wav").write_bytes(b"RIFF")
    manifest = json.loads((root / "assets.json").read_text(encoding="utf-8"))
    for entry in manifest["assets"]:
        if entry["path"] == "looks/warm.cube":
            entry["license"] = "unknown"
    manifest["assets"] = [a for a in manifest["assets"] if a["path"] != "logos/bug.png"]
    (root / "assets.json").write_text(json.dumps(manifest), encoding="utf-8")
    issues = check_pack(load_pack("example-studio", cfg))
    found = {(i.rule, i.severity) for i in issues}
    assert ("asset_missing", "error") in found
    assert ("asset_license", "error") in found
    assert ("asset_unlisted", "error") in found  # pack.toml names logos/bug.png
    assert ("asset_unlisted", "warning") in found  # sfx/extra.wav
    unlisted = [i for i in issues if i.rule == "asset_unlisted" and i.severity == "error"]
    assert unlisted[0].path == "/pack.toml/brand/logo/file"


def test_an_asset_outside_the_pack_is_reported(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    manifest = json.loads((root / "assets.json").read_text(encoding="utf-8"))
    manifest["assets"].append(dict(manifest["assets"][0], path="../../outside.wav"))
    (root / "assets.json").write_text(json.dumps(manifest), encoding="utf-8")
    rules = [i.rule for i in check_pack(load_pack("example-studio", cfg))]
    assert "asset_outside_pack" in rules


# ---------------------------------------------------------------- the load_context tool


def test_load_context_result_fits_its_budget(ctx: ToolContext) -> None:
    for budget in (1500, 1300, 1260, 800, 300, 200):
        envelope = call_tool(
            "load_context", {"pack": "example-studio", "budget_tokens": budget}, ctx
        )
        assert envelope.status == "ok", envelope.error
        compact = envelope.to_compact_dict()
        assert json_tokens(compact) <= budget + 200
        result = compact["result"]
        assert result["tokens"] <= budget
        assert result["pack"] == "example-studio@2026.11.23"
        if result["brief"].rstrip().endswith("for all of it.)"):
            doc = ContextFile.from_json(
                (ctx.config.base_dir / result["detail"]).read_text(encoding="utf-8")
            )
            assert doc.brief is not None and len(doc.brief) > len(result["brief"])


def test_load_context_returns_counts_frames_and_a_detail_file(
    ctx: ToolContext, config: Config
) -> None:
    envelope = call_tool("load_context", {"pack": "example-studio"}, ctx)
    assert envelope.status == "ok"
    result = envelope.result or {}
    bundle = load_pack("example-studio", config)
    assert result["targets"] == len(bundle.style.targets)
    assert result["assets"] == sum(1 for a in bundle.assets if a.role not in ("note", "reference"))
    assert 2 <= len(result["reference_frames"]) <= 3
    assert all(Path(p).is_file() for p in result["reference_frames"])
    detail = config.base_dir / result["detail"]
    doc = ContextFile.from_json(detail.read_text(encoding="utf-8"))
    assert doc.pack == "example-studio@2026.11.23"
    assert [t.name for t in doc.targets] == [t.name for t in bundle.style.targets]
    assert {a.path for a in doc.assets} == {a.path for a in bundle.assets if a.role != "note"}
    assert all(len(a.sha256) == 64 and a.license for a in doc.assets)
    assert doc.corrections and doc.brief is None
    assert "/.cache/context/" in "/" + result["detail"]
    again = call_tool("load_context", {"pack": "example-studio"}, ctx)
    assert again.to_compact_dict()["result"] == envelope.to_compact_dict()["result"]


def test_load_context_cut_brief_keeps_the_whole_text_in_the_detail_file(
    ctx: ToolContext, config: Config
) -> None:
    envelope = call_tool("load_context", {"pack": "example-studio", "budget_tokens": 300}, ctx)
    result = envelope.result or {}
    assert result["brief"].rstrip().endswith("for all of it.)")
    doc = ContextFile.from_json((config.base_dir / result["detail"]).read_text(encoding="utf-8"))
    assert doc.brief is not None and "### Corrections from past notes" in doc.brief


def test_load_context_statuses(tmp_path: Path, ctx: ToolContext) -> None:
    unknown = call_tool("load_context", {"pack": "no-such-pack"}, ctx)
    assert unknown.status == "error" and unknown.error is not None
    assert unknown.error.code == "not_found"

    no_task = call_tool("load_context", {"pack": "example-studio", "task": "no_such_task"}, ctx)
    assert no_task.status == "error" and no_task.error is not None
    assert no_task.error.code == "not_found"

    small = call_tool("load_context", {"pack": "example-studio", "budget_tokens": 10}, ctx)
    assert small.status == "error" and small.error is not None
    assert small.error.code == "invalid_input"

    root, cfg = _copy_pack(tmp_path / "broken")
    (root / "logos" / "bug.png").write_bytes(b"not the logo")
    broken = call_tool(
        "load_context", {"pack": "example-studio"}, ToolContext.create(cfg, surface="test")
    )
    assert broken.status == "error" and broken.error is not None
    assert broken.error.code == "pack_assets"
    assert broken.error.details["issues"][0]["rule"] == "asset_sha256"


def test_load_context_warns_about_unlisted_files(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    (root / "sfx" / "stray.wav").write_bytes(b"RIFF")
    envelope = call_tool(
        "load_context", {"pack": "example-studio"}, ToolContext.create(cfg, surface="test")
    )
    assert envelope.status == "ok"
    assert len(envelope.warnings) == 1 and "sfx/stray.wav" in envelope.warnings[0]


def _non_ascii_pack(tmp_path: Path, strays: int) -> Config:
    """A copy of the example pack whose rules.md is CJK text and that holds ``strays`` unlisted files."""
    root, cfg = _copy_pack(tmp_path)
    lines = [f"- 规则 {i}: " + "字" * 90 for i in range(90)]
    (root / "rules.md").write_text("# 规则\n" + "\n".join(lines) + "\n", encoding="utf-8")
    for i in range(strays):
        (root / "sfx" / f"unlisted_effect_with_a_long_descriptive_name_{i:02d}.wav").write_bytes(
            b"RIFF"
        )
    return cfg


@pytest.mark.parametrize("budget", [200, 950, 1500, 4000, 8000])
def test_load_context_fits_its_budget_with_non_ascii_text_and_many_warnings(
    tmp_path: Path, budget: int
) -> None:
    # estimate_tokens counts three CJK characters as one token, and 30 warnings at 300
    # characters each are near 1,500 tokens; the result still fits budget_tokens + 200.
    cfg = _non_ascii_pack(tmp_path, strays=30)
    envelope = call_tool(
        "load_context",
        {"pack": "example-studio", "budget_tokens": budget},
        ToolContext.create(cfg, surface="test"),
    )
    assert envelope.status == "ok", envelope.error
    assert json_tokens(envelope.to_compact_dict()) <= budget + 200
    assert len(envelope.warnings) == 1
    assert "30 warning(s)" in envelope.warnings[0] and "pack check" in envelope.warnings[0]


def test_an_unknown_name_is_not_found_whatever_its_spelling(tmp_path: Path) -> None:
    # A bare word is a name even when it is not a valid pack name, and the roots do not matter.
    cfg = explicit_config([], None, base_dir=tmp_path, pack_dirs=[PACKS], env={})
    for name in ("Nope", "no pack", "nope"):
        with pytest.raises(NotFound) as info:
            find_pack(name, cfg)
        assert info.value.details["known"] == ["example-studio"]


# ---------------------------------------------------------------- commands


def test_pack_check_and_pack_brief_commands(run_cli, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "cutscene.toml").write_text(
        '[roots]\nfootage = ["."]\noutput = "out"\npacks = ["packs"]\n', encoding="utf-8"
    )
    root = tmp_path / "packs" / "studio"
    shutil.copytree(EXAMPLE, root)
    toml = (root / "pack.toml").read_text(encoding="utf-8")
    (root / "pack.toml").write_text(
        toml.replace('name = "example-studio"', 'name = "studio"'), encoding="utf-8"
    )

    done = run_cli(["pack", "check", "studio"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "0 errors, 0 warnings" in done.stdout

    done = run_cli(["pack", "brief", "studio", "--profile", "token_min"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("## Context pack: studio@2026.11.23")
    assert "Use the fewest calls and looks that still pass the checks" in done.stdout

    (root / "sfx" / "tick.wav").write_bytes(b"changed")
    done = run_cli(["pack", "check", "studio", "--json"], cwd=tmp_path)
    assert done.returncode == 1
    payload = json.loads(done.stdout)
    assert payload["ok"] is False and payload["issues"][0]["rule"] == "asset_sha256"

    done = run_cli(["pack", "brief", "missing"], cwd=tmp_path)
    assert done.returncode == 1 and "no pack named" in done.stderr

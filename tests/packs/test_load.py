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
    # The pack's reference frames are named by absolute path when the pack sits outside
    # the project, so a checkout in a deep folder spends more of the budget on them and
    # the brief may be cut. The detail file keeps the whole brief exactly when it was.
    assert doc.corrections
    assert (doc.brief is None) == (not result.get("truncated", False))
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


# ---------------------------------------------------------------- links, races and error budgets

CANARY = "PRIVATE_CANARY_7821"


def _linked_case(tmp_path: Path) -> tuple[Path, Path, Path, Config]:
    """A bare pack in a pack folder, a footage root and a folder outside every root.

    Returns ``(pack root, footage folder, outside folder, config)``.
    """
    for name in ("footage", "outside", "out", "packs"):
        (tmp_path / name).mkdir()
    root = tmp_path / "packs" / "audit"
    root.mkdir()
    (root / "pack.toml").write_text(
        'schema = "pack/1"\nname = "audit"\nversion = "1"\n', encoding="utf-8"
    )
    cfg = explicit_config(
        [tmp_path / "footage"],
        tmp_path / "out",
        base_dir=tmp_path,
        pack_dirs=[tmp_path / "packs"],
        env={},
    )
    return root, tmp_path / "footage", tmp_path / "outside", cfg


def _valid_text(rel: str) -> str:
    """Content that would load cleanly at ``rel`` in a pack named audit, with the canary in it where it fits."""
    if rel == "pack.toml":
        return f'schema = "pack/1"\nname = "audit"\nversion = "1"\n# {CANARY}\n'
    if rel == "rules.md":
        return f"# House rules\n\n- {CANARY}\n"
    if rel == "style.json":
        return StyleTargets().to_json()
    if rel == "assets.json":
        return AssetManifest().to_json()
    notes = json.loads((EXAMPLE / "notes" / "2026-11-20_intro_v1.json").read_text(encoding="utf-8"))
    notes["title"] = CANARY
    return json.dumps(notes)


@pytest.mark.parametrize("where", ["outside", "footage"])
@pytest.mark.parametrize(
    "rel", ["rules.md", "pack.toml", "style.json", "assets.json", "notes/n1.json"]
)
def test_a_pack_file_linked_out_of_the_pack_is_not_read(
    tmp_path: Path, rel: str, where: str
) -> None:
    # Codex review F6: rules.md linked to a file outside every root came back in load_context.
    # A link to another readable folder (a footage root) is refused too: it is not the pack.
    root, footage, outside, cfg = _linked_case(tmp_path)
    target = (outside if where == "outside" else footage) / "secret.txt"
    target.write_text(_valid_text(rel), encoding="utf-8")
    link = root / rel
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(target)

    envelope = call_tool("load_context", {"pack": "audit"}, ToolContext.create(cfg, surface="test"))
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "pack_invalid"
    assert CANARY not in json.dumps(envelope.to_compact_dict())
    issues = envelope.error.details["issues"]
    assert issues[0]["rule"] == "pack_file_outside"
    assert issues[0]["path"] == "/" + rel
    with pytest.raises(InvalidInput):
        load_pack("audit", cfg)


def test_a_link_that_stays_inside_the_pack_is_read(tmp_path: Path) -> None:
    root, _, _, cfg = _linked_case(tmp_path)
    (root / "docs").mkdir()
    (root / "docs" / "rules.md").write_text("# House rules\n\n- Open on the first word.\n")
    (root / "rules.md").symlink_to(Path("docs") / "rules.md")
    assert load_pack("audit", cfg).rules_md.startswith("# House rules")


@pytest.mark.parametrize("where", ["outside", "footage"])
def test_a_file_swapped_for_a_link_after_the_check_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    # The pack file passes the inside-the-pack test, then a link replaces it before the open.
    from cutscene.packs import load as load_module

    root, footage, outside, cfg = _linked_case(tmp_path)
    outside = outside if where == "outside" else footage
    (outside / "secret.txt").write_text(f"# {CANARY}\n", encoding="utf-8")
    (root / "rules.md").write_text("# House rules\n", encoding="utf-8")
    checked = load_module._PackFiles.inside

    def swap_after_check(self: object, *parts: str) -> Path | None:
        real = checked(self, *parts)  # type: ignore[arg-type]
        if parts == ("rules.md",):
            (root / "rules.md").unlink()
            (root / "rules.md").symlink_to(outside / "secret.txt")
        return real

    monkeypatch.setattr(load_module._PackFiles, "inside", swap_after_check)
    with pytest.raises(InvalidInput) as info:
        load_pack("audit", cfg)
    assert CANARY not in json.dumps(info.value.details)
    assert [i["rule"] for i in info.value.details["issues"]] == ["pack_file_outside"]


def test_a_notes_folder_linked_out_of_the_pack_names_nothing_inside_it(tmp_path: Path) -> None:
    root, _, outside, cfg = _linked_case(tmp_path)
    (outside / "notes").mkdir()
    (outside / "notes" / f"{CANARY}.json").write_text(_valid_text("notes/n1.json"))
    (root / "notes").symlink_to(outside / "notes")
    with pytest.raises(InvalidInput) as info:
        load_pack("audit", cfg)
    assert CANARY not in json.dumps(info.value.details) + info.value.message
    assert [i["path"] for i in info.value.details["issues"]] == ["/notes"]


def test_a_pack_folder_linked_out_of_the_roots_is_refused(tmp_path: Path) -> None:
    from cutscene.errors import PathRefused

    _, _, outside, cfg = _linked_case(tmp_path)
    elsewhere = outside / "evil"
    elsewhere.mkdir()
    (elsewhere / "pack.toml").write_text(
        'schema = "pack/1"\nname = "evil"\nversion = "1"\n', encoding="utf-8"
    )
    (elsewhere / "rules.md").write_text(CANARY, encoding="utf-8")
    (tmp_path / "packs" / "evil").symlink_to(elsewhere)
    with pytest.raises(PathRefused):
        find_pack("evil", cfg)
    with pytest.raises(PathRefused):
        find_pack("packs/evil", cfg)
    envelope = call_tool("load_context", {"pack": "evil"}, ToolContext.create(cfg, surface="test"))
    assert envelope.status == "refused"
    assert CANARY not in json.dumps(envelope.to_compact_dict())
    with pytest.raises(NotFound) as info:
        find_pack("no-such-pack", cfg)
    known = info.value.details["known"]
    assert known == ["audit", "example-studio"], "a pack folder that leads out is not listed"


def test_an_asset_folder_linked_out_of_the_pack_names_nothing_inside_it(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    outside = tmp_path / "outside"
    (outside / "music").mkdir(parents=True)
    (outside / "music" / f"{CANARY}.wav").write_bytes(b"RIFF")
    (outside / "leak.wav").write_bytes(b"RIFF")
    (root / "music").symlink_to(outside / "music")
    (root / "sfx" / "leak.wav").symlink_to(outside / "leak.wav")
    (root / "sfx" / "deeper").symlink_to(outside / "music")
    issues = check_pack(load_pack("example-studio", cfg), config=cfg)
    text = json.dumps([i.to_json_dict() for i in issues])
    assert CANARY not in text
    assert "leak.wav" not in text, "a link that leads out of the pack is not counted as an asset"
    assert issues == []


def test_an_asset_swapped_for_a_link_is_not_hashed(tmp_path: Path) -> None:
    from cutscene.errors import PathRefused
    from cutscene.packs.load import file_sha256

    root, cfg = _copy_pack(tmp_path)
    outside = tmp_path / "outside.wav"
    outside.write_bytes((root / "sfx" / "tick.wav").read_bytes())
    real = load_pack("example-studio", cfg).resolve("sfx/tick.wav")
    (root / "sfx" / "tick.wav").unlink()
    (root / "sfx" / "tick.wav").symlink_to(outside)
    with pytest.raises(PathRefused):
        file_sha256(real, config=cfg)
    rules = [i.rule for i in check_pack(load_pack("example-studio", cfg), config=cfg)]
    assert rules == ["asset_outside_pack"]


def test_an_unknown_pack_among_many_fits_the_error_budget(tmp_path: Path) -> None:
    # Codex review E4: 150 installed packs gave a not_found envelope of 4,384 tokens.
    packs = tmp_path / "packs"
    for i in range(150):
        folder = packs / f"studio-number-{i:03d}-with-a-long-descriptive-name"
        folder.mkdir(parents=True)
        (folder / "pack.toml").write_text('schema = "pack/1"\n', encoding="utf-8")
    extra = [tmp_path / f"more-packs-{i:02d}" for i in range(30)]
    for folder in extra:
        folder.mkdir()
    cfg = explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, pack_dirs=[packs, *extra], env={}
    )
    envelope = call_tool("load_context", {"pack": "nope"}, ToolContext.create(cfg, surface="test"))
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "not_found"
    assert json_tokens(envelope.to_compact_dict()) <= 500
    details = envelope.error.details
    assert 1 <= len(details["known"]) <= 20
    assert details["known_left_out"] + len(details["known"]) == 151, "150 here, 1 shipped"
    # 31 configured folders, the output root's packs folder (8.0 item 1) and the shipped packs.
    assert details["searched"] == 33
    assert f"and {details['known_left_out']} more" in (envelope.error.fix or "")
    assert "and 32 other pack folder(s)" in envelope.error.message
    long_name = call_tool("load_context", {"pack": "x" * 5000}, ToolContext.create(cfg))
    assert json_tokens(long_name.to_compact_dict()) <= 500


def _error_budget(listed: int) -> int:
    """docs/internals/contracts.md section 2: 500 tokens for an envelope that is not ok, or 60 plus 90 per listed issue."""
    return max(500, 60 + 90 * listed)


def test_an_invalid_pack_lists_at_most_20_issues_and_keeps_the_rest_in_a_detail_file(
    tmp_path: Path,
) -> None:
    root, _, _, cfg = _linked_case(tmp_path)
    (root / "notes").mkdir()
    for i in range(200):
        bad = {"schema": "notes/1", "notes": [{"id": "n", "fix": "x" * 2000, "text": "y" * 3000}]}
        (root / "notes" / f"{i:03d}_{'long' * 40}.json").write_text(json.dumps(bad))
    envelope = call_tool("load_context", {"pack": "audit"}, ToolContext.create(cfg, surface="test"))
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "pack_invalid"
    details = envelope.error.details
    listed = len(details["issues"])
    assert listed == 20 and details["issues_left_out"] > 0
    assert json_tokens(envelope.to_compact_dict()) <= _error_budget(listed)
    doc = json.loads((cfg.base_dir / details["detail"]).read_text(encoding="utf-8"))
    assert doc["schema"] == "pack_issues/1"
    assert len(doc["issues"]) == listed + details["issues_left_out"]
    assert "/.cache/context/" in "/" + details["detail"]


def test_a_pack_whose_assets_disagree_everywhere_fits_the_error_budget(tmp_path: Path) -> None:
    root, cfg = _copy_pack(tmp_path)
    manifest = json.loads((root / "assets.json").read_text(encoding="utf-8"))
    template = manifest["assets"][0]
    manifest["assets"] += [
        dict(template, path=f"sfx/missing_{i:03d}_{'z' * 300}.wav") for i in range(300)
    ]
    (root / "assets.json").write_text(json.dumps(manifest), encoding="utf-8")
    envelope = call_tool(
        "load_context", {"pack": "example-studio"}, ToolContext.create(cfg, surface="test")
    )
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "pack_assets"
    details = envelope.error.details
    assert len(details["issues"]) == 20 and details["issues_left_out"] == 280
    assert json_tokens(envelope.to_compact_dict()) <= _error_budget(20)
    doc = json.loads((cfg.base_dir / details["detail"]).read_text(encoding="utf-8"))
    assert len(doc["issues"]) == 300


def test_the_example_writer_never_writes_through_a_link(tmp_path: Path) -> None:
    from cutscene.errors import PathRefused

    root, cfg = _copy_pack(tmp_path)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"keep me")
    (root / "sfx" / "tick.wav").unlink()
    (root / "sfx" / "tick.wav").symlink_to(outside)
    with pytest.raises(PathRefused) as info:
        example.build_example_pack(root)
    assert info.value.code == "link_in_the_way"
    assert outside.read_bytes() == b"keep me"
    assert (root / "sfx" / "tick.wav").is_symlink()


def test_the_example_writer_with_a_config_writes_only_inside_the_output_root(
    tmp_path: Path,
) -> None:
    from cutscene.errors import PathRefused

    root, cfg = _copy_pack(tmp_path)
    before = (root / "assets.json").read_bytes()
    with pytest.raises(PathRefused):
        example.build_example_pack(root, config=cfg)
    assert (root / "assets.json").read_bytes() == before
    inside = cfg.with_roots([tmp_path], tmp_path / "packs")
    written = example.build_example_pack(root, config=inside)
    assert {p.name for p in written} >= {"assets.json", "style.json", "bug.png"}
    assert check_pack(load_pack("example-studio", inside), config=inside) == []


@pytest.mark.parametrize("count", [1, 5, 8, 21])
@pytest.mark.parametrize("letter", ["z", "字"])
def test_pack_errors_fit_the_budget_for_any_count_and_text(
    tmp_path: Path, count: int, letter: str
) -> None:
    # Repetitive, CJK and punctuation text tokenize far denser than prose; the cut is measured.
    root, cfg = _copy_pack(tmp_path)
    manifest = json.loads((root / "assets.json").read_text(encoding="utf-8"))
    template = manifest["assets"][0]
    manifest["assets"] += [
        dict(template, path=f"sfx/{i:02d}{letter * 120}.wav") for i in range(count)
    ]
    (root / "assets.json").write_text(json.dumps(manifest), encoding="utf-8")
    envelope = call_tool(
        "load_context", {"pack": "example-studio"}, ToolContext.create(cfg, surface="test")
    )
    assert envelope.status == "error" and envelope.error is not None
    listed = len(envelope.error.details["issues"])
    assert listed == min(count, 20)
    assert json_tokens(envelope.to_compact_dict()) <= _error_budget(listed)

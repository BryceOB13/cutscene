"""The export dispatcher and the export tool: refusals, readback, fidelity accounting and result size."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from c1_support import example, install_pack_loader, make_pack

from cutscene.config import Config
from cutscene.connectors import available_targets, export, output_name
from cutscene.connectors._plan import fidelity_index, fidelity_parts
from cutscene.core.edl import load_edl
from cutscene.errors import Contradiction, InvalidInput, Refused
from cutscene.schemas.export import ExportResult
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

C1_TARGETS = ("srt", "vtt", "otio", "fcpxml")


@pytest.fixture(scope="module")
def pack(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return make_pack(tmp_path_factory.mktemp("pack"))


@pytest.fixture
def pack_config(synth_set: Any, tmp_path: Path, pack: Any) -> Config:
    """The tool configuration with the stand-in pack's folder as a pack folder, so its files are readable."""
    from cutscene.config import explicit_config

    return explicit_config(
        [synth_set.root],
        tmp_path / "out",
        base_dir=synth_set.root,
        pack_dirs=[pack.root.parent],
        env={},
    )


def _otio_installed() -> bool:
    try:
        import opentimelineio  # noqa: F401
    except ImportError:
        return False
    return True


def _targets() -> tuple[str, ...]:
    return C1_TARGETS if _otio_installed() else ("srt", "vtt", "fcpxml")


def test_every_part_of_talking_head_pack_is_in_exactly_one_list(
    pack_config: Config, pack: Any
) -> None:
    doc = load_edl(example("talking_head_pack"))
    parts = fidelity_parts(doc)
    assert (
        ("overlay", "logo") in parts
        and ("audio", "sfx") in parts
        and ("look", "talk_warm") in parts
    )
    for target in _targets():
        assert pack_config.output_root is not None
        result = export(
            doc, target, pack_config.output_root / target, config=pack_config, pack=pack
        )
        index = fidelity_index(result.fidelity)
        assert set(index) == set(parts), (target, set(parts) ^ set(index))
        doubled = {part: lists for part, lists in index.items() if len(lists) != 1}
        assert not doubled, (target, doubled)
        assert result.round_trip.ok is True, (target, result.round_trip.detail)


def test_an_export_onto_existing_files_is_refused(
    tool_config: Config, tool_ctx: ToolContext
) -> None:
    out = tool_config.output_root / "again"
    export(example("talking_head"), "srt", out, config=tool_config)
    with pytest.raises(Refused) as caught:
        export(example("talking_head"), "srt", out, config=tool_config)
    assert caught.value.code == "exists"
    envelope = call_tool(
        "export", {"edl": example("talking_head"), "target": "srt", "out_dir": str(out)}, tool_ctx
    )
    assert envelope.status == "refused" and envelope.error is not None
    assert envelope.error.code == "exists"
    assert "overwrite" in (envelope.error.fix or "")
    replaced = call_tool(
        "export",
        {"edl": example("talking_head"), "target": "srt", "out_dir": str(out), "overwrite": True},
        tool_ctx,
    )
    assert replaced.status == "ok", replaced.error


def test_a_target_whose_extra_is_missing_is_unavailable(
    tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "opentimelineio", None)
    assert "cutscene[otio]" in available_targets()["otio"]
    envelope = call_tool(
        "export",
        {
            "edl": example("talking_head"),
            "target": "otio",
            "out_dir": str(tool_ctx.config.output_root),
        },
        tool_ctx,
    )
    assert envelope.status == "unavailable", envelope
    assert envelope.error is not None and "cutscene[otio]" in (envelope.error.fix or "")
    assert envelope.exit_code() == 4


def test_a_file_deleted_before_readback_is_a_contradiction(
    tool_config: Config, tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.connectors import srt

    real = srt.export

    def deleting(request: Any) -> ExportResult:
        result = real(request)
        for f in result.files:
            (
                tool_config.base_dir / f.path if not Path(f.path).is_absolute() else Path(f.path)
            ).unlink()
        return result

    monkeypatch.setattr(srt, "export", deleting)
    with pytest.raises(Contradiction) as caught:
        export(example("talking_head"), "srt", tool_config.output_root / "gone", config=tool_config)
    assert isinstance(caught.value.result, ExportResult)
    assert caught.value.verified["missing"] == 1
    envelope = call_tool(
        "export",
        {
            "edl": example("talking_head"),
            "target": "srt",
            "out_dir": str(tool_config.output_root / "gone2"),
        },
        tool_ctx,
    )
    assert envelope.status == "contradiction"
    assert envelope.result is not None and envelope.result["target"] == "srt"
    assert envelope.exit_code() == 5


def test_a_changed_file_or_a_failed_round_trip_is_a_contradiction(
    tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.connectors import srt

    real = srt.export

    def changing(request: Any) -> ExportResult:
        result = real(request)
        Path(request.out_dir, f"{request.name}.srt").write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nx\n"
        )
        return result

    monkeypatch.setattr(srt, "export", changing)
    with pytest.raises(Contradiction, match="changed since written"):
        export(
            example("talking_head"), "srt", tool_config.output_root / "changed", config=tool_config
        )

    def failing(request: Any) -> ExportResult:
        result = real(request)
        return result.model_copy(
            update={"round_trip": result.round_trip.model_copy(update={"ok": False})}
        )

    monkeypatch.setattr(srt, "export", failing)
    with pytest.raises(Contradiction, match="do not read back as the edit"):
        export(
            example("talking_head"), "srt", tool_config.output_root / "failed", config=tool_config
        )


def test_the_report_is_written_and_lists_every_file_with_its_hash(tool_config: Config) -> None:
    import hashlib

    out = tool_config.output_root / "report"
    result = export(example("talking_head"), "fcpxml", out, config=tool_config)
    report = ExportResult.from_json((out / "export.json").read_text("utf-8"))
    assert report == result
    roles = sorted(f.role for f in result.files)
    assert roles == ["captions", "lut", "timeline"]
    for f in result.files:
        data = (
            (tool_config.base_dir / f.path).read_bytes()
            if not Path(f.path).is_absolute()
            else Path(f.path).read_bytes()
        )
        assert hashlib.sha256(data).hexdigest() == f.sha256
        assert len(data) == f.size_bytes


@pytest.mark.parametrize("name", ["talking_head", "talking_head_pack"])
def test_the_export_result_is_at_most_350_tokens(
    name: str, pack_config: Config, pack: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_pack_loader(monkeypatch, pack)
    tool_ctx = ToolContext.create(pack_config, surface="test")
    # capcut's handoff renders segment files; its own test holds it to the budget.
    for target in (*_targets(), "remotion"):
        envelope = call_tool(
            "export",
            {
                "edl": example(name),
                "target": target,
                "out_dir": str(pack_config.output_root / name / target),
            },
            tool_ctx,
        )
        assert envelope.status == "ok", (target, envelope.error)
        assert envelope.result is not None and envelope.result["round_trip"] is True
        size = json_tokens(envelope.to_compact_dict())
        assert size <= 350, (target, size, envelope.to_compact_dict())


def test_an_edit_that_does_not_validate_is_an_error_with_its_issues(tool_ctx: ToolContext) -> None:
    doc = example("talking_head")
    doc["video"][0]["source"] = "nowhere"
    envelope = call_tool(
        "export",
        {"edl": doc, "target": "srt", "out_dir": str(tool_ctx.config.output_root)},
        tool_ctx,
    )
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "invalid_input"
    issues = envelope.error.details["issues"]
    assert any(i["rule"] == "source_exists" for i in issues)


def test_unknown_options_and_targets_are_refused_as_invalid(tool_config: Config) -> None:
    with pytest.raises(InvalidInput, match="not options of the srt target"):
        export(
            example("talking_head"),
            "srt",
            tool_config.output_root / "o",
            config=tool_config,
            options={"style": 1},
        )
    with pytest.raises(InvalidInput, match="not an export target"):
        export(example("talking_head"), "edl", tool_config.output_root / "o", config=tool_config)


def test_an_edit_without_captions_has_nothing_to_write_as_srt(tool_ctx: ToolContext) -> None:
    envelope = call_tool(
        "export",
        {"edl": example("lineup"), "target": "srt", "out_dir": str(tool_ctx.config.output_root)},
        tool_ctx,
    )
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "no_cues"


def test_a_pack_edit_needs_the_pack_loader(
    tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.packs.load", None)
    from cutscene.errors import Unavailable

    with pytest.raises(Unavailable, match="cutscene.packs.load"):
        export(
            example("talking_head_pack"), "srt", tool_config.output_root / "p", config=tool_config
        )


def test_targets_report_what_works_here() -> None:
    targets = available_targets()
    assert targets["srt"] == "" and targets["vtt"] == "" and targets["fcpxml"] == ""
    if _otio_installed():
        assert targets["otio"] == ""


def test_output_names_follow_the_render_rule() -> None:
    doc = load_edl(example("talking_head"))
    assert output_name(doc) == "talking_head_on_the_generated_test_set"
    assert output_name(doc, "Day 1: Recap!") == "day_1_recap"
    assert output_name(doc.model_copy(update={"title": "!!!"})) == "edit"


def test_the_cli_exports_and_exits_zero(
    run_cli: Any, synth_set: Any, tmp_path: Path, repo_root: Path
) -> None:
    config = tmp_path / "cutscene.toml"
    out = tmp_path / "out"
    config.write_text(
        f'[roots]\nfootage = ["{synth_set.root}"]\noutput = "{out}"\n', encoding="utf-8"
    )
    out.mkdir()
    edl_path = out / "talking_head.json"
    doc = example("talking_head")
    for source in doc["sources"].values():
        source["path"] = str(synth_set.root / source["path"])
    doc["audio"]["music"]["file"] = str(synth_set.root / doc["audio"]["music"]["file"])
    edl_path.write_text(json.dumps(doc), encoding="utf-8")
    proc = run_cli(
        [
            "export",
            str(edl_path),
            "--target",
            "vtt",
            "--out-dir",
            str(out / "cli"),
            "--config",
            str(config),
        ],
        cwd=synth_set.root,
    )
    assert proc.returncode == 0, proc.stderr
    envelope = json.loads(proc.stdout)
    assert envelope["status"] == "ok" and envelope["result"]["round_trip"] is True


@pytest.mark.parametrize("planted", ["talking_head_on_the_generated_test_set.srt", "export.json"])
def test_a_link_planted_where_a_file_goes_cannot_carry_the_write_outside(
    tool_config: Config, tmp_path: Path, planted: str
) -> None:
    from cutscene.errors import PathRefused

    victim = tmp_path / "outside.txt"
    victim.write_text("unchanged\n", encoding="utf-8")
    assert tool_config.output_root is not None and not tool_config.can_write(victim)
    out = tool_config.output_root / "linked"
    out.mkdir(parents=True)
    (out / planted).symlink_to(victim)
    with pytest.raises(PathRefused):
        export(example("talking_head"), "srt", out, config=tool_config, overwrite=True)
    assert victim.read_text(encoding="utf-8") == "unchanged\n"

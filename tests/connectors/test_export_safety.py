"""Exports never read or write outside the roots, delete nothing, and fit their error budget.

Each test plants a link, a hard link or a swapped folder inside a temporary
folder the test owns (``tmp_path``), runs an export, and checks that no file
outside the output root was read or changed. Every one of them failed on the
connectors of commit 6ae2b95, which wrote with ``Path.write_bytes`` and read
with ``Path.read_text``, both of which follow links.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from c1_support import example

from cutscene.config import Config
from cutscene.connectors import export
from cutscene.errors import Contradiction, InvalidInput, PathRefused, Refused
from cutscene.schemas.export import ExportRequest, ExportResult
from cutscene.schemas.tools import LINE_LIMIT
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

ERROR_BUDGET = 500
"""Tokens an envelope that is not ``ok`` may take (docs/internals/contracts.md section 2)."""


def _out(config: Config) -> Path:
    assert config.output_root is not None
    return config.output_root


def _victim(tmp_path: Path, config: Config, text: str = "outside, unchanged\n") -> Path:
    """A file outside every root, inside the test's own folder."""
    victim = tmp_path / "outside" / "victim.txt"
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text(text, encoding="utf-8")
    assert not config.can_write(victim) and not config.can_read(victim)
    return victim


def _names(config: Config, target: str, edit: str = "talking_head") -> list[str]:
    """The names an export of ``edit`` to ``target`` writes, learned from a first export."""
    scratch = _out(config) / f"names_{target}"
    result = export(example(edit), target, scratch, config=config)
    return sorted(Path(config.base_dir, f.path).name for f in result.files)


def _wrap(
    monkeypatch: pytest.MonkeyPatch,
    target_module: str,
    before: Callable[[ExportRequest], None] | None = None,
    after: Callable[[ExportRequest, ExportResult], None] | None = None,
) -> None:
    """Run ``before`` and ``after`` around a target module's ``export``."""
    import importlib

    module = importlib.import_module(target_module)
    real = module.export

    def wrapped(request: ExportRequest) -> ExportResult:
        if before is not None:
            before(request)
        result: ExportResult = real(request)
        if after is not None:
            after(request, result)
        return result

    monkeypatch.setattr(module, "export", wrapped)


@pytest.mark.parametrize("target", ["srt", "fcpxml"])
def test_a_hard_link_at_a_planned_name_is_refused_and_the_other_file_is_unchanged(
    tool_config: Config, tmp_path: Path, target: str
) -> None:
    victim = _victim(tmp_path, tool_config)
    for name in _names(tool_config, target):
        out = _out(tool_config) / f"hard_{target}_{name.replace('.', '_')}"
        out.mkdir(parents=True)
        os.link(victim, out / name)
        with pytest.raises(PathRefused) as caught:
            export(example("talking_head"), target, out, config=tool_config, overwrite=True)
        assert caught.value.code == "link_in_the_way"
        assert victim.read_text(encoding="utf-8") == "outside, unchanged\n", name


@pytest.mark.parametrize("target", ["srt", "fcpxml"])
def test_a_link_to_another_file_in_the_output_root_is_refused(
    tool_config: Config, target: str
) -> None:
    keep = _out(tool_config) / "keep" / "notes.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("mine\n", encoding="utf-8")
    for name in _names(tool_config, target):
        out = _out(tool_config) / f"soft_{target}_{name.replace('.', '_')}"
        out.mkdir(parents=True)
        (out / name).symlink_to(keep)
        with pytest.raises(PathRefused) as caught:
            export(example("talking_head"), target, out, config=tool_config, overwrite=True)
        assert caught.value.code == "link_in_the_way"
        assert keep.read_text(encoding="utf-8") == "mine\n", name
        assert (out / name).is_symlink()


def test_a_link_swapped_in_after_the_check_is_not_followed(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = _victim(tmp_path, tool_config)

    def plant(request: ExportRequest) -> None:
        (request.out_dir / f"{request.name}.srt").symlink_to(victim)

    _wrap(monkeypatch, "cutscene.connectors.srt", before=plant)
    with pytest.raises(PathRefused):
        export(example("talking_head"), "srt", _out(tool_config) / "swap", config=tool_config)
    assert victim.read_text(encoding="utf-8") == "outside, unchanged\n"


def test_an_out_dir_swapped_for_a_link_after_the_check_is_not_followed(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "outside_folder"
    elsewhere.mkdir()
    assert not tool_config.can_write(elsewhere)
    out = _out(tool_config) / "moved"

    def swap(request: ExportRequest) -> None:
        request.out_dir.rename(_out(tool_config) / "moved_away")
        request.out_dir.symlink_to(elsewhere, target_is_directory=True)

    _wrap(monkeypatch, "cutscene.connectors.fcpxml", before=swap)
    with pytest.raises(PathRefused):
        export(example("talking_head"), "fcpxml", out, config=tool_config)
    assert list(elsewhere.iterdir()) == []


def test_export_json_swapped_for_a_link_is_not_written_through(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = _victim(tmp_path, tool_config)

    def plant(request: ExportRequest, result: ExportResult) -> None:
        del result
        (request.out_dir / "export.json").symlink_to(victim)

    _wrap(monkeypatch, "cutscene.connectors.srt", after=plant)
    with pytest.raises(PathRefused):
        export(example("talking_head"), "srt", _out(tool_config) / "report", config=tool_config)
    assert victim.read_text(encoding="utf-8") == "outside, unchanged\n"


def test_readback_does_not_follow_a_link_out_of_the_roots(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A written file replaced by a link to a copy outside the roots is changed, not read through."""
    outside = tmp_path / "outside" / "copy.srt"

    def replace(request: ExportRequest, result: ExportResult) -> None:
        del result
        written = request.out_dir / f"{request.name}.srt"
        outside.parent.mkdir(parents=True, exist_ok=True)
        outside.write_bytes(written.read_bytes())
        written.unlink()
        written.symlink_to(outside)

    _wrap(monkeypatch, "cutscene.connectors.srt", after=replace)
    with pytest.raises(Contradiction) as caught:
        export(example("talking_head"), "srt", _out(tool_config) / "relinked", config=tool_config)
    assert caught.value.verified["changed"] == 1


def test_read_otio_leaves_out_a_caption_sidecar_that_links_outside(
    tool_config: Config, tmp_path: Path
) -> None:
    pytest.importorskip("opentimelineio")
    from cutscene.connectors.otio import read_otio

    out = _out(tool_config) / "otio_side"
    result = export(example("talking_head"), "otio", out, config=tool_config)
    timeline = next(
        Path(tool_config.base_dir, f.path) for f in result.files if f.role == "timeline"
    )
    sidecar = timeline.with_suffix(".srt")
    secret = _victim(
        tmp_path, tool_config, "1\n00:00:00,000 --> 00:00:01,000\nsecret outside text\n"
    )
    sidecar.unlink()
    sidecar.symlink_to(secret)
    edl = read_otio(timeline, config=tool_config)
    texts = [c.text for c in edl.captions.cues] if edl.captions is not None else []
    assert not any("secret" in t for t in texts)
    assert sidecar.name in (edl.notes or "")


def test_an_export_deletes_nothing_it_did_not_write(tool_config: Config) -> None:
    out = _out(tool_config) / "shared"
    out.mkdir(parents=True)
    (out / "someone_else.txt").write_text("theirs\n", encoding="utf-8")
    export(example("talking_head"), "fcpxml", out, config=tool_config)
    export(example("talking_head"), "vtt", out, config=tool_config)
    export(example("talking_head"), "fcpxml", out, config=tool_config, overwrite=True)
    assert (out / "someone_else.txt").read_text(encoding="utf-8") == "theirs\n"
    assert any(p.suffix == ".vtt" for p in out.iterdir())
    assert any(p.suffix == ".xml" for p in out.iterdir())


def test_the_exists_refusal_is_capped_and_names_a_detail_file(
    tool_config: Config, tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.connectors import srt

    out = _out(tool_config) / "crowded"
    out.mkdir(parents=True)
    many = [out / (f"{n:03d}_" + "x" * 150 + ".srt") for n in range(45)]
    for path in many:
        path.write_text("x\n", encoding="utf-8")

    def planned(request: ExportRequest) -> list[Path]:
        del request
        return list(many)

    monkeypatch.setattr(srt, "planned_files", planned)
    with pytest.raises(Refused) as caught:
        export(example("talking_head"), "srt", out, config=tool_config)
    error = caught.value
    assert error.code == "exists"
    assert len(error.details["paths"]) == LINE_LIMIT
    assert error.details["paths_left_out"] == 45 - LINE_LIMIT
    assert all(len(p) <= 80 for p in error.details["paths"])
    assert len(error.message) <= 600
    detail = Path(tool_config.base_dir, error.details["detail"])
    listed = json.loads(tool_config.read_text(detail))["existing"]
    assert len(listed) == 45

    envelope = call_tool(
        "export", {"edl": example("talking_head"), "target": "srt", "out_dir": str(out)}, tool_ctx
    )
    assert envelope.status == "refused" and envelope.error is not None
    assert json_tokens(envelope.to_compact_dict()) <= ERROR_BUDGET
    assert all(p.read_text(encoding="utf-8") == "x\n" for p in many)


def test_unknown_options_are_named_a_few_at_a_time(
    tool_config: Config, tool_ctx: ToolContext
) -> None:
    options: dict[str, Any] = {f"option_{n:03d}_" + "y" * 100: n for n in range(300)}
    with pytest.raises(InvalidInput) as caught:
        export(
            example("talking_head"),
            "srt",
            _out(tool_config) / "o",
            config=tool_config,
            options=options,
        )
    error = caught.value
    assert len(error.message) <= 600 and len(error.fix or "") <= 600
    assert "and 292 more" in error.message
    envelope = call_tool(
        "export",
        {
            "edl": example("talking_head"),
            "target": "srt",
            "out_dir": str(_out(tool_config) / "o"),
            "options": options,
        },
        tool_ctx,
    )
    assert envelope.status == "error" and envelope.error is not None
    assert json_tokens(envelope.to_compact_dict()) <= ERROR_BUDGET


def test_an_edit_with_many_errors_counts_the_rest_and_names_the_full_report(
    tool_config: Config,
) -> None:
    doc = example("talking_head")
    first = doc["video"][0]
    doc["video"] = [{**first, "id": f"s{n}", "source": f"nowhere_{n}"} for n in range(60)]
    with pytest.raises(InvalidInput) as caught:
        export(doc, "srt", _out(tool_config) / "bad", config=tool_config)
    details = caught.value.details
    assert len(details["issues"]) <= 50
    assert details["issues_left_out"] >= 10
    assert tool_config.read_text(Path(tool_config.base_dir, details["detail"]))

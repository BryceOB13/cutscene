"""Error envelopes from real raise sites fit their budget and point to a detail file.

the first code review of the core modules (commit 6ae2b95) found that the registry
capped issues only for input-model validation. Every other ``details`` list
went into the envelope whole, so these three calls on that commit returned:

- ``export`` of an edit with 400 schema errors (``core.edl.load_edl``):
  400 issues in 24,089 tokens.
- ``load_context`` on a pack with 300 unreadable notes files
  (``packs.load``): 300 issues in 16,883 tokens.
- ``export`` refused with code ``exists`` over 300 files it did not write
  (``connectors``): 300 paths in 3,703 tokens.

The budget for an envelope that is not ``ok`` is 500 tokens plus 90 for each
issue it lists, and no envelope passes 14,000 tokens or 48,000 characters
(docs/internals/contracts.md section 2). A capped list says how many entries it left out in
``<key>_left_out``, and ``details["detail"]`` names a file that holds the full
list. Each test here fails on 6ae2b95.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config, explicit_config
from cutscene.schemas.tools import LINE_LIMIT
from cutscene.tokens import json_tokens
from cutscene.tools import registry as reg

ERROR_BUDGET = 500
ISSUE_TOKENS = 90
CEILING_TOKENS = 14_000
CEILING_CHARS = 48_000


def _details(envelope: reg.Envelope) -> dict[str, Any]:
    body = envelope.to_compact_dict()
    error = body.get("error") or {}
    return dict(error.get("details") or {})


def _assert_within_budget(envelope: reg.Envelope) -> None:
    assert envelope.status != "ok"
    body = envelope.to_compact_dict()
    issues = _details(envelope).get("issues") or []
    tokens = json_tokens(body)
    assert tokens <= ERROR_BUDGET + ISSUE_TOKENS * len(issues), (tokens, len(issues))
    assert tokens <= CEILING_TOKENS
    assert len(json.dumps(body, ensure_ascii=False)) <= CEILING_CHARS


def _detail_file(config: Config, details: dict[str, Any]) -> Path:
    """The detail file the envelope names, checked to be inside the configured write roots."""
    shown = details.get("detail")
    assert isinstance(shown, str) and shown, details
    path = Path(shown)
    if not path.is_absolute():
        path = config.base_dir / path
    assert path.is_file(), path
    assert config.can_write(path), path
    return path


@pytest.fixture
def config(synth_set: Any, tmp_path: Path) -> Config:
    """Footage root: the generated set. Output root and pack folder: fresh temporary folders."""
    (tmp_path / "out").mkdir()
    (tmp_path / "packs").mkdir()
    return explicit_config(
        [synth_set.root],
        tmp_path / "out",
        base_dir=tmp_path,
        pack_dirs=[tmp_path / "packs"],
        env={},
    )


@pytest.fixture
def ctx(config: Config) -> reg.ToolContext:
    return reg.ToolContext.create(config, surface="test")


def _bad_edit(count: int) -> dict[str, Any]:
    """An edit whose every card has a negative duration: one schema error per card."""
    return {
        "schema": "edl/1",
        "timeline": {"width": 64, "height": 64, "fps": "30/1"},
        "sources": {},
        "video": [
            {"id": f"c{i}", "kind": "card", "text": "x", "duration": -1} for i in range(count)
        ],
    }


def test_export_of_an_edit_with_400_schema_errors_fits(
    config: Config, ctx: reg.ToolContext, tmp_path: Path
) -> None:
    envelope = reg.call_tool(
        "export",
        {"edl": _bad_edit(400), "target": "srt", "out_dir": str(tmp_path / "out" / "e")},
        ctx,
    )
    _assert_within_budget(envelope)
    details = _details(envelope)
    kept = details["issues"]
    assert 0 < len(kept) < 400
    assert details["issues_left_out"] == 400 - len(kept)
    # The detail file holds every issue, not only the ones the envelope kept.
    document = json.loads(_detail_file(config, details).read_text(encoding="utf-8"))
    assert len(document["details"]["issues"]) == 400
    # A repeated call names the same detail file: results are deterministic.
    again = reg.call_tool(
        "export",
        {"edl": _bad_edit(400), "target": "srt", "out_dir": str(tmp_path / "out" / "e")},
        ctx,
    )
    assert _details(again)["detail"] == details["detail"]
    assert again.to_compact_dict()["error"] == envelope.to_compact_dict()["error"]


def test_estimate_cost_of_an_edit_with_400_schema_errors_fits(ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool("estimate_cost", {"edl": _bad_edit(400)}, ctx)
    _assert_within_budget(envelope)


def test_load_context_on_a_pack_with_300_bad_notes_fits(
    config: Config, ctx: reg.ToolContext, tmp_path: Path
) -> None:
    pack = tmp_path / "packs" / "audit"
    (pack / "notes").mkdir(parents=True)
    (pack / "pack.toml").write_text('schema="pack/1"\nname="audit"\nversion="1"\n')
    for i in range(300):
        (pack / "notes" / f"n{i:03d}.json").write_text("{not json")
    envelope = reg.call_tool("load_context", {"pack": "audit"}, ctx)
    _assert_within_budget(envelope)
    details = _details(envelope)
    kept = details["issues"]
    assert 0 < len(kept) < 300
    assert details["issues_left_out"] == 300 - len(kept)
    _detail_file(config, details)


def test_export_refused_over_300_foreign_files_fits_and_deletes_nothing(
    config: Config, ctx: reg.ToolContext, tmp_path: Path
) -> None:
    edit = {
        "schema": "edl/1",
        "timeline": {"width": 64, "height": 64, "fps": "30/1"},
        "sources": {"wide": {"path": str(Path(config.footage_roots[0]) / "clips" / "wide.mp4")}},
        "video": [
            {"id": f"s{i}", "kind": "clip", "source": "wide", "in": 0.0, "out": 0.1}
            for i in range(300)
        ],
    }
    dest = tmp_path / "out" / "x" / "capcut"
    dest.mkdir(parents=True)
    foreign = [dest / f"{i + 1:02d}_s{i}.mp4" for i in range(300)]
    for path in foreign:
        path.write_bytes(b"not ours")
    envelope = reg.call_tool(
        "export", {"edl": edit, "target": "capcut", "out_dir": str(tmp_path / "out" / "x")}, ctx
    )
    assert envelope.status == "refused"
    _assert_within_budget(envelope)
    details = _details(envelope)
    paths = details["paths"]
    assert len(paths) <= LINE_LIMIT
    assert details["paths_left_out"] == 300 - len(paths)
    _detail_file(config, details)
    # Files this run did not write are kept, byte for byte.
    assert all(path.read_bytes() == b"not ours" for path in foreign)


def test_a_capped_error_without_a_config_still_fits() -> None:
    """``envelope_for_exception`` with no configuration caps the lists and writes nothing."""
    from cutscene.errors import Refused

    exc = Refused(
        "300 files are in the way",
        code="exists",
        details={"paths": [f"out/x/capcut/{i:03d}_segment_name.mp4" for i in range(300)]},
    )
    envelope = reg.envelope_for_exception(exc)
    _assert_within_budget(envelope)
    details = _details(envelope)
    assert len(details["paths"]) <= LINE_LIMIT
    assert details["paths_left_out"] == 300 - len(details["paths"])
    assert "detail" not in details

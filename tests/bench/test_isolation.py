"""Tests for run folders and the zero-token probes (module B1: bench/isolation.py)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from cutscene.bench.isolation import (
    FORBIDDEN_NAMES,
    assert_isolated,
    lock_tree,
    make_run_dir,
    mcp_list_probe,
    probe_capabilities,
    request_inputs,
    result_once,
    tool_search_first,
    unlock_tree,
)
from cutscene.errors import Refused


def test_forbidden_names() -> None:
    assert FORBIDDEN_NAMES == ("AGENTS.md", "CLAUDE.md", ".agents", ".git")


@pytest.mark.parametrize("name", ["CLAUDE.md", "AGENTS.md", ".git", ".agents"])
def test_refuses_a_folder_under_a_parent_with_instructions(tmp_path: Path, name: str) -> None:
    parent = tmp_path / "project"
    (parent / "deep" / "runs").mkdir(parents=True)
    marker = parent / name
    if name.startswith("."):
        marker.mkdir()
    else:
        marker.write_text("instructions\n", encoding="utf-8")
    with pytest.raises(Refused) as caught:
        assert_isolated(parent / "deep" / "runs")
    assert caught.value.code == "not_isolated"
    assert caught.value.details["name"] == name
    assert str(parent) in caught.value.message
    with pytest.raises(Refused):
        make_run_dir(parent / "deep", "run-1")


def test_make_run_dir_is_empty_and_isolated(tmp_path: Path) -> None:
    run = make_run_dir(tmp_path / "work", "suite-task-model-r1-a1")
    assert run.is_dir() and not any(run.iterdir())
    assert run.parent.name == "runs"
    (run / "file.txt").write_text("x", encoding="utf-8")
    with pytest.raises(Refused) as caught:
        make_run_dir(tmp_path / "work", "suite-task-model-r1-a1")
    assert caught.value.code == "exists"


@pytest.mark.parametrize(
    "name", ["solution", "broken", "checks.toml", "selects.quality.json", "CLAUDE.md"]
)
def test_refuses_harness_files_inside_the_run(tmp_path: Path, name: str) -> None:
    run = make_run_dir(tmp_path / "work", "r")
    target = run / "footage" / name
    target.parent.mkdir(parents=True)
    if "." in name:
        target.write_text("{}", encoding="utf-8")
    else:
        target.mkdir()
    with pytest.raises(Refused) as caught:
        assert_isolated(run)
    assert caught.value.code == "not_isolated"


def test_lock_and_unlock(tmp_path: Path) -> None:
    folder = tmp_path / "footage"
    (folder / "clips").mkdir(parents=True)
    (folder / "clips" / "a.mp4").write_bytes(b"x")
    lock_tree(folder)
    assert not os.access(folder / "clips" / "a.mp4", os.W_OK)
    assert not os.access(folder / "clips", os.W_OK)
    unlock_tree(folder)
    assert os.access(folder / "clips" / "a.mp4", os.W_OK)
    (folder / "clips" / "a.mp4").unlink()


def test_capabilities_of_the_mock_without_a_model(tmp_path: Path) -> None:
    from cutscene.bench.adapters import make_adapter

    caps = probe_capabilities(make_adapter("mock"), tmp_path, model="mock")
    assert caps["cli"].startswith("cutscene ")
    assert caps["image_tool"] == "none"
    assert caps["plates"] in ("chrome", "pillow")
    assert caps["hdr_route"] in ("none", "zscale", "libplacebo", "scale_vt")
    assert "mcp" not in caps


def test_mcp_list_probe_reports_a_server_that_exits(tmp_path: Path) -> None:
    result = mcp_list_probe(
        [sys.executable, "-c", "import sys; sys.exit(3)"], cwd=tmp_path, timeout_s=10
    )
    assert result.startswith("failed")


def test_ping_analysis_on_a_transcript(tmp_path: Path) -> None:
    lines = [
        {
            "type": "assistant",
            "message": {
                "id": "m1",
                "content": [{"type": "tool_use", "id": "a", "name": "ToolSearch", "input": {}}],
                "usage": {
                    "input_tokens": 100,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
        {
            "type": "assistant",
            "message": {
                "id": "m2",
                "content": [
                    {"type": "tool_use", "id": "b", "name": "mcp__cutscene__probe", "input": {}}
                ],
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
        {
            "type": "assistant",
            "message": {
                "id": "m3",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "c",
                        "name": "Bash",
                        "input": {"command": "cat control.json"},
                    }
                ],
                "usage": {
                    "input_tokens": 1300,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
        {
            "type": "assistant",
            "message": {
                "id": "m4",
                "content": [{"type": "text", "text": "file_000.txt"}],
                "usage": {
                    "input_tokens": 2400,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
    ]
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    assert [size for size, _ in request_inputs(transcript)] == [100, 200, 1300, 2400]
    assert tool_search_first(transcript) is True
    passed, ratio = result_once(transcript, tool_marker="probe", control_marker="Bash")
    assert passed is True and ratio == 1.0

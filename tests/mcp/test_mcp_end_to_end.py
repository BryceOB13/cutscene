"""End to end over stdio: one MCP client session runs the whole edit loop on the generated set.

The session starts ``cutscene mcp`` as a subprocess, lists the tools under the
token ceiling, then calls probe, contact_sheet, validate_edl, a draft render,
a final render, run_checks on the final and an SRT export, each through the
official SDK client. Every result must be ``ok`` and within its budget.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import anyio
import pytest
from _mcp_support import client, copy_project, list_bytes, write_launcher

from cutscene.tokens import json_tokens
from cutscene.tools.table import CORE_TOOLS_BUDGET

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def _envelope(result: Any) -> dict[str, Any]:
    assert result.content and result.content[0].type == "text"
    body = json.loads(result.content[0].text)
    assert isinstance(body, dict)
    return body


def test_one_session_runs_the_whole_loop(
    synth_set: Any, tmp_path: Path, subprocess_env: dict[str, str]
) -> None:
    if os.environ.get("CI"):
        importlib.import_module("tiktoken")
    else:
        pytest.importorskip("tiktoken", reason="sizes are counted with tiktoken")
    profiles = importlib.import_module("cutscene.profiles")
    launcher = write_launcher(tmp_path / "launcher")
    project = copy_project(synth_set.root, tmp_path / "project")
    shutil.copyfile(REPO_ROOT / "examples" / "edl" / "talking_head.json", project / "edit.json")
    # The generated set's speech is synthetic: the fixture engine gives its true words.
    (project / "cutscene.toml").write_text(
        '[roots]\nfootage = ["."]\noutput = "out"\n\n[asr]\nengine = "fixture"\n',
        encoding="utf-8",
    )
    env = {k: v for k, v in subprocess_env.items() if k != "CUTSCENE_PROFILE"}
    seen: dict[str, Any] = {}

    async def main() -> None:
        args = ["--config", "cutscene.toml"]
        async with client(launcher, args, cwd=project, env=env) as (session, init):
            seen["server"] = init.serverInfo.name
            tools = (await session.list_tools()).tools
            seen["list_tokens"] = json_tokens(json.loads(list_bytes(tools)))
            seen["names"] = [t.name for t in tools]
            calls = [
                ("probe", {"paths": ["clips"]}),
                ("contact_sheet", {"paths": ["clips/talk.mp4"]}),
                ("validate_edl", {"edl": "edit.json", "spec": {"format": "talking_head"}}),
                ("render", {"edl": "edit.json", "out_dir": "out/e2e"}),
                ("render", {"edl": "edit.json", "out_dir": "out/e2e", "draft": False}),
                ("run_checks", {"out_dir": "out/e2e", "spec": {"format": "talking_head"}}),
                ("export", {"edl": "edit.json", "target": "srt", "out_dir": "out/e2e/srt"}),
            ]
            for name, payload in calls:
                result = await session.call_tool(name, payload)
                body = _envelope(result)
                images = [c for c in result.content if c.type == "image"]
                seen.setdefault("calls", []).append((name, payload, body, len(images)))

    anyio.run(main)

    assert seen["list_tokens"] <= CORE_TOOLS_BUDGET, seen["list_tokens"]
    assert {"probe", "render", "run_checks", "export"} <= set(seen["names"])
    for name, payload, body, images in seen["calls"]:
        assert body["status"] == "ok", (name, json.dumps(body)[:600])
        result = body["result"]
        tokens = json_tokens(body)
        if name == "probe":
            assert tokens <= profiles.budget_for("probe"), tokens
        elif name == "contact_sheet":
            assert images == 1 and tokens <= profiles.budget_for("contact_sheet")
        elif name == "validate_edl":
            assert result["ok"] is True and tokens <= profiles.budget_for("validate_edl")
        elif name == "render":
            assert result["files"] and tokens <= profiles.budget_for("render"), tokens
            assert result["draft"] is payload.get("draft", True)
        elif name == "run_checks":
            assert result["ok"] is True, result.get("problems")
            assert tokens <= profiles.budget_for(
                "run_checks", issues=len(result.get("problems", []))
            )
        elif name == "export":
            assert result["round_trip"] is True and tokens <= profiles.budget_for("export")
    final = project / "out" / "e2e"
    assert any(p.suffix == ".mp4" for p in final.iterdir())
    assert (final / "receipt.json").is_file() and (final / "checks.json").is_file()

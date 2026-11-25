"""``cutscene mcp`` over stdio, driven by the official SDK client (module X1).

Every server here is a subprocess started through the real CLI, on a private
copy of the generated set with the output root inside it. The tests cover the
tool list (its size, its bytes across processes and profiles), both result
modes, refusals, images, parallel calls, progress, cancellation, the handed
budget, the instructions, the prompt and the call log's header line.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from _mcp_support import (
    client,
    copy_project,
    dump_tools,
    fake_profiles_module,
    list_bytes,
    without_timing,
    write_launcher,
)

from cutscene.config import Config, data_dir, explicit_config
from cutscene.mcp import server as srv
from cutscene.tokens import json_tokens
from cutscene.tools.registry import Envelope, ToolContext, call_tool
from cutscene.tools.table import ALL_TOOLS_BUDGET, CORE_TOOLS_BUDGET, TOOL_TABLE

pytest.importorskip("mcp", reason="the MCP server needs the mcp extra")

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE = [row.name for row in TOOL_TABLE if row.core]
ALL = [row.name for row in TOOL_TABLE]

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def _need_tiktoken() -> None:
    if os.environ.get("CI"):
        importlib.import_module("tiktoken")
    else:
        pytest.importorskip("tiktoken", reason="tool-list sizes are counted with tiktoken")


@pytest.fixture(scope="module")
def launcher(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_launcher(tmp_path_factory.mktemp("x1_launcher"))


@pytest.fixture
def profiles(monkeypatch: pytest.MonkeyPatch) -> Any:
    try:
        return importlib.import_module("cutscene.profiles")
    except ImportError:
        module = fake_profiles_module()
        monkeypatch.setitem(sys.modules, "cutscene.profiles", module)
        return module


@pytest.fixture
def project(synth_set: Any, tmp_path: Path) -> Path:
    return copy_project(synth_set.root, tmp_path / "project")


@pytest.fixture
def env(subprocess_env: dict[str, str]) -> dict[str, str]:
    out = dict(subprocess_env)
    out.pop("CUTSCENE_PROFILE", None)
    return out


def _local_config(project: Path) -> Config:
    """The configuration the server builds for ``--no-user-config --root . --out out``."""
    return explicit_config(
        [project], project / "out", base_dir=project, pack_dirs=[data_dir("packs")]
    )


def _args(*extra: str) -> list[str]:
    return ["--no-user-config", "--root", ".", "--out", "out", *extra]


def _text(result: Any) -> str:
    assert result.content and result.content[0].type == "text"
    return str(result.content[0].text)


def _envelope(result: Any) -> dict[str, Any]:
    body = json.loads(_text(result))
    assert isinstance(body, dict)
    return body


def _run(fn: Callable[[], Awaitable[None]]) -> None:
    anyio.run(fn)


# ---------------------------------------------------------------- the list


def test_tool_list_sizes_modes_and_bytes(
    launcher: Path, project: Path, env: dict[str, str]
) -> None:
    servers: dict[str, tuple[list[str], dict[str, str]]] = {
        "seed1": (_args(), {"PYTHONHASHSEED": "1"}),
        "lean": (_args("--profile", "lean"), {"PYTHONHASHSEED": "2"}),
        "max": (_args("--profile", "max"), {"PYTHONHASHSEED": "3"}),
        "structured_core": (_args("--result-mode", "structured"), {}),
        "text_all": (_args("--tools", "all"), {"X1_FAKE_TOOLS": "1"}),
        "structured_all": (
            _args("--tools", "all", "--result-mode", "structured"),
            {"X1_FAKE_TOOLS": "1"},
        ),
    }
    lists: dict[str, list[Any]] = {}

    async def one(key: str) -> None:
        args, extra = servers[key]
        async with client(launcher, args, cwd=project, env=env, extra_env=extra) as (session, _):
            lists[key] = list((await session.list_tools()).tools)

    async def main() -> None:
        async with anyio.create_task_group() as group:
            for key in servers:
                group.start_soon(one, key)

    _run(main)

    assert [t.name for t in lists["seed1"]] == CORE
    assert dump_tools(lists["seed1"]) == srv.listed_tools("core", result_mode="text")
    assert all(t.outputSchema is None for t in lists["seed1"])
    reference = list_bytes(lists["seed1"])
    for key in ("lean", "max"):
        assert list_bytes(lists[key]) == reference, key
    assert dump_tools(lists["structured_core"]) == srv.listed_tools(
        "core", result_mode="structured"
    )
    assert all(t.outputSchema is not None for t in lists["structured_core"])
    assert [t.name for t in lists["text_all"]] == ALL
    assert [t.name for t in lists["structured_all"]] == ALL
    assert len(ALL) == 12

    _need_tiktoken()
    for key in ("seed1", "structured_core"):
        size = json_tokens({"tools": dump_tools(lists[key])})
        assert size <= CORE_TOOLS_BUDGET, (key, size)
    for key in ("text_all", "structured_all"):
        size = json_tokens({"tools": dump_tools(lists[key])})
        assert size <= ALL_TOOLS_BUDGET, (key, size)


def test_core_entries_carry_always_load() -> None:
    for mode in ("text", "structured"):
        for entry in srv.listed_tools("core", result_mode=mode):  # type: ignore[arg-type]
            assert entry.get("_meta") == {"anthropic/alwaysLoad": True}, entry["name"]


# ---------------------------------------------------------------- text mode, end to end


def test_text_mode_calls_images_parallel_progress_and_cancel(
    launcher: Path, project: Path, env: dict[str, str], tmp_path: Path, profiles: Any
) -> None:
    log = tmp_path / "calls.jsonl"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "clip.mp4").write_bytes((project / "clips" / "wide.mp4").read_bytes())
    (project / "link.mp4").symlink_to(outside / "clip.mp4")
    config = _local_config(project)
    local = call_tool("probe", {"paths": ["clips"]}, ToolContext.create(config, surface="test"))
    doc = json.loads((REPO_ROOT / "examples" / "edl" / "talking_head.json").read_text("utf-8"))
    checks: dict[str, Any] = {}

    async def main() -> None:
        from mcp import types

        extra = {"CUTSCENE_CALL_LOG": str(log)}
        async with client(launcher, _args(), cwd=project, env=env, extra_env=extra) as (
            session,
            init,
        ):
            checks["instructions"] = init.instructions
            prompt = await session.get_prompt(
                "edit_from_brief", {"brief": "A 20 s cut of the talk.", "footage": "clips/"}
            )
            checks["prompt"] = prompt.messages[0].content.text
            checks["list"] = (await session.list_tools()).tools

            probe = await session.call_tool("probe", {"paths": ["clips"]})
            checks["probe"] = probe
            checks["refused"] = await session.call_tool("probe", {"paths": [str(outside)]})
            checks["link"] = await session.call_tool("probe", {"paths": ["link.mp4"]})
            checks["sheet"] = await session.call_tool(
                "contact_sheet", {"paths": ["clips/talk.mp4"]}
            )

            batch = [
                ("probe", {"paths": ["clips"]}),
                ("transcribe", {"paths": ["clips/talk.mp4"], "engine": "fixture"}),
                ("beat_grid", {"track": "audio/music.wav"}),
                ("contact_sheet", {"paths": ["clips/wide.mp4"]}),
            ]
            rounds: list[list[dict[str, Any]]] = []
            for _ in range(2):
                found: dict[int, dict[str, Any]] = {}

                async def one(
                    i: int, name: str, payload: dict[str, Any], into: dict[int, dict[str, Any]]
                ) -> None:
                    into[i] = _envelope(await session.call_tool(name, payload))

                async with anyio.create_task_group() as group:
                    for i, (name, payload) in enumerate(batch):
                        group.start_soon(one, i, name, payload, found)
                rounds.append([found[i] for i in range(len(batch))])
            checks["rounds"] = rounds

            notes: list[float] = []

            async def on_progress(done: float, total: float | None, message: str | None) -> None:
                notes.append(done)

            started = time.monotonic()
            render = await session.call_tool(
                "render",
                {"edl": doc, "out_dir": "out/th"},
                progress_callback=on_progress,
            )
            checks["render"] = (render, time.monotonic() - started, list(notes))

            cancel_id = session._request_id
            sent: list[bool] = []

            async def cancel_on_progress(
                done: float, total: float | None, message: str | None
            ) -> None:
                if sent:
                    return
                sent.append(True)
                await session.send_notification(
                    types.ClientNotification(
                        types.CancelledNotification(
                            params=types.CancelledNotificationParams(
                                requestId=cancel_id, reason="test"
                            )
                        )
                    )
                )

            checks["cancel"] = await session.call_tool(
                "render",
                {"edl": doc, "out_dir": "out/th_final", "draft": False},
                progress_callback=cancel_on_progress,
            )
            checks["cancel_sent"] = bool(sent)

    _run(main)

    # Instructions and prompt.
    instructions = checks["instructions"]
    assert instructions == profiles.server_instructions("quality_max")
    assert "quality" in instructions
    assert checks["prompt"].startswith(profiles.guide("quality_max").rstrip("\n"))
    assert checks["prompt"].endswith("Footage: clips/\n")

    # The list in text mode has no output schemas.
    assert all(t.outputSchema is None for t in checks["list"])

    # probe: one text block whose JSON is call_tool's compact envelope.
    probe = checks["probe"]
    assert probe.isError is False
    assert probe.structuredContent is None
    assert len(probe.content) == 1
    assert without_timing(_envelope(probe)) == without_timing(local.to_compact_dict())

    # Refusals: outside the roots, and a link inside a root that points outside.
    for key in ("refused", "link"):
        reply = checks[key]
        assert reply.isError is True, key
        body = _envelope(reply)
        assert body["status"] == "refused", body
        assert body["error"]["code"] == "path_outside_roots"
        assert body["error"]["message"] and body["error"]["fix"]

    # contact_sheet: one image content item.
    sheet = checks["sheet"]
    assert sheet.isError is False
    assert [c.type for c in sheet.content] == ["text", "image"]
    assert sheet.content[1].mimeType == "image/png"

    # Read-only calls sent together, twice, give the same results.
    first, second = checks["rounds"]
    assert all(e["status"] == "ok" for e in first), [e.get("error") for e in first]
    assert [without_timing(e) for e in first] == [without_timing(e) for e in second]

    # A draft render returns within 30 s with at least one progress notification.
    render, seconds, notes = checks["render"]
    assert render.isError is False, _text(render)[:600]
    assert seconds < 30.0, seconds
    assert len(notes) >= 1
    assert notes == sorted(notes) and len(set(notes)) == len(notes)

    # A cancelled render stops and returns error with code cancelled.
    assert checks["cancel_sent"]
    cancel = checks["cancel"]
    assert cancel.isError is True
    body = _envelope(cancel)
    assert body["status"] == "error" and body["error"]["code"] == "cancelled", body
    assert not (project / "out" / "th_final" / "receipt.json").exists()

    # The call log starts with the header that gives the list's size.
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    listed = srv.listed_tools("core", result_mode="text")
    assert lines[0] == {
        "tool": "tools/list",
        "surface": "mcp",
        "profile": "quality_max",
        "result_mode": "text",
        "tools": len(listed),
        "list_tokens": json_tokens({"tools": listed}),
    }
    assert all(line["surface"] == "mcp" for line in lines[1:])
    assert any(line["tool"] == "render" for line in lines[1:])


def test_instructions_fit_150_tokens(profiles: Any) -> None:
    _need_tiktoken()
    from cutscene.tokens import count_tokens

    for profile in ("token_min", "quality_max", "token_max"):
        assert count_tokens(profiles.server_instructions(profile)) <= 150


# ---------------------------------------------------------------- structured mode, no roots, handed budget


def test_structured_mode_no_roots_and_handed_budget(
    launcher: Path, project: Path, env: dict[str, str], tmp_path: Path
) -> None:
    config = _local_config(project)
    ctx = ToolContext.create(config, surface="test")
    local_ok = call_tool("probe", {"paths": ["clips"]}, ctx)
    local_refused = call_tool("probe", {"paths": ["/"]}, ctx)
    empty = tmp_path / "bare"
    empty.mkdir()
    found: dict[str, Any] = {}

    async def structured() -> None:
        args = _args("--result-mode", "structured")
        async with client(launcher, args, cwd=project, env=env) as (session, _):
            found["ok"] = await session.call_tool("probe", {"paths": ["clips"]})
            found["refused"] = await session.call_tool("probe", {"paths": ["/"]})

    async def no_roots() -> None:
        args = ["--no-user-config", "--out", str(tmp_path / "out2")]
        async with client(launcher, args, cwd=empty, env=env) as (session, _):
            replies = {}
            for name, payload in (
                ("probe", {"paths": ["clip.mp4"]}),
                ("transcribe", {"paths": ["clip.mp4"]}),
                ("contact_sheet", {"paths": ["clip.mp4"]}),
                ("beat_grid", {"track": "music.wav"}),
                ("validate_edl", {"edl": "edl.json"}),
            ):
                replies[name] = await session.call_tool(name, payload)
            found["no_roots"] = replies

    async def handed() -> None:
        async with client(launcher, _args("--handed-budget", "2000"), cwd=project, env=env) as (
            session,
            _,
        ):
            seen = []
            for _ in range(24):
                reply = await session.call_tool("probe", {"paths": ["clips"]})
                seen.append(_text(reply))
                if "spent" in seen[-1]:
                    break
            found["handed"] = seen

    async def main() -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(structured)
            group.start_soon(no_roots)
            group.start_soon(handed)

    _run(main)

    ok = found["ok"]
    assert ok.isError is False
    assert without_timing(ok.structuredContent) == without_timing(local_ok.to_compact_dict())
    shown = Envelope.model_validate(ok.structuredContent)
    assert _text(ok) == shown.one_line("probe")
    assert len(_text(ok)) <= 240

    refused = found["refused"]
    assert refused.isError is True
    assert refused.structuredContent["status"] == "refused"
    error = json.loads(_text(refused))
    expected = local_refused.to_compact_dict()["error"]
    assert error["code"] == expected["code"] == "path_outside_roots"
    assert error["message"] == expected["message"]
    assert error["fix"] == expected["fix"]

    for name, reply in found["no_roots"].items():
        body = _envelope(reply)
        assert reply.isError is True, name
        assert body["status"] == "refused", (name, body)
        assert body["error"]["code"] == "no_roots", (name, body)
        assert "--root" in body["error"]["fix"], name

    seen = [json.loads(text) for text in found["handed"]]
    warned = [e for e in seen if any(w.startswith("handed ") for w in e.get("warnings", []))]
    spent = [e for e in seen if any("spent" in w for w in e.get("warnings", []))]
    assert warned, "no result carried the budget line before the budget was spent"
    assert spent, "the budget was never spent"
    first_warned = seen.index(warned[0])
    first_spent = seen.index(spent[0])
    assert first_warned < first_spent
    for envelope in warned:
        line = next(w for w in envelope["warnings"] if w.startswith("handed "))
        handed_count = int(line.split()[1].replace(",", ""))
        assert 1600 <= handed_count <= 2000, line
    small = spent[0]
    _need_tiktoken()
    assert json_tokens(small) <= 150
    assert set(small.get("result", {})) <= set(srv.HANDED_KEEP)
    assert "budget" in small["warnings"][0]

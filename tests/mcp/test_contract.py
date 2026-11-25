"""The MCP server's public functions in one process: the list, replies, the handed budget, resources and the prompt.

The stdio tests in ``test_server.py`` run the same code through a real client;
these tests pin each rule on its own and run in a few seconds.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from _mcp_support import fake_profiles_module

from cutscene.config import Config, data_dir, explicit_config
from cutscene.errors import InvalidInput, NotFound, PathRefused, Refused
from cutscene.mcp import server as srv
from cutscene.tokens import count_tokens, estimate_tokens, json_tokens
from cutscene.tools.registry import Envelope, ErrorInfo, call_tool, list_tools, mcp_tools
from cutscene.tools.table import DEFAULT_MCP_LIST, TOOL_TABLE

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE = [row.name for row in TOOL_TABLE if row.core]


@pytest.fixture(autouse=True)
def profiles(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The real profiles module, or the stand-in for this test only."""
    try:
        return importlib.import_module("cutscene.profiles")
    except ImportError:
        module = fake_profiles_module()
        monkeypatch.setitem(sys.modules, "cutscene.profiles", module)
        return module


def _profiled(config: Config, profile: str, monkeypatch: pytest.MonkeyPatch) -> Config:
    """``config`` under ``profile``, through the config field when it exists, else the environment."""
    monkeypatch.setenv("CUTSCENE_PROFILE", profile)
    return srv._with_profile(config, srv.canonical_profile(profile))


@pytest.fixture
def config(tmp_path: Path) -> Config:
    root = tmp_path / "project"
    root.mkdir()
    return explicit_config([root], root / "out", base_dir=root, env={})


def _ns(**values: Any) -> argparse.Namespace:
    defaults: dict[str, Any] = {
        "root": [],
        "out": None,
        "tools": DEFAULT_MCP_LIST,
        "profile": None,
        "result_mode": "text",
        "handed_budget": None,
        "no_user_config": True,
        "config": None,
    }
    defaults.update(values)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------- the list


def test_listed_tools_follow_the_registry_in_both_modes() -> None:
    loaded = list_tools()
    for tools in ("core", "all"):
        structured = srv.listed_tools(tools, result_mode="structured")
        assert structured == mcp_tools(loaded, core_only=tools == "core")
        text = srv.listed_tools(tools, result_mode="text")
        assert [{k: v for k, v in e.items() if k != "outputSchema"} for e in structured] == text
        assert all("outputSchema" not in e for e in text)
        core = {row.name for row in TOOL_TABLE if row.core}
        assert all("outputSchema" in e for e in structured if e["name"] in core)
    core = [e["name"] for e in srv.listed_tools("core", result_mode="text")]
    assert core == [n for n in CORE if any(spec.name == n for spec in loaded)]
    names = [e["name"] for e in srv.listed_tools("all", result_mode="text")]
    assert names == [spec.name for spec in loaded]
    assert names == [row.name for row in TOOL_TABLE if row.name in names]


def test_listed_tools_refuse_unknown_choices() -> None:
    with pytest.raises(InvalidInput):
        srv.listed_tools("some", result_mode="text")  # type: ignore[arg-type]
    with pytest.raises(InvalidInput):
        srv.listed_tools("core", result_mode="both")  # type: ignore[arg-type]


def test_default_list_is_the_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUTSCENE_CALL_LOG", raising=False)
    assert DEFAULT_MCP_LIST == "core"
    state = srv.server_state(srv.build_server(explicit_config(env={})))
    assert state.tools == "core"
    assert state.result_mode == "text"


# ---------------------------------------------------------------- build_server


def test_build_server_sets_instructions_header_and_packs(
    config: Config, tmp_path: Path, profiles: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUTSCENE_PROFILE", raising=False)
    log = tmp_path / "calls.jsonl"
    server = srv.build_server(config, call_log=log)
    state = srv.server_state(server)
    assert server.instructions == profiles.server_instructions(state.profile)
    assert state.profile == "quality_max"
    assert data_dir("packs") in state.config.pack_dirs
    header = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert header == {
        "tool": "tools/list",
        "surface": "mcp",
        "profile": "quality_max",
        "result_mode": "text",
        "tools": len(state.listed),
        "list_tokens": json_tokens({"tools": state.listed}),
    }


def test_instructions_name_the_profile_and_fit_150_tokens(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tiktoken")
    for name in ("lean", "quality", "max"):
        profile = srv.canonical_profile(name)
        server = srv.build_server(_profiled(config, name, monkeypatch))
        text = server.instructions
        assert isinstance(text, str)
        assert count_tokens(text) <= 150
        assert name in text or profile in text


def test_build_server_refuses_a_bad_handed_budget(config: Config) -> None:
    with pytest.raises(InvalidInput):
        srv.build_server(config, handed_budget=0)


def test_heavy_packages_are_not_imported_at_start(subprocess_env: dict[str, str]) -> None:
    code = (
        "import sys\n"
        "import cutscene.mcp.server as s\n"
        "assert 'mcp' not in sys.modules, 'mcp imported at module import'\n"
        "from cutscene.config import explicit_config\n"
        "s.build_server(explicit_config(env={}))\n"
        "heavy = [m for m in ('cv2', 'opentimelineio', 'mlx_whisper', 'faster_whisper', 'yt_dlp') if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=subprocess_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == ""


# ---------------------------------------------------------------- profiles


def test_profile_names_map_to_one_canonical_name() -> None:
    assert srv.canonical_profile("lean") == srv.canonical_profile("token_min") == "token_min"
    assert srv.canonical_profile("quality") == "quality_max"
    assert srv.canonical_profile("max") == "token_max"
    with pytest.raises(InvalidInput):
        srv.canonical_profile("cheap")


def test_config_from_args_expands_home_and_sets_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / "footage").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_PROFILE", raising=False)
    config = srv.config_from_args(_ns(root=["~/footage"], out="~/out", profile="lean"), None)
    assert config.footage_roots == ((home / "footage").absolute(),)
    assert config.output_root == (home / "out").absolute()
    assert config.base_dir == tmp_path.absolute()
    if "profile" in type(config).model_fields:
        assert srv.session_profile(config) == "token_min"
    with pytest.raises(InvalidInput):
        srv.config_from_args(_ns(profile="cheap"), None)


def test_without_a_root_every_path_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = srv.config_from_args(_ns(), None)
    assert config.footage_roots == ()
    from cutscene.tools.registry import ToolContext

    ctx = ToolContext.create(config, surface="test")
    envelope = call_tool("probe", {"paths": ["clip.mp4"]}, ctx)
    assert envelope.status == "refused"
    assert envelope.error is not None and envelope.error.code == "no_roots"
    assert "--root" in (envelope.error.fix or "")


# ---------------------------------------------------------------- replies


def _state(config: Config, **kw: Any) -> srv.ServerState:
    return srv.server_state(srv.build_server(config, **kw))


def _ok_envelope() -> Envelope:
    return Envelope(
        status="ok",
        result={"count": 2, "detail": "out/.cache/probe/0123456789abcdef.json", "rows": [[1, 2]]},
        warnings=["one thing"],
        elapsed_ms=12,
    )


def _refused_envelope() -> Envelope:
    return Envelope(
        status="refused",
        error=ErrorInfo(
            code="path_outside_roots",
            message="/elsewhere/clip.mp4 resolves outside the allowed roots",
            fix="use a path inside a footage root, or add the folder with --root",
            details={"path": "/elsewhere/clip.mp4"},
        ),
        elapsed_ms=1,
    )


def test_text_reply_is_one_compact_json_block(config: Config) -> None:
    state = _state(config)
    reply = srv.build_reply("probe", _ok_envelope(), [], state)
    assert reply.structuredContent is None
    assert reply.isError is False
    assert len(reply.content) == 1
    assert reply.content[0].text == json.dumps(
        _ok_envelope().to_compact_dict(), separators=(",", ":"), ensure_ascii=False
    )
    refused = srv.build_reply("probe", _refused_envelope(), [], state)
    assert refused.isError is True
    body = json.loads(refused.content[0].text)
    assert body["status"] == "refused"
    assert body["error"]["code"] == "path_outside_roots"
    assert body["error"]["fix"] == _refused_envelope().error.fix  # type: ignore[union-attr]


def test_structured_reply_holds_the_envelope_and_one_line(config: Config) -> None:
    state = _state(config, result_mode="structured")
    reply = srv.build_reply("probe", _ok_envelope(), [], state)
    assert reply.structuredContent == _ok_envelope().to_compact_dict()
    assert [c.text for c in reply.content] == [_ok_envelope().one_line("probe")]
    refused = srv.build_reply("probe", _refused_envelope(), [], state)
    assert refused.isError is True
    error = json.loads(refused.content[0].text)
    assert error == _refused_envelope().to_compact_dict()["error"]
    assert error["fix"].endswith("--root")


def test_images_are_attached_as_png_blocks(config: Config, tmp_path: Path) -> None:
    from PIL import Image

    png = tmp_path / "sheet.png"
    Image.new("RGB", (56, 28), "white").save(png)
    state = _state(config)
    envelope = Envelope(status="ok", result={"png": str(png), "width": 56, "height": 28})
    reply = srv.build_reply("contact_sheet", envelope, [str(png)], state)
    kinds = [c.type for c in reply.content]
    assert kinds == ["text", "image"]
    assert reply.content[1].mimeType == "image/png"


# ---------------------------------------------------------------- handed budget


def _sized_envelope(tokens: int) -> dict[str, Any]:
    words = " ".join(["frame"] * max(tokens - 20, 1))
    return {"status": "ok", "result": {"total": 3, "detail": "out/d.json", "note": words}}


def test_handed_budget_warns_from_80_percent_and_shrinks_past_it() -> None:
    budget = srv.HandedBudget(2000)
    first, keep = budget.apply(_sized_envelope(1000), 0)
    assert keep and "warnings" not in first
    second, keep = budget.apply(_sized_envelope(700), 0)
    assert keep
    assert second["warnings"][-1] == f"handed {budget.total:,} of 2,000 tokens"
    assert budget.total >= 1600
    third, keep = budget.apply(_sized_envelope(600), 0)
    assert keep is False
    assert estimate_tokens(json.dumps(third)) <= 150
    assert third["result"] == {"total": 3, "detail": "out/d.json"}
    assert "spent" in third["warnings"][0]
    fourth, keep = budget.apply(_sized_envelope(30), 0)
    assert keep is False and "spent" in fourth["warnings"][0]


def test_spent_result_keeps_the_error_and_fits_150_tokens() -> None:
    pytest.importorskip("tiktoken")
    budget = srv.HandedBudget(10, total=10)
    long_text = "word " * 400
    envelope = {
        "status": "error",
        "error": {
            "code": "invalid_input",
            "message": long_text,
            "fix": long_text,
            "details": {"issues": [{"path": "/x", "message": long_text}]},
        },
        "elapsed_ms": 3,
    }
    small, keep = budget.apply(envelope, 0)
    assert keep is False
    assert small["error"]["code"] == "invalid_input"
    assert "details" not in small["error"]
    assert json_tokens(small) <= 150
    many_paths = {
        "status": "ok",
        "result": {key: "out/" + "deep/" * 30 + key for key in srv.HANDED_KEEP},
    }
    small, _ = budget.apply(many_paths, 0)
    assert json_tokens(small) <= 150
    assert set(small["result"]) <= set(srv.HANDED_KEEP)


def test_spent_result_fits_150_tokens_when_the_estimate_undercounts() -> None:
    # Hex runs cost more o200k tokens than estimate_tokens counts. Clipping the
    # message and fix to 60 characters left this envelope at 154 tokens.
    pytest.importorskip("tiktoken")
    rng = random.Random(549)
    message = " ".join(f"{rng.getrandbits(24):06x}" for _ in range(40))
    fix = "/".join(f"{rng.getrandbits(32):08x}" for _ in range(30))
    budget = srv.HandedBudget(217_917_240, total=277_202_104, spent=True)
    envelope = {
        "status": "error",
        "result": {},
        "error": {"code": "failed", "message": message, "fix": fix},
        "elapsed_ms": 8_149_237,
    }
    small, keep = budget.apply(envelope, 0)
    assert keep is False
    assert small["error"]["code"] == "failed"
    assert json_tokens(small) <= 150, json_tokens(small)


def test_handed_budget_counts_image_tokens_and_drops_images(config: Config, tmp_path: Path) -> None:
    from PIL import Image

    png = tmp_path / "sheet.png"
    Image.new("RGB", (56, 28), "white").save(png)
    state = _state(config, handed_budget=1000)
    envelope = Envelope(
        status="ok",
        result={
            "png": "out/sheet.png",
            "width": 56,
            "height": 28,
            "image_tokens": {"anthropic": 900},
        },
    )
    first = srv.build_reply("contact_sheet", envelope, [str(png)], state)
    assert [c.type for c in first.content] == ["text", "image"]
    assert state.handed is not None and state.handed.total >= 900
    second = srv.build_reply("contact_sheet", envelope, [str(png)], state)
    assert [c.type for c in second.content] == ["text"]
    assert json.loads(second.content[0].text)["result"] == {"png": "out/sheet.png"}


# ---------------------------------------------------------------- cancels


def test_a_cancel_for_a_call_in_flight_is_routed_to_its_flag(config: Config) -> None:
    from mcp.shared.message import SessionMessage

    from mcp import types

    state = _state(config)

    def message(root: Any) -> SessionMessage:
        return SessionMessage(message=types.JSONRPCMessage(root))

    call = types.JSONRPCRequest(
        jsonrpc="2.0", id=7, method="tools/call", params={"name": "probe", "arguments": {}}
    )
    assert state.intercept(message(call)) is False
    cancel = types.JSONRPCNotification(
        jsonrpc="2.0", method="notifications/cancelled", params={"requestId": 7}
    )
    assert state.intercept(message(cancel)) is True
    assert state.calls.flag(7).is_set()
    other = types.JSONRPCNotification(
        jsonrpc="2.0", method="notifications/cancelled", params={"requestId": 99}
    )
    assert state.intercept(message(other)) is False
    state.calls.finish(7)
    assert state.intercept(message(cancel)) is False


# ---------------------------------------------------------------- resources and prompt


def test_schema_resources_are_the_catalog_documents(config: Config) -> None:
    state = _state(config)
    edl, mime = srv.read_resource_text("cutscene://schema/edl/1", state)
    assert mime == "application/schema+json"
    assert "edl/1" in json.loads(edl)["$id"] or "edl" in json.loads(edl)["$id"]
    style, _ = srv.read_resource_text("cutscene://schema/style/1", state)
    assert json.loads(style)["$id"]
    with pytest.raises(NotFound):
        srv.read_resource_text("cutscene://schema/nothing/1", state)


def test_pack_brief_resource_uses_the_session_profile(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.packs.brief import render_brief
    from cutscene.packs.load import load_pack

    state = _state(_profiled(config, "lean", monkeypatch))
    assert state.profile == "token_min"
    text, mime = srv.read_resource_text("cutscene://packs/example-studio/brief", state)
    assert mime == "text/markdown"
    bundle = load_pack("example-studio", state.config)
    assert text == render_brief(bundle, profile=state.profile).text
    assert text == srv.read_resource_text("cutscene://packs/example-studio/brief", state)[0]
    with pytest.raises(InvalidInput):
        srv.read_resource_text("cutscene://packs/..%2F..%2Fetc/brief", state)


def test_receipt_resource_stays_inside_the_output_root(config: Config, tmp_path: Path) -> None:
    state = _state(config)
    assert config.output_root is not None
    folder = config.output_root / "edit" / "draft"
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text('{"schema": "receipt/1"}\n', encoding="utf-8")
    text, mime = srv.read_resource_text("cutscene://runs/edit/draft/receipt", state)
    assert json.loads(text) == {"schema": "receipt/1"} and mime == "application/json"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "receipt.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Refused):
        srv.read_resource_text("cutscene://runs/../../elsewhere/receipt", state)
    with pytest.raises(NotFound):
        srv.read_resource_text("cutscene://runs/none/receipt", state)
    no_out = _state(explicit_config(config.footage_roots, None, base_dir=config.base_dir, env={}))
    with pytest.raises(PathRefused) as caught:
        srv.read_resource_text("cutscene://runs/edit/draft/receipt", no_out)
    assert caught.value.code == "no_output_root"


def test_prompt_starts_with_the_guide_and_is_stable(profiles: Any) -> None:
    for profile in ("token_min", "quality_max", "token_max"):
        text = srv.prompt_text(
            "edit_from_brief", {"brief": "A 30 s cut.", "footage": "clips/"}, profile
        )
        assert text.startswith(profiles.guide(profile).rstrip("\n"))
        assert text.endswith("A 30 s cut.\n\nFootage: clips/\n")
        assert text == srv.prompt_text(
            "edit_from_brief", {"brief": "A 30 s cut.", "footage": "clips/"}, profile
        )
    with pytest.raises(InvalidInput):
        srv.prompt_text("edit_from_brief", {"brief": "x"}, "quality_max")
    with pytest.raises(NotFound):
        srv.prompt_text("other", {}, "quality_max")


def test_constants_match_the_contract() -> None:
    assert srv.RESOURCES == (
        "cutscene://schema/edl/1",
        "cutscene://schema/style/1",
        "cutscene://packs/{name}/brief",
        "cutscene://runs/{id}/receipt",
    )
    assert srv.PROMPTS == ("edit_from_brief",)
    assert srv.HANDED_KEEP == (
        "ok",
        "passed",
        "failed",
        "total",
        "errors",
        "frames",
        "duration_s",
        "detail",
        "report",
        "plan",
        "packed",
        "png",
        "style",
        "beats",
    )
    assert REPO_ROOT.joinpath("src", "cutscene", "mcp", "server.py").is_file()

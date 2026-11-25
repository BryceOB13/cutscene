"""Tests for the agent adapters (module B1: bench/adapters/). Offline: no CLI is started, no model is called."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from _b1_fixtures import CLAUDE_TRANSCRIPT

from cutscene.bench.adapters import (
    ADAPTERS,
    KICKOFF,
    AgentAdapter,
    get_adapter,
    make_adapter,
)
from cutscene.bench.adapters.claude_code import ClaudeCodeAdapter, claude_settings
from cutscene.bench.adapters.codex import CodexAdapter, rollout_pointer
from cutscene.bench.runner import RunSpec, request_fields
from cutscene.config import data_dir
from cutscene.errors import NotFound, Unavailable


def _spec(harness: str, variant: str = "tooled", **kw: Any) -> RunSpec:
    return RunSpec(
        suite="s",
        task="talking_head",
        model=kw.pop("model", "m"),
        harness=harness,
        variant=variant,
        rep=1,
        footage="synthetic",
        **kw,
    )


def test_every_adapter_is_listed_and_fits_the_protocol() -> None:
    assert sorted(ADAPTERS) == ["auto-editor", "broken", "claude-code", "codex", "mock", "oracle"]
    for name, adapter in ADAPTERS.items():
        assert adapter.name == name
        assert isinstance(adapter, AgentAdapter)
    assert make_adapter("mock") is not ADAPTERS["mock"]
    with pytest.raises(NotFound):
        get_adapter("gemini")


def test_claude_code_command_is_fenced(tmp_path: Path) -> None:
    run = tmp_path / "work" / "runs" / "r1"
    run.mkdir(parents=True)
    (tmp_path / "work" / "runs" / "r0").mkdir()
    (tmp_path / "work" / "logs").mkdir()
    adapter = ClaudeCodeAdapter()
    argv = adapter.command(_spec("claude-code", model="claude-opus-5-5", effort="high"), run)
    assert argv[1:3] == ["-p", KICKOFF]
    for flag in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in argv
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--tools") + 1] == "Bash,Read,Write,Edit,Glob,Grep"
    assert argv[argv.index("--effort") + 1] == "high"
    assert "--mcp-config" not in argv
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert settings == claude_settings(run)
    fence = settings["sandbox"]["filesystem"]
    assert str(data_dir("tasks").resolve()) in fence["denyRead"]
    assert str(run.resolve()) in fence["allowRead"]
    work = (tmp_path / "work").resolve()
    assert (
        str(work / "runs" / "r0") in fence["denyRead"] and str(work / "logs") in fence["denyRead"]
    )
    assert not any(
        str(run.resolve()).startswith(d + "/") or str(run.resolve()) == d for d in fence["denyRead"]
    )
    src = str(Path(__file__).resolve().parents[2] / "src")
    assert not any(src.startswith(d + "/") for d in fence["denyRead"])
    assert "WebFetch" in settings["permissions"]["deny"]
    env = adapter.env(_spec("claude-code"), run)
    assert env["TMPDIR"].startswith(str(run)) and env["CLAUDE_CODE_TMPDIR"] == env["TMPDIR"]
    assert env["PATH"].split(":")[0] == str(run / "bin")
    assert env["CUTSCENE_CALL_LOG"] == str(run / "calls.jsonl")
    assert not any(k.startswith("ANTHROPIC") for k in env if k != "ANTHROPIC_API_KEY")


def test_claude_code_mcp_variant_names_the_server(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / ".mcp-command.json").write_text(
        json.dumps(
            {
                "command": ["/bin/sh", "-c", "x", "cutscene", "mcp"],
                "env": {"CUTSCENE_CALL_LOG": "calls.jsonl"},
            }
        ),
        encoding="utf-8",
    )
    argv = ClaudeCodeAdapter().command(_spec("claude-code", "mcp"), run)
    config = json.loads(argv[argv.index("--mcp-config") + 1])
    assert config["mcpServers"]["cutscene"]["command"] == "/bin/sh"
    assert "mcp__cutscene" in argv[argv.index("--allowedTools") + 1]


def test_claude_logged_out_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = ClaudeCodeAdapter()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(adapter, "binary", lambda: "/bin/echo")
    done = subprocess.CompletedProcess(
        args=[], returncode=0, stdout='{"loggedIn": false, "authMethod": "none"}', stderr=""
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    why = adapter.available()
    assert why is not None and "claude auth login" in why
    monkeypatch.setitem(ADAPTERS, "claude-code", adapter)
    with pytest.raises(Unavailable) as caught:
        get_adapter("claude-code")
    assert "claude auth login" in caught.value.fix  # type: ignore[operator]
    from cutscene.tools.registry import envelope_for_exception

    envelope = envelope_for_exception(caught.value)
    assert (
        envelope.status == "unavailable" and "login" in envelope.to_compact_dict()["error"]["fix"]
    )


def test_claude_usage_counts_each_message_once(tmp_path: Path) -> None:
    adapter = ClaudeCodeAdapter()
    seen = [adapter.usage_so_far(line) for line in CLAUDE_TRANSCRIPT.splitlines()]
    totals = [t.total for t in seen if t is not None]
    assert totals[:4] == [9052, 18485, 18485, 28113]
    assert totals[-1] == 21 + 28000 + 9700 + 115
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(CLAUDE_TRANSCRIPT, encoding="utf-8")
    usage = adapter.parse(transcript, model="claude-opus-5-5", exit_code=0, stderr_text="")
    assert usage.completed and usage.tokens.total == 37836
    assert request_fields(usage) == (4, 9012)
    calls = list(adapter.tool_calls(transcript))
    assert [c.name for c in calls] == ["Read", "Read", "Bash", "Bash"]
    assert calls[2].arguments.startswith("cat out/.cache/probe/")
    assert calls[1].result_tokens > 5


def test_codex_command_keeps_the_rollout_inside_the_run(tmp_path: Path) -> None:
    run = tmp_path / "work" / "runs" / "r1"
    run.mkdir(parents=True)
    adapter = CodexAdapter()
    argv = adapter.command(_spec("codex", model="gpt-6-luna", effort="medium"), run)
    assert argv[1:3] == ["exec", "--json"]
    assert "--ephemeral" not in argv
    assert "--ignore-user-config" in argv and "--skip-git-repo-check" in argv
    assert argv[argv.index("-m") + 1] == "gpt-6-luna"
    assert argv[argv.index("-C") + 1] == str(run.resolve())
    assert argv[-1] == KICKOFF
    assert 'model_reasoning_effort="medium"' in argv
    perms = [a for a in argv if a.startswith("permissions.bench.filesystem=")]
    assert len(perms) == 1 and str(data_dir("tasks").resolve()) in perms[0]
    for feature in ("multi_agent", "image_generation", "browser_use"):
        assert feature in argv
    env = adapter.env(_spec("codex"), run)
    home = Path(env["CODEX_HOME"])
    assert home == run / ".codex" and run in home.parents


def test_codex_usage_and_rollout_merge(tmp_path: Path) -> None:
    adapter = CodexAdapter()
    rollout = tmp_path / "rollout-1.jsonl"
    events = [
        {"type": "session_meta", "payload": {"cli_version": "0.163.0"}},
        {"type": "turn_context", "payload": {"model": "gpt-6-luna"}},
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 9000,
                        "cached_input_tokens": 0,
                        "output_tokens": 300,
                        "reasoning_output_tokens": 100,
                    },
                    "last_token_usage": {
                        "input_tokens": 9000,
                        "cached_input_tokens": 0,
                        "output_tokens": 300,
                    },
                },
                "rate_limits": {"primary": {"used_percent": 4.0, "window_minutes": 10080}},
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 19500,
                        "cached_input_tokens": 8800,
                        "output_tokens": 500,
                        "reasoning_output_tokens": 160,
                    },
                    "last_token_usage": {
                        "input_tokens": 10500,
                        "cached_input_tokens": 8800,
                        "output_tokens": 200,
                    },
                },
                "rate_limits": {"primary": {"used_percent": 5.0, "window_minutes": 10080}},
            },
        },
    ]
    rollout.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    seen = [adapter.usage_so_far(json.dumps(e)) for e in events]
    assert [s.total if s else None for s in seen] == [None, None, 9300, 20000]
    stream = tmp_path / "transcript.jsonl"
    stream.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"type": "thread.started", "thread_id": "t"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": "i1",
                        "type": "command_execution",
                        "command": "ls footage",
                        "aggregated_output": "clips\naudio\n",
                        "exit_code": 0,
                        "status": "completed",
                    },
                },
                {
                    "type": "item.completed",
                    "item": {"id": "i2", "type": "agent_message", "text": "DONE"},
                },
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 19500,
                        "cached_input_tokens": 8800,
                        "output_tokens": 500,
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rollout_pointer(stream).write_text(str(rollout) + "\n", encoding="utf-8")
    usage = adapter.parse(stream, model="gpt-6-luna", exit_code=0, stderr_text="")
    assert usage.completed and usage.final_text == "DONE"
    assert (
        usage.tokens.total == 20000
        and usage.tokens.cache_read == 8800
        and usage.tokens.input == 10700
    )
    assert usage.request_input_tokens == [9000, 10500]
    assert usage.plan_used_percent_delta == 1.0
    calls = list(adapter.tool_calls(stream))
    assert [c.name for c in calls] == ["command_execution"] and calls[0].arguments == "ls footage"


def test_codex_login_link_is_made_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home_codex"
    home.mkdir()
    (home / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(home))
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    adapter = CodexAdapter()
    adapter.prepare(_spec("codex"), run)
    link = run / ".codex" / "auth.json"
    assert link.is_symlink()
    assert adapter.cleanup(run) == []
    assert not link.exists()


def test_mock_and_oracle_commands(tmp_path: Path) -> None:
    mock = make_adapter("mock")
    argv = mock.command(_spec("mock"), tmp_path)
    assert argv[1:3] == ["-m", "cutscene.bench.adapters.mock"] and argv[-1] == str(
        tmp_path.resolve()
    )
    oracle = make_adapter("oracle")
    argv = oracle.command(_spec("oracle"), tmp_path)
    assert argv[3].endswith("tasks/talking_head/solution")
    broken = make_adapter("broken")
    assert broken.command(_spec("broken"), tmp_path)[3].endswith("tasks/talking_head/broken")
    auto = make_adapter("auto-editor")
    if auto.available() is not None:
        assert "pip install auto-editor" in (auto.available() or "")


def test_mock_writes_a_valid_edit_and_scripted_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.bench.adapters import mock as mock_module
    from cutscene.core import edl as e

    clips = tmp_path / "footage" / "clips"
    clips.mkdir(parents=True)
    (clips / "a.mp4").write_bytes(b"")
    (tmp_path / "task.toml").write_text('[spec]\nformat = "talking_head"\n', encoding="utf-8")
    monkeypatch.setenv("CUTSCENE_MOCK_EVENTS", "2")
    monkeypatch.setenv("CUTSCENE_MOCK_TOKENS", "1000")
    assert mock_module.main([str(tmp_path)]) == 0
    doc = e.load_edl(json.loads((tmp_path / "edl.json").read_text(encoding="utf-8")))
    assert doc.sources["a"].path == "footage/clips/a.mp4"
    adapter = make_adapter("mock")
    totals = [adapter.usage_so_far(line) for line in capsys.readouterr().out.splitlines()]
    assert [t.total for t in totals if t is not None] == [1000, 2000, 2000]


def test_the_fence_denies_the_harness_folders_the_runner_names(tmp_path: Path) -> None:
    run = tmp_path / "work" / "runs" / "r1"
    run.mkdir(parents=True)
    sets = tmp_path / "sets"
    (sets / "synthetic").mkdir(parents=True)
    (sets / "synthetic.quality.json").write_text("{}", encoding="utf-8")
    ledgers = tmp_path / "ledgers"
    ledgers.mkdir()
    claude = ClaudeCodeAdapter()
    claude.extra_deny = [str(sets.resolve()), str(ledgers.resolve())]
    argv = claude.command(_spec("claude-code"), run)
    deny = json.loads(argv[argv.index("--settings") + 1])["sandbox"]["filesystem"]["denyRead"]
    assert str(sets.resolve()) in deny and str(ledgers.resolve()) in deny
    codex = CodexAdapter()
    codex.extra_deny = [str(sets.resolve())]
    fs = next(a for a in codex.permission_args(run) if a.startswith("permissions.bench.filesystem"))
    assert json.dumps(str(sets.resolve())) + '="none"' in fs

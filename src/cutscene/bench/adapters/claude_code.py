"""The Claude Code adapter: a headless ``claude -p`` run in stream-json, fenced in.

Isolation, ported from the earlier harness and checked against Claude Code
2.1.301's ``--help``: ``--safe-mode`` (no CLAUDE.md, skills, plugins, hooks or
configured MCP servers; ``--bare`` instead when an API key is used),
``--strict-mcp-config``, ``--tools`` limited to Bash, Read, Write, Edit, Glob
and Grep (no subagents, no web), ``--permission-prompts none`` (prompts are
denied, never answered), ``--no-session-persistence``, and a ``--settings``
object that turns on the Bash sandbox with read fences: the user's home
folders, external drives, cutscene's checkout (tasks with their solutions
included) and the work root (the harness logs and the other runs) are denied;
the run folder, this Python and cutscene's source are opened again. The mcp
variant adds ``--mcp-config`` for ``cutscene mcp`` with the run's own roots.

Turns are not capped by the CLI (2.1.301 does not list ``--max-turns``); the
runner counts tool calls the same way for both CLIs and stops the process
group itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.config import data_dir
from cutscene.schemas.cost import TokenCounts, Usage
from cutscene.tokens import estimate_tokens

from . import KICKOFF, ToolCallInfo, child_env, find_binary, first_line, read_events

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = [
    "CLAUDE_TOOLS",
    "ClaudeCodeAdapter",
    "ClaudeStreamUsage",
    "claude_settings",
    "claude_tool_calls",
]

CLAUDE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
"""The tools a Claude contestant gets: no subagents, no web."""


class ClaudeStreamUsage:
    """Cumulative usage of a stream-json transcript, line by line, with each message id counted once."""

    def __init__(self) -> None:
        self._by_message: dict[str, dict[str, int]] = {}
        self._final: TokenCounts | None = None

    @staticmethod
    def _counts(usage: dict[str, Any]) -> dict[str, int]:
        cc = usage.get("cache_creation") or {}
        short = int(cc.get("ephemeral_5m_input_tokens") or 0) if isinstance(cc, dict) else 0
        long_ = int(cc.get("ephemeral_1h_input_tokens") or 0) if isinstance(cc, dict) else 0
        write = int(usage.get("cache_creation_input_tokens") or 0) or (short + long_)
        return {
            "input": int(usage.get("input_tokens") or 0),
            "cache_read": int(usage.get("cache_read_input_tokens") or 0),
            "cache_write": write,
            "output": int(usage.get("output_tokens") or 0),
        }

    def feed(self, line: str) -> TokenCounts | None:
        text = line.strip()
        if not text.startswith("{"):
            return None
        try:
            ev = json.loads(text)
        except ValueError:
            return None
        if not isinstance(ev, dict):
            return None
        if ev.get("type") == "result" and isinstance(ev.get("usage"), dict):
            c = self._counts(ev["usage"])
            self._final = TokenCounts(**c)
            return self._final
        if ev.get("type") != "assistant":
            return None
        msg = ev.get("message") or {}
        usage = msg.get("usage")
        if not isinstance(usage, dict):
            return None
        key = str(msg.get("id") or f"row{len(self._by_message)}")
        counts = self._counts(usage)
        old = self._by_message.get(key)
        if old is not None:
            counts = {k: max(old[k], counts[k]) for k in counts}
        self._by_message[key] = counts
        total = {
            k: sum(m[k] for m in self._by_message.values())
            for k in ("input", "cache_read", "cache_write", "output")
        }
        return TokenCounts(**total)


def claude_tool_calls(transcript: Path) -> Iterator[ToolCallInfo]:
    """Tool calls of a stream-json transcript, each with the tokens of the result the agent read."""
    calls: dict[str, ToolCallInfo] = {}
    order: list[str] = []
    for ev in read_events(transcript):
        msg = ev.get("message") or {}
        if ev.get("type") == "assistant":
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    inp = block.get("input") or {}
                    args = (
                        inp.get("command")
                        if isinstance(inp, dict) and isinstance(inp.get("command"), str)
                        else None
                    )
                    text = (
                        args
                        if args is not None
                        else json.dumps(inp, sort_keys=True, separators=(",", ":"))
                    )
                    key = str(block.get("id") or f"call{len(order)}")
                    calls[key] = ToolCallInfo(name=str(block.get("name") or ""), arguments=text)
                    order.append(key)
        elif ev.get("type") == "user":
            content = msg.get("content")
            for block in content if isinstance(content, list) else []:
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    continue
                key = str(block.get("tool_use_id") or "")
                if key not in calls:
                    continue
                body = block.get("content")
                parts = (
                    body if isinstance(body, list) else [{"type": "text", "text": str(body or "")}]
                )
                text = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
                calls[key] = calls[key].model_copy(update={"result_tokens": estimate_tokens(text)})
    for key in order:
        yield calls[key]


def _is_within(path: str, parent: str) -> bool:
    return (path.rstrip(os.sep) + os.sep).startswith(parent.rstrip(os.sep) + os.sep)


def _read_rules(deny: list[str], allow: list[str], depth: int = 7) -> list[str]:
    """Read() deny rules. A deny rule beats every allow rule, so a denied folder holding an allowed one is denied entry by entry."""
    rules: list[str] = []
    done: set[str] = set()

    def add(p: str) -> None:
        if p in done:
            return
        done.add(p)
        tail = "" if os.path.isfile(p) else "/**"
        rules.append(f"Read(/{p.strip('/')}{tail})")

    def walk(p: str, left: int) -> None:
        if any(a == p or _is_within(p, a) for a in allow):
            return
        if not any(_is_within(a, p) for a in allow):
            add(p)
            return
        if left <= 0:
            return
        try:
            names = sorted(os.listdir(p))
        except OSError:
            return
        for n in names:
            walk(os.path.join(p, n), left - 1)

    for d in deny:
        walk(d, depth)
    return rules


def _expand(deny: list[str], allow: list[str], depth: int = 8) -> list[str]:
    """Deny entries with no allowed path below them.

    A sandbox that denies a folder also denies looking through it, so a
    denied folder that holds an allowed one (the checkout holds cutscene's
    source and this Python; the work root holds the run folder) is replaced
    by its entries, one level at a time, leaving the chain of folders down to
    each allowed path readable and everything beside that chain denied.
    Entries made after the run starts are not covered.
    """
    out: list[str] = []

    def walk(p: str, left: int) -> None:
        if any(a == p or _is_within(p, a) for a in allow):
            return
        if not any(_is_within(a, p) for a in allow) or left <= 0:
            if p not in out:
                out.append(p)
            return
        try:
            names = sorted(os.listdir(p))
        except OSError:
            return
        for name in names:
            walk(os.path.join(p, name), left - 1)

    for d in deny:
        walk(d, depth)
    return out


def fence_lists(run_dir: Path, extra_deny: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """(deny_read, allow_read) for a run: real paths, deduplicated, in a fixed order.

    Denied: the person's home folders that hold files (Desktop, Documents,
    Downloads, Movies, Music, Pictures, iCloud Drive), external volumes,
    cutscene's checkout (its ``tasks/`` hold the solutions), and the work
    root (the harness logs and the other runs). Allowed: the run folder,
    this Python, cutscene's source, its shipped packs, prices and schema
    files, and Claude Code's scratch folder for the run. ``extra_deny`` adds
    the harness folders the runner knows: the sets folder (its quality maps),
    the original set and the ledger's folder. A denied folder that holds an
    allowed path is denied entry by entry (:func:`_expand`), so the allowed
    paths stay reachable.
    """
    home = Path.home()
    deny = [
        home / n
        for n in (
            "Desktop",
            "Documents",
            "Downloads",
            "Movies",
            "Music",
            "Pictures",
            "Library/Mobile Documents",
        )
    ]
    deny += [Path("/Volumes")]
    tasks = data_dir("tasks").resolve()
    deny += [tasks.parent, tasks]
    run = Path(run_dir).resolve()
    work_root = run.parent.parent
    deny += [work_root, *(Path(p) for p in extra_deny)]
    allow = [
        run,
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(__file__).resolve().parents[3],
        *[data_dir(name).resolve() for name in ("packs", "prices", "schema")],
    ]
    slug_name = "".join(c if c.isalnum() else "-" for c in str(run))
    allow.append(Path(f"/private/tmp/claude-{os.getuid()}/{slug_name}"))
    out_allow: list[str] = []
    for p in allow:
        real = os.path.realpath(str(p))
        if real not in out_allow:
            out_allow.append(real)
    raw: list[str] = []
    for p in deny:
        real = os.path.realpath(str(p))
        if real not in raw:
            raw.append(real)
    return _expand(raw, out_allow), out_allow


def claude_settings(run_dir: Path, extra_deny: Sequence[str] = ()) -> dict[str, Any]:
    """The ``--settings`` object: the Bash sandbox with read fences, Read() deny rules, no web tools."""
    deny, allow = fence_lists(run_dir, extra_deny)
    return {
        "sandbox": {
            "enabled": True,
            "allowUnsandboxedCommands": False,
            "failIfUnavailable": True,
            "filesystem": {"denyRead": deny, "allowRead": allow},
        },
        "permissions": {"deny": _read_rules(deny, allow) + ["WebFetch", "WebSearch"]},
    }


def mcp_spec(run_dir: Path) -> dict[str, Any] | None:
    """The MCP server the runner wrote for an mcp-variant run (``.mcp-command.json``), or None."""
    path = Path(run_dir) / ".mcp-command.json"
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


class ClaudeCodeAdapter:
    """Claude Code, headless, in stream-json."""

    name = "claude-code"
    image_tool = "Read"
    kickoff = KICKOFF

    def __init__(self) -> None:
        self._usage = ClaudeStreamUsage()
        self.extra_deny: list[str] = []
        """Harness folders the runner adds to the read fence before it asks for the command."""

    def binary(self) -> str | None:
        return find_binary("claude")

    def _api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def available(self) -> str | None:
        exe = self.binary()
        if exe is None:
            return "the claude command is not installed (npm install -g @anthropic-ai/claude-code)"
        if self._api_key():
            return None
        try:
            done = subprocess.run(
                [exe, "auth", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
                env=child_env(Path(os.environ.get("TMPDIR", "/tmp")))
                | {"PATH": os.environ.get("PATH", "")},
            )
            data = json.loads(done.stdout or "{}")
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return "claude auth status did not answer; run claude auth status to see why"
        if not data.get("loggedIn"):
            return "Claude Code is not logged in: run claude auth login (or set ANTHROPIC_API_KEY)"
        return None

    def version(self) -> str | None:
        exe = self.binary()
        return first_line([exe, "--version"]) if exe else None

    def command(self, run: RunSpec, run_dir: Path) -> list[str]:
        exe = self.binary() or "claude"
        tools = CLAUDE_TOOLS
        argv = [
            exe,
            "-p",
            self.kickoff,
            "--model",
            run.model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "acceptEdits",
            "--permission-prompts",
            "none",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--tools",
            tools,
        ]
        allowed = tools
        spec = mcp_spec(run_dir) if run.variant == "mcp" else None
        if spec is not None:
            allowed += ",mcp__cutscene"
        argv += ["--allowedTools", allowed]
        argv.append("--bare" if self._api_key() else "--safe-mode")
        argv += [
            "--settings",
            json.dumps(claude_settings(run_dir, self.extra_deny), separators=(",", ":")),
        ]
        if run.effort:
            argv += ["--effort", run.effort]
        if spec is not None:
            server = {
                "type": "stdio",
                "command": spec["command"][0],
                "args": spec["command"][1:],
                "env": spec.get("env", {}),
            }
            argv += [
                "--mcp-config",
                json.dumps({"mcpServers": {"cutscene": server}}, separators=(",", ":")),
            ]
        return argv

    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]:
        extra = (str(Path(run_dir) / "bin"),) if run.variant == "tooled" else ()
        env = child_env(run_dir, extra_path=extra, call_log=run.variant == "tooled")
        env["CLAUDE_CODE_TMPDIR"] = env["TMPDIR"]
        if self._api_key():
            env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
        return env

    def parse(
        self, transcript: Path, *, model: str | None, exit_code: int | None, stderr_text: str
    ) -> Usage:
        from cutscene.cost.usage import parse_transcript

        return parse_transcript(
            transcript, "claude-code", model=model, exit_code=exit_code, stderr_text=stderr_text
        )

    def usage_so_far(self, line: str) -> TokenCounts | None:
        return self._usage.feed(line)

    def tool_calls(self, transcript: Path) -> Iterator[ToolCallInfo]:
        return claude_tool_calls(transcript)

"""Agent adapters for the benchmark runner.

Module B1 (docs/internals/contracts.md section 8). One interface for every contestant: build
the command line and environment of a headless run, parse its transcript into
a :class:`cutscene.schemas.cost.Usage` (through M9's parsers), report usage as
the transcript streams so the runner can hold a token budget, and list the
tool calls for the read-back count.

Adapters: ``claude-code`` and ``codex`` (the two agent CLIs), and four that
need no API key, so the whole loop runs offline: ``oracle`` (copies the task's
solution), ``broken`` (copies the negative control), ``mock`` (writes a fixed
edit and emits a scripted stream of usage events) and ``auto-editor`` (the
non-LLM baseline on cleanup tasks, when it is installed).

``ADAPTERS`` holds one instance of each for lookups. The runner takes a fresh
instance per run (:func:`make_adapter`), because ``usage_so_far`` keeps the
state of one transcript.

Optional hooks an adapter may define, which the runner calls when present:
``prepare(run, run_dir)`` before the start, ``cleanup(run_dir)`` after the
exit, ``usage_files(run_dir)`` for extra files to watch for usage while the
run goes (Codex's rollout file), ``renders_itself`` (True when the agent's
own files are the deliverable whatever the variant) and ``image_tool``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import Field

from cutscene.errors import NotFound, Unavailable
from cutscene.schemas.base import Model
from cutscene.schemas.cost import TokenCounts, Usage

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = [
    "ADAPTERS",
    "ENV_KEEP",
    "KICKOFF",
    "AgentAdapter",
    "ToolCallInfo",
    "child_env",
    "get_adapter",
    "make_adapter",
    "read_events",
]

KICKOFF = (
    "You are the editor on this job. Read instruction.md in the current folder and do the job end to end. "
    "Nobody is available to answer questions. When you are done, reply DONE and one paragraph on what you "
    "made and what you are unsure about."
)
"""The one prompt every agent CLI is started with. The brief itself is in instruction.md."""

ENV_KEEP = (
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SHELL",
    "TERM",
    "__CF_USER_TEXT_ENCODING",
)
"""Environment variables a contestant inherits. Everything else is built, never copied (no API keys leak in)."""

SYSTEM_PATH = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")


class ToolCallInfo(Model):
    """One tool call an agent made, as the read-back count needs it."""

    name: str = Field(
        description="Tool name: Bash, Read, an MCP tool, command_execution, file_change."
    )
    arguments: str = Field(
        description="The call's arguments as one string: a command line or compact JSON."
    )
    result_tokens: int = Field(
        default=0, ge=0, description="Estimated tokens of the result the agent read."
    )


@runtime_checkable
class AgentAdapter(Protocol):
    """What the runner needs from a contestant."""

    name: str

    def available(self) -> str | None:
        """None when it can run on this machine, else why not."""
        ...

    def version(self) -> str | None:
        """The CLI's version, when it reports one."""
        ...

    def command(self, run: RunSpec, run_dir: Path) -> list[str]:
        """The argument list of the headless run, started with ``run_dir`` as its working folder."""
        ...

    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]:
        """The whole environment of the run."""
        ...

    def parse(
        self, transcript: Path, *, model: str | None, exit_code: int | None, stderr_text: str
    ) -> Usage:
        """Tokens by type, turns, tool calls, the final text and any outage."""
        ...

    def usage_so_far(self, line: str) -> TokenCounts | None:
        """Cumulative usage after this transcript line; None when the line carries none."""
        ...

    def tool_calls(self, transcript: Path) -> Iterator[ToolCallInfo]:
        """Every tool call in order."""
        ...


def read_events(path: Path) -> Iterator[dict[str, Any]]:
    """The JSON objects of a JSON-lines file, one per line; other lines are skipped. A missing file yields nothing."""
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if not text.startswith("{"):
                    continue
                try:
                    value = json.loads(text)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    yield value
    except OSError:
        return


def child_env(
    run_dir: Path, *, extra_path: tuple[str, ...] = (), call_log: bool = False
) -> dict[str, str]:
    """A contestant's environment: the kept variables, a fixed PATH and a private temp folder in the run folder."""
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    env.setdefault("LANG", "en_US.UTF-8")
    env["PATH"] = os.pathsep.join([*extra_path, *SYSTEM_PATH])
    tmp = Path(run_dir) / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    if call_log:
        env["CUTSCENE_CALL_LOG"] = str(Path(run_dir) / "calls.jsonl")
    return env


def find_binary(name: str) -> str | None:
    """A CLI on PATH, else in ``~/.local/bin``, else None."""
    found = shutil.which(name)
    if found:
        return found
    local = Path.home() / ".local" / "bin" / name
    return str(local) if local.exists() else None


def first_line(argv: list[str], *, timeout_s: float = 20.0) -> str | None:
    """The first line a command prints, or None when it fails."""
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout_s, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (done.stdout or done.stderr or "").strip()
    if done.returncode != 0 or not text:
        return None
    return text.splitlines()[0].strip()


def python_command(module: str, *args: str) -> list[str]:
    """This interpreter running one of cutscene's modules."""
    return [sys.executable, "-m", module, *args]


def module_env(run_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a harness-side helper process (oracle, broken, mock, auto-editor): imports cutscene's source tree."""
    env = child_env(run_dir)
    src = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = src
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), *SYSTEM_PATH])
    if extra:
        env.update(extra)
    return env


def _registry() -> dict[str, AgentAdapter]:
    from .auto_editor import AutoEditorAdapter
    from .broken import BrokenAdapter
    from .claude_code import ClaudeCodeAdapter
    from .codex import CodexAdapter
    from .mock import MockAdapter
    from .oracle import OracleAdapter

    items: list[AgentAdapter] = [
        ClaudeCodeAdapter(),
        CodexAdapter(),
        OracleAdapter(),
        BrokenAdapter(),
        MockAdapter(),
        AutoEditorAdapter(),
    ]
    return {a.name: a for a in items}


class _Adapters(dict[str, AgentAdapter]):
    """The adapter table, filled on first use so importing the package costs nothing."""

    def _fill(self) -> None:
        if not super().__len__():
            super().update(_registry())

    def __getitem__(self, key: str) -> AgentAdapter:
        self._fill()
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self._fill()
        return super().__contains__(key)

    def __iter__(self) -> Iterator[str]:
        self._fill()
        return super().__iter__()

    def __len__(self) -> int:
        self._fill()
        return super().__len__()

    def keys(self) -> Any:
        self._fill()
        return super().keys()

    def values(self) -> Any:
        self._fill()
        return super().values()

    def items(self) -> Any:
        self._fill()
        return super().items()

    def get(self, key: str, default: Any = None) -> Any:
        self._fill()
        return super().get(key, default)


ADAPTERS: dict[str, AgentAdapter] = _Adapters()
"""One instance of every adapter, by name."""


def get_adapter(name: str) -> AgentAdapter:
    """The adapter of that name. NotFound for an unknown name; Unavailable when it cannot run here."""
    if name not in ADAPTERS:
        raise NotFound(
            f"there is no adapter named {name!r}",
            fix="use one of " + ", ".join(sorted(ADAPTERS)),
        )
    adapter = ADAPTERS[name]
    why = adapter.available()
    if why is not None:
        raise Unavailable(f"{name} cannot run here: {why}", feature="bench.adapter", fix=why)
    return adapter


def make_adapter(name: str) -> AgentAdapter:
    """A fresh instance of the named adapter, for one run. NotFound for an unknown name."""
    if name not in ADAPTERS:
        raise NotFound(
            f"there is no adapter named {name!r}", fix="use one of " + ", ".join(sorted(ADAPTERS))
        )
    cls: Any = type(ADAPTERS[name])
    fresh: AgentAdapter = cls()
    return fresh

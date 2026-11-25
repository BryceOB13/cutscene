"""The Codex adapter: ``codex exec --json`` with a ``CODEX_HOME`` inside the run folder.

Isolation, ported from the earlier harness and checked against Codex 0.163's
``exec --help``: ``--ignore-user-config`` (no ``$CODEX_HOME/config.toml``),
``--ignore-rules``, ``--skip-git-repo-check``, the earlier harness's list of
disabled features (image generation, multi-agent, browser and computer use,
apps, plugins, hooks, memories and the rest), one agent thread, web search
off, no project docs, and a permission profile passed with ``-c`` that extends
``:workspace`` and denies the same folders as the Claude Code fence
(``claude_code.fence_lists``), with the run folder, this Python and cutscene's
source readable.

``CODEX_HOME`` is ``<run dir>/.codex``. Its ``auth.json`` is a link to the
person's own Codex login, made before the run and removed after it. Codex runs
without ``--ephemeral``: the rollout file it writes under
``CODEX_HOME/sessions/`` carries the rate-limit window and the per-request
sizes (M9 note 3), so the record gets ``plan_share_pct`` and per-request
prices. The rollout stays in the run folder; the runner writes its path to
``rollout.path`` beside the transcript, and :meth:`CodexAdapter.parse` reads
both files. While the run goes, the runner also feeds the rollout's lines to
:meth:`CodexAdapter.usage_so_far`, because the exec stream reports usage only
when a turn ends.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.schemas.cost import TokenCounts, Usage
from cutscene.tokens import estimate_tokens

from . import KICKOFF, ToolCallInfo, child_env, find_binary, first_line, read_events
from .claude_code import fence_lists, mcp_spec

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = ["DISABLED_FEATURES", "CodexAdapter", "codex_counts", "rollout_pointer"]

DISABLED_FEATURES = (
    "image_generation",
    "multi_agent",
    "computer_use",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "apps",
    "plugins",
    "remote_plugin",
    "hooks",
    "tool_suggest",
    "skill_search",
    "memories",
)
"""Codex features a contestant runs without, from the earlier harness's audited configuration."""

ENABLED_FEATURES = ("skip_host_skill_discovery",)


def codex_counts(usage: dict[str, Any]) -> TokenCounts:
    """A Codex usage object as TokenCounts: cached input is cache read and is taken out of input; reasoning is inside output."""

    def n(key: str) -> int:
        value = usage.get(key)
        return int(value) if isinstance(value, (int, float)) else 0

    cached = n("cached_input_tokens")
    write = n("cache_write_input_tokens")
    fresh = max(n("input_tokens") - cached - write, 0)
    return TokenCounts(
        input=fresh,
        cache_read=cached,
        cache_write=write,
        output=n("output_tokens"),
        reasoning=n("reasoning_output_tokens"),
        reasoning_in_output=True,
    )


def rollout_pointer(transcript: Path) -> Path:
    """The file beside a transcript that names the run's rollout file."""
    return Path(transcript).with_name("rollout.path")


def _toml(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(str(k))}={_toml(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_toml(v) for v in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


class CodexAdapter:
    """Codex, headless, ``exec --json``."""

    name = "codex"
    image_tool = "view_image"
    kickoff = KICKOFF

    def __init__(self) -> None:
        self._turn_sum: TokenCounts | None = None
        self._cumulative: TokenCounts | None = None
        self.extra_deny: list[str] = []
        """Harness folders the runner adds to the read fence before it asks for the command."""

    def binary(self) -> str | None:
        return find_binary("codex")

    def available(self) -> str | None:
        exe = self.binary()
        if exe is None:
            return "the codex command is not installed (npm install -g @openai/codex)"
        try:
            done = subprocess.run(
                [exe, "login", "status"],
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "codex login status did not answer; run codex login status to see why"
        text = (done.stdout + done.stderr).lower()
        if done.returncode != 0 or "logged in" not in text or "not logged in" in text:
            return "Codex is not logged in: run codex login"
        return None

    def version(self) -> str | None:
        exe = self.binary()
        return first_line([exe, "--version"]) if exe else None

    def home(self, run_dir: Path) -> Path:
        return Path(run_dir) / ".codex"

    def prepare(self, run: RunSpec, run_dir: Path) -> None:
        """Make ``CODEX_HOME`` in the run folder and link the person's login into it."""
        home = self.home(run_dir)
        home.mkdir(parents=True, exist_ok=True)
        source = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        link = home / "auth.json"
        if source.is_file() and not link.exists():
            os.symlink(source, link)

    def cleanup(self, run_dir: Path) -> list[str]:
        """Remove the login link. Returns problems: a link Codex replaced with a file of its own."""
        link = self.home(run_dir) / "auth.json"
        problems: list[str] = []
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            problems.append(
                "Codex replaced the login link with a file inside the run folder; it was deleted, so run "
                "codex login status to check your own login"
            )
            link.unlink()
        return problems

    def permission_args(self, run_dir: Path) -> list[str]:
        deny, allow = fence_lists(run_dir, self.extra_deny)
        run = os.path.realpath(str(run_dir))
        fs: dict[str, str] = {p: "none" for p in deny}
        for p in allow:
            if p != run:
                fs[p] = "read"
        login = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        fs[os.path.realpath(str(login))] = "none"
        return [
            "-c",
            'default_permissions="bench"',
            "-c",
            'permissions.bench.extends=":workspace"',
            "-c",
            f"permissions.bench.filesystem={_toml(fs)}",
        ]

    def command(self, run: RunSpec, run_dir: Path) -> list[str]:
        exe = self.binary() or "codex"
        argv = [
            exe,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "-m",
            run.model,
            "-C",
            str(Path(run_dir).resolve()),
        ]
        if run.effort:
            argv += ["-c", f'model_reasoning_effort="{run.effort}"']
        argv += [
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            "agents.max_threads=1",
            "-c",
            "skills.include_instructions=false",
            "-c",
            "suppress_unstable_features_warning=true",
        ]
        argv += self.permission_args(run_dir)
        for feature in DISABLED_FEATURES:
            argv += ["--disable", feature]
        for feature in ENABLED_FEATURES:
            argv += ["--enable", feature]
        spec = mcp_spec(run_dir) if run.variant == "mcp" else None
        if spec is not None:
            command = spec["command"]
            argv += [
                "-c",
                f"mcp_servers.cutscene.command={_toml(command[0])}",
                "-c",
                f"mcp_servers.cutscene.args={_toml(command[1:])}",
            ]
            if spec.get("env"):
                argv += ["-c", f"mcp_servers.cutscene.env={_toml(spec['env'])}"]
        argv.append(self.kickoff)
        return argv

    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]:
        extra = (str(Path(run_dir) / "bin"),) if run.variant == "tooled" else ()
        env = child_env(run_dir, extra_path=extra, call_log=run.variant == "tooled")
        env["CODEX_HOME"] = str(self.home(run_dir))
        return env

    def usage_files(self, run_dir: Path) -> list[Path]:
        sessions = self.home(run_dir) / "sessions"
        if not sessions.is_dir():
            return []
        return sorted(sessions.rglob("rollout-*.jsonl"))

    def parse(
        self, transcript: Path, *, model: str | None, exit_code: int | None, stderr_text: str
    ) -> Usage:
        """The exec stream's outcome with the rollout file's counts, requests and rate-limit window when it has them."""
        from cutscene.cost.usage import parse_codex, parse_transcript

        stream = parse_transcript(
            transcript, "codex", model=model, exit_code=exit_code, stderr_text=stderr_text
        )
        pointer = rollout_pointer(transcript)
        if not pointer.is_file():
            return stream
        rollout_path = Path(pointer.read_text(encoding="utf-8").strip())
        if not rollout_path.is_file():
            return stream
        rollout = parse_codex(rollout_path, model=model)
        if rollout.tokens.total <= 0:
            return stream
        update: dict[str, Any] = {
            "tokens": rollout.tokens,
            "request_input_tokens": rollout.request_input_tokens,
            "plan_used_percent_delta": rollout.plan_used_percent_delta,
            "by_model": rollout.by_model or stream.by_model,
            "cli_version": stream.cli_version or rollout.cli_version,
            "partial": False
            if stream.partial and rollout.tokens.total > 0 and stream.completed
            else stream.partial,
        }
        if stream.tool_calls == 0:
            update["tool_calls"] = rollout.tool_calls
        if stream.duration_ms is None:
            update["duration_ms"] = rollout.duration_ms
        agents = getattr(rollout, "agents", None)
        if agents:
            update["agents"] = agents
        return stream.model_copy(update=update)

    def usage_so_far(self, line: str) -> TokenCounts | None:
        text = line.strip()
        if not text.startswith("{"):
            return None
        try:
            ev = json.loads(text)
        except ValueError:
            return None
        if not isinstance(ev, dict):
            return None
        kind = ev.get("type")
        raw_payload = ev.get("payload")
        payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
        if kind == "turn.completed" and isinstance(ev.get("usage"), dict):
            counts = codex_counts(ev["usage"])
            self._turn_sum = counts if self._turn_sum is None else self._turn_sum.plus(counts)
            return self._best()
        body: dict[str, Any] = payload if kind == "event_msg" else ev
        if body.get("type") == "token_count":
            raw_info = body.get("info")
            info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}
            total = info.get("total_token_usage")
            if isinstance(total, dict):
                self._cumulative = codex_counts(total)
                return self._best()
        return None

    def _best(self) -> TokenCounts | None:
        """The larger of the rollout's cumulative counter and the sum of finished turns."""
        options = [c for c in (self._cumulative, self._turn_sum) if c is not None]
        return max(options, key=lambda c: c.total) if options else None

    def tool_calls(self, transcript: Path) -> Iterator[ToolCallInfo]:
        for ev in read_events(transcript):
            if ev.get("type") != "item.completed":
                continue
            item = ev.get("item") or {}
            kind = str(item.get("type") or "")
            if kind == "command_execution":
                yield ToolCallInfo(
                    name=kind,
                    arguments=str(item.get("command") or ""),
                    result_tokens=estimate_tokens(str(item.get("aggregated_output") or "")),
                )
            elif kind == "file_change":
                paths = [
                    str(c.get("path") or "")
                    for c in item.get("changes") or []
                    if isinstance(c, dict)
                ]
                yield ToolCallInfo(name=kind, arguments=" ".join(paths))
            elif kind == "mcp_tool_call":
                args = item.get("arguments")
                text = (
                    args
                    if isinstance(args, str)
                    else json.dumps(args, sort_keys=True, separators=(",", ":"))
                )
                result = item.get("result")
                body = (
                    result if isinstance(result, str) else json.dumps(result, separators=(",", ":"))
                )
                yield ToolCallInfo(
                    name=f"{item.get('server', 'mcp')}.{item.get('tool', '')}",
                    arguments=text,
                    result_tokens=estimate_tokens(body or ""),
                )

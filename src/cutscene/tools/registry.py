"""The tool registry shared by the CLI, the MCP server and the benchmark.

Every user-facing operation is one function with a typed input model and a
typed output model, registered once::

    from cutscene.schemas.tools import ProbeInput, ProbeOutput
    from cutscene.tools.registry import ToolContext, tool

    @tool(name="probe")
    def probe_tool(args: ProbeInput, ctx: ToolContext) -> ProbeOutput:
        ...

The twelve tools of the contract table (``cutscene.tools.table``) take their
summary, flags and models from the table. Any other tool passes them to the
decorator.

A tool function returns its output model, or a :class:`ToolResult` when it also
has verification data, warnings, a receipt path or images. It reports failure
by raising one of the typed errors in ``cutscene.errors``. Callers never call
the function directly; they call :func:`call_tool`, which validates the
payload, times the call, catches every exception and always returns an
:class:`Envelope`::

    {"status": "ok", "result": {...}, "verified": {...}, "warnings": [],
     "receipt": "out/receipt.json", "elapsed_ms": 41250}

``status`` is ``ok``, ``error``, ``refused``, ``unavailable`` or
``contradiction``. When it is not ``ok`` the envelope also carries
``error: {code, message, fix, details}``.

Results are compact. ``result`` is the output model with every field that
holds its default (``None``, ``False``, ``0``, empty) left out, and
:meth:`Envelope.to_compact_dict` drops the empty envelope keys too. That is
the form an MCP client receives, because a result is re-read on every later
turn of a session. :func:`mcp_tools` builds the ``tools/list`` entries with an
``outputSchema`` and annotations for each tool.
"""

from __future__ import annotations

import datetime as _dt
import importlib
import inspect
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar, cast

from pydantic import BaseModel, Field, PrivateAttr, ValidationError

from cutscene import safefs
from cutscene.config import Config, cache_key, default_config
from cutscene.errors import (
    STATUSES,
    Cancelled,
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    PathRefused,
    Refused,
    Status,
    ToolError,
    Unavailable,
)
from cutscene.schemas.base import Model
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.tools import LINE_LIMIT
from cutscene.tokens import count_tokens, estimate_tokens
from cutscene.tools.table import COMMAND_MODULES, TOOL_TABLE, ToolSlot, slot

__all__ = [
    "ENV_CALL_LOG",
    "ERROR_BUDGET",
    "ERROR_NAMESPACE",
    "ISSUE_BASE",
    "ISSUE_TOKENS",
    "EXIT_CODES",
    "MAX_ERROR_ISSUES",
    "MAX_STDERR_LINES",
    "MAX_WARNINGS",
    "RESULT_CEILING_CHARS",
    "RESULT_CEILING_TOKENS",
    "Cancelled",
    "CommandSpec",
    "Contradiction",
    "CutsceneError",
    "Envelope",
    "ErrorInfo",
    "InvalidInput",
    "NotFound",
    "PathRefused",
    "Refused",
    "ToolContext",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "Unavailable",
    "call_tool",
    "command",
    "envelope_for_exception",
    "get_command",
    "get_tool",
    "images_of",
    "input_schema",
    "list_commands",
    "list_tools",
    "load_commands",
    "load_errors",
    "load_tools",
    "mcp_tools",
    "output_schema",
    "tool",
    "tool_annotations",
    "tool_input_schemas",
    "unregister",
]

OutT = TypeVar("OutT", bound=BaseModel)
M = TypeVar("M", bound=BaseModel)
F = TypeVar("F", bound=Callable[..., Any])

_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_COMMAND_NAME = re.compile(r"^[a-z][a-z0-9-]{1,23}( [a-z][a-z0-9-]{1,23})?$")
_MAX_SUMMARY = 120

MAX_WARNINGS = 8
"""Most warnings an envelope carries. The rest are counted in one last line; the full list is in the receipt or the detail file."""

MAX_WARNING_CHARS = 300
MAX_ERROR_ISSUES = 50
"""Most issues an error envelope lists for an invalid payload."""

MAX_STDERR_LINES = 8
"""Lines of ffmpeg's stderr an error envelope carries. A tool never returns a whole log."""

STDERR_LINE_HEAD = 40
STDERR_LINE_TAIL = 80
"""Each kept stderr line is cut to its first 40 and last 80 characters (docs/internals/contracts.md 8.0 item 2)."""

ERROR_BUDGET = 500
"""Most tokens an envelope that is not ok carries, not counting its issues (docs/internals/contracts.md section 2)."""

ISSUE_TOKENS = 90
"""Tokens each issue kept in an error envelope may take (the ``validate_edl`` rate)."""

ISSUE_BASE = 60
"""The base an error envelope's issues are counted from: it may take ``ISSUE_BASE`` plus
``ISSUE_TOKENS`` per issue kept when that is more than :data:`ERROR_BUDGET`, the same
formula as ``cutscene.profiles.error_budget``."""

RESULT_CEILING_TOKENS = 14_000
RESULT_CEILING_CHARS = 48_000
"""No envelope passes 14,000 tokens or 48,000 characters, whatever the arguments."""

ERROR_NAMESPACE = "errors"
"""Cache namespace of the detail files that hold everything an error envelope left out."""

_MESSAGE_CHARS = 600
_FIX_CHARS = 300
_STRING_CHARS = 300
_KEY_CHARS = 60
_ISSUE_CHARS = {"path": 120, "rule": 60, "message": 200, "fix": 200, "severity": 20}
_ISSUE_OTHER_CHARS = 120
_DEPTH = 4

ENV_CALL_LOG = "CUTSCENE_CALL_LOG"
"""Environment variable that names a file to append one JSON line per tool call to. The benchmark sets it for its tooled and mcp variants."""

EXIT_CODES: dict[str, int] = {
    "ok": 0,
    "error": 1,
    "refused": 3,
    "unavailable": 4,
    "contradiction": 5,
}
"""Process exit code for each envelope status. 2 is left for command line usage errors."""


# ---------------------------------------------------------------- envelope


class ErrorInfo(Model):
    """Why a call did not return ``ok``."""

    code: str = Field(
        description="Short machine-readable name of the failure.", examples=["path_outside_roots"]
    )
    message: str = Field(description="What went wrong, in one or two sentences.")
    fix: str | None = Field(default=None, description="What to change so the call would pass.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured data about the failure, such as the list of issues for an invalid payload.",
    )


class Envelope(Model):
    """The one shape every tool result takes."""

    status: Status = Field(description="ok, error, refused, unavailable or contradiction.")
    result: dict[str, Any] | None = Field(
        default=None,
        description="The tool's output model as JSON. Present for ok, and for contradiction when a file was written.",
    )
    error: ErrorInfo | None = Field(default=None, description="Present whenever status is not ok.")
    verified: dict[str, Any] | None = Field(
        default=None, description="What a readback of the written files measured."
    )
    warnings: list[str] = Field(
        default_factory=list, description="Things worth a look that did not stop the call."
    )
    receipt: str | None = Field(
        default=None, description="Path of the receipt file, for tools that write one."
    )
    elapsed_ms: int = Field(default=0, ge=0, description="Wall time of the call in milliseconds.")
    _images: list[str] = PrivateAttr(default_factory=list)
    """Image files the tool attached; read once with :func:`images_of`. Not part of the JSON."""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_json_dict(self, *, exclude_none: bool = False) -> dict[str, Any]:
        """The envelope as JSON: the six standard keys always, and ``error`` when there is one."""
        out: dict[str, Any] = {"status": self.status, "result": self.result}
        if self.error is not None:
            out["error"] = self.error.model_dump(mode="json", exclude_none=True)
        out["verified"] = self.verified
        out["warnings"] = list(self.warnings)
        out["receipt"] = self.receipt
        out["elapsed_ms"] = self.elapsed_ms
        if exclude_none:
            out = {k: v for k, v in out.items() if v is not None}
        return out

    def to_compact_dict(self) -> dict[str, Any]:
        """The envelope with empty keys left out: the form an MCP client receives as ``structuredContent``.

        ``status`` and ``elapsed_ms`` are always present. ``result``,
        ``error``, ``verified``, ``warnings`` and ``receipt`` appear only when
        they hold something, so a refusal carries no ``result`` key at all.
        """
        out: dict[str, Any] = {"status": self.status}
        if self.result is not None:
            out["result"] = self.result
        if self.error is not None:
            out["error"] = self.error.model_dump(
                mode="json", exclude_none=True, exclude_defaults=True
            )
        if self.verified:
            out["verified"] = self.verified
        if self.warnings:
            out["warnings"] = list(self.warnings)
        if self.receipt:
            out["receipt"] = self.receipt
        out["elapsed_ms"] = self.elapsed_ms
        return out

    def one_line(self, tool: str = "") -> str:
        """One line of text about the envelope, at most 240 characters.

        The MCP server returns it as the text block beside the structured
        result, and the CLI prints it first on stderr. For ``ok`` it lists the
        result's numbers, short strings and list lengths; otherwise the error
        code, the message and the fix.
        """
        head = f"{self.status} {tool}".strip()
        if self.error is not None:
            text = f"{head}: {self.error.code}: {self.error.message}"
            if self.error.fix:
                text += f" Fix: {self.error.fix}"
            return _clip(text, 240)
        parts: list[str] = []
        for key, value in (self.result or {}).items():
            if isinstance(value, bool):
                parts.append(f"{key}={'yes' if value else 'no'}")
            elif isinstance(value, (int, float)):
                parts.append(f"{key}={value}")
            elif isinstance(value, str):
                if len(value) <= 80 and "\n" not in value:
                    parts.append(f"{key}={value}")
            elif isinstance(value, (list, dict)):
                parts.append(f"{key}: {len(value)}")
        if self.receipt:
            parts.append(f"receipt={self.receipt}")
        if self.warnings:
            parts.append(f"warnings: {len(self.warnings)}")
        return _clip(head + (": " + ", ".join(parts) if parts else ""), 240)

    def result_as(self, model: type[M]) -> M:
        """Parse ``result`` back into its output model. Raises ``ToolError`` when there is no result."""
        if self.result is None:
            message = self.error.message if self.error else "the call returned no result"
            raise ToolError(f"no result to read: {message}")
        return model.model_validate(self.result)

    def exit_code(self) -> int:
        """Process exit code for this envelope.

        0 for ``ok``, except that a result with a top-level ``"ok": false``
        (a validation or check report with errors) gives 1. Other statuses map
        through :data:`EXIT_CODES`.
        """
        if self.status == "ok":
            if isinstance(self.result, dict) and self.result.get("ok") is False:
                return 1
            return 0
        return EXIT_CODES[self.status]


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


@dataclass
class ToolResult(Generic[OutT]):
    """A tool's output together with the envelope fields beside it.

    ``images`` lists image files the result refers to that an agent should
    see, such as a contact sheet. The MCP server attaches each as an image
    block, so the agent sees it in the same turn without a second call; the
    CLI leaves them as paths.
    """

    result: OutT
    verified: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    receipt: str | None = None
    images: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- context


def _no_progress(done: float, total: float | None, message: str) -> None:
    return None


def _never_cancelled() -> bool:
    return False


@dataclass(frozen=True)
class ToolContext:
    """What every tool call receives.

    ``config`` decides what may be read and written; resolve every path a
    caller supplied with ``ctx.config.resolve_read`` or
    ``ctx.config.resolve_write`` and print paths with ``ctx.config.display_path``.
    ``cache_dir`` is ``config.cache_dir``. ``logger`` writes to stderr in the
    CLI and the MCP server; a tool never prints to stdout.

    ``progress`` and ``cancelled`` connect a long call to its caller. A tool
    that can run past a few seconds calls :meth:`report` as it goes and
    :meth:`check_cancelled` between units of work; the MCP server turns these
    into progress notifications and request cancellation. ``call_log`` names a
    file that gets one JSON line per call (tool, status, time and the size of
    the result in tokens), which is how a run's ledger knows what cutscene
    handed the agent. ``surface`` says who is calling.
    """

    config: Config
    cache_dir: Path
    logger: logging.Logger
    progress: Callable[[float, float | None, str], None] = _no_progress
    cancelled: Callable[[], bool] = _never_cancelled
    call_log: Path | None = None
    surface: str = "python"

    @classmethod
    def create(
        cls,
        config: Config | None = None,
        *,
        cache_dir: Path | None = None,
        logger: logging.Logger | None = None,
        progress: Callable[[float, float | None, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        call_log: Path | str | None = None,
        surface: str = "python",
    ) -> ToolContext:
        """Build a context.

        Without a config, the defaults for the working directory are used.
        Without ``call_log``, the ``CUTSCENE_CALL_LOG`` environment variable
        names the log file, when it is set.
        """
        cfg = config if config is not None else default_config()
        if cache_dir is not None and Path(cache_dir) != cfg.cache_dir:
            cfg = cfg.model_copy(update={"cache_dir": Path(cache_dir).expanduser().absolute()})
        log_path = call_log if call_log is not None else os.environ.get(ENV_CALL_LOG, "").strip()
        return cls(
            config=cfg,
            cache_dir=cfg.cache_dir,
            logger=logger or logging.getLogger("cutscene"),
            progress=progress or _no_progress,
            cancelled=cancelled or _never_cancelled,
            call_log=Path(log_path).expanduser() if log_path else None,
            surface=surface,
        )

    def report(self, done: float, total: float | None = None, message: str = "") -> None:
        """Report progress: ``done`` of ``total`` units (frames, files, seconds) and a short message.

        Call it as often as is convenient; the receiver thins the reports. A
        failure in the receiver never fails the tool.
        """
        try:
            self.progress(done, total, message)
        except Exception:  # noqa: BLE001 - progress is best effort
            self.logger.debug("progress receiver failed", exc_info=True)

    def check_cancelled(self) -> None:
        """Raise :class:`cutscene.errors.Cancelled` when the caller cancelled the call."""
        if self.cancelled():
            raise Cancelled("the call was cancelled")


ToolFn = Callable[[Any, ToolContext], Any]


@dataclass(frozen=True)
class ToolSpec:
    """One registered tool."""

    name: str
    summary: str
    writes: bool
    input: type[BaseModel]
    output: type[BaseModel]
    fn: ToolFn
    cli_name: str
    positional: tuple[str, ...]
    module: str
    core: bool = True
    idempotent: bool = True
    open_world: bool = False

    def input_schema(self, *, compact: bool = True) -> dict[str, Any]:
        """JSON Schema of the input model. ``compact`` drops titles and null branches to save tokens."""
        return input_schema(self.input, compact=compact)

    def output_schema(self) -> dict[str, Any]:
        """The MCP ``outputSchema``: the envelope with the result's top-level keys and their types."""
        return output_schema(self.output)


CommandFn = Callable[[list[str], ToolContext], int]


@dataclass(frozen=True)
class CommandSpec:
    """One CLI command that is not a tool, such as ``mcp`` or ``bench run``."""

    name: str
    summary: str
    fn: CommandFn
    module: str

    @property
    def group(self) -> str:
        return self.name.split(" ", 1)[0]


_TOOLS: dict[str, ToolSpec] = {}
_COMMANDS: dict[str, CommandSpec] = {}
_LOAD_ERRORS: dict[str, str] = {}

# ---------------------------------------------------------------- registration


def _check_summary(kind: str, name: str, summary: str) -> str:
    text = summary.strip()
    if not text or "\n" in text:
        raise ValueError(f"{kind} {name}: the summary must be one line")
    if len(text) > _MAX_SUMMARY:
        raise ValueError(
            f"{kind} {name}: the summary is {len(text)} characters; the limit is {_MAX_SUMMARY}"
        )
    if not text.endswith("."):
        raise ValueError(f"{kind} {name}: the summary must be a sentence that ends with a period")
    return text


def _same_function(a: Callable[..., Any], b: Callable[..., Any]) -> bool:
    return getattr(a, "__module__", None) == getattr(b, "__module__", None) and getattr(
        a, "__qualname__", None
    ) == getattr(b, "__qualname__", None)


def tool(
    *,
    name: str,
    summary: str | None = None,
    input: type[BaseModel] | None = None,  # noqa: A002 - the contract names this argument
    output: type[BaseModel] | None = None,
    writes: bool | None = None,
    cli_name: str | None = None,
    positional: Sequence[str] | None = None,
    idempotent: bool = True,
    open_world: bool = False,
) -> Callable[[F], F]:
    """Register a function as a tool.

    ``name`` is the tool's name in snake_case. ``summary`` is one or two
    sentences, at most 120 characters; it is the tool's description in the CLI
    and in MCP. ``writes`` is true when the tool writes files the caller asked
    for into the output root; cache writes do not count. ``input`` and
    ``output`` are Pydantic models. ``positional`` names input fields the CLI
    also accepts without a flag. ``idempotent`` and ``open_world`` become the
    tool's MCP annotations.

    For a tool in the contract table every argument but ``name`` may be left
    out, and one that is given must equal the table's value. The function takes
    ``(args, ctx)`` and returns the output model or a :class:`ToolResult`.
    Raises ``ValueError`` or ``TypeError`` at import time when the registration
    breaks these rules.
    """

    def register(fn: F) -> F:
        if not _NAME.match(name):
            raise ValueError(
                f"tool name {name!r} must be snake_case, 2 to 40 characters, starting with a letter"
            )
        found = slot(name)
        row = found if found is not None and found.name == name else None
        resolved_summary, resolved_in, resolved_out, resolved_writes = (
            summary,
            input,
            output,
            writes,
        )
        resolved_cli, resolved_pos = cli_name, positional
        if row is not None:
            for label, given, fixed in (
                ("summary", summary, row.summary),
                ("input", input, row.input),
                ("output", output, row.output),
                ("writes", writes, row.writes),
            ):
                if given is not None and given != fixed:
                    raise TypeError(
                        f"tool {name}: {label} is fixed by the contract table (cutscene.tools.table) as {fixed!r}; "
                        f"the registration passed {given!r}"
                    )
            resolved_summary, resolved_in, resolved_out, resolved_writes = (
                row.summary,
                row.input,
                row.output,
                row.writes,
            )
            resolved_cli = cli_name or row.cli
            resolved_pos = positional if positional is not None else row.positional
        if resolved_summary is None or resolved_in is None or resolved_out is None:
            raise TypeError(
                f"tool {name} is not in the contract table, so summary, input and output are required"
            )
        for label, model in (("input", resolved_in), ("output", resolved_out)):
            if not (isinstance(model, type) and issubclass(model, BaseModel)):
                raise TypeError(
                    f"tool {name}: {label} must be a Pydantic model class, got {model!r}"
                )
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) != 2:
            raise TypeError(
                f"tool {name}: the function must take exactly (args, ctx), got {len(params)} positional parameter(s)"
            )
        pos = tuple(resolved_pos or ())
        for field_name in pos:
            if field_name not in resolved_in.model_fields:
                raise ValueError(
                    f"tool {name}: positional field {field_name!r} is not a field of {resolved_in.__name__}"
                )
        spec = ToolSpec(
            name=name,
            summary=_check_summary("tool", name, resolved_summary),
            writes=bool(resolved_writes),
            input=resolved_in,
            output=resolved_out,
            fn=fn,
            cli_name=resolved_cli or name.replace("_", "-"),
            positional=pos,
            module=getattr(fn, "__module__", "") or "",
            core=row.core if row is not None else False,
            idempotent=row.idempotent if row is not None else idempotent,
            open_world=row.open_world if row is not None else open_world,
        )
        existing = _TOOLS.get(name)
        if existing is not None and not _same_function(existing.fn, fn):
            raise ValueError(
                f"tool {name} is already registered by {existing.module}; {spec.module} may not register it again"
            )
        _TOOLS[name] = spec
        _LOAD_ERRORS.pop(name, None)
        return fn

    return register


def command(
    name: str, *, summary: str
) -> Callable[[Callable[[list[str], ToolContext], int]], Callable[[list[str], ToolContext], int]]:
    """Register a CLI command that is not a tool.

    ``name`` is one word (``mcp``) or a group and a word (``bench run``). The
    function receives the arguments after the command name and a
    :class:`ToolContext`, parses them itself and returns a process exit code.
    The module that defines it must be listed for its group in
    ``cutscene.tools.table.COMMAND_MODULES`` so the CLI knows to import it.
    """

    def register(fn: CommandFn) -> CommandFn:
        if not _COMMAND_NAME.match(name):
            raise ValueError(f"command name {name!r} must be one or two lowercase words")
        spec = CommandSpec(
            name=name,
            summary=_check_summary("command", name, summary),
            fn=fn,
            module=getattr(fn, "__module__", "") or "",
        )
        existing = _COMMANDS.get(name)
        if existing is not None and not _same_function(existing.fn, fn):
            raise ValueError(f"command {name!r} is already registered by {existing.module}")
        _COMMANDS[name] = spec
        return fn

    return register


def unregister(name: str) -> None:
    """Remove a tool or a command by name. For tests."""
    _TOOLS.pop(name, None)
    _COMMANDS.pop(name, None)
    _LOAD_ERRORS.pop(name, None)


# ---------------------------------------------------------------- loading and lookup


def _import(module: str) -> str | None:
    try:
        importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - one broken module must not take the CLI down
        return f"{type(exc).__name__}: {exc}"
    return None


def load_tools(names: Iterable[str] | None = None) -> dict[str, str]:
    """Import the modules that register the given tools (all of the table by default).

    Returns ``{tool name: reason}`` for each tool that is still not registered
    afterwards: its module failed to import, or imported without registering
    it. Nothing is raised, so one unfinished module does not disable the rest.
    """
    wanted = None if names is None else {n.replace("-", "_") for n in names}
    failed: dict[str, str] = {}
    for row in TOOL_TABLE:
        if (
            wanted is not None
            and row.name not in wanted
            and row.cli.replace("-", "_") not in wanted
        ):
            continue
        if row.name in _TOOLS:
            continue
        problem = _import(row.module)
        if row.name not in _TOOLS:
            reason = problem or f"module {row.module} imported but did not register the tool"
            _LOAD_ERRORS[row.name] = reason
            failed[row.name] = reason
    return failed


def load_errors() -> dict[str, str]:
    """Why each tool that failed to load is missing, by tool name."""
    return dict(_LOAD_ERRORS)


def get_tool(name: str) -> ToolSpec:
    """The registered tool with this name or CLI name, importing its module on first use.

    Raises :class:`NotFound` for a name that is not a tool, and
    :class:`Unavailable` for a tool of the contract table whose module is
    missing or broken.
    """
    key = name.replace("-", "_")
    row = slot(key)
    if row is not None:
        key = row.name
    if key not in _TOOLS and row is not None:
        load_tools([key])
    spec = _TOOLS.get(key)
    if spec is not None:
        return spec
    if row is not None:
        raise Unavailable(
            f"tool {key} is not available in this build: {_LOAD_ERRORS.get(key, 'its module did not load')}",
            feature=f"tool:{key}",
            fix="run cutscene doctor to see which tools loaded",
        )
    known = sorted({r.name for r in TOOL_TABLE} | set(_TOOLS))
    raise NotFound(f"there is no tool named {name!r}", fix="use one of: " + ", ".join(known))


def list_tools(*, load: bool = True) -> list[ToolSpec]:
    """Every registered tool: the contract table's order first, then any others by name."""
    if load:
        load_tools()
    table_names = [row.name for row in TOOL_TABLE]
    ordered = [_TOOLS[n] for n in table_names if n in _TOOLS]
    ordered += [spec for key, spec in sorted(_TOOLS.items()) if key not in table_names]
    return ordered


def load_commands(group: str | None = None) -> dict[str, str]:
    """Import the modules of one command group, or of every group. Returns ``{module: reason}`` for failures."""
    failed: dict[str, str] = {}
    for name, modules in COMMAND_MODULES.items():
        if group is not None and name != group:
            continue
        for module in modules:
            problem = _import(module)
            if problem:
                failed[module] = problem
    return failed


def get_command(name: str) -> CommandSpec | None:
    """The registered command with this exact name (``"bench run"``), or ``None``."""
    return _COMMANDS.get(name)


def list_commands(group: str | None = None) -> list[CommandSpec]:
    """Registered commands, optionally of one group, sorted by name."""
    return [c for _, c in sorted(_COMMANDS.items()) if group is None or c.group == group]


# ---------------------------------------------------------------- calling


def _elapsed_ms(started: float) -> int:
    return max(int(round((time.perf_counter() - started) * 1000.0)), 0)


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True)


RESULT_NAMESPACE = "results"
"""Cache namespace of the files that hold an ``ok`` result cut to fit the ceiling."""

_CEILING_MARGIN = 1.15
"""The token estimate is held this far under the ceiling (``ESTIMATE_ERROR`` of docs/internals/contracts.md 8)."""


def _fits_ceiling(result: Mapping[str, Any]) -> bool:
    """Whether ``result`` is under both ceilings, measured exactly where tiktoken loads.

    The estimate is held under the ceiling with a margin, and the exact
    ``o200k_base`` count (when tiktoken is installed) must fit too, so text
    the estimate undercounts cannot slip past the last guard.
    """
    text = json.dumps(result, separators=(",", ":"), ensure_ascii=False)
    if len(text) > RESULT_CEILING_CHARS:
        return False
    if estimate_tokens(text) * _CEILING_MARGIN > RESULT_CEILING_TOKENS:
        return False
    return count_tokens(text) <= RESULT_CEILING_TOKENS


def _within_ceiling(
    name: str, result: dict[str, Any], config: Config
) -> tuple[dict[str, Any], str | None]:
    """``result`` itself when it fits the ceiling, else a copy with its longest lists cut, and a note.

    Each tool holds its own budget; this is the last guard, so no ``ok``
    envelope passes ``RESULT_CEILING_TOKENS`` or ``RESULT_CEILING_CHARS``
    whatever the arguments. The whole result is written to
    ``<cache>/results/<key>.json`` and the note names that file. Lists are
    halved, longest first, then long strings are cut in the middle, until
    the copy fits.
    """
    if _fits_ceiling(result):
        return result, None
    text = json.dumps(result, indent=1, ensure_ascii=False)
    try:
        path = config.cache_path(RESULT_NAMESPACE, cache_key(name, text), ".json")
        config.write_text(path, text + "\n")
        where = config.display_path(path)
    except (CutsceneError, OSError, ValueError):
        where = "no file (the cache could not be written)"
    cut = dict(result)
    for _ in range(64):
        if _fits_ceiling(cut):
            break
        sizes = {
            key: len(json.dumps(value, ensure_ascii=False))
            for key, value in cut.items()
            if isinstance(value, (list, str))
        }
        if not sizes:
            break
        key = max(sizes, key=lambda k: sizes[k])
        value = cut[key]
        if isinstance(value, list) and len(value) > 1:
            cut[key] = value[: len(value) // 2]
        elif isinstance(value, list):
            cut[key] = []
        else:
            cut[key] = _elide(value, max(len(value) // 2, 40))
    note = (
        f"the {name} result passed the {RESULT_CEILING_TOKENS:,}-token ceiling, so its longest "
        f"lists were cut; the whole result is in {where}"
    )
    return cut, note


def _cap_warnings(warnings: Sequence[Any]) -> list[str]:
    """At most MAX_WARNINGS lines, each clipped, with a count of the rest."""
    lines = [_clip(str(w), MAX_WARNING_CHARS) for w in warnings]
    if len(lines) <= MAX_WARNINGS:
        return lines
    rest = len(lines) - (MAX_WARNINGS - 1)
    return [
        *lines[: MAX_WARNINGS - 1],
        f"and {rest} more warnings; see the receipt or the detail file",
    ]


def _elide(text: str, limit: int) -> str:
    """``text`` with its middle replaced by ``...`` when it is longer than ``limit``; both ends stay readable."""
    if len(text) <= limit:
        return text
    keep = max(limit - 3, 2)
    head = (keep + 1) // 2
    return text[:head] + "..." + text[len(text) - (keep - head) :]


def _tail(text: str, lines: int = MAX_STDERR_LINES) -> str:
    """The last ``lines`` lines of ffmpeg's stderr, each cut to its first 40 and last 80 characters."""
    kept = []
    for line in text.splitlines()[-lines:]:
        if len(line) > STDERR_LINE_HEAD + STDERR_LINE_TAIL + 3:
            line = line[:STDERR_LINE_HEAD] + "..." + line[-STDERR_LINE_TAIL:]
        kept.append(line)
    return "\n".join(kept)


def _dump_result(model: BaseModel) -> dict[str, Any]:
    """A result as compact JSON: fields that hold their default are left out."""
    return model.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_defaults=True)


def _log_call(ctx: ToolContext, name: str, envelope: Envelope, images: Sequence[str]) -> None:
    """Append one line about a call to ``ctx.call_log``. Never raises."""
    if ctx.call_log is None:
        return
    compact = envelope.to_compact_dict()
    text = json.dumps(compact, separators=(",", ":"), ensure_ascii=False)
    result = envelope.result or {}
    line: dict[str, Any] = {
        "t": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": name,
        "surface": ctx.surface,
        "status": envelope.status,
        "elapsed_ms": envelope.elapsed_ms,
        "result_bytes": len(text.encode("utf-8")),
        "result_tokens": estimate_tokens(text),
        "profile": getattr(ctx.config, "profile", None),
    }
    if envelope.status != "ok" and envelope.error is not None:
        line["code"] = envelope.error.code
    if isinstance(result.get("ok"), bool):
        line["ok"] = result["ok"]
    if images:
        line["images"] = list(images)
    if isinstance(result.get("image_tokens"), dict):
        line["image_tokens"] = result["image_tokens"]
    for key in ("text_tokens", "tokens"):
        if isinstance(result.get(key), int):
            line["text_tokens"] = result[key]
            break
    try:
        # The call log is operator configuration (CUTSCENE_CALL_LOG), not a tool path; its
        # folders may be links the operator chose, but the file itself is never followed.
        ctx.call_log.parent.mkdir(parents=True, exist_ok=True)
        with safefs.open_append(ctx.call_log, walk=False) as handle:
            text = json.dumps(line, separators=(",", ":"), ensure_ascii=False) + "\n"
            handle.write(text.encode("utf-8"))
    except (OSError, CutsceneError) as exc:
        reason = exc.message if isinstance(exc, CutsceneError) else (exc.strerror or str(exc))
        ctx.logger.warning("could not write the call log %s: %s", ctx.call_log, reason)


def _left_out_key(key: str) -> str:
    return f"{key}_left_out"


def _add_left_out(holder: dict[str, Any], key: str, count: int) -> None:
    if count <= 0:
        return
    name = _left_out_key(key)
    before = holder.get(name)
    holder[name] = (
        before if isinstance(before, int) and not isinstance(before, bool) else 0
    ) + count


def _shrink(value: Any, depth: int = 0) -> tuple[Any, bool]:
    """A copy of one details value with every string clipped and every list capped. Returns it and whether anything was cut.

    A list keeps at most ``LINE_LIMIT`` entries. Inside an object the count of
    the rest goes in a sibling key ``<key>_left_out``; inside a list it is
    only counted as a cut. Objects nested deeper than four levels become a
    short note.
    """
    if isinstance(value, str):
        clipped = _elide(value, _STRING_CHARS)
        return clipped, clipped != value
    if value is None or isinstance(value, (bool, int, float)):
        return value, False
    if depth >= _DEPTH:
        return "(nested too deep to show; see detail)", True
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        cut = False
        for raw_key, item in value.items():
            key = _elide(str(raw_key), _KEY_CHARS)
            cut = cut or key != raw_key
            if isinstance(item, (list, tuple)) and len(item) > LINE_LIMIT:
                shrunk, inner = _shrink(list(item[:LINE_LIMIT]), depth + 1)
                out[key] = shrunk
                _add_left_out(out, key, len(item) - LINE_LIMIT)
                cut = True
            else:
                shrunk, inner = _shrink(item, depth + 1)
                out[key] = shrunk
            cut = cut or inner
        return out, cut
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        cut = len(value) > LINE_LIMIT
        for item in list(value)[:LINE_LIMIT]:
            shrunk, inner = _shrink(item, depth + 1)
            items.append(shrunk)
            cut = cut or inner
        return items, cut
    text = _elide(str(value), _STRING_CHARS)
    return text, True


def _shrink_issue(issue: Any) -> tuple[Any, bool]:
    """One issue with its path, rule, message and fix clipped to 120, 60, 200 and 200 characters."""
    if not isinstance(issue, Mapping):
        return _shrink(issue, _DEPTH - 1)
    out: dict[str, Any] = {}
    cut = False
    for raw_key, item in issue.items():
        key = _elide(str(raw_key), _KEY_CHARS)
        limit = _ISSUE_CHARS.get(key, _ISSUE_OTHER_CHARS)
        text: Any
        if isinstance(item, str):
            text = _elide(item, limit)
        elif item is None or isinstance(item, (bool, int, float)):
            text = item
        else:
            text = _elide(json.dumps(item, ensure_ascii=False, default=str), limit)
        cut = cut or key != raw_key or text != item
        out[key] = text
    return out, cut


def _envelope_size(status: str, info: ErrorInfo) -> tuple[int, int]:
    """Estimated tokens and characters of the compact envelope that carries ``info``."""
    body = {
        "status": status,
        "error": info.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
        "elapsed_ms": 9_999_999,
    }
    text = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    return _tokens(text), len(text)


def _tokens(text: str) -> int:
    """Tokens of ``text``: the larger of the o200k_base count (when tiktoken is usable) and the estimate.

    The estimate alone undercounts long runs of one letter, which tokenize
    two or three characters at a time, so both are taken.
    """
    return max(estimate_tokens(text), count_tokens(text))


def _budget(issues: int) -> int:
    """Tokens an error envelope that keeps ``issues`` issues may take: 500, or 60 plus 90 per issue when larger."""
    return min(max(ERROR_BUDGET, ISSUE_BASE + ISSUE_TOKENS * issues), RESULT_CEILING_TOKENS)


def _fits(status: str, info: ErrorInfo, issues: int, headroom: int = 0) -> bool:
    tokens, chars = _envelope_size(status, info)
    # Keep 3% in hand for the envelope keys a client adds and for tokenizer drift.
    return tokens * 103 <= (_budget(issues) - headroom) * 100 and chars <= RESULT_CEILING_CHARS


def _protected(key: str) -> bool:
    return key in ("detail", "issues") or key.endswith("_left_out")


def _trim_once(details: dict[str, Any]) -> bool:
    """Make the largest value of ``details`` smaller. Returns False when nothing is left to trim."""
    sizes = [
        (len(json.dumps(value, ensure_ascii=False, default=str)), key)
        for key, value in details.items()
        if not _protected(key)
    ]
    if not sizes:
        return False
    size, key = max(sizes)
    value = details[key]
    if key == "stderr_tail" and isinstance(value, str) and "\n" in value:
        # ffmpeg's stderr loses its oldest line, so every kept line stays whole and readable.
        details[key] = value.split("\n", 1)[1]
    elif isinstance(value, list) and len(value) > 1:
        drop = len(value) - len(value) // 2
        details[key] = value[: len(value) // 2]
        _add_left_out(details, key, drop)
    elif isinstance(value, str) and len(value) > 40:
        details[key] = _elide(value, max(len(value) // 2, 40))
    elif isinstance(value, list):
        # A list down to one entry goes entirely; its count keeps the total right.
        del details[key]
        _add_left_out(details, key, len(value))
    else:
        del details[key]
        left = details.get("left_out")
        names = left if isinstance(left, list) else []
        details["left_out"] = sorted({*(str(n) for n in names), key})[:LINE_LIMIT]
    return True


def _fit_error(status: str, info: ErrorInfo, *, headroom: int = 0) -> tuple[ErrorInfo, bool]:
    """Cut ``info`` until its envelope is within budget: 500 tokens, or 60 plus 90 per issue kept when larger.

    The parts other than the issues are fitted into 500 tokens first, largest
    value first: a list loses half its entries, a string half its length, and
    anything else is dropped and named in ``left_out``. Then issues are kept in
    order while each one still fits its 90 tokens. Returns the fitted error and
    whether anything was cut.
    """
    details = dict(info.details)
    issues = details.pop("issues", None)
    cut = False
    current = info.model_copy(update={"details": details})
    while not _fits(status, current, 0, headroom):
        if not _trim_once(details):
            if len(current.message) > 200:
                current = current.model_copy(update={"message": _clip(current.message, 200)})
            elif current.fix is not None and len(current.fix) > 120:
                current = current.model_copy(update={"fix": _clip(current.fix, 120)})
            else:
                break
        else:
            current = current.model_copy(update={"details": details})
        cut = True
    if not isinstance(issues, list):
        if issues is not None:
            details["issues"] = issues
            current = current.model_copy(update={"details": details})
        return current, cut
    # Issues are added one at a time, each costing its own tokens plus a separator;
    # the sum is checked against the whole envelope at the end and trimmed again if needed.
    base = dict(details)
    base["issues"] = []
    _add_left_out(base, "issues", len(issues))
    used, chars = _envelope_size(status, current.model_copy(update={"details": base}))
    # The budget grows 90 tokens per issue from a base of 60, so a run of issues
    # that does not fit at k can fit at k + 1: keep the longest prefix that fits,
    # and stop once even the budget of every issue is passed.
    kept: list[Any] = []
    fitting = 0
    ceiling = _budget(len(issues)) - headroom
    for issue in issues:
        text = json.dumps(issue, separators=(",", ":"), ensure_ascii=False, default=str)
        cost, size = _tokens(text) + 1, len(text) + 1
        if (used + cost) * 103 > ceiling * 100 or chars + size > RESULT_CEILING_CHARS:
            break
        used, chars = used + cost, chars + size
        kept.append(issue)
        if used * 103 <= (_budget(len(kept)) - headroom) * 100:
            fitting = len(kept)
    kept = kept[:fitting]
    while True:
        trial = dict(details)
        trial["issues"] = kept
        _add_left_out(trial, "issues", len(issues) - len(kept))
        candidate = current.model_copy(update={"details": trial})
        if not kept or _fits(status, candidate, len(kept), headroom):
            break
        kept = kept[:-1]
    return candidate, cut or len(kept) < len(issues)


def _write_error_detail(
    config: Config,
    status: str,
    code: str,
    message: str,
    fix: str | None,
    details: Mapping[str, Any],
) -> str | None:
    """Write everything an error carried to ``<cache>/errors/<key>.json``. Returns its display path, or None when it cannot be written."""
    document = {
        "schema": "error/1",
        "status": status,
        "code": code,
        "message": message,
        "fix": fix,
        "details": dict(details),
    }
    try:
        text = json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False, default=str)
        path = config.cache_path(ERROR_NAMESPACE, cache_key(text), ".json")
        written = config.write_text(path, text + "\n")
        return config.display_path(written)
    except (CutsceneError, OSError, ValueError, TypeError):
        logging.getLogger("cutscene").debug("could not write the error detail file", exc_info=True)
        return None


def _error_info(exc: CutsceneError, config: Config | None = None) -> ErrorInfo:
    """An error for the envelope, within its token budget. See :func:`_fitted_error`."""
    return _fitted_error(exc.status, exc.code, exc.message, exc.fix, exc.details, config=config)


def _fitted_error(
    status: str,
    code: str,
    message: str,
    fix: str | None,
    raw_details: Mapping[str, Any],
    *,
    config: Config | None = None,
) -> ErrorInfo:
    """An error for the envelope, within its token budget.

    The message is clipped to 600 characters and the fix to 300. In
    ``details``, ``issues`` keeps at most ``MAX_ERROR_ISSUES`` entries with
    each field clipped, ``stderr_tail`` keeps 8 lines of at most 120
    characters, every other list keeps ``LINE_LIMIT`` entries and every string
    300 characters, and each cut list says how many entries it left out in
    ``<key>_left_out``. The whole envelope then fits ``ERROR_BUDGET`` tokens,
    or ``ISSUE_BASE`` plus ``ISSUE_TOKENS`` per issue kept when that is
    larger (``cutscene.profiles.error_budget``), and never passes 14,000 tokens or
    48,000 characters. When anything was cut and a configuration is given,
    the full error goes to a detail file in the ``errors`` cache namespace
    and ``details["detail"]`` names it, unless the tool already named one.
    """
    raw = dict(raw_details)
    details: dict[str, Any] = {}
    cut = False
    issues = raw.pop("issues", None)
    tail = raw.pop("stderr_tail", None)
    shrunk, cut = _shrink(raw)
    details.update(shrunk)
    if isinstance(tail, str):
        details["stderr_tail"] = _tail(tail)
        cut = cut or details["stderr_tail"] != tail
    elif tail is not None:
        details["stderr_tail"], inner = _shrink(tail)
        cut = cut or inner
    if isinstance(issues, (list, tuple)):
        kept = []
        for issue in list(issues)[:MAX_ERROR_ISSUES]:
            small, inner = _shrink_issue(issue)
            kept.append(small)
            cut = cut or inner
        details["issues"] = kept
        _add_left_out(details, "issues", len(issues) - len(kept))
        cut = cut or len(issues) > len(kept)
    elif issues is not None:
        details["issues"], inner = _shrink(issues)
        cut = cut or inner
    shown_message = _clip(message, _MESSAGE_CHARS)
    shown_fix = _clip(fix, _FIX_CHARS) if fix is not None else None
    info = ErrorInfo(
        code=_elide(code, _KEY_CHARS), message=shown_message, fix=shown_fix, details=details
    )
    # Leave room for the detail path, printed absolute when the cache is outside the project.
    headroom = 60 if config is not None and "detail" not in details else 0
    info, trimmed = _fit_error(status, info, headroom=headroom)
    cut = (
        cut
        or trimmed
        or len(" ".join(message.split())) > _MESSAGE_CHARS
        or (fix is not None and len(" ".join(fix.split())) > _FIX_CHARS)
    )
    if cut and config is not None and "detail" not in info.details:
        shown = _write_error_detail(config, status, code, message, fix, raw_details)
        if shown is not None:
            info = info.model_copy(update={"details": {**info.details, "detail": shown}})
            info, _ = _fit_error(status, info)
    return info


def envelope_for_exception(
    exc: BaseException, *, elapsed_ms: int = 0, config: Config | None = None
) -> Envelope:
    """Turn an exception into an envelope. See ``cutscene.errors`` for the mapping.

    Every typed error, the ffmpeg errors of ``cutscene.core.ffmpeg`` included,
    is a :class:`cutscene.errors.CutsceneError` and maps through its own
    ``status`` and ``code``. An ``OSError`` becomes ``io_error`` and anything
    else ``internal``. The error always fits its token budget (see
    :func:`_fitted_error`); with ``config``, whatever was cut is written to a
    detail file in the ``errors`` cache namespace and ``details["detail"]``
    names it.
    """
    if isinstance(exc, Contradiction):
        result = exc.result
        if isinstance(result, BaseModel):
            result = _dump_result(result)
        return Envelope(
            status="contradiction",
            result=result if isinstance(result, dict) else None,
            error=_error_info(exc, config),
            verified=exc.verified or None,
            elapsed_ms=elapsed_ms,
        )
    if isinstance(exc, CutsceneError):
        return Envelope(status=exc.status, error=_error_info(exc, config), elapsed_ms=elapsed_ms)
    status = getattr(exc, "status", None)
    if isinstance(status, str) and status in STATUSES and status != "ok":
        details = {
            key: getattr(exc, key)
            for key in ("feature", "provided_by", "detail")
            if isinstance(getattr(exc, key, None), str) and getattr(exc, key)
        }
        return Envelope(
            status=cast(Status, status),
            error=_fitted_error(status, status, str(exc), None, details, config=config),
            elapsed_ms=elapsed_ms,
        )
    if isinstance(exc, OSError):
        return Envelope(
            status="error",
            error=_fitted_error(
                "error", "io_error", f"{type(exc).__name__}: {exc.strerror or exc}", None, {}
            ),
            elapsed_ms=elapsed_ms,
        )
    return Envelope(
        status="error",
        error=_fitted_error("error", "internal", f"{type(exc).__name__}: {exc}", None, {}),
        elapsed_ms=elapsed_ms,
    )


def call_tool(
    name: str,
    payload: Mapping[str, Any] | BaseModel | None = None,
    context: ToolContext | None = None,
) -> Envelope:
    """Call a tool by name and return its envelope. Never raises for a failing tool.

    ``payload`` is the tool's input as a mapping (JSON-ready) or as an instance
    of its input model. It is validated against the input model first; a
    mismatch gives ``status: error`` with ``error.code == "invalid_input"``
    and ``error.details["issues"]`` listing every problem with a pointer and a
    fix. The function's return value is validated against the output model, so
    a result that breaks the contract is an ``internal`` error and not a
    malformed envelope. ``KeyboardInterrupt`` and ``SystemExit`` pass through.
    """
    started = time.perf_counter()
    ctx = context if context is not None else ToolContext.create()
    images: list[str] = []
    try:
        spec = get_tool(name)
        name = spec.name
        if isinstance(payload, spec.input):
            args: BaseModel = payload
        else:
            raw: Any = _dump(payload) if isinstance(payload, BaseModel) else dict(payload or {})
            try:
                args = spec.input.model_validate(raw)
            except ValidationError as exc:
                issues = issues_from_error(spec.input, raw, exc)
                first = issues[0] if issues else None
                # Every issue goes into the error; the envelope keeps what fits its
                # budget and the detail file holds the rest.
                details: dict[str, Any] = {"issues": [i.to_json_dict() for i in issues]}
                raise InvalidInput(
                    f"the input for {spec.name} has {len(issues)} problem(s)"
                    + (f"; first: {first.path or '/'} {first.message}" if first else ""),
                    fix=first.fix if first else None,
                    details=details,
                ) from None
        returned = spec.fn(args, ctx)
        wrapped = returned if isinstance(returned, ToolResult) else ToolResult(result=returned)
        value = wrapped.result
        if not isinstance(value, BaseModel):
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"tool {spec.name} returned {type(value).__name__}, expected {spec.output.__name__}"
                )
            value = spec.output.model_validate(dict(value))
        elif not isinstance(value, spec.output):
            value = spec.output.model_validate(_dump(value))
        images = [str(path) for path in wrapped.images]
        result, ceiling_note = _within_ceiling(spec.name, _dump_result(value), ctx.config)
        envelope = Envelope(
            status="ok",
            result=result,
            verified=wrapped.verified,
            warnings=_cap_warnings([*wrapped.warnings, *([ceiling_note] if ceiling_note else [])]),
            receipt=wrapped.receipt,
            elapsed_ms=_elapsed_ms(started),
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        envelope = envelope_for_exception(exc, elapsed_ms=_elapsed_ms(started), config=ctx.config)
        if envelope.error is not None and envelope.error.code == "internal":
            ctx.logger.exception("tool %s failed", name)
    _log_call(ctx, name, envelope, images)
    if images:
        envelope._images = list(images)
    return envelope


def images_of(envelope: Envelope) -> list[str]:
    """The image files a tool attached to the envelope :func:`call_tool` just returned.

    The MCP server calls this once, right after ``call_tool``, to attach each
    file as an image block. The list is cleared when it is read. It is held on
    the envelope itself: a table keyed by ``id(envelope)`` handed a refused
    envelope the images of an earlier, collected one whose id it reused.
    """
    images, envelope._images = envelope._images, []
    return images


# ---------------------------------------------------------------- JSON Schema export


def _compact(node: Any, *, in_properties: bool = False) -> Any:
    """Drop titles, collapse ``X | null`` and drop ``additionalProperties: true`` so the schema costs fewer tokens."""
    if isinstance(node, list):
        return [_compact(item) for item in node]
    if not isinstance(node, dict):
        return node
    if in_properties:
        return {key: _compact(value) for key, value in node.items()}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key == "additionalProperties" and value is True:
            continue
        out[key] = _compact(
            value, in_properties=key in ("properties", "$defs", "patternProperties")
        )
    any_of = out.get("anyOf")
    if isinstance(any_of, list):
        rest = [m for m in any_of if not (isinstance(m, dict) and m.get("type") == "null")]
        if len(rest) < len(any_of):
            if out.get("default", "") is None:
                out.pop("default")
            if len(rest) == 1 and isinstance(rest[0], dict):
                out.pop("anyOf")
                for key, value in rest[0].items():
                    out.setdefault(key, value)
            else:
                out["anyOf"] = rest
    return out


def input_schema(model: type[BaseModel], *, compact: bool = True) -> dict[str, Any]:
    """JSON Schema (2020-12) of a tool's input model, as MCP's ``inputSchema`` wants it."""
    schema = model.model_json_schema(by_alias=True, mode="validation")
    if compact:
        schema = _compact(schema)
        schema.pop("description", None)
    schema.setdefault("type", "object")
    return dict(schema)


def tool_input_schemas(*, compact: bool = True) -> dict[str, dict[str, Any]]:
    """Input JSON Schema of every tool in the contract table, by tool name. Needs no tool to be implemented."""
    return {row.name: input_schema(row.input, compact=compact) for row in TOOL_TABLE}


def _json_type(node: Any) -> dict[str, Any]:
    """The bare JSON type of a property schema: no descriptions, no nested shapes."""
    if not isinstance(node, dict):
        return {}
    if "$ref" in node or "properties" in node:
        return {"type": "object"}
    for key in ("anyOf", "oneOf"):
        members = node.get(key)
        if isinstance(members, list):
            kinds = [_json_type(m).get("type") for m in members]
            unique = sorted({k for k in kinds if isinstance(k, str) and k != "null"})
            if len(unique) == 1:
                return {"type": unique[0]}
            return {"type": unique} if unique else {}
    kind = node.get("type")
    if isinstance(kind, str) and kind != "null":
        return {"type": kind}
    return {}


def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The MCP ``outputSchema`` of a tool whose result is ``model``.

    It describes the envelope's ``status`` and the top-level keys of
    ``result`` with their JSON types, and nothing deeper: a client that sends
    schemas to the model pays for every token of this on every turn. No key of
    ``result`` is required, because the registry leaves out fields that hold
    their default. The other envelope keys (``error``, ``verified``,
    ``warnings``, ``receipt``, ``elapsed_ms``) are the same for every tool and
    are documented once, in the server's instructions.
    """
    schema = model.model_json_schema(by_alias=True, mode="serialization")
    properties = {key: _json_type(node) for key, node in (schema.get("properties") or {}).items()}
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "result": {"type": "object", "properties": properties},
        },
    }


def tool_annotations(row: ToolSlot | ToolSpec) -> dict[str, bool]:
    """MCP ``ToolAnnotations`` for a tool.

    ``readOnlyHint`` is true for a tool whose only writes go to cutscene's own
    cache. A tool that writes into the output root says so, with
    ``destructiveHint`` false (nothing is overwritten without ``overwrite``)
    and its ``idempotentHint``. ``openWorldHint`` is false unless the tool can
    reach the network.
    """
    out: dict[str, bool] = {"readOnlyHint": not row.writes}
    if row.writes:
        out["destructiveHint"] = False
        out["idempotentHint"] = row.idempotent
    out["openWorldHint"] = row.open_world
    return out


def mcp_tools(
    rows: Iterable[ToolSlot | ToolSpec] | None = None, *, core_only: bool = False
) -> list[dict[str, Any]]:
    """The ``tools`` array of an MCP ``tools/list`` response.

    By default it covers the whole contract table, implemented or not, which
    is what the token budget test counts. The MCP server passes
    ``list_tools()`` so that only tools that loaded are advertised.
    ``core_only`` keeps the tools an edit loop calls on every pass.
    """
    out = []
    for row in rows if rows is not None else TOOL_TABLE:
        if core_only and not row.core:
            continue
        entry: dict[str, Any] = {
            "name": row.name,
            "description": row.summary,
            "inputSchema": input_schema(row.input),
        }
        if row.core:
            # Rule 31: the tools of every edit pass load with the session, so a
            # client with tool search never spends a turn finding them.
            entry["outputSchema"] = output_schema(row.output)
            entry["annotations"] = tool_annotations(row)
            entry["_meta"] = {"anthropic/alwaysLoad": True}
        else:
            # The output schemas of tools outside the core give way first, so
            # the whole list stays under ALL_TOOLS_BUDGET (TOKEN_EFFICIENCY.md
            # section 2.3); their results still follow the models.
            entry["annotations"] = tool_annotations(row)
        out.append(entry)
    return out

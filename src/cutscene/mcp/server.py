"""``cutscene mcp``: the tool registry served over MCP's stdio transport.

The server is built on the official SDK's low-level ``Server`` (``mcp>=1.25,<2``).
What it serves:

- ``tools/list`` is exactly :func:`listed_tools`: the registry's MCP entries
  for the tools that loaded, the core nine by default (``--tools all`` for
  every tool), in the table's order. In ``text`` result mode (the default) the
  entries carry no ``outputSchema``, because the MCP specification asks a
  server that declares an output schema to return matching structured
  content, and a text-mode server returns none. The list is fixed at start,
  so it is byte-identical across processes and across profiles.
- ``tools/call`` runs :func:`cutscene.tools.registry.call_tool` in a worker
  thread, so calls sent in one turn run at the same time. Progress reports
  become ``notifications/progress`` (at most one a second) when the request
  carries a progress token, and ``notifications/cancelled`` turns the call's
  ``cancelled`` flag true, so a long tool stops at its next check and the call
  returns ``error`` with code ``cancelled``.
- Replies hand the model each result once. ``text`` mode: one text block with
  the compact envelope as JSON, plus one image block per attached contact
  sheet, and no ``structuredContent``. ``structured`` mode: the envelope's one
  line as text (the compact JSON of ``error`` when the call did not return
  ``ok``) and the compact envelope as ``structuredContent``.
- ``--handed-budget N`` caps what the server adds to the agent's context: it
  sums the estimated tokens of every result it returns plus the image tokens
  of every sheet. From 80% of N each result carries one warning; the first
  result that would pass N, and every result after it, keeps only its verdict
  and paths (:data:`HANDED_KEEP`), carries no image and is at most 150 tokens.
- The server's instructions are ``cutscene.profiles.server_instructions`` of the
  session's profile, and the prompt ``edit_from_brief`` returns the profile's
  agent guide, then the brief, then the footage line. The profile is fixed for
  the life of the process.
- Resources: the edl/1 and style/1 schemas, a pack's brief rendered at the
  session's profile, and a render's receipt by its output folder relative to
  the output root. A resource outside the roots is refused like a tool path.
- With a call log (``call_log`` of :func:`build_server`, or
  ``CUTSCENE_CALL_LOG``) the server appends a header line with the size of the
  list it serves before any call line.

The module imports ``mcp`` only inside the functions that need it, so the CLI
lists the ``mcp`` command without the extra installed. Nothing is written to
stdout except protocol messages: :func:`serve` moves file descriptor 1 to
stderr for the life of the server and gives the transport a private copy of the
real stdout, so a stray print in any library cannot corrupt the stream.

Error codes this module uses: ``not_found`` (a tool this server does not list,
an unknown resource or prompt), ``invalid_input``, ``path_outside_roots``,
``no_roots``, ``no_output_root``, ``cancelled``, ``unavailable`` (the ``mcp``
extra is missing).
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from cutscene import __version__
from cutscene.config import Config, data_dir, explicit_config, load_config
from cutscene.errors import (
    CutsceneError,
    InvalidInput,
    NotFound,
    PathRefused,
    Unavailable,
    reinstall_hint,
)
from cutscene.schemas.cost import DEFAULT_PROFILE, PROFILES, Profile
from cutscene.tokens import estimate_tokens, json_tokens
from cutscene.tools.registry import (
    ENV_CALL_LOG,
    Envelope,
    ToolContext,
    call_tool,
    command,
    envelope_for_exception,
    images_of,
    list_tools,
    mcp_tools,
)
from cutscene.tools.table import DEFAULT_MCP_LIST

if TYPE_CHECKING:
    from mcp.server.lowlevel import Server

__all__ = [
    "HANDED_KEEP",
    "PROMPTS",
    "RESOURCES",
    "build_server",
    "listed_tools",
    "serve",
]

ToolsChoice = Literal["core", "all"]
ResultMode = Literal["text", "structured"]
_DEFAULT_TOOLS: ToolsChoice = "all" if DEFAULT_MCP_LIST == "all" else "core"

RESOURCES: tuple[str, ...] = (
    "cutscene://schema/edl/1",
    "cutscene://schema/style/1",
    "cutscene://packs/{name}/brief",
    "cutscene://runs/{id}/receipt",
)
"""The resources the server reads: two schemas and two templates."""

PROMPTS: tuple[str, ...] = ("edit_from_brief",)
"""The prompts the server offers when the profiles module is installed."""

HANDED_KEEP: tuple[str, ...] = (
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
"""Result keys a result keeps once the handed budget is spent: the verdict, counts and paths."""

HANDED_WARN_SHARE = 0.8
"""Share of the handed budget from which every result carries the budget line."""

HANDED_SPENT_LIMIT = 150
"""Most tokens a result may take once the handed budget is spent."""

PROGRESS_MIN_INTERVAL_S = 1.0
"""Least time between two progress notifications of one call."""

_PROGRESS_POLL_S = 0.2
_SPENT_TARGET = 132
"""Estimated tokens a spent result is cut to: 150 less the estimate's 9% worst error."""

_CLIP_SPENT_TEXT = 160
_PACK_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
_SHORT_NAMES: dict[str, Profile] = {
    "lean": "token_min",
    "quality": "quality_max",
    "max": "token_max",
}
_SCHEMA_RESOURCES: dict[str, tuple[str, str, str]] = {
    "cutscene://schema/edl/1": ("edl", "edl/1 schema", "JSON Schema of an edit list."),
    "cutscene://schema/style/1": (
        "style",
        "style/1 schema",
        "JSON Schema of measured style targets.",
    ),
}
_PACK_PREFIX = "cutscene://packs/"
_PACK_SUFFIX = "/brief"
_RUN_PREFIX = "cutscene://runs/"
_RUN_SUFFIX = "/receipt"
_RESOURCE_NOT_FOUND = -32002

_log = logging.getLogger("cutscene.mcp")


# ---------------------------------------------------------------- profiles


def _profiles_module() -> Any | None:
    """``cutscene.profiles`` (module T1), or ``None`` when this build does not have it."""
    try:
        return importlib.import_module("cutscene.profiles")
    except ImportError:
        return None


def canonical_profile(name: str) -> Profile:
    """The stored name of a profile typed as ``lean``, ``quality`` or ``max`` (or already canonical).

    Uses ``cutscene.profiles.canonical`` when it is installed. Raises
    :class:`InvalidInput` for an unknown name, with the six spellings in the fix.
    """
    module = _profiles_module()
    if module is not None:
        return cast(Profile, module.canonical(name))
    text = name.strip().lower()
    if text in PROFILES:
        return cast(Profile, text)
    if text in _SHORT_NAMES:
        return _SHORT_NAMES[text]
    spellings = [*_SHORT_NAMES, *PROFILES]
    raise InvalidInput(
        f"profile {name!r} is not one of {', '.join(spellings)}",
        fix="use lean, quality or max (or token_min, quality_max, token_max); quality is the default",
    )


def session_profile(config: Config) -> Profile:
    """The profile a server built on ``config`` runs under.

    ``cutscene.profiles.current(config)`` when it is installed; otherwise the
    config's ``profile`` field when it has one, then ``CUTSCENE_PROFILE``,
    then the default.
    """
    module = _profiles_module()
    if module is not None:
        return cast(Profile, module.current(config))
    value = getattr(config, "profile", None)
    if isinstance(value, str) and value:
        return canonical_profile(value)
    env = os.environ.get("CUTSCENE_PROFILE", "").strip()
    return canonical_profile(env) if env else DEFAULT_PROFILE


def _with_profile(config: Config, profile: Profile) -> Config:
    """``config`` with its ``profile`` field set, when the field exists in this build."""
    if "profile" in type(config).model_fields:
        return config.model_copy(update={"profile": profile})
    return config


def _with_shipped_packs(config: Config) -> Config:
    """Add the packs that ship with cutscene to ``pack_dirs``, so their reference frames are readable."""
    shipped = data_dir("packs")
    if not shipped.is_dir() or shipped in config.pack_dirs:
        return config
    return config.model_copy(update={"pack_dirs": (*config.pack_dirs, shipped)})


# ---------------------------------------------------------------- the tool list


def listed_tools(tools: ToolsChoice, *, result_mode: ResultMode) -> list[dict[str, Any]]:
    """The ``tools`` array of this server's ``tools/list`` response.

    ``structured``: ``registry.mcp_tools(list_tools(), core_only=tools == "core")``
    unchanged. ``text``: the same entries without ``outputSchema``. Only tools
    that loaded are listed, in the table's order.
    """
    if tools not in ("core", "all"):
        raise InvalidInput(f"tools must be core or all, not {tools!r}", fix="use core or all")
    if result_mode not in ("text", "structured"):
        raise InvalidInput(
            f"result_mode must be text or structured, not {result_mode!r}",
            fix="use text or structured",
        )
    entries = mcp_tools(list_tools(), core_only=tools == "core")
    if result_mode == "text":
        return [{k: v for k, v in entry.items() if k != "outputSchema"} for entry in entries]
    return entries


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


# ---------------------------------------------------------------- handed budget


@dataclass
class HandedBudget:
    """What the server has handed the agent, against ``--handed-budget``.

    ``total`` sums ``estimate_tokens`` of every result text returned and the
    ``image_tokens["anthropic"]`` of every image attached. The first result
    that would take ``total`` past ``limit`` is cut to its verdict, and so is
    every result after it (``spent``). Safe to call from concurrent calls.
    """

    limit: int
    total: int = 0
    spent: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def apply(self, compact: dict[str, Any], image_tokens: int) -> tuple[dict[str, Any], bool]:
        """Account for one result. Returns the envelope to send and whether its images may go with it."""
        with self._lock:
            full = estimate_tokens(_dumps(compact)) + image_tokens
            if self.spent or self.total + full > self.limit:
                self.spent = True
                small = self._spent(compact)
                self.total += estimate_tokens(_dumps(small))
                return small, False
            projected = self.total + full
            if projected >= HANDED_WARN_SHARE * self.limit:
                # The line counts itself: settle on the total that includes it.
                plain = compact
                for _ in range(4):
                    compact = self._with_line(plain, projected)
                    settled = self.total + estimate_tokens(_dumps(compact)) + image_tokens
                    if settled == projected:
                        break
                    projected = settled
            self.total = projected
            return compact, True

    def _with_line(self, compact: dict[str, Any], projected: int) -> dict[str, Any]:
        out = dict(compact)
        line = f"handed {projected:,} of {self.limit:,} tokens"
        out["warnings"] = [*compact.get("warnings", []), line]
        if "elapsed_ms" in out:
            out["elapsed_ms"] = out.pop("elapsed_ms")
        return out

    def _spent(self, compact: dict[str, Any]) -> dict[str, Any]:
        """The verdict and paths of a result, at most 150 tokens, saying the budget is spent."""
        kept: dict[str, Any] = {}
        result = compact.get("result")
        if isinstance(result, dict):
            kept = {key: result[key] for key in HANDED_KEEP if key in result}
        error = compact.get("error")
        small_error: dict[str, Any] | None = None
        if isinstance(error, dict):
            small_error = {"code": error.get("code", "error")}
            for key in ("message", "fix"):
                if isinstance(error.get(key), str):
                    small_error[key] = _clip(error[key], _CLIP_SPENT_TEXT)
        line = (
            f"budget spent: {self.total:,} of {self.limit:,} tokens handed; "
            "this result keeps only its verdict and paths, and no image"
        )

        def build() -> dict[str, Any]:
            out: dict[str, Any] = {"status": compact.get("status", "ok")}
            if result is not None:
                out["result"] = dict(kept)
            if small_error is not None:
                out["error"] = small_error
            out["warnings"] = [line]
            out["elapsed_ms"] = compact.get("elapsed_ms", 0)
            return out

        small = build()
        if small_error is not None and estimate_tokens(_dumps(small)) > _SPENT_TARGET:
            for key in ("fix", "message"):
                if key in small_error:
                    small_error[key] = _clip(small_error[key], 60)
            small = build()
        while kept and estimate_tokens(_dumps(small)) > _SPENT_TARGET:
            kept.pop(next(reversed(kept)))
            small = build()
        # Text the estimate undercounts (hex names, digit runs) can still be over:
        # shorten the fix, then the message, and drop them last; the code stays.
        for limit in (24, 0):
            for key in ("fix", "message"):
                if small_error is None or estimate_tokens(_dumps(small)) <= _SPENT_TARGET:
                    return small
                if key in small_error:
                    if limit:
                        small_error[key] = _clip(small_error[key], limit)
                    else:
                        del small_error[key]
                    small = build()
        return small


def _image_tokens(compact: dict[str, Any]) -> int:
    result = compact.get("result")
    if isinstance(result, dict):
        tokens = result.get("image_tokens")
        if isinstance(tokens, dict) and isinstance(tokens.get("anthropic"), int):
            return int(tokens["anthropic"])
        width, height = result.get("width"), result.get("height")
        if isinstance(width, int) and isinstance(height, int):
            return math.ceil(width / 28) * math.ceil(height / 28)
    return 0


# ---------------------------------------------------------------- calls in flight


class _Calls:
    """Cancel flags of the ``tools/call`` requests in flight, by JSON-RPC request id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flags: dict[str | int, threading.Event] = {}

    def register(self, request_id: str | int) -> None:
        with self._lock:
            self._flags.setdefault(request_id, threading.Event())

    def flag(self, request_id: str | int) -> threading.Event:
        with self._lock:
            return self._flags.setdefault(request_id, threading.Event())

    def cancel(self, request_id: object) -> bool:
        """Set the flag of a call in flight. False when no such call is in flight."""
        if not isinstance(request_id, (str, int)):
            return False
        with self._lock:
            flag = self._flags.get(request_id)
        if flag is None:
            return False
        flag.set()
        return True

    def finish(self, request_id: str | int) -> None:
        with self._lock:
            self._flags.pop(request_id, None)

    def cancel_all(self) -> None:
        with self._lock:
            flags = list(self._flags.values())
        for flag in flags:
            flag.set()


class _Progress:
    """The latest progress report of one call, written by the worker thread and read by the pump."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.latest: tuple[float, float | None, str] | None = None
        self.version = 0

    def __call__(self, done: float, total: float | None, message: str) -> None:
        with self._lock:
            self.latest = (float(done), None if total is None else float(total), message)
            self.version += 1

    def snapshot(self) -> tuple[tuple[float, float | None, str] | None, int]:
        with self._lock:
            return self.latest, self.version


@dataclass
class ServerState:
    """What one server keeps between requests."""

    config: Config
    tools: ToolsChoice
    result_mode: ResultMode
    profile: Profile
    listed: list[dict[str, Any]]
    call_log: Path | None
    handed: HandedBudget | None
    calls: _Calls = field(default_factory=_Calls)

    @property
    def names(self) -> list[str]:
        return [str(entry["name"]) for entry in self.listed]

    def intercept(self, message: Any) -> bool:
        """Note a ``tools/call`` request, and swallow a cancel aimed at one in flight.

        Returns True when the message must not reach the SDK's session: the
        call's cancel flag is set instead, so the tool stops at its next check
        and its ``cancelled`` envelope is the reply.
        """
        from mcp import types

        root = getattr(getattr(message, "message", None), "root", None)
        if isinstance(root, types.JSONRPCRequest) and root.method == "tools/call":
            self.calls.register(root.id)
            return False
        if isinstance(root, types.JSONRPCNotification) and root.method == "notifications/cancelled":
            params = root.params or {}
            return self.calls.cancel(params.get("requestId"))
        return False


# ---------------------------------------------------------------- replies


def _run_call(
    name: str, arguments: Mapping[str, Any], ctx: ToolContext
) -> tuple[Envelope, list[str]]:
    """One tool call in the worker thread: the envelope and the images it attached."""
    envelope = call_tool(name, arguments, ctx)
    return envelope, images_of(envelope)


def _image_block(path: str, config: Config) -> Any | None:
    from mcp import types

    file = Path(path)
    if not file.is_absolute():
        file = config.base_dir / file
    try:
        data = file.read_bytes()
    except OSError as exc:
        _log.warning("could not attach image %s: %s", path, exc.strerror or exc)
        return None
    suffix = file.suffix.lower()
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        suffix, "image/png"
    )
    return types.ImageContent(
        type="image", data=base64.b64encode(data).decode("ascii"), mimeType=mime
    )


def build_reply(
    name: str,
    envelope: Envelope,
    images: Sequence[str],
    state: ServerState,
) -> Any:
    """The ``CallToolResult`` for one envelope in the server's result mode, after the handed budget."""
    from mcp import types

    compact = envelope.to_compact_dict()
    attach = list(images)
    if state.handed is not None:
        compact, keep_images = state.handed.apply(compact, _image_tokens(compact) if attach else 0)
        if not keep_images:
            attach = []
    content: list[Any] = []
    is_error = compact.get("status") != "ok"
    structured: dict[str, Any] | None = None
    if state.result_mode == "text":
        content.append(types.TextContent(type="text", text=_dumps(compact)))
    else:
        if is_error and isinstance(compact.get("error"), dict):
            text = _dumps(compact["error"])
        else:
            text = Envelope.model_validate(compact).one_line(name)
        content.append(types.TextContent(type="text", text=text))
        structured = compact
    for path in attach:
        block = _image_block(path, state.config)
        if block is not None:
            content.append(block)
    return types.CallToolResult(content=content, structuredContent=structured, isError=is_error)


# ---------------------------------------------------------------- resources and prompt


def _mcp_error(exc: CutsceneError) -> Exception:
    """A resource or prompt failure as an MCP error whose data holds the status, code and fix."""
    from mcp.shared.exceptions import McpError

    from mcp import types

    data: dict[str, Any] = {"status": exc.status, "code": exc.code}
    if exc.fix:
        data["fix"] = exc.fix
    number = _RESOURCE_NOT_FOUND if isinstance(exc, NotFound) else types.INVALID_PARAMS
    return McpError(types.ErrorData(code=number, message=exc.message, data=data))


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def read_resource_text(uri: str, state: ServerState) -> tuple[str, str]:
    """The text and MIME type of one resource. Raises the typed errors of ``cutscene.errors``."""
    config = state.config
    if uri in _SCHEMA_RESOURCES:
        from cutscene.schemas import catalog

        name = _SCHEMA_RESOURCES[uri][0]
        return catalog.dumps(catalog.build(name)), "application/schema+json"
    if uri.startswith(_PACK_PREFIX) and uri.endswith(_PACK_SUFFIX):
        name = urllib.parse.unquote(uri[len(_PACK_PREFIX) : -len(_PACK_SUFFIX)])
        if not _PACK_NAME.match(name):
            raise InvalidInput(
                f"{name!r} is not a pack name",
                fix="name a pack folder, such as cutscene://packs/example-studio/brief",
            )
        from cutscene.packs.brief import render_brief
        from cutscene.packs.load import load_pack

        bundle = load_pack(name, config)
        return render_brief(bundle, profile=state.profile).text, "text/markdown"
    if uri.startswith(_RUN_PREFIX) and uri.endswith(_RUN_SUFFIX):
        run_id = urllib.parse.unquote(uri[len(_RUN_PREFIX) : -len(_RUN_SUFFIX)]).strip("/")
        if config.output_root is None:
            raise PathRefused(
                "this server has no output root, so it has no receipts",
                code="no_output_root",
                fix="start cutscene mcp with --out DIR",
            )
        if not run_id:
            raise InvalidInput(
                "the run id is empty",
                fix="use the output folder relative to the output root, such as cutscene://runs/edit/draft/receipt",
            )
        out_root = config.output_root.resolve()
        real = config.resolve_read(config.output_root / run_id / "receipt.json", kind="file")
        if not _inside(real, out_root):
            raise PathRefused(
                f"{run_id} is outside the output root",
                code="path_outside_roots",
                fix="name an output folder inside the output root, relative to it",
            )
        return real.read_text(encoding="utf-8"), "application/json"
    raise NotFound(
        f"there is no resource {uri}",
        fix="read one of: " + ", ".join(RESOURCES),
    )


def prompt_text(name: str, arguments: Mapping[str, str] | None, profile: Profile) -> str:
    """The text of a prompt: the profile's guide, then the brief, then the footage line."""
    if name not in PROMPTS:
        raise NotFound(f"there is no prompt named {name!r}", fix="use edit_from_brief")
    module = _profiles_module()
    if module is None:
        raise Unavailable(
            "the edit_from_brief prompt needs cutscene.profiles, which this build lacks",
            feature="profiles",
            fix="install a cutscene build that includes cutscene/profiles.py",
        )
    args = dict(arguments or {})
    missing = [key for key in ("brief", "footage") if not str(args.get(key, "")).strip()]
    if missing:
        raise InvalidInput(
            f"edit_from_brief needs {' and '.join(missing)}",
            fix='pass brief (the job in words) and footage (a folder or paths), such as footage "clips/"',
        )
    guide = str(module.guide(profile)).rstrip("\n")
    brief = str(args["brief"]).strip()
    footage = str(args["footage"]).strip()
    return f"{guide}\n\n{brief}\n\nFootage: {footage}\n"


# ---------------------------------------------------------------- the server


def _call_log_path(call_log: Path | None) -> Path | None:
    if call_log is not None:
        return Path(call_log).expanduser()
    env = os.environ.get(ENV_CALL_LOG, "").strip()
    return Path(env).expanduser() if env else None


def _write_header(state: ServerState) -> None:
    if state.call_log is None:
        return
    line = {
        "tool": "tools/list",
        "surface": "mcp",
        "profile": state.profile,
        "result_mode": state.result_mode,
        "tools": len(state.listed),
        "list_tokens": json_tokens({"tools": state.listed}),
    }
    try:
        state.call_log.parent.mkdir(parents=True, exist_ok=True)
        with state.call_log.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(line) + "\n")
    except OSError as exc:
        _log.warning("could not write the call log %s: %s", state.call_log, exc.strerror or exc)


def build_server(
    config: Config,
    *,
    tools: ToolsChoice = _DEFAULT_TOOLS,
    call_log: Path | None = None,
    result_mode: ResultMode = "text",
    handed_budget: int | None = None,
) -> Server[Any, Any]:
    """An ``mcp.server.lowlevel.Server`` that serves the registry under ``config``.

    The profile is ``session_profile(config)``. The shipped packs folder joins
    ``pack_dirs``. With a call log (``call_log``, else ``CUTSCENE_CALL_LOG``)
    the header line is appended now. Raises :class:`Unavailable` when the
    ``mcp`` extra is missing and :class:`InvalidInput` for a bad option.
    """
    try:
        from mcp.server.lowlevel import Server

        from mcp import types
    except ImportError:
        raise Unavailable(
            "the MCP server needs the mcp package",
            feature="mcp",
            fix=reinstall_hint(),
        ) from None
    if handed_budget is not None and handed_budget < 1:
        raise InvalidInput(
            f"handed_budget must be a positive number of tokens, not {handed_budget}",
            fix="use --handed-budget 15000, or leave it out",
        )
    config = _with_shipped_packs(config)
    profile = session_profile(config)
    profiles = _profiles_module()
    state = ServerState(
        config=config,
        tools=tools,
        result_mode=result_mode,
        profile=profile,
        listed=listed_tools(tools, result_mode=result_mode),
        call_log=_call_log_path(call_log),
        handed=HandedBudget(handed_budget) if handed_budget else None,
    )
    instructions = str(profiles.server_instructions(profile)) if profiles is not None else None
    server: Server[Any, Any] = Server("cutscene", version=__version__, instructions=instructions)
    tool_models = [types.Tool.model_validate(entry) for entry in state.listed]
    handlers: dict[type, Callable[[Any], Awaitable[Any]]] = {}

    async def list_tools_handler(req: Any) -> Any:
        return types.ServerResult(types.ListToolsResult(tools=list(tool_models)))

    async def call_tool_handler(req: Any) -> Any:
        return types.ServerResult(await _handle_call(server, state, req))

    async def list_resources_handler(req: Any) -> Any:
        resources = [
            types.Resource(
                uri=uri,
                name=label,
                description=text,
                mimeType="application/schema+json",
            )
            for uri, (_, label, text) in _SCHEMA_RESOURCES.items()
        ]
        return types.ServerResult(types.ListResourcesResult(resources=resources))

    async def list_templates_handler(req: Any) -> Any:
        templates = [
            types.ResourceTemplate(
                uriTemplate=RESOURCES[2],
                name="pack brief",
                description="A pack's brief at this session's profile.",
                mimeType="text/markdown",
            ),
            types.ResourceTemplate(
                uriTemplate=RESOURCES[3],
                name="render receipt",
                description="receipt.json of an output folder, named relative to the output root.",
                mimeType="application/json",
            ),
        ]
        return types.ServerResult(types.ListResourceTemplatesResult(resourceTemplates=templates))

    async def read_resource_handler(req: Any) -> Any:
        import anyio

        uri = str(req.params.uri)
        try:
            text, mime = await anyio.to_thread.run_sync(read_resource_text, uri, state)
        except CutsceneError as exc:
            raise _mcp_error(exc) from None
        contents = [types.TextResourceContents(uri=req.params.uri, text=text, mimeType=mime)]
        return types.ServerResult(types.ReadResourceResult(contents=contents))

    handlers[types.ListToolsRequest] = list_tools_handler
    handlers[types.CallToolRequest] = call_tool_handler
    handlers[types.ListResourcesRequest] = list_resources_handler
    handlers[types.ListResourceTemplatesRequest] = list_templates_handler
    handlers[types.ReadResourceRequest] = read_resource_handler

    if profiles is not None:

        async def list_prompts_handler(req: Any) -> Any:
            prompt = types.Prompt(
                name=PROMPTS[0],
                description="The agent guide for this session's profile, with your brief and footage.",
                arguments=[
                    types.PromptArgument(
                        name="brief", description="The job, in words.", required=True
                    ),
                    types.PromptArgument(
                        name="footage",
                        description="The footage folder or paths, relative to the project.",
                        required=True,
                    ),
                ],
            )
            return types.ServerResult(types.ListPromptsResult(prompts=[prompt]))

        async def get_prompt_handler(req: Any) -> Any:
            try:
                text = prompt_text(req.params.name, req.params.arguments, state.profile)
            except CutsceneError as exc:
                raise _mcp_error(exc) from None
            message = types.PromptMessage(
                role="user", content=types.TextContent(type="text", text=text)
            )
            return types.ServerResult(
                types.GetPromptResult(description="Editing with cutscene", messages=[message])
            )

        handlers[types.ListPromptsRequest] = list_prompts_handler
        handlers[types.GetPromptRequest] = get_prompt_handler

    server.request_handlers.update(handlers)
    server.cutscene_state = state  # type: ignore[attr-defined]
    _write_header(state)
    return server


def server_state(server: Any) -> ServerState:
    """The state :func:`build_server` attached to its server."""
    state = getattr(server, "cutscene_state", None)
    if not isinstance(state, ServerState):
        raise InvalidInput("this server was not built by build_server", fix="use build_server")
    return state


async def _pump_progress(
    session: Any,
    token: str | int,
    request_id: str | int,
    progress: _Progress,
    stop: Any,
) -> None:
    """Send the call's progress, at most once a second and only when it moved forward."""
    import anyio

    last_at = -math.inf
    last_value: float | None = None
    seen = 0
    while not stop.is_set():
        with anyio.move_on_after(_PROGRESS_POLL_S):
            await stop.wait()
        if stop.is_set():
            return
        latest, version = progress.snapshot()
        if latest is None or version == seen:
            continue
        now = time.monotonic()
        if now - last_at < PROGRESS_MIN_INTERVAL_S:
            continue
        seen = version
        done, total, message = latest
        if last_value is not None and done <= last_value:
            continue
        try:
            await session.send_progress_notification(
                token, done, total, message or None, related_request_id=str(request_id)
            )
        except Exception:  # noqa: BLE001 - progress is best effort
            _log.debug("progress notification failed", exc_info=True)
            return
        last_at, last_value = now, done


async def _handle_call(server: Any, state: ServerState, req: Any) -> Any:
    """Run one ``tools/call`` and build its reply."""
    import anyio

    name = str(req.params.name)
    arguments = dict(req.params.arguments or {})
    request = server.request_context
    request_id = request.request_id
    token = getattr(request.meta, "progressToken", None) if request.meta is not None else None
    flag = state.calls.flag(request_id)
    if name not in state.names and any(spec.name == name for spec in list_tools(load=False)):
        envelope = envelope_for_exception(
            NotFound(
                f"tool {name} is not listed by this server",
                fix="start cutscene mcp with --tools all to list it, or run it as a cutscene command",
            )
        )
        state.calls.finish(request_id)
        return build_reply(name, envelope, [], state)
    progress = _Progress()
    ctx = ToolContext.create(
        state.config,
        logger=logging.getLogger("cutscene"),
        progress=progress,
        cancelled=flag.is_set,
        call_log=state.call_log,
        surface="mcp",
    )
    stop = anyio.Event()
    try:
        async with anyio.create_task_group() as group:
            if token is not None:
                group.start_soon(_pump_progress, request.session, token, request_id, progress, stop)
            try:
                envelope, images = await anyio.to_thread.run_sync(
                    _run_call, name, arguments, ctx, abandon_on_cancel=True
                )
            finally:
                stop.set()
    except BaseException:
        flag.set()
        raise
    finally:
        state.calls.finish(request_id)
    return build_reply(name, envelope, images, state)


async def run_session(server: Any, read_stream: Any, write_stream: Any) -> None:
    """Run ``server`` on a pair of SDK streams, with cancels of tool calls routed to their flags."""
    import anyio
    from mcp.shared.message import SessionMessage

    state = server_state(server)
    send, receive = anyio.create_memory_object_stream[SessionMessage | Exception](16)

    async def pump() -> None:
        async with send:
            async for message in read_stream:
                if state.intercept(message):
                    continue
                await send.send(message)

    try:
        async with anyio.create_task_group() as group:
            group.start_soon(pump)
            await server.run(receive, write_stream, server.create_initialization_options())
            group.cancel_scope.cancel()
    finally:
        state.calls.cancel_all()


# ---------------------------------------------------------------- the command


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutscene mcp",
        description="Serve cutscene's tools to an MCP client over stdio.",
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="PATH",
        help="A folder the tools may read. Repeat for more. Read-only.",
    )
    parser.add_argument("--out", metavar="PATH", help="The one folder the tools may write into.")
    parser.add_argument(
        "--tools",
        choices=("core", "all"),
        default=DEFAULT_MCP_LIST,
        help=f"List the core tools or all of them (default {DEFAULT_MCP_LIST}).",
    )
    parser.add_argument(
        "--profile",
        metavar="NAME",
        help="lean, quality or max (default: the configured profile, else quality).",
    )
    parser.add_argument(
        "--result-mode",
        choices=("text", "structured"),
        default="text",
        help="text: the envelope as one JSON text block (default); structured: structuredContent.",
    )
    parser.add_argument(
        "--handed-budget",
        type=int,
        metavar="N",
        help="Most tokens of results and images to hand the agent before results shrink.",
    )
    parser.add_argument(
        "--no-user-config",
        action="store_true",
        help="Read no config file: only --root, --out and --profile apply.",
    )
    parser.add_argument("--config", metavar="PATH", help="Config file to use.")
    return parser


def _expand(path: str) -> str:
    return os.path.expanduser(os.path.expandvars(path)) if path else path


def config_from_args(ns: argparse.Namespace, ctx: ToolContext | None) -> Config:
    """The server's configuration from the command line, with the profile set (see the module docstring)."""
    roots = [_expand(p) for p in ns.root]
    out = _expand(ns.out) if ns.out else None
    base = Path.cwd()
    if ns.no_user_config:
        config = explicit_config(roots, out, base_dir=base)
    else:
        if ns.config:
            config = load_config(_expand(ns.config), cwd=base)
        elif ctx is not None:
            config = ctx.config
        else:
            config = load_config(cwd=base)
        if roots or out:
            config = config.with_roots(
                roots if roots else config.footage_roots,
                out if out else config.output_root,
            )
    profile = canonical_profile(ns.profile) if ns.profile else session_profile(config)
    return _with_profile(config, profile)


def _protocol_stdout() -> Any:
    """A private text stream on the real stdout, with file descriptor 1 pointed at stderr."""
    import io

    import anyio

    sys.stdout.flush()
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    raw = os.fdopen(fd, "wb", buffering=0)
    return anyio.wrap_file(
        io.TextIOWrapper(raw, encoding="utf-8", newline="\n", write_through=True)
    )


@command("mcp", summary="Serve the tools to an MCP client over stdio.")
def serve(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene mcp``: parse the flags, build the server and serve until the client closes stdin."""
    parser = _parser()
    ns = parser.parse_args(argv)
    if ns.handed_budget is not None and ns.handed_budget < 1:
        parser.error("--handed-budget must be a positive number of tokens")
    try:
        import anyio
        from mcp.server.stdio import stdio_server
    except ImportError:
        raise Unavailable(
            "the MCP server needs the mcp package",
            feature="mcp",
            fix=reinstall_hint(),
        ) from None
    config = config_from_args(ns, ctx)
    profile = session_profile(config) if not ns.profile else canonical_profile(ns.profile)
    os.environ["CUTSCENE_PROFILE"] = profile
    server = build_server(
        config,
        tools=ns.tools,
        call_log=ctx.call_log,
        result_mode=ns.result_mode,
        handed_budget=ns.handed_budget,
    )
    stdout = _protocol_stdout()
    state = server_state(server)
    _log.info(
        "serving %d tools (%s, %s mode, profile %s)",
        len(state.listed),
        ns.tools,
        ns.result_mode,
        profile,
    )

    async def main() -> None:
        async with stdio_server(stdout=stdout) as (read_stream, write_stream):
            await run_session(server, read_stream, write_stream)

    try:
        anyio.run(main)
    except Exception as exc:  # noqa: BLE001 - a closed transport at shutdown is a normal exit
        if not _only_closed_streams(exc):
            raise
    return 0


def _only_closed_streams(exc: BaseException) -> bool:
    """True when ``exc`` (or every leaf of an exception group) is a stream closed at shutdown."""
    import anyio

    inner = getattr(exc, "exceptions", None)
    if isinstance(inner, (list, tuple)) and inner:
        return all(_only_closed_streams(e) for e in inner)
    return isinstance(exc, (anyio.ClosedResourceError, anyio.BrokenResourceError))

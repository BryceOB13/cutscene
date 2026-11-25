"""Shared helpers for the MCP server tests (module X1).

Two stand-ins cover modules other builders write at the same time:

- ``cutscene.profiles`` (T1). When the real module does not import, a small
  fake with the four functions the server calls (``canonical``, ``current``,
  ``guide``, ``server_instructions``) is installed in ``sys.modules``. The
  tests use the real module the day it lands.
- Tools of the contract table whose module did not load (R1's two tools
  today). Only the "twelve with --tools all" test asks for them, through
  ``fake_tools=True``; each is registered with the table's own models, so the
  listed entries are exactly the table's.

Servers under test run as subprocesses through a launcher script that installs
the stand-ins it needs and then runs ``cutscene mcp`` through the real CLI.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

FAKE_PROFILES_SOURCE = '''
"""Stand-in for cutscene.profiles (T1) in the X1 tests."""
import os

_SHORT = {"token_min": "lean", "quality_max": "quality", "token_max": "max"}
_CANON = {"lean": "token_min", "quality": "quality_max", "max": "token_max"}


def canonical(name):
    from cutscene.errors import InvalidInput

    text = str(name).strip().lower()
    if text in _SHORT:
        return text
    if text in _CANON:
        return _CANON[text]
    raise InvalidInput(
        "unknown profile " + repr(name),
        fix="use lean, quality, max, token_min, quality_max or token_max",
    )


def current(config=None, *, env=None):
    value = getattr(config, "profile", None) if config is not None else None
    if value:
        return canonical(value)
    environ = os.environ if env is None else env
    text = environ.get("CUTSCENE_PROFILE", "").strip()
    return canonical(text) if text else "quality_max"


def guide(profile):
    short = _SHORT[canonical(profile)]
    return (
        "# Editing with cutscene: profile " + short + "\\n\\n"
        "1. Probe and transcribe the footage folder, one call each.\\n"
        "2. Write the whole edit list once, then call render with the task.\\n"
    )


def server_instructions(profile):
    short = _SHORT[canonical(profile)]
    return (
        "cutscene edits real video from an edit list (edl/1). Profile " + short + ". "
        "Probe and transcribe the footage folder, write edl.json once, render with the task."
    )
'''

LAUNCHER_SOURCE = """
import importlib
import os
import sys

sys.path.insert(0, {support_dir!r})
try:
    importlib.import_module("cutscene.profiles")
except ImportError:
    import _x1_fake_profiles

    sys.modules["cutscene.profiles"] = _x1_fake_profiles
if os.environ.get("X1_FAKE_TOOLS") == "1":
    from cutscene.tools import registry
    from cutscene.tools.table import TOOL_TABLE

    def stand_in(name):
        def fake(args, ctx):
            from cutscene.errors import ToolError

            raise ToolError("stand-in for " + name + " in the X1 tests", code="failed")

        return fake

    missing = registry.load_tools()
    for row in TOOL_TABLE:
        if row.name in missing:
            registry.tool(name=row.name)(stand_in(row.name))
from cutscene.cli import main

sys.exit(main(["mcp", *sys.argv[1:]]))
"""


def fake_profiles_module() -> types.ModuleType:
    """A fresh stand-in ``cutscene.profiles`` module. The caller installs it, for one test only."""
    module = types.ModuleType("cutscene.profiles")
    exec(compile(FAKE_PROFILES_SOURCE, "_x1_fake_profiles.py", "exec"), module.__dict__)
    return module


def real_profiles_installed() -> bool:
    """True when ``cutscene/profiles.py`` exists in the source tree."""
    import cutscene

    return (Path(cutscene.__file__).parent / "profiles.py").is_file()


def write_launcher(folder: Path) -> Path:
    """Write the launcher and the stand-in profiles module into ``folder``; return the launcher."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_x1_fake_profiles.py").write_text(FAKE_PROFILES_SOURCE, encoding="utf-8")
    launcher = folder / "x1_launch.py"
    launcher.write_text(LAUNCHER_SOURCE.format(support_dir=str(folder)), encoding="utf-8")
    return launcher


def copy_project(synth_root: Path, dest: Path) -> Path:
    """A private copy of the generated set to serve as the project folder (``out/`` goes inside it)."""
    shutil.copytree(synth_root, dest)
    return dest


@asynccontextmanager
async def client(
    launcher: Path,
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    extra_env: Mapping[str, str] | None = None,
    errlog: Path | None = None,
) -> AsyncIterator[Any]:
    """An initialized ``mcp.ClientSession`` on a ``cutscene mcp`` subprocess. Yields ``(session, init)``."""
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    merged = dict(env)
    merged.update(extra_env or {})
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(launcher), *args],
        env=merged,
        cwd=str(cwd),
    )
    with open(errlog or os.devnull, "a", encoding="utf-8") as log:
        async with stdio_client(params, errlog=log) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                yield session, init


def dump_tools(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Tools as a client received them, serialized the way the SDK serializes them."""
    return [t.model_dump(by_alias=True, exclude_none=True, mode="json") for t in tools]


def list_bytes(tools: Sequence[Any]) -> str:
    """The received ``tools`` array as compact JSON text, keys in the order they arrived."""
    return json.dumps({"tools": dump_tools(tools)}, separators=(",", ":"), ensure_ascii=False)


def without_timing(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """An envelope without ``elapsed_ms`` and without the result's ``cached`` flag."""
    out = {k: v for k, v in envelope.items() if k != "elapsed_ms"}
    result = out.get("result")
    if isinstance(result, dict):
        out["result"] = {k: v for k, v in result.items() if k != "cached"}
    return out

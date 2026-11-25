"""The contract table: every tool's name, owner, summary, flags and models.

This table is the single statement of the tool surface. The registry fills a
tool's summary, flags and models from it, so the module that implements a tool
writes only ``@tool(name="probe")`` and the function body. The CLI reads the
table to find which module to import for a command, the MCP server builds its
``tools/list`` response from it, and a test counts that response's tokens.

``module`` is the module whose import registers the tool. ``cli`` is the
command name; the tool's own name with hyphens also works.

The surface has a ceiling of 12 tools (DESIGN.md section 6) and a test holds
it. ``core`` marks the nine an edit loop calls on every pass; they are the MCP
server's default list whenever all twelve would break the token budget.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from cutscene.schemas import tools as t

__all__ = [
    "ALL_TOOLS_BUDGET",
    "COMMAND_MODULES",
    "CORE_TOOLS_BUDGET",
    "DEFAULT_MCP_LIST",
    "MAX_TOOLS",
    "TOOL_TABLE",
    "ToolSlot",
    "slot",
]

MAX_TOOLS = 12
"""The most tools the table may hold."""

ALL_TOOLS_BUDGET = 3000
"""Most ``o200k_base`` tokens the ``tools/list`` response may take with every tool listed, output schemas and annotations included (DESIGN.md section 6)."""

CORE_TOOLS_BUDGET = 2600
"""Most tokens the response may take with only the core tools listed.

Raised from 2,500 when the compound render (docs/internals/contracts.md 8.0 item 5) and the
``alwaysLoad`` key (item 6) landed: the core list measured 2,568 tokens.
"""

DEFAULT_MCP_LIST = "core"
"""Which tools ``cutscene mcp`` lists by default: ``core`` or ``all``.

``core`` is the default because a client that sends every schema on every turn
pays for the list again each turn, and the three tools outside the core
(``estimate_cost``, ``reference_analyze``, ``style_match``) are called once per
job at most. ``cutscene mcp --tools all`` lists all twelve. Every tool stays in
the CLI either way.
"""


@dataclass(frozen=True)
class ToolSlot:
    """One row of the contract table.

    ``writes`` is true when the tool writes files the caller asked for into
    the output root; writes to cutscene's own cache do not count, so a tool
    with ``writes`` false is read-only in MCP terms. ``idempotent`` is true
    when a second call with the same arguments changes nothing more.
    ``open_world`` is true only for a tool that can reach the network.
    """

    name: str
    owner: str
    module: str
    cli: str
    summary: str
    writes: bool
    input: type[BaseModel]
    output: type[BaseModel]
    positional: tuple[str, ...] = ()
    core: bool = True
    idempotent: bool = True
    open_world: bool = False


TOOL_TABLE: tuple[ToolSlot, ...] = (
    ToolSlot(
        name="probe",
        owner="M1",
        module="cutscene.core.probe",
        cli="probe",
        summary="Read duration, frame rate, size, rotation and HDR tags of media files, as one table.",
        writes=False,
        input=t.ProbeInput,
        output=t.ProbeOutput,
        positional=("paths",),
    ),
    ToolSlot(
        name="transcribe",
        owner="M2",
        module="cutscene.core.transcribe",
        cli="transcribe",
        summary="Transcribe speech on this machine and return packed text with times. Pass every file in one call.",
        writes=False,
        input=t.TranscribeInput,
        output=t.TranscribeOutput,
        positional=("paths",),
    ),
    ToolSlot(
        name="contact_sheet",
        owner="M1",
        module="cutscene.core.sheets",
        cli="sheet",
        summary="Make one image of labeled frames from one or more videos. Look at it instead of decoding video.",
        writes=False,
        input=t.ContactSheetInput,
        output=t.ContactSheetOutput,
        positional=("paths",),
    ),
    ToolSlot(
        name="beat_grid",
        owner="M3",
        module="cutscene.core.beats",
        cli="beats",
        summary="Find a music track's tempo and beat times.",
        writes=False,
        input=t.BeatGridInput,
        output=t.BeatGridOutput,
        positional=("track",),
    ),
    ToolSlot(
        name="load_context",
        owner="M10",
        module="cutscene.packs.load",
        cli="context",
        summary="Get a context pack's brief: house rules, style targets and licensed assets.",
        writes=False,
        input=t.LoadContextInput,
        output=t.LoadContextOutput,
        positional=("pack",),
    ),
    ToolSlot(
        name="validate_edl",
        owner="M4",
        module="cutscene.core.validate",
        cli="validate",
        summary="Check an edit list before rendering. Every error comes back at once, each with a fix.",
        writes=False,
        input=t.ValidateEdlInput,
        output=t.ValidateEdlOutput,
        positional=("edl",),
    ),
    ToolSlot(
        name="estimate_cost",
        owner="M9",
        module="cutscene.cost.estimate",
        cli="estimate",
        summary="Estimate tokens, dollars and minutes for an edit before running it.",
        writes=False,
        input=t.EstimateCostInput,
        output=t.EstimateCostOutput,
        core=False,
    ),
    ToolSlot(
        name="render",
        owner="M5",
        module="cutscene.core.render",
        cli="render",
        summary="Render an edit list to video files with a provenance row per frame. Draft unless draft is false.",
        writes=True,
        input=t.RenderInput,
        output=t.RenderOutput,
        positional=("edl",),
        idempotent=False,
    ),
    ToolSlot(
        name="run_checks",
        owner="M8",
        module="cutscene.core.checks",
        cli="check",
        summary="Run delivery, content and brief checks on rendered files and list what failed.",
        writes=True,
        input=t.RunChecksInput,
        output=t.RunChecksOutput,
        positional=("out_dir",),
    ),
    ToolSlot(
        name="export",
        owner="C1",
        module="cutscene.connectors",
        cli="export",
        summary="Export an edit list to another format and report what was approximated or dropped.",
        writes=True,
        input=t.ExportInput,
        output=t.ExportOutput,
        positional=("edl",),
    ),
    ToolSlot(
        name="reference_analyze",
        owner="R1",
        module="cutscene.reference",
        cli="reference",
        summary="Measure a reference video's edit style into style.json.",
        writes=True,
        input=t.ReferenceAnalyzeInput,
        output=t.ReferenceAnalyzeOutput,
        positional=("video",),
        core=False,
        idempotent=False,
        open_world=True,
    ),
    ToolSlot(
        name="style_match",
        owner="R1",
        module="cutscene.reference",
        cli="style-match",
        summary="Score how closely a rendered edit matches a measured style.",
        writes=False,
        input=t.StyleMatchInput,
        output=t.StyleMatchOutput,
        positional=("video",),
        core=False,
    ),
)


def slot(name: str) -> ToolSlot | None:
    """The table row for a tool name or a CLI command name, or ``None``."""
    wanted = name.replace("-", "_")
    for row in TOOL_TABLE:
        if wanted in (row.name, row.cli.replace("-", "_")):
            return row
    return None


COMMAND_MODULES: dict[str, tuple[str, ...]] = {
    "mcp": ("cutscene.mcp.server",),
    "demo": ("cutscene.demo",),
    "bench": (
        "cutscene.bench.sets",
        "cutscene.bench.tasks",
        "cutscene.bench.runner",
        "cutscene.bench.review",
        "cutscene.bench.report",
        "cutscene.bench.grid",
        "cutscene.bench.regrade",
    ),
    "pack": ("cutscene.packs.brief", "cutscene.packs.importer"),
    "prices": ("cutscene.cost.prices",),
    "photo": ("cutscene.photo",),
    "guide": ("cutscene.profiles",),
    "refs": ("cutscene.reference",),
}
"""Modules whose import registers the commands of each command group.

A command is registered with ``@command("bench run", summary="...")``; its
first word is the group. ``cutscene bench run`` imports the modules listed for
``bench`` and then looks the command up.
"""

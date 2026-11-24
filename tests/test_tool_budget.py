"""The MCP tool list's token budget (DESIGN.md section 6) and the size of compact results."""

from __future__ import annotations

import json

import pytest

from cutscene.tokens import json_tokens
from cutscene.tools import registry as reg
from cutscene.tools.table import (
    ALL_TOOLS_BUDGET,
    CORE_TOOLS_BUDGET,
    DEFAULT_MCP_LIST,
    TOOL_TABLE,
)

tiktoken = pytest.importorskip("tiktoken", reason="the token budget is counted with tiktoken")


def _list_tokens(core_only: bool) -> int:
    """Tokens of a whole tools/list result as compact JSON, counted with o200k_base."""
    return json_tokens({"tools": reg.mcp_tools(core_only=core_only)})


def test_whole_list_fits_the_budget() -> None:
    total = _list_tokens(core_only=False)
    assert total <= ALL_TOOLS_BUDGET == 3000, (
        f"tools/list with all {len(TOOL_TABLE)} tools is {total} tokens; the budget is {ALL_TOOLS_BUDGET}. "
        "Shorten a description or drop an input field."
    )


def test_core_list_fits_its_budget() -> None:
    total = _list_tokens(core_only=True)
    assert total <= CORE_TOOLS_BUDGET, (
        f"tools/list with the core tools is {total} tokens; the budget is {CORE_TOOLS_BUDGET}"
    )
    assert DEFAULT_MCP_LIST in ("core", "all")


def test_no_single_tool_dominates() -> None:
    for entry in reg.mcp_tools():
        assert json_tokens(entry) <= 400, f"{entry['name']} takes {json_tokens(entry)} tokens"


def test_descriptions_are_one_or_two_sentences() -> None:
    for entry in reg.mcp_tools():
        assert json_tokens(entry["description"]) <= 30, entry["name"]
        for name, prop in entry["inputSchema"]["properties"].items():
            assert json_tokens(prop.get("description", "")) <= 30, f"{entry['name']}.{name}"


def test_counted_payload_is_what_a_client_receives() -> None:
    payload = json.dumps({"tools": reg.mcp_tools()}, separators=(",", ":"))
    assert '"outputSchema"' in payload and '"annotations"' in payload
    assert payload.count('"inputSchema"') == len(TOOL_TABLE)

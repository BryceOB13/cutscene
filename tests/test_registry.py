"""The tool registry: registration rules, the envelope, typed errors and the MCP schemas."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field

from cutscene import errors
from cutscene.config import explicit_config
from cutscene.schemas.base import Model
from cutscene.tools import registry as reg
from cutscene.tools.table import MAX_TOOLS, TOOL_TABLE, slot


class EchoIn(Model):
    text: str = Field(description="Words to echo.")
    times: int = Field(default=1, ge=1, le=5, description="How many times.")
    mode: str = Field(default="ok", description="What to do.")


class EchoOut(Model):
    text: str = Field(description="The echo.")
    count: int = Field(description="Characters returned.")
    note: str | None = Field(default=None, description="Optional note.")
    extras: list[str] = Field(default_factory=list, description="Optional lines.")
    flag: bool = Field(default=False, description="Optional flag.")


@pytest.fixture
def ctx(tmp_path: Path) -> reg.ToolContext:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    return reg.ToolContext.create(config, logger=logging.getLogger("cutscene.test"), surface="test")


@pytest.fixture
def echo() -> Iterator[str]:
    @reg.tool(
        name="zz_echo",
        summary="Echo text back, for the registry tests.",
        input=EchoIn,
        output=EchoOut,
        writes=False,
        positional=("text",),
    )
    def zz_echo(args: EchoIn, ctx: reg.ToolContext) -> Any:
        if args.mode == "refuse":
            raise errors.Refused("not allowed here", fix="ask for something else")
        if args.mode == "path":
            ctx.config.resolve_read("/definitely/outside/the/roots.mov")
        if args.mode == "unavailable":
            raise errors.Unavailable(
                "no engine is installed", feature="asr", fix="pip install 'cutscene[asr]'"
            )
        if args.mode == "contradiction":
            raise errors.Contradiction(
                "the file is 10 frames short",
                result=EchoOut(text="partial", count=7),
                verified={"frames": 90, "wanted": 100},
            )
        if args.mode == "crash":
            raise RuntimeError("boom")
        if args.mode == "bad_output":
            return {"text": 5}
        if args.mode == "cancel":
            ctx.check_cancelled()
        if args.mode == "progress":
            ctx.report(1, 2, "half way")
        out = EchoOut(text=args.text * args.times, count=len(args.text) * args.times)
        if args.mode == "rich":
            return reg.ToolResult(
                result=out,
                verified={"read_back": True},
                warnings=["look at this"],
                receipt="out/receipt.json",
                images=["out/sheet.png"],
            )
        return out

    yield "zz_echo"
    reg.unregister("zz_echo")


# ---------------------------------------------------------------- the contract table


def test_table_stays_within_the_ceiling() -> None:
    assert len(TOOL_TABLE) <= MAX_TOOLS == 12
    names = [row.name for row in TOOL_TABLE]
    assert len(set(names)) == len(names)
    assert len({row.cli for row in TOOL_TABLE}) == len(names)


def test_table_rows_are_well_formed() -> None:
    for row in TOOL_TABLE:
        assert row.summary.endswith("."), row.name
        assert len(row.summary) <= 120, row.name
        assert "\n" not in row.summary
        for field in row.positional:
            assert field in row.input.model_fields, (row.name, field)
        for model in (row.input, row.output):
            for name, info in model.model_fields.items():
                assert info.description, f"{model.__name__}.{name} has no description"


def test_core_list_is_the_edit_loop() -> None:
    core = [row.name for row in TOOL_TABLE if row.core]
    assert core == [
        "probe",
        "transcribe",
        "contact_sheet",
        "beat_grid",
        "load_context",
        "validate_edl",
        "render",
        "run_checks",
        "export",
    ]


def test_slot_lookup_accepts_cli_names() -> None:
    assert slot("sheet") is slot("contact_sheet")
    assert slot("style-match") is slot("style_match")
    assert slot("nope") is None


def test_output_models_follow_the_compact_rules() -> None:
    """An optional output field must default to nothing, so leaving it out of the JSON loses no information."""
    for row in TOOL_TABLE:
        for name, info in row.output.model_fields.items():
            if info.is_required():
                continue
            default = info.get_default(call_default_factory=True)
            assert default in (None, False, 0, 0.0, "", [], {}), (
                f"{row.output.__name__}.{name} defaults to {default!r}; make it required or default it to nothing"
            )
            assert "sha256" not in name, (
                f"{row.output.__name__}.{name}: hashes belong in detail files"
            )


# ---------------------------------------------------------------- registration


def test_registration_rules() -> None:
    with pytest.raises(ValueError):
        reg.tool(name="Bad-Name", summary="X.", input=EchoIn, output=EchoOut)(lambda a, c: None)
    with pytest.raises(TypeError):
        reg.tool(name="zz_missing_models")(lambda a, c: None)
    with pytest.raises(ValueError):
        reg.tool(name="zz_long", summary="x" * 130 + ".", input=EchoIn, output=EchoOut)(
            lambda a, c: None
        )
    with pytest.raises(ValueError):
        reg.tool(name="zz_nodot", summary="No period", input=EchoIn, output=EchoOut)(
            lambda a, c: None
        )
    with pytest.raises(TypeError):
        reg.tool(name="zz_arity", summary="X.", input=EchoIn, output=EchoOut)(lambda a: None)
    with pytest.raises(ValueError):
        reg.tool(name="zz_pos", summary="X.", input=EchoIn, output=EchoOut, positional=("nope",))(
            lambda a, c: None
        )
    with pytest.raises(TypeError):
        # A table tool may not contradict the table.
        reg.tool(name="probe", writes=True)(lambda a, c: None)
    assert "zz_missing_models" not in {t.name for t in reg.list_tools(load=False)}


def test_double_registration_by_another_function_is_refused(echo: str) -> None:
    with pytest.raises(ValueError):

        @reg.tool(name=echo, summary="Another.", input=EchoIn, output=EchoOut)
        def other(args: EchoIn, ctx: reg.ToolContext) -> EchoOut:
            return EchoOut(text="", count=0)


def test_unbuilt_table_tool_is_unavailable_not_missing(ctx: reg.ToolContext) -> None:
    failed = reg.load_tools()
    for name, reason in failed.items():
        assert slot(name) is not None
        assert reason
    missing = next(iter(failed), None)
    if missing is None:
        pytest.skip("every tool of the table is built")
    envelope = reg.call_tool(missing, {}, ctx)
    assert envelope.status == "unavailable"
    assert envelope.error is not None and "not available in this build" in envelope.error.message
    with pytest.raises(errors.NotFound):
        reg.get_tool("no_such_tool")


# ---------------------------------------------------------------- envelopes


def test_ok_envelope_is_compact(echo: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(echo, {"text": "ab", "times": 2}, ctx)
    assert envelope.ok and envelope.status == "ok"
    assert envelope.result == {"text": "abab", "count": 4}
    assert envelope.elapsed_ms >= 0
    full = envelope.to_json_dict()
    assert list(full) == ["status", "result", "verified", "warnings", "receipt", "elapsed_ms"]
    compact = envelope.to_compact_dict()
    assert list(compact) == ["status", "result", "elapsed_ms"]
    assert envelope.result_as(EchoOut).flag is False
    assert envelope.exit_code() == 0


def test_tool_result_fields_reach_the_envelope(echo: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(echo, {"text": "a", "mode": "rich"}, ctx)
    assert envelope.verified == {"read_back": True}
    assert envelope.warnings == ["look at this"]
    assert envelope.receipt == "out/receipt.json"
    assert reg.images_of(envelope) == ["out/sheet.png"]
    assert reg.images_of(envelope) == []
    assert set(envelope.to_compact_dict()) == {
        "status",
        "result",
        "verified",
        "warnings",
        "receipt",
        "elapsed_ms",
    }


def test_model_instance_payload(echo: str, ctx: reg.ToolContext) -> None:
    assert reg.call_tool(echo, EchoIn(text="x"), ctx).result == {"text": "x", "count": 1}


def test_invalid_input_lists_every_problem(echo: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(echo, {"txt": "a", "times": 9}, ctx)
    assert envelope.status == "error"
    assert envelope.error is not None and envelope.error.code == "invalid_input"
    issues = envelope.error.details["issues"]
    by_path = {i["path"]: i for i in issues}
    assert set(by_path) == {"/text", "/txt", "/times"}
    assert by_path["/txt"]["fix"].startswith('rename "txt" to "text"')
    assert "at most 5" in by_path["/times"]["fix"]
    assert envelope.result is None
    assert "result" not in envelope.to_compact_dict()
    assert envelope.exit_code() == 1


@pytest.mark.parametrize(
    ("mode", "status", "code", "exit_code"),
    [
        ("refuse", "refused", "refused", 3),
        ("path", "refused", "path_outside_roots", 3),
        ("unavailable", "unavailable", "unavailable", 4),
        ("crash", "error", "internal", 1),
        ("bad_output", "error", "internal", 1),
        ("cancel", "ok", None, 0),
    ],
)
def test_statuses(
    echo: str, ctx: reg.ToolContext, mode: str, status: str, code: str | None, exit_code: int
) -> None:
    envelope = reg.call_tool(echo, {"text": "a", "mode": mode}, ctx)
    assert envelope.status == status
    assert (envelope.error.code if envelope.error else None) == code
    assert envelope.exit_code() == exit_code
    assert envelope.status in errors.STATUSES


def test_unavailable_names_what_provides_the_feature(echo: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(echo, {"text": "a", "mode": "unavailable"}, ctx)
    assert envelope.error is not None
    assert envelope.error.details["feature"] == "asr"
    assert "cutscene[asr]" in (envelope.error.fix or "")


def test_contradiction_keeps_result_and_readback(echo: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(echo, {"text": "a", "mode": "contradiction"}, ctx)
    assert envelope.status == "contradiction"
    assert envelope.result == {"text": "partial", "count": 7}
    assert envelope.verified == {"frames": 90, "wanted": 100}
    assert envelope.error is not None and envelope.error.code == "readback_mismatch"
    assert envelope.exit_code() == 5


def test_result_with_ok_false_exits_1() -> None:
    assert reg.Envelope(status="ok", result={"ok": False, "errors": 2}).exit_code() == 1
    assert reg.Envelope(status="ok", result={"ok": True}).exit_code() == 0


def test_ffmpeg_errors_map_to_statuses() -> None:
    from cutscene.core import ffmpeg as ff

    missing = reg.envelope_for_exception(ff.FFmpegNotFound("ffmpeg", ["a", "b"]))
    assert missing.status == "unavailable"
    assert missing.error is not None and missing.error.code == "ffmpeg_not_found"
    failed = reg.envelope_for_exception(ff.FFmpegError("ffmpeg", ["ffmpeg", "-x"], 1, "bad", 0.1))
    assert failed.status == "error"
    assert failed.error is not None and failed.error.code == "ffmpeg_failed"
    timed_out = reg.envelope_for_exception(ff.FFmpegTimeout("ffmpeg", ["ffmpeg"], "", 9.0, 5.0))
    assert timed_out.error is not None and timed_out.error.code == "ffmpeg_timeout"
    lacking = reg.envelope_for_exception(ff.Unavailable("zscale", "libzimg"))
    assert lacking.status == "unavailable"
    assert lacking.error is not None and lacking.error.details["feature"] == "zscale"
    assert reg.envelope_for_exception(PermissionError(13, "denied")).error.code == "io_error"  # type: ignore[union-attr]


def test_one_line(echo: str, ctx: reg.ToolContext) -> None:
    ok = reg.call_tool(echo, {"text": "ab"}, ctx).one_line("zz_echo")
    assert ok.startswith("ok zz_echo: ") and "count=2" in ok and "\n" not in ok
    bad = reg.call_tool(echo, {"text": "a", "mode": "refuse"}, ctx).one_line("zz_echo")
    assert bad.startswith("refused zz_echo: refused: not allowed here")
    assert "Fix: ask for something else" in bad
    assert len(bad) <= 240


# ---------------------------------------------------------------- context


def test_cancellation_and_progress(echo: str, tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    seen: list[tuple[float, float | None, str]] = []
    ctx = reg.ToolContext.create(
        config, progress=lambda d, t, m: seen.append((d, t, m)), cancelled=lambda: True
    )
    cancelled = reg.call_tool(echo, {"text": "a", "mode": "cancel"}, ctx)
    assert cancelled.status == "error"
    assert cancelled.error is not None and cancelled.error.code == "cancelled"
    reg.call_tool(echo, {"text": "a", "mode": "progress"}, ctx)
    assert seen == [(1, 2, "half way")]

    def broken(done: float, total: float | None, message: str) -> None:
        raise RuntimeError("receiver down")

    quiet = reg.ToolContext.create(config, progress=broken)
    assert reg.call_tool(echo, {"text": "a", "mode": "progress"}, quiet).ok


def test_call_log_records_result_size(echo: str, tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    log = tmp_path / "logs" / "calls.jsonl"
    ctx = reg.ToolContext.create(config, call_log=log, surface="bench")
    reg.call_tool(echo, {"text": "abc"}, ctx)
    reg.call_tool(echo, {"text": "a", "mode": "rich"}, ctx)
    reg.call_tool(echo, {"text": "a", "mode": "refuse"}, ctx)
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [line["status"] for line in lines] == ["ok", "ok", "refused"]
    assert all(line["tool"] == "zz_echo" and line["surface"] == "bench" for line in lines)
    assert all(line["result_tokens"] > 0 and line["result_bytes"] > 0 for line in lines)
    assert lines[1]["images"] == ["out/sheet.png"]


def test_call_log_from_the_environment(
    echo: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(reg.ENV_CALL_LOG, str(tmp_path / "env.jsonl"))
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    reg.call_tool(echo, {"text": "a"}, reg.ToolContext.create(config))
    assert (tmp_path / "env.jsonl").read_text(encoding="utf-8").count("\n") == 1


# ---------------------------------------------------------------- schemas for MCP


def test_input_schema_is_compact_and_closed(echo: str) -> None:
    schema = reg.get_tool(echo).input_schema()
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["text"]
    assert "title" not in json.dumps(schema)
    assert schema["properties"]["times"] == {
        "default": 1,
        "description": "How many times.",
        "maximum": 5,
        "minimum": 1,
        "type": "integer",
    }


def test_edl_schema_is_never_embedded() -> None:
    for name, schema in reg.tool_input_schemas().items():
        text = json.dumps(schema)
        assert "$defs" not in text and "$ref" not in text, name
        if "edl" in schema.get("properties", {}):
            edl = schema["properties"]["edl"]
            assert edl["anyOf"] == [{"type": "string"}, {"type": "object"}], name


def test_output_schema_names_top_level_keys_only(echo: str) -> None:
    schema = reg.get_tool(echo).output_schema()
    assert schema == {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "result": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "count": {"type": "integer"},
                    "note": {"type": "string"},
                    "extras": {"type": "array"},
                    "flag": {"type": "boolean"},
                },
            },
        },
    }


def test_compact_envelopes_validate_against_the_output_schema(
    echo: str, ctx: reg.ToolContext
) -> None:
    import jsonschema

    schema = reg.get_tool(echo).output_schema()
    for mode in ("ok", "rich", "refuse", "unavailable", "contradiction", "crash"):
        envelope = reg.call_tool(echo, {"text": "a", "mode": mode}, ctx)
        jsonschema.validate(envelope.to_compact_dict(), schema)


def test_annotations_match_the_design() -> None:
    by_name = {t["name"]: t["annotations"] for t in reg.mcp_tools()}
    read_only = {
        "probe",
        "transcribe",
        "contact_sheet",
        "beat_grid",
        "load_context",
        "validate_edl",
        "estimate_cost",
        "style_match",
    }
    for name, ann in by_name.items():
        assert ann["readOnlyHint"] is (name in read_only), name
        if name in read_only:
            assert ann == {"readOnlyHint": True, "openWorldHint": False}
        else:
            assert ann["destructiveHint"] is False, name
    assert by_name["render"]["idempotentHint"] is False
    assert by_name["render"]["openWorldHint"] is False
    assert by_name["run_checks"]["openWorldHint"] is False
    assert by_name["export"]["openWorldHint"] is False
    assert by_name["reference_analyze"]["openWorldHint"] is True


def test_mcp_tools_entries_are_complete() -> None:
    tools = reg.mcp_tools()
    assert [t["name"] for t in tools] == [row.name for row in TOOL_TABLE]
    core = {row.name for row in TOOL_TABLE if row.core}
    for t in tools:
        if t["name"] in core:
            # Core tools load with the session and carry their output schema.
            assert set(t) == {
                "name",
                "description",
                "inputSchema",
                "outputSchema",
                "annotations",
                "_meta",
            }
            assert t["_meta"] == {"anthropic/alwaysLoad": True}
            assert t["outputSchema"]["properties"]["result"]["properties"], t["name"]
        else:
            # Outside the core, output schemas give way first (docs/internals/contracts.md 8.0 item 6).
            assert set(t) == {"name", "description", "inputSchema", "annotations"}
    assert len(reg.mcp_tools(core_only=True)) == 9


# ---------------------------------------------------------------- size limits on what comes back


def test_warnings_are_capped(ctx: reg.ToolContext) -> None:
    @reg.tool(name="zz_noisy", summary="Warn a lot.", input=EchoIn, output=EchoOut)
    def zz_noisy(args: EchoIn, ctx: reg.ToolContext) -> Any:
        lines = [f"warning {i} " + "x" * 400 for i in range(30)]
        return reg.ToolResult(result=EchoOut(text="a", count=1), warnings=lines)

    try:
        envelope = reg.call_tool("zz_noisy", {"text": "a"}, ctx)
    finally:
        reg.unregister("zz_noisy")
    assert len(envelope.warnings) == reg.MAX_WARNINGS == 8
    assert all(len(w) <= 300 for w in envelope.warnings)
    assert envelope.warnings[-1].startswith("and 23 more warnings")


def test_ffmpeg_error_envelope_carries_a_short_tail() -> None:
    from cutscene.core import ffmpeg as ff

    stderr = "\n".join(f"line {i}" for i in range(200))
    envelope = reg.envelope_for_exception(ff.FFmpegError("ffmpeg", ["ffmpeg"], 1, stderr, 0.5))
    assert envelope.error is not None
    tail = envelope.error.details["stderr_tail"].splitlines()
    assert len(tail) <= reg.MAX_STDERR_LINES and tail[-1] == "line 199"
    assert len(envelope.error.message) <= 600


def test_attached_images_never_reach_another_envelope(ctx: reg.ToolContext) -> None:
    # CI (macOS, Nov 24): a refused contact_sheet envelope carried the image of
    # an earlier test's sheet. Images were kept in a table keyed by
    # id(envelope); an envelope nobody read was collected and a new one reused
    # its id. They now live on the envelope.
    @reg.tool(name="zz_picture", summary="Attach an image.", input=EchoIn, output=EchoOut)
    def zz_picture(args: EchoIn, ctx: reg.ToolContext) -> Any:
        return reg.ToolResult(result=EchoOut(text=args.text, count=1), images=["/tmp/x.png"])

    try:
        for _ in range(200):
            reg.call_tool("zz_picture", {"text": "a"}, ctx)  # never read, then collected
            refused = reg.call_tool("zz_picture", {"text": 5}, ctx)
            assert refused.status == "error"
            assert reg.images_of(refused) == []
        kept = reg.call_tool("zz_picture", {"text": "a"}, ctx)
        assert reg.images_of(kept) == ["/tmp/x.png"]
        assert reg.images_of(kept) == []
    finally:
        reg.unregister("zz_picture")

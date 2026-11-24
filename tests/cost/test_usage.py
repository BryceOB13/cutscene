"""Tests for cutscene.cost.usage: transcript parsing and outage detection (M9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from cutscene.cost.usage import classify_outage, parse_claude_code, parse_codex, parse_transcript

FIXTURES = Path(__file__).parent / "fixtures"


def test_claude_stream_counts_each_message_once() -> None:
    usage = parse_claude_code(FIXTURES / "claude_stream.jsonl")
    t = usage.tokens
    # msg_a1 appears on two lines with the same usage; it is counted once.
    assert t.input == 6
    assert t.cache_read == 3500
    assert t.cache_write == 300
    assert t.cache_write_short == 250
    assert t.cache_write_long == 50
    assert t.output == 120
    assert t.reasoning == 10
    assert t.reasoning_in_output is True
    assert t.total == 6 + 3500 + 300 + 120
    assert usage.request_input_tokens == [1203, 1302, 1301]
    assert usage.tool_calls == 2
    assert usage.turns == 3
    assert usage.cli_cost_usd == pytest.approx(0.0123)
    assert usage.duration_ms == 60000
    assert usage.api_duration_ms == 40000
    assert usage.model == "claude-opus-5-5"
    assert usage.cli_version == "2.1.0"
    assert usage.completed is True
    assert usage.partial is False
    assert usage.final_text == "The edit list is ready."
    assert set(usage.by_model) == {"claude-opus-5-5"}


def test_limit_words_inside_a_tool_result_are_not_an_outage(tmp_path: Path) -> None:
    # The completed fixture's tool result says "usage limit reached"; that is tool output.
    assert parse_claude_code(FIXTURES / "claude_stream.jsonl").outage is None
    # The same run killed before its result event: still no outage, because tool output is never searched.
    lines = (FIXTURES / "claude_stream.jsonl").read_text(encoding="utf-8").splitlines()
    killed = tmp_path / "killed.jsonl"
    killed.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    usage = parse_claude_code(killed)
    assert usage.partial is True
    assert usage.completed is False
    assert usage.outage is None
    assert usage.tokens.total == 6 + 3500 + 300 + 120


def test_usage_limit_line_is_an_outage_with_reset_time() -> None:
    usage = parse_claude_code(FIXTURES / "claude_limit.jsonl")
    assert usage.completed is False
    assert usage.outage is not None
    assert usage.outage.kind == "usage_limit"
    assert usage.outage.resets_at == 1795000000
    # The synthetic error message carries no tokens and is not a model.
    assert set(usage.by_model) == {"claude-opus-5-5"}
    assert usage.tokens.cache_write == 5000


def test_classify_outage_kinds_and_reset_times() -> None:
    now = 1_790_000_000.0
    limit = classify_outage(
        ["Error: You've hit your usage limit. Try again in 2 hours 30 minutes."], now=now
    )
    assert limit is not None and limit.kind == "usage_limit"
    assert limit.resets_at == int(now) + 2 * 3600 + 30 * 60
    rate = classify_outage(["API Error: 429 Too Many Requests"], now=now)
    assert rate is not None and rate.kind == "rate_limit"
    auth = classify_outage(["Invalid API key. Please run /login"], now=now)
    assert auth is not None and auth.kind == "auth"
    over = classify_outage(["API Error: 529 Overloaded"], now=now)
    assert over is not None and over.kind == "overloaded"
    net = classify_outage(["stream disconnected before completion: connection reset"], now=now)
    assert net is not None and net.kind == "network"
    assert classify_outage(["", "the render took 12 s"], now=now) is None


def test_claude_session_log() -> None:
    usage = parse_claude_code(FIXTURES / "claude_session.jsonl")
    assert usage.turns == 2
    assert usage.tool_calls == 1
    assert usage.permission_denials == 1
    assert usage.duration_ms == 120_000
    assert usage.cli_version == "2.1.9"
    assert usage.model == "claude-sonnet-5-5"
    assert usage.completed is True
    assert usage.partial is False
    assert usage.tokens.cache_write_short == 4300
    assert usage.tokens.reasoning == 20


def test_codex_reasoning_is_inside_output_and_not_counted_twice() -> None:
    usage = parse_codex(FIXTURES / "codex_exec.jsonl", model="gpt-6.1-sol")
    t = usage.tokens
    assert t.reasoning_in_output is True
    assert t.reasoning == 200
    assert t.input == 1000
    assert t.cache_read == 9000
    assert t.output == 500
    assert t.total == 10_500
    assert usage.tool_calls == 3
    assert usage.turns is None
    assert usage.completed is True
    assert usage.outage is None
    assert usage.final_text == "The edit list is written."
    assert usage.model == "gpt-6.1-sol"


def test_codex_rollout_uses_the_last_cumulative_count() -> None:
    usage = parse_codex(FIXTURES / "codex_rollout.jsonl")
    t = usage.tokens
    assert usage.model == "gpt-6.1-sol"
    assert usage.cli_version == "0.170.0"
    assert t.cache_read == 90_000
    assert t.input == 310_000
    assert t.output == 3000
    assert t.reasoning == 900
    assert t.total == 403_000
    # The repeated token_count line is one request, not two.
    assert usage.request_input_tokens == [100_000, 300_000]
    assert usage.plan_used_percent_delta == pytest.approx(2.5)
    assert usage.tool_calls == 2
    assert usage.completed is True
    assert usage.final_text == "Done: edl.json is written."
    assert usage.duration_ms == 120_500


def test_codex_killed_before_usage_has_unknown_counts() -> None:
    stderr = (
        "Reading additional input from stdin...\nERROR: stream disconnected before completion\n"
    )
    usage = parse_codex(FIXTURES / "codex_killed.jsonl", model="gpt-6-astra", stderr_text=stderr)
    assert usage.completed is False
    assert usage.partial is True
    assert usage.tokens.total == 0
    assert usage.error is not None and "unknown" in usage.error
    assert usage.outage is not None and usage.outage.kind == "network"


def test_codex_tool_router_lines_are_not_outages_and_rejections_count(tmp_path: Path) -> None:
    stderr = (
        "2026-11-20T09:00:00Z ERROR codex_core::tools::router: error=exec_command failed: "
        'CreateProcess { message: "Rejected(\\"rate limit 429 in a command\\")" }\n'
    )
    usage = parse_codex(FIXTURES / "codex_killed.jsonl", model="gpt-6-astra", stderr_text=stderr)
    assert usage.outage is None
    assert usage.permission_denials == 1


def test_missing_transcript_is_partial(tmp_path: Path) -> None:
    for harness in ("claude-code", "codex"):
        usage = parse_transcript(tmp_path / "none.jsonl", harness, model="m")  # type: ignore[arg-type]
        assert usage.partial is True
        assert usage.completed is False
        assert usage.tokens.total == 0


def test_result_without_usage_or_messages_has_unknown_counts(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "result", "subtype": "success"}) + "\n")
    usage = parse_claude_code(path, model="claude-opus-5-5")
    assert usage.tokens.total == 0
    assert usage.partial is True
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    for harness in ("claude-code", "codex"):
        u = parse_transcript(empty, harness)  # type: ignore[arg-type]
        assert u.partial is True and u.completed is False and u.tokens.total == 0


def test_parse_transcript_nonzero_exit_marks_failure() -> None:
    usage = parse_transcript(
        FIXTURES / "codex_exec.jsonl", "codex", model="gpt-6.1-sol", exit_code=1
    )
    assert usage.completed is False
    assert usage.error is not None and "code 1" in usage.error
    ok = parse_transcript(FIXTURES / "claude_stream.jsonl", "claude-code", exit_code=0)
    assert ok.completed is True
    with pytest.raises(ValueError):
        parse_transcript(FIXTURES / "codex_exec.jsonl", "other")  # type: ignore[arg-type]


def test_side_model_and_fast_mode_are_kept_apart(tmp_path: Path) -> None:
    base = {"type": "assistant", "parent_tool_use_id": None}
    events = [
        {
            **base,
            "message": {
                "id": "m1",
                "model": "claude-opus-5-5",
                "content": [],
                "usage": {
                    "input_tokens": 1,
                    "cache_read_input_tokens": 100,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 10,
                },
            },
        },
        {
            **base,
            "message": {
                "id": "m2",
                "model": "claude-sonnet-5-5",
                "content": [],
                "usage": {
                    "input_tokens": 2,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 50,
                    "output_tokens": 5,
                },
            },
        },
        {
            **base,
            "message": {
                "id": "m3",
                "model": "claude-opus-5-5",
                "content": [],
                "usage": {
                    "input_tokens": 1,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 7,
                    "speed": "fast",
                },
            },
        },
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3, "result": "ok"},
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    usage = parse_claude_code(path)
    assert set(usage.by_model) == {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5-5 (fast)"}
    assert usage.model == "claude-opus-5-5"
    assert usage.tokens.output == 22
    # Writes without a lifetime split stay unsplit.
    assert usage.tokens.cache_write == 50
    assert usage.tokens.cache_write_short is None


def test_per_request_counts_add_up_to_the_run() -> None:
    from cutscene.schemas.cost import TokenCounts

    claude = parse_claude_code(FIXTURES / "claude_stream.jsonl")
    assert claude.request_tokens is not None and len(claude.request_tokens) == 3
    assert [r.total_input for r in claude.request_tokens] == claude.request_input_tokens
    summed = TokenCounts.sum(claude.request_tokens)
    assert (summed.input, summed.cache_read, summed.cache_write, summed.output) == (
        claude.tokens.input,
        claude.tokens.cache_read,
        claude.tokens.cache_write,
        claude.tokens.output,
    )
    codex = parse_codex(FIXTURES / "codex_rollout.jsonl")
    assert codex.request_tokens is not None
    assert [r.total_input for r in codex.request_tokens] == [100_000, 300_000]
    assert sum(r.output for r in codex.request_tokens) == codex.tokens.output
    assert sum(r.cache_read for r in codex.request_tokens) == codex.tokens.cache_read


def test_a_transcript_is_read_only_inside_the_roots(tmp_path: Path) -> None:
    """With a configuration, a transcript link to a file outside the roots is refused, not parsed."""
    from cutscene.config import explicit_config
    from cutscene.errors import PathRefused

    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "session.jsonl"
    secret.write_bytes((FIXTURES / "claude_stream.jsonl").read_bytes())
    (root / "run.jsonl").symlink_to(secret)
    config = explicit_config([root], tmp_path / "out", base_dir=root, env={})
    harnesses: tuple[Literal["claude-code", "codex"], ...] = ("claude-code", "codex")
    for harness in harnesses:
        with pytest.raises(PathRefused):
            parse_transcript(root / "run.jsonl", harness, config=config)
        with pytest.raises(PathRefused):
            parse_transcript(secret, harness, config=config)
    inside = root / "copy.jsonl"
    inside.write_bytes(secret.read_bytes())
    usage = parse_claude_code(inside, config=config)
    assert usage.tokens.output == 120
    missing = parse_claude_code(root / "missing.jsonl", config=config)
    assert missing.partial is True and "token counts are unknown" in (missing.error or "")

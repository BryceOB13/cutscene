"""Read what an agent run consumed from its CLI transcript.

Module M9 (docs/internals/contracts.md section 6). Two CLIs, one :class:`Usage` shape.

Claude Code. :func:`parse_claude_code` reads the ``--output-format
stream-json`` transcript and also the session log Claude Code keeps for every
conversation and subagent (``<session>.jsonl``, one event per content block).
Assistant messages are summed once per message id, because the CLI writes one
line per content block and repeats the message's usage on each. The usage
fields map as follows: ``input_tokens`` is ``input``,
``cache_read_input_tokens`` is ``cache_read``,
``cache_creation.ephemeral_5m_input_tokens`` and ``ephemeral_1h_input_tokens``
are ``cache_write_short`` and ``cache_write_long``, and
``output_tokens_details.thinking_tokens`` is ``reasoning``, which Anthropic
bills inside ``output``. The final ``result`` event of a stream-json transcript
gives ``num_turns``, ``total_cost_usd`` (kept as ``cli_cost_usd``),
``duration_ms``, ``duration_api_ms`` and the permission denials. A session log
has no result event: its turns are its distinct message ids, its duration is
the span of its timestamps, and its denials are the tool calls whose
``permissionDecision`` was a rejection. A stream-json transcript that ends
without a result event belongs to a run that was killed or crashed, so its
counts are marked ``partial``.

Codex. :func:`parse_codex` reads ``codex exec --json`` events and also the
rollout files Codex writes under its sessions folder. When the stream carries
``token_count`` events (cumulative), the last one gives the counts; otherwise
the ``usage`` of each ``turn.completed`` event is summed. ``cached_input_tokens``
is ``cache_read`` and is subtracted from ``input_tokens`` (with any
``cache_write_input_tokens``) to give ``input``. ``reasoning_output_tokens`` is
``reasoning`` with ``reasoning_in_output=True``: Codex reports
``total_tokens`` as input plus output, so reasoning is already inside output
and is never counted twice. ``rate_limits.primary.used_percent`` at the first
and the last event gives ``plan_used_percent_delta``. A run killed before Codex
printed any usage has unknown counts, not zero counts: the usage is
``partial`` and its error says so.

Tool calls are counted the same way for both CLIs: one per shell command, file
edit or MCP call (for Claude Code, one per ``tool_use`` block).

Outages. :func:`classify_outage` matches only the CLI's own error text: a
result marked as an error, an API error message, a failed turn and the CLI's
stderr. Tool output never reaches it, so an agent reading a file that says
"usage limit reached" is not an outage. The patterns port the earlier
harness's list.
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from cutscene.config import Config
from cutscene.errors import NotFound
from cutscene.schemas.cost import Outage, TokenCounts, Usage

__all__ = [
    "OUTAGE_PATTERNS",
    "classify_outage",
    "parse_claude_code",
    "parse_codex",
    "parse_transcript",
]

OutageKind = Literal["usage_limit", "rate_limit", "auth", "overloaded", "network"]

OUTAGE_PATTERNS: tuple[tuple[OutageKind, str], ...] = (
    (
        "usage_limit",
        r"usage limit|limit reached|usage_limit|hit your [^\n]{0,40}(limit|budget)|"
        r"reached your [^\n]{0,30}limit|out of (extra )?usage|insufficient_quota|"
        r"quota (exceeded|reached)|5-hour limit|weekly limit|plan limit|"
        r"credit balance is too low|billing_error|UsageLimitReached|QuotaExceeded|"
        r"limit will reset|credits? (are |is )?depleted|resets? (at|in) ",
    ),
    ("rate_limit", r"rate.?limit|\b429\b|too many requests"),
    (
        "auth",
        r"\b401\b|\b403\b|unauthori[sz]ed|authentication (failed|error|required)|"
        r"authentication_failed|invalid (api|x-api) key|log ?in again|please run /login|"
        r"not logged in|token (has )?expired|could not be refreshed|"
        r"OAuth (error|token (has )?expired)",
    ),
    (
        "overloaded",
        r"overloaded|\b529\b|\b50[234]\b|internal server error|server error|"
        r"service unavailable",
    ),
    (
        "network",
        r"stream disconnected|connection (reset|refused|error|closed)|ECONNRESET|"
        r"ETIMEDOUT|ENOTFOUND|network error|could not resolve host|timed out connecting",
    ),
)
"""What a usage cap, a rate limit, a lost login, an overload or a network failure looks like, in order of precedence."""

_EVENT_ERROR_KINDS: dict[str, OutageKind] = {
    "rate_limit": "usage_limit",
    "billing_error": "usage_limit",
    "authentication_failed": "auth",
    "overloaded": "overloaded",
    "server_error": "overloaded",
}
"""The ``error`` code Claude Code puts on an assistant event when the API refuses a request."""

_TAIL_CHARS = 6000
_STDERR_TAIL = 3000
_SYNTHETIC_MODEL = "<synthetic>"
_REJECTED_DECISIONS = frozenset({"reject", "rejected", "deny", "denied"})
_CODEX_TOOL_ITEMS = frozenset({"command_execution", "file_change", "mcp_tool_call"})
_CODEX_ROLLOUT_CALLS = frozenset({"function_call", "custom_tool_call", "local_shell_call"})


# ---------------------------------------------------------------- outages


def _clock_reset(text: str, now: float) -> int | None:
    """'resets 3am', 'resets at 3:30 PM', 'resets Nov 24 at 3am': the next time the wall clock shows it."""
    m = re.search(
        r"resets?(?:\s+(?:at|on))?\s+(?:(?:[A-Za-z]{3,9}\.?\s+\d{1,2},?|\d{1,2}/\d{1,2})\s+"
        r"(?:at\s+)?)?(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b",
        text,
        flags=re.I,
    )
    if not m:
        return None
    hour, minute = int(m.group(1)) % 12, int(m.group(2) or 0)
    if m.group(3).lower() == "p":
        hour += 12
    if hour > 23 or minute > 59:
        return None
    lt = time.localtime(now)
    target = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, minute, 0, 0, 0, -1))
    if target <= now + 30:
        target += 86400
    return int(target)


def _resets_at(text: str, now: float) -> int | None:
    """Unix time the cap lifts, when the text says: a ``|<epoch>`` suffix, ``resets_in_seconds``, ``resets_at``, ``try again in ...`` or a clock time."""
    m = re.search(r"\|(\d{10})\b", text)
    if m:
        return int(m.group(1))
    m = re.search(r"resets?_(?:in_seconds|after)\"?\s*[:=]\s*(\d+)", text)
    if m:
        return int(now) + int(m.group(1))
    m = re.search(r"\"?resets_at\"?\s*[:=]\s*(\d{10})\b", text)
    if m:
        return int(m.group(1))
    m = re.search(
        r"(?:try again|resets?) in\s+((?:\d+\s*(?:days?|hours?|hrs?|h|minutes?|mins?|m|seconds?|"
        r"secs?|s)\b[\s,and]*)+)",
        text,
        flags=re.I,
    )
    if m:
        total = 0
        for n, unit_name in re.findall(r"(\d+)\s*([a-z]+)", m.group(1), flags=re.I):
            u = unit_name.lower()
            total += int(n) * (
                86400
                if u.startswith("d")
                else 3600
                if u.startswith("h")
                else 60
                if u.startswith("m")
                else 1
            )
        if total:
            return int(now) + total
    return _clock_reset(text, now)


def _line_at(blob: str, start: int) -> str:
    line_start = blob.rfind("\n", 0, start) + 1
    return blob[line_start:].split("\n", 1)[0].strip()[:300]


def classify_outage(texts: Sequence[str], *, now: float | None = None) -> Outage | None:
    """The outage the CLI's own error text describes, or None.

    ``texts`` must hold only the CLI's error text (an error result, API error
    messages, failed-turn events, stderr), never tool output. The last 6,000
    characters are searched. ``resets_at`` is filled when the text says when
    the cap lifts; ``now`` (Unix time) anchors relative times and defaults to
    the current time.
    """
    when = time.time() if now is None else now
    blob = "\n".join(t for t in texts if t)[-_TAIL_CHARS:]
    if not blob.strip():
        return None
    for kind, pattern in OUTAGE_PATTERNS:
        m = re.search(pattern, blob, flags=re.I)
        if m:
            return Outage(
                kind=kind, detail=_line_at(blob, m.start()), resets_at=_resets_at(blob, when)
            )
    return None


def _outage_from_codes(codes: Sequence[str], texts: Sequence[str], now: float) -> Outage | None:
    blob = "\n".join(t for t in texts if t)[-_TAIL_CHARS:]
    for code in codes:
        kind = _EVENT_ERROR_KINDS.get(code)
        if kind:
            last = next((ln for ln in reversed(blob.splitlines()) if ln.strip()), "")
            detail = f"{code}: {last.strip()}" if last.strip() else f"the CLI reported {code}"
            return Outage(kind=kind, detail=detail[:300], resets_at=_resets_at(blob, now))
    return None


# ---------------------------------------------------------------- reading


def _open_transcript(path: Path, config: Config | None) -> IO[str] | None:
    """The transcript as text, or None when there is no such file.

    With ``config`` the file must be inside its read roots and is opened
    without following a link swapped in after the check (``PathRefused``
    otherwise). Without one the caller vouches for the path, as the benchmark
    does for transcripts it wrote itself.
    """
    if config is not None:
        try:
            handle = config.open_read(path)
        except NotFound:
            return None
        return io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
    if not path.is_file():
        return None
    try:
        return path.open(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _events(handle: IO[str]) -> Iterator[dict[str, Any]]:
    """JSON objects, one per line. Lines that are not JSON objects are skipped. Closes ``handle``."""
    with handle:
        try:
            for line in handle:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    yield value
        except OSError:
            return


def _dict(value: Any) -> dict[str, Any]:
    """``value`` when it is a JSON object, else an empty one."""
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and value == value:
        return max(int(value), 0)
    return 0


def _timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return _dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _stderr_lines(stderr_text: str) -> list[str]:
    """The CLI's own stderr lines. Codex logs tool failures on stderr through its tool router; those are tool output and are left out."""
    keep = []
    for line in stderr_text.splitlines():
        if "codex_core::tools::router" in line or line.startswith("Reading additional input"):
            continue
        keep.append(line)
    return keep


def _missing(path: Path, harness: str, model: str | None) -> Usage:
    return Usage(
        harness=harness,
        model=model,
        partial=True,
        error=f"no transcript at {path.name}; token counts are unknown",
    )


# ---------------------------------------------------------------- Claude Code


class _Message:
    """Usage of one assistant message, merged over the lines that repeat it."""

    __slots__ = (
        "cache_read",
        "fields",
        "model",
        "output",
        "reasoning",
        "split_long",
        "split_short",
        "write",
        "input",
    )

    def __init__(self, model: str) -> None:
        self.model = model
        self.input = 0
        self.cache_read = 0
        self.write = 0
        self.split_short: int | None = None
        self.split_long: int | None = None
        self.output = 0
        self.reasoning: int | None = None
        self.fields = 0

    def merge(self, usage: dict[str, Any]) -> None:
        self.fields += 1
        self.input = max(self.input, _int(usage.get("input_tokens")))
        self.cache_read = max(self.cache_read, _int(usage.get("cache_read_input_tokens")))
        self.write = max(self.write, _int(usage.get("cache_creation_input_tokens")))
        self.output = max(self.output, _int(usage.get("output_tokens")))
        split = usage.get("cache_creation")
        if isinstance(split, dict):
            self.split_short = max(
                self.split_short or 0, _int(split.get("ephemeral_5m_input_tokens"))
            )
            self.split_long = max(
                self.split_long or 0, _int(split.get("ephemeral_1h_input_tokens"))
            )
        details = usage.get("output_tokens_details")
        if isinstance(details, dict) and "thinking_tokens" in details:
            self.reasoning = max(self.reasoning or 0, _int(details.get("thinking_tokens")))

    @property
    def size(self) -> int:
        return self.input + self.cache_read + self.write


def _claude_counts(messages: Sequence[_Message]) -> TokenCounts:
    """Sum of messages. The lifetime split is kept only when every message that wrote to the cache reported it."""
    reported = [m for m in messages if m.split_short is not None]
    split_known = bool(reported) and all(
        m.split_short is not None and (m.split_short or 0) + (m.split_long or 0) == m.write
        for m in messages
        if m.write
    )
    reasoning_known = any(m.reasoning is not None for m in messages)
    return TokenCounts(
        input=sum(m.input for m in messages),
        cache_read=sum(m.cache_read for m in messages),
        cache_write=sum(m.write for m in messages),
        cache_write_short=sum(m.split_short or 0 for m in messages) if split_known else None,
        cache_write_long=sum(m.split_long or 0 for m in messages) if split_known else None,
        output=sum(m.output for m in messages),
        reasoning=sum(m.reasoning or 0 for m in messages) if reasoning_known else None,
        reasoning_in_output=True if reasoning_known else None,
    )


def _result_counts(usage: dict[str, Any]) -> TokenCounts:
    write = _int(usage.get("cache_creation_input_tokens"))
    split = _dict(usage.get("cache_creation"))
    short = _int(split.get("ephemeral_5m_input_tokens")) if split else None
    long_ = _int(split.get("ephemeral_1h_input_tokens")) if split else None
    if short is not None and short + (long_ or 0) != write:
        short = long_ = None
    return TokenCounts(
        input=_int(usage.get("input_tokens")),
        cache_read=_int(usage.get("cache_read_input_tokens")),
        cache_write=write,
        cache_write_short=short,
        cache_write_long=long_,
        output=_int(usage.get("output_tokens")),
    )


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
    return ""


def parse_claude_code(
    path: Path,
    *,
    model: str | None = None,
    stderr_text: str = "",
    config: Config | None = None,
) -> Usage:
    """Usage of one Claude Code run from its stream-json transcript or its session log.

    ``model`` names the model when the transcript does not. ``stderr_text``
    is the CLI's stderr, searched for outage text only when the run did not
    complete. A missing file gives a ``partial`` usage with unknown counts.
    Pass ``config`` for any path a caller supplied: the file is then read
    only inside its read roots, never through a link.
    """
    path = Path(path)
    handle = _open_transcript(path, config)
    if handle is None:
        return _missing(path, "claude-code", model)
    messages: dict[str, _Message] = {}
    order: list[str] = []
    tool_ids: set[str] = set()
    tool_calls = subagents = denials = 0
    api_errors: list[str] = []
    error_codes: list[str] = []
    result: dict[str, Any] | None = None
    init_model: str | None = None
    cli_version: str | None = None
    session_log = False
    first_ts: float | None = None
    last_ts: float | None = None
    last_text = ""
    anonymous = 0

    for ev in _events(handle):
        if "parentUuid" in ev:
            session_log = True
        ts = _timestamp(ev.get("timestamp"))
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
        if cli_version is None and isinstance(ev.get("version"), str) and session_log:
            cli_version = ev["version"]
        kind = ev.get("type")
        if kind == "system" and ev.get("subtype") == "init":
            init_model = ev.get("model") if isinstance(ev.get("model"), str) else init_model
            version = ev.get("claude_code_version")
            cli_version = version if isinstance(version, str) else cli_version
        elif kind == "assistant":
            msg = _dict(ev.get("message"))
            msg_model = str(msg.get("model") or "")
            content = msg.get("content")
            blocks = content if isinstance(content, list) else []
            is_error = bool(
                ev.get("isApiErrorMessage") or ev.get("error") or msg.get("isApiErrorMessage")
            )
            if is_error:
                api_errors.append((_text_of(content) + " " + str(ev.get("error") or "")).strip())
                if ev.get("error"):
                    error_codes.append(str(ev["error"]))
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    block_id = str(block.get("id") or f"anon-{anonymous}")
                    anonymous += 1
                    if block_id in tool_ids:
                        continue
                    tool_ids.add(block_id)
                    tool_calls += 1
                    if block.get("name") in ("Agent", "Task"):
                        subagents += 1
                elif (
                    block.get("type") == "text"
                    and str(block.get("text", "")).strip()
                    and not is_error
                ):
                    last_text = str(block["text"]).strip()
            usage = msg.get("usage")
            mid = msg.get("id")
            if isinstance(usage, dict) and mid and msg_model != _SYNTHETIC_MODEL:
                key = str(mid)
                if usage.get("speed") == "fast":
                    msg_model = f"{msg_model} (fast)"
                if key not in messages:
                    messages[key] = _Message(msg_model or (model or init_model or "unknown"))
                    order.append(key)
                messages[key].merge(usage)
        elif kind == "user":
            decision = ev.get("permissionDecision")
            if (
                isinstance(decision, dict)
                and str(decision.get("decision", "")).lower() in _REJECTED_DECISIONS
            ):
                denials += 1
        elif kind == "result":
            result = ev

    ordered = [messages[k] for k in order]
    usage_out: dict[str, Any] = {"harness": "claude-code", "cli_version": cli_version}
    by_model: dict[str, Any] = {}
    for name in sorted({m.model for m in ordered}):
        by_model[name] = _claude_counts([m for m in ordered if m.model == name]).to_json_dict()
    main_model = model or init_model
    if main_model is None and ordered:
        main_model = max(by_model, key=lambda n: (by_model[n]["output"], n))
    usage_out["model"] = main_model
    usage_out["by_model"] = by_model

    if ordered:
        tokens = _claude_counts(ordered)
        usage_out["request_input_tokens"] = [m.size for m in ordered]
        usage_out["request_tokens"] = [_claude_counts([m]) for m in ordered]
    elif result is not None and isinstance(result.get("usage"), dict):
        tokens = _result_counts(result["usage"])
    else:
        tokens = TokenCounts()
        if result is not None:
            # A result event with no usage and no assistant message: the counts
            # are unknown, not zero, so no dollar figure is computed from them.
            usage_out["partial"] = True
    usage_out["tokens"] = tokens
    usage_out["tool_calls"] = tool_calls
    usage_out["subagents"] = subagents
    now = last_ts if last_ts is not None else time.time()
    stderr_tail = "\n".join(_stderr_lines(stderr_text))[-_STDERR_TAIL:]

    if result is not None:
        final_text = str(result.get("result") or "")
        usage_out["turns"] = (
            _int(result.get("num_turns")) if result.get("num_turns") is not None else len(ordered)
        )
        cost = result.get("total_cost_usd")
        usage_out["cli_cost_usd"] = (
            float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
        )
        for field, key in (("duration_ms", "duration_ms"), ("api_duration_ms", "duration_api_ms")):
            if result.get(key) is not None:
                usage_out[field] = _int(result.get(key))
        listed = result.get("permission_denials")
        usage_out["permission_denials"] = max(
            denials, len(listed) if isinstance(listed, list) else 0
        )
        subtype = str(result.get("subtype") or "success")
        completed = not result.get("is_error") and subtype == "success"
        usage_out["completed"] = completed
        usage_out["final_text"] = final_text
        if not completed:
            error = subtype if subtype != "success" else (final_text[:300] or "error")
            usage_out["error"] = error
            if subtype not in ("error_max_turns", "error_max_budget_usd"):
                texts = [final_text if result.get("is_error") else "", *api_errors, stderr_tail]
                usage_out["outage"] = _outage_from_codes(
                    error_codes, texts, now
                ) or classify_outage(texts, now=now)
    else:
        usage_out["turns"] = len(ordered)
        usage_out["permission_denials"] = denials
        usage_out["final_text"] = last_text
        if first_ts is not None and last_ts is not None:
            usage_out["duration_ms"] = int(round((last_ts - first_ts) * 1000))
        texts = [*api_errors, stderr_tail]
        if session_log:
            usage_out["completed"] = bool(ordered) and not api_errors
            if api_errors:
                usage_out["error"] = api_errors[-1][:300] or "the API returned an error"
                usage_out["outage"] = _outage_from_codes(
                    error_codes, texts, now
                ) or classify_outage(texts, now=now)
            elif not ordered:
                usage_out["error"] = "the session log holds no assistant message"
        else:
            usage_out["completed"] = False
            usage_out["partial"] = True
            usage_out["error"] = (
                "no result event (killed or crashed); token counts are partial"
                if ordered
                else "no result event and no assistant message; token counts are unknown"
            )
            usage_out["outage"] = _outage_from_codes(error_codes, texts, now) or classify_outage(
                texts, now=now
            )
    return Usage.model_validate(usage_out)


# ---------------------------------------------------------------- Codex


def _codex_payload(ev: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The event kind and its body, for both the exec stream and rollout files."""
    if ev.get("type") in ("event_msg", "response_item") and isinstance(ev.get("payload"), dict):
        return f"{ev['type']}:{ev['payload'].get('type')}", ev["payload"]
    if isinstance(ev.get("msg"), dict):
        return f"event_msg:{ev['msg'].get('type')}", ev["msg"]
    return str(ev.get("type")), ev


def _codex_counts(usage: dict[str, Any]) -> TokenCounts:
    total_in = _int(usage.get("input_tokens"))
    cached = _int(usage.get("cached_input_tokens"))
    write = _int(usage.get("cache_write_input_tokens"))
    reasoning = usage.get("reasoning_output_tokens")
    return TokenCounts(
        input=max(total_in - cached - write, 0),
        cache_read=cached,
        cache_write=write,
        output=_int(usage.get("output_tokens")),
        reasoning=_int(reasoning) if reasoning is not None else None,
        reasoning_in_output=True,
    )


def _usage_minus(a: dict[str, Any], b: dict[str, Any]) -> dict[str, int]:
    keys = (
        "input_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
    )
    return {k: max(_int(a.get(k)) - _int(b.get(k)), 0) for k in keys}


def parse_codex(
    path: Path,
    *,
    model: str | None = None,
    stderr_text: str = "",
    config: Config | None = None,
) -> Usage:
    """Usage of one Codex run from ``codex exec --json`` events or a rollout file.

    ``model`` names the model when the events do not (the exec stream never
    does). ``stderr_text`` is the CLI's stderr: lines its tool router logged
    are tool output and are skipped; lines with ``Rejected(`` count as
    permission denials. A missing file gives a ``partial`` usage. Pass
    ``config`` for any path a caller supplied, as for :func:`parse_claude_code`.
    """
    path = Path(path)
    handle = _open_transcript(path, config)
    if handle is None:
        return _missing(path, "codex", model)
    totals: list[dict[str, Any]] = []
    first_last_usage: dict[str, Any] | None = None
    requests: list[int] = []
    request_counts: list[TokenCounts] = []
    turn_sum: dict[str, int] = {}
    turns_completed = 0
    used_percent: list[float] = []
    forked = False
    tool_calls = subagents = denials = 0
    errors: list[str] = []
    terminal: str | None = None
    final_text = ""
    found_model: str | None = None
    cli_version: str | None = None
    first_ts: float | None = None
    last_ts: float | None = None

    for ev in _events(handle):
        ts = _timestamp(ev.get("timestamp"))
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
        kind, body = _codex_payload(ev)
        if kind == "session_meta":
            meta = _dict(ev.get("payload"))
            forked = forked or bool(meta.get("forked_from_id"))
            version = meta.get("cli_version")
            cli_version = version if isinstance(version, str) else cli_version
        elif kind == "turn_context":
            ctx = _dict(ev.get("payload"))
            if isinstance(ctx.get("model"), str):
                found_model = ctx["model"]
        elif kind in ("token_count", "event_msg:token_count"):
            info = _dict(body.get("info"))
            total = info.get("total_token_usage")
            last = info.get("last_token_usage")
            if isinstance(total, dict) and (not totals or total != totals[-1]):
                totals.append(total)
                if isinstance(last, dict):
                    if first_last_usage is None:
                        first_last_usage = last
                    requests.append(_int(last.get("input_tokens")))
                    request_counts.append(_codex_counts(last))
            limits = body.get("rate_limits")
            primary = limits.get("primary") if isinstance(limits, dict) else None
            if isinstance(primary, dict) and isinstance(primary.get("used_percent"), (int, float)):
                used_percent.append(float(primary["used_percent"]))
        elif kind == "turn.completed":
            usage = body.get("usage")
            if isinstance(usage, dict):
                for k, v in usage.items():
                    turn_sum[k] = turn_sum.get(k, 0) + _int(v)
            turns_completed += 1
            terminal = "completed"
        elif kind in ("turn.failed", "error"):
            err = body.get("error")
            message = err.get("message") if isinstance(err, dict) else body.get("message")
            errors.append(str(message or json.dumps(body)[:400]))
            if kind == "turn.failed":
                terminal = "failed"
        elif kind == "event_msg:task_complete":
            terminal = "completed"
            if isinstance(body.get("last_agent_message"), str):
                final_text = body["last_agent_message"]
        elif kind == "event_msg:turn_aborted":
            terminal = "failed"
            errors.append(f"turn aborted: {body.get('reason') or 'unknown reason'}")
        elif kind == "event_msg:error":
            errors.append(str(body.get("message") or "error"))
        elif kind == "item.completed":
            item = _dict(body.get("item"))
            item_type = str(item.get("type") or "")
            if item_type in _CODEX_TOOL_ITEMS:
                tool_calls += 1
                if str(item.get("status") or "") in ("declined", "rejected", "denied"):
                    denials += 1
            elif item_type == "agent_message" and isinstance(item.get("text"), str):
                final_text = item["text"]
            if "collab" in item_type:
                subagents += 1
        elif kind.startswith("response_item:"):
            item_type = kind.split(":", 1)[1]
            if item_type in _CODEX_ROLLOUT_CALLS:
                tool_calls += 1
            elif item_type == "message" and body.get("role") == "assistant":
                text = " ".join(
                    str(c.get("text", ""))
                    for c in body.get("content") or []
                    if isinstance(c, dict) and c.get("type") == "output_text"
                ).strip()
                final_text = text or final_text

    denials += sum(1 for line in stderr_text.splitlines() if "Rejected(" in line)
    resolved_model = model or found_model
    out: dict[str, Any] = {
        "harness": "codex",
        "model": resolved_model,
        "cli_version": cli_version,
        "turns": None,
        "tool_calls": tool_calls,
        "permission_denials": denials,
        "subagents": subagents,
        "final_text": final_text,
    }
    reported = True
    if totals:
        last_total = totals[-1]
        if forked and first_last_usage is not None:
            baseline = _usage_minus(totals[0], first_last_usage)
            last_total = _usage_minus(last_total, baseline)
        tokens = _codex_counts(last_total)
        out["request_input_tokens"] = requests or None
        out["request_tokens"] = request_counts or None
    elif turns_completed:
        tokens = _codex_counts(turn_sum)
    else:
        tokens = TokenCounts()
        reported = False
    out["tokens"] = tokens
    if resolved_model:
        out["by_model"] = {resolved_model: tokens.to_json_dict()}
    if len(used_percent) >= 2 and used_percent[-1] >= used_percent[0]:
        out["plan_used_percent_delta"] = round(used_percent[-1] - used_percent[0], 3)
    if first_ts is not None and last_ts is not None and last_ts > first_ts:
        out["duration_ms"] = int(round((last_ts - first_ts) * 1000))

    completed = terminal == "completed"
    out["completed"] = completed
    if not completed:
        out["partial"] = True
        if errors:
            out["error"] = errors[-1][:400]
        elif not reported:
            out["error"] = "killed before Codex reported usage; token counts are unknown"
        else:
            out["error"] = "no completed turn at the end of the events (killed or crashed)"
        if not reported and errors:
            out["error"] += "; token counts are unknown"
        now = last_ts if last_ts is not None else time.time()
        texts = [*errors, "\n".join(_stderr_lines(stderr_text))[-_STDERR_TAIL:]]
        out["outage"] = classify_outage(texts, now=now)
    return Usage.model_validate(out)


def parse_transcript(
    path: Path,
    harness: Literal["claude-code", "codex"],
    *,
    model: str | None = None,
    exit_code: int | None = None,
    stderr_text: str = "",
    config: Config | None = None,
) -> Usage:
    """Usage of one run for either CLI. A nonzero ``exit_code`` marks a run that reported success as not completed.

    ``config``, when given, confines the read to its roots (see :func:`parse_claude_code`).
    """
    if harness == "claude-code":
        usage = parse_claude_code(path, model=model, stderr_text=stderr_text, config=config)
    elif harness == "codex":
        usage = parse_codex(path, model=model, stderr_text=stderr_text, config=config)
    else:
        raise ValueError(f"harness must be claude-code or codex, not {harness!r}")
    if exit_code not in (None, 0):
        if usage.completed:
            return usage.model_copy(
                update={
                    "completed": False,
                    "error": f"the CLI exited with code {exit_code} after reporting success",
                }
            )
        if usage.error is None:
            return usage.model_copy(update={"error": f"the CLI exited with code {exit_code}"})
    return usage

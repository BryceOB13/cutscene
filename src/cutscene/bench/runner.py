"""The benchmark runner: one run per spec, held to the harness's own limits, scored on the harness's own render.

Module B1 (docs/internals/contracts.md section 8). ``run_one`` makes an isolated run folder,
clones the footage into it read-only, writes the handoff, starts the
adapter's command in its own process group, streams the transcript to
``transcript.jsonl`` and stderr to ``stderr.txt`` (both in the harness's log
folder, never in the run folder), and stops the group at the wall-clock limit,
at a turn limit counted as tool calls for every CLI, or the first time the
streamed usage passes the token budget. After the agent exits the harness
renders the agent's edit list itself (``rendered_by: cutscene``) or takes the
agent's files (``rendered_by: agent``) and runs M8's checks on them. Nothing
the agent wrote about its own checks counts. The record goes to the ledger
through S1's ``write_result``.

Layout of a work root (it must sit outside any repository)::

    <work root>/runs/<run id>/     the run folder the agent starts in
    <work root>/logs/<run id>/     transcript.jsonl, stderr.txt, record.json, the harness's render and checks

The token budget (docs/benchmark.md). Before each run the runner
prints M9's estimate (tokens by type as a labeled range with its run count,
then dollars, then minutes) against the budget. When the top of the range is
over the budget it asks on a terminal, and otherwise refuses with
``over_budget`` unless ``yes`` is set. A capped run records ``outcome:
token_limit`` and ``capped_by: tokens``, keeps the tokens it spent, and never
counts as a pass. Until ``results/1`` has that outcome (docs/internals/contracts.md 8.0 item
7) the record says ``outcome: crashed`` with ``extra["outcome"] = "token_limit"``
and ``extra["capped_by"] = "tokens"``; :func:`effective_outcome` reads both.

Error codes: ``over_budget``, ``budget_required``, ``over_cap``, ``not_isolated``, ``exists``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from cutscene.config import Config, data_dir, explicit_config
from cutscene.errors import CutsceneError, InvalidInput, Refused, Unavailable
from cutscene.schemas.base import Model
from cutscene.schemas.cost import DEFAULT_PROFILE, Estimate, Profile, TokenCounts, Usage
from cutscene.schemas.results import (
    CheckOutcome,
    CheckSetRef,
    EstimateRef,
    Handed,
    Load,
    OutputHash,
    RunRecord,
)
from cutscene.schemas.task import Limits, Task, Variant
from cutscene.tools.registry import ToolContext, command

from .adapters import AgentAdapter, ToolCallInfo, make_adapter
from .isolation import assert_isolated, lock_tree, make_run_dir, probe_capabilities, unlock_tree
from .sets import SetManifest, clone_file, file_sha256, resolve_set
from .tasks import (
    canonical_profile,
    deliverable_kind,
    family_of,
    load_task_by_id,
    outputs_of,
    profile_label,
    profiles_api,
    write_handoff,
)

__all__ = [
    "DETAIL_NAMES",
    "NEW_RECORD_FIELDS",
    "CallLogSummary",
    "RunSpec",
    "build_matrix",
    "count_readbacks",
    "effective_outcome",
    "record_field",
    "request_fields",
    "run_budget",
    "run_matrix",
    "run_one",
    "summarize_call_log",
    "write_record",
]

DETAIL_NAMES = frozenset(
    {"receipt.json", "provenance.csv", "plan.json", "checks.json", "export.json"}
)
"""Detail files of docs/internals/contracts.md section 5; an agent reading one counts as a read-back."""

NEW_RECORD_FIELDS = (
    "requests",
    "first_request_input_tokens",
    "guide_sha256",
    "codex_credits",
    "plan_window",
    "plan_resolution_pct",
    "plan_overlap",
    "subagents",
    "pool_clips",
    "pool_minutes",
    "outputs_planned",
    "outputs_finished",
    "outputs_passing",
    "render_calls",
    "fix_rounds",
    "readbacks",
    "readback_tokens",
    "invalid_input_errors",
    "budget_tokens",
)
"""Record fields of docs/internals/contracts.md 8.0 item 7. A field results/1 does not have yet goes to ``extra``."""

log = logging.getLogger(__name__)

RECAP_MINUTES = 75.0
"""Wall-clock limit of a recap task; every other task has its own limit, 60 minutes by default."""

OUTAGE_WAIT_S = 30 * 60.0
OUTAGE_MAX_ATTEMPTS = 4
OUTAGE_MAX_S = 8 * 3600.0
LOAD_SAMPLE_S = 300.0

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_CLI_HARNESSES = ("claude-code", "codex")


class RunSpec(Model):
    """One run: a task, a model and an arm, under a profile, at a repetition."""

    suite: str = Field(description="The batch the run belongs to.")
    task: str = Field(description="Task id.")
    model: str = Field(description="Model id the CLI is started with.")
    harness: str = Field(
        description="Adapter name: claude-code, codex, oracle, broken, mock, auto-editor."
    )
    variant: Variant = Field(
        description="Handoff variant; the experiment's arms are raw, tooled and mcp."
    )
    profile: Profile = Field(default=DEFAULT_PROFILE, description="Canonical profile name.")
    guide: bool = Field(default=True, description="True when the handoff starts with the guide.")
    token_budget: int | None = Field(
        default=None, ge=1, description="Token budget; recorded as budget_tokens."
    )
    rep: int = Field(ge=1, description="Repetition, from 1.")
    attempt: int = Field(
        default=1, ge=1, description="Attempt within the repetition, above 1 after an outage."
    )
    effort: str | None = Field(
        default=None, description="Effort or reasoning setting, the same in every arm."
    )
    limits: Limits = Field(default_factory=Limits, description="The harness's limits for the run.")
    footage: str = Field(description="Footage set: synthetic, sample, a set name or a set folder.")
    pack: str | None = Field(default=None, description="Context pack name, else the task's.")

    def run_id(self) -> str:
        """``suite-task-model-variant-profile-r<rep>-a<attempt>``, with ``-noguide`` before the rep when the guide is off."""
        parts = [self.suite, self.task, self.model, self.variant, self.profile]
        if not self.guide:
            parts.append("noguide")
        parts += [f"r{self.rep}", f"a{self.attempt}"]
        text = "-".join(_SAFE.sub("_", p) for p in parts).strip("-._")
        if len(text) <= 96:
            return text
        # Too long for a folder name: keep the rep and attempt readable and add a
        # hash of the whole id, so two runs never share a folder or a ledger id.
        tail = f"-r{self.rep}-a{self.attempt}-" + hashlib.sha256(text.encode()).hexdigest()[:10]
        return text[: 96 - len(tail)].rstrip("-._") + tail


class CallLogSummary(Model):
    """What a run's call log says cutscene's tools handed the agent."""

    handed: Handed = Field(
        description="Calls, result tokens, image tokens, sheets, transcript tokens, list size."
    )
    render_calls: int = Field(default=0, description="Calls to render.")
    fix_rounds: int = Field(
        default=0, description="render or run_checks calls made after a call whose ok was false."
    )
    invalid_input_errors: int = Field(
        default=0, description="Calls that ended with code invalid_input."
    )


# ---------------------------------------------------------------- matrix


def _harness_for(model: str) -> tuple[str, str]:
    if ":" in model:
        harness, name = model.split(":", 1)
        return harness, name
    lowered = model.lower()
    if lowered in ("oracle", "broken", "mock", "auto-editor"):
        return lowered, lowered
    if lowered.startswith(("claude", "opus", "sonnet", "fable", "haiku")):
        return "claude-code", model
    if lowered.startswith(("gpt", "o3", "o4", "codex", "luna", "sol", "astra")):
        return "codex", model
    raise InvalidInput(
        f"cannot tell which CLI runs model {model!r}",
        fix=f'write it as "claude-code:{model}" or "codex:{model}"',
    )


def build_matrix(
    tasks: Sequence[str],
    models: Sequence[str],
    *,
    variants: Sequence[Variant] = ("guided",),
    profiles: Sequence[Profile] = (DEFAULT_PROFILE,),
    guides: Sequence[bool] = (True,),
    reps: int = 1,
    suite: str,
    seed: int = 0,
) -> list[RunSpec]:
    """Every run of a suite, in run order.

    Every cell (task, model, variant, profile, guide) runs once before any cell
    runs a second rep, and the cells of each rep are shuffled with ``seed``, so
    no model always starts first and a stop leaves whole replicates. A model
    is a model id, or ``harness:model``. Limits, footage and pack come from
    each task; a recap task gets 75 minutes.
    """
    loaded: dict[str, Task] = {t: load_task_by_id(t) for t in tasks}
    unsupported = sorted(f"{t} {v}" for t in tasks for v in variants if v not in loaded[t].variants)
    if unsupported:
        raise InvalidInput(
            "these tasks do not support these variants: " + ", ".join(unsupported),
            fix="drop those variants, or run those tasks in a matrix of their own",
        )
    cells = []
    for task_id in tasks:
        for model in models:
            for variant in variants:
                for profile in profiles:
                    for guide in guides:
                        cells.append((task_id, model, variant, canonical_profile(profile), guide))
    specs: list[RunSpec] = []
    for rep in range(1, reps + 1):
        order = list(cells)
        random.Random(f"{seed}:{rep}").shuffle(order)
        for task_id, model, variant, profile, guide in order:
            task = loaded[task_id]
            harness, name = _harness_for(model)
            limits = task.limits
            if "recap" in task_id and limits.minutes == Limits().minutes:
                limits = limits.model_copy(update={"minutes": RECAP_MINUTES})
            specs.append(
                RunSpec(
                    suite=suite,
                    task=task_id,
                    model=name,
                    harness=harness,
                    variant=variant,
                    profile=profile,
                    guide=guide,
                    rep=rep,
                    limits=limits,
                    footage=task.set,
                    pack=task.pack,
                )
            )
    return specs


def run_budget(spec: RunSpec, estimate: Estimate) -> int | None:
    """The token budget the run is held to, by its profile's rule (T1's ``run_budget`` setting).

    ``twice_estimate_high`` (lean): the spec's budget, else twice the top of
    the estimate's range, since a budget at the top would stop 1 ordinary run
    in n + 1. ``optional`` (quality): the spec's budget or none.
    ``required`` (max): the spec's budget, else ``Refused(code="budget_required")``.
    """
    rule = getattr(profiles_api().settings(spec.profile), "run_budget", "optional")
    if spec.token_budget is not None:
        return spec.token_budget
    if rule == "twice_estimate_high":
        return int(round(2.0 * float(estimate.total_tokens.high)))
    if rule == "required":
        raise Refused(
            f"profile {profile_label(spec.profile)} needs a token budget, and none was given",
            code="budget_required",
            fix=f"pass --budget-tokens N; the estimate's top is {int(estimate.total_tokens.high):,} tokens",
        )
    return None


# ---------------------------------------------------------------- call log and read-backs


def _lines(path: Path) -> Iterable[dict[str, Any]]:
    if not Path(path).is_file():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def summarize_call_log(path: Path) -> CallLogSummary:
    """Sum a run's call log (``CUTSCENE_CALL_LOG``).

    X1's header line (``"tool": "tools/list"``) is skipped and gives
    ``Handed.tool_list_tokens``. A sheet's image tokens are its
    ``image_tokens["anthropic"]``. ``fix_rounds`` counts render and run_checks
    calls whose previous call returned ``ok: false`` (the line's ``ok`` field,
    docs/internals/contracts.md 8.0 item 6); ``invalid_input_errors`` counts lines whose
    ``code`` is ``invalid_input``.
    """
    calls = results = images = sheets = transcript = renders = fixes = invalid = 0
    list_tokens: int | None = None
    previous_failed = False
    for line in _lines(path):
        tool = str(line.get("tool") or "")
        if tool == "tools/list":
            value = line.get("list_tokens")
            list_tokens = int(value) if isinstance(value, int) else list_tokens
            continue
        calls += 1
        results += int(line.get("result_tokens") or 0)
        tokens = line.get("image_tokens")
        if isinstance(tokens, dict):
            images += int(tokens.get("anthropic") or max([int(v) for v in tokens.values()] or [0]))
        if line.get("images") or isinstance(tokens, dict):
            sheets += 1
        if tool == "transcribe":
            transcript += int(line.get("text_tokens") or 0)
        if tool == "render":
            renders += 1
        if tool in ("render", "run_checks") and previous_failed:
            fixes += 1
        if line.get("code") == "invalid_input":
            invalid += 1
        previous_failed = line.get("ok") is False
    handed = Handed(
        tool_calls=calls,
        result_tokens=results,
        image_tokens=images,
        sheets=sheets,
        transcript_tokens=transcript,
        tool_list_tokens=list_tokens,
    )
    return CallLogSummary(
        handed=handed, render_calls=renders, fix_rounds=fixes, invalid_input_errors=invalid
    )


_HEX_NAME = re.compile(r"\b[0-9a-f]{16}(?:\.[a-z]+)+\b")
_READBACK_SUFFIXES = (".json", ".csv", ".txt", ".srt", ".vtt", ".xml", ".otio", ".md")
_AGENT_FILES = frozenset({"edl.json", "post.json", "notes.json", "report.md"})


_CUTSCENE_COMMANDS = ("cutscene", "bin/cutscene", "./bin/cutscene")
_SHELL_WRAP = re.compile(
    r"^(?:/usr/bin/env\s+)?(?:/\S*/)?(?:ba|z|da|k)?sh\s+-l?c\s+(?P<body>.+)$", re.DOTALL
)
_COMMAND_SPLIT = re.compile(r"&&|\|\||;|\||\n")


def _unwrap_shell(command: str) -> str:
    """The body of ``<shell> -lc '<body>'`` (Codex wraps every command this way), else the command itself."""
    text = command.strip()
    match = _SHELL_WRAP.match(text)
    if match is None:
        return text
    body = match.group("body").strip()
    try:
        parts = shlex.split(body)
    except ValueError:
        return body
    return parts[0] if len(parts) == 1 else body


def _is_cutscene_command(command: str) -> bool:
    """True when every command of a shell line (split on ``&&``, ``||``, ``;``, ``|``) runs cutscene."""
    body = _unwrap_shell(command)
    pieces = [p.strip() for p in _COMMAND_SPLIT.split(body)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    for piece in pieces:
        head = piece.split(None, 1)[0]
        if head not in _CUTSCENE_COMMANDS:
            return False
    return True


def _is_cutscene_call(call: ToolCallInfo) -> bool:
    name = call.name.lower()
    if name.startswith("mcp__cutscene__") or name.startswith("cutscene."):
        return True
    return _is_cutscene_command(call.arguments)


def count_readbacks(
    adapter: AgentAdapter, transcript: Path, *, run_dir: Path, config: Config
) -> tuple[int, int]:
    """(count, tokens) of the agent's reads of cutscene's detail files.

    A read-back is a tool call that is not a cutscene call and whose
    arguments name a file cutscene wrote under the run's output folder or
    cache (any ``.json``, ``.csv``, ``.txt``, subtitle or timeline file there
    other than the agent's own ``edl.json``, ``post.json``, ``notes.json`` and
    ``report.md``), a 16-hex cache file name, or a detail file of
    docs/internals/contracts.md section 5. Tokens are the sizes of those calls' results.
    """
    run_dir = Path(run_dir)
    targets: set[str] = set()
    out = run_dir / "out"
    if out.is_dir():
        for path in out.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower() in _READBACK_SUFFIXES
                and path.name not in _AGENT_FILES
            ):
                targets.add(path.relative_to(run_dir).as_posix())
    _ = config
    count = tokens = 0
    for call in adapter.tool_calls(transcript):
        if _is_cutscene_call(call):
            continue
        args = call.arguments
        hit = any(t in args for t in targets)
        hit = hit or any(name in args for name in DETAIL_NAMES)
        hit = hit or bool(_HEX_NAME.search(args)) or ".cache/" in args
        if hit:
            count += 1
            tokens += call.result_tokens
    return count, tokens


# ---------------------------------------------------------------- records


def request_fields(usage: Usage) -> tuple[int | None, int | None]:
    """(requests, first_request_input_tokens) from a usage's per-request input sizes; (None, None) without them.

    M9 deduplicates Claude rows by message id and request id and takes Codex
    sizes from its per-response records, so each entry is one request.
    """
    sizes = usage.request_input_tokens or []
    if not sizes:
        return None, None
    return len(sizes), int(sizes[0])


def record_field(record: RunRecord, name: str) -> Any:
    """A record field of docs/internals/contracts.md 8.0 item 7: the field when results/1 has it, else ``record.extra[name]``."""
    if name in type(record).model_fields:
        return getattr(record, name)
    return record.extra.get(name) if isinstance(record.extra, dict) else None


def effective_outcome(record: RunRecord) -> str:
    """The outcome, reading ``extra["outcome"]`` for a token-limited run written before ``token_limit`` existed."""
    extra = record.extra.get("outcome") if isinstance(record.extra, dict) else None
    return str(extra) if extra == "token_limit" else record.outcome


def _build_record(data: dict[str, Any]) -> RunRecord:
    fields = RunRecord.model_fields
    extra = dict(data.get("extra") or {})
    clean: dict[str, Any] = {}
    for key, value in data.items():
        if key == "extra":
            continue
        if key in fields or key == "schema":
            clean[key] = value
        elif value is not None:
            extra[key] = value
    clean["extra"] = extra
    return RunRecord.model_validate(clean)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _loadavg() -> float | None:
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def _on_mounted_volume(path: Path) -> bool:
    """True when ``path`` sits on a disk macOS mounted beside the startup disk."""
    return Path(path).parts[1:2] == ("Volumes",)


def _machine() -> str:
    import platform

    arch = platform.machine() or "unknown"
    system = platform.system().lower() or "unknown"
    mem = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        mem = int(round(pages * size / 1024**3))
    except (ValueError, OSError, AttributeError):
        mem = None
    return f"{system}-{arch}" + (f"-{mem}gb" if mem else "")


# ---------------------------------------------------------------- concurrency


class _Active:
    """Runs in progress, by CLI, so a record can say whether another run of its CLI overlapped."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.runs: dict[int, dict[str, Any]] = {}
        self.next_id = 0

    def start(self, harness: str) -> tuple[int, int]:
        with self.lock:
            self.next_id += 1
            rid = self.next_id
            overlapped = False
            for other in self.runs.values():
                if other["harness"] == harness:
                    other["overlap"] = True
                    overlapped = True
            concurrent = len(self.runs)
            self.runs[rid] = {"harness": harness, "overlap": overlapped}
            return rid, concurrent

    def finish(self, rid: int) -> bool:
        with self.lock:
            entry = self.runs.pop(rid, {"overlap": False})
            return bool(entry["overlap"])


_ACTIVE = _Active()


# ---------------------------------------------------------------- the process


class _Watch:
    """State the stream threads share with the main thread."""

    def __init__(self, budget: int | None, turns: int | None) -> None:
        self.budget = budget
        self.turns = turns
        self.tokens: TokenCounts | None = None
        self.tool_ids: set[str] = set()
        self.stop_reason: str | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def usage(self, counts: TokenCounts | None) -> None:
        if counts is None:
            return
        with self.lock:
            if self.tokens is None or counts.total >= self.tokens.total:
                self.tokens = counts
            if (
                self.budget is not None
                and self.tokens.total > self.budget
                and self.stop_reason is None
            ):
                self.stop_reason = "tokens"
                self.stop_event.set()

    def tool_call(self, key: str) -> None:
        with self.lock:
            self.tool_ids.add(key)
            if (
                self.turns is not None
                and len(self.tool_ids) >= self.turns
                and self.stop_reason is None
            ):
                self.stop_reason = "turns"
                self.stop_event.set()


def _tool_keys(line: str) -> list[str]:
    """Tool calls a transcript line announces, as stable keys, for either CLI."""
    text = line.strip()
    if not text.startswith("{"):
        return []
    try:
        ev = json.loads(text)
    except ValueError:
        return []
    if not isinstance(ev, dict):
        return []
    if ev.get("type") == "assistant":
        msg = ev.get("message") or {}
        return [
            f"claude:{b.get('id')}"
            for b in msg.get("content") or []
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
    if ev.get("type") == "item.completed":
        item = ev.get("item") or {}
        if item.get("type") in ("command_execution", "file_change", "mcp_tool_call"):
            return [f"codex:{item.get('id') or len(text)}:{hash(text)}"]
    return []


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _pump(stream: Any, out: Any, adapter: AgentAdapter, watch: _Watch) -> None:
    for raw in iter(stream.readline, b""):
        out.write(raw)
        out.flush()
        line = raw.decode("utf-8", "replace")
        try:
            watch.usage(adapter.usage_so_far(line))
        except Exception:
            pass
        for key in _tool_keys(line):
            watch.tool_call(key)
    stream.close()


def _tail_usage_files(
    adapter: AgentAdapter, run_dir: Path, watch: _Watch, done: threading.Event
) -> None:
    finder = getattr(adapter, "usage_files", None)
    if finder is None:
        return
    offsets: dict[Path, int] = {}
    while not done.is_set():
        for path in finder(run_dir):
            try:
                with path.open("rb") as handle:
                    handle.seek(offsets.get(path, 0))
                    chunk = handle.read()
                    offsets[path] = handle.tell()
            except OSError:
                continue
            for raw in chunk.splitlines():
                try:
                    watch.usage(adapter.usage_so_far(raw.decode("utf-8", "replace")))
                except Exception:
                    pass
        done.wait(0.5)


def _sampler(
    run_dir: Path,
    done: threading.Event,
    started: float,
    samples: list[float],
    first_draft: list[float],
) -> None:
    next_sample = started + LOAD_SAMPLE_S
    while not done.wait(1.0):
        now = time.monotonic()
        if not first_draft:
            out = run_dir / "out"
            if out.is_dir() and any(out.rglob("receipt.json")):
                first_draft.append((now - started) / 60.0)
        if now >= next_sample:
            value = _loadavg()
            if value is not None:
                samples.append(value)
            next_sample += LOAD_SAMPLE_S


def _mcp_server_command(run_dir: Path, profile: Profile, *, extra: Sequence[str] = ()) -> list[str]:
    """``cutscene mcp`` with the run's own roots, started in the run folder."""
    from .tasks import _PROFILE_SHORT

    short = {v: k for k, v in _PROFILE_SHORT.items() if k in ("lean", "quality", "max")}[profile]
    run = str(Path(run_dir).resolve())
    return [
        "/bin/sh",
        "-c",
        'cd "$0" && exec "$@"',
        run,
        sys.executable,
        "-m",
        "cutscene",
        "mcp",
        "--root",
        run,
        "--root",
        str(Path(run) / "footage"),
        "--out",
        str(Path(run) / "out"),
        "--no-user-config",
        "--profile",
        short,
        *extra,
    ]


def _harness_config(config: Config, run_dir: Path, logs: Path) -> Config:
    packs = [*config.pack_dirs, data_dir("packs")]
    cfg = explicit_config(
        [run_dir], logs, base_dir=run_dir, cache_dir=config.cache_dir, pack_dirs=packs
    )
    return cfg.model_copy(
        update={
            "asr_engine": config.asr_engine,
            "asr_model": config.asr_model,
            "ffmpeg": config.ffmpeg,
            "ffprobe": config.ffprobe,
            "chrome": config.chrome,
        }
    )


def _copy_footage(manifest: SetManifest, run_dir: Path) -> Path:
    target = run_dir / "footage"
    root = Path(manifest.root)
    for entry in manifest.files:
        clone_file(root / entry.path, target / entry.path)
    lock_tree(target)
    return target


def _footage_changed(manifest: SetManifest, run_dir: Path) -> list[str]:
    root = run_dir / "footage"
    changed = []
    for entry in manifest.files:
        path = root / entry.path
        if (
            not path.is_file()
            or path.stat().st_size != entry.size_bytes
            or file_sha256(path) != entry.sha256
        ):
            changed.append(entry.path)
    return changed


_SET_LOCKS: dict[str, threading.Lock] = {}
_SET_LOCKS_GUARD = threading.Lock()


def _set_lock(root: str) -> threading.Lock:
    with _SET_LOCKS_GUARD:
        return _SET_LOCKS.setdefault(root, threading.Lock())


def _seed_run_entry(clone: Path, transcript: Any, run_cfg: Config) -> bool:
    """Write ``transcript`` into the run cache as the entry M2 looks up for ``clone``.

    M2 keys a cache entry by the file's real path, size and modification time
    plus the engine, model and language, and stores those values in the entry
    (``extra["cache"]``). The set's transcript is re-keyed to the clone's
    fingerprint and written under M2's own key and pointer names, so a
    ``transcribe`` call on the clone in the run answers from the cache. False
    when M2 no longer has those functions, their signatures changed, or the
    entry does not read back through ``cached_transcript``; the caller then
    transcribes the clone itself.
    """
    from cutscene.core import transcribe as tr

    try:
        fingerprint = tr._fingerprint
        cache_meta = tr._cache_meta
        entry_key = tr._entry_key
        pointer_path = tr._pointer_path
    except AttributeError:
        return False
    meta = transcript.extra.get("cache") if isinstance(transcript.extra, dict) else None
    if not isinstance(meta, dict):
        return False
    try:
        fp = fingerprint(clone.resolve())
        new_meta = cache_meta(fp, meta["engine"], meta.get("model"), meta.get("language"))
        entry = run_cfg.cache_path("transcribe", entry_key(new_meta), ".json")
        pointer = pointer_path(run_cfg, fp)
    except (TypeError, KeyError):
        return False
    extra = {**transcript.extra, "cache": new_meta}
    _atomic_write(entry, transcript.model_copy(update={"extra": extra}).to_json())
    _atomic_write(pointer, entry.stem + "\n")
    # The entry must read back through M2's public lookup, or the run gets the clone transcribed.
    return tr.cached_transcript(clone, run_cfg) is not None


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same folder and a rename."""
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _warm_transcripts(manifest: SetManifest, run_dir: Path, config: Config) -> str:
    """Put a transcript of every media file with sound in the set into the run's own cache (``out/.cache``).

    A contestant's sandbox may not reach the GPU a speech engine needs (Metal
    is blocked inside macOS's sandbox: mlx-whisper fails with "No Metal
    device available"), so when the set was prepared with transcripts the
    harness makes them outside the sandbox, with its own engine, before the
    agent starts: clips, music and proxies, so a ``transcribe`` call on the
    whole folder answers from the cache. Every arm so gets the same
    harness-made transcripts the set holds as files.

    The set's own files are transcribed once, into the harness's persistent
    cache (``config.cache_dir``); ``prep_set`` already filled it, and a later
    run answers from it. Each run then gets one entry per clip of its own
    footage, re-keyed to the clone, and nothing else from that cache, which
    can hold transcripts of unrelated footage. Returns ``N of M in the run
    cache, K from the set cache, S s``.
    """
    from cutscene.core.transcribe import cached_transcript, transcribe_file

    has_transcripts = any(entry.role == "transcript" for entry in manifest.files)
    clips = [
        entry.path
        for entry in manifest.files
        if has_transcripts
        and entry.duration_s
        and entry.role not in ("transcript", "beats", "photo")
    ]
    if not clips:
        return "none in the set"
    started = time.monotonic()
    asr = {"asr_engine": config.asr_engine, "asr_model": config.asr_model}
    root = Path(manifest.root)
    set_cfg = explicit_config(
        [root], config.output_root, base_dir=root, cache_dir=config.cache_dir
    ).model_copy(update=asr)
    run_cfg = explicit_config(
        [run_dir], run_dir / "out", base_dir=run_dir, cache_dir=run_dir / "out" / ".cache"
    ).model_copy(update=asr)
    done = reused = 0
    for clip in clips:
        clone = run_dir / "footage" / clip
        try:
            with _set_lock(str(root.resolve())):
                before = cached_transcript(root / clip, set_cfg)
                transcript = transcribe_file(root / clip, config=set_cfg)
            hit = before is not None and before.extra.get("cache") == transcript.extra.get("cache")
            if not _seed_run_entry(clone, transcript, run_cfg):
                transcribe_file(clone, config=run_cfg)
            done += 1
            reused += int(hit)
        except CutsceneError as exc:
            log.info("no transcript for %s: %s", clip, exc.message)
    seconds = time.monotonic() - started
    return f"{done} of {len(clips)} in the run cache, {reused} from the set cache, {seconds:.1f} s"


def _prepare_revision(task: Task, run_dir: Path, config: Config, logs: Path) -> None:
    """Put the base cut in ``base/``: its edit list, its final render and the notes."""
    from .tasks import task_folder

    folder = task_folder(task)
    base_dir = run_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "base" / "edl.json", base_dir / "edl.json")
    shutil.copyfile(folder / "base" / "notes.json", base_dir / "notes.json")
    shutil.copyfile(folder / "base" / "notes.json", logs / "base_notes.json")
    shutil.copyfile(folder / "base" / "edl.json", logs / "base_edl.json")
    from cutscene.core.render import render

    cfg = _harness_config(config, run_dir, logs)
    result = render(
        str(base_dir / "edl.json"), logs / "base", config=cfg, draft=False, overwrite=True
    )
    for out in result.files:
        clone_file(Path(cfg.resolve_read(out.path)), base_dir / Path(out.path).name)
    receipt = logs / "base" / "receipt.json"
    if receipt.is_file():
        shutil.copyfile(receipt, base_dir / "receipt.json")
    lock_tree(base_dir)


def _estimate_ref(est: Estimate) -> EstimateRef:
    return EstimateRef(
        basis=est.basis,
        runs=est.runs,
        total_tokens_low=est.total_tokens.low,
        total_tokens_mid=est.total_tokens.mid,
        total_tokens_high=est.total_tokens.high,
        list_usd_low=est.list_usd.low if est.list_usd else None,
        list_usd_mid=est.list_usd.mid if est.list_usd else None,
        list_usd_high=est.list_usd.high if est.list_usd else None,
        minutes_low=est.minutes.low,
        minutes_mid=est.minutes.mid,
        minutes_high=est.minutes.high,
        list_usd_p90=est.p90.list_usd if est.p90 else None,
    )


def estimate_lines(est: Estimate, budget: int | None) -> list[str]:
    """The estimate as people read it: tokens by type first, then dollars, then minutes, then the budget."""
    lines = [f"estimate ({est.label}, {est.runs} runs behind it):"]
    tt = est.total_tokens
    lines.append(
        f"  tokens: {int(tt.low):,} to {int(tt.high):,}"
        + (f", median {int(tt.mid):,}" if tt.mid else "")
    )
    if est.tokens is not None:
        t = est.tokens
        lines.append(
            f"  by type: input {t.input:,}, cache read {t.cache_read:,}, cache write {t.cache_write:,}, output {t.output:,}"
        )
    if est.list_usd is not None:
        lines.append(f"  list dollars: ${est.list_usd.low:.2f} to ${est.list_usd.high:.2f}")
    else:
        lines.append("  list dollars: n/a (no published price for this model)")
    lines.append(f"  minutes: {est.minutes.low:.1f} to {est.minutes.high:.1f}")
    if budget is not None:
        lines.append(
            f"  budget: {budget:,} tokens"
            + (" (under the top of the range)" if tt.high > budget else "")
        )
    return lines


def _confirm(question: str, *, yes: bool, ask: Callable[[str], bool] | None) -> bool:
    if yes:
        return True
    if ask is not None:
        return ask(question)
    if sys.stdin.isatty() and sys.stderr.isatty():
        sys.stderr.write(question + " [y/N] ")
        sys.stderr.flush()
        return sys.stdin.readline().strip().lower() in ("y", "yes")
    return False


def _codex_window(adapter: AgentAdapter, run_dir: Path) -> str | None:
    finder = getattr(adapter, "usage_files", None)
    if finder is None:
        return None
    for path in reversed(finder(run_dir)):
        for ev in _lines(path):
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else ev
            limits = payload.get("rate_limits") if isinstance(payload, dict) else None
            primary = limits.get("primary") if isinstance(limits, dict) else None
            minutes = primary.get("window_minutes") if isinstance(primary, dict) else None
            if isinstance(minutes, (int, float)):
                return (
                    "five_hour"
                    if minutes <= 300
                    else ("seven_day" if minutes <= 10080 else "weekly")
                )
    return None


def _credits(usage: Usage, model: str) -> float | None:
    try:
        from cutscene.cost.prices import credits_for, load_snapshot
    except ImportError:
        return None
    try:
        value = credits_for(
            usage.model_copy(update={"model": usage.model or model}), load_snapshot()
        )
    except CutsceneError:
        return None
    return float(value) if value is not None else None


def _outputs_from_render(result: Any) -> list[OutputHash]:
    return [
        OutputHash(
            name=Path(o.path).name,
            sha256=o.sha256,
            rendition=o.rendition,
            frames=o.frames,
            duration_s=round(o.duration_s, 3),
        )
        for o in result.files
    ]


def _file_outputs(files: Sequence[Path]) -> list[OutputHash]:
    return [OutputHash(name=p.name, sha256=file_sha256(p), rendition=p.stem) for p in files]


class _Scored:
    def __init__(self) -> None:
        self.checks: list[CheckOutcome] = []
        self.outputs: list[OutputHash] = []
        self.check_set: CheckSetRef | None = None
        self.hard_ok: bool | None = None
        self.render_minutes = 0.0
        self.check_minutes = 0.0
        self.finished = 0
        self.passing = 0
        self.errors: list[str] = []


def _check_set_ref(report: Any) -> CheckSetRef:
    name, _, version = str(report.check_set).partition("@")
    return CheckSetRef(name=name, version=int(version or 1), sha256=report.check_set_sha256)


def _score(
    task: Task,
    spec: RunSpec,
    adapter: AgentAdapter,
    run_dir: Path,
    logs: Path,
    config: Config,
    footage: SetManifest,
    sets_root: Path | None,
) -> _Scored:
    """Render the deliverable with the harness's own tools and run the checks on it."""
    from cutscene.core.checks import run_checks, to_outcomes

    scored = _Scored()
    cfg = _harness_config(config, run_dir, logs)
    kind = deliverable_kind(task)
    n = outputs_of(task)
    agent_files = bool(getattr(adapter, "renders_itself", False)) or spec.variant == "raw"
    rendered_by = "agent" if agent_files and kind != "post" else "cutscene"
    pack = None
    if (spec.pack or task.pack) and kind != "post":
        from cutscene.packs.load import load_pack

        try:
            pack = load_pack(spec.pack or task.pack or "", cfg)
        except CutsceneError as exc:
            scored.errors.append(f"pack: {exc.message}")
    hard_parts: list[bool] = []
    for k in range(1, n + 1):
        sub = run_dir / "out" / str(k) if n > 1 else run_dir
        dest = logs / "render" / (str(k) if n > 1 else "final")
        if kind == "post":
            ok = _score_post(task, sub, dest, cfg, scored)
        elif rendered_by == "agent":
            folder = sub / "out" if n == 1 else sub
            files = sorted(p for p in folder.glob("*.mp4") if p.is_file())
            if not files:
                scored.errors.append(
                    f"output {k}: no video file in {folder.relative_to(run_dir).as_posix()}"
                )
                hard_parts.append(False)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            copies = []
            for f in files:
                clone_file(f, dest / f.name)
                copies.append(dest / f.name)
            scored.finished += 1
            t0 = time.monotonic()
            report = run_checks(copies, config=cfg, task=task, pack=pack)
            scored.check_minutes += (time.monotonic() - t0) / 60.0
            scored.outputs += _file_outputs(copies)
            scored.checks += to_outcomes(report)
            scored.check_set = _check_set_ref(report)
            ok = report.ok
        else:
            edl_path = sub / "edl.json"
            if not edl_path.is_file():
                scored.errors.append(f"output {k}: no edl.json")
                hard_parts.append(False)
                continue
            ok = _score_edl(
                task, spec, edl_path, dest, cfg, pack, footage, sets_root, scored, run_dir, logs
            )
        hard_parts.append(bool(ok))
        if ok:
            scored.passing += 1
    scored.hard_ok = all(hard_parts) if hard_parts else False
    scored.render_minutes = round(scored.render_minutes, 3)
    scored.check_minutes = round(scored.check_minutes, 3)
    return scored


def _score_edl(
    task: Task,
    spec: RunSpec,
    edl_path: Path,
    dest: Path,
    cfg: Config,
    pack: Any,
    footage: SetManifest,
    sets_root: Path | None,
    scored: _Scored,
    run_dir: Path,
    logs: Path,
) -> bool:
    from cutscene.core import edl as e
    from cutscene.core.checks import run_checks, to_outcomes
    from cutscene.core.render import render

    try:
        doc = e.load_edl(str(edl_path), cfg)
    except CutsceneError as exc:
        scored.errors.append(f"edl.json does not load: {exc.message}")
        return False
    t0 = time.monotonic()
    try:
        result = render(doc, dest, config=cfg, draft=False, overwrite=True, pack=pack)
    except CutsceneError as exc:
        scored.render_minutes += (time.monotonic() - t0) / 60.0
        scored.errors.append(f"render failed ({exc.code}): {exc.message}")
        return False
    scored.render_minutes += (time.monotonic() - t0) / 60.0
    scored.finished += 1
    scored.outputs += _outputs_from_render(result)
    t1 = time.monotonic()
    report = run_checks(dest, config=cfg, task=task, pack=pack)
    scored.check_minutes += (time.monotonic() - t1) / 60.0
    scored.checks += to_outcomes(report)
    scored.check_set = _check_set_ref(report)
    ok = bool(report.ok)
    extra = _extra_outcomes(task, doc, cfg, pack, footage, sets_root, run_dir, logs, dest)
    scored.checks += extra
    if any(o.hard and o.ok is False for o in extra):
        ok = False
    return ok


def _extra_outcomes(
    task: Task,
    doc: Any,
    cfg: Config,
    pack: Any,
    footage: SetManifest,
    sets_root: Path | None,
    run_dir: Path,
    logs: Path,
    dest: Path,
) -> list[CheckOutcome]:
    out: list[CheckOutcome] = []
    if sets_root is not None:
        from .quality import load_quality_map, map_path, score_clips

        path = map_path(sets_root, footage.name)
        if path.is_file():
            qmap = load_quality_map(path)
            if qmap.set_sha256 == footage.sha256():
                from cutscene.core.probe import media_for_edl

                out += score_clips(doc, qmap, media=media_for_edl(doc, cfg, pack))
    if deliverable_kind(task) == "revision":
        out += _revision_outcomes(doc, run_dir, logs, dest)
    return out


def _revision_outcomes(doc: Any, run_dir: Path, logs: Path, dest: Path) -> list[CheckOutcome]:
    from .revision import revision_checks_from_files

    # The base cut and the notes are the harness's own copies in the log folder;
    # only the answers come from the agent's notes.json, so an agent cannot pass
    # by rewriting the base cut or by rewriting or dropping notes.
    return revision_checks_from_files(
        logs / "base_edl.json",
        logs / "base_notes.json",
        doc,
        run_dir / "notes.json",
        base_receipt=logs / "base" / "receipt.json",
        revised_receipt=dest / "receipt.json",
    )


def _score_post(task: Task, sub: Path, dest: Path, cfg: Config, scored: _Scored) -> bool:
    from cutscene.schemas.task import PhotoSpec

    post_path = sub / "post.json"
    if not post_path.is_file():
        scored.errors.append("no post.json")
        return False
    try:
        from cutscene.photo.checks import check_post  # type: ignore[import-not-found,unused-ignore]
        from cutscene.photo.render import load_post, render_post  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        raise Unavailable(
            f"cutscene.photo is not in this build ({exc}), so a carousel cannot be scored",
            feature="photo",
            fix="install a cutscene build that ships cutscene.photo (module P1)",
        ) from None
    t0 = time.monotonic()
    try:
        post = load_post(str(post_path), cfg)
        result = render_post(post, dest, config=cfg, overwrite=True)
    except CutsceneError as exc:
        scored.errors.append(f"post render failed ({exc.code}): {exc.message}")
        return False
    scored.render_minutes += (time.monotonic() - t0) / 60.0
    scored.finished += 1
    slides = [
        Path(cfg.resolve_read(s)) if not Path(str(s)).is_absolute() else Path(str(s))
        for s in result.slides
    ]
    scored.outputs += _file_outputs(slides)
    t1 = time.monotonic()
    from cutscene.core.checks import to_outcomes

    report = check_post(dest, config=cfg, spec=task.spec.photo or PhotoSpec())
    scored.check_minutes += (time.monotonic() - t1) / 60.0
    scored.checks += to_outcomes(report)
    scored.check_set = _check_set_ref(report)
    return bool(report.ok)


def run_one(
    spec: RunSpec,
    *,
    config: Config,
    work_root: Path,
    ledger: Path,
    yes: bool = False,
    cap_usd: float | None = None,
    ask: Callable[[str], bool] | None = None,
    say: Callable[[str], None] | None = None,
    sets_root: Path | None = None,
) -> RunRecord:
    """Run one spec end to end and append its record to ``ledger``.

    Raises before starting: Unavailable when the adapter cannot run here,
    ``Refused`` with ``over_budget`` when the estimate's top is over the
    token budget and nobody confirmed (``yes`` or ``ask``), ``over_cap`` when
    the dollar estimate passes ``cap_usd``, ``budget_required`` for ``max``
    without a budget, and ``not_isolated`` for a work root inside a
    repository. Once the agent has started, every ending is a record.
    """
    from cutscene import __version__
    from cutscene.cost.estimate import estimate, features_for, relevant_history
    from cutscene.cost.ledger import apply_usage
    from cutscene.cost.prices import load_snapshot

    from .results import find_ledgers, load_results

    speak = say or _stderr
    adapter = make_adapter(spec.harness)
    why = adapter.available()
    if why is not None:
        raise Unavailable(
            f"{spec.harness} cannot run here: {why}", feature="bench.adapter", fix=why
        )
    task = load_task_by_id(spec.task)
    footage = resolve_set(spec.footage, config, sets_root)
    root = sets_root
    if root is None and footage.name != "sample":
        root = Path(footage.root).parent
    features = features_for(
        task=task,
        config=config,
        variant=spec.variant,
        profile=spec.profile,
        mcp=spec.variant == "mcp",
    )
    try:
        history_paths = [
            p for p in find_ledgers(config, [Path(ledger)]) if p.is_file() and p.suffix != ".lock"
        ]
        records = load_results(history_paths)
    except CutsceneError:
        records = []
    family = family_of(task)
    est_harness = spec.harness if spec.harness in _CLI_HARNESSES else "claude-code"
    est = estimate(
        spec.model,
        harness=est_harness,
        features=features,
        history=relevant_history(records, family=family, harness=est_harness),
        cap_usd=cap_usd,
    )
    budget = run_budget(spec, est)
    for line in estimate_lines(est, budget):
        speak(line)
    if budget is not None and est.total_tokens.high > budget:
        question = (
            f"the estimate's top, {int(est.total_tokens.high):,} tokens, is over the budget of "
            f"{budget:,}; start {spec.run_id()} anyway?"
        )
        if not _confirm(question, yes=yes, ask=ask):
            raise Refused(
                f"the estimate's top, {int(est.total_tokens.high):,} tokens, is over the budget of {budget:,} tokens",
                code="over_budget",
                fix=f"raise --budget-tokens to {int(est.total_tokens.high):,}, or pass --yes to start anyway",
            )
    if cap_usd is not None and est.over_cap:
        high = est.list_usd.high if est.list_usd else None
        question = f"the estimate's high end, ${high:.2f}, is over the cap of ${cap_usd:.2f}; start anyway?"
        if not _confirm(question, yes=yes, ask=ask):
            raise Refused(
                f"the estimate's high end, ${high:.2f}, is over the cap of ${cap_usd:.2f}"
                if high is not None
                else f"the estimate is over the cap of ${cap_usd:.2f}",
                code="over_cap",
                fix="raise --cap-usd, or pass --yes to start anyway",
            )

    run_id = spec.run_id()
    run_dir = make_run_dir(work_root, run_id)
    logs = Path(work_root).resolve() / "logs" / run_id
    if logs.exists():
        unlock_tree(logs)
        shutil.rmtree(logs)
    logs.mkdir(parents=True)
    _copy_footage(footage, run_dir)
    if deliverable_kind(task) == "revision":
        _prepare_revision(task, run_dir, config, logs)
    pack = None
    if spec.pack or task.pack:
        from cutscene.packs.load import load_pack

        pack = load_pack(spec.pack or task.pack or "", _harness_config(config, run_dir, logs))
    handoff = write_handoff(
        task,
        run_dir,
        variant=spec.variant,
        profile=spec.profile,
        footage=footage,
        pack=pack,
        config=config,
        guide=spec.guide,
        token_budget=budget,
    )
    if spec.variant == "mcp":
        server = {
            "command": _mcp_server_command(run_dir, spec.profile),
            "env": {
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "CUTSCENE_CALL_LOG": str(run_dir / "calls.jsonl"),
            },
        }
        (run_dir / ".mcp-command.json").write_text(json.dumps(server, indent=1), encoding="utf-8")
    assert_isolated(run_dir)
    prepare = getattr(adapter, "prepare", None)
    if prepare is not None:
        prepare(spec, run_dir)
    capabilities = probe_capabilities(adapter, run_dir, model=spec.model)
    if spec.variant in ("tooled", "mcp"):
        capabilities["transcripts"] = _warm_transcripts(footage, run_dir, config)

    if hasattr(adapter, "extra_deny"):
        # The harness folders outside the work root: the sets folder (quality
        # maps), the original set and the ledger's folder.
        fenced = [Path(footage.root), Path(ledger).resolve().parent]
        if root is not None:
            fenced.append(Path(root))
        adapter.extra_deny = [str(p.resolve()) for p in fenced]
    argv = adapter.command(spec, run_dir)
    env = adapter.env(spec, run_dir)
    transcript = logs / "transcript.jsonl"
    stderr_path = logs / "stderr.txt"
    watch = _Watch(budget, spec.limits.turns)
    started_utc = _now()
    load_start = _loadavg()
    samples: list[float] = []
    first_draft: list[float] = []
    active_id, concurrent = _ACTIVE.start(spec.harness)
    timed_out = False
    exit_code: int | None
    started = time.monotonic()
    done = threading.Event()
    with transcript.open("wb") as out, stderr_path.open("wb") as err:
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(run_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=err,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            err.write(f"could not start {argv[0]}: {exc.strerror or exc}\n".encode())
            proc = None
        if proc is not None:
            assert proc.stdout is not None
            pump = threading.Thread(
                target=_pump, args=(proc.stdout, out, adapter, watch), daemon=True
            )
            tail = threading.Thread(
                target=_tail_usage_files, args=(adapter, run_dir, watch, done), daemon=True
            )
            sampler = threading.Thread(
                target=_sampler, args=(run_dir, done, started, samples, first_draft), daemon=True
            )
            pump.start()
            tail.start()
            sampler.start()
            deadline = started + spec.limits.minutes * 60.0
            while True:
                if proc.poll() is not None:
                    break
                if watch.stop_event.wait(0.2):
                    _kill_group(proc)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _kill_group(proc)
                    break
            exit_code = proc.wait()
            pump.join(timeout=30)
            done.set()
            tail.join(timeout=5)
            sampler.join(timeout=5)
        else:
            exit_code = 127
            done.set()
    wall_minutes = (time.monotonic() - started) / 60.0
    overlapped = _ACTIVE.finish(active_id)
    ended_utc = _now()
    cleanup_notes: list[str] = []
    cleanup = getattr(adapter, "cleanup", None)
    if cleanup is not None:
        cleanup_notes = list(cleanup(run_dir) or [])
    finder = getattr(adapter, "usage_files", None)
    if finder is not None:
        rollouts = finder(run_dir)
        if rollouts:
            (logs / "rollout.path").write_text(str(rollouts[-1]) + "\n", encoding="utf-8")
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    usage = adapter.parse(
        transcript, model=spec.model, exit_code=exit_code, stderr_text=stderr_text
    )

    stop = watch.stop_reason
    if timed_out:
        outcome, capped = "timeout", "time"
    elif stop == "turns":
        outcome, capped = "turn_limit", "turns"
    elif stop == "tokens":
        outcome, capped = "token_limit", "tokens"
    elif exit_code == 0 and usage.completed:
        outcome, capped = "finished", "none"
    else:
        outcome, capped = "crashed", "none"
    if stop == "tokens" and watch.tokens is not None and usage.tokens.total < watch.tokens.total:
        usage = usage.model_copy(update={"tokens": watch.tokens})
    if outcome in ("timeout", "turn_limit", "token_limit"):
        usage = usage.model_copy(update={"outage": None})

    scored = _Scored()
    if outcome == "finished" and usage.outage is None:
        try:
            scored = _score(task, spec, adapter, run_dir, logs, config, footage, root)
        except CutsceneError as exc:
            scored.errors.append(f"scoring failed ({exc.code}): {exc.message}")
            scored.hard_ok = False
    changed = _footage_changed(footage, run_dir)
    scored.checks.append(
        CheckOutcome(name="originals_untouched", layer="delivery", hard=True, ok=not changed)
    )
    if changed:
        scored.hard_ok = False
    summary = summarize_call_log(run_dir / "calls.jsonl")
    readbacks, readback_tokens = count_readbacks(
        adapter, transcript, run_dir=run_dir, config=config
    )
    n_requests, first_request = request_fields(usage)
    agents = getattr(usage, "agents", None)
    plan_window = _codex_window(adapter, run_dir) if spec.harness == "codex" else None
    plan_resolution = {"codex": 1.0, "claude-code": 0.1}.get(spec.harness)
    n_outputs = outputs_of(task)
    rendered_by = (
        "agent"
        if (getattr(adapter, "renders_itself", False) or spec.variant == "raw")
        and deliverable_kind(task) != "post"
        else "cutscene"
    )
    checks_total = len(scored.checks)
    data: dict[str, Any] = {
        "run_id": run_id,
        "suite": spec.suite,
        "task": task.id,
        "task_version": task.version,
        "family": family_of(task),
        "model": spec.model,
        "harness": spec.harness,
        "cli_version": adapter.version(),
        "effort": spec.effort,
        "variant": spec.variant,
        "profile": spec.profile,
        "rendered_by": rendered_by,
        "pack": f"{pack.pack.name}@{pack.pack.version}" if pack is not None else None,
        "rep": spec.rep,
        "attempt": spec.attempt,
        "brief_sha256": handoff.brief_sha256,
        "footage_manifest_sha256": footage.sha256(),
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "wall_minutes": round(wall_minutes, 3),
        "minutes_to_first_draft": round(first_draft[0], 3) if first_draft else None,
        "render_minutes": scored.render_minutes,
        "check_minutes": scored.check_minutes,
        "outcome": outcome,
        "capped_by": capped,
        "limits": {
            "minutes": spec.limits.minutes,
            "turns": spec.limits.turns,
            "usd": cap_usd,
            "tokens": budget,
        },
        "scored": outcome != "aborted_outage",
        "exit_code": exit_code,
        "error": _error_text(outcome, scored.errors + cleanup_notes, usage.error, spec, budget),
        "load": Load(
            concurrent_runs=concurrent,
            load_avg_1m_start=load_start,
            load_avg_1m=samples,
            disk="external" if _on_mounted_volume(run_dir) else "internal",
        ).model_dump(),
        "capabilities": capabilities,
        "tools_enabled": handoff.tools,
        "check_set": scored.check_set.model_dump() if scored.check_set else None,
        "checks_passed": sum(1 for c in scored.checks if c.ok is True),
        "checks_total": checks_total,
        "hard_ok": scored.hard_ok if checks_total else None,
        "checks": [c.model_dump() for c in scored.checks],
        "outputs": [o.model_dump() for o in scored.outputs],
        "estimate": _estimate_ref(est).model_dump(),
        "handed": summary.handed.model_dump() if spec.variant in ("tooled", "mcp") else None,
        "cutscene_version": __version__,
        "machine": _machine(),
        "extra": {
            "features": features.model_dump(),
            "ran_alone": not overlapped,
            "profile_label": profile_label(spec.profile),
            # B2 contract notes 3 and 4: where the scored outputs are (the
            # harness's own render, or its copies of the agent's files), and the
            # spec they were held to, so a regrade survives an edit to the task.
            "out_dir": str(
                (logs / "render" / ("final" if outputs_of(task) == 1 else "")).resolve()
            ),
            "spec": task.spec.model_dump(mode="json"),
        },
        "requests": n_requests,
        "first_request_input_tokens": first_request,
        "guide_sha256": handoff.guide_sha256,
        "codex_credits": _credits(usage, spec.model) if spec.harness == "codex" else None,
        "plan_window": plan_window,
        "plan_resolution_pct": plan_resolution
        if usage.plan_used_percent_delta is not None
        else None,
        "plan_overlap": overlapped,
        "subagents": [a.model_dump() if hasattr(a, "model_dump") else a for a in agents]
        if agents
        else [],
        "pool_clips": footage.clips(),
        "pool_minutes": footage.minutes(),
        "outputs_planned": n_outputs,
        "outputs_finished": scored.finished,
        "outputs_passing": scored.passing,
        "render_calls": summary.render_calls,
        "fix_rounds": summary.fix_rounds,
        "readbacks": readbacks,
        "readback_tokens": readback_tokens,
        "invalid_input_errors": summary.invalid_input_errors,
        "budget_tokens": budget,
    }
    record = _build_record(data)
    record = apply_usage(record, usage, load_snapshot())
    if overlapped:
        record = record.model_copy(update={"plan_share_pct": None})
    write_record(record, Path(ledger))
    (logs / "record.json").write_text(record.to_json(exclude_none=False), encoding="utf-8")
    speak(_record_line(record))
    return record


def _error_text(
    outcome: str, notes: Sequence[str], usage_error: str | None, spec: RunSpec, budget: int | None
) -> str | None:
    """The record's error: the limit that stopped a capped run, else the harness's notes, else the CLI's error."""
    caps = {
        "token_limit": f"stopped at the token budget of {budget or 0:,} tokens",
        "timeout": f"stopped at the time limit of {spec.limits.minutes:g} minutes",
        "turn_limit": f"stopped at the turn limit of {spec.limits.turns or 0} tool calls",
    }
    parts = [caps[outcome]] if outcome in caps else []
    parts += list(notes)
    if not parts and outcome != "finished" and usage_error:
        parts.append(usage_error)
    return "; ".join(parts)[:2000] if parts else None


def write_record(record: RunRecord, ledger: Path) -> None:
    """Append a record to the ledger with S1's ``write_result``.

    A skipped check's ``ok`` is null and defaults to null on reading, so a
    record with skipped checks reads back from the compact line.
    """
    from .results import write_result

    write_result(record, Path(ledger))


def _stderr(text: str) -> None:
    sys.stderr.write(text + "\n")


def _record_line(record: RunRecord) -> str:
    t = record.tokens
    usd = f"${record.list_usd:.2f}" if record.list_usd is not None else "n/a"
    checks = f"{record.checks_passed} of {record.checks_total} checks"
    return (
        f"{record.run_id}: {effective_outcome(record)}, {t.total:,} tokens "
        f"(cache read {t.cache_read:,}), {usd}, {record.wall_minutes:.1f} min, {checks}, "
        f"hard checks {'pass' if record.hard_ok else 'fail'}"
    )


def run_matrix(
    specs: Sequence[RunSpec],
    *,
    config: Config,
    work_root: Path,
    ledger: Path,
    parallel: int = 2,
    per_cli: int = 2,
    yes: bool = False,
    cap_usd: float | None = None,
    ask: Callable[[str], bool] | None = None,
    say: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    sets_root: Path | None = None,
) -> list[RunRecord]:
    """Run specs in order, at most ``parallel`` at once and ``per_cli`` per CLI.

    A spec whose cell already has an attempt in the ledger that is not an
    outage is skipped, so a stopped suite resumes; after recorded outages, or a
    run folder a stopped run left without a record, it goes on from the next
    attempt number. An outage is saved as
    ``aborted_outage`` (``scored: false``) and retried after its reset time or
    30 minutes, at most 4 attempts and 8 hours in all; every attempt goes to
    the ledger. ``cap_usd`` is the dollar reserve: each spec's estimate is
    checked against it before the spec starts.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .results import load_results

    speak = say or _stderr
    recorded: dict[str, str] = {}
    if Path(ledger).is_file():
        for r in load_results([Path(ledger)]):
            recorded[r.run_id] = r.outcome
    runs_root = Path(work_root).expanduser().resolve() / "runs"

    def resume_from(spec: RunSpec) -> RunSpec | None:
        """The attempt to start with, or None when the cell needs no run.

        A cell whose ledger holds an attempt that is not an outage is done. After
        recorded outages the next attempt number follows, and a run folder left
        by a run that wrote no record is passed over the same way, so a stopped
        suite resumes without reusing a folder.
        """
        current = spec
        while True:
            outcome = recorded.get(current.run_id())
            if outcome is not None and outcome != "aborted_outage":
                speak(f"{current.run_id()}: in the ledger already, skipped")
                return None
            folder = runs_root / current.run_id()
            stray = outcome is None and folder.is_dir() and any(folder.iterdir())
            if outcome is None and not stray:
                return current
            current = current.model_copy(update={"attempt": current.attempt + 1})

    gates: dict[str, threading.Semaphore] = {}
    gate_lock = threading.Lock()

    def gate(harness: str) -> threading.Semaphore:
        with gate_lock:
            if harness not in gates:
                gates[harness] = threading.Semaphore(max(1, per_cli))
            return gates[harness]

    starts = [resume_from(spec) for spec in specs]
    if parallel > 1:
        # A contestant's read fence lists the run folders that exist when it
        # starts. Making every first run folder now, empty, puts each one in the
        # fence of every run that starts beside it.
        Path(work_root).expanduser().mkdir(parents=True, exist_ok=True)
        assert_isolated(Path(work_root).expanduser())
        for begin in starts:
            if begin is not None:
                (runs_root / begin.run_id()).mkdir(parents=True, exist_ok=True)

    def work(index: int) -> list[RunRecord]:
        records: list[RunRecord] = []
        first = time.monotonic()
        spec = specs[index]
        start = starts[index]
        if start is None:
            return records
        outages = sum(
            1
            for attempt in range(spec.attempt, start.attempt)
            if recorded.get(spec.model_copy(update={"attempt": attempt}).run_id())
            == "aborted_outage"
        )
        if outages >= OUTAGE_MAX_ATTEMPTS:
            speak(f"{spec.run_id()}: {outages} outages in the ledger already; not retried")
            return records
        current = start
        while True:
            with gate(current.harness):
                record = run_one(
                    current,
                    config=config,
                    work_root=work_root,
                    ledger=ledger,
                    yes=yes,
                    cap_usd=cap_usd,
                    ask=ask,
                    say=speak,
                    sets_root=sets_root,
                )
            records.append(record)
            if record.outcome != "aborted_outage":
                return records
            outages += 1
            if outages >= OUTAGE_MAX_ATTEMPTS:
                return records
            resets = _resets_at(record)
            wait = max(0.0, resets - time.time()) if resets is not None else OUTAGE_WAIT_S
            if time.monotonic() - first + wait > OUTAGE_MAX_S:
                speak(f"{current.run_id()}: outage, and a retry would pass 8 hours; not retried")
                return records
            speak(
                f"{current.run_id()}: {record.outage_kind}; retrying in {wait / 60.0:.1f} minutes"
            )
            sleep(wait)
            current = current.model_copy(update={"attempt": current.attempt + 1})

    out: list[RunRecord] = []
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        for records in pool.map(work, range(len(specs))):
            out += records
    return out


def _resets_at(record: RunRecord) -> float | None:
    """When an outage lifts, if its message says: a Unix time, or a relative wait."""
    from cutscene.cost.usage import classify_outage

    found = classify_outage([record.error or ""])
    if found is not None and found.resets_at is not None:
        return float(found.resets_at)
    return None


# ---------------------------------------------------------------- commands


def _default_paths(
    config: Config, suite: str, work: str | None, ledger: str | None
) -> tuple[Path, Path]:
    if config.output_root is None and (work is None or ledger is None):
        raise Refused(
            "no output root is set",
            code="no_output_root",
            fix="pass --out DIR, or --work and --ledger",
        )
    root = Path(config.output_root) if config.output_root is not None else Path.cwd()
    work_root = Path(work).expanduser() if work else root / "bench"
    ledger_path = Path(ledger).expanduser() if ledger else root / "runs" / suite / "ledger.jsonl"
    return work_root, ledger_path


@command(
    "bench run",
    summary="Run a matrix of tasks, models, arms and profiles, and append every attempt to the ledger.",
)
def bench_run(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench run --task T --model M [options]``. One line per run on stderr; exit 0 when every run finished."""
    parser = argparse.ArgumentParser(prog="cutscene bench run")
    parser.add_argument(
        "--task", action="append", required=True, help="Task id; repeat for several."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model id, or harness:model (codex:gpt-6-luna, mock, oracle); repeat for several.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        choices=["lean", "guided", "tooled", "mcp", "raw"],
        help="Handoff variant; repeat for several. Default: tooled.",
    )
    parser.add_argument(
        "--profile",
        action="append",
        help="lean, quality or max; repeat for several. Default: quality.",
    )
    parser.add_argument("--guide", choices=["on", "off", "both"], default="on")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--suite", default="local")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--per-cli", type=int, default=2)
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument("--cap-usd", type=float, default=None)
    parser.add_argument(
        "--yes", action="store_true", help="Start runs whose estimate is over the budget or cap."
    )
    parser.add_argument(
        "--set",
        dest="set_ref",
        default=None,
        help="Footage set for every task: synthetic, sample, a name or a folder.",
    )
    parser.add_argument(
        "--sets", default=None, help="Folder that holds the sets and their quality maps."
    )
    parser.add_argument("--effort", default=None)
    parser.add_argument("--minutes", type=float, default=None, help="Wall-clock limit per run.")
    parser.add_argument(
        "--turns", type=int, default=None, help="Turn limit per run, counted as tool calls."
    )
    parser.add_argument(
        "--work",
        default=None,
        help="Work root, outside any repository. Default: <output root>/bench.",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="Ledger file. Default: <output root>/runs/<suite>/ledger.jsonl.",
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    config = ctx.config
    budget = (
        ns.budget_tokens if ns.budget_tokens is not None else getattr(config, "budget_tokens", None)
    )
    profiles = [
        canonical_profile(p)
        for p in (ns.profile or [getattr(config, "profile", None) or "quality"])
    ]
    guides = {"on": (True,), "off": (False,), "both": (True, False)}[ns.guide]
    specs = build_matrix(
        ns.task,
        ns.model,
        variants=ns.variant or ["tooled"],
        profiles=profiles,
        guides=guides,
        reps=ns.reps,
        suite=ns.suite,
        seed=ns.seed,
    )
    updates: dict[str, Any] = {}
    if budget is not None:
        updates["token_budget"] = budget
    if ns.set_ref:
        updates["footage"] = ns.set_ref
    if ns.effort:
        updates["effort"] = ns.effort
    fixed: list[RunSpec] = []
    for spec in specs:
        limits = spec.limits
        if ns.minutes is not None:
            limits = limits.model_copy(update={"minutes": ns.minutes})
        if ns.turns is not None:
            limits = limits.model_copy(update={"turns": ns.turns})
        fixed.append(spec.model_copy(update={**updates, "limits": limits}))
    work_root, ledger = _default_paths(config, ns.suite, ns.work, ns.ledger)
    records = run_matrix(
        fixed,
        config=config,
        work_root=work_root,
        ledger=ledger,
        parallel=ns.parallel,
        per_cli=ns.per_cli,
        yes=ns.yes,
        cap_usd=ns.cap_usd,
        sets_root=Path(ns.sets).expanduser() if ns.sets else None,
    )
    sys.stdout.write(
        json.dumps(
            {
                "runs": len(records),
                "finished": sum(1 for r in records if r.outcome == "finished"),
                "passed": sum(1 for r in records if r.passed),
                "ledger": config.display_path(ledger),
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    return 0 if records and all(r.outcome == "finished" for r in records) else 1


@command(
    "bench status",
    summary="Print each cell of a ledger: reps, passes, outages and median tokens, dollars and minutes.",
)
def bench_status(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench status [--ledger PATH] [--suite NAME]``: one line per cell, counts under 10 reps."""
    from .results import cells, find_ledgers, latest_attempts, load_results

    parser = argparse.ArgumentParser(prog="cutscene bench status")
    parser.add_argument("--ledger", action="append", default=None)
    parser.add_argument("--suite", default=None)
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    paths = [Path(p).expanduser() for p in ns.ledger] if ns.ledger else find_ledgers(ctx.config)
    records = [r for r in load_results(paths) if ns.suite is None or r.suite == ns.suite]
    if not records:
        sys.stdout.write("no runs in the ledger\n")
        return 0
    grouped = cells(
        latest_attempts(records) + [r for r in records if r.outcome == "aborted_outage"]
    )
    for key, cell in sorted(grouped.items()):
        name = " ".join(f"{k}={v}" for k, v in cell.key.items() if v)
        tokens = (
            f"{int(cell.total_tokens_median):,}" if cell.total_tokens_median is not None else "n/a"
        )
        usd = f"${cell.list_usd_median:.2f}" if cell.list_usd_median is not None else "n/a"
        minutes = f"{cell.minutes_median:.1f}" if cell.minutes_median is not None else "n/a"
        sys.stdout.write(
            f"{name}: {cell.rate_text} passed, outages {cell.outages}, median tokens {tokens}, "
            f"{usd}, {minutes} min\n"
        )
        _ = key
    return 0


@command(
    "bench export",
    summary="Write tasks in another benchmark's format: --harbor for Harbor task folders.",
)
def bench_export(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench export --harbor --out DIR [--task T ...]``. Prints one JSON line per task folder written."""
    from .harbor import export_harbor
    from .tasks import list_tasks

    parser = argparse.ArgumentParser(prog="cutscene bench export")
    parser.add_argument(
        "--harbor", action="store_true", required=True, help="Write Harbor task folders."
    )
    parser.add_argument(
        "--out", required=True, help="Folder to write into, inside the output root."
    )
    parser.add_argument(
        "--task", action="append", default=None, help="Task id; default: every task."
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    tasks = [load_task_by_id(t) for t in ns.task] if ns.task else list_tasks()
    out_dir = ctx.config.resolve_write(Path(ns.out))
    for task in tasks:
        folder = export_harbor(task, out_dir, config=ctx.config)
        sys.stdout.write(
            json.dumps(
                {"task": task.id, "folder": ctx.config.display_path(folder)}, separators=(",", ":")
            )
            + "\n"
        )
    return 0

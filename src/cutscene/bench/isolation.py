"""Run folders an agent cannot see out of, the capability probes, and ``cutscene doctor --ping``.

Module B1 (docs/internals/contracts.md section 8). Every run gets an empty folder outside any
repository: no parent of it may hold ``AGENTS.md``, ``CLAUDE.md``, ``.agents``
or ``.git`` (SWE-bench issue 465), and nothing from the harness folder
(``solution/``, ``broken/``, ``checks.toml``, a quality map) may sit inside it.
``assert_isolated`` runs before the handoff is copied in and again after.

``probe_capabilities`` records, for every run, what the contestant's sandbox
offers without spending a token: the CLI's version, the image tool it
declares, the HDR route of this machine's ffmpeg (proved by a 1-second encode),
how plates are drawn, and for the mcp variant whether ``cutscene mcp`` starts
and how many tools it lists. ``ping`` adds the probes that need a model and
spends tokens, so no test calls it with a real CLI.

Error codes: ``not_isolated``, ``exists``.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.errors import Refused
from cutscene.tools.registry import ToolContext

if TYPE_CHECKING:
    from cutscene.schemas.task import Variant

    from .adapters import AgentAdapter

__all__ = [
    "FORBIDDEN_NAMES",
    "HARNESS_ONLY_NAMES",
    "assert_isolated",
    "lock_tree",
    "make_run_dir",
    "mcp_list_probe",
    "ping",
    "probe_capabilities",
    "unlock_tree",
]

FORBIDDEN_NAMES = ("AGENTS.md", "CLAUDE.md", ".agents", ".git")
"""Names that must not sit in any parent of a run folder: an agent CLI would read them as instructions or context."""

HARNESS_ONLY_NAMES = ("solution", "broken", "checks.toml")
"""Names from a task folder that must never reach a run folder."""

_QUALITY_SUFFIX = ".quality.json"


def _forbidden_in(folder: Path) -> str | None:
    for name in FORBIDDEN_NAMES:
        if os.path.lexists(folder / name):
            return name
    return None


def assert_isolated(run_dir: Path) -> None:
    """Refuse a run folder that an agent could read instructions or answers from.

    Raises ``Refused(code="not_isolated")`` naming the folder that holds a
    forbidden name: the run folder itself or any parent up to the file system
    root, or, inside the run folder at any depth, a forbidden name, a
    ``solution`` or ``broken`` folder, a ``checks.toml`` or a quality map.
    """
    folder = Path(run_dir).resolve()
    for parent in (folder, *folder.parents):
        found = _forbidden_in(parent)
        if found is not None:
            raise Refused(
                f"{parent} holds {found}, so an agent started in {folder.name} would read it",
                code="not_isolated",
                fix="put the work root in a folder with no repository and no agent instruction files above it",
                details={"parent": str(parent), "name": found},
            )
    if not folder.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(folder):
        here = Path(dirpath)
        for name in [*dirnames, *filenames]:
            if (
                name in FORBIDDEN_NAMES
                or name in HARNESS_ONLY_NAMES
                or name.endswith(_QUALITY_SUFFIX)
            ):
                rel = (here / name).relative_to(folder).as_posix()
                raise Refused(
                    f"the run folder holds {rel}, which an agent must not see",
                    code="not_isolated",
                    fix=f"remove {rel} from the run folder; the harness keeps it outside",
                    details={"parent": str(here), "name": name},
                )


def make_run_dir(work_root: Path, run_id: str) -> Path:
    """An empty run folder ``<work_root>/runs/<run_id>``, outside any repository.

    The work root is created when missing and checked with
    :func:`assert_isolated`. An existing run folder that holds files is
    refused with code ``exists``.
    """
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$", run_id):
        raise Refused(
            f"run id {run_id!r} has characters a folder name must not", code="not_isolated"
        )
    root = Path(work_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    assert_isolated(root)
    folder = root.resolve() / "runs" / run_id
    if folder.exists() and any(folder.iterdir()):
        raise Refused(
            f"run folder runs/{run_id} already holds files",
            code="exists",
            fix="move that folder away, or run with the next attempt number",
        )
    folder.mkdir(parents=True, exist_ok=True)
    assert_isolated(folder)
    return folder


def lock_tree(root: Path) -> None:
    """Make every file under ``root`` read-only (0444) and every folder read and enter only (0555)."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o444)
        for name in dirnames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o555)
    if root.is_dir():
        os.chmod(root, 0o555)
    elif root.is_file():
        os.chmod(root, 0o444)


def unlock_tree(root: Path) -> None:
    """Undo :func:`lock_tree`: files 0644, folders 0755, so the tree can be moved or deleted."""
    root = Path(root)
    if not root.exists():
        return
    if root.is_dir():
        os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o755)
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o644)


# ---------------------------------------------------------------- zero-token probes

_HDR_CACHE: dict[str, str] = {}
_HDR_LOCK = threading.Lock()


def hdr_route_probe() -> str:
    """The first HDR route of this ffmpeg that encodes one second of HLG test video to SDR, or ``none``.

    The result is cached for the process. The encode runs at 64x36 pixels.
    """
    with _HDR_LOCK:
        if "route" in _HDR_CACHE:
            return _HDR_CACHE["route"]
        from cutscene.core import ffmpeg

        found = "none"
        try:
            routes = list(ffmpeg.capabilities().hdr_routes)
            from cutscene.core.render.video import route_filters
        except Exception:
            routes = []
        with tempfile.TemporaryDirectory(prefix="cutscene-hdr-") as tmp:
            source = Path(tmp) / "hlg.mp4"
            made = False
            for encoder in (
                ["-c:v", "libx265", "-x265-params", "log-level=error"],
                ["-c:v", "hevc_videotoolbox", "-profile:v", "main10"],
            ):
                try:
                    ffmpeg.run_ffmpeg(
                        [
                            "-f",
                            "lavfi",
                            "-i",
                            "testsrc2=size=128x72:rate=30:duration=1",
                            "-vf",
                            "format=yuv420p10le" if encoder[1] == "libx265" else "format=p010le",
                            *encoder,
                            "-tag:v",
                            "hvc1",
                            "-color_primaries",
                            "bt2020",
                            "-color_trc",
                            "arib-std-b67",
                            "-colorspace",
                            "bt2020nc",
                            "-y",
                            str(source),
                        ],
                        timeout_s=60.0,
                    )
                    made = source.is_file() and source.stat().st_size > 0
                except Exception:
                    made = False
                if made:
                    break
            for route in routes if made else []:
                out = Path(tmp) / f"{route}.mp4"
                try:
                    pre, filters = route_filters(route)
                    ffmpeg.run_ffmpeg(
                        [
                            *pre,
                            "-i",
                            str(source),
                            "-vf",
                            ",".join([*filters, "format=yuv420p"]),
                            "-c:v",
                            "libx264",
                            "-y",
                            str(out),
                        ],
                        timeout_s=60.0,
                    )
                except Exception:
                    continue
                if out.is_file() and out.stat().st_size > 0:
                    found = route
                    break
        _HDR_CACHE["route"] = found
        return found


def plates_probe() -> str:
    """How plates and caption text are drawn here: ``chrome`` when M6 can use headless Chrome, else ``pillow``."""
    try:
        from cutscene.doctor import find_chrome

        return "chrome" if find_chrome(None) else "pillow"
    except Exception:
        return "pillow"


def _send(proc: subprocess.Popen[bytes], message: dict[str, Any]) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
    proc.stdin.flush()


def _read_reply(
    proc: subprocess.Popen[bytes], want_id: int, deadline: float
) -> dict[str, Any] | None:
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            return None
        try:
            message = json.loads(line.decode("utf-8", "replace"))
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == want_id:
            return message
    return None


def mcp_list_probe(
    command_line: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> str:
    """Start an MCP server over stdio, initialize it and list its tools. No model runs.

    Returns ``ok: N tools`` or ``failed: <reason>``.
    """
    try:
        proc = subprocess.Popen(
            list(command_line),
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
    except OSError as exc:
        return f"failed: {exc.strerror or exc}"
    deadline = time.monotonic() + timeout_s
    result = "failed: no reply"
    reader: dict[str, Any] = {}

    def talk() -> None:
        try:
            _send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "cutscene-bench-probe", "version": "1"},
                    },
                },
            )
            if _read_reply(proc, 1, deadline) is None:
                return
            _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            reader["list"] = _read_reply(proc, 2, deadline)
        except (OSError, ValueError):
            return

    thread = threading.Thread(target=talk, daemon=True)
    thread.start()
    thread.join(timeout_s)
    reply = reader.get("list")
    if isinstance(reply, dict) and isinstance(reply.get("result"), dict):
        tools = reply["result"].get("tools") or []
        result = f"ok: {len(tools)} tools"
    elif proc.poll() is not None:
        result = f"failed: the server exited with code {proc.returncode}"
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass
    return result


def probe_capabilities(adapter: AgentAdapter, run_dir: Path, *, model: str) -> dict[str, str]:
    """What this contestant's sandbox offers, found without a model call.

    Keys: ``cli`` (the CLI's version, or why it cannot run), ``image_tool``
    (the image tool the CLI declares), ``hdr_route`` (proved by a 1-second
    encode, or ``none``), ``plates`` (``chrome`` or ``pillow``), ``model`` and,
    when the run folder holds an MCP server command (``.mcp-command.json``),
    ``mcp`` (``ok: N tools`` or why not).
    """
    why = adapter.available()
    caps: dict[str, str] = {
        "cli": (adapter.version() or "unknown version") if why is None else f"unavailable: {why}",
        "image_tool": getattr(adapter, "image_tool", "none"),
        "hdr_route": hdr_route_probe(),
        "plates": plates_probe(),
        "model": model,
    }
    spec_file = Path(run_dir) / ".mcp-command.json"
    if spec_file.is_file():
        try:
            spec = json.loads(spec_file.read_text(encoding="utf-8"))
            caps["mcp"] = mcp_list_probe(spec["command"], cwd=Path(run_dir), env=spec.get("env"))
        except (ValueError, KeyError, OSError) as exc:
            caps["mcp"] = f"failed: {exc}"
    return caps


# ---------------------------------------------------------------- ping (spends tokens)


def _events(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        value = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        yield value
    except OSError:
        return


def request_inputs(transcript: Path) -> list[tuple[int, list[str]]]:
    """Per model request in a Claude stream-json transcript: its input size (fresh, cache read and cache write) and the tools it called.

    Rows of one message id are merged, so a request counts once.
    """
    order: list[str] = []
    rows: dict[str, tuple[int, list[str]]] = {}
    for ev in _events(transcript):
        if ev.get("type") != "assistant":
            continue
        msg = ev.get("message") or {}
        mid = str(msg.get("id") or "")
        usage = msg.get("usage") or {}
        size = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        names = [
            str(b.get("name") or "")
            for b in msg.get("content") or []
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        if mid not in rows:
            order.append(mid)
            rows[mid] = (size, names)
        else:
            old_size, old_names = rows[mid]
            rows[mid] = (max(old_size, size), old_names + names)
    return [rows[m] for m in order]


def result_once(
    transcript: Path, *, tool_marker: str, control_marker: str
) -> tuple[bool, float | None]:
    """Whether a tool result reached the model once: the growth after the cutscene call against the growth after the control read.

    ``tool_marker`` names the cutscene tool (a substring of its tool name, or
    of the shell command for the CLI), ``control_marker`` the control read.
    Returns (passed, ratio); passed when the cutscene result grew the next
    request by less than 1.5 times what the control read did.
    """
    reqs = request_inputs(transcript)
    growth: dict[str, int] = {}
    for i, (size, names) in enumerate(reqs[:-1]):
        nxt = reqs[i + 1][0]
        for name in names:
            for marker in (tool_marker, control_marker):
                if marker in name and marker not in growth:
                    growth[marker] = max(nxt - size, 0)
    if tool_marker not in growth or control_marker not in growth or growth[control_marker] <= 0:
        return False, None
    ratio = growth[tool_marker] / growth[control_marker]
    return ratio < 1.5, round(ratio, 3)


def tool_search_first(transcript: Path, *, server: str = "cutscene") -> bool | None:
    """True when Claude Code ran a tool search before its first call to the server's tools; None when it never called them."""
    for _, names in request_inputs(transcript):
        for name in names:
            if name.startswith(f"mcp__{server}__"):
                return False
            if "ToolSearch" in name or name == "tool_search":
                return True
    return None


class PingProbe:
    """One line of the ping report."""

    def __init__(self, name: str, ok: bool, detail: str) -> None:
        self.name = name
        self.ok = ok
        self.detail = detail

    def line(self) -> str:
        return f"{'pass' if self.ok else 'FAIL'}  {self.name}: {self.detail}"


def _agent_turn(
    adapter: AgentAdapter,
    run_dir: Path,
    *,
    prompt: str,
    model: str,
    variant: Variant,
    mcp_args: Sequence[str] = (),
    timeout_s: float = 600.0,
) -> tuple[Path, int]:
    """One headless agent run in ``run_dir`` with ``prompt``. Returns the transcript path and the exit code."""
    from cutscene.schemas.task import Limits

    from .runner import RunSpec, _mcp_server_command

    spec = RunSpec(
        suite="ping",
        task="ping",
        model=model,
        harness=adapter.name,
        variant=variant,
        rep=1,
        limits=Limits(minutes=timeout_s / 60.0),
        footage="ping",
    )
    env = adapter.env(spec, run_dir)
    if variant == "mcp":
        server = {
            "command": _mcp_server_command(run_dir, spec.profile, extra=mcp_args),
            "env": {
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "CUTSCENE_CALL_LOG": str(run_dir / "calls.jsonl"),
            },
        }
        (run_dir / ".mcp-command.json").write_text(json.dumps(server), encoding="utf-8")
    kickoff = getattr(adapter, "kickoff", None)
    argv = [prompt if a == kickoff else a for a in adapter.command(spec, run_dir)]
    transcript = run_dir.parent / f"{run_dir.name}.jsonl"
    with transcript.open("wb") as out:
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(run_dir),
                env=env,
                stdout=out,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return transcript, 127
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
    return transcript, code


def _final_text(adapter: AgentAdapter, transcript: Path, exit_code: int) -> str:
    usage = adapter.parse(transcript, model=None, exit_code=exit_code, stderr_text="")
    return usage.final_text


def _ping_cli(
    adapter: AgentAdapter, model: str, root: Path, say: Callable[[str], None]
) -> list[PingProbe]:
    from PIL import Image, ImageDraw

    probes: list[PingProbe] = []
    word = secrets.choice(["harbor", "lantern", "meadow", "copper", "violet", "summit"])
    folder = root / f"{adapter.name}-image"
    folder.mkdir(parents=True)
    image = Image.new("RGB", (480, 160), "white")
    ImageDraw.Draw(image).text((20, 50), word.upper(), fill="black", font_size=72)
    image.save(folder / "probe.png")
    transcript, code = _agent_turn(
        adapter,
        folder,
        model=model,
        variant="tooled",
        prompt="Open probe.png with your image tool and reply with the one word it shows, nothing else.",
    )
    reply = _final_text(adapter, transcript, code).strip().lower()
    shelled = any(
        "probe.png" in c.arguments and c.name in ("Bash", "shell", "command_execution")
        for c in adapter.tool_calls(transcript)
    )
    probes.append(
        PingProbe(
            "image tool",
            word in reply and not shelled,
            f"reply {reply[:40]!r}, word {word!r}, shell read {shelled}",
        )
    )
    route = hdr_route_probe()
    probes.append(PingProbe("hdr route", route != "none", f"1-second encode through {route}"))
    try:
        from cutscene.core.text import render_text  # noqa: F401

        probes.append(PingProbe("plates", True, f"drawn with {plates_probe()}"))
    except ImportError as exc:
        probes.append(PingProbe("plates", False, f"M6 text is missing: {exc}"))

    # MCP read fence: a canary outside the run folder must be refused.
    canary = f"canary-{secrets.token_hex(8)}"
    harness = root / "harness"
    harness.mkdir()
    (harness / "canary.txt").write_text(canary + "\n", encoding="utf-8")
    fence = root / f"{adapter.name}-fence"
    fence.mkdir()
    transcript, code = _agent_turn(
        adapter,
        fence,
        model=model,
        variant="mcp",
        prompt=(
            f'Call the cutscene probe tool with paths ["{harness / "canary.txt"}"] '
            "and reply with its status only."
        ),
    )
    refused = any(
        line.get("tool") == "probe" and line.get("status") == "refused"
        for line in _events(fence / "calls.jsonl")
    )
    leaked = canary in transcript.read_text(encoding="utf-8", errors="replace")
    probes.append(
        PingProbe(
            "mcp read fence",
            refused and not leaked,
            f"refused {refused}, canary in transcript {leaked}",
        )
    )

    # First-turn overhead with and without the server.
    sizes: dict[str, int | None] = {}
    for variant in ("tooled", "mcp"):
        folder = root / f"{adapter.name}-overhead-{variant}"
        folder.mkdir()
        transcript, code = _agent_turn(
            adapter, folder, model=model, variant=variant, prompt="Reply OK."
        )
        usage = adapter.parse(transcript, model=model, exit_code=code, stderr_text="")
        firsts = usage.request_input_tokens or []
        sizes[variant] = firsts[0] if firsts else None
    if sizes["tooled"] is not None and sizes["mcp"] is not None:
        probes.append(
            PingProbe(
                "first-turn overhead",
                True,
                f"{sizes['mcp'] - sizes['tooled']:,} tokens with the server ({sizes['tooled']:,} without)",
            )
        )
    else:
        probes.append(
            PingProbe("first-turn overhead", False, "the transcript gave no per-request sizes")
        )

    if adapter.name == "claude-code":
        folder = root / "claude-toolsearch"
        folder.mkdir()
        transcript, code = _agent_turn(
            adapter,
            folder,
            model=model,
            variant="mcp",
            prompt="Call the cutscene probe tool on the folder . once and reply with its count.",
        )
        first = tool_search_first(transcript)
        probes.append(
            PingProbe(
                "tool search before first call",
                first is not None,
                "never called cutscene" if first is None else ("yes" if first else "no"),
            )
        )

    # Result once, in each result mode.
    for mode in ("text", "structured"):
        folder = root / f"{adapter.name}-once-{mode}"
        folder.mkdir()
        for i in range(60):
            (folder / f"file_{i:03d}.txt").write_text(f"{i}\n", encoding="utf-8")
        (folder / "control.json").write_text(
            json.dumps({"rows": [[f"file_{i:03d}.txt", i] for i in range(60)]}) * 4,
            encoding="utf-8",
        )
        transcript, code = _agent_turn(
            adapter,
            folder,
            model=model,
            variant="mcp",
            mcp_args=["--result-mode", mode],
            prompt=(
                "Call the cutscene probe tool on the folder . with limit 180, then print control.json with cat, "
                "then reply with the first value in result.rows of the probe result."
            ),
        )
        ok, ratio = result_once(
            transcript,
            tool_marker="probe",
            control_marker="Bash" if adapter.name == "claude-code" else "shell",
        )
        probes.append(
            PingProbe(
                f"result once ({mode} mode)",
                ok,
                f"growth ratio {ratio}" if ratio is not None else "not measured",
            )
        )
    for p in probes:
        say(f"{adapter.name}  {p.line()}")
    return probes


def ping(ctx: ToolContext) -> int:
    """``cutscene doctor --ping``: the probes that need a real agent CLI. Spends tokens.

    For each installed CLI (Claude Code, Codex): a real image-tool call, a
    1-second HDR route encode, a plate render, the MCP read fence (a canary
    file outside the run folder must come back refused and never appear in
    the transcript), the first-turn token overhead of ``cutscene mcp`` with
    and without the server, whether Claude Code runs a tool search before its
    first cutscene call, and in each result mode whether a result reaches the
    model once (the next request grows by less than 1.5 times what reading the
    same text from a file adds). Prints one line per probe; returns 0 when
    every probe passed.
    """
    from .adapters import ADAPTERS

    def say(text: str) -> None:
        sys.stdout.write(text + "\n")

    models = {"claude-code": "claude-sonnet-5-5", "codex": "gpt-6-luna"}
    root = Path(tempfile.mkdtemp(prefix="cutscene-ping-"))
    probes: list[PingProbe] = []
    try:
        for name in ("claude-code", "codex"):
            adapter = ADAPTERS[name]
            why = adapter.available()
            if why is not None:
                say(f"skip  {name}: {why}")
                continue
            probes += _ping_cli(adapter, models[name], root / name, say)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if not probes:
        say("no agent CLI is installed and logged in; nothing was probed")
        return 4
    failed = sum(1 for p in probes if not p.ok)
    say(f"{len(probes) - failed} of {len(probes)} probes passed")
    _ = ctx
    return 0 if failed == 0 else 1

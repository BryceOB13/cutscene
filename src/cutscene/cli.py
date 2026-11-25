"""The cutscene command line.

Every tool in the registry is a command. Its flags are generated from the
tool's input model, so the CLI, the MCP server and the benchmark cannot drift
apart::

    cutscene probe footage/a.mov footage/b.mov --loudness
    cutscene render edit.json --out-dir out --no-draft
    cutscene validate --json '{"edl": "edit.json", "spec": "talking_head"}'
    cutscene sheet --json @payload.json

A tool command prints the result envelope as JSON on stdout and a short
readable summary on stderr. Its exit code is 0 for ``ok`` (1 when the result
says ``"ok": false``, as a validation with errors does), 1 for ``error``, 3 for
``refused``, 4 for ``unavailable`` and 5 for ``contradiction``. 2 means the
command line itself was wrong.

The envelope on stdout is the compact form an MCP client receives: fields that
hold their default are left out of ``result``. ``--full-envelope`` prints all
six envelope keys.

Other commands: ``doctor`` (what this machine can do), ``schema`` (print or
write the JSON Schemas), ``scan`` (privacy check of the tracked files), and the
command groups other modules register: ``mcp``, ``demo``, ``bench``, ``pack``,
``prices`` and ``photo``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import types
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic.fields import FieldInfo

from cutscene import __version__, safefs
from cutscene.config import Config, data_dir, default_config, load_config
from cutscene.errors import CutsceneError, InvalidInput
from cutscene.tools.registry import (
    EXIT_CODES,
    Envelope,
    ToolContext,
    ToolSpec,
    call_tool,
    envelope_for_exception,
    get_command,
    get_tool,
    list_commands,
    load_commands,
)
from cutscene.tools.table import COMMAND_MODULES, TOOL_TABLE, slot

__all__ = ["build_tool_parser", "main", "payload_from_args"]

USAGE_ERROR = 2
SUMMARY_LINES = 20
"""The most issues, problems or warnings a stderr summary lists; it counts the rest."""

_GROUP_HELP: dict[str, str] = {
    "mcp": "Serve the tools to an MCP client over stdio.",
    "demo": "Run the whole loop on the sample set, with no API keys.",
    "bench": "The benchmark: prep, handoff, run, status, review, report, grid, regrade, verify, leaderboard, export.",
    "pack": "Context packs: brief, import.",
    "prices": "Price snapshots: show, update.",
    "photo": "Photo carousels in post/1: validate, render, check.",
    "guide": "Print the agent guide of the configured profile.",
    "refs": "Reference videos: add, list, show, forget, analyze (person-only).",
}

_PROFILE: list[str] = []
"""The global ``--profile`` value of this run, when one was given (at most one entry)."""


# ---------------------------------------------------------------- flags from a model


def _strip_optional(annotation: Any) -> Any:
    """Remove Annotated wrappers and a None member from an annotation."""
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        members = [a for a in get_args(annotation) if a is not type(None)]
        if len(members) == 1:
            return _strip_optional(members[0])
        return Union[tuple(_strip_optional(m) for m in members)]  # noqa: UP007 - built at run time
    return annotation


def _flag_kind(annotation: Any) -> tuple[str, Any]:
    """How a field is read from the command line: bool, scalar, choice, list, tuple, dict or json."""
    core = _strip_optional(annotation)
    if core is bool:
        return "bool", None
    if core in (int, float, str):
        return "scalar", core
    origin = get_origin(core)
    if origin is Literal:
        choices = get_args(core)
        if all(isinstance(c, str) for c in choices):
            return "choice", list(choices)
    if origin is list:
        (item,) = get_args(core) or (Any,)
        item = _strip_optional(item)
        if item in (int, float, str):
            return "list", item
    if origin is tuple:
        items = [_strip_optional(a) for a in get_args(core)]
        if items and Ellipsis not in items and all(i in (int, float) for i in items):
            return "tuple", (float if float in items else int, len(items))
    if origin is dict:
        return "dict", None
    return "json", None


class _AtFile(str):
    """An ``@FILE`` flag value, read once the configuration is known (through its read roots)."""


AT_FILE_LIMIT = 32 * 1024 * 1024
"""The largest ``@FILE`` the command line reads, in bytes. A tool's JSON input is far smaller."""


def _read_at_file(path: str, config: Config | None) -> str:
    """The text of an ``@FILE`` argument, read through the configuration's read roots.

    The file is opened with no link followed at any step, so a file or folder
    link that leads out of the roots is refused. Raises the typed error
    (``path_outside_roots``, ``not_found``, ``invalid_input``) so the command
    prints it as an envelope; the file's contents never appear in a message.
    """
    active = config if config is not None else load_config()
    shown = safefs.short_path(path)
    data = active.read_bytes(path, limit=AT_FILE_LIMIT + 1)
    if len(data) > AT_FILE_LIMIT:
        raise InvalidInput(
            f"@{shown} is larger than {AT_FILE_LIMIT // (1024 * 1024)} MB",
            fix="pass a JSON file of a tool's input, a few kilobytes, or the values as flags",
            details={"path": shown},
        )
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InvalidInput(
            f"@{shown} is not UTF-8 text",
            fix="save the file as UTF-8 JSON",
            details={"path": shown},
        ) from None


def _load_at(value: Any, config: Config | None) -> Any:
    """Replace an ``@FILE`` marker with the JSON it names; any other value is returned as is."""
    if not isinstance(value, _AtFile):
        return value
    text = _read_at_file(str(value), config)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"{value} is not valid JSON: {exc}") from None


def _json_or_text(text: str) -> Any:
    """A flag value for a structured field: ``@file`` names a JSON file (read later, inside the read roots), JSON text is parsed, anything else is a string."""
    if text.startswith("@"):
        return _AtFile(text[1:])
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"not valid JSON: {exc}") from None
    return text


def _dict_from_items(items: Sequence[str], config: Config | None = None) -> dict[str, Any]:
    """``KEY=VALUE`` pairs and JSON objects (inline or ``@FILE``) merged into one dict. Values are parsed as JSON when they can be."""
    out: dict[str, Any] = {}
    for item in items:
        value = _load_at(_json_or_text(item), config)
        if isinstance(value, dict):
            out.update(value)
            continue
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise argparse.ArgumentTypeError(f"{item!r} is not KEY=VALUE or a JSON object")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def _field_key(name: str, info: FieldInfo) -> str:
    return info.alias or name


def _help_for(info: FieldInfo, kind: str) -> str:
    text = (info.description or "").strip()
    if info.is_required():
        text += " Required."
    elif (
        kind != "bool"
        and info.default not in (None, [], {}, "")
        and not callable(info.default_factory)
    ):
        text += f" Default: {info.default}."
    return text.replace("%", "%%")


# Flags that set one key of a dict field, for options people type often.
# Tool name -> (flag, field, key, value, help).
_SHORTHANDS: dict[str, tuple[tuple[str, str, str, Any, str], ...]] = {
    "export": (
        (
            "--experimental-capcut",
            "options",
            "experimental",
            True,
            "Allow CapCut draft mode (same as --options experimental=true).",
        ),
    ),
}


def build_tool_parser(spec: ToolSpec) -> argparse.ArgumentParser:
    """An argument parser for one tool, with one flag per field of its input model."""
    parser = argparse.ArgumentParser(
        prog=f"cutscene {spec.cli_name}",
        description=spec.summary,
        epilog="The result envelope is printed as JSON on stdout. A summary goes to stderr.",
    )
    parser.add_argument(
        "--json",
        dest="_json",
        metavar="JSON",
        help="The whole input as a JSON object, @FILE to read one from a file, or - to read stdin. Flags override its keys.",
    )
    parser.add_argument(
        "--compact", dest="_compact", action="store_true", help="Print the envelope on one line."
    )
    parser.add_argument(
        "--full-envelope",
        dest="_full",
        action="store_true",
        help="Print all six envelope keys, empty ones included.",
    )
    parser.add_argument(
        "--config",
        dest="_config",
        metavar="PATH",
        help="Config file to use in place of ./cutscene.toml.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        dest="_quiet",
        action="store_true",
        help="Do not print the summary on stderr.",
    )
    for name, info in spec.input.model_fields.items():
        key = _field_key(name, info)
        flag = "--" + key.replace("_", "-")
        kind, detail = _flag_kind(info.annotation)
        help_text = _help_for(info, kind)
        dest = f"f_{name}"
        if kind == "bool":
            parser.add_argument(
                flag, dest=dest, action=argparse.BooleanOptionalAction, default=None, help=help_text
            )
        elif kind == "scalar":
            parser.add_argument(
                flag, dest=dest, type=detail, default=None, metavar=key.upper(), help=help_text
            )
        elif kind == "choice":
            parser.add_argument(flag, dest=dest, choices=detail, default=None, help=help_text)
        elif kind == "list":
            parser.add_argument(
                flag,
                dest=dest,
                type=detail,
                nargs="+",
                action="extend",
                default=None,
                metavar=key.upper(),
                help=help_text,
            )
        elif kind == "tuple":
            item_type, count = detail
            parser.add_argument(
                flag,
                dest=dest,
                type=item_type,
                nargs=count,
                default=None,
                metavar="N",
                help=help_text,
            )
        elif kind == "dict":
            parser.add_argument(
                flag,
                dest=dest,
                nargs="+",
                action="extend",
                default=None,
                metavar="KEY=VALUE",
                help=help_text + " KEY=VALUE pairs or a JSON object.",
            )
        else:
            parser.add_argument(
                flag,
                dest=dest,
                type=_json_or_text,
                default=None,
                metavar=key.upper(),
                help=help_text + " A plain value, JSON, or @FILE.",
            )
    for flag, field, key, _value, help_text in _SHORTHANDS.get(spec.name, ()):
        parser.add_argument(
            flag, dest=f"s_{field}_{key}", action="store_true", default=False, help=help_text
        )
    if spec.positional:
        names = " ".join(n.upper() for n in spec.positional)
        parser.add_argument(
            "_positional",
            nargs="*",
            metavar=names,
            help=f"Same as {', '.join('--' + n.replace('_', '-') for n in spec.positional)}.",
        )
    return parser


def _read_json_option(value: str, config: Config | None = None) -> dict[str, Any]:
    if value == "-":
        text = sys.stdin.read()
    elif value.startswith("@"):
        text = _read_at_file(value[1:], config)
    else:
        text = value
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--json must be a JSON object")
    return data


def payload_from_args(
    spec: ToolSpec,
    parser: argparse.ArgumentParser,
    ns: argparse.Namespace,
    config: Config | None = None,
) -> dict[str, Any]:
    """Build a tool's payload from parsed arguments: ``--json`` first, then positionals, then flags.

    An ``@FILE`` value is read through ``config`` (loaded when not given), so
    the file must be inside its read roots. A file that cannot be read that
    way raises its typed :class:`cutscene.errors.CutsceneError`
    (``path_outside_roots`` for a path or link that leads out of the roots);
    text that is not JSON is a command-line error.
    """
    payload: dict[str, Any] = {}
    if ns._json is not None:
        try:
            payload = _read_json_option(ns._json, config)
        except (OSError, ValueError) as exc:
            parser.error(f"--json: {exc}")
    fields = spec.input.model_fields
    extra = list(getattr(ns, "_positional", None) or [])
    for name in spec.positional:
        if not extra:
            break
        kind, detail = _flag_kind(fields[name].annotation)
        key = _field_key(name, fields[name])
        if kind == "list":
            try:
                payload[key] = [detail(v) for v in extra]
            except ValueError as exc:
                parser.error(f"{name}: {exc}")
            extra = []
        elif kind == "scalar":
            try:
                payload[key] = detail(extra.pop(0))
            except ValueError as exc:
                parser.error(f"{name}: {exc}")
        else:
            try:
                payload[key] = _load_at(_json_or_text(extra.pop(0)), config)
            except argparse.ArgumentTypeError as exc:
                parser.error(f"{name}: {exc}")
    if extra:
        parser.error("unexpected argument(s): " + " ".join(extra))
    for name, info in fields.items():
        value = getattr(ns, f"f_{name}", None)
        if value is None:
            continue
        kind, _ = _flag_kind(info.annotation)
        if kind == "dict":
            try:
                value = _dict_from_items(value, config)
            except argparse.ArgumentTypeError as exc:
                parser.error(f"--{name.replace('_', '-')}: {exc}")
        elif kind == "tuple":
            value = list(value)
        elif kind == "json":
            try:
                value = _load_at(value, config)
            except argparse.ArgumentTypeError as exc:
                parser.error(f"--{name.replace('_', '-')}: {exc}")
        payload[_field_key(name, info)] = value
    for _flag, field, key, value, _help in _SHORTHANDS.get(spec.name, ()):
        if getattr(ns, f"s_{field}_{key}", False):
            target = payload.get(field)
            merged = dict(target) if isinstance(target, dict) else {}
            merged[key] = value
            payload[field] = merged
    return payload


# ---------------------------------------------------------------- summaries


def _short(value: Any, limit: int = 100) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def summarize(name: str, envelope: Envelope) -> str:
    """A few readable lines about an envelope, for stderr."""
    seconds = envelope.elapsed_ms / 1000.0
    took = f"{envelope.elapsed_ms} ms" if seconds < 1 else f"{seconds:.1f} s"
    lines = [f"cutscene {name}: {envelope.status} ({took})"]
    if envelope.error is not None:
        lines.append(f"  {envelope.error.code}: {envelope.error.message}")
        if envelope.error.fix:
            lines.append(f"  fix: {envelope.error.fix}")
        for issue in (envelope.error.details.get("issues") or [])[:SUMMARY_LINES]:
            if isinstance(issue, dict):
                lines.append(
                    f"  {issue.get('path') or '/'} {issue.get('rule')}: {issue.get('message')} Fix: {issue.get('fix')}"
                )
    result = envelope.result or {}
    for key, value in result.items():
        if key == "issues" and isinstance(value, list):
            for issue in value[:SUMMARY_LINES]:
                if not isinstance(issue, dict):
                    continue
                label = issue.get("severity", "error")
                lines.append(
                    f"  {label} {issue.get('path') or '/'} {issue.get('rule')}: {issue.get('message')} Fix: {issue.get('fix')}"
                )
            if len(value) > SUMMARY_LINES:
                lines.append(f"  and {len(value) - SUMMARY_LINES} more; see the JSON on stdout")
        elif key == "problems" and isinstance(value, list):
            for check in value[:SUMMARY_LINES]:
                if isinstance(check, dict):
                    where = f" [{check['rendition']}]" if check.get("rendition") else ""
                    what = "skipped" if check.get("skipped") else "failed"
                    lines.append(
                        f"  {what} {check.get('name')}{where}: {_short(check.get('detail'), 200)}"
                    )
            if len(value) > SUMMARY_LINES:
                lines.append(f"  and {len(value) - SUMMARY_LINES} more; see the JSON on stdout")
        elif key in ("flags", "approximated", "dropped", "notes") and isinstance(value, list):
            for item in value[:SUMMARY_LINES]:
                lines.append(f"  {key}: {_short(item, 200)}")
        elif isinstance(value, bool):
            lines.append(f"  {key}: {'yes' if value else 'no'}")
        elif isinstance(value, (str, int, float)) and key not in ("text", "brief", "summary"):
            lines.append(f"  {key}: {_short(value)}")
        elif isinstance(value, list):
            lines.append(f"  {key}: {len(value)} item(s)")
    if envelope.verified:
        lines.append("  verified: " + _short(envelope.verified, 160))
    if envelope.receipt:
        lines.append(f"  receipt: {envelope.receipt}")
    for warning in envelope.warnings[:SUMMARY_LINES]:
        lines.append(f"  warning: {_short(warning, 200)}")
    return "\n".join(lines)


def _print_envelope(envelope: Envelope, *, compact: bool, full: bool = False) -> None:
    data = envelope.to_json_dict() if full else envelope.to_compact_dict()
    text = json.dumps(
        data,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        ensure_ascii=False,
    )
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _print_plan(envelope: Envelope, ctx: ToolContext) -> None:
    """Print the cut plan's table on stderr after ``render --plan``."""
    path = (envelope.result or {}).get("plan")
    if not isinstance(path, str):
        return
    try:
        document = json.loads(ctx.config.read_text(path))
    except (OSError, ValueError, CutsceneError):
        return
    text = document.get("text") if isinstance(document, dict) else None
    if isinstance(text, str) and text.strip():
        sys.stderr.write(text.rstrip("\n") + "\n")


# ---------------------------------------------------------------- commands


def _logger(verbose: bool) -> logging.Logger:
    logger = logging.getLogger("cutscene")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    return logger


def _with_profile(config: Config) -> Config:
    """``config`` with the global ``--profile`` applied, when one was given."""
    if not _PROFILE:
        return config
    from cutscene.profiles import canonical

    return config.model_copy(update={"profile": canonical(_PROFILE[0])})


def _context(config_path: str | None, verbose: bool) -> ToolContext:
    return ToolContext.create(
        _with_profile(load_config(config_path)), logger=_logger(verbose), surface="cli"
    )


def _piped() -> bool:
    """True when stdout is not a terminal (an agent or a pipe reads it)."""
    try:
        return not sys.stdout.isatty()
    except (AttributeError, ValueError):
        return True


def _run_tool(
    spec: ToolSpec, argv: list[str], *, config_path: str | None, quiet: bool, verbose: bool
) -> int:
    parser = build_tool_parser(spec)
    ns = parser.parse_args(argv)
    quiet = quiet or bool(ns._quiet)
    ctx: ToolContext | None = None
    payload: dict[str, Any] = {}
    try:
        ctx = _context(ns._config or config_path, verbose)
    except CutsceneError as exc:
        envelope = envelope_for_exception(exc)
    else:
        try:
            payload = payload_from_args(spec, parser, ns, ctx.config)
        except CutsceneError as exc:
            # An @FILE outside the read roots answers like any refused path:
            # an envelope on stdout and exit 3, never the file's contents.
            envelope = envelope_for_exception(exc)
        else:
            envelope = call_tool(spec.name, payload, ctx)
    # An agent reading a pipe gets a passing ok result once, as one compact
    # line, and nothing on stderr (TOKEN_EFFICIENCY.md rule 16). A failure
    # keeps its one-line summary on stderr.
    passed = envelope.status == "ok" and (envelope.result or {}).get("ok") is not False
    piped_ok = _piped() and passed
    _print_envelope(envelope, compact=bool(ns._compact) or piped_ok, full=bool(ns._full))
    if not quiet and not piped_ok:
        sys.stderr.write(summarize(spec.cli_name, envelope) + "\n")
        if ctx is not None and spec.name == "render" and payload.get("plan"):
            _print_plan(envelope, ctx)
    return envelope.exit_code()


def _run_doctor(argv: list[str], *, config_path: str | None, verbose: bool) -> int:
    from cutscene import doctor

    parser = argparse.ArgumentParser(
        prog="cutscene doctor", description="Report what this machine can and cannot do."
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Also report whether everything a run needs is already on this machine, so nothing would be downloaded.",
    )
    parser.add_argument(
        "--fetch-models",
        action="store_true",
        help="Download the speech recognition weights for the default engine. This is the only command that downloads them.",
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="Run the benchmark's capability probes inside each agent CLI's sandbox. Costs a few tokens per CLI.",
    )
    parser.add_argument(
        "--config", metavar="PATH", help="Config file to use in place of ./cutscene.toml."
    )
    ns = parser.parse_args(argv)
    try:
        ctx = _context(ns.config or config_path, verbose)
        if ns.fetch_models:
            return doctor.fetch_models(ctx)
        if ns.ping:
            return doctor.ping(ctx)
    except CutsceneError as exc:
        sys.stderr.write(
            f"cutscene doctor: {exc.message}\n" + (f"fix: {exc.fix}\n" if exc.fix else "")
        )
        return EXIT_CODES[exc.status]
    report = doctor.run_doctor(ctx.config, offline=ns.offline)
    if ns.json:
        sys.stdout.write(report.to_json(exclude_none=False))
    else:
        sys.stdout.write(doctor.format_report(report))
    return 0 if report.ok else 1


def _run_scan(argv: list[str], *, config_path: str | None) -> int:
    from cutscene import scan

    parser = argparse.ArgumentParser(
        prog="cutscene scan",
        description="Fail when a tracked file holds a private path, an email address, a name from the local deny list, or is too large.",
    )
    parser.add_argument(
        "root", nargs="?", default=".", help="The repository folder. Default: this one."
    )
    parser.add_argument("--json", action="store_true", help="Print the findings as JSON.")
    ns = parser.parse_args(argv)
    root = load_config(config_path).resolve_read(ns.root, kind="dir")
    report = scan.scan_tree(root)
    if ns.json:
        sys.stdout.write(report.to_json(exclude_none=False))
    else:
        sys.stdout.write(scan.format_report(report))
    return 0 if report.ok else 1


def _run_schema(argv: list[str], *, config_path: str | None) -> int:
    from cutscene.schemas import catalog

    parser = argparse.ArgumentParser(
        prog="cutscene schema",
        description="Print a JSON Schema, or write or check the schema files. Names: "
        + ", ".join(catalog.names())
        + ".",
    )
    parser.add_argument("name", nargs="?", help="The schema to print. Omitted: list the names.")
    parser.add_argument(
        "--write",
        metavar="DIR",
        help="Write every schema file into DIR, a folder inside the output root "
        "(make schema regenerates the checkout's own schema folder).",
    )
    parser.add_argument(
        "--check",
        nargs="?",
        const="",
        metavar="DIR",
        help="Exit 1 when a schema file in DIR differs from what the models generate.",
    )
    ns = parser.parse_args(argv)
    if ns.write is not None:
        config = load_config(config_path)
        target = config.make_dirs(ns.write)
        for file, text in catalog.documents().items():
            written = config.write_text(target / file, text)
            sys.stdout.write(f"wrote {config.display_path(written)}\n")
        return 0
    if ns.check is not None:
        # The checkout's own schema folder is cutscene's data, read with data_dir;
        # any other folder must be inside the read roots.
        if ns.check:
            checked = load_config(config_path)
            folder = checked.resolve_read(ns.check, kind="dir")
            problems = catalog.check_all(folder, checked.read_text)
        else:
            folder = data_dir("schema")
            problems = catalog.check_all(folder)
        for line in problems:
            sys.stderr.write(line + "\n")
        if not problems:
            sys.stdout.write(f"{len(catalog.names())} schema files in {folder} match the models\n")
        return 1 if problems else 0
    if ns.name is None:
        for entry in catalog.SCHEMAS:
            sys.stdout.write(f"{entry.name:8} {entry.schema_id:30} {entry.description}\n")
        sys.stdout.write(
            f"{'tools':8} {'cutscene://schema/tools':30} Every tool with its input schema.\n"
        )
        return 0
    try:
        document = catalog.build(ns.name)
    except KeyError:
        parser.error(f"unknown schema {ns.name!r}; choose from {', '.join(catalog.names())}")
    sys.stdout.write(catalog.dumps(document))
    return 0


def _run_group(group: str, argv: list[str], *, config_path: str | None, verbose: bool) -> int:
    failed = load_commands(group)
    sub = get_command(f"{group} {argv[0]}") if argv else None
    single = get_command(group)
    spec = sub or single
    rest = argv[1:] if sub is not None else argv
    if spec is None or (sub is None and single is None):
        known = list_commands(group)
        wants_help = not argv or argv[0] in ("-h", "--help")
        if known:
            out = sys.stdout if wants_help else sys.stderr
            if not wants_help:
                out.write(f"cutscene {group}: unknown command {argv[0]!r}\n")
            out.write(f"usage: cutscene {group} <command> [options]\n\ncommands:\n")
            for c in known:
                out.write(f"  {c.name.split(' ', 1)[-1]:12} {c.summary}\n")
            for module, reason in failed.items():
                out.write(f"  (not loaded: {module}: {reason})\n")
            return 0 if wants_help else USAGE_ERROR
        sys.stderr.write(f"cutscene {group} is not available in this build.\n")
        for module, reason in failed.items():
            sys.stderr.write(f"  {module}: {reason}\n")
        return EXIT_CODES["unavailable"]
    try:
        if group == "mcp" and "--no-user-config" in rest:
            # The server builds its configuration from its flags alone, so a
            # broken ./cutscene.toml in the client's folder must not stop it.
            ctx = ToolContext.create(
                _with_profile(default_config()), logger=_logger(verbose), surface="cli"
            )
        else:
            ctx = _context(config_path, verbose)
        return int(spec.fn(list(rest), ctx))
    except CutsceneError as exc:
        sys.stderr.write(
            f"cutscene {spec.name}: {exc.message}\n" + (f"fix: {exc.fix}\n" if exc.fix else "")
        )
        return EXIT_CODES[exc.status]


def _run_builtin(
    name: str,
    run: Callable[..., int],
    argv: list[str],
    config_path: str | None,
) -> int:
    """Run ``schema`` or ``scan``; a refused path or a bad config prints its message and fix."""
    try:
        return run(argv, config_path=config_path)
    except CutsceneError as exc:
        sys.stderr.write(
            f"cutscene {name}: {exc.message}\n" + (f"fix: {exc.fix}\n" if exc.fix else "")
        )
        return EXIT_CODES[exc.status]


def _help() -> str:
    lines = [
        f"cutscene {__version__}: let a coding agent edit real video and photos without generating pixels.",
        "",
        "usage: cutscene [--config PATH] [--profile NAME] [-q] [-v] <command> [options]",
        "",
        "tools (each prints a JSON result envelope; add --help for its flags):",
    ]
    for row in TOOL_TABLE:
        lines.append(f"  {row.cli:12} {row.summary}")
    lines += ["", "other commands:"]
    lines.append(f"  {'doctor':12} Report what this machine can and cannot do.")
    lines.append(f"  {'schema':12} Print a JSON Schema, or write or check the schema files.")
    lines.append(
        f"  {'scan':12} Check the tracked files for private paths, emails and large files."
    )
    for group in COMMAND_MODULES:
        lines.append(f"  {group:12} {_GROUP_HELP.get(group, '')}")
    lines += [
        "",
        "options:",
        "  --config PATH  Config file to use in place of ./cutscene.toml (or set CUTSCENE_CONFIG).",
        "  --profile NAME lean, quality (default) or max; chosen once for the run (or set CUTSCENE_PROFILE).",
        "  -q, --quiet    Do not print summaries on stderr.",
        "  -v, --verbose  Log more to stderr.",
        "  -V, --version  Print the version.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cutscene command line and return a process exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    config_path: str | None = None
    quiet = verbose = False
    _PROFILE.clear()
    while args and args[0].startswith("-"):
        opt = args.pop(0)
        if opt in ("-h", "--help"):
            sys.stdout.write(_help())
            return 0
        if opt in ("-V", "--version"):
            sys.stdout.write(f"cutscene {__version__}\n")
            return 0
        if opt in ("-q", "--quiet"):
            quiet = True
        elif opt in ("-v", "--verbose"):
            verbose = True
        elif opt == "--config" and args:
            config_path = args.pop(0)
        elif opt.startswith("--config="):
            config_path = opt.split("=", 1)[1]
        elif opt == "--profile" and args:
            _PROFILE[:] = [args.pop(0)]
        elif opt.startswith("--profile="):
            _PROFILE[:] = [opt.split("=", 1)[1]]
        else:
            sys.stderr.write(f"cutscene: unknown option {opt}\n\n{_help()}")
            return USAGE_ERROR
    if not args:
        sys.stdout.write(_help())
        return 0
    name, rest = args[0], args[1:]
    if _PROFILE:
        from cutscene.profiles import canonical

        try:
            canonical(_PROFILE[0])
        except CutsceneError as exc:
            sys.stderr.write(
                f"cutscene: {exc.message}\n" + (f"fix: {exc.fix}\n" if exc.fix else "")
            )
            return USAGE_ERROR
    try:
        if name == "doctor":
            return _run_doctor(rest, config_path=config_path, verbose=verbose)
        if name == "schema":
            return _run_builtin("schema", _run_schema, rest, config_path)
        if name == "scan":
            return _run_builtin("scan", _run_scan, rest, config_path)
        if name in COMMAND_MODULES:
            return _run_group(name, rest, config_path=config_path, verbose=verbose)
        try:
            spec = get_tool(name)
        except CutsceneError as exc:
            if slot(name) is None:
                sys.stderr.write(f"cutscene: unknown command {name!r}\n\n{_help()}")
                return USAGE_ERROR
            envelope = envelope_for_exception(exc)
            _print_envelope(envelope, compact=False)
            if not quiet:
                sys.stderr.write(summarize(name, envelope) + "\n")
            return envelope.exit_code()
        return _run_tool(spec, rest, config_path=config_path, quiet=quiet, verbose=verbose)
    except KeyboardInterrupt:
        sys.stderr.write("cutscene: interrupted\n")
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

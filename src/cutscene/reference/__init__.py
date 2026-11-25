"""Reference edits: measure how a saved video is edited, and score an edit against it. Owned by module R1.

A person points cutscene at a saved video whose editing they like: their own
export, or a video saved with a platform's own download button. The analyzer
measures its cuts, transitions, punch-ins, captions, graphics, framing, color,
loudness, music, opening and ending into ``style.json`` and spends no model
tokens. An agent edits the person's own footage toward those targets and
``style_match`` reports how close the render came. No frame, sound or word of
a reference goes into an output.

Tools: ``reference_analyze`` and ``style_match``. Commands: ``refs add``,
``refs list``, ``refs show``, ``refs rm``, ``refs merge``. ``--own``,
``--show-agent`` and ``--fetch`` are flags of ``refs add`` only, never tool
inputs, and work only when stdin is a terminal.

Error codes: ``use_file``, ``not_one_video``, ``unsupported_host``,
``protected``, ``rate_limited``, ``needs_person``, ``pack_read_only``,
``not_a_video``, ``nothing_measured``, ``fetch_missing``, ``fetch_failed``,
``media_not_deleted``, ``reference_extra_missing``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from cutscene.config import Config
from cutscene.errors import CutsceneError, InvalidInput, NotFound, Refused
from cutscene.reference.match import match_with
from cutscene.reference.measure import analyze, analyze_with, measure_style, reference_dir
from cutscene.reference.models import Analysis, Match
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.pack import StyleTargets
from cutscene.schemas.tools import (
    ReferenceAnalyzeInput,
    ReferenceAnalyzeOutput,
    StyleMatchInput,
    StyleMatchOutput,
    TargetMiss,
)
from cutscene.tokens import json_tokens
from cutscene.tools.registry import (
    Envelope,
    ToolContext,
    ToolResult,
    command,
    envelope_for_exception,
    tool,
)

__all__ = [
    "RESULT_BUDGET",
    "analysis_output",
    "analyze",
    "load_style",
    "match_output",
    "measure_style",
    "reference_analyze_tool",
    "style_match_tool",
]

RESULT_BUDGET = 400
"""Most tokens either tool's whole envelope may take (docs/internals/contracts.md section 2)."""

_REF_ID = re.compile(r"^[0-9a-f]{16}$")
_ENVELOPE_OVERHEAD = 24


def _fields(model: type[BaseModel], data: dict[str, Any]) -> dict[str, Any]:
    """The keys of ``data`` the output model has, so new optional fields appear once the model gains them."""
    return {k: v for k, v in data.items() if k in model.model_fields}


def _size(result: BaseModel, warnings: list[str], verified: dict[str, Any] | None = None) -> int:
    body = result.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_defaults=True)
    env: dict[str, Any] = {"status": "ok", "result": body, "elapsed_ms": 99999}
    if warnings:
        env["warnings"] = warnings
    if verified:
        env["verified"] = verified
    return json_tokens(env) + 4


def analysis_output(
    a: Analysis, *, verified: dict[str, Any] | None = None
) -> ReferenceAnalyzeOutput:
    """The compact result of ``reference_analyze``: the summary is cut by whole lines to fit 400 tokens."""
    lines = a.summary.splitlines()[:10]
    base: dict[str, Any] = {
        "style": a.out_style or a.path,
        "source": a.source,
        "duration_s": round(a.duration_s, 3),
        "shots": a.shots,
        "targets": len(a.style.targets),
        "ref": a.ref,
        "pack": a.pack,
        "cached": a.cached,
    }

    def build(keep: int, unmeasured: list[str]) -> ReferenceAnalyzeOutput:
        summary = "\n".join(lines[:keep])
        if keep < len(lines):
            summary += f"\nCut: {len(lines) - keep} more lines in style.json."
        data = {**base, "summary": summary, "unmeasured": unmeasured}
        return ReferenceAnalyzeOutput(**_fields(ReferenceAnalyzeOutput, data))

    def fits(out: ReferenceAnalyzeOutput) -> bool:
        return _size(out, a.warnings, verified) + _ENVELOPE_OVERHEAD <= RESULT_BUDGET

    out = build(len(lines), a.unmeasured)
    for keep in range(len(lines), 0, -1):
        out = build(keep, a.unmeasured)
        if fits(out):
            return out
    for count in range(len(a.unmeasured) - 1, -1, -1):
        rest = len(a.unmeasured) - count
        out = build(1, [*a.unmeasured[:count], f"{rest} more reasons in profile.json"])
        if fits(out):
            return out
    return out


def match_output(m: Match) -> tuple[StyleMatchOutput, list[str]]:
    """The compact result of ``style_match``; misses are dropped from the end until it fits 400 tokens."""
    warnings = list(m.warnings)
    misses = [
        TargetMiss(
            name=x.name,
            target=x.target,
            measured=float(x.measured or 0.0),
            tolerance=x.tolerance,
            unit=x.unit,
        )
        for x in m.misses
    ]
    extra = m.more_misses
    while True:
        notes = list(warnings)
        if extra:
            notes.append(f"{extra} more misses in detail")
        data = {
            "score": round(m.score, 4),
            "measured": m.measured,
            "total": m.total,
            "misses": misses,
            "detail": m.path,
            "closeness": m.closeness,
            "worst_group": m.worst_group,
            "unmeasured": m.unmeasured,
        }
        out = StyleMatchOutput(**_fields(StyleMatchOutput, data))
        if _size(out, notes) + _ENVELOPE_OVERHEAD <= RESULT_BUDGET or not misses:
            return out, notes
        misses = misses[:-1]
        extra += 1


def _progress(ctx: ToolContext) -> Any:
    def report(done: float, message: str) -> None:
        # Six places: a heartbeat late in a long stage moves by less than 0.001,
        # and the MCP server drops a report that does not move forward.
        ctx.report(round(float(done), 6), 1.0, message)

    return report


@tool(name="reference_analyze")
def reference_analyze_tool(
    args: ReferenceAnalyzeInput, ctx: ToolContext
) -> ToolResult[ReferenceAnalyzeOutput]:
    """Measure a reference video file into style.json; a URL is refused with use_file."""
    pack = getattr(args, "pack", None)
    out_dir = Path(args.out_dir) if args.out_dir else None
    a = analyze_with(
        args.video,
        config=ctx.config,
        out_dir=out_dir,
        pack=pack,
        progress=_progress(ctx),
        cancelled=ctx.cancelled,
    )
    verified: dict[str, Any] | None = None
    if out_dir is not None or a.pack is not None:
        verified = {"readback": "ok", "targets": len(a.style.targets)}
    out = analysis_output(a, verified=verified)
    return ToolResult(result=out, warnings=a.warnings, verified=verified)


def _session_pack_style(name: str, config: Config) -> StyleTargets | None:
    if config.output_root is None:
        return None
    path = Path(config.output_root) / "packs" / name / "style.json"
    if not path.is_file():
        return None
    return _parse_style(path, config)


def _parse_style(path: Path, config: Config) -> StyleTargets:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise InvalidInput(
            f"{config.display_path(path)} is not JSON: {exc}",
            fix="pass a style.json written by cutscene",
        ) from None
    try:
        return StyleTargets.model_validate(data)
    except ValidationError as exc:
        issues = issues_from_error(StyleTargets, data, exc)
        first = issues[0] if issues else None
        raise InvalidInput(
            f"{config.display_path(path)} does not match style/1"
            + (f": {first.path} {first.message}" if first else ""),
            fix=first.fix if first else "pass a style.json written by cutscene",
            details={"issues": [i.to_json_dict() for i in issues[:20]]},
        ) from None


def load_style(ref: str, config: Config) -> StyleTargets:
    """A style named by a ``style.json`` path, a 16-character reference id, or a pack name."""
    if _REF_ID.match(ref):
        path = reference_dir(config, ref) / "style.json"
        if path.is_file():
            return _parse_style(path, config)
    if ref.endswith(".json") or "/" in ref or "\\" in ref:
        path = config.resolve_read(ref, kind="file")
        return _parse_style(path, config)
    session = _session_pack_style(ref, config)
    if session is not None:
        return session
    from cutscene.packs.load import load_pack

    try:
        bundle = load_pack(ref, config)
    except NotFound:
        raise NotFound(
            f"no style named {ref!r}: not a style.json path, a reference id or a pack",
            fix="pass a style.json path, the ref a reference_analyze call returned, or a pack name",
        ) from None
    return bundle.style


@tool(name="style_match")
def style_match_tool(args: StyleMatchInput, ctx: ToolContext) -> ToolResult[StyleMatchOutput]:
    """Score a rendered edit against a measured style."""
    style = load_style(args.style, ctx.config)
    video = ctx.config.resolve_read(args.video, kind="file")
    m = match_with(
        video, style, config=ctx.config, progress=_progress(ctx), cancelled=ctx.cancelled
    )
    out, warnings = match_output(m)
    return ToolResult(result=out, warnings=warnings)


# ---------------------------------------------------------------- commands


def _print(envelope: Envelope) -> int:
    sys.stdout.write(
        json.dumps(envelope.to_compact_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    return envelope.exit_code()


def _fail(exc: BaseException) -> int:
    return _print(envelope_for_exception(exc))


def _stdin_is_terminal() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, ValueError):
        return False


def _needs_person(flags: list[str]) -> Refused:
    return Refused(
        "These options widen what reaches a model provider and work only when a person runs the command at a terminal.",
        code="needs_person",
        fix="Run the command yourself in a terminal, or leave out the person-only options.",
        details={"options": len(flags)},
    )


def _span(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    try:
        a, b = text.split(":", 1)
        return float(a), float(b)
    except ValueError:
        raise InvalidInput(
            f"--span {text!r} is not START:END in seconds", fix="pass --span 0:30"
        ) from None


@command(
    "refs add",
    summary="Measure a saved reference video into style.json, optionally into a session pack.",
)
def refs_add_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene refs add FILE_OR_URL [--pack NAME] [--out DIR] [--own] [--show-agent] [--fetch] [--platform NAME] [--span START:END] [--no-asr] [--keep-work]``."""
    parser = argparse.ArgumentParser(prog="cutscene refs add")
    parser.add_argument("video", help="A saved video file you have the right to use.")
    parser.add_argument("--pack", help="A session pack to create or merge into.")
    parser.add_argument("--out", help="A folder that also receives style.json and profile.json.")
    parser.add_argument(
        "--own", action="store_true", help="The video is your own work: caption text is kept."
    )
    parser.add_argument(
        "--show-agent", action="store_true", help="The evidence sheet may reach the agent."
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch one approved URL with your own yt-dlp."
    )
    parser.add_argument("--platform", help="The platform a saved file came from.")
    parser.add_argument("--span", help="START:END in seconds.")
    parser.add_argument("--no-asr", action="store_true", help="Skip speech recognition.")
    parser.add_argument(
        "--keep-work", action="store_true", help="Keep the working files of a saved file."
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    person_flags = [
        f
        for f, on in (("--own", ns.own), ("--show-agent", ns.show_agent), ("--fetch", ns.fetch))
        if on
    ]
    try:
        if person_flags and not _stdin_is_terminal():
            raise _needs_person(person_flags)
        fetched = None
        if ns.fetch:
            from cutscene.reference.fetch import (
                classify_url,
                fetch,
                notice,
                refuse_url,
                ytdlp_age_days,
            )

            cls = classify_url(ns.video)
            if not cls.allowed:
                raise refuse_url(ns.video)
            platform = "pinterest" if "pin" in cls.host else cls.host
            sys.stderr.write(notice(ns.video, platform) + "\n")
            sys.stderr.write(f"Type {platform} to approve this fetch: ")
            sys.stderr.flush()
            typed = sys.stdin.readline().strip().lower()
            if typed != platform:
                raise Refused("the fetch was not approved", code="needs_person", fix="Pass a file.")
            fetched = fetch(ns.video, config=ctx.config, approved=True)
            age = ytdlp_age_days(fetched.ytdlp_version)
            if age is not None and age > 30:
                sys.stderr.write(f"yt-dlp {fetched.ytdlp_version} is {age} days old.\n")
        a = analyze_with(
            ns.video,
            config=ctx.config,
            out_dir=Path(ns.out) if ns.out else None,
            pack=ns.pack,
            own=ns.own,
            show_agent=ns.show_agent,
            platform=ns.platform,
            span=_span(ns.span),
            asr=not ns.no_asr,
            fetched=fetched,
            keep_work=ns.keep_work,
        )
    except CutsceneError as exc:
        return _fail(exc)
    out = analysis_output(a)
    result = out.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_defaults=True)
    result.setdefault("ref", a.ref)
    if a.pack:
        result.setdefault("pack", a.pack)
    return _print(Envelope(status="ok", result=result, warnings=a.warnings))


def _cached_refs(config: Config) -> list[tuple[str, dict[str, Any]]]:
    root = config.cache_dir / "reference"
    rows = []
    for prof in sorted(root.glob("*/profile.json")) if root.is_dir() else []:
        try:
            rows.append((prof.parent.name, json.loads(prof.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return rows


@command("refs list", summary="List the measured references in the cache.")
def refs_list_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene refs list``: one line per reference: id, file, length, targets, own, platform."""
    rows = _cached_refs(ctx.config)
    for ref, data in rows:
        src = data.get("source", {})
        used = sum(1 for c in data.get("targets", {}).values() if c >= 0.3)
        sys.stdout.write(
            f"{ref}  {src.get('name', '?')}  {float(src.get('duration_s', 0)):.1f} s  {used} targets"
            f"{'  own' if src.get('own') else ''}  {src.get('platform', 'local')}\n"
        )
    sys.stdout.write(f"{len(rows)} references\n")
    return 0


def _require_ref(ref: str, config: Config) -> Path:
    missing = NotFound(
        f"no reference {ref!r} in the cache", fix="run cutscene refs list to see the ids"
    )
    if not _REF_ID.match(ref):
        raise missing
    folder = reference_dir(config, ref)
    if not (folder / "profile.json").is_file():
        raise missing
    return folder


def _wants_help(argv: list[str]) -> bool:
    return bool(argv) and argv[0] in ("-h", "--help")


@command(
    "refs show", summary="Print a reference's brief section, unmeasured list and evidence paths."
)
def refs_show_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene refs show REF``: prints; opens nothing."""
    from cutscene.reference.brief import render_style_section
    from cutscene.reference.measure import unmeasured_lines
    from cutscene.reference.models import ReferenceProfile

    if _wants_help(argv):
        sys.stdout.write("usage: cutscene refs show REF\n")
        return 0
    if len(argv) != 1:
        sys.stderr.write("usage: cutscene refs show REF\n")
        return 2
    try:
        folder = _require_ref(argv[0], ctx.config)
        style = StyleTargets.model_validate_json(
            (folder / "style.json").read_text(encoding="utf-8")
        )
        prof = ReferenceProfile.model_validate_json(
            (folder / "profile.json").read_text(encoding="utf-8")
        )
    except CutsceneError as exc:
        return _fail(exc)
    sys.stdout.write(render_style_section(style))
    for line in unmeasured_lines(prof.unmeasured):
        sys.stdout.write(f"Unmeasured: {line}\n")
    for name in (
        "evidence/shots.json",
        "evidence/captions.json",
        "evidence/sheet.jpg",
        "timings.json",
    ):
        if (folder / name).exists():
            sys.stdout.write(f"{ctx.config.display_path(folder / name)}\n")
    return 0


@command("refs rm", summary="Delete a measured reference from the cache.")
def refs_rm_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene refs rm REF``."""
    if _wants_help(argv):
        sys.stdout.write("usage: cutscene refs rm REF\n")
        return 0
    if len(argv) != 1:
        sys.stderr.write("usage: cutscene refs rm REF\n")
        return 2
    try:
        folder = _require_ref(argv[0], ctx.config)
    except CutsceneError as exc:
        return _fail(exc)
    shutil.rmtree(folder)
    sys.stdout.write(f"removed {argv[0]}\n")
    return 0


@command("refs merge", summary="Merge measured references into one session pack's style.")
def refs_merge_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene refs merge REF REF ... --pack NAME``."""
    from cutscene.reference.brief import write_session_pack
    from cutscene.reference.models import ReferenceProfile

    parser = argparse.ArgumentParser(prog="cutscene refs merge")
    parser.add_argument("refs", nargs="+", help="Reference ids from cutscene refs list.")
    parser.add_argument("--pack", required=True, help="The session pack to write.")
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        last = None
        for ref in ns.refs:
            folder = _require_ref(ref, ctx.config)
            style = StyleTargets.model_validate_json(
                (folder / "style.json").read_text(encoding="utf-8")
            )
            prof = ReferenceProfile.model_validate_json(
                (folder / "profile.json").read_text(encoding="utf-8")
            )
            last = write_session_pack(ns.pack, ref, style, prof, config=ctx.config)
    except CutsceneError as exc:
        return _fail(exc)
    assert last is not None
    merged = StyleTargets.model_validate_json((last / "style.json").read_text(encoding="utf-8"))
    sys.stdout.write(f"{ns.pack}: {len(merged.targets)} targets from {len(ns.refs)} references\n")
    return 0

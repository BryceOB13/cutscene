"""The photo pipeline: post/1 carousels on the shared look engine. Owned by module P1 (see docs/internals/contracts.md).

Commands (no tool: the twelve tool slots are full):

- ``cutscene photo validate POST [--spec SPEC | --task TASK]``: every problem
  with a post in one call, each with a fix.
- ``cutscene photo render POST --out DIR [--overwrite]``: validate, then write
  the slides, ``post.json``, ``receipt.json`` and one ``.cube`` per look, and
  read them back.
- ``cutscene photo check DIR [--spec SPEC | --task TASK] [--check-set FILE]``:
  the carousel checks, written to ``checks.json``.

``POST`` is a post/1 file, ``-`` for standard input, or the JSON itself. Each
command prints the registry's compact envelope on stdout (one JSON line when
stdout is not a terminal, indented with a summary on stderr when it is) and
exits with ``Envelope.exit_code()``; 2 means the command line was wrong.

Error codes: ``invalid_input``, ``not_found``, ``exists``,
``readback_mismatch``, ``not_media``, ``look_failed``, ``look_not_allowed``,
``path_outside_roots``, ``no_roots``, ``no_output_root``, and ``unavailable``
with feature ``heif`` or ``raw`` for a decoder that is not installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from cutscene.errors import InvalidInput
from cutscene.photo.checks import (
    PHOTO_CHECKS,
    PhotoCheckOutput,
    check_output,
    check_post,
    checks_detail,
    photo_check_set,
    write_check_report,
)
from cutscene.photo.decode import open_image
from cutscene.photo.render import (
    PhotoRenderOutput,
    PostResult,
    export_cube,
    load_post,
    pack_for_post,
    render_post,
    validate_post,
)
from cutscene.schemas.task import CheckSet, PhotoSpec
from cutscene.schemas.tools import ISSUE_LIMIT, LINE_LIMIT, ValidateEdlOutput
from cutscene.schemas.validation import ValidationReport
from cutscene.tools.registry import (
    MAX_WARNING_CHARS,
    MAX_WARNINGS,
    Envelope,
    ToolContext,
    command,
    envelope_for_exception,
)

__all__ = [
    "PHOTO_CHECKS",
    "PhotoCheckOutput",
    "PhotoRenderOutput",
    "PostResult",
    "check_post",
    "export_cube",
    "load_post",
    "open_image",
    "photo_check_set",
    "photo_check_command",
    "photo_render_command",
    "photo_validate_command",
    "render_envelope",
    "check_envelope",
    "validate_envelope",
    "render_post",
    "validate_post",
]

USAGE_ERROR = 2


# ---------------------------------------------------------------- envelopes


def _elapsed(started: float) -> int:
    return max(int(round((time.perf_counter() - started) * 1000.0)), 0)


def _compact(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_defaults=True)


def _warnings(lines: list[str]) -> list[str]:
    clipped = []
    for line in lines:
        flat = " ".join(str(line).split())
        clipped.append(
            flat if len(flat) <= MAX_WARNING_CHARS else flat[: MAX_WARNING_CHARS - 3] + "..."
        )
    if len(clipped) <= MAX_WARNINGS:
        return clipped
    rest = len(clipped) - (MAX_WARNINGS - 1)
    return [
        *clipped[: MAX_WARNINGS - 1],
        f"and {rest} more warnings; see the receipt or the detail file",
    ]


def _ok(
    model: BaseModel,
    started: float,
    *,
    verified: dict[str, Any] | None = None,
    receipt: str | None = None,
    warnings: list[str] | None = None,
) -> Envelope:
    return Envelope(
        status="ok",
        result=_compact(model),
        verified=verified or None,
        warnings=_warnings(warnings or []),
        receipt=receipt,
        elapsed_ms=_elapsed(started),
    )


def _read_post_ref(text: str, ctx: ToolContext) -> Any:
    """A post reference from the command line: ``-`` reads standard input, ``{...}`` is the JSON itself, anything else a path."""
    stripped = text.strip()
    if stripped == "-":
        raw = sys.stdin.read()
    elif stripped.startswith("{"):
        raw = stripped
    else:
        return stripped
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidInput(
            f"the post is not valid JSON: {exc}", fix="pass one JSON object with schema post/1"
        ) from None
    if not isinstance(data, dict):
        raise InvalidInput(
            "the post must be one JSON object", fix='start it with {"schema": "post/1", ...}'
        )
    return data


def _post_data(ref: Any, ctx: ToolContext) -> Any:
    if isinstance(ref, dict):
        return ref
    path = ctx.config.resolve_read(ref, kind="file")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise InvalidInput(f"cannot read the post {ref}: {exc.strerror or exc}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidInput(
            f"the post {ref} is not valid JSON: {exc}",
            fix="write the file as one JSON object with schema post/1",
        ) from None


def _photo_spec(
    spec_ref: str | None, task: str | None, ctx: ToolContext
) -> tuple[PhotoSpec | None, CheckSet | None]:
    """The carousel spec (and the task's own check set) from ``--spec`` or ``--task``."""
    from cutscene.schemas.task import Spec, find_task, load_spec, load_task

    if task is not None:
        loaded = load_task(find_task(task))
        return loaded.spec.photo or PhotoSpec(), loaded.check_set
    if spec_ref is None:
        return None, None
    text = spec_ref.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidInput(f"the spec is not valid JSON: {exc}") from None
        if not isinstance(data, dict):
            raise InvalidInput("the spec must be one JSON object")
        try:
            return (Spec.model_validate(data).photo or PhotoSpec()), None
        except ValidationError:
            pass
        try:
            return PhotoSpec.model_validate(data), None
        except ValidationError as exc:
            raise InvalidInput(
                f"the spec is neither a task spec nor a carousel spec: {exc.errors()[0]['msg']}",
                fix='pass {"photo": {"slides_min": 6, ...}} or the carousel fields themselves',
            ) from None
    spec = load_spec(text, ctx.config)
    return spec.photo or PhotoSpec(), None


def _load_check_set(ref: str, ctx: ToolContext) -> CheckSet:
    path = ctx.config.resolve_read(ref, kind="file")
    try:
        if path.suffix.lower() == ".toml":
            if sys.version_info >= (3, 11):
                import tomllib
            else:  # Python 3.10
                import tomli as tomllib

            data: Any = tomllib.loads(path.read_text(encoding="utf-8"))
            data = data.get("check_set", data)
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        return CheckSet.model_validate(data)
    except (OSError, ValueError) as exc:
        raise InvalidInput(
            f"the check set {ref} does not parse: {exc}",
            fix='write {"name": "photo", "version": 1, "checks": [{"name": "photo_sizes"}]}',
        ) from None


def _validation_output(report: ValidationReport, ctx: ToolContext) -> ValidateEdlOutput:
    from cutscene.config import cache_key

    issues = [*report.errors, *report.warnings]
    detail = None
    if len(issues) > ISSUE_LIMIT:
        text = report.to_json()
        path = ctx.config.cache_path("photo", cache_key(text), ".validation.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        detail = ctx.config.display_path(path)
    return ValidateEdlOutput(
        ok=report.ok,
        errors=len(report.errors),
        warnings=len(report.warnings),
        issues=issues[:ISSUE_LIMIT],
        detail=detail,
    )


def validate_envelope(
    post_ref: Any, ctx: ToolContext, *, spec: PhotoSpec | None = None
) -> Envelope:
    """``photo validate`` as an envelope: a post that does not parse is an ``ok`` envelope with ``ok: false`` and its schema issues."""
    from cutscene.schemas.issues import model_issues
    from cutscene.schemas.post import Post

    started = time.perf_counter()
    try:
        data = _post_data(post_ref, ctx)
        schema = model_issues(Post, data)
        if schema:
            report = ValidationReport(
                ok=False,
                errors=schema,
                summary=f"{len(schema)} error(s). First: {schema[0].path or '/'} {schema[0].rule}",
                stages=["schema"],
            )
        else:
            post = Post.model_validate(data)
            report = validate_post(
                post, config=ctx.config, spec=spec, pack=pack_for_post(post, ctx.config)
            )
        return _ok(_validation_output(report, ctx), started)
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        return envelope_for_exception(exc, elapsed_ms=_elapsed(started))


def render_envelope(
    post_ref: Any, out_dir: str, ctx: ToolContext, *, overwrite: bool = False
) -> Envelope:
    """``photo render`` as an envelope."""
    started = time.perf_counter()
    try:
        post = load_post(_post_data(post_ref, ctx))
        done = render_post(post, Path(out_dir), config=ctx.config, overwrite=overwrite)
        return _ok(
            render_output(done, ctx),
            started,
            verified=done.verified,
            receipt=ctx.config.display_path(done.receipt),
            warnings=done.warnings,
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        envelope = envelope_for_exception(exc, elapsed_ms=_elapsed(started))
        if envelope.status == "contradiction" and isinstance(envelope.result, dict):
            try:
                envelope.result = _compact(
                    render_output(PostResult.model_validate(envelope.result), ctx)
                )
            except ValidationError:
                pass
        return envelope


def render_output(done: PostResult, ctx: ToolContext) -> PhotoRenderOutput:
    """The compact result of a render: names relative to the output folder."""
    names = [p.name for p in done.slides]
    return PhotoRenderOutput(
        out_dir=ctx.config.display_path(done.out_dir),
        slides=len(names),
        files=names[:LINE_LIMIT],
        files_left_out=max(0, len(names) - LINE_LIMIT),
        cube=done.cube.name if done.cube is not None else None,
        cubes=len(done.cubes) if len(done.cubes) > 1 else 0,
        post=done.post_json.name,
    )


def check_envelope(
    out_dir: str,
    ctx: ToolContext,
    *,
    spec: PhotoSpec | None = None,
    check_set: CheckSet | None = None,
) -> Envelope:
    """``photo check`` as an envelope. Without a spec the slides are held to the post's own size and the default carousel limits."""
    started = time.perf_counter()
    try:
        out = ctx.config.resolve_read(out_dir, kind="dir")
        if spec is None:
            spec = PhotoSpec()
            try:
                own = load_post(json.loads((out / "post.json").read_text(encoding="utf-8")))
                spec = PhotoSpec(width=own.width, height=own.height)
            except (OSError, ValueError, InvalidInput):
                pass
        report = check_post(out, config=ctx.config, spec=spec, check_set=check_set)
        path = write_check_report(report, out, config=ctx.config)
        return _ok(
            check_output(report, path, config=ctx.config, detail=checks_detail(ctx.config)), started
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        return envelope_for_exception(exc, elapsed_ms=_elapsed(started))


# ---------------------------------------------------------------- printing


def _emit(envelope: Envelope, name: str) -> int:
    if sys.stdout.isatty():
        sys.stdout.write(
            json.dumps(envelope.to_compact_dict(), indent=2, ensure_ascii=False) + "\n"
        )
        from cutscene.cli import summarize

        sys.stderr.write(summarize(name, envelope) + "\n")
    else:
        sys.stdout.write(
            json.dumps(envelope.to_compact_dict(), separators=(",", ":"), ensure_ascii=False) + "\n"
        )
    sys.stdout.flush()
    return envelope.exit_code()


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace | int:
    try:
        return parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else USAGE_ERROR


def _spec_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--spec", help="A task id, a spec file (.json or .toml), or the spec as JSON."
    )
    group.add_argument("--task", help="A task id; its carousel spec and check set apply.")


@command(
    "photo validate",
    summary="List every problem with a post/1 carousel in one call, each with a fix.",
)
def photo_validate_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene photo validate POST [--spec SPEC | --task TASK]``."""
    parser = argparse.ArgumentParser(prog="cutscene photo validate")
    parser.add_argument("post", help="A post/1 file, - for standard input, or the JSON itself.")
    _spec_flags(parser)
    ns = _parse(parser, argv)
    if isinstance(ns, int):
        return ns
    started = time.perf_counter()
    try:
        ref = _read_post_ref(ns.post, ctx)
        spec, _ = _photo_spec(ns.spec, ns.task, ctx)
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        return _emit(envelope_for_exception(exc, elapsed_ms=_elapsed(started)), "photo validate")
    return _emit(validate_envelope(ref, ctx, spec=spec), "photo validate")


@command(
    "photo render",
    summary="Render a post/1 carousel to sRGB JPEG slides with post.json, a receipt and .cube LUTs.",
)
def photo_render_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene photo render POST --out DIR [--overwrite]``."""
    parser = argparse.ArgumentParser(prog="cutscene photo render")
    parser.add_argument("post", help="A post/1 file, - for standard input, or the JSON itself.")
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out",
        required=True,
        help="Folder to write into, inside the output root.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace files from an earlier render."
    )
    ns = _parse(parser, argv)
    if isinstance(ns, int):
        return ns
    started = time.perf_counter()
    try:
        ref = _read_post_ref(ns.post, ctx)
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        return _emit(envelope_for_exception(exc, elapsed_ms=_elapsed(started)), "photo render")
    return _emit(render_envelope(ref, ns.out, ctx, overwrite=ns.overwrite), "photo render")


@command(
    "photo check", summary="Run the carousel checks on a rendered folder and write checks.json."
)
def photo_check_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene photo check DIR [--spec SPEC | --task TASK] [--check-set FILE]``."""
    parser = argparse.ArgumentParser(prog="cutscene photo check")
    parser.add_argument("out_dir", help="The folder photo render wrote.")
    _spec_flags(parser)
    parser.add_argument(
        "--check-set", help="A check set file (.json or .toml) in place of photo@1."
    )
    ns = _parse(parser, argv)
    if isinstance(ns, int):
        return ns
    started = time.perf_counter()
    try:
        spec, task_set = _photo_spec(ns.spec, ns.task, ctx)
        chosen = _load_check_set(ns.check_set, ctx) if ns.check_set else task_set
    except Exception as exc:  # noqa: BLE001 - every failure becomes an envelope
        return _emit(envelope_for_exception(exc, elapsed_ms=_elapsed(started)), "photo check")
    return _emit(check_envelope(ns.out_dir, ctx, spec=spec, check_set=chosen), "photo check")

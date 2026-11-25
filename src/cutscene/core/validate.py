"""The edit list validator and the ``validate_edl`` tool.

``validate`` checks an edl/1 document in three stages and returns every
problem it finds in one :class:`~cutscene.schemas.validation.ValidationReport`.
A later stage runs only when the earlier ones produced no error.

1. ``schema``: ``cutscene.core.edl.schema_issues``. Rules ``schema.<kind>``
   and ``crop_even_for_420``; a file that is not JSON gives ``schema.json``.
2. ``rules``: the rules in :mod:`cutscene.core.rules`, on the parsed edit. The
   validator loads what it was not given: the pack (``cutscene.packs.load.
   pack_for``), source facts (``cutscene.core.probe.media_for_edl``), the
   music's beats (``cutscene.core.beats.beat_grid``, cached), the renderer's
   ``RENDERED_FEATURES`` and the text and look helpers. Each is imported
   inside the function that needs it. A rule whose module is not installed
   is skipped, and one ``rule_skipped`` warning names the rules and the
   module.
3. ``spec``: only when a spec is given.

Every issue has a JSON pointer, a rule id from :data:`RULES`, a message with
the offending value and a fix that holds a value that would pass, in the
file's own units. Errors come first, each list in document order. Once the
schema stage passes, the report carries the edit's length in frames and
seconds from ``edl.layout``.

The ``validate_edl`` tool returns the compact form: ``ok``, the counts, at
most ``ISSUE_LIMIT`` issues with errors first, ``frames`` and
``duration_s``. When issues are cut it writes the full report to the cache
namespace ``validate`` and returns its path as ``detail``.

Error codes raised: ``not_found`` and ``path_outside_roots`` (or
``no_roots``) for an edit list path, ``invalid_input`` for an unreadable
file or spec. A document that does not validate is a result, not an error.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from cutscene.config import Config, cache_key
from cutscene.core.edl import (
    AnchorError,
    Edl,
    TextOverlay,
    features_used,
    layout,
    resolve_time,
    schema_issues,
    timeline_beats,
)
from cutscene.core.rules import RULES, RuleContext, RuleInfo
from cutscene.core.rules import assets as assets_rules
from cutscene.core.rules import captions as caption_rules
from cutscene.core.rules import copy as copy_rules
from cutscene.core.rules import crops as crop_rules
from cutscene.core.rules import features as feature_rules
from cutscene.core.rules import looks as look_rules
from cutscene.core.rules import overlays as overlay_rules
from cutscene.core.rules import refs as ref_rules
from cutscene.core.rules import sources as source_rules
from cutscene.core.rules import spec as spec_rules
from cutscene.core.rules import timing as timing_rules
from cutscene.core.rules import transitions as transition_rules
from cutscene.core.rules.base import SourceFacts, natural_key
from cutscene.errors import CutsceneError, InvalidInput, NotFound, Unavailable
from cutscene.schemas.audio import BeatGrid
from cutscene.schemas.base import pointer
from cutscene.schemas.issues import fit_issue
from cutscene.schemas.media import MediaInfo
from cutscene.schemas.pack import PackBundle, StyleTargets
from cutscene.schemas.task import Spec, load_spec
from cutscene.schemas.tools import ISSUE_LIMIT, ValidateEdlInput, ValidateEdlOutput
from cutscene.schemas.validation import Issue, ValidationReport
from cutscene.tools.registry import ToolContext, tool

__all__ = ["MODULE_CACHE_VERSION", "RULES", "RuleInfo", "compact_output", "validate"]

MODULE_CACHE_VERSION = 1
"""Raised when the layout of the validator's detail files changes."""

_BUILD_FIX = "use a cutscene build that includes {module}; cutscene doctor lists what loaded"


class _Skips:
    """Rules skipped because a module they need did not load, grouped by module."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[set[str], str, str]] = {}

    def add(self, module: str, rules: Collection[str], reason: str, fix: str | None = None) -> None:
        held = self._items.get(module)
        if held is None:
            self._items[module] = (set(rules), reason, fix or _BUILD_FIX.format(module=module))
        else:
            held[0].update(rules)

    def issues(self) -> list[Issue]:
        out = []
        for _module, (rules, reason, fix) in sorted(self._items.items()):
            out.append(
                Issue(
                    path="",
                    rule="rule_skipped",
                    message=f"skipped {', '.join(sorted(rules))}: {reason}",
                    fix=fix,
                    severity="warning",
                )
            )
        return out


def _attr(module: str, name: str) -> tuple[Any, str]:
    """``module.name``, imported now, or ``(None, why it is missing)``."""
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return None, f"{module} is not installed"
    except Exception as exc:  # noqa: BLE001 - a broken module must not stop validation
        return None, f"{module} failed to import ({type(exc).__name__}: {exc})"
    value = getattr(mod, name, None)
    if value is None:
        return None, f"{module} does not provide {name}"
    return value, ""


# ---------------------------------------------------------------- reading the document


def _document(edl: str | Mapping[str, Any] | Edl, config: Config) -> tuple[Any, Issue | None]:
    """The document as JSON data, or a ``schema.json`` issue when it is not JSON."""
    if isinstance(edl, Edl):
        return edl.model_dump(mode="json", by_alias=True, exclude_none=True), None
    if isinstance(edl, Mapping):
        return dict(edl), None
    if edl.lstrip().startswith(("{", "[")):
        name, raw = "the inline edit list", edl
    else:
        path = config.resolve_read(edl, kind="file")
        name = config.display_path(path)
        try:
            raw = config.read_text(path)
        except UnicodeDecodeError as exc:
            return None, Issue(
                path="",
                rule="schema.json",
                message=f"{name} is not UTF-8 text (byte {exc.start})",
                fix="save the edit list as UTF-8 JSON",
            )
        except OSError as exc:
            raise InvalidInput(f"cannot read the edit list {name}: {exc.strerror or exc}") from None
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, Issue(
            path="",
            rule="schema.json",
            message=f"{name} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}",
            fix=f"repair the JSON at line {exc.lineno}, column {exc.colno}; the file holds one object",
        )


# ---------------------------------------------------------------- loading what the rules need


def _load_pack(ctx: RuleContext, pack: PackBundle | None, skips: _Skips) -> None:
    if pack is not None:
        ctx.pack, ctx.pack_state = pack, "loaded"
        return
    name = ctx.edl.pack
    if name is None:
        return
    rules = ("pack_asset_licensed", "asset_exists", "caption_safe_area", "banned_words")
    pack_for, why = _attr("cutscene.packs.load", "pack_for")
    if pack_for is None:
        skips.add("cutscene.packs.load", rules, why)
        ctx.pack_state = "skipped"
        return
    try:
        bundle = pack_for(ctx.edl, ctx.config)
    except Unavailable as exc:
        skips.add("cutscene.packs.load", rules, exc.message, exc.fix)
        ctx.pack_state = "skipped"
        return
    except NotFound as exc:
        ctx.error(
            pointer("pack"),
            "pack_declared",
            exc.message,
            exc.fix or "set pack to the name of a pack folder that holds pack.toml",
        )
        ctx.pack_state = "not_found"
        return
    except CutsceneError as exc:
        ctx.error(
            pointer("pack"),
            "pack_declared",
            f"pack {name} does not load: {exc.message}",
            exc.fix or f"run cutscene pack check {name} and repair what it lists",
        )
        ctx.pack_state = "not_found"
        return
    if isinstance(bundle, PackBundle):
        ctx.pack, ctx.pack_state = bundle, "loaded"


_MEDIA_RULES = (
    "source_kind",
    "sha256_matches",
    "span_inside_source",
    "crop_inside_source",
    "transition_needs_source",
    "real_fps_low",
)


def _load_media(ctx: RuleContext, media: Mapping[str, MediaInfo] | None, skips: _Skips) -> None:
    edl = ctx.edl
    good = [
        sid
        for sid in edl.sources
        if sid not in ctx.bad_sources and pointer("sources", sid, "path") in ctx.resolved
    ]
    if media is not None:
        ctx.media_loaded = True
        for sid in good:
            if sid in media:
                ctx.media[sid] = SourceFacts.from_media(media[sid])
    missing = [sid for sid in good if sid not in ctx.media]
    hashes = [
        sid
        for sid in good
        if edl.sources[sid].sha256 is not None
        and (sid not in ctx.media or ctx.media[sid].sha256 is None)
    ]
    if not missing and not hashes:
        return
    media_for_edl, why = _attr("cutscene.core.probe", "media_for_edl")
    if media_for_edl is None:
        skips.add("cutscene.core.probe", _MEDIA_RULES, why)
        return
    if missing and not _probe(ctx, media_for_edl, missing, False, skips):
        return
    hashes = [sid for sid in hashes if sid not in ctx.bad_sources]
    if hashes:
        _probe(ctx, media_for_edl, hashes, True, skips)


def _probe(
    ctx: RuleContext,
    media_for_edl: Callable[..., Mapping[str, MediaInfo]],
    ids: Sequence[str],
    hash: bool,
    skips: _Skips,
) -> bool:
    """Probe some sources through ``media_for_edl``. False when probing is unavailable."""
    edl = ctx.edl

    def call(chosen: Sequence[str]) -> Mapping[str, MediaInfo]:
        sub = edl.model_copy(update={"sources": {sid: edl.sources[sid] for sid in chosen}})
        return media_for_edl(sub, ctx.config, ctx.pack, hash=hash)

    found: dict[str, MediaInfo] = {}
    try:
        found.update(call(ids))
    except Unavailable as exc:
        skips.add("cutscene.core.probe", _MEDIA_RULES, exc.message, exc.fix)
        return False
    except CutsceneError:
        for sid in ids:
            try:
                found.update(call([sid]))
            except Unavailable as exc:
                skips.add("cutscene.core.probe", _MEDIA_RULES, exc.message, exc.fix)
                return False
            except CutsceneError as exc:
                ctx.bad_sources.add(sid)
                ctx.error(
                    pointer("sources", sid, "path"),
                    "source_kind",
                    f"{edl.sources[sid].path} cannot be read as media: {exc.message}",
                    "point path at a video or image file",
                )
    ctx.media_loaded = True
    for sid, info in found.items():
        if sid not in edl.sources:
            continue
        facts = SourceFacts.from_media(info)
        held = ctx.media.get(sid)
        if hash and held is not None:
            ctx.media[sid] = dataclasses.replace(held, sha256=facts.sha256)
        else:
            ctx.media[sid] = facts
    return True


def _load_helpers(
    ctx: RuleContext, rendered_features: Collection[str] | None, skips: _Skips
) -> None:
    edl = ctx.edl
    if rendered_features is not None:
        ctx.rendered = frozenset(rendered_features)
    else:
        value, why = _attr("cutscene.core.render", "RENDERED_FEATURES")
        if value is not None:
            ctx.rendered = frozenset(value)
        elif features_used(edl):
            skips.add("cutscene.core.render", ("feature_not_rendered",), why)
    if any(look.filters for look in edl.looks.values()):
        check_look, why = _attr("cutscene.core.looks", "check_look")
        if check_look is None:
            skips.add("cutscene.core.looks", ("look_options",), why)
        else:
            ctx.check_look = check_look
            options, _ = _attr("cutscene.core.looks", "LOOK_OPTIONS")
            if isinstance(options, Mapping):
                ctx.look_options = {str(k): frozenset(v) for k, v in options.items()}
    has_text = bool(edl.captions and edl.captions.cues) or any(
        isinstance(ov, TextOverlay) for ov in edl.overlays
    )
    if has_text:
        wrap_lines, why_wrap = _attr("cutscene.core.text", "wrap_lines")
        resolve_style, why_style = _attr("cutscene.core.text", "resolve_style")
        if wrap_lines is None or resolve_style is None:
            skips.add(
                "cutscene.core.text",
                ("caption_lines", "caption_chars", "caption_safe_area", "overlay_on_canvas"),
                why_wrap or why_style,
            )
        else:
            ctx.wrap_lines = wrap_lines
            ctx.resolve_style = resolve_style


def _load_beats(ctx: RuleContext, beats: BeatGrid | None, spec: Spec | None, skips: _Skips) -> None:
    edl = ctx.edl
    music = edl.audio.music
    needed = "anchor.beat" in features_used(edl) or (
        spec is not None and spec.cuts_on_beat_min is not None
    )
    if music is None or not needed:
        return
    if isinstance(music.start, str) and music.start.startswith("beat:"):
        ctx.beats_skipped = True
        return
    try:
        start_s = resolve_time(music.start, ctx.lay, cue_starts=ctx.cue_starts)
    except AnchorError:
        ctx.beats_skipped = True
        return
    ctx.music_start_s = start_s
    grid = beats
    if grid is None:
        path = ctx.resolved.get(pointer("audio", "music", "file"))
        if path is None:
            ctx.beats_skipped = True
            return
        beat_grid, why = _attr("cutscene.core.beats", "beat_grid")
        if beat_grid is None:
            skips.add("cutscene.core.beats", ("anchor_resolves", "spec_cuts_on_beat"), why)
            ctx.beats_skipped = True
            return
        try:
            grid = beat_grid(path, config=ctx.config)
        except CutsceneError as exc:
            skips.add(
                "cutscene.core.beats",
                ("anchor_resolves", "spec_cuts_on_beat"),
                f"the music's beats did not load: {exc.message}",
                exc.fix,
            )
            ctx.beats_skipped = True
            return
    assert grid is not None
    track = list(grid.beats)
    if music.loop and grid.duration_s > 0:
        passes = 1
        while (passes * grid.duration_s) - music.in_ + start_s <= ctx.lay.duration_s:
            track.extend(b + passes * grid.duration_s for b in grid.beats)
            passes += 1
    duration = ctx.lay.duration_s

    def heard(end_s: float | None) -> list[float]:
        return timeline_beats(
            track, music_in=music.in_, music_start=start_s, duration_s=duration, music_end=end_s
        )

    try:
        end_s: float | None = resolve_time(music.end, ctx.lay, cue_starts=ctx.cue_starts)
    except AnchorError:
        end_s = None
        if isinstance(music.end, str) and music.end.startswith("beat:"):
            try:
                end_s = resolve_time(
                    music.end, ctx.lay, beats=heard(None), cue_starts=ctx.cue_starts
                )
            except AnchorError:
                end_s = None
    ctx.beats = heard(end_s)


# ---------------------------------------------------------------- the report


def _sorted(issues: Sequence[Issue]) -> list[Issue]:
    seen: set[tuple[str, str, str]] = set()
    unique = []
    for issue in issues:
        key = (issue.path, issue.rule, issue.message)
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return sorted(unique, key=lambda i: (natural_key(i.path), i.rule))


def _report(
    issues: Sequence[Issue], stages: list[str], frames: int | None, duration_s: float | None
) -> ValidationReport:
    errors = _sorted([i for i in issues if i.severity == "error"])
    warnings = _sorted([i for i in issues if i.severity == "warning"])
    summary = (
        f"{len(errors)} error{'s' if len(errors) != 1 else ''}, "
        f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''}."
    )
    if errors:
        summary += f" First: {errors[0].path or '/'} {errors[0].rule}"
    return ValidationReport.model_validate(
        {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "summary": summary,
            "stages": stages,
            "frames": frames,
            "duration_s": duration_s,
        }
    )


def validate(
    edl: str | Mapping[str, Any] | Edl,
    *,
    config: Config,
    spec: Spec | None = None,
    pack: PackBundle | None = None,
    media: Mapping[str, MediaInfo] | None = None,
    beats: BeatGrid | None = None,
    rendered_features: Collection[str] | None = None,
) -> ValidationReport:
    """Validate an edit list and return every problem at once.

    ``edl`` is a path (read through ``config.resolve_read``), an inline JSON
    string, a mapping or an ``Edl``. ``pack``, ``media`` (source facts by
    source id), ``beats`` (the music track's grid) and ``rendered_features``
    are loaded when not given. Raises ``PathRefused`` or ``NotFound`` for a
    path it may not or cannot read; a document with problems is reported, not
    raised.
    """
    data, parse_issue = _document(edl, config)
    if parse_issue is not None:
        return _report([parse_issue], ["schema"], None, None)
    found = schema_issues(data)
    if any(issue.severity == "error" for issue in found):
        return _report(found, ["schema"], None, None)
    model = Edl.model_validate(data)
    lay = layout(model)
    ctx = RuleContext(edl=model, config=config, lay=lay, spec=spec)
    ctx.issues.extend(found)
    if model.captions is not None:
        ctx.cue_starts = [cue.from_ for cue in model.captions.cues]
    skips = _Skips()
    _load_pack(ctx, pack, skips)
    ref_rules.run(ctx)
    assets_rules.run(ctx)
    _load_media(ctx, media, skips)
    _load_helpers(ctx, rendered_features, skips)
    source_rules.run(ctx)
    crop_rules.run(ctx)
    look_rules.run(ctx)
    transition_rules.run(ctx)
    _load_beats(ctx, beats, spec, skips)
    timing_rules.run(ctx)
    overlay_rules.run(ctx)
    caption_rules.run(ctx)
    copy_rules.run(ctx)
    feature_rules.run(ctx)
    _style_rules(ctx, beats)
    ctx.issues.extend(skips.issues())
    stages = ["schema", "rules"]
    if spec is not None and not any(i.severity == "error" for i in ctx.issues):
        spec_rules.run(ctx)
        stages.append("spec")
    return _report(ctx.issues, stages, lay.total_frames, lay.duration_s)


def _style_rules(ctx: RuleContext, beats: BeatGrid | None) -> None:
    """R1's ``style.*`` rules (docs/internals/contracts.md 8.0 item 9).

    ``style.source_is_reference`` (an error) runs whenever the cache holds a
    reference measured without ``--own``. The other ``style.*`` rules run
    against the pack's reference-measured targets, those with a ``method``;
    targets derived from past edits stay with M8's ``style_<target>`` checks,
    as before. Sources are handed to R1 as absolute paths, resolved through
    the roots, because ``style_issues`` takes no configuration. The issues are
    warnings unless the pack marks a target hard; a target under confidence
    0.3 makes no rule (R1).
    """
    style_issues, _why = _attr("cutscene.reference.rules", "style_issues")
    hashes_of, _ = _attr("cutscene.reference.rules", "reference_hashes")
    if style_issues is None:
        return
    pack = ctx.pack
    measured = [t for t in pack.style.targets if t.method is not None] if pack is not None else []
    try:
        hashes = hashes_of(ctx.config) if hashes_of is not None else frozenset()
    except CutsceneError:
        hashes = frozenset()
    if not measured and not hashes:
        return
    sources = {}
    for sid, src in ctx.edl.sources.items():
        resolved = ctx.resolved.get(pointer("sources", sid, "path"))
        sources[sid] = src.model_copy(update={"path": resolved}) if resolved is not None else src
    edl = ctx.edl.model_copy(update={"sources": sources})
    style = StyleTargets(
        targets=measured,
        sources=list(pack.style.sources) if pack is not None and measured else [],
    )
    try:
        found = style_issues(edl, ctx.lay, style, pack=pack, beats=beats, reference_hashes=hashes)
    except CutsceneError as exc:
        ctx.issues.append(
            Issue(
                path="",
                rule="rule_skipped",
                message=f"the style rules did not run: {exc.message}"[:240],
                fix=exc.fix or "check the pack's style.json with cutscene pack brief",
                severity="warning",
            )
        )
        return
    ctx.issues.extend(found)


# ---------------------------------------------------------------- the tool


def compact_output(report: ValidationReport, config: Config) -> ValidateEdlOutput:
    """The ``validate_edl`` result for a report: at most ``ISSUE_LIMIT`` issues, errors first.

    Each issue shown fits ``cutscene.schemas.issues.ISSUE_TOKENS``
    (``fit_issue``). When issues are left out or cut, the full report is
    written to the cache namespace ``validate`` and its path is returned as
    ``detail``.
    """
    issues = [*report.errors, *report.warnings]
    shown = [fit_issue(i) for i in issues[:ISSUE_LIMIT]]
    detail = None
    if len(issues) > ISSUE_LIMIT or shown != issues[:ISSUE_LIMIT]:
        text = report.to_json()
        path = config.cache_path("validate", cache_key(text, MODULE_CACHE_VERSION), ".json")
        config.write_text(path, text + "\n")
        detail = config.display_path(path)
    return ValidateEdlOutput(
        ok=report.ok,
        errors=len(report.errors),
        warnings=len(report.warnings),
        issues=shown,
        frames=report.frames,
        duration_s=round(report.duration_s, 3) if report.duration_s is not None else None,
        detail=detail,
    )


@tool(name="validate_edl")
def validate_edl_tool(args: ValidateEdlInput, ctx: ToolContext) -> ValidateEdlOutput:
    """Validate an edit list, optionally against a spec, and return the compact result."""
    spec = load_spec(args.spec, ctx.config) if args.spec is not None else None
    report = validate(args.edl, config=ctx.config, spec=spec)
    return compact_output(report, ctx.config)

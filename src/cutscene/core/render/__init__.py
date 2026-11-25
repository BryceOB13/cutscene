"""The deterministic renderer: an edl/1 edit list in, video files with a receipt and a provenance row per frame out.

Owned by module M5 (docs/internals/contracts.md, section 6). Stages of :func:`render`:

1. validate: M4's ``validate``; any error raises ``InvalidInput`` with every
   issue in ``details["issues"]``;
2. plan: :func:`build_plan` snaps every time to frames, picks HDR routes and
   measures cuts against the music's beats (``plan_only`` stops here and
   writes ``plan.json``);
3. segments: each storyline segment and each cutaway renders to a lossless
   FFV1 intermediate at the rendition's size, with its look;
4. audio: M7's ``render_audio`` makes one continuous mix and its stems;
5. frames and encode: one pass per rendition blends transitions, places
   cutaways, overlays and captions (from M6's ``build_layers``) and encodes
   once, with the mix muxed as AAC;
6. verify: every output is probed, decoded and measured; a disagreement
   raises ``Contradiction``;
7. receipt: ``receipt.json``, ``provenance.csv``, ``plan.json`` and
   ``edl.json`` are written beside the outputs.

A draft (the default) renders at half size from proxies into
``<out_dir>/draft/`` and replaces the previous draft. A final render refuses to
replace existing outputs without ``overwrite``.

Files. Every file goes through the configuration's file methods: written to an
unguessable temporary name and renamed into place, never through a symbolic or
hard link, inside the output root only. A render records what it writes in a
:class:`cutscene.safefs.WriteLog` and lists it in
``<folder>/.cutscene-written.json``. Replacing a draft, or a final with
``overwrite``, first deletes the files that list names, and only those that
are unchanged since; anything else with a name the render needs is refused
with code ``exists``. Work files go to a fresh folder under the ``render``
cache namespace that is deleted when the render ends.

Error codes added here: ``source_too_short`` (a source ended before a frame
the edit needs). Others come from the shared set: ``invalid_input``,
``exists``, ``path_outside_roots``, ``readback_mismatch``, ``cancelled``,
``ffmpeg_failed``, ``ffmpeg_feature_missing``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cutscene import __version__
from cutscene.config import cache_key
from cutscene.core import _files
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.provenance import count_rows, read_provenance, write_provenance
from cutscene.core.render import _seams
from cutscene.core.render.compose import Job, compose_rendition, produce_all, produce_segment
from cutscene.core.render.encode import (
    TRUE_PEAK_FALLBACK_CODER,
    encode_settings,
    encoder_args,
    ensure_proxy,
    required_features,
    segment_file_args,
    trial_true_peak,
)
from cutscene.core.render.plan import (
    MIN_REAL_FPS,
    beat_alignment,
    build_plan,
    output_name,
    select_renditions,
)
from cutscene.core.render.receipt import ffmpeg_build, load_receipt, machine, utc_now, write_receipt
from cutscene.core.render.verify import verify_outputs
from cutscene.core.render.video import (
    EvalContext,
    Leaf,
    Proc,
    evaluate,
    refuse_frame_varying,
)
from cutscene.errors import (
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    Refused,
    ToolError,
)
from cutscene.safefs import WriteLog
from cutscene.schemas.pack import resolve_asset
from cutscene.schemas.render import (
    AssetReceipt,
    FrameRef,
    OverlayLayers,
    PlacedGraphic,
    ProvenanceRow,
    Receipt,
    RenderResult,
    SourceReceipt,
    Timings,
)
from cutscene.schemas.tools import (
    LINE_LIMIT,
    RenderChecks,
    RenderedFile,
    RenderInput,
    RenderOutput,
    RenderProblem,
)
from cutscene.tools.registry import ToolContext, ToolResult, tool

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "RENDERED_FEATURES",
    "build_plan",
    "ensure_proxy",
    "load_receipt",
    "reference_frame",
    "render",
    "render_segment_files",
]

RENDERED_FEATURES: frozenset[str] = frozenset(
    {
        "segment.still",
        "segment.card",
        "card.template",
        "speed.ramp",
        "clip.duration_fit",
        "crop.keyframes",
        "segment.zoom",
        "look.lut",
        "look.filters",
        "transition.dissolve",
        "transition.dip",
        "transition.spin",
        "overlay.image",
        "overlay.clip",
        "overlay.text",
        "overlay.fades",
        "captions.burn_in",
        "captions.emphasis",
        "rendition.keep_crop_center",
        "rendition.crop_master",
        "rendition.crop_overrides",
        "audio.voice_file",
        "audio.ambience",
        "audio.music",
        "audio.duck",
        "audio.sfx",
        "anchor.beat",
        "anchor.caption",
    }
)
"""The edl/1 features the renderer implements, with M6 (text, captions, overlays, looks) and M7 (audio)."""

SEGMENT_WORKERS = 3
"""Segments rendered at once. Each runs a decoder and an FFV1 encoder."""

_RENDER_FILES = ("receipt.json", "provenance.csv", "plan.json", "edl.json")
"""Files a render writes beside its outputs."""

_STEM_FILES = ("voice.wav", "ambience.wav", "music.wav", "sfx.wav", "mix.wav")
"""Files the audio graph writes into ``stems/``."""

ISSUES_IN_ERROR = 3
"""Validation issues a refused render's error envelope carries at most. The rest are counted and
the whole report goes to a ``validation/1`` file in the cache, so the envelope stays within the
500 tokens docs/internals/contracts.md section 2 allows a result that is not ``ok``; ``validate_edl`` returns
every issue for an agent that wants them all in one call."""


def _no_progress(done: float, total: float | None, message: str) -> None:
    return None


def _never() -> bool:
    return False


def _canonical_edl(doc: e.Edl) -> str:
    """The edit as the canonical JSON :func:`cutscene.core.edl.edl_sha256` hashes."""
    return json.dumps(
        doc.model_dump(mode="json", by_alias=True, exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _asset_role(pointer: str) -> str | None:
    if pointer.startswith("/sources/"):
        return None
    if pointer.startswith("/looks/"):
        return "lut"
    if pointer.startswith("/video/"):
        return "template"
    if pointer.startswith("/overlays/"):
        return "style" if pointer.endswith("/style") else "image"
    if pointer.startswith("/captions/"):
        return "style"
    if pointer.startswith("/audio/voice"):
        return "voice"
    if pointer.startswith("/audio/ambience"):
        return "ambience"
    if pointer.startswith("/audio/music"):
        return "music"
    if pointer.startswith("/audio/sfx"):
        return "sfx"
    return None


def _assets(
    doc: e.Edl, config: Config, pack: PackBundle | None, warnings: list[str]
) -> list[AssetReceipt]:
    out: list[AssetReceipt] = []
    for ptr, ref in doc.asset_paths():
        role = _asset_role(ptr)
        if role is None:
            continue
        candidates = [ref]
        if role == "style" and not ref.endswith(".json"):
            candidates.append(ref + ".json")
        path: Path | None = None
        for candidate in candidates:
            try:
                path = resolve_asset(candidate, config, pack)
                if path.is_file():
                    break
                path = None
            except CutsceneError:
                path = None
        if path is None:
            if role != "style":
                warnings.append(f"{ptr} could not be hashed for the receipt")
            continue
        license_text: str | None = None
        if pack is not None and ref.startswith("pack:"):
            rel = path.relative_to(pack.root.resolve()).as_posix() if pack.root else ref[5:]
            entry = pack.asset(rel)
            if entry is not None:
                license_text = entry.license
        out.append(
            AssetReceipt(
                ref=ptr,
                path=ref,
                sha256=_files.sha256_of(path, config=config, builtin_packs=True),
                role=role,
                license=license_text,
            )
        )
    return out


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _keep_folder(config: Config, *parts: object) -> Path:
    """A kept folder under the ``render`` namespace (card and graphic PNGs), created without following links."""
    return config.make_dirs(config.cache_path("render", cache_key(*parts)))


def _load_pack(doc: e.Edl, config: Config, pack: PackBundle | None) -> PackBundle | None:
    if pack is not None or not doc.pack:
        return pack
    return _seams.pack_for(doc, config)


def _validate(
    doc: e.Edl, config: Config, pack: PackBundle | None, media: Mapping[str, MediaInfo]
) -> list[str]:
    report = _seams.validate(doc, config, pack, media)
    if report.errors:
        first = report.errors[0]
        issues = [*report.errors, *report.warnings]
        details: dict[str, Any] = {
            "issues": [_short_issue(i.to_json_dict()) for i in issues[:ISSUES_IN_ERROR]]
        }
        if len(issues) > ISSUES_IN_ERROR:
            details["issues_left_out"] = len(issues) - ISSUES_IN_ERROR
            detail = _issue_detail(report, config)
            if detail is not None:
                details["detail"] = detail
        raise InvalidInput(
            f"the edit list has {len(report.errors)} error(s); first: {first.path or '/'} "
            f"{first.rule}: {first.message}",
            fix=first.fix,
            details=details,
        )
    return [f"{i.path or '/'} {i.rule}: {i.message}" for i in report.warnings]


def _short_issue(issue: dict[str, Any]) -> dict[str, Any]:
    """An issue with its message and fix cut to 160 characters, for an error envelope."""
    out = dict(issue)
    for key in ("message", "fix", "path"):
        value = out.get(key)
        if isinstance(value, str) and len(value) > 160:
            out[key] = value[:157] + "..."
    return out


def _problem_details(problems: Sequence[str]) -> dict[str, Any]:
    """Readback problems for a ``Contradiction``: the first few, each cut to 160 characters."""
    shown = [p if len(p) <= 160 else p[:157] + "..." for p in problems[:ISSUES_IN_ERROR]]
    details: dict[str, Any] = {"problems": shown}
    if len(problems) > ISSUES_IN_ERROR:
        details["problems_left_out"] = len(problems) - ISSUES_IN_ERROR
    return details


def _issue_detail(report: Any, config: Config) -> str | None:
    """Write the full validation report to the ``validate`` cache; its display path, or None when it cannot be written."""
    text = report.to_json()
    try:
        path = config.write_text(
            config.cache_path("validate", cache_key("render-issues", text), ".json"), text
        )
    except CutsceneError:
        return None
    return config.display_path(path)


_OUTPUT_NAME = re.compile(r"[a-z0-9_]{1,40}_[A-Za-z][A-Za-z0-9_]{0,63}\.mp4")
"""A render output's name: ``<name>_<rendition>.mp4`` (section 5 of docs/internals/contracts.md)."""


def _refuse_frame_varying_looks(doc: e.Edl) -> None:
    """Refuse a look that grades frames by their place in time, for every look a segment or overlay uses.

    The renderer grades a segment as one stream, while ``reference_frame``
    (and so the provenance check) grades one frame on its own, so a look
    with ``eval=frame``, a frame variable or temporal noise would render one
    picture and rebuild another (``refuse_frame_varying``, code
    ``look_not_allowed``).
    """
    used = {getattr(seg, "look", None) for seg in doc.video}
    used |= {getattr(ov, "look", None) for ov in doc.overlays}
    for look_id in sorted(i for i in used if i is not None and i in doc.looks):
        refuse_frame_varying(look_id, doc.looks[look_id])


def _render_owned(rel: str) -> bool:
    """True for a path (relative to a render folder) that a render writes, so clearing may remove it.

    Clearing a folder before a render removes only files the cache's signed
    manifest lists, and of those only ones with a render's own names: an
    output, a receipt, provenance, plan, edit list, checks report or stem.
    """
    if rel in _RENDER_FILES or rel == "checks.json":
        return True
    if rel.startswith("stems/") and rel[len("stems/") :] in _STEM_FILES:
        return True
    return "/" not in rel and _OUTPUT_NAME.fullmatch(rel) is not None


def _in_the_way(target: Path, names: Sequence[str]) -> list[Path]:
    """The names inside ``target`` that something already occupies (a link counts)."""
    found: list[Path] = []
    for name in names:
        path = target / name
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError:
            pass
        found.append(path)
    return found


def _refuse_in_the_way(found: Sequence[Path], target: Path, config: Config, *, draft: bool) -> None:
    shown = [config.display_path(p) for p in found]
    first = found[0].relative_to(target).as_posix()
    if draft:
        message = (
            f"{len(found)} file(s) in {config.display_path(target)} have names this draft writes "
            f"and were not written by the last render there (first {first})"
        )
        fix = "move them out of the draft folder, or render into another out_dir"
    else:
        message = (
            f"{len(found)} output file(s) already exist in {config.display_path(target)}, "
            f"first {first}"
        )
        fix = "pass overwrite true to replace them, or render into another out_dir"
    details: dict[str, Any] = {"existing": shown[:8]}
    if len(shown) > 8:
        details["existing_left_out"] = len(shown) - 8
    raise Refused(message, code="exists", fix=fix, details=details)


def _stale_checks(target: Path) -> bool:
    """True when ``target/checks.json`` is a regular file the clearing step left in place."""
    try:
        st = os.lstat(target / "checks.json")
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def _aac_coder(
    mix: Path, ceiling_db: float, work_dir: Path, config: Config, log: WriteLog
) -> str | None:
    """The AAC coder for this mix: ``None`` (ffmpeg's default) unless a trial encode passes ``ceiling_db``.

    The mix is encoded alone with the default coder and its true peak
    measured; when it lands over the master's ceiling the fallback coder is
    used for every rendition (``TRUE_PEAK_FALLBACK_CODER``). A trial that
    cannot be measured keeps the default.
    """
    trial = work_dir / "aac_trial.m4a"
    with (
        config.open_arg(mix) as mix_arg,
        config.staged_arg(trial, overwrite=True, log=log) as out,
    ):
        ff.run_ffmpeg(trial_true_peak(mix_arg, out), timeout_s=600.0)
    try:
        with config.open_arg(trial) as trial_arg:
            peak = _seams.measure_loudness(trial_arg).true_peak_db
    except CutsceneError:
        return None
    finally:
        with contextlib.suppress(CutsceneError):
            config.remove(trial, log)
    return TRUE_PEAK_FALLBACK_CODER if peak is not None and peak > ceiling_db else None


def _drop_work_file(job: Job, path: Path) -> None:
    """Delete an FFV1 intermediate this render wrote into its own work folder, and nothing else.

    The file must be in the job's write log with the same inode
    (``Config.remove``); a file put there by anyone else stays.
    """
    if path.parent != job.work_dir or job.log is None:
        return
    with contextlib.suppress(CutsceneError):
        job.config.remove(path, job.log)


def _record_manifest(config: Config, target: Path, log: WriteLog) -> None:
    """List what this run wrote in ``target``, keeping earlier entries that still hold.

    A folder that moved or became a link is left alone.
    """
    _files.extend_manifest(config, target, log)


def render(
    edl: str | Mapping[str, Any] | e.Edl,
    out_dir: Path,
    *,
    config: Config,
    draft: bool = True,
    renditions: Sequence[str] | None = None,
    overwrite: bool = False,
    plan_only: bool = False,
    pack: PackBundle | None = None,
    name: str | None = None,
    progress: Callable[[float, float | None, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RenderResult:
    """Render an edit list into ``out_dir`` (or ``out_dir/draft`` for a draft) and verify every file.

    Raises ``InvalidInput`` when the edit has validation errors,
    ``PathRefused`` when ``out_dir`` is outside the output root,
    ``Refused(code="exists")`` when a final render would replace outputs
    without ``overwrite``, ``Unavailable`` when an encoder, an HDR route or a
    module is missing, ``Cancelled`` when ``cancelled()`` turns true, and
    ``Contradiction`` (with this result and its ``Verification``) when a file
    reads back different from the plan.
    """
    t0 = time.monotonic()
    report = progress or _no_progress
    is_cancelled = cancelled or _never
    edl_path: str | None = None
    if isinstance(edl, str):
        edl_path = config.display_path(config.resolve_read(edl, kind="file"))
    doc = e.load_edl(edl, config)
    base = config.resolve_write(out_dir)
    target = config.resolve_write(base / "draft") if draft else base
    log = WriteLog()
    report(0.0, 1.0, "validating")
    required_features()
    # A look that grades frames differently is outside policy, so it is refused
    # before validation would report it as an invalid value.
    _refuse_frame_varying_looks(doc)
    pack = _load_pack(doc, config, pack)
    media = _seams.media_for_edl(doc, config, pack)
    warnings = _validate(doc, config, pack, media)
    plan = build_plan(
        doc,
        config=config,
        draft=draft,
        renditions=renditions,
        pack=pack,
        media=media,
        out_dir=base,
        name=name,
    )
    warnings = [*plan.warnings, *warnings]
    t_plan = time.monotonic()
    if plan_only:
        config.make_dirs(target, log=log)
        try:
            config.write_text(target / "plan.json", plan.to_json(), log=log)
        finally:
            _record_manifest(config, target, log)
        report(1.0, 1.0, "plan written")
        return RenderResult(plan=plan, warnings=_dedupe(warnings))

    stem = output_name(doc, name)
    chosen = select_renditions(doc, renditions)
    outputs = [target / f"{stem}_{r.id}.mp4" for r in chosen]
    config.make_dirs(target, log=log)
    if draft:
        config.clear_written(target, select=_render_owned)
        found = _in_the_way(
            target,
            [*(p.name for p in outputs), *_RENDER_FILES, *(f"stems/{n}" for n in _STEM_FILES)],
        )
        if found:
            _refuse_in_the_way(found, target, config, draft=True)
    else:
        found = _in_the_way(target, [*(p.name for p in outputs), "receipt.json", "provenance.csv"])
        if found and not overwrite:
            _refuse_in_the_way(found, target, config, draft=False)
        if overwrite:
            config.clear_written(target, select=_render_owned)
    if _stale_checks(target):
        warnings.append(
            f"{config.display_path(target / 'checks.json')} predates this render; run run_checks again"
        )

    sha = plan.edl_sha256
    work_dir = config.work_dir("render", log)
    keep_dir = _keep_folder(config, "keep", sha, draft)
    replace = overwrite or draft
    job = Job(
        edl=doc,
        config=config,
        pack=pack,
        media=media,
        plan=plan,
        draft=draft,
        work_dir=work_dir,
        keep_dir=keep_dir,
        cancelled=is_cancelled,
        log=log,
    )
    steps = len(chosen) * (len(doc.video) + 2) + 3
    done = [0]

    def step(message: str) -> None:
        done[0] += 1
        report(min(done[0] / steps, 0.99), 1.0, message)

    try:
        layers: list[OverlayLayers] = []
        for planned in plan.renditions:
            folder = config.make_dirs(keep_dir / f"layers_{planned.id}")
            layers.append(_seams.build_layers(doc, plan, planned, config, pack, media, folder))
            job.check_cancelled()
        t_audio0 = time.monotonic()
        audio = _seams.render_audio(
            doc,
            plan,
            config,
            pack,
            media,
            work_dir / "audio",
            target,
            list(layers[0].cutaways) if layers else [],
            draft,
            log,
        )
        mix = Path(audio.mix)
        if not mix.is_file():
            raise ToolError(
                f"the audio graph reported a mix at {audio.mix}, and no file is there",
                code="internal",
            )
        coder = _aac_coder(mix, doc.audio.master.true_peak_db, work_dir, config, log)
        t_audio = time.monotonic() - t_audio0
        step("audio mixed")

        rows: list[ProvenanceRow] = []
        video_s = 0.0
        encode_s = 0.0
        for planned, rendition, layer, out_path in zip(
            plan.renditions, chosen, layers, outputs, strict=True
        ):
            job.check_cancelled()
            tv = time.monotonic()
            segments, cut_files = produce_all(
                job,
                rendition,
                planned,
                layer.cutaways,
                workers=SEGMENT_WORKERS,
                on_done=step,
            )
            video_s += time.monotonic() - tv
            te = time.monotonic()
            with (
                config.staged_arg(
                    out_path, overwrite=replace, log=log, finish=ff.faststart_copy
                ) as partial,
                config.open_arg(mix) as mix_arg,
            ):
                encoder = Proc(
                    encoder_args(
                        planned.width,
                        planned.height,
                        job.fps,
                        mix_arg,
                        partial,
                        draft=draft,
                        aac_coder=coder,
                    ),
                    stdin=True,
                )
                try:
                    compose_rendition(
                        job,
                        rendition,
                        planned,
                        segments,
                        list(zip(layer.cutaways, cut_files, strict=True)),
                        layer.graphics,
                        encoder,
                        rows,
                    )
                    encoder.finish()
                except BaseException:
                    encoder.kill()
                    raise
            encode_s += time.monotonic() - te
            for sf in [*segments, *cut_files]:
                _drop_work_file(job, sf.path)
            step(f"encoded {planned.id}")

        prov_path = target / "provenance.csv"
        prov_count = write_provenance(rows, prov_path, config=config, log=log, overwrite=replace)
        tver = time.monotonic()
        files, verification, problems = verify_outputs(
            list(zip(plan.renditions, outputs, strict=True)),
            total_frames=plan.total_frames,
            fps=job.fps,
            provenance_rows=count_rows(prov_path, config=config),
            config=config,
        )
        t_verify = time.monotonic() - tver
        step("verified")

        all_warnings = [*warnings]
        for layer in layers:
            all_warnings += layer.warnings
        all_warnings += audio.warnings + job.warnings
        sources: list[SourceReceipt] = []
        for sid, src in doc.sources.items():
            info = media.get(sid)
            path = resolve_asset(src.path, config, pack)
            digest, hash_kind = _seams.file_fingerprint(path, config)
            read = job.sources_read.get(sid)
            route = read.route if read is not None else None
            sources.append(
                SourceReceipt(
                    id=sid,
                    path=src.path,
                    sha256=digest,
                    hash_kind=hash_kind,
                    fps=info.video.fps if info is not None and info.video is not None else None,
                    frames=info.video.frames
                    if info is not None and info.video is not None
                    else None,
                    hdr_route=route,
                    proxy=read.display if read is not None and read.proxy_of is not None else None,
                )
            )
        graphics: list[PlacedGraphic] = []
        graphic_renditions: list[str] = []
        for layer in layers:
            for g in layer.graphics:
                graphics.append(g)
                graphic_renditions.append(layer.rendition)
        routes: dict[str, str] = {"scale": "lanczos", "composite": "numpy"}
        hdr = sorted({s.hdr_route for s in plan.segments if s.hdr_route})
        if hdr:
            routes["hdr"] = hdr[0]
            if hdr[0] == "scale_vt":
                routes["decode"] = "videotoolbox"
        if any(isinstance(s, e.CardSegment) for s in doc.video):
            routes["cards"] = (
                "chrome"
                if any(isinstance(s, e.CardSegment) and s.template for s in doc.video)
                else "pillow"
            )
        total_ms = int((time.monotonic() - t0) * 1000)
        receipt = Receipt(
            cutscene_version=__version__,
            created_utc=utc_now(),
            draft=draft,
            edl_sha256=sha,
            edl_path=edl_path,
            pack=pack.label if pack is not None else None,
            ffmpeg=ffmpeg_build(),
            machine=machine(),
            encode=encode_settings(draft).model_copy(update={"audio_coder": coder}),
            routes=routes,
            plan=plan,
            sources=sources,
            assets=_assets(doc, config, pack, all_warnings),
            transforms=dict(sorted(job.transforms.items())),
            graphics=graphics,
            graphics_renditions=graphic_renditions,
            outputs=files,
            stems=[
                st.model_copy(update={"path": config.display_path(st.path)}) for st in audio.stems
            ],
            provenance=config.display_path(prov_path),
            provenance_rows=prov_count,
            verified=verification,
            timings=Timings(
                plan_ms=int((t_plan - t0) * 1000),
                video_ms=int(video_s * 1000),
                audio_ms=int(t_audio * 1000),
                encode_ms=int(encode_s * 1000),
                verify_ms=int(t_verify * 1000),
                total_ms=total_ms,
            ),
            warnings=_dedupe(all_warnings),
        )
        receipt_path = write_receipt(
            receipt, target / "receipt.json", config=config, log=log, overwrite=replace
        )
        config.write_text(target / "plan.json", plan.to_json(), log=log)
        config.write_text(target / "edl.json", _canonical_edl(doc), log=log)
        result = RenderResult(
            plan=plan,
            files=files,
            provenance=config.display_path(prov_path),
            receipt=config.display_path(receipt_path),
            verified=verification,
            warnings=_dedupe(all_warnings),
        )
        report(1.0, 1.0, "done")
        if problems:
            raise Contradiction(
                f"{len(problems)} readback problem(s); first: {problems[0]}",
                result=result,
                verified=verification.model_dump(mode="json"),
                fix="render again; if it repeats, the receipt lists what each file decoded to",
                details=_problem_details(problems),
            )
        return result
    finally:
        try:
            config.remove_tree(work_dir, log)
        finally:
            _record_manifest(config, target, log)


# ---------------------------------------------------------------- reference frames


def _receipt_folder(receipt: Receipt, config: Config) -> Path | None:
    try:
        return config.resolve_read(receipt.provenance, kind="file").parent
    except CutsceneError:
        return None


def reference_frame(
    receipt: Receipt,
    rendition: str,
    out_frame: int,
    *,
    config: Config,
    source_frame: int | None = None,
    look: bool = True,
) -> np.ndarray:
    """The picture the plan puts at ``out_frame`` of a rendition, without overlays or captions.

    Returns an RGB ``uint8`` array (height x width x 3) at the rendered size.
    It is made from the same files, crops, scalers, looks and transitions the
    render used, read from the receipt's transforms table and the frame's
    provenance row, so with ``look=True`` it matches the rendered picture
    before graphics were drawn. Cutaways are part of the picture, because
    provenance lists their frames. ``source_frame`` replaces the frame of the
    row's first source (the outgoing one for a blend), which is how the
    provenance check tests neighboring frames. ``look=False`` leaves the grade
    off. Raises ``NotFound`` when the rendition or the frame is not in the
    provenance file.
    """
    prov = config.resolve_read(receipt.provenance, kind="file")
    row: ProvenanceRow | None = None
    for candidate in read_provenance(prov, rendition=rendition, config=config):
        if candidate.out_frame == out_frame:
            row = candidate
            break
    if row is None:
        raise NotFound(
            f"frame {out_frame} of rendition {rendition} is not in {prov.name}",
            fix=f"use a frame from 0 to {receipt.plan.total_frames - 1} of a rendered rendition",
        )
    refs = list(row.sources)
    if source_frame is not None:
        refs[0] = FrameRef(source_id=refs[0].source_id, frame=source_frame)
    folder = _receipt_folder(receipt, config)
    doc: e.Edl | None = None
    if folder is not None:
        try:
            doc = e.load_edl(json.loads(_files.read_text(folder / "edl.json", config=config)))
        except (CutsceneError, ValueError):
            doc = None
    if doc is not None and e.edl_sha256(doc) != receipt.edl_sha256:
        doc = None
    ground = doc.timeline.background if doc is not None else "#000000"
    pack_box: list[PackBundle | None] = []

    def edit_pack() -> PackBundle | None:
        if not pack_box:
            pack_box.append(_load_pack(doc, config, None) if doc is not None else None)
        return pack_box[0]

    def resolve(display: str) -> Path:
        return config.resolve_read(display, must_exist=False)

    def missing_card(leaf: Leaf) -> Path:
        if doc is None:
            raise NotFound(
                f"card {leaf.file} is gone and the edl.json beside the receipt is missing "
                "or is not the edit the receipt names"
            )
        seg_id = Path(leaf.file).stem.removeprefix("card_")
        seg = doc.segment(seg_id)
        if not isinstance(seg, e.CardSegment):
            raise NotFound(f"card {leaf.file} names no card segment")
        # Rebuilt into the cache, never at the receipt's path: that path is only a lookup.
        out = config.cache_path(
            "render", cache_key("card", receipt.edl_sha256, seg_id, receipt.draft), ".png"
        )
        return _seams.render_card(seg, doc.timeline, edit_pack(), config, out)

    def missing_proxy(leaf: Leaf) -> Path:
        assert leaf.proxy_of is not None
        source = config.resolve_read(leaf.proxy_of, kind="file")
        info = _seams.probe_file(source, config)
        return ensure_proxy(source, info, config)

    trusted: dict[str | None, tuple[str, ...]] = {}

    def look_filters(leaf: Leaf) -> tuple[str, ...]:
        """The look's filters rebuilt from edl.json through M6's allowlist.

        A receipt is a file anyone can edit, so its ``look_filters`` strings
        are never handed to ffmpeg. The leaf's look id picks the look in the
        edit list that the receipt names (by sha256); a receipt that grades
        with a look the edit does not define is refused.
        """
        if leaf.look is None and not leaf.look_filters:
            return ()
        if doc is None or leaf.look is None or leaf.look not in doc.looks:
            raise InvalidInput(
                f"a transform in the receipt grades with look {leaf.look}, and the edl.json "
                "beside the receipt does not define it",
                fix="render the edit again; the receipt and edl.json do not belong together",
            )
        if leaf.look not in trusted:
            trusted[leaf.look] = tuple(
                _seams.look_filters(doc.looks[leaf.look], config, edit_pack())
            )
        return trusted[leaf.look]

    ctx = EvalContext(
        transforms=receipt.transforms,
        resolve=resolve,
        look=look,
        missing_card=missing_card,
        missing_proxy=missing_proxy,
        ground=ground,
        config=config,
        look_filters=look_filters,
    )
    return evaluate(row.transform_id, iter(refs), ctx)


# ---------------------------------------------------------------- per-segment files


def render_segment_files(
    edl: e.Edl,
    out_dir: Path,
    *,
    config: Config,
    rendition: str | None = None,
    pack: PackBundle | None = None,
    overwrite: bool = True,
    log: WriteLog | None = None,
) -> list[Path]:
    """Write each storyline segment as its own H.264 file with its own sound, named ``NN_<segment id>.mp4``.

    Each file is one segment at final quality and full size for one
    rendition (the first by default), with its look and no transition,
    overlay or caption. A clip whose sound goes to the voice or ambience bus
    at speed 1 carries its source audio for its span; every other segment
    carries silence of its length. Files are numbered from 01 in storyline
    order. Each file is written to an unguessable temporary name and renamed
    into place, so a symbolic or hard link at its name is refused rather than
    written through; with ``overwrite`` false an existing file is refused
    (code ``exists``). The files are recorded in ``log`` when one is given, so
    the caller can list them in its manifest. Each is decoded after writing,
    and a frame count that differs from the plan raises ``Contradiction``.
    """
    doc = e.load_edl(edl, config)
    log = log if log is not None else WriteLog()
    base = config.make_dirs(out_dir, log=log)
    required_features()
    pack = _load_pack(doc, config, pack)
    media = _seams.media_for_edl(doc, config, pack)
    chosen = select_renditions(doc, [rendition] if rendition else None)[:1]
    plan = build_plan(
        doc,
        config=config,
        draft=False,
        renditions=[chosen[0].id],
        pack=pack,
        media=media,
        out_dir=base,
    )
    planned = plan.renditions[0]
    work_dir = config.work_dir("render", log)
    keep_dir = _keep_folder(config, "keep", plan.edl_sha256, False)
    job = Job(
        edl=doc,
        config=config,
        pack=pack,
        media=media,
        plan=plan,
        draft=False,
        work_dir=work_dir,
        keep_dir=keep_dir,
        log=log,
    )

    def one(i: int) -> Path:
        seg = doc.video[i]
        pseg = plan.segments[i]
        sf = produce_segment(job, i, chosen[0], planned, head=0, tail=0)
        out = base / f"{i + 1:02d}_{seg.id}.mp4"
        audio_source: Path | None = None
        audio_start = 0.0
        if isinstance(seg, e.ClipSegment):
            info = media[seg.source]
            unit = (
                isinstance(seg.speed, (int, float))
                and abs(e.speed_scale(seg) * float(seg.speed) - 1.0) < 1e-9
            )
            if (
                e.clip_audio_bus(seg) in ("voice", "ambience")
                and unit
                and info.audio is not None
                and info.video is not None
            ):
                audio_source = job.source_path(seg.source)
                src_fps = e.parse_fps(info.video.fps or "30/1")
                audio_start = float(Fraction(pseg.source_in_frame or 0) / src_fps)
        with contextlib.ExitStack() as stack:
            temp = stack.enter_context(
                config.staged_arg(out, overwrite=overwrite, log=log, finish=ff.faststart_copy)
            )
            frames_in = stack.enter_context(config.open_arg(sf.path))
            sound = stack.enter_context(config.open_arg(audio_source)) if audio_source else None
            ff.run_ffmpeg(
                segment_file_args(
                    frames_in,
                    temp,
                    duration_s=pseg.frames / float(job.fps),
                    audio_source=sound,
                    audio_start_s=audio_start,
                ),
                timeout_s=None,
            )
        _drop_work_file(job, sf.path)
        return out

    shown = [i for i in range(len(doc.video)) if plan.segments[i].frames > 0]
    try:
        with ThreadPoolExecutor(max_workers=SEGMENT_WORKERS) as pool:
            written = list(pool.map(one, shown))
    finally:
        config.remove_tree(work_dir, log)
    for i, out in zip(shown, written, strict=True):
        with config.open_arg(out) as written_arg:
            frames = ff.count_frames(written_arg)
        expected = plan.segments[i].frames
        if frames != expected:
            raise Contradiction(
                f"{out.name} decodes to {frames} frames; segment {doc.video[i].id} has {expected}",
                result={"files": [config.display_path(p) for p in written]},
                verified={"frames": frames, "planned": expected},
            )
    return written


# ---------------------------------------------------------------- the tool


def _render_output(result: RenderResult, plan_path: str, config: Config) -> RenderOutput:
    plan = result.plan
    on, off = beat_alignment(plan)
    slow = [
        (s.id, round(s.min_real_fps, 2))
        for s in plan.segments
        if s.min_real_fps is not None and s.min_real_fps < MIN_REAL_FPS
    ]
    first = result.files[0] if result.files else None
    return RenderOutput(
        draft=plan.draft,
        frames=plan.total_frames,
        duration_s=round(plan.duration_s, 3),
        files=[
            RenderedFile(rendition=f.rendition, path=f.path, width=f.width, height=f.height)
            for f in result.files[:LINE_LIMIT]
        ],
        lufs=first.lufs if first is not None else None,
        true_peak_db=first.true_peak_db if first is not None else None,
        provenance=result.provenance,
        plan=plan_path,
        cuts=max(len(plan.segments) - 1, 0),
        on_beat=on,
        off_beat=off[:LINE_LIMIT],
        slow=slow[:LINE_LIMIT],
    )


COMPOUND_PROBLEMS = 20
"""Most problems a render called with a task or spec lists (docs/internals/contracts.md 8.0 item 5)."""

REVIEW_TILES = 64
"""Most frames on a review sheet: the first, the frame after each cut and the last."""


def _review_times(result: RenderResult) -> list[float]:
    """Source seconds of the review sheet's frames on the first rendered file.

    The first frame, the first frame after each cut and the last frame, each
    placed half a frame into its frame so the decoder lands on it.
    """
    plan = result.plan
    fps = float(Fraction(plan.fps))
    half = 0.5 / fps
    last = max(0, plan.total_frames - 1)
    frames = [0, *[f for f in plan.cut_frames if 0 < f <= last], last]
    if len(frames) > REVIEW_TILES:
        keep = frames[1:-1]
        step = len(keep) / (REVIEW_TILES - 2)
        frames = [0, *[keep[int(i * step)] for i in range(REVIEW_TILES - 2)], last]
    return sorted({round(f / fps + half, 4) for f in frames})


def _review_sheet(result: RenderResult, config: Config) -> tuple[str, str] | None:
    """Draw the review sheet of the first rendered file; return (display path, absolute path)."""
    from cutscene.core.sheets import contact_sheet

    if not result.files:
        return None
    first = config.resolve_read(result.files[0].path, kind="file")
    sheet = contact_sheet([first], config=config, times=_review_times(result), cols=4)
    absolute = config.resolve_read(sheet.png, kind="file")
    return sheet.png, absolute.as_posix()


def _stopped(
    args: RenderInput,
    stage: Literal["validate", "render", "checks"],
    problems: Sequence[RenderProblem],
    warnings: list[str],
) -> ToolResult[RenderOutput]:
    """The ``ok`` envelope of a compound render that stopped at ``stage``."""
    if len(problems) > COMPOUND_PROBLEMS:
        warnings.append(f"{len(problems) - COMPOUND_PROBLEMS} more problems were left out")
    return ToolResult(
        result=RenderOutput(
            draft=args.draft,
            frames=0,
            duration_s=0.0,
            cuts=0,
            ok=False,
            stage=stage,
            problems=list(problems[:COMPOUND_PROBLEMS]),
        ),
        warnings=warnings,
    )


def _compound(args: RenderInput, ctx: ToolContext) -> ToolResult[RenderOutput]:
    """Validate, render, run the task's checks and draw the review sheet, in one call.

    A failed validation or check is an ``ok`` envelope whose result says
    ``ok: false``, the ``stage`` that stopped and what to fix. An invalid
    edit writes no file. When the review sheet's image is attached follows
    the profile's ``review_sheet`` setting.
    """
    from cutscene.core.checks import problems_of, report_path, run_checks
    from cutscene.core.validate import validate
    from cutscene.profiles import settings
    from cutscene.schemas.task import find_task, load_spec, load_task

    config = ctx.config
    task = load_task(find_task(args.task)) if args.task else None
    spec = load_spec(args.spec, config) if args.spec is not None else None
    if spec is None and task is not None:
        spec = task.spec
    warnings: list[str] = []

    report = validate(args.edl, config=config, spec=spec)
    if report.errors:
        return _stopped(
            args,
            "validate",
            [
                RenderProblem(name=i.rule, path=i.path, detail=i.message, fix=i.fix)
                for i in report.errors
            ],
            warnings,
        )
    ctx.check_cancelled()
    try:
        result = render(
            args.edl,
            Path(args.out_dir),
            config=config,
            draft=args.draft,
            renditions=args.renditions,
            overwrite=args.overwrite,
            progress=ctx.report,
            cancelled=ctx.cancelled,
        )
    except InvalidInput as exc:
        return _stopped(
            args,
            "render",
            [RenderProblem(name=exc.code, detail=exc.message, fix=exc.fix)],
            warnings,
        )
    base = config.resolve_write(args.out_dir)
    target = base / "draft" if args.draft else base
    plan_path = config.display_path(target / "plan.json")
    out = _render_output(result, plan_path, config)
    warnings.extend(result.warnings)
    ctx.check_cancelled()
    checks = run_checks(
        target,
        config=config,
        spec=spec,
        task=task,
        progress=ctx.report,
        cancelled=ctx.cancelled,
    )
    problems = [
        RenderProblem(
            name=p.name,
            detail=p.detail,
            fix=None if p.wanted is None else f"wanted {p.wanted}",
            soft=p.soft,
        )
        for p in problems_of(checks)
        if not p.soft
    ]
    sheet = _review_sheet(result, config)
    when = settings(config).review_sheet
    attach = sheet is not None and (
        when == "every_round"
        or (when == "final" and (not args.draft or not checks.ok))
        or (when == "on_failure" and not checks.ok)
    )
    if len(problems) > COMPOUND_PROBLEMS:
        warnings.append(
            f"{len(problems) - COMPOUND_PROBLEMS} more problems are listed in "
            f"{config.display_path(report_path(target, config))}"
        )
    out = out.model_copy(
        update={
            "ok": checks.ok,
            "stage": None if checks.ok else "checks",
            "problems": [] if checks.ok else problems[:COMPOUND_PROBLEMS],
            "review_sheet": sheet[0] if sheet is not None else None,
            "checks": RenderChecks(
                passed=checks.passed,
                total=checks.total,
                check_set=checks.check_set,
                report=config.display_path(report_path(target, config)),
            ),
        }
    )
    return ToolResult(
        result=out,
        verified=result.verified.model_dump(mode="json") if result.verified else None,
        receipt=result.receipt,
        warnings=warnings,
        images=[sheet[1]] if attach and sheet is not None else [],
    )


@tool(name="render")
def render_tool(args: RenderInput, ctx: ToolContext) -> ToolResult[RenderOutput]:
    """Render an edit list, read every file back, and return the compact result with the receipt's path.

    With ``task`` or ``spec`` (and not ``plan``) the call is the compound
    render of docs/internals/contracts.md 8.0 item 5: validate, render, run the task's check
    set and draw a review sheet.
    """
    if (args.task is not None or args.spec is not None) and not args.plan:
        return _compound(args, ctx)
    config = ctx.config
    base = config.resolve_write(args.out_dir)
    target = base / "draft" if args.draft else base
    plan_path = config.display_path(target / "plan.json")
    try:
        result = render(
            args.edl,
            Path(args.out_dir),
            config=config,
            draft=args.draft,
            renditions=args.renditions,
            overwrite=args.overwrite,
            plan_only=args.plan,
            progress=ctx.report,
            cancelled=ctx.cancelled,
        )
    except Contradiction as exc:
        if isinstance(exc.result, RenderResult):
            raise Contradiction(
                exc.message,
                result=_render_output(exc.result, plan_path, config),
                verified=exc.verified,
                fix=exc.fix,
                details=exc.details,
            ) from None
        raise
    out = _render_output(result, plan_path, config)
    hidden = len(out.off_beat) < len(beat_alignment(result.plan)[1])
    warnings = list(result.warnings)
    if hidden:
        warnings.append(f"more cuts miss a beat than are listed; see {plan_path}")
    if len(result.files) > LINE_LIMIT:
        warnings.append(
            f"{len(result.files) - LINE_LIMIT} more rendered file(s) are listed in {result.receipt}"
        )
    return ToolResult(
        result=out,
        verified=result.verified.model_dump(mode="json") if result.verified else None,
        receipt=result.receipt,
        warnings=warnings,
    )

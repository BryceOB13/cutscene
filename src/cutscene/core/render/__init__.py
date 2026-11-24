"""The deterministic renderer: an edl/1 edit list in, video files with a receipt and a provenance row per frame out.

Owned by module M5 (CONTRACTS.md, section 6). Stages of :func:`render`:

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

Error codes added here: ``source_too_short`` (a source ended before a frame
the edit needs). Others come from the shared set: ``invalid_input``,
``exists``, ``path_outside_roots``, ``readback_mismatch``, ``cancelled``,
``ffmpeg_failed``, ``ffmpeg_feature_missing``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cutscene import __version__
from cutscene.config import cache_key
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.provenance import count_rows, read_provenance, write_provenance
from cutscene.core.render import _seams
from cutscene.core.render.compose import Job, compose_rendition, produce_all, produce_segment
from cutscene.core.render.encode import (
    encode_settings,
    encoder_args,
    ensure_proxy,
    required_features,
    segment_file_args,
)
from cutscene.core.render.plan import (
    MIN_REAL_FPS,
    beat_alignment,
    build_plan,
    output_name,
    select_renditions,
)
from cutscene.core.render.receipt import ffmpeg_build, load_receipt, machine, utc_now, write_receipt
from cutscene.core.render.verify import file_sha256, verify_outputs
from cutscene.core.render.video import EvalContext, Leaf, Proc, evaluate
from cutscene.errors import (
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    Refused,
    ToolError,
)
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
from cutscene.schemas.tools import LINE_LIMIT, RenderedFile, RenderInput, RenderOutput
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

_DRAFT_FILES = ("receipt.json", "provenance.csv", "plan.json", "edl.json", "checks.json")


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
                sha256=file_sha256(path),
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


def _work_folder(config: Config, *parts: object) -> Path:
    folder = config.cache_path("render", cache_key(*parts))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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
        raise InvalidInput(
            f"the edit list has {len(report.errors)} error(s); first: {first.path or '/'} "
            f"{first.rule}: {first.message}",
            fix=first.fix,
            details={"issues": [i.to_json_dict() for i in [*report.errors, *report.warnings]]},
        )
    return [f"{i.path or '/'} {i.rule}: {i.message}" for i in report.warnings]


def _clear_draft(target: Path) -> None:
    if not target.is_dir():
        return
    for item in target.iterdir():
        if item.is_file() and (item.suffix == ".mp4" or item.name in _DRAFT_FILES):
            item.unlink()
    stems = target / "stems"
    if stems.is_dir():
        shutil.rmtree(stems, ignore_errors=True)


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
    target = base / "draft" if draft else base
    report(0.0, 1.0, "validating")
    required_features()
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
        target.mkdir(parents=True, exist_ok=True)
        (target / "plan.json").write_text(plan.to_json(), encoding="utf-8")
        report(1.0, 1.0, "plan written")
        return RenderResult(plan=plan, warnings=_dedupe(warnings))

    stem = output_name(doc, name)
    chosen = select_renditions(doc, renditions)
    outputs = [target / f"{stem}_{r.id}.mp4" for r in chosen]
    if draft:
        target.mkdir(parents=True, exist_ok=True)
        _clear_draft(target)
    else:
        protected = [*outputs, target / "receipt.json", target / "provenance.csv"]
        existing = [p for p in protected if p.exists()]
        if existing and not overwrite:
            raise Refused(
                f"{len(existing)} output file(s) already exist in {config.display_path(target)}, "
                f"first {existing[0].name}",
                code="exists",
                fix="pass overwrite true to replace them, or render into another out_dir",
                details={"existing": [config.display_path(p) for p in existing[:8]]},
            )
        target.mkdir(parents=True, exist_ok=True)
        if overwrite:
            stale = target / "checks.json"
            if stale.exists():
                stale.unlink()

    sha = plan.edl_sha256
    work_dir = _work_folder(config, "work", sha, draft, os.getpid(), time.time_ns())
    keep_dir = _work_folder(config, "keep", sha, draft)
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
    )
    steps = len(chosen) * (len(doc.video) + 2) + 3
    done = [0]

    def step(message: str) -> None:
        done[0] += 1
        report(min(done[0] / steps, 0.99), 1.0, message)

    try:
        layers: list[OverlayLayers] = []
        for planned in plan.renditions:
            folder = keep_dir / f"layers_{planned.id}"
            folder.mkdir(parents=True, exist_ok=True)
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
        )
        mix = Path(audio.mix)
        if not mix.is_file():
            raise ToolError(
                f"the audio graph reported a mix at {audio.mix}, and no file is there",
                code="internal",
            )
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
            partial = out_path.with_name(out_path.stem + ".partial.mp4")
            encoder = Proc(
                encoder_args(planned.width, planned.height, job.fps, mix, partial, draft=draft),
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
                partial.replace(out_path)
            except BaseException:
                encoder.kill()
                if partial.exists():
                    partial.unlink()
                raise
            encode_s += time.monotonic() - te
            for sf in [*segments, *cut_files]:
                if sf.path.exists():
                    sf.path.unlink()
            step(f"encoded {planned.id}")

        prov_path = target / "provenance.csv"
        prov_count = write_provenance(rows, prov_path)
        tver = time.monotonic()
        files, verification, problems = verify_outputs(
            list(zip(plan.renditions, outputs, strict=True)),
            total_frames=plan.total_frames,
            fps=job.fps,
            provenance_rows=count_rows(prov_path),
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
            encode=encode_settings(draft),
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
        receipt_path = write_receipt(receipt, target / "receipt.json")
        (target / "plan.json").write_text(plan.to_json(), encoding="utf-8")
        (target / "edl.json").write_text(_canonical_edl(doc), encoding="utf-8")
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
                details={"problems": problems[:8]},
            )
        return result
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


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
    for candidate in read_provenance(prov, rendition=rendition):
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
    if folder is not None and (folder / "edl.json").is_file():
        try:
            doc = e.load_edl(json.loads((folder / "edl.json").read_text(encoding="utf-8")))
        except (CutsceneError, ValueError):
            doc = None
    ground = doc.timeline.background if doc is not None else "#000000"

    def resolve(display: str) -> Path:
        return config.resolve_read(display, must_exist=False)

    def missing_card(leaf: Leaf) -> Path:
        if doc is None:
            raise NotFound(f"card {leaf.file} is gone and edl.json is not beside the receipt")
        seg_id = Path(leaf.file).stem.removeprefix("card_")
        seg = doc.segment(seg_id)
        if not isinstance(seg, e.CardSegment):
            raise NotFound(f"card {leaf.file} names no card segment")
        pack = _load_pack(doc, config, None)
        out = resolve(leaf.file)
        out.parent.mkdir(parents=True, exist_ok=True)
        return _seams.render_card(seg, doc.timeline, pack, config, out)

    def missing_proxy(leaf: Leaf) -> Path:
        assert leaf.proxy_of is not None
        source = config.resolve_read(leaf.proxy_of, kind="file")
        info = _seams.probe_file(source, config)
        return ensure_proxy(source, info, config)

    ctx = EvalContext(
        transforms=receipt.transforms,
        resolve=resolve,
        look=look,
        missing_card=missing_card,
        missing_proxy=missing_proxy,
        ground=ground,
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
) -> list[Path]:
    """Write each storyline segment as its own H.264 file with its own sound, named ``NN_<segment id>.mp4``.

    Each file is one segment at final quality and full size for one
    rendition (the first by default), with its look and no transition,
    overlay or caption. A clip whose sound goes to the voice or ambience bus
    at speed 1 carries its source audio for its span; every other segment
    carries silence of its length. Files are numbered from 01 in storyline
    order and replace files of the same name. Each is decoded after writing,
    and a frame count that differs from the plan raises ``Contradiction``.
    """
    doc = e.load_edl(edl, config)
    base = config.resolve_write(out_dir)
    base.mkdir(parents=True, exist_ok=True)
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
    work_dir = _work_folder(config, "segments", plan.edl_sha256, os.getpid(), time.time_ns())
    keep_dir = _work_folder(config, "keep", plan.edl_sha256, False)
    job = Job(
        edl=doc,
        config=config,
        pack=pack,
        media=media,
        plan=plan,
        draft=False,
        work_dir=work_dir,
        keep_dir=keep_dir,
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
        ff.run_ffmpeg(
            segment_file_args(
                sf.path,
                out,
                duration_s=pseg.frames / float(job.fps),
                audio_source=audio_source,
                audio_start_s=audio_start,
            ),
            timeout_s=None,
        )
        sf.path.unlink()
        return out

    shown = [i for i in range(len(doc.video)) if plan.segments[i].frames > 0]
    try:
        with ThreadPoolExecutor(max_workers=SEGMENT_WORKERS) as pool:
            written = list(pool.map(one, shown))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    for i, out in zip(shown, written, strict=True):
        frames = ff.count_frames(out)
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
            for f in result.files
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


@tool(name="render")
def render_tool(args: RenderInput, ctx: ToolContext) -> ToolResult[RenderOutput]:
    """Render an edit list, read every file back, and return the compact result with the receipt's path."""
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
    return ToolResult(
        result=out,
        verified=result.verified.model_dump(mode="json") if result.verified else None,
        receipt=result.receipt,
        warnings=warnings,
    )

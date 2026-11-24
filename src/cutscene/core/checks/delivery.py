"""Delivery checks: what a platform needs from the file itself.

Each check reads the delivered files only, so each runs the same way on files
cutscene rendered and on files an agent rendered by itself. Probe facts come
from ``cutscene.core.probe.probe_file`` (one ffprobe call per file),
loudness and clipping from ``cutscene.core.loudness``, and black and frozen
stretches from one ffmpeg pass of ``blackdetect`` and ``freezedetect``.
"""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

from cutscene.config import Config
from cutscene.core.checks import base
from cutscene.core.checks.base import (
    CheckContext,
    fmt,
    outcome,
    register,
    subtract_spans,
    threshold,
)
from cutscene.schemas.checks import CheckResult
from cutscene.schemas.media import MediaInfo
from cutscene.schemas.task import CheckSetEntry

__all__ = ["MP4_CONTAINER", "declared_spans", "top_level_boxes"]

MP4_CONTAINER = "mov,mp4,m4a,3gp,3g2,mj2"
"""ffprobe's format name for ISO base media files (MP4 and QuickTime)."""


def _probe(path: Path) -> MediaInfo:
    return base.probe_file(path)


# ---------------------------------------------------------------- probe facts


@register("container", per_rendition=True)
def check_container(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The file is an MP4 holding the spec's video codec in the spec's pixel format."""
    out = []
    want_codec = str(threshold(ctx, entry, "video_codec"))
    want_pix = str(threshold(ctx, entry, "pix_fmt"))
    wanted = f"mp4 {want_codec} {want_pix}"
    for rid, path in ctx.files.items():
        info = _probe(path)
        video = info.video
        codec = video.codec if video else None
        pix = video.pix_fmt if video else None
        short = _short_container(info.container)
        measured = f"{short} {codec or 'none'} {pix or 'none'}"
        problems = []
        if info.container != MP4_CONTAINER:
            problems.append(f"container {short}")
        if video is None:
            problems.append("no video stream")
        else:
            if codec != want_codec:
                problems.append(f"codec {codec}")
            if pix != want_pix:
                problems.append(f"pixel format {pix}")
        detail = (
            f"MP4 with {codec} in {pix}."
            if not problems
            else f"Found {', '.join(problems)}; the spec asks for an MP4 with {want_codec} in {want_pix}."
        )
        out.append(
            outcome(
                entry, not problems, measured=measured, wanted=wanted, detail=detail, rendition=rid
            )
        )
    return out


def _short_container(name: str) -> str:
    return "mp4" if name == MP4_CONTAINER else name


@register("size", per_rendition=True)
def check_size(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The display size equals the spec rendition of the same id, with no rotation metadata."""
    out = []
    wanted_sizes = {r.id: (r.width, r.height) for r in ctx.spec.renditions}
    for rid, path in ctx.files.items():
        video = _probe(path).video
        if video is None:
            out.append(outcome(entry, False, detail="The file has no video stream.", rendition=rid))
            continue
        size = (video.width, video.height)
        measured = f"{size[0]}x{size[1]}" + (f" rot {video.rotation}" if video.rotation else "")
        if not wanted_sizes:
            want = None
            ok = True
        elif rid in wanted_sizes:
            want = wanted_sizes[rid]
            ok = size == want
        else:
            matches = [s for s in wanted_sizes.values() if s == size]
            want = matches[0] if matches else None
            ok = bool(matches)
        rotation_ok = video.rotation == 0
        wanted = f"{want[0]}x{want[1]}" if want else _sizes_text(wanted_sizes) or "any size"
        if ok and rotation_ok:
            detail = f"Display size {size[0]}x{size[1]} as asked."
        elif not rotation_ok:
            detail = f"The file carries {video.rotation} degree rotation metadata; write the pixels upright with no rotation."
        else:
            detail = f"Display size {size[0]}x{size[1]}; the spec asks for {wanted}."
        out.append(
            outcome(
                entry,
                ok and rotation_ok,
                measured=measured,
                wanted=wanted,
                detail=detail,
                rendition=rid,
            )
        )
    return out


def _sizes_text(sizes: dict[str, tuple[int, int]]) -> str:
    return " or ".join(f"{w}x{h}" for w, h in sizes.values())


@register("fps", per_rendition=True)
def check_fps(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The frame rate is one the spec allows, compared as exact rationals."""
    allowed_raw = threshold(ctx, entry, "fps_allowed") or []
    allowed = [_rate(str(a)) for a in allowed_raw]
    out = []
    for rid, path in ctx.files.items():
        video = _probe(path).video
        fps = video.fps if video else None
        rate = _rate(fps) if fps else None
        ok = rate is not None and (not allowed or rate in allowed)
        wanted = " or ".join(str(a) for a in allowed_raw) or "any"
        detail = (
            f"Frame rate {fps} as allowed."
            if ok
            else f"Frame rate {fps or 'unknown'}; the spec allows {wanted}."
        )
        out.append(outcome(entry, ok, measured=fps, wanted=wanted, detail=detail, rendition=rid))
    return out


def _rate(text: str | None) -> Fraction | None:
    if not text:
        return None
    try:
        num, _, den = str(text).partition("/")
        return Fraction(int(num), int(den or "1"))
    except (ValueError, ZeroDivisionError):
        return None


@register("color_tags", per_rendition=True)
def check_color_tags(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Primaries, transfer and matrix are all tagged with the spec's color (bt709)."""
    want = str(threshold(ctx, entry, "color"))
    out = []
    for rid, path in ctx.files.items():
        video = _probe(path).video
        tags = {
            "primaries": video.color_primaries if video else None,
            "transfer": video.color_transfer if video else None,
            "matrix": video.color_matrix if video else None,
        }
        wrong = {k: v for k, v in tags.items() if v != want}
        ok = video is not None and not wrong
        measured = "/".join(v or "untagged" for v in tags.values())
        if ok:
            detail = f"Primaries, transfer and matrix are tagged {want}."
        else:
            detail = f"Primaries/transfer/matrix are tagged {measured}; tag all three {want}."
        out.append(outcome(entry, ok, measured=measured, wanted=want, detail=detail, rendition=rid))
    return out


def top_level_boxes(path: Path, *, limit: int = 64, config: Config | None = None) -> list[str]:
    """The types of the top-level boxes of an ISO base media file, in file order.

    Reads only box headers (8 or 16 bytes each), so it costs a few reads even
    on a large file. Stops at the first header that does not parse. With
    ``config`` the file is opened through the read roots, never through a
    link swapped in after the check.
    """
    boxes: list[str] = []
    opened = config.open_read(path) if config is not None else path.open("rb")
    with opened as fh:
        size_total = os.fstat(fh.fileno()).st_size
        pos = 0
        while pos + 8 <= size_total and len(boxes) < limit:
            fh.seek(pos)
            head = fh.read(8)
            if len(head) < 8:
                break
            size = int.from_bytes(head[:4], "big")
            kind = head[4:8].decode("latin-1")
            if not kind.isprintable():
                break
            if size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                size = int.from_bytes(ext, "big")
            elif size == 0:
                size = size_total - pos
            if size < 8:
                break
            boxes.append(kind)
            pos += size
    return boxes


@register("faststart", per_rendition=True)
def check_faststart(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The moov box comes before the first mdat box, so playback starts before the download ends."""
    want = bool(threshold(ctx, entry, "faststart"))
    out = []
    for rid, path in ctx.files.items():
        boxes = top_level_boxes(path, config=ctx.config)
        moov = boxes.index("moov") if "moov" in boxes else None
        mdat = boxes.index("mdat") if "mdat" in boxes else None
        first = moov is not None and (mdat is None or moov < mdat)
        measured = "moov first" if first else ("mdat first" if moov is not None else "no moov")
        ok = first or not want
        detail = (
            "The moov box comes before the media data."
            if first
            else "The moov box comes after the media data; encode with -movflags +faststart."
        )
        if not want:
            detail = "The spec does not ask for faststart."
        out.append(
            outcome(
                entry,
                ok,
                measured=measured,
                wanted="moov first" if want else "any",
                detail=detail,
                rendition=rid,
            )
        )
    return out


@register("audio_format", per_rendition=True)
def check_audio_format(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The first audio stream uses the spec's codec at the spec's sample rate."""
    want_codec = str(threshold(ctx, entry, "audio_codec"))
    want_rate = int(threshold(ctx, entry, "audio_sample_rate"))
    wanted = f"{want_codec} {want_rate} Hz"
    out = []
    for rid, path in ctx.files.items():
        audio = _probe(path).audio
        if audio is None:
            out.append(
                outcome(
                    entry,
                    False,
                    measured="no audio",
                    wanted=wanted,
                    detail=f"The file has no audio stream; the spec asks for {wanted}.",
                    rendition=rid,
                )
            )
            continue
        measured = f"{audio.codec} {audio.sample_rate} Hz {audio.channels} ch"
        ok = audio.codec == want_codec and audio.sample_rate == want_rate
        detail = (
            f"Audio is {measured}." if ok else f"Audio is {measured}; the spec asks for {wanted}."
        )
        out.append(
            outcome(entry, ok, measured=measured, wanted=wanted, detail=detail, rendition=rid)
        )
    return out


@register("duration", per_rendition=True)
def check_duration(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The container duration lies between the spec's shortest and longest length."""
    lo = threshold(ctx, entry, "duration_min_s")
    hi = threshold(ctx, entry, "duration_max_s")
    wanted = (
        f"{fmt(lo, 1) if lo is not None else '0'} to {fmt(hi, 1) if hi is not None else 'any'} s"
    )
    out = []
    for rid, path in ctx.files.items():
        dur = _probe(path).duration_s
        ok = dur is not None and (lo is None or dur >= lo) and (hi is None or dur <= hi)
        detail = (
            f"Length {fmt(dur)} s is inside {wanted}."
            if ok
            else f"Length {fmt(dur)} s is outside {wanted}."
        )
        out.append(outcome(entry, ok, measured=dur, wanted=wanted, detail=detail, rendition=rid))
    return out


# ---------------------------------------------------------------- audio


def _no_audio(
    entry: CheckSetEntry, path: Path, rid: str, wanted: object, what: str
) -> CheckResult | None:
    """A failed result when the file has no audio stream to measure, else None."""
    if _probe(path).audio is not None:
        return None
    return outcome(
        entry,
        False,
        measured="no audio",
        wanted=wanted,
        detail=f"The file has no audio stream, so its {what} cannot be measured.",
        rendition=rid,
    )


@register("loudness", per_rendition=True)
def check_loudness(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Integrated loudness (EBU R 128) of the delivered file is within tolerance of the target."""
    target = float(threshold(ctx, entry, "lufs"))
    tol = float(threshold(ctx, entry, "lufs_tolerance"))
    wanted = f"{target:.1f} +/- {tol:.1f} LUFS"
    out = []
    for rid, path in ctx.files.items():
        silent = _no_audio(entry, path, rid, wanted, "loudness")
        if silent is not None:
            out.append(silent)
            continue
        rep = base.measure_loudness(path)
        lufs = rep.integrated_lufs
        ok = lufs is not None and abs(lufs - target) <= tol + 1e-9
        if rep.digital_silence:
            detail = "The audio is digital silence, so it has no loudness."
        elif lufs is None:
            detail = "Integrated loudness could not be measured."
        elif ok:
            detail = f"Integrated loudness {lufs:.1f} LUFS is within {tol:.1f} LU of {target:.1f}."
        else:
            detail = f"Integrated loudness {lufs:.1f} LUFS is {abs(lufs - target):.1f} LU from the {target:.1f} LUFS target."
        out.append(outcome(entry, ok, measured=lufs, wanted=wanted, detail=detail, rendition=rid))
    return out


@register("true_peak", per_rendition=True)
def check_true_peak(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """True peak (4x oversampled) of the delivered file is at or under the ceiling."""
    ceiling = float(threshold(ctx, entry, "true_peak_max_db"))
    wanted = f"<= {ceiling:.1f} dBTP"
    out = []
    for rid, path in ctx.files.items():
        silent = _no_audio(entry, path, rid, wanted, "true peak")
        if silent is not None:
            out.append(silent)
            continue
        rep = base.measure_loudness(path)
        peak = rep.true_peak_db
        if rep.digital_silence:
            ok, detail = True, "The audio is digital silence, so it has no peak."
        elif peak is None:
            ok, detail = False, "True peak could not be measured."
        elif peak <= ceiling + 1e-9:
            ok, detail = True, f"True peak {peak:.1f} dBTP is under the {ceiling:.1f} dBTP ceiling."
        else:
            ok, detail = (
                False,
                f"True peak {peak:.1f} dBTP is {peak - ceiling:.1f} dB over the {ceiling:.1f} dBTP ceiling.",
            )
        out.append(outcome(entry, ok, measured=peak, wanted=wanted, detail=detail, rendition=rid))
    return out


@register("no_clipping", per_rendition=True)
def check_no_clipping(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """No sample at full scale and no flat-topped run, even one a peak meter passes."""
    out = []
    for rid, path in ctx.files.items():
        silent = _no_audio(entry, path, rid, {"full_scale": 0, "flat_tops": 0}, "clipping")
        if silent is not None:
            out.append(silent)
            continue
        rep = base.detect_clipping(path)
        measured = {"full_scale": rep.full_scale_samples, "flat_tops": rep.flat_tops}
        ok = rep.full_scale_samples == 0 and rep.flat_tops == 0
        if ok:
            detail = "No full-scale samples and no flat-topped runs."
        else:
            where = (
                f" (longest {rep.longest_flat_top} samples at {fmt(rep.worst_at_s)} s)"
                if rep.flat_tops
                else ""
            )
            detail = f"{rep.full_scale_samples} full-scale samples and {rep.flat_tops} flat-topped runs{where}."
        out.append(
            outcome(
                entry,
                ok,
                measured=measured,
                wanted={"full_scale": 0, "flat_tops": 0},
                detail=detail,
                rendition=rid,
            )
        )
    return out


# ---------------------------------------------------------------- picture


def declared_spans(ctx: CheckContext, kinds: frozenset[str]) -> list[tuple[float, float]]:
    """Output time spans the edit declares as cards, stills or dips, from the plan or the edit list.

    ``kinds`` holds any of ``card``, ``still`` and ``dip``. With a receipt the
    spans come from its plan; with only an edit list, from ``edl.layout``.
    Without either the list is empty.
    """
    spans: list[tuple[float, float]] = []
    if ctx.receipt is not None:
        plan = ctx.receipt.plan
        fps = _rate(plan.fps) or Fraction(30)
        for seg in plan.segments:
            if seg.kind in kinds:
                spans.append((seg.start_s, seg.end_s))
        if "dip" in kinds:
            for tr in plan.transitions:
                if tr.kind == "dip":
                    spans.append((float(tr.start_frame / fps), float(tr.end_frame / fps)))
        return spans
    if ctx.edl is not None:
        from cutscene.core import edl as edlmod

        lay = edlmod.layout(ctx.edl)
        for sp in lay.spans:
            if sp.kind in kinds:
                spans.append((sp.start_s, sp.end_s))
        if "dip" in kinds:
            for etr in ctx.edl.transitions:
                if etr.kind != "dip":
                    continue
                if etr.into == "end":
                    cut_frame = lay.total_frames
                else:
                    try:
                        cut_frame = lay.span(etr.into).start_frame
                    except KeyError:
                        continue
                before, after = edlmod.transition_frames(etr.duration, lay.fps)
                if etr.into == "end":
                    before, after = before + after, 0
                spans.append(
                    (
                        edlmod.frame_to_seconds(max(cut_frame - before, 0), lay.fps),
                        edlmod.frame_to_seconds(cut_frame + after, lay.fps),
                    )
                )
    return spans


def _longest_outside(
    found: tuple[tuple[float, float], ...], allowed: list[tuple[float, float]]
) -> tuple[float, tuple[float, float] | None]:
    best, where = 0.0, None
    for span in found:
        for piece in subtract_spans(span, allowed):
            length = piece[1] - piece[0]
            if length > best:
                best, where = length, piece
    return best, where


@register("no_black", per_rendition=True)
def check_no_black(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The longest black stretch outside declared cards and dips is at most ``max_black_s``."""
    limit = float(threshold(ctx, entry, "max_black_s"))
    allowed = declared_spans(ctx, frozenset({"card", "dip"}))
    out = []
    for rid, path in ctx.files.items():
        dur = _probe(path).duration_s or 0.0
        events = base.video_events(path, dur)
        longest, where = _longest_outside(events.black, allowed)
        ok = longest <= limit + 1e-6
        detail = (
            f"Longest black stretch outside cards and dips is {longest:.2f} s, limit {limit:.2f} s."
            if ok
            else f"{longest:.2f} s of black from {where[0] if where else 0:.2f} s, over the {limit:.2f} s limit."
        )
        out.append(
            outcome(
                entry,
                ok,
                measured=longest,
                wanted=f"<= {limit:.2f} s",
                detail=detail,
                rendition=rid,
            )
        )
    return out


@register("no_freeze", per_rendition=True)
def check_no_freeze(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The longest frozen stretch outside declared cards and stills is at most ``max_freeze_s``."""
    limit = float(threshold(ctx, entry, "max_freeze_s"))
    allowed = declared_spans(ctx, frozenset({"card", "still", "dip"}))
    out = []
    for rid, path in ctx.files.items():
        dur = _probe(path).duration_s or 0.0
        events = base.video_events(path, dur)
        longest, where = _longest_outside(events.frozen, allowed)
        ok = longest <= limit + 1e-6
        detail = (
            f"Longest frozen stretch outside cards and stills is {longest:.2f} s, limit {limit:.2f} s."
            if ok
            else f"The picture is frozen for {longest:.2f} s from {where[0] if where else 0:.2f} s, over the {limit:.2f} s limit."
        )
        out.append(
            outcome(
                entry,
                ok,
                measured=longest,
                wanted=f"<= {limit:.2f} s",
                detail=detail,
                rendition=rid,
            )
        )
    return out

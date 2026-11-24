"""Content checks: is the cut the edit the agent wrote, and does it sound and read right.

Most of these need to know how the file was made: the receipt (the plan,
provenance, stems), the edit list and the transcripts of the voice sources.
The timing checks (``speech_at_start``, ``cuts_between_words``,
``caption_sync``) take word edges and onsets from the one energy gate,
``cutscene.core.loudness.speech_regions``, state that instrument in
``CheckResult.instrument``, and never use a tolerance tighter than its error.
"""

from __future__ import annotations

import io
import math
import os
import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cutscene.core.checks import base
from cutscene.core.checks.base import (
    ENERGY_GATE,
    CheckContext,
    Skip,
    fmt,
    outcome,
    register,
    threshold,
)
from cutscene.errors import CutsceneError
from cutscene.schemas.checks import CheckResult
from cutscene.schemas.task import CheckSetEntry

if TYPE_CHECKING:
    from cutscene.core.edl import Edl, Layout
    from cutscene.schemas.render import PlacedGraphic, Receipt
    from cutscene.schemas.transcript import TimelineWord

__all__ = [
    "LOGO_MATCH_MIN",
    "PROVENANCE_SAMPLES",
    "cue_spans",
    "first_speech_onset",
    "interior_cuts",
    "logo_match",
    "timeline_beats_for",
    "words_for",
]

PROVENANCE_SAMPLES = 10
"""Output frames the provenance neighbor test samples per rendition."""

NEIGHBOR_MARGIN_DB = 1.0
"""The listed source frame must beat every distinguishable neighbor by this much PSNR."""

SAME_FRAME_DB = 50.0
"""Two reference pictures closer than this PSNR count as the same picture in the neighbor test."""

PROVENANCE_MIN_DB = 18.0
"""A sampled frame of a final render must reconstruct to at least this PSNR against its listed frame.

The neighbor test alone is relative: on a static shot every neighbor is the
same picture, nothing is compared, and a solid red file passed for a gray
render. Measured Nov 24, 2026 on 320x240, 2 s renders made by ``render``
(lowest sampled frame of each): static gray 100 dB, testsrc2 29.6 dB, the
same with an eq grade 30.4 dB, cellauto 42.0 dB, mandelbrot 22.8 dB (the
hardest picture to encode), a card 53.1 dB. Unrelated replacements with the
receipt's hash edited to match measured 3.3 to 6.0 dB (gray to red, testsrc2
to mandelbrot or cellauto, a card to testsrc2). The floor sits 4.8 dB under
the lowest true render and 12 dB over the highest replacement.
"""

PROVENANCE_MIN_DB_DRAFT = 16.0
"""The floor for a draft render, which encodes faster and smaller. Same measurement: lowest true
draft frame 21.6 dB (testsrc2), replacements 3.4 to 6.1 dB."""

ENCODE_SLACK_DB = 6.0
"""How far under its own encode loss a sampled frame may score before it fails the floor.

The fixed floors above were measured on 320x240 renders of ordinary pictures.
A picture with fine detail everywhere (noise, Conway's life, a small draft)
loses more to the encoder: a correct final of full-range noise measured
14.3 dB and one of life 15.7 dB with a grade, under the 18 dB floor. So the
check also measures the loss itself: the listed reference pictures are
encoded at the receipt's own settings and decoded back (``_expected_db``),
and a sample's floor is that PSNR minus this slack when it is lower than the
fixed floor. The stream encode of a render can lose a little more than this
frame-by-frame encode (rate control, a reference frame of another picture),
which the slack covers."""

PROVENANCE_ABS_MIN_DB = 10.0
"""The calibrated floor never goes under this. Two unrelated full-range noise
pictures measure 7.8 dB, and every unrelated replacement measured so far
3.3 to 6.1 dB, so even the hardest picture keeps a margin over a swapped file."""

DETAIL_KEPT_DB = 1.0
"""A delivered frame must match its listed picture this much better than a flat field of that
picture's average color does, or the neighbor test is not run on it.

A draft of fine grain (64x64 gray noise at CRF 30) comes out as a flat field:
it scored 19.4 dB against its listed frame and 19.4 dB for the flat field,
and its neighbors tied within 0.1 dB, so no frame could be told from
another. Such a sample still has to reach its floor; only the comparison
with neighbors, which has nothing to compare, is left out. Ordinary pictures
keep 5 to 30 dB over the flat field (testsrc2 draft 7.7 dB, full-range noise
draft 5.4 dB)."""

_X264_PRESETS = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower",
     "veryslow", "placebo"}
)  # fmt: skip
_X264_PROFILES = frozenset({"baseline", "main", "high"})
_PIX_FMTS = frozenset({"yuv420p", "yuvj420p"})

LOGO_MATCH_MIN = 0.5
"""Lowest normalized cross-correlation of edge images that counts as the logo being there."""

MIX_GATE = "energy gate on 20 ms frames of the delivered mix, 300 to 3400 Hz, floor 15 dB under loud speech"
"""The instrument speech_at_start names when there is no voice stem to measure."""

MIX_FLOOR_BELOW_LOUD_DB = 15.0
"""On a mix, the gate's floor sits this far under the 90th percentile of the non-silent 20 ms frames.

Room sound and background talk under an opening look sit well below the
foreground voice. On a 29 s event deliverable (Nov 24, 2026) the opening room
sound peaked at -31.3 dB (speech band, 20 ms frames) against a 90th
percentile of -13.9 dB; the floor at -28.9 dB put the onset at 1.72 s, where
the first word had been measured by hand at 1.735 s. With the gate's own
floor (12 dB over the quietest tenth, which there was digital silence at the
end) the onset read 0.25 s, inside the room sound.
"""


def mix_floor_db(samples: np.ndarray, sample_rate: int) -> float | None:
    """The gate floor for a whole mix: ``MIX_FLOOR_BELOW_LOUD_DB`` under its loud 20 ms frames."""
    n = max(int(round(0.02 * sample_rate)), 1)
    count = samples.size // n
    if count == 0:
        return None
    frames = samples[: count * n].astype(np.float64).reshape(count, n)
    rms = np.sqrt((frames * frames).mean(axis=1))
    live = rms[rms > 10 ** (-90 / 20)]
    if live.size == 0:
        return None
    return float(20 * np.log10(np.percentile(live, 90))) - MIX_FLOOR_BELOW_LOUD_DB


# ---------------------------------------------------------------- shared helpers


def _number(ctx: CheckContext, entry: CheckSetEntry, field: str, default: float) -> float:
    """A numeric threshold, with ``default`` only when neither the entry nor the spec sets it.

    A threshold of 0 is a value, not a gap: a spec that asks for a 0.0 share
    or 0 dB gets that limit, never the house default.
    """
    value = threshold(ctx, entry, field)
    return float(default if value is None else value)


def _layout(ctx: CheckContext) -> Layout:
    from cutscene.core import edl as edlmod

    assert ctx.edl is not None
    return edlmod.layout(ctx.edl)


def interior_cuts(lay: Layout) -> list[float]:
    """Times of the cuts between segments: every boundary but the first and the last."""
    times = list(lay.cut_times)
    return times[1:-1]


def words_for(ctx: CheckContext) -> list[TimelineWord]:
    """The spoken words on the output timeline, from the voice sources' transcripts.

    Raises :class:`Skip` when a transcript's times came from the recognizer
    alone (``timing`` is ``asr``), which is not good enough for timing checks.
    """
    if ctx.edl is None:
        raise Skip("no edit list, so spoken words cannot be placed on the timeline", hard=False)
    for sid, tr in ctx.transcripts.items():
        if tr.timing == "asr":
            raise Skip(
                f"the transcript of source {sid!r} has recognizer timing only; "
                "timing checks need word edges from the signal"
            )
    if not ctx.transcripts:
        return []
    return base.timeline_words(ctx.edl, ctx.transcripts, _layout(ctx))


def _instrument(ctx: CheckContext) -> tuple[str, float]:
    """The timing instrument and its error for words from the transcripts."""
    timings = {tr.timing for tr in ctx.transcripts.values()}
    err = base.gate_error_s()
    errs = [tr.timing_error_s for tr in ctx.transcripts.values() if tr.timing_error_s is not None]
    if errs:
        err = max(err, max(errs))
    if timings and timings <= {"forced_alignment"}:
        return "forced alignment", err
    if timings and timings <= {"silero_vad"}:
        return "silero VAD", err
    return ENERGY_GATE, err


def cue_spans(edl: Edl) -> list[tuple[float, float, str]]:
    """``(from, to, text)`` of every caption cue, in order."""
    if edl.captions is None:
        return []
    return [(float(c.from_), float(c.to), c.text) for c in edl.captions.cues]


def _rate(text: str) -> Fraction:
    num, _, den = text.partition("/")
    return Fraction(int(num), int(den or "1"))


def _graphics_for(receipt: Receipt, rendition: str) -> list[PlacedGraphic]:
    names = receipt.graphics_renditions
    if len(names) == len(receipt.graphics):
        return [g for g, r in zip(receipt.graphics, names, strict=False) if r == rendition]
    return list(receipt.graphics)


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    diff = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    sel = diff[mask]
    if sel.size == 0:
        return 100.0
    mse = float(sel.mean())
    if mse <= 1e-12:
        return 100.0
    return min(100.0, 10.0 * math.log10(255.0 * 255.0 / mse))


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.shape[0] == height and img.shape[1] == width:
        return img
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((width, height), Image.Resampling.BICUBIC))


# ---------------------------------------------------------------- provenance


@register("provenance", needs=("receipt",), per_rendition=True)
def check_provenance(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Rows equal decoded frames, run without gaps, name real source frames, and pass the neighbor test.

    The receipt's transforms are checked first (:func:`transforms_problem`):
    the reference pictures are rebuilt from them, so a transform that is not
    one cutscene writes fails the check before anything is rebuilt.
    """
    receipt = ctx.receipt
    assert receipt is not None
    prov = base.out_path(ctx, receipt.provenance)
    if prov is None:
        raise Skip(f"provenance file {Path(receipt.provenance).name} is not in the render's folder")
    bad_transforms = transforms_problem(ctx)
    if bad_transforms is not None:
        return [
            outcome(
                entry,
                False,
                detail=f"The receipt cannot be trusted to rebuild the picture: {bad_transforms}.",
                rendition=rid,
                hard=True,
            )
            for rid in ctx.files
        ]
    ctx.config.recheck(prov)
    src_frames = {s.id: s.frames for s in receipt.sources}
    segment_ids = {s.id for s in receipt.plan.segments}
    trans_frames: set[int] = set()
    for tr in receipt.plan.transitions:
        trans_frames.update(range(tr.start_frame, tr.end_frame))
    out = []
    for rid, path in ctx.files.items():
        rows = base.read_provenance(prov, rendition=rid)
        frames = base.count_frames(path)
        gaps = sum(1 for i, row in enumerate(rows) if row.out_frame != i)
        bad = 0
        for row in rows:
            for ref in row.sources:
                if ref.source_id in src_frames:
                    count = src_frames[ref.source_id]
                    if count is not None and ref.frame >= count:
                        bad += 1
                elif ref.source_id not in segment_ids:
                    bad += 1
        backwards = _backward_steps(rows, receipt)
        problems = []
        if len(rows) != frames:
            problems.append(f"{len(rows)} rows for {frames} decoded frames")
        if gaps:
            problems.append(f"{gaps} rows out of sequence")
        if bad:
            problems.append(f"{bad} source frames that do not exist")
        if backwards:
            problems.append(f"{backwards} source frames that step backwards inside a segment")
        neighbor: dict[str, Any] = {"passed": 0, "sampled": 0, "low_db": None}
        if not problems:
            neighbor = _neighbor_test(ctx, receipt, rid, path, rows, trans_frames)
            if neighbor["sampled"] == 0:
                neighbor = _segment_test(ctx, receipt, rid, path, rows)
            if neighbor["sampled"] == 0:
                raise Skip(
                    "no output frame could be compared with its listed picture, "
                    "so the file is not shown to be the render",
                    hard=True,
                )
            if neighbor["passed"] < neighbor["sampled"]:
                floor = _floor_db(receipt)
                problems.append(
                    f"{neighbor['sampled'] - neighbor['passed']} of {neighbor['sampled']} sampled frames "
                    f"do not show their listed source frame (lowest {fmt(neighbor['low_db'], 1)} dB "
                    f"against a {floor:.0f} dB floor, or a neighbor matches better)"
                )
        measured = {
            "rows": len(rows),
            "frames": frames,
            "neighbor": f"{neighbor['passed']}/{neighbor['sampled']}",
            "low_db": neighbor["low_db"],
        }
        detail = (
            f"{len(rows)} rows match {frames} frames and {neighbor['passed']} of "
            f"{neighbor['sampled']} sampled frames show their listed source frame."
            if not problems
            else "Provenance disagrees with the file: " + "; ".join(problems) + "."
        )
        out.append(
            outcome(
                entry,
                not problems,
                measured=measured,
                wanted=f"rows = frames, listed frame >= {_floor_db(receipt):.0f} dB "
                "(or its encode loss - 6 dB) and no neighbor better",
                detail=detail,
                rendition=rid,
            )
        )
    return out


def _backward_steps(rows: Sequence[Any], receipt: Receipt) -> int:
    """Clip rows whose source frame is lower than the previous row's inside one segment."""
    steps = 0
    for seg in receipt.plan.segments:
        if seg.kind != "clip":
            continue
        last: int | None = None
        for row in rows[seg.start_frame : seg.end_frame]:
            if row.kind != "clip" or len(row.sources) != 1:
                last = None
                continue
            ref = row.sources[0]
            if ref.source_id != seg.source_id:
                last = None
                continue
            if last is not None and ref.frame < last:
                steps += 1
            last = ref.frame
    return steps


def _floor_db(receipt: Receipt) -> float:
    return PROVENANCE_MIN_DB_DRAFT if receipt.draft else PROVENANCE_MIN_DB


def _expected_db(
    receipt: Receipt, refs: dict[int, np.ndarray], width: int, height: int
) -> dict[int, float]:
    """PSNR each reference picture keeps after an encode at the receipt's settings, by output frame.

    The pictures are encoded as one short H.264 stream on a pipe and decoded
    back on a pipe, so nothing is written. The settings come from the receipt,
    a file in the output folder, so each must be a value cutscene itself
    writes (a known preset, profile and pixel format, a CRF from 0 to 51);
    anything else, odd sizes, or a failed encode give no calibration (an empty
    answer) and the fixed floor applies.
    """
    from cutscene.core import ffmpeg as ff

    enc = receipt.encode
    if (
        not refs
        or width % 2
        or height % 2
        or enc.video_codec != "libx264"
        or enc.preset not in _X264_PRESETS
        or enc.profile not in _X264_PROFILES
        or enc.pix_fmt not in _PIX_FMTS
        or not 0 <= int(enc.crf) <= 51
    ):
        return {}
    order = sorted(refs)
    raw = b"".join(np.ascontiguousarray(refs[i], dtype=np.uint8).tobytes() for i in order)
    try:
        stream = ff.run_ffmpeg(
            [
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "30",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-preset",
                enc.preset,
                "-crf",
                str(int(enc.crf)),
                "-profile:v",
                enc.profile,
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-f",
                "h264",
                "pipe:1",
            ],
            stdin=raw,
            timeout_s=120.0,
        ).stdout
        back = ff.run_ffmpeg(
            ["-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdin=stream,
            timeout_s=120.0,
        ).stdout
    except CutsceneError:
        return {}
    size = width * height * 3
    if len(back) < size * len(order):
        return {}
    mask = np.ones((height, width), dtype=bool)
    out: dict[int, float] = {}
    for n, i in enumerate(order):
        decoded = np.frombuffer(back[n * size : (n + 1) * size], dtype=np.uint8)
        out[i] = _psnr(decoded.reshape(height, width, 3), refs[i], mask)
    return out


def _flat_psnr(picture: np.ndarray, mask: np.ndarray) -> float:
    """PSNR of ``picture`` against a flat field of its own average color over ``mask``."""
    pixels = picture[mask] if picture.ndim == 3 else picture[mask][:, None]
    if pixels.size == 0:
        return 100.0
    flat = np.broadcast_to(pixels.mean(axis=0), picture.shape)
    return _psnr(picture, flat, mask)


def _sample_floor(receipt: Receipt, expected: float | None) -> float:
    """The floor one sample must reach: the fixed floor, lowered to its own encode loss minus the slack."""
    floor = _floor_db(receipt)
    if expected is None:
        return floor
    return max(PROVENANCE_ABS_MIN_DB, min(floor, expected - ENCODE_SLACK_DB))


def _mask_for(graphics: Sequence[PlacedGraphic], i: int, width: int, height: int) -> np.ndarray:
    """Pixels the picture comparison uses: everything outside the graphics drawn on frame ``i``."""
    mask = np.ones((height, width), dtype=bool)
    for g in graphics:
        if g.start_frame <= i < g.end_frame:
            mask[max(g.y, 0) : max(g.y + g.h, 0), max(g.x, 0) : max(g.x + g.w, 0)] = False
    return mask


def _out_size(receipt: Receipt, rid: str, path: Path) -> tuple[int, int]:
    out_info = next((o for o in receipt.outputs if o.rendition == rid), None)
    video = base.probe_file(path).video
    width = out_info.width if out_info else (video.width if video else 0)
    height = out_info.height if out_info else (video.height if video else 0)
    return width, height


def _neighbor_test(
    ctx: CheckContext,
    receipt: Receipt,
    rid: str,
    path: Path,
    rows: Sequence[Any],
    trans_frames: set[int],
) -> dict[str, Any]:
    """PSNR of sampled delivered frames against the listed source frame and its neighbors.

    A sample passes when it reconstructs to at least its floor against its
    listed frame (:data:`PROVENANCE_MIN_DB`, lowered to the picture's own
    encode loss minus :data:`ENCODE_SLACK_DB` for pictures the encoder cannot
    keep) and no neighbor shows it better (:func:`_shows_listed`). ``low_db``
    is the lowest listed PSNR seen.
    """
    from cutscene.core import ffmpeg as ff

    width, height = _out_size(receipt, rid, path)
    if width <= 0 or height <= 0:
        return {"passed": 0, "sampled": 0, "low_db": None}
    known = {s.id for s in receipt.sources}

    def _single(i: int) -> str | None:
        row = rows[i]
        if row.kind != "clip" or len(row.sources) != 1 or i in trans_frames:
            return None
        sid = row.sources[0].source_id
        return sid if sid in known else None

    # A frame counts only when the frame before it shows the same source, so the
    # difference that ranks it is motion inside a shot, not a cut: at a cut the
    # output changes completely while the source's own neighbors can be nearly
    # identical (a slow 59.94 fps shot), and the test cannot tell them apart.
    candidates = {
        i for i in range(1, len(rows)) if _single(i) is not None and _single(i - 1) == _single(i)
    }
    if not candidates:
        return {"passed": 0, "sampled": 0, "low_db": None}
    sw = 64
    sh = max(2, int(round(height * sw / width / 2)) * 2)
    diffs: dict[int, float] = {}
    prev: np.ndarray | None = None
    for i, buf in enumerate(ff.iter_raw_frames(path, sw, sh, pix_fmt="gray")):
        cur = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
        if prev is not None and i in candidates:
            diffs[i] = float(np.abs(cur - prev).mean())
        prev = cur
    ranked = sorted(diffs, key=lambda i: (-diffs[i], i))[:PROVENANCE_SAMPLES]
    if not ranked:
        ranked = sorted(candidates)[:PROVENANCE_SAMPLES]
    delivered = base.decode_frames(path, ranked, width, height)
    frame_counts = {s.id: s.frames for s in receipt.sources}
    graphics = _graphics_for(receipt, rid)
    listed_refs = {
        i: _resize(
            base.reference_frame(
                receipt, rid, i, config=ctx.config, source_frame=rows[i].sources[0].frame
            ),
            width,
            height,
        )
        for i in ranked
        if i in delivered
    }
    expected = _expected_db(receipt, listed_refs, width, height)
    passed = 0
    low: float | None = None
    for i in ranked:
        img = delivered.get(i)
        if img is None:
            continue
        ref = rows[i].sources[0]
        mask = _mask_for(graphics, i, width, height)
        last = (frame_counts.get(ref.source_id) or ref.frame + 3) - 1
        listed_ref = listed_refs[i]
        floor = _sample_floor(receipt, expected.get(i))
        listed_psnr = _psnr(img, listed_ref, mask)
        low = listed_psnr if low is None else min(low, listed_psnr)
        neighbors: list[tuple[float, float]] = []
        for k in range(ref.frame - 2, ref.frame + 3):
            if k == ref.frame or k < 0 or k > last:
                continue
            other = _resize(
                base.reference_frame(receipt, rid, i, config=ctx.config, source_frame=k),
                width,
                height,
            )
            apart = _psnr(other, listed_ref, mask)
            if apart >= SAME_FRAME_DB:
                continue
            neighbors.append((_psnr(img, other, mask), apart))
        if listed_psnr < floor:
            continue
        if listed_psnr - _flat_psnr(listed_ref, mask) < DETAIL_KEPT_DB:
            # The encode kept no detail of the picture, only its color: the
            # neighbors cannot be told apart, so the floor alone decides.
            passed += 1
        elif _shows_listed(listed_psnr, neighbors):
            passed += 1
    return {"passed": passed, "sampled": len(ranked), "low_db": low}


def _shows_listed(listed: float, neighbors: Sequence[tuple[float, float]]) -> bool:
    """Whether a delivered frame shows its listed source frame rather than a neighbor.

    ``listed`` is the delivered frame's PSNR against the listed frame;
    ``neighbors`` holds, for each neighbor, the delivered frame's PSNR against
    it and the neighbor's PSNR against the listed frame (``apart``).

    A neighbor that differs from the listed frame by more than the encode
    does (``apart`` under ``listed``) can be told apart from it, and the
    frame fails when that neighbor matches at least as well: a frame shifted
    by one sits on its neighbor, which then scores the encode's own PSNR.
    A neighbor closer to the listed frame than the encode error is
    (``apart`` at or over ``listed``) cannot be told apart at this quality:
    PSNR then leans toward whichever picture has less fine detail, which a
    slow zoom or a small draft blurred by the encoder makes one or two frames
    early (a correct 64x64 mandelbrot draft scored 0.66 dB better on the
    frame two before), so such a neighbor fails the frame only when it leads
    by :data:`NEIGHBOR_MARGIN_DB`.
    """
    for score, apart in neighbors:
        if apart < listed:
            if score >= listed:
                return False
        elif score >= listed + NEIGHBOR_MARGIN_DB:
            return False
    return True


def _segment_test(
    ctx: CheckContext, receipt: Receipt, rid: str, path: Path, rows: Sequence[Any]
) -> dict[str, Any]:
    """The first, middle and last frame of every segment against its rebuilt picture, on the floor alone.

    For renders the neighbor test cannot sample: cards, stills, one-frame
    shots and frames inside transitions. A frame passes when it reconstructs
    to at least the floor against the picture its provenance row lists.
    """
    width, height = _out_size(receipt, rid, path)
    if width <= 0 or height <= 0 or not rows:
        return {"passed": 0, "sampled": 0, "low_db": None}
    picks: list[int] = []
    for seg in receipt.plan.segments:
        end = min(seg.end_frame, len(rows))
        if end <= seg.start_frame:
            continue
        for i in (seg.start_frame, (seg.start_frame + end - 1) // 2, end - 1):
            if i not in picks:
                picks.append(i)
    if not picks:
        picks = sorted({0, (len(rows) - 1) // 2, len(rows) - 1})
    delivered = base.decode_frames(path, picks, width, height)
    graphics = _graphics_for(receipt, rid)
    refs: dict[int, np.ndarray] = {}
    for i in picks:
        if i not in delivered:
            continue
        try:
            listed = base.reference_frame(receipt, rid, i, config=ctx.config, source_frame=None)
        except CutsceneError as exc:
            raise Skip(
                f"the picture of frame {i} could not be rebuilt: {exc.message[:160]}", hard=True
            ) from None
        refs[i] = _resize(listed, width, height)
    expected = _expected_db(receipt, refs, width, height)
    passed = 0
    low: float | None = None
    for i, ref_img in refs.items():
        value = _psnr(delivered[i], ref_img, _mask_for(graphics, i, width, height))
        low = value if low is None else min(low, value)
        if value >= _sample_floor(receipt, expected.get(i)):
            passed += 1
    return {"passed": passed, "sampled": len(picks), "low_db": low}


# ---------------------------------------------------------------- the receipt's transforms

_PLAIN_VALUE = re.compile(r"^[A-Za-z0-9_./+-]{1,64}$")
"""Transform values that reach an ffmpeg filter as words (route, matrix, range, fps, scaler)."""

LEAF_KINDS = frozenset({"clip", "still", "card"})
"""The kinds of picture a transform without an op makes."""


def _filter_key(text: str) -> tuple[str, tuple[str, ...]]:
    """A filter string as its name and its sorted ``option=value`` parts.

    The edl.json copy beside the receipt is canonical JSON, whose keys are
    sorted, so a look's options come back in another order than the render
    wrote them; the same options in any order are the same filter.
    """
    name, _, options = text.partition("=")
    parts = re.split(r"(?<!\\):", options) if options else []
    return name, tuple(sorted(parts))


def transforms_problem(ctx: CheckContext) -> str | None:
    """Why the receipt's transforms cannot be used to rebuild reference pictures, or None.

    ``reference_frame`` (M5) rebuilds each picture from the receipt's
    transform table, and parts of it reach ffmpeg filter graphs. A receipt is
    a file in the output folder, and an edited one must not run filters
    cutscene never wrote (a ``curves=plot=<file>`` writes a file). So every
    word that reaches a filter must be a plain word, and every grade must be
    exactly the filters ``looks.look_filters`` makes for that look of the
    edit list. The edit list is used only when its sha256 is the receipt's
    (otherwise ``ctx.edl`` is None and no grade can be confirmed). A card
    picture that has to be drawn again must be inside the write roots, so
    rebuilding it never writes into a footage folder.
    """
    receipt = ctx.receipt
    assert receipt is not None
    expected: dict[str, list[str] | None] = {}

    def grade_of(look_id: object) -> list[str] | None:
        if not isinstance(look_id, str) or ctx.edl is None:
            return None
        if look_id not in expected:
            look = ctx.edl.looks.get(look_id)
            try:
                expected[look_id] = (
                    base.look_filters(look, ctx.config, ctx.pack) if look is not None else None
                )
            except CutsceneError:
                expected[look_id] = None
        return expected[look_id]

    for tid, t in receipt.transforms.items():
        if t.get("op") is not None:
            color = t.get("color")
            if color is not None and not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(color)):
                return f"transform {tid} has a color that is not #RRGGBB"
            continue
        if t.get("kind") not in LEAF_KINDS:
            return f"transform {tid} has an unknown kind"
        for key in ("route", "matrix", "range", "fps", "scaler"):
            value = t.get(key)
            if value is not None and not (isinstance(value, str) and _PLAIN_VALUE.match(value)):
                return f"transform {tid} has a {key} that is not a plain word"
        filters = t.get("look_filters") or []
        if filters:
            want = grade_of(t.get("look"))
            if want is None or sorted(_filter_key(str(f)) for f in filters) != sorted(
                _filter_key(f) for f in want
            ):
                return (
                    f"transform {tid} lists a grade that is not what the edit's look "
                    f"{str(t.get('look'))[:40]!r} makes"
                )
        if t.get("kind") == "card":
            card = str(t.get("file", ""))
            if not ctx.config.can_read(card) or not (
                os.path.exists(ctx.config.base_dir / card) or ctx.config.can_write(card)
            ):
                return f"transform {tid} names a card picture outside the output folder"
    return None


# ---------------------------------------------------------------- edit list against the render


@register("edl_matches_render", needs=("edl",), per_rendition=True)
def check_edl_matches_render(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Duration and cut points of each file against ``edl.layout``.

    Rendered by cutscene: frame count within one frame, cut frames equal to the
    plan's, and ``edl.json`` is the edit the receipt rendered. Rendered by an
    agent: duration within ``max(0.75 s, 5%)`` and every cut found by ffmpeg's
    ``scdet`` within that tolerance.
    """
    from cutscene.core import edl as edlmod

    assert ctx.edl is not None
    lay = _layout(ctx)
    out = []
    if ctx.receipt is not None:
        receipt = ctx.receipt
        same_edit = edlmod.edl_sha256(ctx.edl) == receipt.edl_sha256
        for rid, path in ctx.files.items():
            frames = base.count_frames(path)
            off = abs(frames - lay.total_frames)
            cuts_off = sum(
                1
                for a, b in zip(receipt.plan.cut_frames, lay.cut_frames, strict=False)
                if abs(a - b) > 1
            ) + abs(len(receipt.plan.cut_frames) - len(lay.cut_frames))
            ok = same_edit and off <= 1 and cuts_off == 0
            if not same_edit:
                detail = "edl.json is not the edit the receipt rendered (its sha256 differs)."
            elif off > 1:
                detail = f"The file has {frames} frames; the edit lays out {lay.total_frames}."
            elif cuts_off:
                detail = f"{cuts_off} cut frames differ between the plan and the edit."
            else:
                detail = f"{frames} frames and {max(len(lay.cut_frames) - 2, 0)} cuts match the edit within one frame."
            out.append(
                outcome(
                    entry,
                    ok,
                    measured={"frames": frames, "planned": lay.total_frames, "cuts_off": cuts_off},
                    wanted="within 1 frame",
                    detail=detail,
                    rendition=rid,
                )
            )
        return out
    tol = max(0.75, 0.05 * lay.duration_s)
    cuts = interior_cuts(lay)
    for rid, path in ctx.files.items():
        dur = base.probe_file(path).duration_s or 0.0
        found = _scene_changes(path)
        matched = sum(1 for c in cuts if any(abs(c - f) <= tol for f in found))
        ok = abs(dur - lay.duration_s) <= tol and matched == len(cuts)
        detail = (
            f"Length {dur:.2f} s and {matched} of {len(cuts)} cuts are within {tol:.2f} s of the edit."
            if ok
            else f"Length {dur:.2f} s against {lay.duration_s:.2f} s; {matched} of {len(cuts)} cuts found within {tol:.2f} s."
        )
        out.append(
            outcome(
                entry,
                ok,
                measured={"duration_s": dur, "cuts": f"{matched}/{len(cuts)}"},
                wanted=f"within {tol:.2f} s",
                detail=detail,
                rendition=rid,
            )
        )
    return out


def _scene_changes(path: Path) -> list[float]:
    """Times ffmpeg's scdet marks as scene changes (score over 6 of 100)."""
    from cutscene.core import ffmpeg as ff

    with ff.opened(path) as arg:
        res = ff.run_ffmpeg(
            [
                "-i",
                arg,
                "-map",
                "0:v:0",
                "-vf",
                "scale=320:-2,scdet=threshold=6",
                "-an",
                "-f",
                "null",
                "-",
            ],
            quiet=False,
            timeout_s=1800.0,
        )
    return [float(x) for x in re.findall(r"lavfi\.scd\.time:\s*([0-9.]+)", res.stderr)]


# ---------------------------------------------------------------- speech timing


def _bandpass(
    samples: np.ndarray, sample_rate: int, lo: float = 300.0, hi: float = 3400.0
) -> np.ndarray:
    """Weight 300 to 3400 Hz, the telephone speech band, so a music bed or a rumble weighs less in the gate.

    The response is a second-order Butterworth magnitude at each edge, applied
    with no phase shift. Its smooth edges keep the filter's ringing short, so
    a loud phrase does not leak energy into the quiet seconds before it.
    """
    if samples.size == 0:
        return samples
    spec = np.fft.rfft(samples.astype(np.float64))
    freqs = np.fft.rfftfreq(samples.size, 1.0 / sample_rate)
    with np.errstate(divide="ignore"):
        low_cut = 1.0 / np.sqrt(1.0 + (lo / np.maximum(freqs, 1e-9)) ** 4)
    high_cut = 1.0 / np.sqrt(1.0 + (freqs / hi) ** 4)
    return np.fft.irfft(spec * low_cut * high_cut, n=samples.size).astype(np.float32)


def first_speech_onset(
    regions: Sequence[tuple[float, float]], first_word_s: float | None
) -> float | None:
    """The onset of the first speech region that belongs to the first word.

    Without a word time it is the first region's start. With one, regions that
    end more than 0.3 s before the word are noise before it (a breath, a
    knock) and are passed over; the onset is never later than the region the
    word starts in.
    """
    if not regions:
        return None
    if first_word_s is None:
        return regions[0][0]
    for start, end in regions:
        if end >= first_word_s - 0.3:
            return start
    return regions[0][0]


@register("speech_at_start", needs=("stems", "transcript"))
def check_speech_at_start(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The first speech onset, from the signal, falls within ``speech_at_start_max_s`` of frame 0.

    With a receipt the onset is measured on ``stems/voice.wav``. Files that
    came without a receipt are measured on their own mix, band-limited to the
    speech band, and the result is soft, because a music bed can open the gate.
    """
    limit_raw = _number(ctx, entry, "speech_at_start_max_s", 0.15)
    err = base.gate_error_s()
    if ctx.receipt is None:
        out = []
        limit = max(limit_raw, err)
        for rid, path in ctx.files.items():
            if base.probe_file(path).audio is None:
                out.append(
                    outcome(
                        entry,
                        False,
                        measured=None,
                        wanted=f"<= {limit:.2f} s",
                        detail="The file has no audio stream, so the cut does not open on a word.",
                        rendition=rid,
                        hard=False,
                    )
                )
                continue
            sr = 16000
            samples = _bandpass(base.decode_mono(path, sample_rate=sr), sr)
            floor = mix_floor_db(samples, sr)
            regions = base.speech_regions(samples, sr, floor_db=floor) if floor is not None else []
            onset = first_speech_onset(regions, None)
            ok = onset is not None and onset <= limit + 1e-9
            out.append(
                outcome(
                    entry,
                    ok,
                    measured=onset,
                    wanted=f"<= {limit:.2f} s",
                    detail=_onset_detail(onset, limit),
                    rendition=rid,
                    instrument=MIX_GATE,
                    instrument_error_s=err,
                    hard=False,
                )
            )
        return out
    voice = base.stem_path(ctx, "voice")
    if voice is None:
        raise Skip("the receipt lists no voice stem")
    words = words_for(ctx) if ctx.edl is not None else []
    first_word = min((w.start for w in words), default=None)
    limit = max(limit_raw, err)
    samples = base.decode_mono(voice)
    onset = first_speech_onset(base.speech_regions(samples, 48000), first_word)
    ok = onset is not None and onset <= limit + 1e-9
    return [
        outcome(
            entry,
            ok,
            measured=onset,
            wanted=f"<= {limit:.2f} s",
            detail=_onset_detail(onset, limit),
            instrument=ENERGY_GATE,
            instrument_error_s=err,
        )
    ]


def _onset_detail(onset: float | None, limit: float) -> str:
    if onset is None:
        return "No speech was found, so the cut does not open on a word."
    if onset <= limit + 1e-9:
        return f"Speech starts {onset:.2f} s after frame 0, within {limit:.2f} s."
    return (
        f"Speech starts {onset:.2f} s after frame 0; open on the first word, within {limit:.2f} s."
    )


@register("cuts_between_words", needs=("edl", "transcript"))
def check_cuts_between_words(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Every cut sits at least ``word_edge_clearance_s`` from every word edge of the timeline words."""
    words = words_for(ctx)
    instrument, err = _instrument(ctx)
    clearance = max(float(threshold(ctx, entry, "word_edge_clearance_s")), err)
    cuts = interior_cuts(_layout(ctx))
    worst: tuple[float, int, str] | None = None
    touched: set[int] = set()
    for k, cut in enumerate(cuts, start=1):
        for w in words:
            if w.start - clearance < cut < w.end + clearance:
                touched.add(k)
                dist = min(abs(cut - w.start), abs(cut - w.end))
                if w.start < cut < w.end:
                    dist = -dist
                if worst is None or dist < worst[0]:
                    worst = (dist, k, w.shown)
    for w in words:
        if w.clipped and cuts:
            k = min(
                range(len(cuts)), key=lambda i: min(abs(cuts[i] - w.start), abs(cuts[i] - w.end))
            )
            touched.add(k + 1)
            if worst is None or worst[0] > 0:
                worst = (0.0, k + 1, w.shown)
    hits = len(touched)
    ok = hits == 0
    if ok:
        detail = f"All {len(cuts)} cuts are at least {clearance:.3f} s from every word edge."
    else:
        assert worst is not None
        where = "inside" if worst[0] <= 0 else f"{worst[0]:.3f} s from"
        detail = f"{hits} of {len(cuts)} cuts touch a word; cut {worst[1]} is {where} the word '{worst[2]}'."
    return [
        outcome(
            entry,
            ok,
            measured={"cuts_in_words": hits, "cuts": len(cuts)},
            wanted=f">= {clearance:.3f} s from word edges",
            detail=detail,
            instrument=instrument,
            instrument_error_s=err,
        )
    ]


# ---------------------------------------------------------------- captions


def _contained(word: TimelineWord, tokens: set[str]) -> bool:
    """True when every token of the word, as shown or as heard, is in the cue's tokens."""
    for text in (word.shown, word.word):
        toks = base.words_of(text)
        if toks and all(t in tokens for t in toks):
            return True
    return False


@register("caption_coverage", needs=("edl", "transcript"))
def check_caption_coverage(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Share of spoken words that fall inside a cue whose text contains them."""
    assert ctx.edl is not None
    words = words_for(ctx)
    want = _number(ctx, entry, "caption_coverage_min", 1.0)
    cues = [(a, b, set(base.words_of(t))) for a, b, t in cue_spans(ctx.edl)]
    if not words:
        return [
            outcome(
                entry,
                True,
                measured=None,
                wanted=f">= {want:.2f}",
                detail="No spoken words reach the timeline, so there is nothing to caption.",
            )
        ]
    covered = 0
    first_miss: TimelineWord | None = None
    for w in words:
        mid = (w.start + w.end) / 2.0
        if any(a <= mid <= b and _contained(w, toks) for a, b, toks in cues):
            covered += 1
        elif first_miss is None:
            first_miss = w
    share = covered / len(words)
    ok = share >= want - 1e-9
    detail = (
        f"{covered} of {len(words)} spoken words sit inside a cue that shows them."
        if ok
        else f"{covered} of {len(words)} spoken words are captioned; the first missing is "
        f"'{first_miss.shown if first_miss else ''}' at {fmt(first_miss.start if first_miss else None)} s."
    )
    return [
        outcome(
            entry,
            ok,
            measured=round(share, 3),
            wanted=f">= {want:.2f}",
            detail=detail,
        )
    ]


ONSET_SLACK_S = 0.02
"""A region start this far before the previous word's end still counts as the next word's onset."""

ONSET_MIN_PAUSE_S = 0.08
"""A word this close after the previous word's end has no onset of its own to measure on the voice stem."""


def _refine_onsets(
    ctx: CheckContext,
    times: Sequence[float],
    floors: Sequence[float] | None = None,
    ceilings: Sequence[float] | None = None,
) -> tuple[list[float], bool]:
    """Move word onsets to the nearest speech-region start on the voice stem within 0.25 s.

    ``floors`` holds, for each onset, the end of the spoken word before it. A
    region start before that end belongs to the earlier word (a cue that starts
    mid-phrase sits inside one region), so the onset keeps its transcript time.
    ``ceilings`` holds each word's own end: a region start after it belongs to
    the next word. A word that follows the previous one with less than
    ``ONSET_MIN_PAUSE_S`` between them has no onset of its own on the signal
    (the gate merges them into one region), so it keeps its transcript time.
    """
    voice = base.stem_path(ctx, "voice")
    if voice is None:
        return list(times), False
    regions = base.speech_regions(base.decode_mono(voice), 48000)
    starts = [a for a, _ in regions]
    out = []
    for k, t in enumerate(times):
        floor = floors[k] if floors is not None else float("-inf")
        ceiling = ceilings[k] if ceilings is not None else float("inf")
        if t - floor < ONSET_MIN_PAUSE_S:
            out.append(t)
            continue
        mine = [s for s in starts if floor - ONSET_SLACK_S <= s <= ceiling + ONSET_SLACK_S]
        near = min(mine, key=lambda s: abs(s - t), default=None)
        out.append(near if near is not None and abs(near - t) <= 0.25 else t)
    return out, True


def _cue_first_word(
    words: Sequence[TimelineWord], start: float, end: float, text: str
) -> TimelineWord | None:
    """The spoken word a cue's text starts with: the one nearest the cue's start, from 1 s before it to its end.

    Without such a word, the first spoken word inside the cue that its text holds.
    """
    tokens = base.words_of(text)
    if not tokens:
        return None
    first = tokens[0]
    near = [
        w
        for w in words
        if start - 1.0 <= w.start <= end and (base.words_of(w.shown) or [""])[0] == first
    ]
    if near:
        return min(near, key=lambda w: abs(w.start - start))
    toks = set(tokens)
    inside = [w for w in words if start <= (w.start + w.end) / 2.0 <= end and _contained(w, toks)]
    return min(inside, key=lambda w: w.start) if inside else None


@register("caption_sync", needs=("edl", "transcript"))
def check_caption_sync(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Every cue starts within ``caption_sync_max_s`` of the onset of its first word."""
    assert ctx.edl is not None
    words = words_for(ctx)
    instrument, err = _instrument(ctx)
    limit = max(float(threshold(ctx, entry, "caption_sync_max_s")), err)
    cues = cue_spans(ctx.edl)
    pairs: list[tuple[int, float, float]] = []
    floors: list[float] = []
    ceilings: list[float] = []
    for idx, (a, b, text) in enumerate(cues):
        word = _cue_first_word(words, a, b, text)
        if word is not None:
            pairs.append((idx, a, word.start))
            before = [w.end for w in words if w.start < word.start]
            floors.append(max(before) if before else float("-inf"))
            ceilings.append(word.end)
    onsets, refined = _refine_onsets(ctx, [p[2] for p in pairs], floors, ceilings)
    if refined:
        instrument = ENERGY_GATE
    offsets = [(idx, a - t) for (idx, a, _), t in zip(pairs, onsets, strict=False)]
    worst = max(offsets, key=lambda x: abs(x[1]), default=None)
    ok = worst is None or abs(worst[1]) <= limit + 1e-9
    if worst is None:
        detail = "No cue holds a spoken word, so there is nothing to time."
    elif ok:
        detail = f"{len(offsets)} cues start within {limit:.3f} s of their first word; worst {abs(worst[1]):.3f} s."
    else:
        side = "before" if worst[1] < 0 else "after"
        detail = f"Cue {worst[0]} starts {abs(worst[1]):.3f} s {side} its first word; the limit is {limit:.3f} s."
    return [
        outcome(
            entry,
            ok,
            measured=abs(worst[1]) if worst else None,
            wanted=f"<= {limit:.3f} s",
            detail=detail,
            instrument=instrument,
            instrument_error_s=err,
        )
    ]


@register("caption_layout", needs=("edl",), per_rendition=True)
def check_caption_layout(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Lines per cue and characters per line within the style's limits, and the block inside the safe area."""
    edl = ctx.edl
    assert edl is not None
    if edl.captions is None or not edl.captions.cues:
        return [
            outcome(entry, True, detail="The edit has no captions.", rendition=rid)
            for rid in ctx.files
        ]
    style = base.resolve_style(edl.captions.style, ctx.pack)
    max_chars = int(entry.params.get("max_chars_per_line", style.max_chars_per_line))
    max_lines = int(entry.params.get("max_lines", style.max_lines))
    text_problems: list[str] = []
    for idx, cue in enumerate(edl.captions.cues):
        lines = base.wrap_lines(cue.text, max_chars, max_lines)
        if len(lines) > max_lines:
            text_problems.append(f"cue {idx} needs {len(lines)} lines")
        long = max((len(line) for line in lines), default=0)
        if long > max_chars:
            text_problems.append(f"cue {idx} has a {long}-character line")
    out = []
    for rid in ctx.files:
        problems = list(text_problems)
        placed = 0
        if ctx.receipt is not None:
            try:
                rendition = edl.rendition(rid)
            except KeyError:
                rendition = None
            box = _safe_box(ctx, rendition) if rendition is not None else None
            for g in _graphics_for(ctx.receipt, rid):
                if g.role != "caption":
                    continue
                placed += 1
                if len(g.lines) > max_lines:
                    problems.append(f"{g.ref} is drawn on {len(g.lines)} lines")
                if any(len(line) > max_chars for line in g.lines):
                    problems.append(f"{g.ref} draws a line over {max_chars} characters")
                if box is not None:
                    left, top, right, bottom = box
                    if (
                        g.x < left - 1
                        or g.y < top - 1
                        or g.x + g.w > right + 1
                        or g.y + g.h > bottom + 1
                    ):
                        problems.append(f"{g.ref} leaves the safe area")
        ok = not problems
        detail = (
            f"{len(edl.captions.cues)} cues fit {max_lines} lines of {max_chars} characters"
            + (f" and {placed} placed blocks sit inside the safe area." if placed else ".")
            if ok
            else "Caption layout: "
            + "; ".join(problems[:3])
            + (f"; {len(problems) - 3} more" if len(problems) > 3 else "")
            + "."
        )
        out.append(
            outcome(
                entry,
                ok,
                measured={"problems": len(problems)},
                wanted=f"<= {max_lines} lines of {max_chars} characters",
                detail=detail,
                rendition=rid,
            )
        )
    return out


def _safe_box(ctx: CheckContext, rendition: Any) -> tuple[float, float, float, float]:
    """The pack's safe area on a rendition as ``(left, top, right, bottom)``; the whole frame without a pack."""
    from cutscene.core import edl as edlmod

    assert ctx.edl is not None
    timeline = ctx.edl.timeline
    gm = edlmod.graphics_map(timeline, rendition)
    if ctx.pack is None:
        return (0.0, 0.0, float(rendition.width), float(rendition.height))
    canvas = ctx.pack.pack.canvas
    safe = ctx.pack.pack.brand.safe_area
    k = ctx.pack.scale_for(timeline.width)
    right = safe.right if safe.right is not None else float(canvas.width)
    bottom = safe.bottom if safe.bottom is not None else float(canvas.height)
    x0, y0 = gm.point(safe.left * k, safe.top * k)
    x1, y1 = gm.point(right * k, bottom * k)
    return (
        max(x0, 0.0),
        max(y0, 0.0),
        min(x1, float(rendition.width)),
        min(y1, float(rendition.height)),
    )


# ---------------------------------------------------------------- logo


def _edges(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.hypot(gx, gy)


def logo_match(
    frame_gray: np.ndarray,
    template_gray: np.ndarray,
    x: int,
    y: int,
    search: int,
    mask: np.ndarray | None = None,
) -> tuple[float, int, int]:
    """Best normalized cross-correlation of the template's edges around ``(x, y)``.

    Searches every offset up to ``search`` pixels either way and returns
    ``(score, dx, dy)`` for the best one. Scores run from -1 to 1. Edges make
    the score depend on the logo's outline rather than on the picture behind
    it, so a white logo over a bright sky and over a dark wall both match.
    ``mask`` (the template's shape, 1 where it counts) limits the comparison
    to the logo's own pixels: the edge between a logo and the picture behind
    it changes with the picture, the edges inside the logo do not.
    """
    th, tw = template_gray.shape
    fh, fw = frame_gray.shape
    x0, y0 = max(x - search, 0), max(y - search, 0)
    x1, y1 = min(x + search + tw, fw), min(y + search + th, fh)
    region = _edges(frame_gray[y0:y1, x0:x1])
    tmpl = _edges(template_gray)
    if region.shape[0] < th or region.shape[1] < tw:
        return (-1.0, 0, 0)
    weight = np.ones_like(tmpl) if mask is None else np.asarray(mask, dtype=np.float64)
    n = float(weight.sum())
    if n < 4:
        weight, n = np.ones_like(tmpl), float(th * tw)
    tc = (tmpl - float((tmpl * weight).sum()) / n) * weight
    tnorm = float(np.sqrt((tc * tc).sum()))
    if tnorm <= 1e-9:
        return (-1.0, 0, 0)
    windows = np.lib.stride_tricks.sliding_window_view(region, (th, tw))
    sums = np.einsum("ijkl,kl->ij", windows, weight)
    sq = np.einsum("ijkl,ijkl,kl->ij", windows, windows, weight)
    cross = np.einsum("ijkl,kl->ij", windows, tc)
    var = np.maximum(sq - sums * sums / n, 1e-9)
    score = cross / (np.sqrt(var) * tnorm)
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    return (float(score[iy, ix]), int(x0 + ix - x), int(y0 + iy - y))


def _logo_box_on(
    ctx: CheckContext, rid: str, width: int, height: int, aspect: float
) -> tuple[float, float, float, float]:
    """The pack logo's ``(x, y, w, h)`` on a delivered file, in its pixels."""
    assert ctx.pack is not None
    logo = ctx.pack.pack.brand.logo
    assert logo is not None
    canvas = ctx.pack.pack.canvas
    lw, lh = logo.w, logo.w / aspect
    if ctx.edl is not None:
        from cutscene.core import edl as edlmod

        k = ctx.pack.scale_for(ctx.edl.timeline.width)
        try:
            rendition = ctx.edl.rendition(rid)
        except KeyError:
            rendition = None
        if rendition is not None:
            gm = edlmod.graphics_map(ctx.edl.timeline, rendition)
            r = gm.rect(logo.x * k, logo.y * k, lw * k, lh * k)
            s = width / float(rendition.width)
            return (r.x * s, r.y * s, r.w * s, r.h * s)
    cw, ch = float(canvas.width), float(canvas.height)
    target = width / float(height)
    if cw / ch > target:
        win_w, win_h = ch * target, ch
    else:
        win_w, win_h = cw, cw / target
    wx, wy = (cw - win_w) / 2.0, (ch - win_h) / 2.0
    s = width / win_w
    return ((logo.x - wx) * s, (logo.y - wy) * s, lw * s, lh * s)


def _logo_mask(img: Any, width: int, height: int) -> np.ndarray | None:
    """1 on the logo's opaque pixels at least 2 px inside its outline, at the working size.

    ``None`` when that leaves under a fifth of the template (a thin or mostly
    transparent logo), so the whole template is compared.
    """
    from PIL import Image, ImageFilter

    alpha = img.getchannel("A").resize((width, height), Image.Resampling.LANCZOS)
    inner = alpha.point(lambda v: 255 if v >= 250 else 0).filter(ImageFilter.MinFilter(5))
    mask = (np.asarray(inner) > 0).astype(np.float64)
    if mask.sum() < 0.2 * width * height:
        return None
    return mask


@register("logo_persistent", needs=("pack",), per_rendition=True)
def check_logo_persistent(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Share of frames sampled at 2 fps where the pack's logo is found within ``logo_tolerance_px`` of its place."""
    from PIL import Image

    from cutscene.core import ffmpeg as ff

    pack = ctx.pack
    assert pack is not None
    logo = pack.pack.brand.logo
    if logo is None:
        raise Skip(f"pack {pack.label} has no logo")
    want = _number(ctx, entry, "logo_min_share", 0.99)
    tol = float(threshold(ctx, entry, "logo_tolerance_px"))
    with Image.open(
        io.BytesIO(ctx.config.read_bytes(pack.resolve(logo.file), builtin_packs=True))
    ) as opened:
        img = opened.convert("RGBA")
    aspect = img.width / float(img.height)
    out = []
    for rid, path in ctx.files.items():
        video = base.probe_file(path).video
        if video is None:
            out.append(outcome(entry, False, detail="The file has no video stream.", rendition=rid))
            continue
        x, y, w, h = _logo_box_on(ctx, rid, video.width, video.height, aspect)
        scale = min(1.0, 48.0 / max(w, 1.0))
        ww = max(2, int(round(video.width * scale / 2)) * 2)
        wh = max(2, int(round(video.height * scale / 2)) * 2)
        sx, sy = ww / video.width, wh / video.height
        tw, th = max(4, int(round(w * sx))), max(4, int(round(h * sy)))
        canvas = Image.new("RGBA", img.size, (128, 128, 128, 255))
        canvas.alpha_composite(img)
        tmpl = np.asarray(canvas.convert("L").resize((tw, th), Image.Resampling.LANCZOS))
        mask = _logo_mask(img, tw, th)
        px, py = int(round(x * sx)), int(round(y * sy))
        tol_work = tol * sx
        search = int(math.ceil(tol_work)) + 4
        samples = found = 0
        offsets: list[float] = []
        for buf in ff.iter_raw_frames(path, ww, wh, pix_fmt="gray", vf="fps=2"):
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(wh, ww)
            samples += 1
            score, dx, dy = logo_match(frame, tmpl, px, py, search, mask)
            dist = math.hypot(dx / sx, dy / sy)
            if score >= LOGO_MATCH_MIN and dist <= tol + 1.0 / sx:
                found += 1
                offsets.append(dist)
        share = found / samples if samples else 0.0
        ok = samples > 0 and share >= want - 1e-9
        where = f"at x {x:.0f}, y {y:.0f}, {w:.0f} px wide"
        detail = (
            f"The logo is found {where} in {found} of {samples} sampled frames."
            if ok
            else f"The logo is found {where} (within {tol:.0f} px) in {found} of {samples} sampled frames; {want:.0%} are needed."
        )
        out.append(
            outcome(
                entry,
                ok,
                measured=round(share, 3),
                wanted=f">= {want:.2f}",
                detail=detail,
                rendition=rid,
            )
        )
    return out


# ---------------------------------------------------------------- mix


def _hop_centers(count: int, hop_s: float = 0.1) -> np.ndarray:
    """Times of ``short_term_rms`` values: value k is the window centered on k * hop_s."""
    return np.arange(count, dtype=np.float64) * hop_s


def _in_regions(times: np.ndarray, regions: Sequence[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(times.shape, dtype=bool)
    for a, b in regions:
        mask |= (times >= a) & (times <= b)
    return mask


def music_under_voice_db(voice: Path, music: Path) -> tuple[float | None, int]:
    """The 90th percentile of music level minus voice level during speech, in dB, and the hops measured.

    A value of -12 means the music sits at least 12 dB under the voice for 90%
    of the speech. ``None`` when there is no speech or no music.
    """
    v = base.decode_mono(voice)
    m = base.decode_mono(music)
    regions = base.speech_regions(v, 48000)
    if not regions:
        return None, 0
    rv = base.short_term_rms(v, 48000)
    rm = base.short_term_rms(m, 48000)
    n = min(rv.size, rm.size)
    rv, rm = rv[:n], rm[:n]
    mask = _in_regions(_hop_centers(n), regions) & np.isfinite(rv)
    if not mask.any():
        return None, 0
    music_part = rm[mask]
    if not np.isfinite(music_part).any():
        return None, int(mask.sum())
    diff = np.where(np.isfinite(music_part), music_part, -200.0) - rv[mask]
    return float(np.percentile(diff, 90)), int(mask.sum())


@register("music_under_voice", needs=("stems",))
def check_music_under_voice(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """During speech the music stem sits at least ``music_under_voice_min_db`` under the voice stem."""
    need = _number(ctx, entry, "music_under_voice_min_db", 10.0)
    voice, music = base.stem_path(ctx, "voice"), base.stem_path(ctx, "music")
    if voice is None or music is None:
        raise Skip("the receipt lists no voice or music stem")
    diff, hops = music_under_voice_db(voice, music)
    if diff is None:
        return [
            outcome(
                entry,
                True,
                wanted=f">= {need:.1f} dB under",
                detail="There is no music under speech to measure.",
            )
        ]
    ok = diff <= -need + 1e-9
    detail = (
        f"During speech the music sits {-diff:.1f} dB under the voice (90% of {hops} hops)."
        if ok
        else f"During speech the music sits only {-diff:.1f} dB under the voice; it needs {need:.1f} dB."
    )
    return [
        outcome(
            entry,
            ok,
            measured=-diff,
            wanted=f">= {need:.1f} dB under",
            detail=detail,
        )
    ]


AUDIBLE_RANGE_DB = 50.0
"""A rise at a cut counts only when its peak is within this much of the mix's loud high-band level (its 99th percentile)."""

CONTINUOUS_BUSES = ("music", "sfx")
"""Buses that are not cut. A rise they carry at a cut (a kick on the beat, a whoosh) is not a join."""


def _hb(path: Path) -> np.ndarray:
    energy = base.high_band_energy(base.decode_mono(path), 48000)
    return np.where(np.isfinite(energy), energy, -150.0)


def _rise(energy: np.ndarray, i: int) -> tuple[float, float]:
    """(peak within 5 ms of frame i, peak minus the louder of the levels 50 ms either side)."""
    peak = float(energy[i - 1 : i + 2].max())
    ref = max(float(energy[i - 11 : i - 9].mean()), float(energy[i + 9 : i + 12].mean()))
    return peak, peak - ref


@register("joins_clean", needs=("receipt", "stems"))
def check_joins_clean(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """High-band energy on mix.wav 5 ms either side of every cut is at most 12 dB above its level 50 ms away.

    Two rises are not counted as a bad join: one whose peak sits more than
    ``AUDIBLE_RANGE_DB`` under the mix's loud high-band level, which no one
    hears, and one the music or sfx stem carries at the same moment (its own
    rise, or its level, within 6 dB of the mix's), since those buses are not cut (a kick drum on a cut that lands on
    the beat is the edit working).
    """
    receipt = ctx.receipt
    assert receipt is not None
    limit = float(entry.params.get("max_spike_db", 12.0))
    mix = base.stem_path(ctx, "mix")
    if mix is None:
        raise Skip("the receipt lists no mix stem")
    energy = _hb(mix)
    loud = float(np.percentile(energy, 99)) if energy.size else -150.0
    others = [_hb(p) for p in (base.stem_path(ctx, b) for b in CONTINUOUS_BUSES) if p is not None]
    fps = _rate(receipt.plan.fps)
    cuts = [float(f / fps) for f in receipt.plan.cut_frames[1:-1]]
    frame_s = 0.005
    worst, worst_cut, measured_cuts, excused = -999.0, -1, 0, 0
    for k, cut in enumerate(cuts, start=1):
        i = int(round(cut / frame_s))
        if i - 11 < 0 or i + 11 >= energy.size:
            continue
        measured_cuts += 1
        peak, spike = _rise(energy, i)
        if spike > limit:
            # Stems are written before the master gain, so a bus carries the rise when its
            # own rise at the cut is within 6 dB of the mix's (or its level is), not its level alone.
            carried = any(
                o.size > i + 11
                and (_rise(o, i)[1] >= spike - 6.0 or float(o[i - 1 : i + 2].max()) >= peak - 6.0)
                for o in others
            )
            if carried or peak < loud - AUDIBLE_RANGE_DB:
                excused += 1
                continue
        if spike > worst:
            worst, worst_cut = spike, k
    if worst_cut < 0:
        detail = (
            "The edit has no cut far enough from either end to measure."
            if measured_cuts == 0
            else f"No cut spikes; {excused} rises at cuts come from the music or sfx, or are inaudible."
        )
        return [outcome(entry, True, wanted=f"<= {limit:.0f} dB", detail=detail)]
    ok = worst <= limit + 1e-9
    detail = (
        f"No cut spikes: the largest rise at a cut is {worst:.1f} dB over {measured_cuts} cuts."
        if ok
        else f"Cut {worst_cut} rises {worst:.1f} dB above the level 50 ms away; the limit is {limit:.0f} dB."
    )
    return [outcome(entry, ok, measured=worst, wanted=f"<= {limit:.0f} dB", detail=detail)]


# ---------------------------------------------------------------- beats


def timeline_beats_for(ctx: CheckContext) -> list[float] | None:
    """Beats of the edit's music on the output timeline, or None when the edit has no music."""
    from cutscene.core import edl as edlmod
    from cutscene.schemas.pack import resolve_asset

    if ctx.receipt is not None and ctx.receipt.plan.beats_s:
        return list(ctx.receipt.plan.beats_s)
    edl = ctx.edl
    if edl is None or edl.audio.music is None:
        return None
    music = edl.audio.music
    grid = base.beat_grid(resolve_asset(music.file, ctx.config, ctx.pack), ctx.config)
    lay = edlmod.layout(edl)
    track = list(grid.beats)
    if music.loop and grid.duration_s > 0:
        passes = int(math.ceil((lay.duration_s + music.in_) / grid.duration_s)) + 1
        track = [b + p * grid.duration_s for p in range(passes) for b in grid.beats]
    cue_starts = [s for s, _, _ in cue_spans(edl)]
    start = edlmod.resolve_time(music.start, lay, cue_starts=cue_starts)
    end = (
        edlmod.resolve_time(music.end, lay, cue_starts=cue_starts)
        if music.end is not None
        else None
    )
    return edlmod.timeline_beats(
        track, music_in=music.in_, music_start=start, duration_s=lay.duration_s, music_end=end
    )


@register("cuts_on_beat", needs=("edl", "beats"))
def check_cuts_on_beat(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Share of cuts within ``beat_tolerance_s`` of a beat of the music on the timeline."""
    want = _number(ctx, entry, "cuts_on_beat_min", 0.8)
    tol = float(threshold(ctx, entry, "beat_tolerance_s"))
    cuts = interior_cuts(_layout(ctx))
    beats = timeline_beats_for(ctx)
    if beats is None:
        return [
            outcome(
                entry,
                False,
                wanted=f">= {want:.2f}",
                detail="The edit has no music, so no cut can land on a beat.",
            )
        ]
    if not cuts:
        return [outcome(entry, True, wanted=f">= {want:.2f}", detail="The edit has no cuts.")]
    on = sum(1 for c in cuts if beats and min(abs(c - b) for b in beats) <= tol + 1e-9)
    share = on / len(cuts)
    ok = share >= want - 1e-9
    detail = f"{on} of {len(cuts)} cuts land within {tol * 1000:.0f} ms of a beat" + (
        "." if ok else f"; {want:.0%} must."
    )
    return [outcome(entry, ok, measured=round(share, 3), wanted=f">= {want:.2f}", detail=detail)]


# ---------------------------------------------------------------- looks


@register("looks_consistent", needs=("receipt",), per_rendition=True)
def check_looks_consistent(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Each segment's center patch in Lab is within ``max_delta_e`` (CIEDE2000) of its look's median.

    Segments are grouped by the look they name, so an edit that gives each
    look its own grade is compared look by look. The patch is the middle half
    of the frame's width and the band from 20% to 60% of its height, which
    keeps logos and captions out of it.
    """
    receipt = ctx.receipt
    assert receipt is not None
    limit = float(entry.params.get("max_delta_e", 4.0))
    segs = [s for s in receipt.plan.segments if s.kind in ("clip", "still") and s.frames > 0]
    out = []
    for rid, path in ctx.files.items():
        video = base.probe_file(path).video
        if video is None:
            out.append(outcome(entry, False, detail="The file has no video stream.", rendition=rid))
            continue
        w, h = video.width, video.height
        middles = {s.id: (s.start_frame + s.end_frame - 1) // 2 for s in segs}
        frames = base.decode_frames(path, list(middles.values()), w, h)
        box = (w // 4, h // 5, w // 2, (2 * h) // 5)
        groups: dict[str, list[tuple[str, tuple[float, float, float]]]] = {}
        for s in segs:
            img = frames.get(middles[s.id])
            if img is None:
                continue
            groups.setdefault(s.look or "", []).append((s.id, base.lab_patch(img, box)))
        worst, worst_seg = 0.0, ""
        for members in groups.values():
            if len(members) < 2:
                continue
            arr = np.array([lab for _, lab in members])
            med = tuple(float(v) for v in np.median(arr, axis=0))
            for sid, lab in members:
                de = base.delta_e2000(lab, (med[0], med[1], med[2]))
                if de > worst:
                    worst, worst_seg = de, sid
        ok = worst <= limit + 1e-9
        detail = (
            f"Every segment is within {worst:.1f} of its look's median (limit {limit:.1f} dE2000)."
            if ok
            else f"Segment {worst_seg} is {worst:.1f} dE2000 from its look's median; the limit is {limit:.1f}."
        )
        out.append(
            outcome(
                entry, ok, measured=worst, wanted=f"<= {limit:.1f}", detail=detail, rendition=rid
            )
        )
    return out


# ---------------------------------------------------------------- originals


@register("originals_untouched", needs=("receipt",))
def check_originals_untouched(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Every source's fingerprint after the run equals the one the receipt recorded."""
    from cutscene.errors import CutsceneError
    from cutscene.schemas.pack import resolve_asset

    receipt = ctx.receipt
    assert receipt is not None
    changed: list[str] = []
    for src in receipt.sources:
        try:
            path = resolve_asset(src.path, ctx.config, ctx.pack)
        except CutsceneError:
            changed.append(f"{src.id} (missing)")
            continue
        sha, kind = base.file_fingerprint(path, ctx.config)
        if sha != src.sha256 or kind != src.hash_kind:
            changed.append(src.id)
    total = len(receipt.sources)
    ok = not changed
    detail = (
        f"All {total} sources match their recorded fingerprints."
        if ok
        else f"{len(changed)} of {total} sources changed after the render: {', '.join(changed[:5])}."
    )
    return [
        outcome(
            entry,
            ok,
            measured=f"{total - len(changed)}/{total}",
            wanted=f"{total}/{total}",
            detail=detail,
        )
    ]

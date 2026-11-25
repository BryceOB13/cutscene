"""Reading a reference: probe facts, the active picture, the streaming proxy and frame extraction.

Owned by module R1. Every decode goes through :mod:`cutscene.core.ffmpeg`
with argument lists. The proxy is read one frame at a time, so memory grows
with the small per-frame arrays kept for later stages, not with the picture.

Kept per frame: the ``scdet`` score and timestamp (from ffmpeg's ``metadata``
filter), the mean absolute difference of each cell of a 6 by 8 grid, the
Bhattacharyya distance between consecutive HSV histograms, the histogram
itself (1,024 floats), the mean and 99th percentile luma, and a grayscale copy
whose long side is 320 px. Full-color proxy frames are kept only at the
sample stride the color, overlay and evidence stages read.
"""

from __future__ import annotations

import importlib
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from cutscene.config import Config
from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, ToolError, Unavailable, install_hint

__all__ = [
    "HDR_TRANSFERS",
    "PROXY_SHORT_SIDE",
    "STORE_LONG_SIDE",
    "Facts",
    "Scan",
    "cv",
    "cv_version",
    "detect_active_box",
    "extract_every",
    "extract_indices",
    "probe_facts",
    "scan_video",
]

PROXY_SHORT_SIDE = 270
"""Short side of the proxy every temporal stage reads, in pixels."""

STORE_LONG_SIDE = 320
"""Long side of the grayscale copy kept for every frame."""

CELL_ROWS, CELL_COLS = 8, 6
HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})
_SAFE_PATH = re.compile(r"^[A-Za-z0-9_./-]+$")
_LUMA709 = np.array([[0.2126, 0.7152, 0.0722]], np.float32)
_META_FRAME = re.compile(r"^frame:(\d+)\s+pts:\S+\s+pts_time:(\S+)")


def cv() -> Any:
    """The OpenCV module, imported on first use.

    Raises :class:`Unavailable` (code ``reference_extra_missing``, feature
    ``cv2``) when the ``reference`` extra is not installed.
    """
    try:
        return importlib.import_module("cv2")
    except ImportError:
        raise Unavailable(
            "Measuring a reference needs OpenCV, which is not installed.",
            feature="cv2",
            code="reference_extra_missing",
            fix=install_hint("reference"),
        ) from None


def cv_version() -> str:
    """OpenCV's version, or ``none`` when it is missing."""
    try:
        return str(cv().__version__)
    except Unavailable:
        return "none"


@dataclass(frozen=True)
class Facts:
    """What probe says about a reference, in display orientation."""

    path: Path
    name: str
    sha256: str
    duration_s: float
    width: int
    height: int
    fps: Fraction
    color_transfer: str | None
    has_audio: bool
    frames_hint: int | None

    @property
    def hdr(self) -> bool:
        return (self.color_transfer or "") in HDR_TRANSFERS

    @property
    def fps_text(self) -> str:
        return f"{self.fps.numerator}/{self.fps.denominator}"


def probe_facts(path: Path, config: Config) -> Facts:
    """Probe a resolved video file and hash it.

    Raises :class:`ToolError` with code ``not_a_video`` for a file with no
    video stream or one shorter than 2 s.
    """
    from cutscene.core.probe import file_fingerprint, probe_file

    try:
        info = probe_file(path, config=config)
    except InvalidInput as exc:
        if exc.code == "not_media":
            raise ToolError(
                f"{path.name} is not a video: {exc.message}",
                code="not_a_video",
                fix="pass a video file of at least 2 s",
            ) from None
        raise
    if info.video is None or info.kind != "video":
        raise ToolError(
            f"{path.name} has no video stream",
            code="not_a_video",
            fix="pass a video file of at least 2 s",
        )
    duration = float(info.duration_s or 0.0)
    if duration < 2.0:
        raise ToolError(
            f"{path.name} runs {duration:.2f} s; a reference needs at least 2 s",
            code="not_a_video",
            fix="pass a video file of at least 2 s",
        )
    fps = Fraction(info.video.fps) if info.video.fps else Fraction(30, 1)
    sha, _kind = file_fingerprint(path, config)
    return Facts(
        path=path,
        name=path.name,
        sha256=sha,
        duration_s=duration,
        width=int(info.video.width),
        height=int(info.video.height),
        fps=fps,
        color_transfer=info.video.color_transfer,
        has_audio=info.audio is not None,
        frames_hint=info.video.frames,
    )


def _span_args(span: tuple[float, float] | None) -> list[str]:
    if span is None:
        return []
    start, end = span
    return ["-ss", f"{start:.6f}", "-t", f"{max(end - start, 0.0):.6f}"]


def detect_active_box(facts: Facts, span: tuple[float, float] | None) -> tuple[int, int, int, int]:
    """The picture inside letterbox or pillarbox bars, as ``x, y, w, h`` in display pixels.

    Runs ffmpeg ``cropdetect`` on every tenth frame of the span. A box that
    covers at least 97% of either side is taken as the full frame.
    """
    args = [
        *_span_args(span),
        "-i",
        os.fspath(facts.path),
        "-map",
        "0:v:0",
        "-vf",
        "select='not(mod(n\\,10))',cropdetect=limit=24:round=2:reset=0",
        "-fps_mode",
        "passthrough",
        "-f",
        "null",
        "-",
    ]
    try:
        result = ff.run_ffmpeg(args, quiet=False, timeout_s=600.0)
    except ff.FFmpegError:
        return (0, 0, facts.width, facts.height)
    found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", result.stderr)
    if not found:
        return (0, 0, facts.width, facts.height)
    w, h, x, y = (int(v) for v in found[-1])
    if w <= 0 or h <= 0:
        return (0, 0, facts.width, facts.height)
    if w >= 0.97 * facts.width:
        x, w = 0, facts.width
    if h >= 0.97 * facts.height:
        y, h = 0, facts.height
    return (x, y, w, h)


@dataclass
class Scan:
    """Per-frame signals of one streaming pass over the proxy."""

    width: int
    height: int
    times: np.ndarray
    scd: np.ndarray
    cells: np.ndarray
    hist_prev: np.ndarray
    luma_mean: np.ndarray
    luma_p99: np.ndarray
    hists: np.ndarray
    store: np.ndarray
    store_scale: float
    sample_every: int
    samples: dict[int, np.ndarray] = field(default_factory=dict)
    sharp: np.ndarray | None = None
    vfr: bool = False

    @property
    def n(self) -> int:
        return int(len(self.times))

    def fps_estimate(self) -> float:
        if self.n < 2:
            return 30.0
        span = float(self.times[-1] - self.times[0])
        return (self.n - 1) / span if span > 0 else 30.0


class _Grow:
    """A preallocated array that grows by half when full, so the per-frame arrays are never held twice."""

    def __init__(self, shape: tuple[int, ...], dtype: Any, expected: int) -> None:
        self.buf = np.empty((max(16, int(expected * 1.05) + 8), *shape), dtype=dtype)
        self.n = 0

    def append(self, row: np.ndarray) -> None:
        if self.n >= len(self.buf):
            bigger = np.empty(
                (int(len(self.buf) * 1.5) + 16, *self.buf.shape[1:]), dtype=self.buf.dtype
            )
            bigger[: self.n] = self.buf[: self.n]
            self.buf = bigger
        self.buf[self.n] = row
        self.n += 1

    def array(self) -> np.ndarray:
        return self.buf[: self.n]


def proxy_size(width: int, height: int, short: int = PROXY_SHORT_SIDE) -> tuple[int, int]:
    """Even proxy size with ``short`` pixels on the short side, keeping the shape."""
    if height >= width:
        pw = short
        ph = int(round(short * height / max(width, 1) / 2.0) * 2)
    else:
        ph = short
        pw = int(round(short * width / max(height, 1) / 2.0) * 2)
    return max(pw, 2), max(ph, 2)


def _crop_filter(facts: Facts, box: tuple[int, int, int, int]) -> str | None:
    x, y, w, h = box
    if (x, y, w, h) == (0, 0, facts.width, facts.height):
        return None
    return f"crop={w}:{h}:{x}:{y}"


def _metadata_dir() -> Path:
    """A temporary folder whose path needs no escaping inside a filter graph."""
    base = Path(tempfile.mkdtemp(prefix="cutscene-ref-"))
    if not _SAFE_PATH.match(os.fspath(base)):
        shutil.rmtree(base, ignore_errors=True)
        base = Path(tempfile.mkdtemp(prefix="cutscene-ref-", dir="/tmp"))
    return base


def _parse_metadata(path: Path) -> tuple[list[float], list[float]]:
    times: list[float] = []
    scores: list[float] = []
    current = -1
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            m = _META_FRAME.match(line)
            if m:
                current = int(m.group(1))
                try:
                    t = float(m.group(2))
                except ValueError:
                    t = float("nan")
                while len(times) <= current:
                    times.append(float("nan"))
                    scores.append(0.0)
                times[current] = t
                continue
            if line.startswith("lavfi.scd.score=") and current >= 0:
                try:
                    scores[current] = float(line.split("=", 1)[1])
                except ValueError:
                    scores[current] = 0.0
    return times, scores


def scan_video(
    facts: Facts,
    *,
    span: tuple[float, float] | None,
    active_box: tuple[int, int, int, int],
    sample_hz: float = 4.0,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Scan:
    """One streaming pass over the reference at the proxy size with ``scdet`` scores on the side."""
    cv2 = cv()
    box_w, box_h = active_box[2], active_box[3]
    pw, ph = proxy_size(box_w, box_h)
    long_side = max(pw, ph)
    store_scale = STORE_LONG_SIDE / long_side
    sw = max(2, int(round(pw * store_scale)))
    sh = max(2, int(round(ph * store_scale)))
    meta_dir = _metadata_dir()
    meta = meta_dir / "scdet.txt"
    chain: list[str] = []
    if span is not None:
        chain.append(f"trim=start={span[0]:.6f}:end={span[1]:.6f},setpts=PTS-STARTPTS")
    crop = _crop_filter(facts, active_box)
    if crop:
        chain.append(crop)
    chain.append(f"scale={pw}:{ph}:flags=area")
    chain.append("scdet=threshold=0:sc_pass=0")
    chain.append(f"metadata=mode=print:file={meta}")
    fps_guess = float(facts.fps) if facts.fps > 0 else 30.0
    every = max(1, int(round(fps_guess / sample_hz)))
    expected = facts.frames_hint or int(math.ceil(facts.duration_s * fps_guess))
    if span is not None:
        expected = int(math.ceil((span[1] - span[0]) * fps_guess))

    cells = _Grow((CELL_ROWS * CELL_COLS,), np.float32, expected)
    hist_prev: list[float] = []
    luma_mean: list[float] = []
    luma_p99: list[float] = []
    sharp: list[tuple[float, float, float]] = []
    hists = _Grow((16 * 8 * 8,), np.float32, expected)
    store = _Grow((sh, sw), np.uint8, expected)
    samples: dict[int, np.ndarray] = {}
    prev_gray: np.ndarray | None = None
    prev_hist: Any = None
    try:
        frames = ff.iter_raw_frames(
            facts.path, pw, ph, pix_fmt="rgb24", vf=",".join(chain), autorotate=True
        )
        for index, buf in enumerate(frames):
            rgb = np.frombuffer(buf, np.uint8).reshape(ph, pw, 3)
            gray = cv2.transform(rgb, _LUMA709).astype(np.float32)
            small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            luma_mean.append(float(gray.mean()))
            luma_p99.append(float(np.percentile(small, 99)))
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                cell = cv2.resize(
                    diff, (CELL_COLS, CELL_ROWS), interpolation=cv2.INTER_AREA
                ).reshape(-1)
            else:
                cell = np.zeros(CELL_ROWS * CELL_COLS, np.float32)
            cells.append(cell)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            sharp.append(
                (
                    float((gx * gx).mean()),
                    float((gy * gy).mean()),
                    float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                )
            )
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
            cv2.normalize(hist, hist)
            hist_prev.append(
                float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if prev_hist is not None
                else 0.0
            )
            hists.append(hist.reshape(-1))
            store.append(np.clip(small + 0.5, 0, 255))
            if index % every == 0:
                samples[index] = rgb.copy()
            prev_gray = gray
            prev_hist = hist
            if index % 240 == 239:
                if progress is not None and expected > 0:
                    progress(min(1.0, (index + 1) / expected))
                if cancelled is not None and cancelled():
                    close = getattr(frames, "close", None)
                    if close is not None:
                        close()
                    from cutscene.errors import Cancelled

                    raise Cancelled("the analysis was cancelled", code="cancelled")
        times, scores = _parse_metadata(meta) if meta.exists() else ([], [])
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)
    n = store.n
    if n == 0:
        raise ToolError(
            f"no frames could be decoded from {facts.name}",
            code="not_a_video",
            fix="pass a video file of at least 2 s",
        )
    t = np.full(n, np.nan)
    t[: min(n, len(times))] = np.asarray(times[:n], dtype=float)
    if np.isnan(t).any():
        # Fill gaps from the nominal rate; metadata lines are missing only when ffmpeg drops one.
        idx = np.arange(n)
        good = ~np.isnan(t)
        t = np.interp(idx, idx[good], t[good]) if good.any() else idx / fps_guess
    scd = np.zeros(n)
    scd[: min(n, len(scores))] = np.asarray(scores[:n], dtype=float)
    steps = np.diff(t)
    vfr = bool(len(steps) > 2 and np.median(steps) > 0 and np.std(steps) / np.median(steps) > 0.05)
    return Scan(
        width=pw,
        height=ph,
        times=t,
        scd=scd,
        cells=cells.array(),
        hist_prev=np.asarray(hist_prev),
        luma_mean=np.asarray(luma_mean),
        luma_p99=np.asarray(luma_p99),
        hists=hists.array(),
        store=store.array(),
        store_scale=store_scale,
        sample_every=every,
        samples=samples,
        vfr=vfr,
        sharp=np.asarray(sharp, dtype=np.float64),
    )


def _select_chain(
    facts: Facts,
    span: tuple[float, float] | None,
    active_box: tuple[int, int, int, int],
    select: str,
    size: tuple[int, int] | None,
) -> str:
    chain: list[str] = []
    if span is not None:
        chain.append(f"trim=start={span[0]:.6f}:end={span[1]:.6f},setpts=PTS-STARTPTS")
    crop = _crop_filter(facts, active_box)
    if crop:
        chain.append(crop)
    chain.append(f"select='{select}'")
    if size is not None:
        chain.append(f"scale={size[0]}:{size[1]}:flags=area")
    return ",".join(chain)


def _write_frames(facts: Facts, chain: str, out_dir: Path, ext: str, count_hint: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / f"f_%06d.{ext}"
    args = ["-y", "-i", os.fspath(facts.path), "-map", "0:v:0", "-vf", chain]
    args += ["-fps_mode", "passthrough"]
    if ext == "jpg":
        args += ["-q:v", "2"]
    args.append(os.fspath(pattern))
    ff.run_ffmpeg(args, timeout_s=max(600.0, 2.0 * count_hint))
    return sorted(out_dir.glob(f"f_*.{ext}"))


def extract_every(
    facts: Facts,
    *,
    every: int,
    span: tuple[float, float] | None,
    active_box: tuple[int, int, int, int],
    out_dir: Path,
    max_long_side: int = 1920,
) -> list[tuple[int, Path]]:
    """Frames 0, every, 2 x every, ... of the span as JPEG files, the long side at most ``max_long_side``."""
    w, h = active_box[2], active_box[3]
    scale = min(1.0, max_long_side / max(w, h))
    size = None if scale >= 1.0 else (int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2)
    chain = _select_chain(facts, span, active_box, f"not(mod(n\\,{int(every)}))", size)
    files = _write_frames(facts, chain, out_dir, "jpg", 64)
    return [(k * int(every), p) for k, p in enumerate(files)]


def extract_indices(
    facts: Facts,
    indices: Sequence[int],
    *,
    span: tuple[float, float] | None,
    active_box: tuple[int, int, int, int],
    out_dir: Path,
    size: tuple[int, int],
) -> dict[int, Path]:
    """The listed frame indices as PNG files at ``size``. Indices count from the span's first frame."""
    wanted = sorted({int(i) for i in indices if i >= 0})
    if not wanted:
        return {}
    found: dict[int, Path] = {}
    # Long select expressions are split so no filter argument grows past a few kilobytes.
    for start in range(0, len(wanted), 120):
        part = wanted[start : start + 120]
        expr = "+".join(f"eq(n\\,{i})" for i in part)
        chain = _select_chain(facts, span, active_box, expr, size)
        sub = out_dir / f"part{start:05d}"
        files = _write_frames(facts, chain, sub, "png", len(part))
        for i, p in zip(part, files, strict=False):
            found[i] = p
    return found

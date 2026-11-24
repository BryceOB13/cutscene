"""Pictures: decode source frames, crop and scale them, grade them, and build each output frame.

How a frame is made
    Every picture in an output frame starts as a *leaf*: one source frame of a
    clip, a photo, or a card. A leaf's transform (:class:`Leaf`) says which file
    was read, the crop in that file's display pixels, the output size, the look
    and the HDR route. Leaves are combined by *operations*: ``dissolve``,
    ``spin``, ``dip`` (toward a color), ``cutaway`` (a cutaway over part of
    the storyline, or with opacity), ``place`` (a cutaway that hides the whole
    storyline, so the frame lists only the cutaway's source) and ``graphic`` (an
    opaque pack image that covers the frame). Each leaf and each
    operation is one entry in the receipt's ``transforms`` table, keyed by
    ``t`` plus 7 hex characters of the sha256 of its canonical JSON, and each
    output frame's provenance row names the top entry. :func:`evaluate` turns
    a transform and its frame list back into pixels, which is what
    ``reference_frame`` returns.

Frame selection
    Which source frame an output frame shows comes from
    :func:`cutscene.core.edl.frame_map` and nothing else. Source frame ``k`` is
    the frame on screen at ``k / fps`` seconds after the video stream's first
    timestamp: the decoder seeks to a keyframe at least a second earlier,
    keeps original timestamps (``-copyts``) and normalizes to the source's rate
    with the ``fps`` filter starting at frame ``k``'s time, so the first frame
    it hands over is frame ``k``. For a constant-rate file this is the frame in
    decode order. Frames are repeated or skipped in Python, never synthesized.

Crops and scaling
    A static crop is applied by ffmpeg (``crop`` then a Lanczos ``scale``).
    A crop with keyframes, and every photo, is cut and resized with Pillow
    (Lanczos) per frame from a region decoded at full resolution. Either way
    the crop is the one :func:`cutscene.core.edl.effective_crop` gives, and the
    path taken is recorded in the transform so the same pixels can be made
    again.

Looks
    A look's filters (from M6's ``look_filters``) run on each segment's frames
    at the output size, after the crop and the scale, so a vignette or a
    sharpen acts on the framed picture. They end in ``format=gbrp``, and the
    graded frames are stored as FFV1 in RGB, so nothing is lost between a
    segment and the final encode.

Color
    Sources convert to RGB once, with their tagged matrix (BT.709 when an HD
    file is untagged, BT.601 below 720 lines), and the final encode converts
    to BT.709 limited range once. HLG and PQ sources first pass through the
    HDR route the plan chose: ``zscale`` with ``tonemap`` (Hable), ``libplacebo``
    (BT.2390), or ``scale_vt`` (VideoToolbox), each to BT.709 SDR.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from cutscene import safefs
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, NotFound, Refused, ToolError
from cutscene.schemas.render import FrameRef

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "FFV1_ARGS",
    "Leaf",
    "Pic",
    "Proc",
    "apply_look_frame",
    "blend",
    "cover_zoom",
    "decode_args",
    "decode_frames",
    "dip",
    "evaluate",
    "extended_frames",
    "hex_rgb",
    "input_matrix",
    "load_still",
    "resize_box",
    "route_filters",
    "source_bit_depth",
    "spin_frame",
    "spin_params",
    "transpose_filters",
    "stream_frames",
    "transform_id",
    "video_start_time",
    "write_ffv1",
]

LANCZOS_FLAGS = "lanczos+accurate_rnd+full_chroma_int"
"""swscale flags for every resize ffmpeg does in the renderer."""

FFV1_ARGS: tuple[str, ...] = (
    "-c:v",
    "ffv1",
    "-level",
    "3",
    "-g",
    "1",
    "-slices",
    "4",
    "-slicecrc",
    "0",
    "-pix_fmt",
    "gbrp",
)
"""Encoder options for the lossless RGB intermediates."""

SEEK_MARGIN_S = 0.5
"""How far before a wanted frame the decoder seeks. It then lands on the keyframe at or before that point."""

REFERENCE_WINDOW = 2
"""Frames on each side of a reference frame decoded with it and kept, so neighbor tests reuse one seek."""

SPIN_BLUR = 0.02
"""Gaussian blur radius at the peak of a spin, as a share of the frame's short side."""


# ---------------------------------------------------------------- processes


class Proc:
    """One ffmpeg process with its stderr drained on a thread, so a chatty decode can never stall.

    Started through :func:`cutscene.core.ffmpeg.popen_ffmpeg`. :meth:`finish`
    closes stdin, waits, and raises :class:`cutscene.core.ffmpeg.FFmpegError`
    with the tail of stderr on a non-zero exit. :meth:`kill` stops it.
    """

    def __init__(
        self,
        args: Sequence[ff.Arg],
        *,
        stdin: bool = False,
        stdout: bool = False,
        files: Sequence[safefs.FileArg] = (),
        cwd: int | None = None,
    ) -> None:
        self.args = list(args)
        self.started = time.monotonic()
        self.proc = ff.popen_ffmpeg(
            args, stdin_pipe=stdin, stdout_pipe=stdout, files=files, cwd=cwd
        )
        self._err = bytearray()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            self._err.extend(chunk)
            if len(self._err) > 262144:
                del self._err[: len(self._err) - 131072]

    @property
    def stderr(self) -> str:
        return bytes(self._err).decode("utf-8", "replace")

    def write(self, data: bytes | bytearray | memoryview) -> None:
        """Send bytes to stdin. A process that died raises its own error instead of a broken pipe."""
        stdin = self.proc.stdin
        assert stdin is not None
        try:
            stdin.write(data)
        except (BrokenPipeError, OSError):
            self.finish()
            raise ToolError(
                "ffmpeg stopped reading its input before the render finished",
                code="ffmpeg_failed",
            ) from None

    def finish(self, timeout_s: float | None = 3600.0) -> None:
        """Close stdin, wait for the exit, and raise on failure."""
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            code = self.proc.wait(timeout=timeout_s)
        except Exception:
            ff.stop_popen(self.proc)
            raise
        self._thread.join(timeout=10.0)
        if self.proc.stdout is not None and not self.proc.stdout.closed:
            self.proc.stdout.close()
        if code != 0:
            raise ff.FFmpegError(
                "ffmpeg",
                [str(a) for a in self.proc.args]
                if isinstance(self.proc.args, list)
                else [str(self.proc.args)],
                code,
                self.stderr,
                time.monotonic() - self.started,
            )

    def kill(self) -> None:
        ff.stop_popen(self.proc)
        self._thread.join(timeout=10.0)


def stream_frames(args: Sequence[ff.Arg], frame_bytes: int) -> Generator[bytes, None, None]:
    """Run ffmpeg with ``args`` (ending in a rawvideo output on stdout) and yield one frame at a time.

    The process is stopped when the caller stops early. A non-zero exit
    raises after the last complete frame.
    """
    proc = Proc(args, stdout=True)
    finished = False
    try:
        stdout = proc.proc.stdout
        assert stdout is not None
        while True:
            buf = stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            yield buf
        proc.finish()
        finished = True
    finally:
        if not finished:
            proc.kill()


def write_ffv1(
    path: ff.Arg,
    width: int,
    height: int,
    fps: Fraction,
    frames: Iterator[bytes],
    *,
    look_filters: Sequence[str] = (),
    cancelled: Callable[[], bool] | None = None,
    cwd: int | None = None,
) -> int:
    """Grade a stream of RGB frames with a look and store them losslessly as FFV1. Returns the frame count.

    ``path`` is normally a descriptor from ``Config.staged_arg``; ``cwd`` is
    the folder the look's LUT copies sit in
    (:func:`cutscene.core.ffmpeg.bound_luts`).
    """
    chain = ",".join([*look_filters, "format=gbrp"])
    args: list[ff.Arg] = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        e.format_fps(fps),
        "-i",
        "-",
        "-vf",
        chain,
        *FFV1_ARGS,
        "-threads",
        "4",
        "-f",
        "matroska",
        "-y",
        path,
    ]
    proc = Proc(args, stdin=True, cwd=cwd)
    count = 0
    try:
        for frame in frames:
            if cancelled is not None and count % 16 == 0 and cancelled():
                from cutscene.errors import Cancelled

                raise Cancelled("the render was cancelled")
            proc.write(frame)
            count += 1
        proc.finish()
    except BaseException:
        proc.kill()
        raise
    return count


FRAME_VARIABLES = frozenset({"n", "t", "pos", "pts", "r", "tb", "N", "T", "PTS", "TB", "random"})
"""Names in a look's expression that change from frame to frame (or with the frame rate)."""

_EXPRESSION_FILTERS = frozenset({"eq", "hue", "vignette"})
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def frame_varying(look: e.Look) -> tuple[str, str] | None:
    """The first part of a look that grades frames differently by their place in time, or None.

    ``(pointer relative to the look, problem)``. A look must give every frame
    the same grade: the renderer grades a segment as one stream, while
    :func:`apply_look_frame` (and so ``reference_frame`` and the provenance
    check) grades one frame on its own, where the frame number, time and
    position are always those of a first frame. So the renderer refuses
    ``eval=frame``, an expression that names a frame variable (``n``, ``t``,
    ``pos``, ``pts``, ``r``, ``tb``) or ``random``, and temporal noise (flags
    ``t`` or ``a``).
    """
    for i, flt in enumerate(look.filters):
        name = str(flt.name)
        for option, value in (flt.args or {}).items():
            pointer = f"/filters/{i}/args/{option}"
            text = str(value).strip()
            if option == "eval" and text in ("frame", "1"):
                return pointer, f"{name} with eval=frame grades each frame differently"
            if name == "noise" and (option.endswith("_flags") or option.endswith("f")):
                if "t" in text or "a" in text:
                    return pointer, f"noise flags {text} change the grain from frame to frame"
            if name in _EXPRESSION_FILTERS and isinstance(value, str):
                used = sorted(set(_NAME.findall(text)) & FRAME_VARIABLES)
                if used:
                    return (
                        pointer,
                        f"{name} {option}={text} uses {', '.join(used)}, which changes from frame to frame",
                    )
    return None


def refuse_frame_varying(look_id: str, look: e.Look) -> None:
    """Raise ``Refused(code="look_not_allowed")`` when :func:`frame_varying` finds a part of the look."""
    found = frame_varying(look)
    if found is None:
        return
    pointer, problem = found
    raise Refused(
        f"look {look_id}: {problem}; a look must grade every frame the same",
        code="look_not_allowed",
        fix=f"at /looks/{look_id}{pointer}, give a constant number (such as 0.05) "
        "and drop eval=frame, or use noise flags u or p",
        details={"path": f"/looks/{look_id}{pointer}"},
    )


def apply_look_frame(
    frame: bytes,
    width: int,
    height: int,
    look_filters: Sequence[str],
    *,
    config: Config | None = None,
) -> bytes:
    """Grade one RGB frame through the same filter chain :func:`write_ffv1` uses.

    A LUT in the chain is read through ``config``'s roots into a pinned copy
    (:func:`cutscene.core.ffmpeg.bound_luts`) when a configuration is given.
    """
    with ff.bound_luts(look_filters, config) as bound:
        return _grade_frame(frame, width, height, bound.filters, bound.cwd)


def _grade_frame(
    frame: bytes,
    width: int,
    height: int,
    look_filters: Sequence[str],
    cwd: int | None,
) -> bytes:
    chain = ",".join([*look_filters, "format=gbrp"])
    res = ff.run_ffmpeg(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-framerate",
            "30",
            "-i",
            "-",
            "-vf",
            chain,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdin=bytes(frame),
        timeout_s=120.0,
        cwd=cwd,
    )
    size = width * height * 3
    if len(res.stdout) < size:
        raise ToolError("the look filters returned no frame", code="ffmpeg_failed")
    return res.stdout[:size]


# ---------------------------------------------------------------- transforms


def transform_id(transform: dict[str, Any]) -> str:
    """``t`` plus 7 hex characters of the sha256 of a transform's canonical JSON."""
    text = json.dumps(transform, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "t" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:7]


_TRANSFORM_WORDS: dict[str, frozenset[str]] = {
    "kind": frozenset({"clip", "still", "card"}),
    "scaler": frozenset({"ffmpeg", "pillow"}),
    "matrix": frozenset({"bt709", "bt601", "bt2020", "smpte240m"}),
    "range": frozenset({"tv", "pc"}),
    "route": frozenset({"zscale", "libplacebo", "scale_vt"}),
}
"""The values a leaf transform may hold in the fields that reach ffmpeg's arguments."""


@dataclass(frozen=True)
class Leaf:
    """How one picture is made from one file: the transform behind a single source frame."""

    kind: Literal["clip", "still", "card"]
    file: str
    """Display path of the file read (a proxy in a draft render)."""
    size: tuple[int, int]
    """Output width and height."""
    crop: tuple[int, int, int, int] | None = None
    """Crop in the read file's display pixels. None for a card."""
    window: tuple[float, float, float, float] | None = None
    """For a card: the part of the master-size card the rendition shows."""
    zoom: float = 1.0
    look: str | None = None
    look_filters: tuple[str, ...] = ()
    route: str | None = None
    """The HDR to SDR route behind the pixels, for an HLG or PQ source."""
    apply_route: bool = False
    """True when the decoder converts HDR itself; False when it reads an SDR proxy."""
    depth: int = 10
    """Bits per sample of the file read; the ``scale_vt`` route downloads 8-bit frames as nv12, deeper ones as p010."""
    rotation: int = 0
    """Display rotation applied while decoding (clips) or EXIF rotation (photos)."""
    matrix: str = "bt709"
    color_range: str = "tv"
    fps: str | None = None
    """Frame rate of the file read, for clips."""
    scaler: Literal["ffmpeg", "pillow"] = "ffmpeg"
    region: tuple[int, int, int, int] | None = None
    """For the Pillow path of a clip: the part of the frame decoded at full resolution."""
    proxy_of: str | None = None
    """Display path of the original source when ``file`` is a proxy."""

    def transform(self) -> dict[str, Any]:
        """The receipt's transform entry: crop, scale, zoom, look, route and rotation, and what makes them repeatable."""
        scale = None
        if self.crop is not None and self.crop[2] > 0:
            scale = round(self.size[0] / self.crop[2], 6)
        elif self.window is not None and self.window[2] > 0:
            scale = round(self.size[0] / self.window[2], 6)
        out: dict[str, Any] = {
            "kind": self.kind,
            "file": self.file,
            "size": list(self.size),
            "crop": list(self.crop) if self.crop is not None else None,
            "scale": scale,
            "zoom": self.zoom,
            "look": self.look,
            "look_filters": list(self.look_filters),
            "route": self.route,
            "rotation": self.rotation,
            "scaler": self.scaler,
        }
        if self.window is not None:
            out["window"] = [round(v, 4) for v in self.window]
        if self.kind == "clip":
            out["fps"] = self.fps
            out["matrix"] = self.matrix
            out["range"] = self.color_range
            out["apply_route"] = self.apply_route
            if self.apply_route and self.route == "scale_vt":
                out["depth"] = self.depth
            if self.region is not None:
                out["region"] = list(self.region)
        if self.proxy_of is not None:
            out["proxy_of"] = self.proxy_of
        return out

    @classmethod
    def from_transform(cls, t: dict[str, Any]) -> Leaf:
        """The leaf a receipt's transform entry describes.

        Every value that becomes part of an ffmpeg argument is checked against
        the few values the renderer writes, because a receipt on disk can be
        edited: an unknown kind, scaler, matrix, range or route raises
        ``InvalidInput``.
        """
        for name, allowed in _TRANSFORM_WORDS.items():
            value = t.get(name)
            if value is not None and value not in allowed:
                raise InvalidInput(
                    f"a receipt transform has {name} {str(value)[:40]!r}, which the renderer never writes",
                    fix="render again; the receipt was changed after the render",
                )
        crop = t.get("crop")
        window = t.get("window")
        region = t.get("region")
        size = t["size"]
        return cls(
            kind=t["kind"],
            file=t["file"],
            size=(int(size[0]), int(size[1])),
            crop=(int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])) if crop else None,
            window=(float(window[0]), float(window[1]), float(window[2]), float(window[3]))
            if window
            else None,
            zoom=float(t.get("zoom", 1.0)),
            look=t.get("look"),
            look_filters=tuple(t.get("look_filters") or ()),
            route=t.get("route"),
            apply_route=bool(t.get("apply_route", False)),
            depth=int(t.get("depth", 10)),
            rotation=int(t.get("rotation", 0)),
            matrix=str(t.get("matrix", "bt709")),
            color_range=str(t.get("range", "tv")),
            fps=t.get("fps"),
            scaler=t.get("scaler", "ffmpeg"),
            region=(int(region[0]), int(region[1]), int(region[2]), int(region[3]))
            if region
            else None,
            proxy_of=t.get("proxy_of"),
        )


@dataclass
class Pic:
    """One picture on its way to an output frame, with the source frames and transform behind it."""

    rgb: np.ndarray
    """Height x width x 3, uint8."""
    refs: list[FrameRef]
    tid: str
    kind: Literal["clip", "still", "card", "graphic", "blend"]


# ---------------------------------------------------------------- source decoding


_START_TIMES: dict[tuple[int, int, int, int], float] = {}
_START_LOCK = threading.Lock()


def video_start_time(path: ff.Arg) -> float:
    """The first timestamp of a file's video stream, in seconds (0 when the file does not say).

    The file is read by descriptor (a :class:`cutscene.safefs.FileArg`, or one
    opened here without following links), and the answer is kept per device,
    inode, size and modification time.
    """
    own: safefs.FileArg | None = None
    if isinstance(path, safefs.FileArg):
        arg = path
    else:
        arg = own = safefs.open_arg(Path(path))
    try:
        st = os.fstat(arg.fd)
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        with _START_LOCK:
            hit = _START_TIMES.get(key)
        if hit is not None:
            return hit
        data = ff.run_ffprobe_json(
            ["-select_streams", "v:0", "-show_entries", "stream=start_time:format=start_time", arg]
        )
    finally:
        if own is not None:
            own.close()
    streams = data.get("streams") or []
    value = streams[0].get("start_time") if streams else None
    if value in (None, "N/A"):
        value = (data.get("format") or {}).get("start_time")
    try:
        found = float(value) if value not in (None, "N/A") else 0.0
    except (TypeError, ValueError):
        found = 0.0
    with _START_LOCK:
        if len(_START_TIMES) > 256:
            _START_TIMES.clear()
        _START_TIMES[key] = found
    return found


def input_matrix(color_matrix: str | None, long_edge: int) -> str:
    """The swscale matrix for a source's YUV to RGB conversion, from its tag or its size.

    An untagged file is BT.709 when its long edge is 1280 pixels or more and
    BT.601 below that, which is what ffmpeg assumes when it encodes RGB.
    """
    tag = (color_matrix or "").lower()
    if tag in ("bt709",):
        return "bt709"
    if tag in ("smpte170m", "bt470bg", "bt601", "bt470"):
        return "bt601"
    if tag in ("bt2020nc", "bt2020c", "bt2020"):
        return "bt2020"
    if tag in ("smpte240m",):
        return "smpte240m"
    return "bt709" if long_edge >= 1280 else "bt601"


SCALE_VT = "scale_vt=color_matrix=bt709:color_primaries=bt709:color_transfer=bt709"
"""The VideoToolbox conversion to BT.709 SDR; it keeps the frame's bit depth."""


def vt_format(bit_depth: int) -> str:
    """The software pixel format VideoToolbox frames of a bit depth download to and upload from."""
    return "p010le" if bit_depth > 8 else "nv12"


def route_filters(
    route: str, *, bit_depth: int = 10, upload: bool = False
) -> tuple[list[str], list[str]]:
    """Input options and filters that convert an HLG or PQ stream to BT.709 SDR by one route.

    For ``scale_vt`` the frames download as ``nv12`` from an 8-bit source and
    ``p010le`` above 8 bits, the formats VideoToolbox keeps. By default the
    decoder hands VideoToolbox frames to the filter. ``upload`` is for a codec
    or a frame size VideoToolbox does not decode (FFV1, very small frames):
    the file is decoded in software and each frame uploaded before
    ``scale_vt``. Both give the same pixels, because both decoders are exact.
    """
    if route == "scale_vt":
        sw = vt_format(bit_depth)
        if upload:
            return (
                ["-init_hw_device", "videotoolbox=vt", "-filter_hw_device", "vt"],
                [f"format={sw}", "hwupload", SCALE_VT, "hwdownload", f"format={sw}"],
            )
        return (
            ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"],
            [SCALE_VT, "hwdownload", f"format={sw}"],
        )
    if route == "zscale":
        return (
            [],
            [
                "zscale=t=linear:npl=100",
                "format=gbrpf32le",
                "zscale=p=bt709",
                "tonemap=tonemap=hable:desat=0",
                "zscale=t=bt709:m=bt709:r=tv",
                "format=yuv420p10le",
            ],
        )
    if route == "libplacebo":
        return (
            [],
            [
                "libplacebo=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv:"
                "tonemapping=bt.2390:format=yuv420p10le",
            ],
        )
    raise InvalidInput(f"unknown HDR route {route!r}", fix="use zscale, libplacebo or scale_vt")


def source_bit_depth(bit_depth: int | None, pix_fmt: str | None) -> int:
    """Bits per sample of a video stream: the probed value, else the number in its pixel format, else 8."""
    if bit_depth:
        return int(bit_depth)
    digits = "".join(ch if ch.isdigit() else " " for ch in (pix_fmt or "")).split()
    deep = [int(d) for d in digits if int(d) in (9, 10, 12, 14, 16)]
    return deep[-1] if deep else 8


def transpose_filters(rotation: int) -> list[str]:
    """Filters that turn a stored picture upright for a display rotation (probe's convention, 0 to 270)."""
    rotation %= 360
    if rotation == 270:
        return ["transpose=clock"]
    if rotation == 90:
        return ["transpose=cclock"]
    if rotation == 180:
        return ["hflip", "vflip"]
    return []


def decode_args(
    leaf: Leaf,
    path: ff.Arg,
    first: int,
    count: int,
    *,
    region: tuple[int, int, int, int] | None = None,
    upload: bool = False,
) -> tuple[list[ff.Arg], int, int]:
    """ffmpeg arguments that decode ``count`` source frames from frame ``first`` as RGB.

    With the ffmpeg scaler the frames come out cropped and scaled to the
    leaf's size. With the Pillow scaler they come out as ``region`` (or the
    leaf's region) at full resolution. ``upload`` picks the software-decode
    form of the ``scale_vt`` route (:func:`route_filters`). Returns the
    arguments and the frame width and height.
    """
    if leaf.fps is None:
        raise InvalidInput("a clip leaf needs a frame rate")
    fps = e.parse_fps(leaf.fps)
    start = video_start_time(path) + float(Fraction(first) / fps)
    in_args: list[ff.Arg] = ["-noautorotate"]
    chain: list[str] = []
    route_chain: list[str] = []
    if leaf.apply_route and leaf.route:
        extra, route_chain = route_filters(leaf.route, bit_depth=leaf.depth, upload=upload)
        in_args += extra
    if first > 0:
        seek = float(Fraction(first) / fps) - SEEK_MARGIN_S
        if seek > 0:
            in_args += ["-ss", f"{seek:.6f}", "-noaccurate_seek"]
    in_args += ["-copyts", "-i", path, "-map", "0:v:0", "-an", "-sn", "-dn"]
    chain.append(f"fps=fps={e.format_fps(fps)}:start_time={start:.9f}:round=near")
    chain += route_chain
    chain += transpose_filters(leaf.rotation)
    matrix = "bt709" if leaf.apply_route and leaf.route else leaf.matrix
    color_range = "tv" if leaf.apply_route and leaf.route else leaf.color_range
    if leaf.scaler == "ffmpeg":
        if leaf.crop is None:
            raise InvalidInput("a clip leaf needs a crop")
        x, y, w, h = leaf.crop
        width, height = leaf.size
        chain.append(f"crop={w}:{h}:{x}:{y}:exact=1")
        chain.append(
            f"scale={width}:{height}:flags={LANCZOS_FLAGS}:in_color_matrix={matrix}:in_range={color_range}"
        )
    else:
        box = region or leaf.region
        if box is None:
            raise InvalidInput("a Pillow-scaled clip leaf needs a region")
        x, y, w, h = box
        width, height = w, h
        chain.append(f"crop={w}:{h}:{x}:{y}:exact=1")
        chain.append(f"scale=flags={LANCZOS_FLAGS}:in_color_matrix={matrix}:in_range={color_range}")
    chain.append("format=rgb24")
    args = [
        *in_args,
        "-vf",
        ",".join(chain),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(count),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    return args, width, height


def decode_frames(
    leaf: Leaf,
    path: ff.Arg,
    first: int,
    count: int,
    *,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[Generator[bytes, None, None], int, int]:
    """Decode ``count`` source frames from frame ``first`` as RGB, one frame at a time.

    The frames are those of :func:`decode_args`. For a clip read through the
    ``scale_vt`` route, VideoToolbox decodes first; when that fails before the
    first frame (a codec or a frame size it does not decode), the file is
    decoded in software and uploaded instead. When both fail, the route is
    unavailable for this file and :class:`cutscene.core.ffmpeg.Unavailable`
    says so. Returns the frames and their width and height. A
    :class:`cutscene.safefs.FileArg` given as ``path`` is read by descriptor
    and closed when the frames run out or the generator is closed.
    """
    variants = [False]
    if leaf.apply_route and leaf.route == "scale_vt":
        variants = [False, True]
    args, width, height = decode_args(leaf, path, first, count, region=region)
    arg_sets = [args] + [
        decode_args(leaf, path, first, count, region=region, upload=up)[0] for up in variants[1:]
    ]
    owned = path if isinstance(path, safefs.FileArg) else None
    return _first_that_decodes(arg_sets, width * height * 3, leaf.route, owned), width, height


def _first_that_decodes(
    arg_sets: Sequence[list[ff.Arg]],
    frame_bytes: int,
    route: str | None,
    owned: safefs.FileArg | None = None,
) -> Generator[bytes, None, None]:
    try:
        yield from _decode_first(arg_sets, frame_bytes, route)
    finally:
        if owned is not None:
            owned.close()


def _decode_first(
    arg_sets: Sequence[list[ff.Arg]], frame_bytes: int, route: str | None
) -> Generator[bytes, None, None]:
    last_error: ff.FFmpegError | None = None
    for args in arg_sets:
        frames = stream_frames(args, frame_bytes)
        yielded = False
        try:
            for buf in frames:
                yielded = True
                yield buf
            return
        except ff.FFmpegError as exc:
            if yielded:
                raise
            last_error = exc
        finally:
            frames.close()
    assert last_error is not None
    if len(arg_sets) > 1 and route is not None:
        raise ff.Unavailable(
            f"the {route} HDR route",
            "VideoToolbox (macOS)",
            f"neither a VideoToolbox decode nor a software decode with upload converted this "
            f"file: {last_error.stderr_tail.splitlines()[-1] if last_error.stderr_tail else 'no stderr'}",
            fix="install an ffmpeg build with zscale (--enable-libzimg) or libplacebo, "
            "such as the Homebrew ffmpeg formula, so a software HDR route is used",
        ) from last_error
    raise last_error


def resize_box(
    image: Image.Image, size: tuple[int, int], box: tuple[float, float, float, float]
) -> Image.Image:
    """Cut ``box`` (x, y, w, h) out of an image and resize it to ``size`` with Lanczos, in one resample."""
    x, y, w, h = box
    return image.resize(size, Image.Resampling.LANCZOS, box=(x, y, x + w, y + h))


def crop_resize_rgb(
    frame: np.ndarray, crop: tuple[int, int, int, int], size: tuple[int, int]
) -> np.ndarray:
    """The Pillow path for one decoded region: crop in region pixels, then a Lanczos resize."""
    x, y, w, h = crop
    img = Image.fromarray(frame[y : y + h, x : x + w])
    if img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    out: np.ndarray = np.asarray(img, dtype=np.uint8)
    return out


# ---------------------------------------------------------------- photos and cards


@lru_cache(maxsize=16)
def _still_cached(path: str, size: int, mtime_ns: int) -> Image.Image:
    if path.lower().endswith((".heic", ".heif")):
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            from cutscene.errors import Unavailable

            raise Unavailable(
                f"{Path(path).name} is HEIC, and reading HEIC needs pillow-heif",
                feature="heif",
                fix="pip install 'cutscene[photo]'",
            ) from None
    with safefs.open_read(Path(path)) as handle, Image.open(handle) as opened:
        img = ImageOps.exif_transpose(opened) or opened.copy()
        img.load()
        icc = img.info.get("icc_profile")
        if icc:
            try:
                import io

                from PIL import ImageCms

                src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                dst = ImageCms.createProfile("sRGB")
                mode = "RGBA" if img.mode in ("RGBA", "LA", "PA") else "RGB"
                img = ImageCms.profileToProfile(img.convert(mode), src, dst, outputMode=mode)
            except Exception:
                img = img.copy()
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            ground = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            ground.alpha_composite(rgba)
            return ground.convert("RGB")
        return img.convert("RGB")


def load_still(path: Path) -> Image.Image:
    """A photo in display orientation (EXIF applied), converted to sRGB when it carries an ICC profile."""
    st = os.stat(path)
    return _still_cached(str(path), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=16)
def _card_cached(path: str, size: int, mtime_ns: int, ground: str) -> Image.Image:
    with safefs.open_read(Path(path)) as handle, Image.open(handle) as opened:
        img = opened.convert("RGBA")
    base = Image.new("RGBA", img.size, (*hex_rgb(ground), 255))
    base.alpha_composite(img)
    return base.convert("RGB")


def load_card(path: Path, ground: str) -> Image.Image:
    """A card PNG flattened onto ``ground``."""
    st = os.stat(path)
    return _card_cached(str(path), st.st_size, st.st_mtime_ns, ground)


def hex_rgb(color: str) -> tuple[int, int, int]:
    """``#RRGGBB`` as three integers."""
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


# ---------------------------------------------------------------- frame maps with handles


def _rate_at(seg: e.ClipSegment, position: float, src_fps: Fraction, tl_fps: Fraction) -> float:
    """Source frames per output frame at a position of a clip, after any duration fit."""
    keys = e.speed_keys(seg.speed)
    speed = keys[0][1]
    for (p0, s0), (p1, s1) in zip(keys, keys[1:], strict=False):
        if p0 <= position <= p1:
            speed = s0 if p1 <= p0 else s0 + (s1 - s0) * (position - p0) / (p1 - p0)
            break
        speed = s1
    return speed * e.speed_scale(seg) * float(src_fps) / float(tl_fps)


def extended_frames(
    seg: e.ClipSegment,
    *,
    body: int,
    head: int,
    tail: int,
    timeline_fps: Fraction,
    source_fps: Fraction,
    source_frames: int | None,
) -> list[int]:
    """Source frames for a clip's body plus ``head`` frames before its in point and ``tail`` after its out point.

    The body is :func:`cutscene.core.edl.frame_map`. Handles continue at the
    speed the clip has at its edge, for a dissolve or a spin that plays past
    the in or out point. Every index is clamped to the source.
    """
    last = max((source_frames or 1) - 1, 0) if source_frames is not None else None
    body_map = e.frame_map(
        seg,
        out_frames=body,
        timeline_fps=timeline_fps,
        source_fps=source_fps,
        source_frames=source_frames,
    )
    in_frame = e.snap_source_frame(seg.in_, source_fps)
    out: list[int] = []
    if head > 0:
        rate = _rate_at(seg, 0.0, source_fps, timeline_fps)
        for h in range(head, 0, -1):
            out.append(max(in_frame + math.floor(-h * rate + 1e-6), 0))
    out.extend(body_map)
    if tail > 0:
        rate = _rate_at(seg, 1.0, source_fps, timeline_fps)
        if isinstance(seg.speed, (int, float)):
            if seg.duration is not None:
                per = (e.to_fraction(seg.out) - e.to_fraction(seg.in_)) / e.to_fraction(
                    seg.duration
                )
            else:
                per = e.to_fraction(seg.speed)
            per_frame = per * source_fps / timeline_fps
            for t in range(tail):
                out.append(in_frame + math.floor(per_frame * (body + t)))
        else:
            advanced = (seg.out - seg.in_) * float(source_fps)
            for t in range(tail):
                out.append(in_frame + math.floor(advanced + t * rate + 1e-6))
    if last is not None:
        out = [min(max(v, 0), last) for v in out]
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            out[i] = out[i - 1]
    return out


def constant_frames(
    in_s: float,
    speed: float,
    count: int,
    *,
    timeline_fps: Fraction,
    source_fps: Fraction,
    source_frames: int | None,
) -> list[int]:
    """Source frames of a cutaway: from ``in_s`` at one constant speed, frame selection only."""
    first = e.snap_source_frame(in_s, source_fps)
    per_frame = e.to_fraction(speed) * source_fps / timeline_fps
    out = [first + math.floor(per_frame * j) for j in range(count)]
    if source_frames is not None:
        last = max(source_frames - 1, 0)
        out = [min(max(v, 0), last) for v in out]
    return out


# ---------------------------------------------------------------- transitions


def blend(out_rgb: np.ndarray, in_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """A dissolve frame: ``alpha`` of the incoming picture over the outgoing one, rounded to 8 bits."""
    a = np.float32(alpha)
    mixed = out_rgb.astype(np.float32) * (np.float32(1.0) - a) + in_rgb.astype(np.float32) * a
    out: np.ndarray = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out


def dip(rgb: np.ndarray, color: tuple[int, int, int], amount: float) -> np.ndarray:
    """A picture faded toward a color by ``amount`` (0 untouched, 1 all color)."""
    a = np.float32(amount)
    target = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    mixed = rgb.astype(np.float32) * (np.float32(1.0) - a) + target * a
    out: np.ndarray = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out


def cover_zoom(angle_deg: float, width: int, height: int) -> float:
    """The scale at which a picture turned by ``angle_deg`` still covers its whole frame."""
    t = math.radians(abs(angle_deg))
    c, s = math.cos(t), math.sin(t)
    return max(c + (height / width) * s, (width / height) * s + c, 1.0)


def spin_params(
    k: int, before: int, after: int, degrees: float
) -> tuple[dict[str, float] | None, dict[str, float] | None, float]:
    """The outgoing and incoming sides of a spin at transition frame ``k``, and the incoming weight.

    The outgoing picture turns from 0 to ``degrees`` at the cut and keeps
    turning; the incoming one turns from ``-degrees`` at the cut to 0. Both
    push in just enough to cover the frame and blur with their turn. The two
    pictures cross over the middle third of the transition; outside it only
    one side shows, and its side is None in the result.
    """
    n = max(before + after, 1)
    u = (k + 0.5) / n
    t = min(max((u - 1.0 / 3.0) * 3.0, 0.0), 1.0)
    alpha = t * t * (3.0 - 2.0 * t)
    out_side: dict[str, float] | None = None
    in_side: dict[str, float] | None = None
    if alpha < 1.0:
        angle = degrees * (2.0 * u) ** 2
        out_side = {
            "angle": round(angle, 4),
            "blur": round(SPIN_BLUR * min(angle / degrees, 2.0), 6),
        }
    if alpha > 0.0:
        angle = -degrees * (2.0 * (1.0 - u)) ** 2
        in_side = {
            "angle": round(angle, 4),
            "blur": round(SPIN_BLUR * min(abs(angle) / degrees, 2.0), 6),
        }
    return out_side, in_side, round(alpha, 6)


def spin_frame(rgb: np.ndarray, angle: float, blur: float) -> np.ndarray:
    """Turn a picture about its center, push in to cover the frame, and blur it."""
    height, width = rgb.shape[0], rgb.shape[1]
    zoom = cover_zoom(angle, width, height)
    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    cx, cy = width / 2.0, height / 2.0
    # Inverse map: output (x, y) -> input = R(-t) (p - c) / zoom + c
    a = c / zoom
    b = s / zoom
    d = -s / zoom
    ee = c / zoom
    coeffs = (a, b, cx - a * cx - b * cy, d, ee, cy - d * cx - ee * cy)
    img = Image.fromarray(rgb).transform(
        (width, height), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC
    )
    radius = blur * min(width, height)
    if radius >= 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    out: np.ndarray = np.asarray(img, dtype=np.uint8)
    return out


def composite_region(
    base: np.ndarray, top: np.ndarray, x: int, y: int, alpha: np.ndarray | float
) -> np.ndarray:
    """Place ``top`` at (x, y) over ``base`` with an alpha (a number, or a height x width x 1 array), clipped to the frame."""
    bh, bw = base.shape[0], base.shape[1]
    th, tw = top.shape[0], top.shape[1]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + tw, bw), min(y + th, bh)
    if x1 <= x0 or y1 <= y0:
        return base
    out = base if base.flags.writeable else base.copy()
    tx0, ty0 = x0 - x, y0 - y
    region_top = np.asarray(top[ty0 : ty0 + (y1 - y0), tx0 : tx0 + (x1 - x0)], dtype=np.float32)
    region_base = out[y0:y1, x0:x1].astype(np.float32)
    if isinstance(alpha, np.ndarray):
        a = alpha[ty0 : ty0 + (y1 - y0), tx0 : tx0 + (x1 - x0)]
    else:
        a = np.float32(alpha)
    mixed = region_base + (region_top - region_base) * a
    out[y0:y1, x0:x1] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- evaluation for reference frames


@dataclass
class EvalContext:
    """What :func:`evaluate` needs to make pixels from transforms: the table and a way to find files."""

    transforms: dict[str, dict[str, Any]]
    resolve: Callable[[str], Path]
    """Display path to a real path the renderer may read."""
    look: bool = True
    config: Config | None = None
    """The roots a LUT in a rebuilt look is opened through."""
    look_filters: Callable[[Leaf], Sequence[str]] | None = None
    """The filter strings of a leaf's look, rebuilt through M6's allowlist.

    A receipt's ``look_filters`` are a record of what ran, never an ffmpeg
    argument: a receipt on disk can be edited. Without this a graded leaf is
    refused.
    """
    missing_card: Callable[[Leaf], Path] | None = None
    missing_proxy: Callable[[Leaf], Path] | None = None
    ground: str = "#000000"
    cache: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)


_DECODED: dict[tuple[str, str, int], np.ndarray] = {}
_DECODED_LOCK = threading.Lock()
_DECODED_MAX = 3 * (2 * REFERENCE_WINDOW + 1)


def _decoded_frame(leaf: Leaf, path: Path, frame: int) -> np.ndarray:
    """One decoded (cropped and scaled, ungraded) source frame of a clip leaf.

    The frames around it are decoded in the same pass and kept in a small
    cache, because the provenance check asks for a frame and its neighbors.
    """
    plain = dict(leaf.transform())
    plain.pop("look", None)
    plain.pop("look_filters", None)
    key_base = json.dumps(plain, sort_keys=True)
    st = os.stat(path)
    file_key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    with _DECODED_LOCK:
        hit = _DECODED.get((key_base, file_key, frame))
    if hit is not None:
        return hit
    first = max(frame - REFERENCE_WINDOW, 0)
    count = frame - first + REFERENCE_WINDOW + 1
    frames, fw, fh = decode_frames(leaf, safefs.open_arg(path), first, count)
    decoded = [np.frombuffer(buf, dtype=np.uint8).reshape(fh, fw, 3) for buf in frames]
    if len(decoded) <= frame - first:
        raise ToolError(
            f"source frame {frame} of {leaf.file} could not be decoded",
            code="ffmpeg_failed",
        )
    with _DECODED_LOCK:
        for offset, arr in enumerate(decoded):
            _DECODED[(key_base, file_key, first + offset)] = arr
        while len(_DECODED) > _DECODED_MAX:
            _DECODED.pop(next(iter(_DECODED)))
    return decoded[frame - first]


def _leaf_pixels(leaf: Leaf, ref: FrameRef, ctx: EvalContext) -> np.ndarray:
    key = (transform_id(leaf.transform()), ref.frame)
    if key in ctx.cache:
        return ctx.cache[key]
    try:
        path = ctx.resolve(leaf.file)
        if not path.exists():
            raise NotFound(leaf.file)
    except NotFound:
        if leaf.kind == "card" and ctx.missing_card is not None:
            path = ctx.missing_card(leaf)
        elif leaf.proxy_of is not None and ctx.missing_proxy is not None:
            path = ctx.missing_proxy(leaf)
        else:
            raise
    width, height = leaf.size
    if leaf.kind == "clip":
        arr = _decoded_frame(leaf, path, ref.frame)
        if leaf.scaler == "pillow":
            assert leaf.crop is not None and leaf.region is not None
            rx, ry, _, _ = leaf.region
            x, y, w, h = leaf.crop
            arr = crop_resize_rgb(arr, (x - rx, y - ry, w, h), leaf.size)
    elif leaf.kind == "still":
        assert leaf.crop is not None
        img = load_still(path)
        sx, sy, sw, sh = (float(v) for v in leaf.crop)
        arr = np.asarray(resize_box(img, leaf.size, (sx, sy, sw, sh)), dtype=np.uint8)
    else:
        assert leaf.window is not None
        img = load_card(path, ctx.ground)
        arr = np.asarray(resize_box(img, leaf.size, leaf.window), dtype=np.uint8)
    if ctx.look and (leaf.look is not None or leaf.look_filters):
        if ctx.look_filters is None:
            raise Refused(
                f"the receipt lists a grade for {leaf.file}, and no edit list is at hand to rebuild it",
                code="look_not_allowed",
                fix="keep edl.json beside receipt.json, or render again",
            )
        chain = list(ctx.look_filters(leaf))
        if chain:
            data = apply_look_frame(arr.tobytes(), width, height, chain, config=ctx.config)
            arr = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    ctx.cache[key] = arr
    return arr


def evaluate(tid: str, refs: Iterator[FrameRef], ctx: EvalContext) -> np.ndarray:
    """Pixels of one transform, taking source frames from ``refs`` in order (outgoing first)."""
    t = ctx.transforms.get(tid)
    if t is None:
        raise NotFound(f"transform {tid} is not in the receipt")
    op = t.get("op")
    if op is None:
        leaf = Leaf.from_transform(t)
        ref = next(refs, None)
        if ref is None:
            raise InvalidInput(
                f"transform {tid} needs more source frames than its provenance row lists",
                fix="render again; the receipt and provenance.csv do not belong together",
            )
        return _leaf_pixels(leaf, ref, ctx)
    parts = [str(p) for p in t.get("parts", [])]
    if op == "dissolve":
        a = evaluate(parts[0], refs, ctx)
        b = evaluate(parts[1], refs, ctx)
        return blend(a, b, float(t["alpha"]))
    if op == "spin":
        pictures: list[np.ndarray] = []
        sides = [s for s in (t.get("out"), t.get("in")) if s is not None]
        for part, side in zip(parts, sides, strict=True):
            pic = evaluate(part, refs, ctx)
            pictures.append(spin_frame(pic, float(side["angle"]), float(side["blur"])))
        if len(pictures) == 2:
            return blend(pictures[0], pictures[1], float(t["alpha"]))
        return pictures[0]
    if op == "dip":
        pic = evaluate(parts[0], refs, ctx)
        return dip(pic, hex_rgb(str(t["color"])), float(t["amount"]))
    if op == "cutaway":
        base = evaluate(parts[0], refs, ctx)
        top = evaluate(parts[1], refs, ctx)
        x, y, _, _ = (int(v) for v in t["rect"])
        return composite_region(base.copy(), top, x, y, float(t["alpha"]))
    if op == "place":
        top = evaluate(parts[0], refs, ctx)
        width, height = (int(v) for v in t["size"])
        x, y, _, _ = (int(v) for v in t["rect"])
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        return composite_region(canvas, top, x, y, 1.0)
    if op == "graphic":
        next(refs, None)
        path = ctx.resolve(str(t["png"]))
        with safefs.open_read(path) as handle, Image.open(handle) as opened:
            img = opened.convert("RGB")
        size = t["size"]
        if img.size != (int(size[0]), int(size[1])):
            img = img.resize((int(size[0]), int(size[1])), Image.Resampling.LANCZOS)
        graphic: np.ndarray = np.asarray(img, dtype=np.uint8)
        return graphic
    raise InvalidInput(f"transform {tid} has an unknown operation {op!r}")

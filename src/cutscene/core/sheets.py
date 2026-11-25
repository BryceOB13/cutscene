"""Contact sheets: one PNG of labeled frames from one or more videos or photos.

Module M1 (docs/internals/contracts.md section 6). A sheet lets an agent see many frames for
the price of one image instead of decoding video. Each tile shows a frame in
display orientation with its source time drawn in the top-left corner, and,
when the sheet covers several files, the file's index (``f0``, ``f1``, ...)
into the result's ``files`` list.

What is shown:

- One file: the given ``times``, or one frame every ``every_s`` seconds, or
  ``count`` evenly spaced frames (12 when none of the three is given), within
  ``start`` and ``end``. Evenly spaced frames sit at the centers of ``count``
  equal parts of the span, and generated times are moved to the start of the
  frame they fall in, so a label is that frame's own timestamp. A time the
  caller gave is kept as given and the tile shows the frame on screen at it.
- Several files: ``count`` frames from each (1 when not given, at the middle
  of the file), or one every ``every_s``, in the order given.
- A photo is one tile, labeled only with its file index, and its time is 0.

At most 64 tiles; frames beyond that are counted in ``dropped``. The tile
width shrinks until the sheet's long edge is at most 1568 px. Tiles of one
sheet share a cell height; a tile shorter than its cell is centered in it.

HDR sources (HLG or PQ) are converted to BT.709 SDR for viewing through the
first HDR route this ffmpeg has, in the renderer's order of preference:
``zscale`` with ``tonemap``, ``libplacebo``, then VideoToolbox ``scale_vt``.
Without any route the call answers ``unavailable`` (feature ``hdr``), because
an unconverted HLG frame looks flat and would mislead a grading decision.

Sheets are cached in the ``sheets`` namespace, keyed by every file's real
path, size and modification time, the tile times, the layout and the HDR
route, so a repeated call returns the same PNG without decoding.

Error codes this module raises: ``invalid_input`` (conflicting or
out-of-range options), ``no_picture`` (an audio file), ``no_frame`` (ffmpeg
decoded no frame at a time), ``not_found``, the path refusals and
``unavailable`` for ``hdr`` and ``heif``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import stat
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from cutscene import safefs
from cutscene.config import Config, cache_key
from cutscene.core import ffmpeg
from cutscene.core.probe import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _open_image,
    _read_cache_json,
    _resolve_media,
    expand_paths,
    media_arg,
    probe_file,
)
from cutscene.errors import Cancelled, InvalidInput, NotFound, ToolError, Unavailable
from cutscene.schemas.media import ContactSheet, MediaInfo, ProbeSkip, SheetTile
from cutscene.schemas.tools import LINE_LIMIT, ContactSheetInput, ContactSheetOutput
from cutscene.tokens import fit_tokens
from cutscene.tools.registry import ToolContext, ToolResult, tool

__all__ = [
    "DEFAULT_COUNT",
    "MAX_LONG_EDGE",
    "MAX_TILES",
    "contact_sheet",
    "contact_sheet_tool",
    "frame_at",
    "hdr_route",
    "image_tokens",
]

log = logging.getLogger("cutscene.sheets")

MAX_TILES = 64
"""Most tiles on one sheet."""

MAX_LONG_EDGE = 1568
"""Longest side of a sheet in pixels: the standard-tier edge limit above which a provider scales an image down."""

DEFAULT_COUNT = 12
"""Frames shown from one file when no times, interval or count is given."""

SHEET_CACHE_VERSION = 1
GAP = 4
BACKGROUND = (18, 18, 18)
MIN_TILE_WIDTH = 16

MAX_DEFAULT_TILE_WIDTH = 960
"""Widest tile a default sheet starts from before the profile's image budget narrows it."""
FRAME_TIMEOUT_S = 120.0
SHEET_WORKERS = 4
SHEET_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
_SHEET_SCHEMA = "cutscene.sheet-entry/1"
_SKIPS_SCHEMA = "cutscene.sheet-skips/1"
SKIPS_SHOWN = 5
"""Skipped paths a ``not_found`` error lists before it counts the rest."""
_STDERR_LINES = 4
_STDERR_LINE_CHARS = 160

ProgressFn = Callable[[float, float | None, str], None]


# ---------------------------------------------------------------- image tokens


def _anthropic_resized(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The size Claude resizes an image to before padding (the published reference implementation)."""

    def fits(w: int, h: int) -> bool:
        return (
            math.ceil(w / 28) * 28 <= max_edge
            and math.ceil(h / 28) * 28 <= max_edge
            and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        rh, rw = _anthropic_resized(height, width, max_edge, max_tokens)
        return rw, rh
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def image_tokens(width: int, height: int) -> dict[str, int]:
    """Estimated input tokens one image of ``width`` x ``height`` costs, by provider.

    ``anthropic``: Claude's high-resolution tier (Claude 4.7 and later
    models). The image is resized to the largest aspect-preserving size whose
    sides, padded up to a multiple of 28, are at most 2,576 px and whose cost
    of one token per 28 x 28 patch, ``ceil(w / 28) * ceil(h / 28)``, is at
    most 4,784; the cost is then counted on that size. Source: "Vision",
    section "Resolution and token cost", and "Coordinates and bounding
    boxes", section "How Claude resizes and pads images", at
    platform.claude.com/docs/en/build-with-claude/vision and
    .../vision-coordinates, read Nov 24, 2026. On the standard tier (older
    models: 1,568 px and 1,568 tokens) a 1568 x 1176 sheet costs 1,564
    tokens instead of 2,352.

    ``openai``: the patch rule of the GPT-5.6 family at the default detail
    (``auto``, the same as ``original``): the image keeps its size unless a
    side exceeds 65,535 px, costs one patch per 32 x 32 block,
    ``ceil(w / 32) * ceil(h / 32)``, times the multiplier 1.2, rounded up.
    Source: "Images and vision", section on calculating costs, at
    developers.openai.com/api/docs/guides/images-vision, read Nov 24, 2026.
    """
    if width < 1 or height < 1:
        raise ValueError(f"image size must be positive, not {width}x{height}")
    rw, rh = _anthropic_resized(width, height, 2576, 4784)
    anthropic = math.ceil(rw / 28) * math.ceil(rh / 28)
    ow, oh = width, height
    if max(ow, oh) > 65535:
        scale = 65535 / max(ow, oh)
        ow, oh = max(1, int(ow * scale)), max(1, int(oh * scale))
    patches = math.ceil(ow / 32) * math.ceil(oh / 32)
    openai = math.ceil(patches * 12 / 10)
    return {"anthropic": anthropic, "openai": openai}


# ---------------------------------------------------------------- decoding one frame


def hdr_route() -> str | None:
    """The HDR to SDR route this ffmpeg has, in the renderer's order of preference, or None."""
    routes = ffmpeg.capabilities().hdr_routes
    for route in ffmpeg.HDR_ROUTES:
        if route in routes:
            return route
    return None


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _display_size(info: MediaInfo) -> tuple[int, int]:
    if info.video is None:
        raise InvalidInput(
            f"{info.path} has no picture: it is an audio file",
            code="no_picture",
            fix="pass video or image files to contact_sheet",
            details={"path": info.path},
        )
    return info.video.width, info.video.height


def _tile_height(info: MediaInfo, width: int) -> int:
    dw, dh = _display_size(info)
    return _even(width * dh / dw)


def _fps(info: MediaInfo) -> Fraction | None:
    if info.video is None or info.video.fps is None:
        return None
    num, _, den = info.video.fps.partition("/")
    return Fraction(int(num), int(den))


def _frame_index(info: MediaInfo, time_s: float) -> int | None:
    """The frame on screen at ``time_s``, clamped to the file's frames."""
    rate = _fps(info)
    if rate is None:
        return None
    k = max(0, math.floor(time_s * float(rate) + 1e-6))
    frames = info.video.frames if info.video is not None else None
    if frames:
        k = min(k, frames - 1)
    return k


def _seek_for(info: MediaInfo, time_s: float) -> float:
    """A seek point that makes ffmpeg's accurate seek return the frame on screen at ``time_s``.

    ffmpeg drops frames whose timestamp is before the seek point, so seeking a
    quarter frame before frame k keeps frame k and drops frame k - 1 whatever
    the rounding of the stream's time base.
    """
    rate = _fps(info)
    k = _frame_index(info, time_s)
    if rate is None or k is None:
        return max(0.0, time_s)
    return max(0.0, (k - 0.25) / float(rate))


def _scale(width: int, height: int, info: MediaInfo, *, tagged_709: bool = False) -> str:
    """The final scale to the tile size, reading an untagged HD source as BT.709."""
    opts = [f"{width}:{height}", "flags=bicubic"]
    v = info.video
    if tagged_709:
        opts += ["in_color_matrix=bt709", "in_range=tv"]
    elif v is not None and v.color_matrix is None and min(v.stored_width, v.stored_height) >= 720:
        opts.append("in_color_matrix=bt709")
    return "scale=" + ":".join(opts)


def _rotate_filters(rotation: int) -> list[str]:
    """Software filters that turn a stored picture upright (ffprobe's -90, normalized 270, turns clockwise)."""
    return {90: ["transpose=cclock"], 180: ["hflip", "vflip"], 270: ["transpose=clock"]}.get(
        rotation, []
    )


def _frame_args(
    info: MediaInfo, real: Path, seek: float, width: int, height: int
) -> list[list[str]]:
    """ffmpeg argument lists to try in order for one frame as rgb24 at ``width`` x ``height``."""
    tail = ["-map", "0:v:0", "-frames:v", "1"]
    out = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    ss = ["-ss", f"{seek:.6f}"]
    src = ["-i", real.as_posix()]
    v = info.video
    if v is None or not v.hdr:
        return [[*ss, *src, *tail, "-vf", _scale(width, height, info), *out]]
    route = hdr_route()
    if route is None:
        ffmpeg.require("hdr")  # raises Unavailable naming the routes found and the install command
        return []
    sdr = _scale(width, height, info, tagged_709=True)
    if route == "zscale":
        chain = (
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p," + sdr
        )
        return [[*ss, *src, *tail, "-vf", chain, *out]]
    if route == "libplacebo":
        chain = (
            f"libplacebo=w={_even(width)}:h={_even(height)}:colorspace=bt709:color_primaries=bt709:"
            "color_trc=bt709:range=tv:tonemapping=auto:format=yuv420p," + sdr
        )
        return [[*ss, *src, *tail, "-vf", chain, *out]]
    # scale_vt: VideoToolbox converts and scales on the GPU; rotation runs in
    # software after the download because autorotate cannot follow hw frames.
    # The GPU stage works on even sides (nv12 and p010 are 4:2:0); the final
    # software scale brings the frame to the exact size asked for.
    stored_w, stored_h = (
        (_even(height), _even(width)) if v.rotation in (90, 270) else (_even(width), _even(height))
    )
    sw_format = "p010le" if (v.bit_depth or 8) > 8 else "nv12"
    convert = (
        f"scale_vt=w={stored_w}:h={stored_h}:color_matrix=bt709:"
        "color_primaries=bt709:color_transfer=bt709"
    )
    after = ",".join(["hwdownload", f"format={sw_format}", *_rotate_filters(v.rotation), sdr])
    hw_decode = [
        "-noautorotate",
        "-hwaccel",
        "videotoolbox",
        "-hwaccel_output_format",
        "videotoolbox_vld",
        *ss,
        *src,
        *tail,
        "-vf",
        f"{convert},{after}",
        *out,
    ]
    sw_decode = [
        "-noautorotate",
        "-init_hw_device",
        "videotoolbox=vt",
        "-filter_hw_device",
        "vt",
        *ss,
        *src,
        *tail,
        "-vf",
        f"format={sw_format},hwupload,{convert},{after}",
        *out,
    ]
    return [hw_decode, sw_decode]


def _stderr_tail(exc: ffmpeg.FFmpegError) -> str:
    """The last few lines of ffmpeg's stderr, each cut to 160 characters, for an error's details."""
    lines = [line.strip() for line in (exc.stderr_tail or "").splitlines() if line.strip()]
    return "\n".join(line[:_STDERR_LINE_CHARS] for line in lines[-_STDERR_LINES:])


def _decode_failed(
    info: MediaInfo, real: Path, time_s: float, exc: ffmpeg.FFmpegError
) -> Exception:
    """A short error for a frame ffmpeg could not decode.

    ffmpeg's own message carries its whole stderr; this one names the file and
    the time and keeps four stderr lines, so the envelope stays inside the
    500-token error budget. When the only HDR route is VideoToolbox's
    ``scale_vt`` and it failed, the machine cannot convert HDR for viewing (a
    sandbox or a session without GPU access, say), so the answer is
    ``unavailable`` with the command that installs a software route.
    """
    name = safefs.short_path(real.name, 80)
    details: dict[str, object] = {
        "tool": "ffmpeg",
        "returncode": exc.returncode,
        "stderr_tail": _stderr_tail(exc),
    }
    if info.video is not None and info.video.hdr and hdr_route() == "scale_vt":
        return Unavailable(
            f"the scale_vt HDR route could not convert {name} to SDR on this machine "
            f"(ffmpeg exit {exc.returncode}); VideoToolbox fails without GPU access, as in a sandbox",
            feature="hdr",
            fix=ffmpeg.FEATURES["hdr"].fix,
            details={**details, "route": "scale_vt"},
        )
    return ToolError(
        f"ffmpeg could not decode a frame of {name} at {time_s:.3f} s (exit {exc.returncode})",
        code="ffmpeg_failed",
        fix="check that the file plays, or probe it to see its streams; pass a time inside it",
        details=details,
    )


def _video_frame(
    info: MediaInfo,
    real: Path,
    time_s: float,
    width: int,
    height: int,
    config: Config | None = None,
) -> Image.Image:
    size = width * height * 3
    rate = _fps(info)
    step = 1.0 / float(rate) if rate else 0.04
    seek = _seek_for(info, time_s)
    # A container can claim a little more duration than it has frames; step
    # back a few frames, then half a second, before giving up.
    seeks = [seek] + [max(0.0, seek - d) for d in (2 * step, 8 * step, 0.5) if seek > 0]
    last_error: ffmpeg.FFmpegError | None = None
    for attempt in seeks:
        for args in _frame_args(info, real, attempt, width, height):
            try:
                with media_arg(real, config) as arg:
                    bound = [arg if a == real.as_posix() else a for a in args]
                    res = ffmpeg.run_ffmpeg(bound, timeout_s=FRAME_TIMEOUT_S)
            except ffmpeg.FFmpegTimeout:
                raise
            except ffmpeg.FFmpegError as exc:
                last_error = exc
                continue
            if len(res.stdout) >= size:
                return Image.frombytes("RGB", (width, height), res.stdout[:size])
            break
    if last_error is not None:
        raise _decode_failed(info, real, time_s, last_error)
    raise ToolError(
        f"ffmpeg decoded no frame of {real.name} at {time_s:.3f} s",
        code="no_frame",
        fix="ask for a time inside the file, at least one frame before its end",
        details={"time_s": time_s},
    )


def _image_frame(real: Path, width: int, height: int, config: Config | None) -> Image.Image:
    with _open_image(real, config) as img:
        upright = ImageOps.exif_transpose(img)
        rgb = upright.convert("RGB")
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    return rgb


def _frame(
    info: MediaInfo,
    real: Path,
    time_s: float,
    width: int,
    height: int,
    config: Config | None = None,
) -> Image.Image:
    if info.kind == "image":
        return _image_frame(real, width, height, config)
    return _video_frame(info, real, time_s, width, height, config)


_PROBE_MEMO: dict[tuple[str, int, int], MediaInfo] = {}
_PROBE_MEMO_SIZE = 256


def _probe_memo(real: Path) -> MediaInfo:
    """probe_file without a config, remembered per (path, size, mtime_ns) for this process."""
    try:
        st = real.stat()
    except OSError:
        return probe_file(real)
    key = (real.as_posix(), st.st_size, st.st_mtime_ns)
    hit = _PROBE_MEMO.get(key)
    if hit is not None:
        return hit
    info = probe_file(real)
    if len(_PROBE_MEMO) >= _PROBE_MEMO_SIZE:
        _PROBE_MEMO.clear()
    _PROBE_MEMO[key] = info
    return info


def frame_at(path: Path, time_s: float, *, width: int | None = None) -> Image.Image:
    """One decoded frame of a video, or a photo, in display orientation, as an RGB Pillow image.

    ``path`` is a real path the caller already resolved. The frame is the one
    on screen at ``time_s``. ``width`` scales it to that many pixels with the
    aspect ratio kept (the height rounded to the nearest pixel); without it
    the frame has the file's exact display size, odd sides included. HDR
    frames are converted to BT.709 SDR as on a contact sheet. The probe of a
    file is kept in memory while its size and modification time stay the
    same, so a caller that asks for many frames runs ffprobe once. Raises
    ``no_picture`` for an audio file.

    The path's links are resolved once on entry; after that the file is
    opened without following links and checked again before each ffmpeg
    call, so every read sees the same file.
    """
    real = _resolve_media(path, None)
    info = _probe_memo(real)
    dw, dh = _display_size(info)
    if width is not None:
        if width < 1:
            raise InvalidInput(f"width {width} is below 1", fix="use width 320")
        w, h = int(width), max(1, round(width * dh / dw))
    else:
        w, h = dw, dh
    return _frame(info, real, float(time_s), w, h)


# ---------------------------------------------------------------- planning the tiles


@dataclass(frozen=True)
class _Planned:
    file: int
    time_s: float


def _length(info: MediaInfo) -> float | None:
    """How long a file's pictures last: the video stream's frames over its rate, else the container duration.

    The container can be longer than the video when the audio runs past it;
    a tile placed past the last video frame would show nothing.
    """
    rate = _fps(info)
    if info.video is not None and info.video.frames and rate:
        return float(Fraction(info.video.frames) / rate)
    return info.duration_s


def _span(info: MediaInfo, start: float | None, end: float | None) -> tuple[float, float]:
    duration = _length(info)
    if duration is None or duration <= 0:
        raise InvalidInput(
            f"{info.path} reports no duration, so frames cannot be placed",
            fix="pass times within the file's length",
            details={"path": info.path},
        )
    lo = start or 0.0
    hi = duration if end is None else min(end, duration)
    if lo >= duration:
        raise InvalidInput(
            f"start {lo:g} s is past the end of {info.path} ({duration:.3f} s)",
            fix=f"use a start below {duration:.3f}",
            details={"path": info.path, "duration_s": round(duration, 3)},
        )
    if hi <= lo:
        raise InvalidInput(
            f"end {hi:g} s is not after start {lo:g} s",
            fix=f"use an end above {lo:g} and at most {duration:.3f}",
            details={"path": info.path},
        )
    return lo, hi


def _snap(info: MediaInfo, time_s: float) -> float:
    rate = _fps(info)
    k = _frame_index(info, time_s)
    if rate is None or k is None:
        return time_s
    return float(Fraction(k) / rate)


def _times_for(
    info: MediaInfo,
    *,
    times: Sequence[float] | None,
    every_s: float | None,
    count: int | None,
    start: float | None,
    end: float | None,
    several: bool,
) -> tuple[list[float], int]:
    """Tile times for one file, at most MAX_TILES, and how many more were asked for."""
    if info.kind == "image":
        return [0.0], 0
    lo, hi = _span(info, start, end)
    if times is not None:
        duration = _length(info) or hi
        bad = [t for t in times if t < 0 or t > duration]
        if bad:
            raise InvalidInput(
                f"{len(bad)} time(s) fall outside {info.path}, which is {duration:.3f} s long; first: {bad[0]:g}",
                fix=f"use times from 0 to {duration:.3f}",
                details={"path": info.path, "duration_s": round(duration, 3)},
            )
        kept = [float(t) for t in times if lo <= t <= hi]
        if not kept:
            raise InvalidInput(
                f"no time falls between start {lo:g} and end {hi:g}",
                fix="widen start and end, or give times inside them",
            )
        return kept[:MAX_TILES], max(0, len(kept) - MAX_TILES)
    if every_s is not None:
        total = max(1, math.ceil((hi - lo) / every_s - 1e-9))
        raw = [lo + i * every_s for i in range(min(total, MAX_TILES))]
        dropped = max(0, total - MAX_TILES)
    else:
        n = count if count is not None else (1 if several else DEFAULT_COUNT)
        raw = [lo + (i + 0.5) * (hi - lo) / n for i in range(min(n, MAX_TILES))]
        dropped = max(0, n - MAX_TILES)
    snapped: list[float] = []
    for t in raw:
        s = _snap(info, t)
        if not snapped or s != snapped[-1]:
            snapped.append(s)
    return snapped, dropped


def _layout(
    tile_heights: Callable[[int], list[int]],
    n: int,
    cols: int,
    tile_width: int,
    max_edge: int = MAX_LONG_EDGE,
) -> tuple[int, int, int, int, list[int]]:
    """Columns, rows, tile width, cell height and tile heights that keep the long edge within ``max_edge``.

    The tile width shrinks first. When even the smallest tile width cannot
    fit the asked columns (one column of 64 portrait tiles, say), the sheet
    takes one more column at a time until it fits, so the long edge limit
    always holds.
    """
    first = max(1, min(cols, n))
    fallback: tuple[int, int, int, int, list[int]] | None = None
    for c in range(first, n + 1):
        r = math.ceil(n / c)
        w = max(MIN_TILE_WIDTH, tile_width - tile_width % 2)
        while True:
            heights = tile_heights(w)
            cell = max(heights)
            sheet_w = c * w + (c + 1) * GAP
            sheet_h = r * cell + (r + 1) * GAP
            if max(sheet_w, sheet_h) <= max_edge:
                return c, r, w, cell, heights
            if w <= MIN_TILE_WIDTH:
                break
            factor = min(
                (max_edge - (c + 1) * GAP) / (c * w),
                (max_edge - (r + 1) * GAP) / (r * cell),
            )
            shrunk = int(w * factor) // 2 * 2
            w = max(MIN_TILE_WIDTH, min(shrunk, w - 2))
        if fallback is None:
            fallback = (c, r, w, cell, heights)
    # Only a picture more than about 90 times taller than wide gets here: one
    # tile of it at the smallest width is already taller than the limit.
    if fallback is None:
        raise InvalidInput("no layout fits the sheet", fix="pass fewer files or a count below 64")
    return fallback


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):
        return ImageFont.load_default()


def _label(tile: Image.Image, text: str) -> Image.Image:
    """Draw ``text`` in the tile's top-left corner, white on a translucent dark box."""
    size = max(10, round(tile.width / 16))
    font = _font(size)
    base = tile.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad = max(2, size // 4)
    left, top, right, bottom = draw.textbbox((pad, pad), text, font=font)
    draw.rectangle((0, 0, right + pad, bottom + pad), fill=(0, 0, 0, 170))
    draw.text((pad, pad), text, font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(base, overlay).convert("RGB")


def _time_text(info: MediaInfo, time_s: float) -> str:
    rate = _fps(info)
    decimals = 3 if rate is not None and float(rate) > 50 else 2
    return f"{time_s:.{decimals}f}s"


# ---------------------------------------------------------------- the sheet


def _is_plain_file(path: Path) -> bool:
    """True when ``path`` is a regular file itself, not a link to one."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


FILE_TOKENS = 20
"""Estimated tokens one file name in a sheet's ``files`` may take; a longer path keeps both ends."""


def _listed_files(sheet: ContactSheet, config: Config) -> tuple[list[str], list[int]]:
    """``files`` and ``file_of`` for a sheet over several files, capped as section 2 asks.

    At most ``LINE_LIMIT`` files are named, each cut to ``FILE_TOKENS``
    tokens. When the sheet covers more, the last entry says how many were
    left out and names a detail file in the ``sheets`` cache that lists every
    file and the file of every tile; ``file_of`` points the tiles of the
    files left out at that entry.
    """
    names = [fit_tokens(name, FILE_TOKENS) for name in sheet.sources]
    tiles = [t.file for t in sheet.tiles]
    if len(names) <= LINE_LIMIT:
        return names, tiles
    keep = LINE_LIMIT - 1
    text = json.dumps(
        {
            "files": list(sheet.sources),
            "tiles": [{"time_s": t.time_s, "file": sheet.sources[t.file]} for t in sheet.tiles],
        },
        indent=1,
        ensure_ascii=False,
    )
    detail = config.cache_path("sheets", cache_key("files", text), ".files.json")
    config.write_text(detail, text + "\n")
    rest = len(names) - keep
    shown = [*names[:keep], f"{rest} more files, all listed in {config.display_path(detail)}"]
    return shown, [i if i < keep else keep for i in tiles]


def _png_path(config: Config, sheet: ContactSheet) -> Path:
    """The sheet's PNG in the cache, refused unless it is a regular file inside the write roots and not a link."""
    given = Path(sheet.png)
    if not given.is_absolute():
        given = config.base_dir / given
    if not _is_plain_file(given):
        raise NotFound(
            f"the sheet image {safefs.short_path(sheet.png)} is missing or is not a regular file",
            fix="run contact_sheet again",
            details={"path": safefs.short_path(sheet.png)},
        )
    return config.resolve_write(given)


def _fingerprint(info: MediaInfo, real: Path) -> tuple[str, int, int | None]:
    return (real.as_posix(), info.size_bytes, info.mtime_ns)


def _make_sheet(
    paths: Sequence[Path],
    *,
    config: Config,
    times: Sequence[float] | None,
    every_s: float | None,
    count: int | None,
    start: float | None,
    end: float | None,
    cols: int,
    tile_width: int | None,
    progress: ProgressFn | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ContactSheet:
    if not paths:
        raise InvalidInput(
            "no files to put on the sheet", fix='pass at least one video, e.g. ["clips/a.mp4"]'
        )
    chosen = sum(x is not None for x in (times, every_s, count))
    if chosen > 1:
        raise InvalidInput(
            "times, every_s and count each choose the frames; pass one of them",
            fix="keep times, or every_s, or count, and drop the others",
        )
    if times is not None and len(paths) > 1:
        raise InvalidInput(
            f"times apply to one file and {len(paths)} files were given",
            fix="pass one path with times, or use count for several files",
        )
    if times is not None and not times:
        raise InvalidInput("times is empty", fix="give at least one time, e.g. [1.5]")
    if every_s is not None and every_s <= 0:
        raise InvalidInput("every_s must be above 0", fix="use every_s 1.0")
    if count is not None and count < 1:
        raise InvalidInput("count must be at least 1", fix="use count 12")
    if start is not None and start < 0:
        raise InvalidInput(f"start {start:g} is below 0", fix="use start 0 or a later second")
    if end is not None and end <= 0:
        raise InvalidInput(f"end {end:g} is not above 0", fix="use an end above 0, e.g. 2.0")
    if start is not None and end is not None and end <= start:
        raise InvalidInput(
            f"end {end:g} is not after start {start:g}", fix=f"use an end above {start:g}"
        )
    if cols < 1:
        raise InvalidInput("cols must be at least 1", fix="use cols 4")
    if tile_width is not None and tile_width < MIN_TILE_WIDTH:
        raise InvalidInput(
            f"tile_width must be at least {MIN_TILE_WIDTH}", fix="use tile_width 320"
        )

    reals = [config.resolve_read(p, kind="file") for p in paths]
    with ThreadPoolExecutor(
        max_workers=max(1, min(8, len(reals))), thread_name_prefix="sheet-probe"
    ) as pool:
        infos = list(pool.map(lambda r: probe_file(r, config=config), reals))
    for info in infos:
        _display_size(info)
    several = len(reals) > 1

    planned: list[_Planned] = []
    dropped = 0
    for index, info in enumerate(infos):
        file_times, extra = _times_for(
            info,
            times=times,
            every_s=every_s,
            count=count,
            start=start,
            end=end,
            several=several,
        )
        dropped += extra
        for t in file_times:
            if len(planned) < MAX_TILES:
                planned.append(_Planned(index, t))
            else:
                dropped += 1

    route = hdr_route() if any(i.video is not None and i.video.hdr for i in infos) else None
    if any(i.video is not None and i.video.hdr for i in infos) and route is None:
        ffmpeg.require("hdr")

    def heights_at(width: int) -> list[int]:
        return [_tile_height(infos[p.file], width) for p in planned]

    from cutscene.profiles import settings, sheet_tokens

    profile_row = settings(config)
    max_edge = profile_row.sheet_max_edge_px
    if tile_width is not None:
        c, r, w, cell, heights = _layout(heights_at, len(planned), cols, tile_width, max_edge)
    else:
        # The profile's image budget picks the width: the widest tiles whose
        # sheet costs at most sheet_image_budget tokens by Claude's rule.
        w = MAX_DEFAULT_TILE_WIDTH
        while True:
            c, r, w, cell, heights = _layout(heights_at, len(planned), cols, w, max_edge)
            cost = sheet_tokens(c * w + (c + 1) * GAP, r * cell + (r + 1) * GAP)
            if cost <= profile_row.sheet_image_budget or w <= MIN_TILE_WIDTH:
                break
            shrunk = int(w * math.sqrt(profile_row.sheet_image_budget / cost)) // 2 * 2
            w = max(MIN_TILE_WIDTH, min(shrunk, w - 2))
    sheet_w = c * w + (c + 1) * GAP
    sheet_h = r * cell + (r + 1) * GAP

    keyed_on: dict[str, Any] = {
        "files": [list(_fingerprint(i, real)) for i, real in zip(infos, reals, strict=True)],
        "tiles": [[p.file, round(p.time_s, 6)] for p in planned],
        "cols": c,
        "tile_width": w,
        "dropped": dropped,
        "route": route,
        "ffmpeg": ffmpeg.ffmpeg_path(),
        "version": SHEET_CACHE_VERSION,
    }
    key = cache_key(json.dumps(keyed_on, sort_keys=True))
    png_path = config.cache_path("sheets", key, ".png")
    meta_path = config.cache_path("sheets", key, ".json")
    sources = [config.display_path(real) for real in reals]

    tiles: list[SheetTile] = []
    for index, (p, h) in enumerate(zip(planned, heights, strict=True)):
        row, col = divmod(index, c)
        x = GAP + col * (w + GAP)
        y = GAP + row * (cell + GAP) + (cell - h) // 2
        tiles.append(
            SheetTile(index=index, file=p.file, time_s=round(p.time_s, 3), x=x, y=y, w=w, h=h)
        )
    sheet = ContactSheet(
        png=config.display_path(png_path),
        sources=sources,
        width=sheet_w,
        height=sheet_h,
        cols=c,
        rows=r,
        tiles=tiles,
        dropped=dropped,
        image_tokens=image_tokens(sheet_w, sheet_h),
    )

    meta = _read_cache_json(meta_path)
    if (
        meta is not None
        and meta.get("schema") == _SHEET_SCHEMA
        and meta.get("keyed_on") == keyed_on
        and _is_plain_file(png_path)
    ):
        return sheet.model_copy(update={"cached": True})

    def decode(job: tuple[int, _Planned, int]) -> Image.Image:
        index, p, h = job
        if cancelled is not None and cancelled():
            raise Cancelled("the call was cancelled")
        info = infos[p.file]
        frame = _frame(info, reals[p.file], p.time_s, w, h, config)
        parts = [f"f{p.file}"] if several else []
        if info.kind != "image":
            parts.append(_time_text(info, p.time_s))
        return _label(frame, " ".join(parts)) if parts else frame

    canvas = Image.new("RGB", (sheet_w, sheet_h), BACKGROUND)
    jobs = [(i, p, h) for i, (p, h) in enumerate(zip(planned, heights, strict=True))]
    workers = max(1, min(SHEET_WORKERS, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sheet") as pool:
        futures = [pool.submit(decode, job) for job in jobs]
        try:
            for done, (future, tile) in enumerate(zip(futures, tiles, strict=True), start=1):
                canvas.paste(future.result(), (tile.x, tile.y))
                if progress is not None:
                    progress(float(done), float(len(jobs)), f"decoded {done} of {len(jobs)} frames")
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    with config.open_write(png_path, overwrite=True) as handle:
        canvas.save(handle, format="PNG", compress_level=6)
    config.write_bytes(
        meta_path,
        json.dumps(
            {"schema": _SHEET_SCHEMA, "keyed_on": keyed_on, "sheet": sheet.to_json_dict()},
            sort_keys=True,
        ).encode("utf-8"),
        overwrite=True,
    )
    return sheet


def contact_sheet(
    paths: Sequence[Path],
    *,
    config: Config,
    times: Sequence[float] | None = None,
    every_s: float | None = None,
    count: int | None = None,
    start: float | None = None,
    end: float | None = None,
    cols: int = 4,
    tile_width: int | None = None,
) -> ContactSheet:
    """Draw one PNG of labeled frames from ``paths`` (videos or photos) and return what is on it.

    See the module docstring for which frames are chosen. Each path goes
    through ``config.resolve_read``. The PNG lands in the ``sheets`` cache;
    ``cached`` is true when it was already there. Raises ``InvalidInput`` for
    conflicting options or times outside a file, ``no_picture`` for an audio
    file and ``unavailable`` (feature ``hdr``) for an HDR source on an ffmpeg
    without an HDR route.
    """
    return _make_sheet(
        paths,
        config=config,
        times=times,
        every_s=every_s,
        count=count,
        start=start,
        end=end,
        cols=cols,
        tile_width=tile_width,
    )


def _write_skips(config: Config, skipped: Sequence[ProbeSkip]) -> str:
    """Write every skipped path and its reason to the ``sheets`` cache; return the file's display path.

    The tool's result names one skip and counts the rest, so a folder with
    hundreds of unreadable files cannot push the result past its budget.
    """
    rows = [[s.path, s.reason] for s in skipped]
    path = config.cache_path("sheets", cache_key(_SKIPS_SCHEMA, rows), ".skipped.json")
    payload = {"schema": _SKIPS_SCHEMA, "skipped": [{"path": p, "reason": r} for p, r in rows]}
    config.write_bytes(path, json.dumps(payload, sort_keys=True).encode("utf-8"), overwrite=True)
    return config.display_path(path)


@tool(name="contact_sheet")
def contact_sheet_tool(args: ContactSheetInput, ctx: ToolContext) -> ToolResult[ContactSheetOutput]:
    """Draw a contact sheet and attach its PNG so an MCP client sees it in the same turn."""
    files, skipped = expand_paths(args.paths, ctx.config, extensions=SHEET_EXTENSIONS)
    skips_file = _write_skips(ctx.config, skipped) if skipped else None
    if not files:
        details: dict[str, object] = {
            "skipped": [
                f"{safefs.short_path(s.path, 80)}: {safefs.short_path(s.reason, 120)}"
                for s in skipped[:SKIPS_SHOWN]
            ]
        }
        if len(skipped) > SKIPS_SHOWN:
            details["skipped_left_out"] = len(skipped) - SKIPS_SHOWN
        if skips_file is not None:
            details["detail"] = skips_file
        raise NotFound(
            f"no video or image files matched {len(args.paths)} path(s)",
            fix='pass video files, a folder or a pattern such as "clips/*.mp4"',
            details=details,
        )
    sheet = _make_sheet(
        files,
        config=ctx.config,
        times=args.times,
        every_s=args.every_s,
        count=args.count,
        start=args.start,
        end=args.end,
        cols=args.cols,
        tile_width=args.tile_width,
        progress=ctx.report,
        cancelled=ctx.cancelled,
    )
    several = len(sheet.sources) > 1
    files_shown, file_of = _listed_files(sheet, ctx.config) if several else ([], [])
    png_abs = _png_path(ctx.config, sheet)
    warnings: list[str] = []
    if skipped:
        first = skipped[0]
        more = f" and {len(skipped) - 1} more" if len(skipped) > 1 else ""
        warnings.append(
            f"skipped {safefs.short_path(first.path, 80)} ({safefs.short_path(first.reason, 80)})"
            f"{more}; every skip is listed in {safefs.short_path(skips_file or '', 80)}"
        )
    return ToolResult(
        result=ContactSheetOutput(
            png=sheet.png,
            width=sheet.width,
            height=sheet.height,
            cols=sheet.cols,
            times=[t.time_s for t in sheet.tiles],
            files=files_shown,
            file_of=file_of,
            image_tokens=sheet.image_tokens,
            truncated=sheet.dropped,
            cached=sheet.cached,
        ),
        warnings=warnings,
        images=[png_abs.as_posix()],
    )

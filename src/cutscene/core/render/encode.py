"""Encode settings, the final and draft encoders, proxies for drafts, and per-segment files.

Final: H.264 High in yuv420p with BT.709 tags, CRF 16, preset medium, AAC at
48 kHz and 192 kb/s, ``+faststart``, no metadata, bit-exact flags and four
encoder threads, so one ffmpeg build gives the same bytes for the same edit.
Draft: the same at half size from proxies, preset ultrafast, CRF 30.

A proxy is the source with its HDR route, its rotation and a downscale baked
in, so a draft never decodes 4K or converts HDR. A source is proxied when it
is HLG or PQ or when its short side is over :data:`PROXY_SHORT_EDGE` pixels;
it is scaled so the short side is that long. A proxy keeps every frame and
its timestamps, so source frame ``k`` is proxy frame ``k``. Proxies live in
the ``proxy`` cache namespace, keyed by the source's fingerprint, the size,
the route and :data:`PROXY_VERSION`; each has a sidecar JSON with those
values, compared before the proxy is reused.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.config import cache_key
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.render.video import (
    LANCZOS_FLAGS,
    input_matrix,
    route_filters,
    transpose_filters,
)
from cutscene.schemas.render import EncodeSettings

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo, VideoInfo

__all__ = [
    "AUDIO_BITRATE",
    "COLOR_TAGS",
    "PROXY_SHORT_EDGE",
    "PROXY_VERSION",
    "SET_BT709",
    "encode_settings",
    "encoder_args",
    "ensure_proxy",
    "proxy_size",
    "required_features",
    "segment_file_args",
]

PROXY_SHORT_EDGE = 960
"""Short side of a draft proxy in pixels."""

PROXY_VERSION = 2
"""Bumped when the proxy recipe changes, so old proxies are not reused."""

AUDIO_BITRATE = "192k"

COLOR_TAGS: tuple[str, ...] = (
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
)
"""Output tags for every encoded file: BT.709, limited range."""

SET_BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
"""Tags every frame BT.709 limited range. ffmpeg takes the stream's color tags from the frames, so the output options alone leave primaries and transfer unknown."""

_PROXY_LOCKS: dict[str, threading.Lock] = {}
_PROXY_LOCKS_GUARD = threading.Lock()
"""One lock per proxy file, so two threads never build the same proxy at once (two source ids may name one file)."""

_TO_YUV = (
    f"scale=flags={LANCZOS_FLAGS}:out_color_matrix=bt709:out_range=tv,format=yuv420p,{SET_BT709}"
)


def encode_settings(draft: bool) -> EncodeSettings:
    """The encoder settings a final or a draft uses."""
    if draft:
        return EncodeSettings(
            preset="ultrafast", crf=30, threads=4, audio_bitrate=AUDIO_BITRATE, profile="baseline"
        )
    return EncodeSettings(preset="medium", crf=16, threads=4, audio_bitrate=AUDIO_BITRATE)


def encoder_args(
    width: int,
    height: int,
    fps: Fraction,
    audio: Path | None,
    out: Path,
    *,
    draft: bool,
) -> list[str]:
    """ffmpeg arguments that encode RGB frames from stdin, with ``audio`` muxed as AAC, into ``out``."""
    settings = encode_settings(draft)
    args = [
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
    ]
    if audio is not None:
        args += ["-i", str(audio)]
    args += ["-map", "0:v:0"]
    if audio is not None:
        args += ["-map", "1:a:0"]
    args += [
        "-vf",
        _TO_YUV,
        "-c:v",
        settings.video_codec,
        "-profile:v",
        settings.profile,
        "-preset",
        settings.preset,
        "-crf",
        str(settings.crf),
        "-pix_fmt",
        settings.pix_fmt,
        *COLOR_TAGS,
    ]
    if audio is not None:
        args += [
            "-c:a",
            settings.audio_codec,
            "-b:a",
            settings.audio_bitrate,
            "-ar",
            "48000",
            "-ac",
            "2",
        ]
    args += [
        "-movflags",
        "+faststart",
        *ff.bitexact_output_args(threads=settings.threads),
        "-f",
        "mp4",
        "-y",
        str(out),
    ]
    return args


def proxy_size(info: MediaInfo) -> tuple[int, int] | None:
    """The proxy's display size for a video source, or None when the source is read directly."""
    v = info.video
    if v is None:
        return None
    short = min(v.width, v.height)
    if not v.hdr and short <= PROXY_SHORT_EDGE:
        return None
    scale = min(1.0, PROXY_SHORT_EDGE / short)
    return max(e.even_round(v.width * scale), 2), max(e.even_round(v.height * scale), 2)


def _proxy_keyed(
    path: Path, info: MediaInfo, size: tuple[int, int], route: str | None
) -> dict[str, Any]:
    st = path.stat()
    fingerprint: Any = info.sha256 or [str(path), st.st_size, st.st_mtime_ns]
    return {
        "fingerprint": fingerprint,
        "size": list(size),
        "route": route,
        "version": PROXY_VERSION,
        "ffmpeg": ff.capabilities().version,
    }


def ensure_proxy(path: Path, info: MediaInfo, config: Config) -> Path:
    """The draft proxy of a video source, made on first use and cached.

    Returns ``path`` itself when the source needs no proxy (SDR with a short
    side of :data:`PROXY_SHORT_EDGE` pixels or less). The proxy is H.264 at
    CRF 18 in BT.709 SDR, upright, with every source frame at its source
    timestamp. HDR sources go through the first route of
    :func:`cutscene.core.ffmpeg.capabilities` ``.hdr_routes``.
    """
    size = proxy_size(info)
    if size is None or info.video is None:
        return path
    real = Path(path).resolve()
    v = info.video
    route: str | None = None
    if v.hdr:
        from cutscene.core.render.plan import hdr_route

        route = hdr_route()
    keyed = _proxy_keyed(real, info, size, route)
    key = cache_key(json.dumps(keyed, sort_keys=True))
    out = config.cache_path("proxy", key, ".mp4")
    with _PROXY_LOCKS_GUARD:
        lock = _PROXY_LOCKS.setdefault(str(out), threading.Lock())
    with lock:
        return _build_proxy(real, v, keyed, route, size, out)


def _build_proxy(
    real: Path,
    v: VideoInfo,
    keyed: dict[str, Any],
    route: str | None,
    size: tuple[int, int],
    out: Path,
) -> Path:
    """Reuse the proxy at ``out`` when its sidecar matches ``keyed``, else encode it there."""
    meta = out.with_suffix(".json")
    if out.is_file() and meta.is_file():
        try:
            if json.loads(meta.read_text(encoding="utf-8")) == keyed:
                return out
        except (OSError, ValueError):
            pass
    in_args: list[str] = ["-noautorotate"]
    chain: list[str] = []
    matrix = input_matrix(v.color_matrix, max(v.stored_width, v.stored_height))
    color_range = v.color_range or "tv"
    if route is not None:
        extra, route_chain = route_filters(route)
        in_args += extra
        chain += route_chain
        matrix, color_range = "bt709", "tv"
    chain += transpose_filters(v.rotation)
    chain.append(
        f"scale={size[0]}:{size[1]}:flags={LANCZOS_FLAGS}:in_color_matrix={matrix}:"
        f"in_range={color_range}:out_color_matrix=bt709:out_range=tv"
    )
    chain.append("format=yuv420p")
    chain.append(SET_BT709)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.{threading.get_ident()}.partial.mp4")
    args = [
        *in_args,
        "-i",
        str(real),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        ",".join(chain),
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-g",
        "30",
        "-pix_fmt",
        "yuv420p",
        *COLOR_TAGS,
        *ff.bitexact_output_args(threads=4),
        "-f",
        "mp4",
        "-y",
        str(tmp),
    ]
    try:
        ff.run_ffmpeg(args, timeout_s=None)
        tmp.replace(out)
    finally:
        if tmp.exists():
            tmp.unlink()
    meta.write_text(json.dumps(keyed, sort_keys=True), encoding="utf-8")
    return out


def segment_file_args(
    ffv1: Path,
    out: Path,
    *,
    duration_s: float,
    audio_source: Path | None,
    audio_start_s: float,
) -> list[str]:
    """ffmpeg arguments that encode one segment's FFV1 frames to H.264 with its own sound as AAC.

    With ``audio_source`` the sound is that file's first audio stream from
    ``audio_start_s`` for exactly ``duration_s``, padded with silence when the
    file runs out; without it the segment gets a silent stereo track of the
    same length.
    """
    settings = encode_settings(False)
    args: list[str] = ["-i", str(ffv1)]
    if audio_source is not None:
        args += ["-i", str(audio_source)]
        afilter = (
            f"[1:a:0]atrim=start={audio_start_s:.6f}:duration={duration_s:.6f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={duration_s:.6f},atrim=duration={duration_s:.6f}[a]"
        )
    else:
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        afilter = f"[1:a:0]atrim=duration={duration_s:.6f}[a]"
    args += [
        "-filter_complex",
        f"[0:v:0]{_TO_YUV}[v];{afilter}",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        settings.video_codec,
        "-profile:v",
        settings.profile,
        "-preset",
        settings.preset,
        "-crf",
        str(settings.crf),
        "-pix_fmt",
        settings.pix_fmt,
        *COLOR_TAGS,
        "-c:a",
        settings.audio_codec,
        "-b:a",
        settings.audio_bitrate,
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        *ff.bitexact_output_args(threads=settings.threads),
        "-f",
        "mp4",
        "-y",
        str(out),
    ]
    return args


def required_features(names: Sequence[str] = ("libx264", "ffv1", "aac")) -> None:
    """Raise :class:`cutscene.core.ffmpeg.Unavailable` when the build lacks an encoder the renderer uses."""
    for name in names:
        ff.require(name)

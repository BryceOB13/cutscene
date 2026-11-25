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
    source_bit_depth,
    transpose_filters,
)
from cutscene.errors import CutsceneError, PathRefused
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
    "TRUE_PEAK_FALLBACK_CODER",
    "encode_settings",
    "encoder_args",
    "ensure_proxy",
    "proxy_size",
    "required_features",
    "segment_file_args",
    "trial_true_peak",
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


def _faststart(out: ff.Arg) -> list[str]:
    """``-movflags +faststart`` for an output named by path; nothing for a descriptor.

    ffmpeg's faststart pass reopens its output, which a descriptor cannot do
    safely; a descriptor output is moved into place through
    :func:`cutscene.core.ffmpeg.faststart_copy` instead (``Config.staged_arg``
    with ``finish``).
    """
    return [] if isinstance(out, ff.FileArg) else ["-movflags", "+faststart"]


def encoder_args(
    width: int,
    height: int,
    fps: Fraction,
    audio: ff.Arg | None,
    out: ff.Arg,
    *,
    draft: bool,
    aac_coder: str | None = None,
) -> list[ff.Arg]:
    """ffmpeg arguments that encode RGB frames from stdin, with ``audio`` muxed as AAC, into ``out``.

    ``audio`` and ``out`` may be :class:`cutscene.core.ffmpeg.FileArg` objects
    (``Config.open_arg`` and ``Config.staged_arg``), which the runner hands
    over by descriptor.
    """
    settings = encode_settings(draft)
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
    ]
    if audio is not None:
        args += ["-i", audio]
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
            *(["-aac_coder", aac_coder] if aac_coder else []),
            "-b:a",
            settings.audio_bitrate,
            "-ar",
            "48000",
            "-ac",
            "2",
        ]
    args += [
        *_faststart(out),
        *ff.bitexact_output_args(threads=settings.threads),
        "-f",
        "mp4",
        "-y",
        out,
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
    :func:`cutscene.core.ffmpeg.capabilities` ``.hdr_routes``. ``path`` must be
    inside the read roots (``PathRefused`` otherwise).
    """
    size = proxy_size(info)
    if size is None or info.video is None:
        return path
    real = config.resolve_read(path, kind="file")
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
        return _build_proxy(real, v, keyed, route, size, out, config)


def _build_proxy(
    real: Path,
    v: VideoInfo,
    keyed: dict[str, Any],
    route: str | None,
    size: tuple[int, int],
    out: Path,
    config: Config,
) -> Path:
    """Reuse the proxy at ``out`` when its sidecar matches ``keyed``, else encode it there.

    The proxy is encoded to a fresh temporary name and moved onto ``out``
    (``Config.staged_output``), and the sidecar is written and read through the
    configuration, so a link planted in the cache is refused, never followed.
    For the ``scale_vt`` route a software decode with upload is tried when the
    VideoToolbox decode fails (:func:`route_filters`).
    """
    meta = out.with_suffix(".json")
    try:
        recorded = json.loads(config.read_bytes(meta, limit=65536))
        if recorded == keyed and config.resolve_read(out, kind="file") == out:
            return out
    except (CutsceneError, OSError, ValueError):
        pass
    attempts = [False, True] if route == "scale_vt" else [False]
    last: ff.FFmpegError | None = None
    for upload in attempts:
        try:
            with (
                config.staged_arg(out) as temp,
                config.open_arg(real) as source,
            ):
                ff.run_ffmpeg(_proxy_args(source, v, route, size, temp, upload), timeout_s=None)
            break
        except ff.FFmpegError as exc:
            last = exc
        except PathRefused as exc:
            # Two renders that make the same proxy at once each move their file
            # onto ``out``; the one that finds the other's there is refused. The
            # other's proxy is the same picture, so a regular file there is used.
            if exc.code != "link_in_the_way" or not _is_file(out, config):
                raise
            break
    else:
        assert last is not None
        if route == "scale_vt":
            raise ff.Unavailable(
                "the scale_vt HDR route",
                "VideoToolbox (macOS)",
                f"neither a VideoToolbox decode nor a software decode with upload converted "
                f"{real.name} for its draft proxy",
                fix="install an ffmpeg build with zscale (--enable-libzimg) or libplacebo, "
                "such as the Homebrew ffmpeg formula, so a software HDR route is used",
            ) from last
        raise last
    config.write_text(meta, json.dumps(keyed, sort_keys=True))
    return out


def _is_file(path: Path, config: Config) -> bool:
    """Whether ``path`` is a regular file the configuration lets a tool read."""
    try:
        config.resolve_read(path, kind="file")
    except CutsceneError:
        return False
    return True


def _proxy_args(
    real: ff.Arg,
    v: VideoInfo,
    route: str | None,
    size: tuple[int, int],
    out: ff.Arg,
    upload: bool,
) -> list[ff.Arg]:
    """ffmpeg arguments that write the proxy of ``real`` to ``out``."""
    in_args: list[ff.Arg] = ["-noautorotate"]
    chain: list[str] = []
    matrix = input_matrix(v.color_matrix, max(v.stored_width, v.stored_height))
    color_range = v.color_range or "tv"
    if route is not None:
        depth = source_bit_depth(v.bit_depth, v.pix_fmt)
        extra, route_chain = route_filters(route, bit_depth=depth, upload=upload)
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
    return [
        *in_args,
        "-i",
        real,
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
        out,
    ]


def segment_file_args(
    ffv1: ff.Arg,
    out: ff.Arg,
    *,
    duration_s: float,
    audio_source: ff.Arg | None,
    audio_start_s: float,
) -> list[ff.Arg]:
    """ffmpeg arguments that encode one segment's FFV1 frames to H.264 with its own sound as AAC.

    With ``audio_source`` the sound is that file's first audio stream from
    ``audio_start_s`` for exactly ``duration_s``, padded with silence when the
    file runs out; without it the segment gets a silent stereo track of the
    same length.
    """
    settings = encode_settings(False)
    args: list[ff.Arg] = ["-i", ffv1]
    if audio_source is not None:
        args += ["-i", audio_source]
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
        *_faststart(out),
        *ff.bitexact_output_args(threads=settings.threads),
        "-f",
        "mp4",
        "-y",
        out,
    ]
    return args


TRUE_PEAK_FALLBACK_CODER = "fast"
"""The AAC coder used when ffmpeg's default coder pushes a mix over its true-peak ceiling.

Measured on Nov 24, 2026 with ffmpeg 8.1 on an instrumental mastered at
-14.2 LUFS and -2.0 dBTP: the default twoloop coder at 192k and at 256k gave
+3.4 dBTP, which decodes with clipping; the fast coder gave -1.8 dBTP and
320k twoloop -1.7. The fast coder is chosen only for a mix that needs it.
"""


def trial_true_peak(mix: ff.Arg, probe_out: ff.Arg) -> list[ff.Arg]:
    """ffmpeg arguments that encode ``mix`` alone with the default AAC settings into ``probe_out``."""
    return [
        "-nostats",
        "-i",
        mix,
        "-vn",
        "-c:a",
        "aac",
        "-b:a",
        AUDIO_BITRATE,
        "-ar",
        "48000",
        "-ac",
        "2",
        "-y",
        probe_out,
    ]


def required_features(names: Sequence[str] = ("libx264", "ffv1", "aac")) -> None:
    """Raise :class:`cutscene.core.ffmpeg.Unavailable` when the build lacks an encoder the renderer uses."""
    for name in names:
        ff.require(name)

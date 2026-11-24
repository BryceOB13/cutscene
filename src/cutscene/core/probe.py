"""Probe media files: duration, frame rate, display size, rotation, HDR tags, audio and fingerprints.

Module M1 (CONTRACTS.md section 6). Every other module gets facts about a
source file from here: :func:`probe_file` for one real path,
:func:`probe_paths` for files, folders and globs a caller supplied, and
:func:`media_for_edl` for every source of an edit list.

One file costs one ``ffprobe -show_streams -show_format`` call. The result is
cached per file in the ``probe`` cache namespace, keyed by the real path, the
size, ``mtime_ns``, the ffprobe binary and whether loudness was measured, so a
repeated call answers without running ffprobe. Images also go through Pillow,
because ffprobe does not read EXIF orientation.

Fingerprints. :func:`file_fingerprint` is the sha256 of the whole file below
2 GiB and, from 2 GiB up, the sha256 of the decimal size followed by the first
and the last 8 MiB (``hash_kind = "head_tail_8mb"``). The value is cached in
the ``hash`` namespace, so a file is read once while its size and
modification time stay the same. Hashing is off by default because hashing a
folder of 4K clips takes longer than some MCP clients wait for a call.

Rotation follows ffprobe's display matrix and is normalized to 0, 90, 180 or
270, so ffprobe's ``-90`` (an upright phone clip stored sideways) reads 270.
``width`` and ``height`` are the display size: the stored size with the sides
swapped for 90 and 270. An image's rotation comes from its EXIF orientation
in the same convention (orientation 6 reads 270, 8 reads 90, 3 reads 180).

Frame rate. ``fps`` is the average frame rate as a reduced rational. A phone
clip with a variable frame rate often reports an average such as
``298800/2491`` beside a nominal ``120/1``; when the average, or the frame
count over the stream duration, is within 0.05 % of the nominal rate, the
nominal rate is reported and both raw values are kept in ``extra``.

Error codes this module raises: ``not_media`` (ffprobe and Pillow cannot read
the file as video, audio or an image), ``not_found``, the path refusals of
``cutscene.config``, and ``unavailable`` with feature ``heif`` for a HEIC
photo without pillow-heif, or for loudness without ``cutscene.core.loudness``.
"""

from __future__ import annotations

import glob as _glob
import hashlib
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

from PIL import Image

from cutscene.config import Config, cache_key
from cutscene.core import ffmpeg
from cutscene.core.edl import Edl
from cutscene.errors import (
    Cancelled,
    InvalidInput,
    NotFound,
    PathRefused,
    Unavailable,
)
from cutscene.schemas.base import pointer
from cutscene.schemas.media import (
    HDR_NAMES,
    HDR_TRANSFERS,
    AudioInfo,
    MediaInfo,
    MediaReport,
    ProbeSkip,
    VideoInfo,
)
from cutscene.schemas.pack import PackBundle, resolve_asset
from cutscene.schemas.tools import (
    PROBE_COLUMNS,
    PROBE_LOUDNESS_COLUMNS,
    ProbeInput,
    ProbeOutput,
)
from cutscene.tools.registry import ToolContext, ToolResult, tool

__all__ = [
    "AUDIO_EXTENSIONS",
    "FULL_HASH_LIMIT",
    "HEAD_TAIL_BYTES",
    "IMAGE_EXTENSIONS",
    "MEDIA_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "cached_fingerprint",
    "expand_paths",
    "file_fingerprint",
    "frame_at",
    "media_for_edl",
    "probe_file",
    "probe_paths",
    "probe_row",
    "probe_tool",
]

log = logging.getLogger("cutscene.probe")

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".mkv",
        ".webm",
        ".avi",
        ".mxf",
        ".mts",
        ".m2ts",
        ".ts",
        ".mpg",
        ".mpeg",
        ".3gp",
        ".wmv",
        ".flv",
        ".dv",
        ".ogv",
    }
)
"""Video containers probe opens, lowercase with the dot."""

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".flac",
        ".ogg",
        ".oga",
        ".opus",
        ".aif",
        ".aiff",
        ".caf",
        ".wma",
    }
)
"""Audio files probe opens."""

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif", ".bmp", ".gif"}
)
"""Still images probe opens. HEIC and HEIF need the ``photo`` extra (pillow-heif)."""

MEDIA_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | IMAGE_EXTENSIONS
"""Every extension a folder or wildcard expansion keeps: video, audio and image files."""

HEIF_EXTENSIONS: frozenset[str] = frozenset({".heic", ".heif"})

FULL_HASH_LIMIT = 2 * 1024**3
"""Files below this many bytes (2 GiB) are hashed whole; larger ones by size, head and tail."""

HEAD_TAIL_BYTES = 8 * 1024**2
"""Bytes read from each end of a file at or above :data:`FULL_HASH_LIMIT` (8 MiB)."""

PROBE_CACHE_VERSION = 1
HASH_CACHE_VERSION = 1
FFPROBE_TIMEOUT_S = 60.0
PROBE_WORKERS = 8
_CHUNK = 8 * 1024**2
_RATE_TOLERANCE = 0.0005
_ENTRY_SCHEMA = "cutscene.probe-entry/1"
_HASH_SCHEMA = "cutscene.hash-entry/1"
_GLOB_CHARS = frozenset("*?[")
_UNKNOWN_TAGS = frozenset({"", "unknown", "unspecified", "reserved"})

# EXIF orientation to (rotation in ffprobe's convention, normalized; mirrored).
_EXIF_ROTATION: dict[int, tuple[int, bool]] = {
    1: (0, False),
    2: (0, True),
    3: (180, False),
    4: (180, True),
    5: (270, True),
    6: (270, False),
    7: (90, True),
    8: (90, False),
}

ProgressFn = Callable[[float, float | None, str], None]
Rotation = Literal[0, 90, 180, 270]


def _as_rotation(value: int) -> Rotation:
    """``value`` (already one of 0, 90, 180, 270) typed as the model's literal."""
    return cast(Rotation, value % 360)


# ---------------------------------------------------------------- small helpers


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file in the same folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The thread id keeps two probe workers writing the same entry from sharing one temporary file.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _tag(value: Any) -> str | None:
    """A color tag, or None when ffprobe reports it as unknown."""
    if not isinstance(value, str) or value.strip().lower() in _UNKNOWN_TAGS:
        return None
    return value


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _rate(text: Any) -> Fraction | None:
    """A positive frame rate from ffprobe's ``num/den`` text, or None."""
    if not isinstance(text, str) or "/" not in text:
        return None
    num, _, den = text.partition("/")
    try:
        n, d = int(num), int(den)
    except ValueError:
        return None
    if n <= 0 or d <= 0:
        return None
    return Fraction(n, d)


def _rational_text(rate: Fraction) -> str:
    """A rate as ``num/den`` that fits edl/1's rational pattern (at most 9 digits each)."""
    limit = 1_001_000
    while rate.numerator >= 10**9 or rate.denominator >= 10**9:
        rate = rate.limit_denominator(limit)
        limit //= 10
    return f"{rate.numerator}/{rate.denominator}"


def _rotation(stream: dict[str, Any]) -> int:
    """Rotation in degrees, normalized to 0, 90, 180 or 270 (ffprobe's -90 reads 270)."""
    for side in stream.get("side_data_list") or []:
        if isinstance(side, dict) and "rotation" in side:
            value = _float(side.get("rotation"))
            if value is not None:
                return (round(value / 90.0) * 90) % 360
    tag = _float((stream.get("tags") or {}).get("rotate"))
    if tag is not None:
        # The old rotate tag counts clockwise, the display matrix counterclockwise.
        return (-round(tag / 90.0) * 90) % 360
    return 0


def _bit_depth(stream: dict[str, Any]) -> int | None:
    raw = _int(stream.get("bits_per_raw_sample"))
    if raw:
        return raw
    pix = str(stream.get("pix_fmt") or "")
    for depth in (16, 14, 12, 10, 9):
        if f"p{depth}" in pix:
            return depth
    if pix:
        return 8
    return None


def _choose_rate(
    stream: dict[str, Any], duration: float | None, extra: dict[str, Any]
) -> Fraction | None:
    """The frame rate to report: the average, or the nominal rate when the average is within 0.05 % of it."""
    avg = _rate(stream.get("avg_frame_rate"))
    nominal = _rate(stream.get("r_frame_rate"))
    if avg is None:
        return nominal
    if nominal is None or nominal == avg:
        return avg
    estimates = [avg]
    frames = _int(stream.get("nb_frames"))
    stream_duration = _float(stream.get("duration")) or duration
    if frames and stream_duration and stream_duration > 0:
        estimates.append(Fraction(frames) / Fraction(stream_duration))
    near = any(abs(float(e - nominal)) / float(nominal) < _RATE_TOLERANCE for e in estimates)
    extra["avg_frame_rate"] = stream.get("avg_frame_rate")
    extra["r_frame_rate"] = stream.get("r_frame_rate")
    return nominal if near else avg


def _first_video(streams: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    for s in streams:
        if s.get("codec_type") != "video":
            continue
        if (s.get("disposition") or {}).get("attached_pic"):
            continue
        if not _int(s.get("width")) or not _int(s.get("height")):
            continue
        return s
    return None


def _first_audio(streams: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, int]:
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    for s in audio:
        if _int(s.get("sample_rate")) and _int(s.get("channels")):
            return s, len(audio)
    return None, len(audio)


def _is_image_format(format_name: str, suffix: str) -> bool:
    names = format_name.split(",")
    return suffix in IMAGE_EXTENSIONS or any(
        n == "image2" or n.endswith("_pipe") for n in names if n
    )


def _open_image(path: Path) -> Image.Image:
    """Open a still image with Pillow, registering the HEIF opener for HEIC files."""
    if path.suffix.lower() in HEIF_EXTENSIONS:
        try:
            import pillow_heif
        except ImportError:
            raise Unavailable(
                f"{path.name} is a HEIF image and pillow-heif is not installed",
                feature="heif",
                fix="pip install 'cutscene[photo]'",
            ) from None
        pillow_heif.register_heif_opener()
    return Image.open(path)


def _image_facts(path: Path) -> tuple[int, int, int, str, str | None, int]:
    """Stored width and height, EXIF orientation, Pillow format and mode, and frame count."""
    with _open_image(path) as img:
        try:
            orientation = int(img.getexif().get(0x0112, 1) or 1)
        except (ValueError, TypeError, OSError):
            orientation = 1
        if orientation not in _EXIF_ROTATION:
            orientation = 1
        frames = int(getattr(img, "n_frames", 1) or 1)
        return img.width, img.height, orientation, (img.format or "image"), img.mode, frames


# ---------------------------------------------------------------- fingerprints


def _hash_file(path: Path, size: int) -> tuple[str, Literal["full", "head_tail_8mb"]]:
    """sha256 of the whole file below FULL_HASH_LIMIT, else of the size plus the first and last 8 MiB."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        if size < FULL_HASH_LIMIT:
            while True:
                chunk = handle.read(_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
            return h.hexdigest(), "full"
        h.update(str(size).encode("ascii"))
        h.update(handle.read(HEAD_TAIL_BYTES))
        handle.seek(-HEAD_TAIL_BYTES, os.SEEK_END)
        h.update(handle.read(HEAD_TAIL_BYTES))
    return h.hexdigest(), "head_tail_8mb"


def _hash_keyed_on(real: Path, st: os.stat_result) -> dict[str, Any]:
    return {
        "path": real.as_posix(),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "version": HASH_CACHE_VERSION,
    }


def _hash_entry_path(config: Config, keyed_on: dict[str, Any]) -> Path:
    return config.cache_path(
        "hash",
        cache_key(
            keyed_on["path"], keyed_on["size"], keyed_on["mtime_ns"], HASH_CACHE_VERSION, "sha256"
        ),
        ".json",
    )


def _cached_hash(real: Path, config: Config) -> tuple[str, Literal["full", "head_tail_8mb"]] | None:
    try:
        st = real.stat()
    except OSError:
        return None
    keyed_on = _hash_keyed_on(real, st)
    entry = _read_json(_hash_entry_path(config, keyed_on))
    if entry is None or entry.get("schema") != _HASH_SCHEMA or entry.get("keyed_on") != keyed_on:
        return None
    digest, kind = entry.get("sha256"), entry.get("hash_kind")
    if not isinstance(digest, str) or len(digest) != 64 or kind not in ("full", "head_tail_8mb"):
        return None
    return digest, kind


def file_fingerprint(
    path: Path, config: Config | None = None
) -> tuple[str, Literal["full", "head_tail_8mb"]]:
    """The file's sha256 and how it was taken: ``full`` below 2 GiB, else ``head_tail_8mb``.

    ``head_tail_8mb`` is the sha256 of the decimal size followed by the first
    and the last 8 MiB. With a config the value is cached in the ``hash``
    namespace, keyed by the real path, the size and ``mtime_ns``, so the file
    is read once. ``path`` is a real path the caller already resolved.
    """
    real = Path(path)
    try:
        st = real.stat()
    except FileNotFoundError:
        raise NotFound(f"{real.name} does not exist", details={"path": real.as_posix()}) from None
    if config is not None:
        hit = _cached_hash(real, config)
        if hit is not None:
            return hit
    digest, kind = _hash_file(real, st.st_size)
    if config is not None:
        keyed_on = _hash_keyed_on(real, st)
        entry = {"schema": _HASH_SCHEMA, "keyed_on": keyed_on, "sha256": digest, "hash_kind": kind}
        try:
            _write_atomic(
                _hash_entry_path(config, keyed_on),
                json.dumps(entry, sort_keys=True).encode("utf-8"),
            )
        except OSError as exc:
            log.warning("could not cache the hash of %s: %s", real.name, exc)
    return digest, kind


def cached_fingerprint(path: Path, config: Config) -> str | None:
    """The cached sha256 of a file whose size and modification time have not changed, else None. Never reads the file."""
    hit = _cached_hash(Path(path), config)
    return hit[0] if hit is not None else None


# ---------------------------------------------------------------- probing one file


def _ffprobe(real: Path) -> dict[str, Any]:
    return ffmpeg.run_ffprobe_json(
        ["-show_streams", "-show_format", real.as_posix()], timeout_s=FFPROBE_TIMEOUT_S
    )


def _ffprobe_reason(real: Path, stderr: str) -> str:
    """The last line of ffprobe's error with the file's path taken out, at most 160 characters.

    ffprobe starts its error line with the path it was given, which is an
    absolute path; results print paths through ``Config.display_path`` only.
    """
    lines = [line.strip() for line in stderr.strip().splitlines() if line.strip()]
    if not lines:
        return "ffprobe could not read it"
    text = lines[-1]
    for form in (real.as_posix(), str(real)):
        text = text.replace(f"{form}: ", "").replace(form, real.name)
    return text[:160]


def _not_media(real: Path, why: str) -> InvalidInput:
    return InvalidInput(
        f"{real.name} is not a video, audio or image file probe can read: {why}",
        code="not_media",
        fix="pass video, audio or image files, or remove this path",
        details={"path": real.as_posix()},
    )


def _probe_image(
    real: Path, data: dict[str, Any] | None, st: os.stat_result, extra: dict[str, Any]
) -> MediaInfo:
    stream = _first_video((data or {}).get("streams") or []) if data else None
    fmt = (data or {}).get("format") or {}
    try:
        stored_w, stored_h, orientation, pil_format, mode, frames = _image_facts(real)
    except Unavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types for unreadable files
        if stream is None:
            raise _not_media(real, f"Pillow cannot open it ({type(exc).__name__})") from None
        stored_w, stored_h = int(stream["width"]), int(stream["height"])
        orientation, pil_format, mode, frames = 1, "", None, 1
    rotation, mirrored = _EXIF_ROTATION[orientation]
    if orientation != 1:
        extra["exif_orientation"] = orientation
    if mirrored:
        extra["mirrored"] = True
    if frames > 1:
        extra["image_frames"] = frames
    width, height = (stored_h, stored_w) if rotation in (90, 270) else (stored_w, stored_h)
    codec = str((stream or {}).get("codec_name") or pil_format.lower() or "image")
    video = VideoInfo(
        codec=codec,
        profile=_tag((stream or {}).get("profile")),
        pix_fmt=_tag((stream or {}).get("pix_fmt")) or (mode.lower() if mode else None),
        bit_depth=_bit_depth(stream) if stream else (16 if mode and "16" in mode else 8),
        stored_width=stored_w,
        stored_height=stored_h,
        width=width,
        height=height,
        rotation=_as_rotation(rotation),
        fps=None,
        frames=None,
        color_primaries=_tag((stream or {}).get("color_primaries")),
        color_transfer=_tag((stream or {}).get("color_transfer")),
        color_matrix=_tag((stream or {}).get("color_space")),
        color_range=_tag((stream or {}).get("color_range")),
        hdr=_tag((stream or {}).get("color_transfer")) in HDR_TRANSFERS,
    )
    return MediaInfo(
        path=real.as_posix(),
        kind="image",
        size_bytes=st.st_size,
        mtime_ns=st.st_mtime_ns,
        container=str(fmt.get("format_name") or pil_format.lower() or "image"),
        duration_s=None,
        video=video,
        audio=None,
        extra=extra,
    )


def _probe_uncached(real: Path, st: os.stat_result) -> MediaInfo:
    """One ffprobe call (plus Pillow for images) and the MediaInfo it gives, with the real path in ``path``."""
    suffix = real.suffix.lower()
    extra: dict[str, Any] = {}
    data: dict[str, Any] | None
    try:
        data = _ffprobe(real)
    except ffmpeg.FFmpegTimeout:
        raise
    except ffmpeg.FFmpegError as exc:
        if suffix in IMAGE_EXTENSIONS:
            return _probe_image(real, None, st, extra)
        raise _not_media(real, _ffprobe_reason(real, exc.message or "")) from None
    streams = [s for s in data.get("streams") or [] if isinstance(s, dict)]
    fmt = data.get("format") or {}
    format_name = str(fmt.get("format_name") or "")
    vstream = _first_video(streams)
    astream, audio_count = _first_audio(streams)
    if vstream is not None and astream is None and _is_image_format(format_name, suffix):
        return _probe_image(real, data, st, extra)
    if vstream is None and astream is None:
        if suffix in IMAGE_EXTENSIONS:
            return _probe_image(real, data, st, extra)
        raise _not_media(real, "it has no video, audio or image stream")

    duration = _float(fmt.get("duration"))
    if duration is None:
        for s in (vstream, astream):
            if s is not None and _float(s.get("duration")) is not None:
                duration = _float(s.get("duration"))
                break

    video: VideoInfo | None = None
    if vstream is not None:
        stored_w, stored_h = int(vstream["width"]), int(vstream["height"])
        rotation = _rotation(vstream)
        width, height = (stored_h, stored_w) if rotation in (90, 270) else (stored_w, stored_h)
        rate = _choose_rate(vstream, duration, extra)
        frames = _int(vstream.get("nb_frames"))
        if not frames and rate is not None:
            stream_duration = _float(vstream.get("duration")) or duration
            if stream_duration:
                frames = round(stream_duration * float(rate))
        sar = str(vstream.get("sample_aspect_ratio") or "")
        if sar and sar not in ("1:1", "0:1", "N/A"):
            extra["sample_aspect_ratio"] = sar
        transfer = _tag(vstream.get("color_transfer"))
        for side in vstream.get("side_data_list") or []:
            if isinstance(side, dict) and side.get("side_data_type") == "DOVI configuration record":
                profile = _int(side.get("dv_profile"))
                if profile is not None:
                    extra["dolby_vision_profile"] = profile
        video = VideoInfo(
            codec=str(vstream.get("codec_name") or "unknown"),
            profile=_tag(vstream.get("profile")),
            pix_fmt=_tag(vstream.get("pix_fmt")),
            bit_depth=_bit_depth(vstream),
            stored_width=stored_w,
            stored_height=stored_h,
            width=width,
            height=height,
            rotation=_as_rotation(rotation),
            fps=_rational_text(rate) if rate is not None else None,
            frames=frames or None,
            color_primaries=_tag(vstream.get("color_primaries")),
            color_transfer=transfer,
            color_matrix=_tag(vstream.get("color_space")),
            color_range=_tag(vstream.get("color_range")),
            hdr=transfer in HDR_TRANSFERS,
        )

    audio: AudioInfo | None = None
    if astream is not None:
        if audio_count > 1:
            extra["audio_streams"] = audio_count
        audio = AudioInfo(
            codec=str(astream.get("codec_name") or "unknown"),
            sample_rate=int(astream["sample_rate"]),
            channels=int(astream["channels"]),
            channel_layout=_tag(astream.get("channel_layout")),
            duration_s=_float(astream.get("duration")) or duration,
        )

    return MediaInfo(
        path=real.as_posix(),
        kind="video" if video is not None else "audio",
        size_bytes=st.st_size,
        mtime_ns=st.st_mtime_ns,
        container=format_name or "unknown",
        duration_s=duration,
        video=video,
        audio=audio,
        extra=extra,
    )


def _measure_loudness(info: MediaInfo, real: Path) -> MediaInfo:
    """Fill lufs, true_peak_db and silent on the audio stream through M3's measure_loudness."""
    if info.audio is None:
        return info
    try:
        from cutscene.core.loudness import measure_loudness
    except ImportError:
        raise Unavailable(
            "loudness needs cutscene.core.loudness, which this install does not have",
            feature="loudness",
            fix="install a cutscene build that includes cutscene.core.loudness, or call probe with loudness false",
        ) from None
    report = measure_loudness(real)
    audio = info.audio.model_copy(
        update={
            "lufs": None if report.digital_silence else report.integrated_lufs,
            "true_peak_db": None if report.digital_silence else report.true_peak_db,
            "silent": bool(report.digital_silence),
        }
    )
    return info.model_copy(update={"audio": audio})


def _entry_keyed_on(real: Path, st: os.stat_result, loudness: bool) -> dict[str, Any]:
    return {
        "path": real.as_posix(),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "ffprobe": ffmpeg.ffprobe_path(),
        "loudness": loudness,
        "version": PROBE_CACHE_VERSION,
    }


def _entry_path(config: Config, keyed_on: dict[str, Any]) -> Path:
    return config.cache_path(
        "probe",
        cache_key(*(keyed_on[k] for k in sorted(keyed_on)), "entry"),
        ".entry.json",
    )


def probe_file(
    path: Path,
    *,
    config: Config | None = None,
    hash: bool = False,  # noqa: A002 - the contract names this argument
    loudness: bool = False,
) -> MediaInfo:
    """Probe one file that the caller already resolved to a real path.

    Makes one ``ffprobe -show_streams -show_format`` call (none when a cached
    answer for the same path, size and modification time exists). Fills the
    display size, the rotation normalized to 0, 90, 180 or 270, the frame rate
    as a reduced rational and ``hdr`` from the transfer tag. A file whose only
    video stream is an attached picture is audio. An image gets its display
    size and rotation from EXIF orientation. ``sha256`` is filled when
    ``hash`` is true or a hash for the unchanged file is cached. With
    ``loudness`` the audio stream gets ``lufs``, ``true_peak_db`` and
    ``silent``. ``path`` in the result is ``config.display_path`` of the file,
    or the real path without a config.

    Raises ``InvalidInput(code="not_media")`` for a file with no video, audio
    or image stream, and ``NotFound`` when the file is missing.
    """
    real = Path(path)
    try:
        st = real.stat()
    except FileNotFoundError:
        raise NotFound(f"{real.name} does not exist", details={"path": real.as_posix()}) from None
    if not real.is_file():
        raise NotFound(f"{real.name} is not a file", details={"path": real.as_posix()})

    info: MediaInfo | None = None
    entry_path: Path | None = None
    keyed_on: dict[str, Any] | None = None
    if config is not None:
        keyed_on = _entry_keyed_on(real, st, loudness)
        entry_path = _entry_path(config, keyed_on)
        entry = _read_json(entry_path)
        if (
            entry is not None
            and entry.get("schema") == _ENTRY_SCHEMA
            and entry.get("keyed_on") == keyed_on
        ):
            try:
                info = MediaInfo.model_validate(entry.get("info"))
            except ValueError:
                info = None
    if info is None:
        info = _probe_uncached(real, st)
        if loudness:
            info = _measure_loudness(info, real)
        if entry_path is not None and keyed_on is not None:
            payload = {
                "schema": _ENTRY_SCHEMA,
                "keyed_on": keyed_on,
                "info": info.to_json_dict(),
            }
            try:
                _write_atomic(entry_path, json.dumps(payload, sort_keys=True).encode("utf-8"))
            except OSError as exc:
                log.warning("could not cache the probe of %s: %s", real.name, exc)

    update: dict[str, Any] = {
        "path": config.display_path(real) if config is not None else real.as_posix()
    }
    fingerprint: tuple[str, Literal["full", "head_tail_8mb"]] | None = None
    if hash:
        fingerprint = file_fingerprint(real, config)
    elif config is not None:
        fingerprint = _cached_hash(real, config)
    if fingerprint is not None:
        update["sha256"], update["hash_kind"] = fingerprint
    return info.model_copy(update=update)


# ---------------------------------------------------------------- expanding paths


def _is_hidden(name: str) -> bool:
    return name.startswith(".")


def _walk_folder(folder: Path, extensions: frozenset[str]) -> list[Path]:
    """Every file under ``folder`` with one of ``extensions``, hidden files and folders left out, sorted."""
    found: list[Path] = []
    for base, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not _is_hidden(d))
        for name in sorted(files):
            if _is_hidden(name):
                continue
            if Path(name).suffix.lower() in extensions:
                found.append(Path(base) / name)
    return found


def _split_glob(entry: str) -> tuple[str, str]:
    """The literal folder in front of a wildcard pattern, and the pattern after it."""
    parts = Path(entry).parts
    literal: list[str] = []
    for i, part in enumerate(parts):
        if any(c in part for c in _GLOB_CHARS):
            rest = "/".join(parts[i:])
            return (os.path.join(*literal) if literal else "."), rest
        literal.append(part)
    return entry, ""


def expand_paths(
    paths: Iterable[str | os.PathLike[str]],
    config: Config,
    *,
    extensions: frozenset[str] = MEDIA_EXTENSIONS,
) -> tuple[list[Path], list[ProbeSkip]]:
    """Expand files, folders and wildcard patterns into real file paths, in the order given.

    Each entry goes through ``config.resolve_read``: a path outside the roots
    raises ``PathRefused`` and a missing file raises ``NotFound`` for the
    whole call. A folder is walked recursively for files with one of
    ``extensions`` (hidden files and folders, such as the ``._`` files macOS
    leaves on external drives, are left out), sorted by path. A pattern with
    ``*``, ``?`` or ``[`` is matched under its literal folder; when its last
    part has a wildcard extension only files with one of ``extensions`` are
    kept. A pattern that matches nothing, and a match that resolves outside
    the roots, is returned in the skip list. A file named directly is kept
    whatever its extension. Duplicates are dropped.
    """
    out: list[Path] = []
    skipped: list[ProbeSkip] = []
    seen: set[Path] = set()

    def keep(real: Path) -> None:
        if real not in seen:
            seen.add(real)
            out.append(real)

    for raw in paths:
        entry = os.fspath(raw)
        if not entry.strip():
            raise InvalidInput(
                "an entry in paths is empty", fix='give a file, folder or pattern such as "clips/"'
            )
        expanded = os.path.expanduser(entry)
        if not any(c in expanded for c in _GLOB_CHARS):
            real = config.resolve_read(expanded)
            if real.is_dir():
                for found in _walk_folder(real, extensions):
                    try:
                        keep(config.resolve_read(found, kind="file"))
                    except PathRefused:
                        skipped.append(
                            ProbeSkip(
                                path=config.display_path(found),
                                reason="resolves outside the allowed roots",
                            )
                        )
            else:
                keep(real)
            continue
        base_text, pattern = _split_glob(expanded)
        base = config.resolve_read(base_text, kind="dir")
        last = pattern.rsplit("/", 1)[-1]
        filter_ext = "." not in last or any(c in last.rsplit(".", 1)[-1] for c in _GLOB_CHARS)
        allow_hidden = last.startswith(".")
        matches = sorted(
            Path(m)
            for m in _glob.glob(os.path.join(_glob.escape(str(base)), pattern), recursive=True)
        )
        before = len(out)
        for match in matches:
            if not allow_hidden and any(_is_hidden(p) for p in match.relative_to(base).parts):
                continue
            try:
                if match.is_dir():
                    real_dir = config.resolve_read(match, kind="dir")
                    for found in _walk_folder(real_dir, extensions):
                        keep(config.resolve_read(found, kind="file"))
                    continue
                if filter_ext and match.suffix.lower() not in extensions:
                    continue
                keep(config.resolve_read(match, kind="file"))
            except PathRefused:
                skipped.append(
                    ProbeSkip(
                        path=config.display_path(match), reason="resolves outside the allowed roots"
                    )
                )
        if len(out) == before:
            skipped.append(ProbeSkip(path=entry, reason="the pattern matched no media files"))
    return out, skipped


# ---------------------------------------------------------------- probing many files


def _skippable(exc: BaseException) -> str | None:
    """The skip reason for an error that affects only one file, or None when the whole call must fail."""
    if isinstance(exc, ffmpeg.FFmpegNotFound):
        return None
    if isinstance(exc, Unavailable):
        return f"{exc.message}; {exc.fix}" if exc.feature == "heif" and exc.fix else None
    if isinstance(exc, ffmpeg.FFmpegTimeout):
        return f"ffprobe gave no answer within {FFPROBE_TIMEOUT_S:.0f} s"
    if isinstance(exc, InvalidInput) and exc.code == "not_media":
        return exc.message
    if isinstance(exc, NotFound):
        return "the file disappeared while it was being probed"
    if isinstance(exc, PermissionError):
        return "permission denied"
    if isinstance(exc, OSError):
        return f"cannot be read: {exc.strerror or exc}"
    return None


def _probe_many(
    files: Sequence[Path],
    config: Config,
    *,
    hash: bool,  # noqa: A002 - mirrors the public argument
    loudness: bool,
    progress: ProgressFn | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> MediaReport:
    """Probe ``files`` with up to PROBE_WORKERS ffprobe processes at once, then hash them one at a time."""
    infos: dict[Path, MediaInfo] = {}
    skipped: list[ProbeSkip] = []
    total = len(files)
    hash_steps = total if hash else 0

    def report(done: float, message: str) -> None:
        if progress is not None:
            progress(done, float(total + hash_steps), message)

    def check() -> None:
        if cancelled is not None and cancelled():
            raise Cancelled("the call was cancelled")

    if files:
        workers = max(1, min(PROBE_WORKERS, total))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="probe") as pool:
            futures: list[tuple[Path, Future[MediaInfo]]] = [
                (f, pool.submit(probe_file, f, config=config, loudness=loudness)) for f in files
            ]
            try:
                for done, (real, future) in enumerate(futures, start=1):
                    check()
                    try:
                        infos[real] = future.result()
                    except Exception as exc:  # noqa: BLE001 - sorted into skips or re-raised
                        reason = _skippable(exc)
                        if reason is None:
                            raise
                        skipped.append(ProbeSkip(path=config.display_path(real), reason=reason))
                    report(done, f"probed {done} of {total} files")
            except BaseException:
                for _, future in futures:
                    future.cancel()
                raise
    if hash:
        for i, real in enumerate(sorted(infos, key=lambda p: infos[p].path), start=1):
            check()
            digest, kind = file_fingerprint(real, config)
            infos[real] = infos[real].model_copy(update={"sha256": digest, "hash_kind": kind})
            report(total + i, f"hashed {i} of {len(infos)} files")
    return MediaReport(
        files=sorted(infos.values(), key=lambda m: m.path),
        skipped=sorted(skipped, key=lambda s: (s.path, s.reason)),
    )


def probe_paths(
    paths: Sequence[str],
    config: Config,
    *,
    hash: bool = False,  # noqa: A002 - the contract names this argument
    loudness: bool = False,
) -> MediaReport:
    """Probe every media file that ``paths`` names: files, folders (recursive) and wildcard patterns.

    A path outside the roots raises ``PathRefused`` for the whole call. A
    matched file that cannot be read as media goes to ``skipped`` with a
    reason. Files are sorted by path.
    """
    files, skipped = expand_paths(paths, config)
    report = _probe_many(files, config, hash=hash, loudness=loudness)
    report.skipped = sorted([*skipped, *report.skipped], key=lambda s: (s.path, s.reason))
    return report


def media_for_edl(
    edl: Edl,
    config: Config,
    pack: PackBundle | None = None,
    *,
    hash: bool = False,  # noqa: A002 - the contract names this argument
) -> dict[str, MediaInfo]:
    """Probe every entry of ``edl.sources`` and return ``{source id: MediaInfo}`` in the edit's order.

    Each path goes through ``resolve_asset``. A missing file raises
    ``NotFound`` with the source's JSON pointer in ``details["path"]``; a file
    that is not media raises ``InvalidInput(code="not_media")`` with the same
    pointer. A refused path keeps its ``PathRefused`` and gains
    ``details["pointer"]``.
    """
    resolved: dict[str, Path] = {}
    for sid, source in edl.sources.items():
        where = pointer("sources", sid, "path")
        try:
            resolved[sid] = resolve_asset(source.path, config, pack)
        except NotFound as exc:
            raise NotFound(
                f"source {sid}: {source.path} does not exist",
                fix=f"fix the path at {where}, or remove the source and the segments that use it",
                details={"path": where, "file": source.path, "reason": exc.message},
            ) from None
        except PathRefused as exc:
            raise PathRefused(
                f"source {sid}: {exc.message}",
                code=exc.code,
                fix=exc.fix,
                details={**exc.details, "pointer": where},
            ) from None
    out: dict[str, MediaInfo] = {}
    if not resolved:
        return out
    with ThreadPoolExecutor(
        max_workers=max(1, min(PROBE_WORKERS, len(resolved))), thread_name_prefix="probe"
    ) as pool:
        futures = {
            sid: pool.submit(probe_file, real, config=config, hash=hash)
            for sid, real in resolved.items()
        }
        for sid, future in futures.items():
            where = pointer("sources", sid, "path")
            try:
                out[sid] = future.result()
            except InvalidInput as exc:
                raise InvalidInput(
                    f"source {sid}: {exc.message}",
                    code=exc.code,
                    fix=f"point {where} at a video, audio or image file",
                    details={"path": where, "file": edl.sources[sid].path},
                ) from None
            except NotFound:
                raise NotFound(
                    f"source {sid}: {edl.sources[sid].path} does not exist",
                    fix=f"fix the path at {where}",
                    details={"path": where, "file": edl.sources[sid].path},
                ) from None
    return out


def frame_at(path: Path, time_s: float, *, width: int | None = None) -> Image.Image:
    """One decoded frame in display orientation: :func:`cutscene.core.sheets.frame_at`, reachable from here too.

    The function lives in ``core/sheets.py`` (CONTRACTS.md section 6, M1).
    Callers that look it up on ``cutscene.core.probe`` get the same function;
    the import is inside the call because ``sheets`` imports this module.
    """
    from cutscene.core.sheets import frame_at as sheets_frame_at

    return sheets_frame_at(path, time_s, width=width)


# ---------------------------------------------------------------- the tool


def probe_row(info: MediaInfo, *, loudness: bool = False) -> list[Any]:
    """One row of the probe table, in ``PROBE_COLUMNS`` order (then ``PROBE_LOUDNESS_COLUMNS``)."""
    v = info.video
    row: list[Any] = [
        info.path,
        info.kind,
        round(info.duration_s, 3) if info.duration_s is not None else None,
        v.fps if v is not None else None,
        v.width if v is not None else None,
        v.height if v is not None else None,
        v.rotation if v is not None else None,
        HDR_NAMES.get(v.color_transfer or "") if v is not None and v.hdr else None,
        info.audio is not None,
    ]
    if loudness:
        a = info.audio
        row += [
            round(a.lufs, 2) if a is not None and a.lufs is not None else None,
            round(a.true_peak_db, 2) if a is not None and a.true_peak_db is not None else None,
            a.silent if a is not None else None,
        ]
    return row


def _detail_path(config: Config, report: MediaReport, *, hash: bool, loudness: bool) -> Path:  # noqa: A002
    identity = [(m.path, m.size_bytes, m.mtime_ns) for m in report.files]
    skips = [(s.path, s.reason) for s in report.skipped]
    key = cache_key("media/1", identity, skips, hash, loudness, PROBE_CACHE_VERSION)
    return config.cache_path("probe", key, ".json")


@tool(name="probe")
def probe_tool(args: ProbeInput, ctx: ToolContext) -> ToolResult[ProbeOutput]:
    """Probe files, folders and patterns; return one table row per file and the media/1 detail file."""
    started = time.monotonic()
    files, skipped = expand_paths(args.paths, ctx.config)
    report = _probe_many(
        files,
        ctx.config,
        hash=args.hash,
        loudness=args.loudness,
        progress=ctx.report,
        cancelled=ctx.cancelled,
    )
    report.skipped = sorted([*skipped, *report.skipped], key=lambda s: (s.path, s.reason))
    detail = _detail_path(ctx.config, report, hash=args.hash, loudness=args.loudness)
    _write_atomic(detail, report.to_json().encode("utf-8"))
    columns = list(PROBE_COLUMNS) + (list(PROBE_LOUDNESS_COLUMNS) if args.loudness else [])
    rows = [probe_row(m, loudness=args.loudness) for m in report.files[: args.limit]]
    warnings: list[str] = []
    if not report.files:
        warnings.append(
            f"no media files found in {len(args.paths)} path(s); "
            f"{len(report.skipped)} skipped, with reasons in the detail file"
        )
    ctx.logger.debug(
        "probe: %d files, %d skipped in %.2f s",
        len(report.files),
        len(report.skipped),
        time.monotonic() - started,
    )
    return ToolResult(
        result=ProbeOutput(
            count=len(report.files),
            columns=columns,
            rows=rows,
            truncated=max(0, len(report.files) - args.limit),
            skipped=len(report.skipped),
            detail=ctx.config.display_path(detail),
        ),
        warnings=warnings,
    )

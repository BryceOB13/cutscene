"""Seeded synthetic footage for the automated tests.

:func:`build_set` writes a small footage set from a seed, using ffmpeg's lavfi
sources and Pillow only: no downloaded media and no ``drawtext``. Tests use it
wherever they need exact frame math; the demo and the README use the committed
sample set of real footage instead. The set has

- six video clips with different sizes and rational frame rates, including
  ``30000/1001``, ``24000/1001`` and a 120 fps clip for slow motion, one clip
  stored landscape with ``-90`` rotation metadata (displayed portrait, like a
  phone clip) and one clip whose audio is digital silence;
- a "speech" track of tone bursts, one burst per word, as a WAV file and as
  the audio of the talking-head clip, with a transcript fixture in the
  ``segments[].words[]`` format of DESIGN.md section 5.2;
- a music track with a known tempo and its beat grid, written as a ``beats/1``
  document (:class:`cutscene.schemas.audio.BeatGrid`);
- three photos, one with an EXIF orientation tag;
- ``manifest.json`` with sha256, size, duration, frame rate and role per file.

Frame ids. Every video frame and every photo carries a machine-readable id: a
square 8 x 8 cell code in the middle of the picture, inside a one-cell
mid-gray quiet zone. The outer ring of cells alternates black and white and the
inner 6 x 6 cells hold 24 id bits, 8 CRC bits and 4 fixed bits. The code's side
is 40% of the picture's shorter side, so it survives scaling, H.264 encoding
and a centered crop to another aspect ratio that keeps the middle 40%.
:func:`read_frame_id` finds and decodes it; :func:`split_frame_id` turns the id
into ``(clip_index, frame)``; :func:`code_box` says where the code sits, so a
caller can crop around a code that a pan or an inset moved off center.

Byte stability. With the same seed and profile:

- On one machine with one ffmpeg build (same ``configuration_sha256``, same
  libx264) and one Pillow version, every file is byte-identical across builds.
  The test suite checks this by building twice.
- On any machine, the transcript and beats fixtures are byte-identical,
  because Python alone writes them, and every frame carries the same frame id,
  so a frame-exact test gives the same answer everywhere.
- Across machines or ffmpeg builds, video, audio and photo bytes can differ.
  Pixels pass through lavfi sources and swscale's color conversion, whose
  rounding can change with the CPU architecture and the ffmpeg version; H.264
  and AAC bytes change with the encoder version; JPEG and PNG bytes change
  with libjpeg and zlib; WAV samples come from ``aevalsrc``, which calls the C
  library's ``sin`` and ``exp`` and can differ in the last bit.
- ``manifest.json`` lists the other files' hashes and the ffmpeg and Pillow
  versions, so it is identical exactly when they are.

The ``gradients`` lavfi source is not used: on ffmpeg 8.1 it gave different
pixels on each run with the same seed. ``life`` is not used either: it ran
about 5 times slower than the other sources.

Byte stability uses ``-fflags +bitexact``, ``-map_metadata -1`` and a pinned
encoder thread count (1 for ``small``, 4 for ``full``).
"""

from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import json
import os
import random
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import PIL
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from cutscene import errors
from cutscene.core import ffmpeg as ff
from cutscene.schemas.audio import BeatGrid

__all__ = [
    "CODE_CELLS",
    "FrameIdNotFound",
    "SynthFile",
    "SynthSet",
    "build_set",
    "code_box",
    "draw_frame_id",
    "encode_frame_id",
    "read_frame_id",
    "split_frame_id",
]

SYNTH_SCHEMA = "cutscene.synth/1"
Profile = Literal["small", "full"]

# ---------------------------------------------------------------- frame id code

CODE_CELLS = 8
"""Cells per side of the code, ring included."""
_QUIET_CELLS = 1
_CODE_FRACTION = 0.4
"""Code side as a share of the picture's shorter side (quiet zone excluded)."""
_ID_BITS = 24
_FRAME_BITS = 18
_FIXED_BITS = (1, 0, 1, 0)
_GRAY = 128


class FrameIdNotFound(ValueError):
    """No valid frame id code was found in the image."""


def encode_frame_id(clip_index: int, frame: int) -> int:
    """Pack a clip index (0 to 63) and a frame number (0 to 262143) into one 24-bit id."""
    if not 0 <= clip_index < 1 << (_ID_BITS - _FRAME_BITS):
        raise ValueError(f"clip_index {clip_index} is outside 0..63")
    if not 0 <= frame < 1 << _FRAME_BITS:
        raise ValueError(f"frame {frame} is outside 0..{(1 << _FRAME_BITS) - 1}")
    return (clip_index << _FRAME_BITS) | frame


def split_frame_id(frame_id: int) -> tuple[int, int]:
    """Return ``(clip_index, frame)`` for an id from :func:`encode_frame_id`."""
    return frame_id >> _FRAME_BITS, frame_id & ((1 << _FRAME_BITS) - 1)


def _crc8(value: int) -> int:
    """CRC-8 (polynomial 0x07) over the id's three bytes."""
    crc = 0
    for byte in value.to_bytes(3, "big"):
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _ring_bit(r: int, c: int) -> int:
    return 1 if (r + c) % 2 == 0 else 0


def _is_ring(r: int, c: int) -> bool:
    return r in (0, CODE_CELLS - 1) or c in (0, CODE_CELLS - 1)


def _payload_bits(frame_id: int) -> list[int]:
    if not 0 <= frame_id < 1 << _ID_BITS:
        raise ValueError(f"frame id {frame_id} does not fit in {_ID_BITS} bits")
    word = (frame_id << 8) | _crc8(frame_id)
    bits = [(word >> (31 - i)) & 1 for i in range(32)]
    return bits + list(_FIXED_BITS)


def _code_matrix(frame_id: int) -> list[list[int]]:
    payload = iter(_payload_bits(frame_id))
    rows = []
    for r in range(CODE_CELLS):
        row = []
        for c in range(CODE_CELLS):
            row.append(_ring_bit(r, c) if _is_ring(r, c) else next(payload))
        rows.append(row)
    return rows


def code_box(width: int, height: int) -> tuple[int, int, int]:
    """Where :func:`draw_frame_id` puts the code in a ``width`` x ``height`` picture.

    Returns ``(left, top, cell)``: the code's top-left corner in pixels and its
    cell size. The quiet zone is one more cell on every side.
    """
    cell = max(1, int(min(width, height) * _CODE_FRACTION) // CODE_CELLS)
    side = cell * CODE_CELLS
    return (width - side) // 2, (height - side) // 2, cell


def _code_image(frame_id: int, cell: int) -> Image.Image:
    total = CODE_CELLS + 2 * _QUIET_CELLS
    img = Image.new("L", (total, total), _GRAY)
    m = _code_matrix(frame_id)
    px = img.load()
    assert px is not None
    for r in range(CODE_CELLS):
        for c in range(CODE_CELLS):
            px[c + _QUIET_CELLS, r + _QUIET_CELLS] = 255 if m[r][c] else 0
    return img.resize((total * cell, total * cell), Image.Resampling.NEAREST)


def draw_frame_id(image: Image.Image, frame_id: int) -> None:
    """Draw the code for ``frame_id`` into the middle of ``image``, in place."""
    left, top, cell = code_box(image.width, image.height)
    tile = _code_image(frame_id, cell)
    if image.mode != "L":
        tile = tile.convert(image.mode)
    image.paste(tile, (left - cell * _QUIET_CELLS, top - cell * _QUIET_CELLS))


_CELL_INDEX = np.arange(CODE_CELLS, dtype=np.float64)
_RING_MASK = np.array([[_is_ring(r, c) for c in range(CODE_CELLS)] for r in range(CODE_CELLS)])
_RING_BITS = np.array(
    [[_ring_bit(r, c) for c in range(CODE_CELLS)] for r in range(CODE_CELLS)], dtype=np.int8
)


def _try_decode(sat: np.ndarray, cx: float, cy: float, side: float) -> int | None:
    """Decode a code of ``side`` pixels centered at ``(cx, cy)``; ``None`` if invalid.

    ``sat`` is the summed-area table of the gray picture, so each cell's mean
    costs four lookups.
    """
    height, width = sat.shape[0] - 1, sat.shape[1] - 1
    cell = side / CODE_CELLS
    left = cx - side / 2
    top = cy - side / 2
    if left < 0 or top < 0 or left + side > width or top + side > height:
        return None
    # Average the middle half of each cell, so blur and chroma bleed at cell edges do not count.
    inset = cell * 0.25
    x0 = np.rint(left + _CELL_INDEX * cell + inset).astype(np.intp)
    x1 = np.maximum(np.rint(left + (_CELL_INDEX + 1) * cell - inset).astype(np.intp), x0 + 1)
    y0 = np.rint(top + _CELL_INDEX * cell + inset).astype(np.intp)
    y1 = np.maximum(np.rint(top + (_CELL_INDEX + 1) * cell - inset).astype(np.intp), y0 + 1)
    x1 = np.minimum(x1, width)
    y1 = np.minimum(y1, height)
    total = (
        sat[y1[:, None], x1[None, :]]
        - sat[y0[:, None], x1[None, :]]
        - sat[y1[:, None], x0[None, :]]
        + sat[y0[:, None], x0[None, :]]
    )
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    values = total / area
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 60:
        return None
    bits = (values > (lo + hi) / 2).astype(np.int8)
    if not np.array_equal(bits[_RING_MASK], _RING_BITS[_RING_MASK]):
        return None
    payload = [int(b) for b in bits[~_RING_MASK]]
    if tuple(payload[32:]) != _FIXED_BITS:
        return None
    word = 0
    for bit in payload[:32]:
        word = (word << 1) | bit
    frame_id, crc = word >> 8, word & 0xFF
    if _crc8(frame_id) != crc:
        return None
    return frame_id


def _gray(image: Image.Image | np.ndarray | str | os.PathLike[str]) -> np.ndarray:
    """The picture as a float array of 8-bit luma values, height x width."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise TypeError(f"a frame array must be uint8, not {image.dtype}")
        if image.ndim == 2:
            return image.astype(np.float64)
        if image.ndim == 3 and image.shape[2] in (3, 4):
            rgb = Image.fromarray(np.ascontiguousarray(image[:, :, :3]), "RGB")
            return np.asarray(rgb.convert("L"), dtype=np.float64)
        raise ValueError(
            f"a frame array must be height x width or height x width x 3 or 4, not {image.shape}"
        )
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as opened:
            return np.asarray(ImageOps.exif_transpose(opened).convert("L"), dtype=np.float64)
    return np.asarray(image.convert("L"), dtype=np.float64)


def read_frame_id(image: Image.Image | np.ndarray | str | os.PathLike[str]) -> int:
    """Find and decode the frame id code in ``image``.

    ``image`` is a Pillow image, a ``uint8`` array (height x width, or height
    x width x 3 or 4 channels in RGB order) or a file path. A path opens with
    its EXIF orientation applied, so a photo reads as it displays; an image
    or an array is read as given.

    The code is looked for at the picture's center at every size from 16
    pixels up to the shorter side, so a scaled or center-cropped output frame
    still decodes. It still reads with its center up to 0.44 of a cell away
    (measured: 4 px of a 9 px cell and 6 px of a 12 px cell, the same after
    a 50% downscale and JPEG at quality 60). A code moved further (a panned
    crop, an inset) reads once the caller crops the picture around it;
    :func:`code_box` gives its place in the source. A read takes about 0.04 s
    on a 1080x1920 frame, and about 0.4 s to report that no code is there.

    The read checks orientation. A code turned 90 or 270 degrees or mirrored
    fails the ring test, and a code turned 180 degrees fails the fixed bits for
    every clip index except 20 to 23, which the set does not use. So a read
    of the expected id also shows the frame is upright. A wrong read needs the
    28 ring cells, the 4 fixed bits and the CRC-8 to match by chance, about 1
    in 2^40 per size tried. Raises :class:`FrameIdNotFound`.
    """
    gray = _gray(image)
    h, w = gray.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = gray.cumsum(axis=0).cumsum(axis=1)
    cx, cy = w / 2, h / 2
    expected = min(w, h) * _CODE_FRACTION
    # Try the size an unscaled, uncropped picture would have first, then
    # every other size, nearest first.
    sizes = sorted(range(16, min(w, h) + 1), key=lambda s: abs(s - expected))
    for side in sizes:
        for dx, dy in ((0.0, 0.0), (-0.5, -0.5), (0.5, 0.5)):
            got = _try_decode(sat, cx + dx, cy + dy, float(side))
            if got is not None:
                return got
    raise FrameIdNotFound(f"no frame id code found in a {w}x{h} image")


# ---------------------------------------------------------------- manifest models


class SynthFile(BaseModel):
    """One file of a synthetic set, as listed in ``manifest.json``."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Short name, unique in the set, for example 'wide' or 'music'.")
    path: str = Field(description="Path relative to the set's folder, with forward slashes.")
    role: str = Field(
        description="What the file is for: broll, talking_head, slowmo, rotated, silent, speech, music, photo, transcript or beats."
    )
    kind: Literal["video", "audio", "image", "json"]
    sha256: str
    size_bytes: int
    duration_s: float | None = Field(
        default=None, description="Container duration from ffprobe, in seconds."
    )
    fps: str | None = Field(
        default=None, description="Rational frame rate, for example '30000/1001'."
    )
    frames: int | None = Field(default=None, description="Frames written, each with its frame id.")
    width: int | None = Field(default=None, description="Display width in pixels, after rotation.")
    height: int | None = Field(
        default=None, description="Display height in pixels, after rotation."
    )
    stored_width: int | None = None
    stored_height: int | None = None
    rotation: int = Field(
        default=0,
        description=(
            "Degrees from the stored picture to the displayed one, in ffprobe's convention: -90 "
            "means the display is the stored picture turned 90 degrees clockwise. A clip's comes "
            "from its display matrix, a photo's from EXIF orientation 6. probe normalizes -90 to 270."
        ),
    )
    clip_index: int | None = Field(
        default=None, description="The clip index inside every frame id of this file."
    )
    audio: str | None = Field(
        default=None,
        description="What the audio holds: speech, ambience, digital_silence, music, or none.",
    )
    sample_rate: int | None = None
    notes: str = ""


class SynthSet(BaseModel):
    """A built synthetic set: its folder, seed, profile and files."""

    root: Path
    seed: int
    profile: str
    files: list[SynthFile]
    elapsed_s: float = Field(description="Build time in seconds.")

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def file(self, file_id: str) -> SynthFile:
        for f in self.files:
            if f.id == file_id:
                return f
        raise KeyError(f"no file '{file_id}' in the synthetic set")

    def path(self, file_id: str) -> Path:
        """Absolute path of a file by id."""
        return self.root / self.file(file_id).path

    def by_role(self, role: str) -> list[SynthFile]:
        return [f for f in self.files if f.role == role]

    def clips(self) -> list[SynthFile]:
        return [f for f in self.files if f.kind == "video"]


# ---------------------------------------------------------------- plan


@dataclass(frozen=True)
class _Clip:
    id: str
    index: int
    role: str
    width: int  # display size
    height: int
    fps: str
    frames: int
    source: str  # lavfi video source, with {w} {h} {r} {seed} {d}
    audio: str  # speech, ambience, digital_silence
    container: str  # mp4 or mov
    rotation: int = 0  # rotation metadata written on the stored file
    figure: bool = False  # draw a head-and-shoulders figure that sways, for crop tests
    notes: str = ""


@dataclass(frozen=True)
class _ProfileSpec:
    scale: int  # multiplier on the small sizes
    seconds: float  # multiplier on clip lengths
    threads: int
    words: int
    music_s: float
    photo_long: int


_PROFILES: dict[str, _ProfileSpec] = {
    "small": _ProfileSpec(scale=1, seconds=1.0, threads=1, words=14, music_s=8.0, photo_long=640),
    "full": _ProfileSpec(scale=6, seconds=2.5, threads=4, words=40, music_s=30.0, photo_long=3000),
}

_VOCAB = (
    "open on the first word then cut to the room where every frame has a receipt "
    "and the music sits under the voice so captions land on time"
).split()

MUSIC_BPM = 120
MUSIC_FIRST_BEAT_S = 0.1
MUSIC_METER = 4
SPEECH_START_S = 0.3
SAMPLE_RATE = 48000


@dataclass(frozen=True)
class _Word:
    text: str
    start: float
    end: float
    freq: float
    probability: float


def _speech_words(seed: int, count: int) -> list[list[_Word]]:
    """Phrases of tone-burst words, with times on whole milliseconds."""
    rng = random.Random(f"cutscene-synth-speech-{seed}")
    phrases: list[list[_Word]] = []
    t_ms = int(SPEECH_START_S * 1000)
    made = 0
    vocab_at = rng.randrange(len(_VOCAB))
    while made < count:
        n = min(rng.randint(3, 6), count - made)
        phrase = []
        for _ in range(n):
            dur = rng.randint(140, 420)
            text = _VOCAB[vocab_at % len(_VOCAB)]
            vocab_at += 1
            phrase.append(
                _Word(
                    text=text,
                    start=t_ms / 1000,
                    end=(t_ms + dur) / 1000,
                    freq=float(rng.randrange(160, 340, 10)),
                    probability=round(rng.uniform(0.82, 0.99), 3),
                )
            )
            t_ms += dur + rng.randint(60, 140)
            made += 1
        phrases.append(phrase)
        t_ms += rng.randint(350, 600)
    return phrases


def _speech_expr(words: list[_Word]) -> str:
    """aevalsrc expression: a sine burst with 2 ms linear ramps per word.

    The words sit in a balanced tree of ``if`` calls on ``t``, and ffmpeg's
    ``if`` evaluates only the branch it takes, so each sample costs a few
    comparisons and one burst instead of one term per word.
    """

    def burst(w: _Word) -> str:
        s, e = f"{w.start:.3f}", f"{w.end:.3f}"
        env = f"min(1,min((t-{s})/0.002,({e}-t)/0.002))"
        tone = f"(0.32*sin(2*PI*{w.freq:.0f}*(t-{s}))+0.12*sin(2*PI*{2 * w.freq:.0f}*(t-{s})))"
        return f"if(between(t,{s},{e}),{env}*{tone},0)"

    def tree(lo: int, hi: int) -> str:
        if hi - lo == 1:
            return burst(words[lo])
        mid = (lo + hi) // 2
        return f"if(lt(t,{words[mid].start:.3f}),{tree(lo, mid)},{tree(mid, hi)})"

    return tree(0, len(words)) if words else "0"


def _music_expr() -> str:
    period = 60.0 / MUSIC_BPM
    o = f"{MUSIC_FIRST_BEAT_S:.3f}"
    p = f"{period:.6f}"
    m = f"mod(t-{o},{p})"
    accent = f"if(lt(mod(floor((t-{o})/{p}),{MUSIC_METER}),1),0.55,0.38)"
    kick = f"gte(t,{o})*{accent}*exp(-28*{m})*sin(2*PI*(52+90*exp(-40*{m}))*{m})"
    pad = "0.05*sin(2*PI*220*t)+0.04*sin(2*PI*277.18*t)+0.035*sin(2*PI*329.63*t)"
    return f"{kick}+{pad}"


def _plan(profile: _ProfileSpec, seed: int, speech_end_s: float) -> list[_Clip]:
    k = profile.scale
    sec = profile.seconds

    def frames(seconds: float, fps: str) -> int:
        return max(1, round(seconds * sec * Fraction(fps)))

    talk_frames = max(1, int((speech_end_s + 0.5) * 30) + 1)
    return [
        _Clip(
            "wide",
            1,
            "broll",
            320 * k,
            180 * k,
            "30000/1001",
            frames(4, "30000/1001"),
            "testsrc2=s={w}x{h}:r={r}:d={d}",
            "ambience",
            "mp4",
            notes="testsrc2 pattern at the NTSC rate.",
        ),
        _Clip(
            "talk",
            2,
            "talking_head",
            180 * k,
            320 * k,
            "30/1",
            talk_frames,
            "color=c=0x2b3440:s={w}x{h}:r={r}:d={d}",
            "speech",
            "mp4",
            figure=True,
            notes="Portrait clip of a drawn figure whose audio is the speech track; the transcript fixture describes it.",
        ),
        _Clip(
            "slowmo",
            3,
            "slowmo",
            320 * k,
            180 * k,
            "120/1",
            frames(2, "120/1"),
            "sierpinski=s={w}x{h}:r={r}:seed={seed}:jump=8:type=triangle",
            "ambience",
            "mp4",
            notes="120 fps with new content on every frame, for frame-selection slow motion.",
        ),
        _Clip(
            "rotated",
            4,
            "rotated",
            180 * k,
            320 * k,
            "30/1",
            frames(3, "30/1"),
            "smptehdbars=s={w}x{h}:r={r}:d={d}",
            "ambience",
            "mov",
            rotation=-90,
            notes="Stored landscape with -90 rotation metadata; displays portrait.",
        ),
        _Clip(
            "silent",
            5,
            "silent",
            256 * k,
            144 * k,
            "24000/1001",
            frames(3, "24000/1001"),
            "cellauto=s={w}x{h}:r={r}:seed={seed}:rule=110:scroll=1:full=1",
            "digital_silence",
            "mov",
            notes="Audio is exact digital zero, like a camera with its input off.",
        ),
        _Clip(
            "square",
            6,
            "broll",
            240 * k,
            240 * k,
            "25/1",
            frames(2, "25/1"),
            "testsrc=s={w}x{h}:r={r}:d={d}",
            "ambience",
            "mp4",
            notes="Square frame at 25 fps.",
        ),
    ]


# ---------------------------------------------------------------- builders


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _draw_figure(img: Image.Image, frame: int, fps: Fraction) -> None:
    """A head-and-shoulders shape that sways left and right once every 4 seconds."""
    from PIL import ImageDraw

    w, h = img.size
    t = frame / fps
    # Triangle wave in exact rational time, so the drawing has no float drift.
    phase = float((t / 4) % 1)
    sway = (4 * phase - 1) if phase < 0.5 else (3 - 4 * phase)
    cx = w / 2 + sway * w * 0.18
    head_r = w * 0.2
    head_cy = h * 0.3
    draw = ImageDraw.Draw(img)
    draw.ellipse((cx - w * 0.42, h * 0.52, cx + w * 0.42, h * 1.15), fill=(58, 92, 140))
    draw.ellipse(
        (cx - head_r, head_cy - head_r * 1.2, cx + head_r, head_cy + head_r * 1.2),
        fill=(214, 160, 120),
    )


def _audio_input(kind: str, seconds: float, seed: int, speech_wav: Path) -> list[str]:
    d = f"{seconds:.3f}"
    if kind == "speech":
        return ["-i", str(speech_wav)]
    if kind == "digital_silence":
        src = f"anullsrc=r={SAMPLE_RATE}:cl=mono:d={d}"
    else:
        src = f"anoisesrc=r={SAMPLE_RATE}:c=pink:a=0.02:seed={seed}:d={d}"
    return ["-f", "lavfi", "-i", src]


def _encode_clip(
    clip: _Clip, out: Path, seed: int, threads: int, speech_wav: Path, timeout_s: float
) -> None:
    rate = Fraction(clip.fps)
    seconds = float(clip.frames / rate)
    stored_w, stored_h = (
        (clip.height, clip.width) if clip.rotation in (90, -90) else (clip.width, clip.height)
    )
    clip_seed = (seed * 7919 + clip.index * 104729) % (2**31 - 1)
    src = clip.source.format(
        w=clip.width, h=clip.height, r=clip.fps, d=f"{seconds + 1:.3f}", seed=clip_seed
    )
    started = time.monotonic()
    reader = ff.popen_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            src,
            "-frames:v",
            str(clip.frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout_pipe=True,
    )
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    target = tmp if clip.rotation else out
    enc_args = [
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{stored_w}x{stored_h}",
        "-framerate",
        clip.fps,
        "-i",
        "-",
        *_audio_input(clip.audio, seconds, clip_seed, speech_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-g",
        str(max(1, round(float(rate)))),
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        str(SAMPLE_RATE),
        "-frames:v",
        str(clip.frames),
        "-t",
        f"{seconds:.6f}",
        *ff.bitexact_output_args(threads=threads),
        "-movflags",
        "+faststart",
        str(target),
    ]
    writer: subprocess.Popen[bytes] | None = None
    written = 0
    try:
        writer = ff.popen_ffmpeg(enc_args, stdin_pipe=True)
        assert reader.stdout is not None and writer.stdin is not None
        frame_bytes = clip.width * clip.height * 3
        try:
            while written < clip.frames:
                buf = reader.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                img = Image.frombytes("RGB", (clip.width, clip.height), buf)
                if clip.figure:
                    _draw_figure(img, written, Fraction(clip.fps))
                draw_frame_id(img, encode_frame_id(clip.index, written))
                if clip.rotation == -90:
                    # A -90 display matrix turns stored pixels 90 degrees clockwise for display,
                    # so the stored picture is the display picture turned counterclockwise.
                    img = img.transpose(Image.Transpose.ROTATE_90)
                elif clip.rotation == 90:
                    img = img.transpose(Image.Transpose.ROTATE_270)
                writer.stdin.write(img.tobytes())
                written += 1
        except BrokenPipeError:
            # The encoder exited early; check_popen below reports its stderr.
            pass
        finally:
            try:
                writer.stdin.close()
            except BrokenPipeError:
                pass
        # check_popen drains what the reader still has to write, so it cannot block.
        ff.check_popen(reader, started, timeout_s)
        ff.check_popen(writer, started, timeout_s)
        if written != clip.frames:
            raise errors.ToolError(
                f"clip {clip.id}: the lavfi source gave {written} of {clip.frames} frames",
                code="synth_failed",
            )
    except BaseException:
        for proc in (reader, writer):
            if proc is not None:
                ff.stop_popen(proc)
        target.unlink(missing_ok=True)
        raise
    if clip.rotation:
        try:
            ff.run_ffmpeg(
                [
                    "-y",
                    "-display_rotation:v:0",
                    str(clip.rotation),
                    "-i",
                    str(tmp),
                    "-map",
                    "0",
                    "-c",
                    "copy",
                    *ff.bitexact_output_args(threads=1),
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                timeout_s=timeout_s,
            )
        finally:
            tmp.unlink(missing_ok=True)


def _write_wav(expr: str, seconds: float, out: Path, timeout_s: float) -> None:
    ff.run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc=exprs='{expr}':s={SAMPLE_RATE}:c=mono:d={seconds:.3f}",
            "-c:a",
            "pcm_s16le",
            *ff.bitexact_output_args(threads=1),
            str(out),
        ],
        timeout_s=timeout_s,
    )


def _gradient(
    size: tuple[int, int], a: tuple[int, int, int], b: tuple[int, int, int], angle: int
) -> Image.Image:
    ramp = Image.linear_gradient("L").rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    ramp = ramp.resize(size, Image.Resampling.BICUBIC)
    return Image.composite(Image.new("RGB", size, b), Image.new("RGB", size, a), ramp)


def _photo(rng: random.Random, size: tuple[int, int], frame_id: int) -> Image.Image:
    from PIL import ImageDraw

    def color() -> tuple[int, int, int]:
        return (rng.randrange(256), rng.randrange(256), rng.randrange(256))

    img = _gradient(size, color(), color(), rng.choice((0, 45, 90, 135)))
    draw = ImageDraw.Draw(img)
    w, h = size
    for _ in range(12):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        x1, y1 = x0 + rng.randrange(w // 8, w // 3), y0 + rng.randrange(h // 8, h // 3)
        if rng.random() < 0.5:
            draw.ellipse((x0, y0, x1, y1), fill=color())
        else:
            draw.rectangle((x0, y0, x1, y1), fill=color())
    draw_frame_id(img, frame_id)
    return img


def _probe_media(path: Path) -> dict[str, Any]:
    return ff.run_ffprobe_json(["-show_format", "-show_streams", str(path)])


def _rotation_of(stream: dict[str, Any]) -> int:
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            return int(sd["rotation"])
    return 0


def build_set(
    out_dir: str | os.PathLike[str],
    *,
    seed: int = 0,
    profile: Profile = "small",
    timeout_s: float = 300.0,
) -> SynthSet:
    """Build the synthetic set for ``seed`` and ``profile`` in ``out_dir``.

    ``small`` took 0.8 to 1.2 seconds and wrote 2.4 MB on an Apple M4 with
    ffmpeg 8.1. ``full`` uses 6x the frame sizes (1920x1080 for the wide clip),
    2.5x the clip lengths and 30 s of music; it took 40 seconds and wrote
    30 MB on the same machine, so it is for manual runs, not the test suite.
    Existing files with the set's names are replaced; other files in
    ``out_dir`` are left alone. ``timeout_s`` bounds each ffmpeg process.
    Raises :class:`cutscene.core.ffmpeg.Unavailable` when the build lacks
    libx264 or a lavfi source the set needs.
    """
    if profile not in _PROFILES:
        raise ValueError(f"profile must be one of {sorted(_PROFILES)}, not {profile!r}")
    for feature in (
        "libx264",
        "aac",
        "testsrc",
        "testsrc2",
        "color",
        "sierpinski",
        "cellauto",
        "smptehdbars",
        "aevalsrc",
        "anoisesrc",
        "anullsrc",
    ):
        ff.require(feature)
    spec = _PROFILES[profile]
    t0 = time.monotonic()
    root = Path(out_dir).resolve()
    for sub in ("clips", "audio", "photos", "fixtures"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    phrases = _speech_words(seed, spec.words)
    words = [w for ph in phrases for w in ph]
    speech_end = words[-1].end if words else SPEECH_START_S
    speech_expr = _speech_expr(words)
    clips = _plan(spec, seed, speech_end)
    talk = next(c for c in clips if c.id == "talk")
    speech_seconds = float(talk.frames / Fraction(talk.fps))
    rng = random.Random(f"cutscene-synth-photos-{seed}")

    # The talking-head clip muxes speech.wav, so the WAV is written first.
    speech_wav = root / "audio" / "speech.wav"
    _write_wav(speech_expr, speech_seconds, speech_wav, timeout_s)
    jobs: list[Callable[[], None]] = []
    for clip in clips:
        out = root / "clips" / f"{clip.id}.{clip.container}"
        jobs.append(
            functools.partial(_encode_clip, clip, out, seed, spec.threads, speech_wav, timeout_s)
        )
    jobs.append(
        functools.partial(
            _write_wav, _music_expr(), spec.music_s, root / "audio" / "music.wav", timeout_s
        )
    )
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 1), 8)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        for fut in [pool.submit(j) for j in jobs]:
            fut.result()
    finally:
        # On a failure, jobs that have not started are dropped; running ones finish.
        pool.shutdown(wait=True, cancel_futures=True)

    # Photos: drawn by Pillow, written in a fixed order from one RNG.
    long_side = spec.photo_long
    photo_specs = [
        ("photo_landscape", 40, (long_side, long_side * 2 // 3), "JPEG", 1),
        ("photo_portrait", 41, (long_side * 4 // 5, long_side), "PNG", 1),
        ("photo_exif", 42, (long_side * 3 // 4, long_side), "JPEG", 6),
    ]
    photo_meta: dict[str, dict[str, Any]] = {}
    for pid, index, display, fmt, orientation in photo_specs:
        img = _photo(rng, display, encode_frame_id(index, 0))
        ext = "jpg" if fmt == "JPEG" else "png"
        path = root / "photos" / f"{pid}.{ext}"
        if fmt == "JPEG":
            exif = Image.Exif()
            if orientation == 6:
                # Orientation 6: the viewer turns the stored picture 90 degrees clockwise.
                img = img.transpose(Image.Transpose.ROTATE_90)
                exif[0x0112] = 6
            img.save(
                path,
                "JPEG",
                quality=92,
                subsampling=0,
                optimize=False,
                exif=exif.tobytes() if orientation != 1 else b"",
            )
        else:
            img.save(path, "PNG", optimize=False, compress_level=6)
        photo_meta[pid] = {
            "index": index,
            "display": display,
            "stored": img.size,
            "orientation": orientation,
        }

    # Fixtures.
    transcript = {
        "schema": "cutscene.synth.transcript/1",
        "source": "clips/talk.mp4",
        "also_matches": ["audio/speech.wav"],
        "engine": "fixture",
        "language": "en",
        "text": " ".join(w.text for w in words),
        "notes": "Each word is one tone burst; start and end are the burst's first and last sample, to the millisecond.",
        "segments": [
            {
                "id": i,
                "start": ph[0].start,
                "end": ph[-1].end,
                "text": " ".join(w.text for w in ph),
                "words": [
                    {"word": w.text, "start": w.start, "end": w.end, "probability": w.probability}
                    for w in ph
                ],
            }
            for i, ph in enumerate(phrases)
        ],
    }
    (root / "fixtures" / "talk.words.json").write_text(
        json.dumps(transcript, indent=2) + "\n", encoding="utf-8"
    )
    period = 60.0 / MUSIC_BPM
    n_beats = int((spec.music_s - MUSIC_FIRST_BEAT_S) / period) + 1
    beat_times = [round(MUSIC_FIRST_BEAT_S + k * period, 6) for k in range(n_beats)]
    # The ground truth in the same beats/1 shape that beat_grid returns. No sha256: the
    # WAV's bytes can change with the C library, and this file must not.
    grid = BeatGrid(
        source="audio/music.wav",
        duration_s=spec.music_s,
        bpm=float(MUSIC_BPM),
        first_beat_s=MUSIC_FIRST_BEAT_S,
        period_s=period,
        meter=MUSIC_METER,
        beats=beat_times,
        downbeats=beat_times[::MUSIC_METER],
        snapped=True,
    )
    (root / "fixtures" / "music.beats.json").write_text(grid.to_json(), encoding="utf-8")

    # Manifest.
    files: list[SynthFile] = []
    for clip in clips:
        rel = f"clips/{clip.id}.{clip.container}"
        p = root / rel
        info = _probe_media(p)
        v = next(s for s in info["streams"] if s.get("codec_type") == "video")
        files.append(
            SynthFile(
                id=clip.id,
                path=rel,
                role=clip.role,
                kind="video",
                sha256=_sha256(p),
                size_bytes=p.stat().st_size,
                duration_s=round(float(info["format"]["duration"]), 6),
                fps=v.get("r_frame_rate"),
                frames=clip.frames,
                width=clip.width,
                height=clip.height,
                stored_width=int(v["width"]),
                stored_height=int(v["height"]),
                rotation=_rotation_of(v),
                clip_index=clip.index,
                audio=clip.audio,
                sample_rate=SAMPLE_RATE,
                notes=clip.notes,
            )
        )
    for aid, role, audio, notes in (
        ("speech", "speech", "speech", "Tone bursts, one per word of fixtures/talk.words.json."),
        (
            "music",
            "music",
            "music",
            f"{MUSIC_BPM} BPM, first beat at {MUSIC_FIRST_BEAT_S} s; see fixtures/music.beats.json.",
        ),
    ):
        rel = f"audio/{aid}.wav"
        p = root / rel
        info = _probe_media(p)
        files.append(
            SynthFile(
                id=aid,
                path=rel,
                role=role,
                kind="audio",
                sha256=_sha256(p),
                size_bytes=p.stat().st_size,
                duration_s=round(float(info["format"]["duration"]), 6),
                audio=audio,
                sample_rate=SAMPLE_RATE,
                notes=notes,
            )
        )
    for pid, _index, _display, fmt, _orientation in photo_specs:
        meta = photo_meta[pid]
        rel = f"photos/{pid}.{'jpg' if fmt == 'JPEG' else 'png'}"
        p = root / rel
        dw, dh = meta["display"]
        sw, sh = meta["stored"]
        files.append(
            SynthFile(
                id=pid,
                path=rel,
                role="photo",
                kind="image",
                sha256=_sha256(p),
                size_bytes=p.stat().st_size,
                width=dw,
                height=dh,
                stored_width=sw,
                stored_height=sh,
                clip_index=meta["index"],
                rotation=-90 if meta["orientation"] == 6 else 0,
                notes="EXIF orientation 6: stored landscape, displayed portrait."
                if meta["orientation"] == 6
                else "",
            )
        )
    for fid, rel, role, notes in (
        (
            "transcript",
            "fixtures/talk.words.json",
            "transcript",
            "segments[].words[] for clips/talk.mp4 and audio/speech.wav; each word's start and end "
            "are its burst's first and last sample, to the millisecond.",
        ),
        (
            "beats",
            "fixtures/music.beats.json",
            "beats",
            "beats/1 for audio/music.wav: a pitched kick on every beat, louder on each downbeat, "
            "over a quiet A major pad.",
        ),
    ):
        p = root / rel
        files.append(
            SynthFile(
                id=fid,
                path=rel,
                role=role,
                kind="json",
                sha256=_sha256(p),
                size_bytes=p.stat().st_size,
                notes=notes,
            )
        )

    caps = ff.capabilities()
    manifest = {
        "schema": SYNTH_SCHEMA,
        "generator": "cutscene.core.synth",
        "seed": seed,
        "profile": profile,
        "ffmpeg_version": caps.version,
        "ffmpeg_configuration_sha256": caps.configuration_sha256,
        "pillow_version": PIL.__version__,
        "frame_id": {
            "layout": "8x8 cells centered, 1-cell gray quiet zone, ring alternates starting white at the top-left",
            "code_side": f"{_CODE_FRACTION} of the shorter side",
            "bits": "24-bit id (6-bit clip index, 18-bit frame) + CRC-8 (poly 0x07) + fixed 1010",
        },
        "byte_stability": "Same seed, profile, ffmpeg build and Pillow version give identical bytes for every file. "
        "The transcript and beats fixtures and the frame ids are identical on any machine. Video, JPEG, PNG and "
        "WAV bytes can change with the CPU architecture (swscale rounding) and with the ffmpeg, encoder, libjpeg, "
        "zlib or C library version.",
        "files": [f.model_dump(mode="json") for f in files],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return SynthSet(
        root=root,
        seed=seed,
        profile=profile,
        files=files,
        elapsed_s=round(time.monotonic() - t0, 3),
    )

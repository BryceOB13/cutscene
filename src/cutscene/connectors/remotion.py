"""Remotion export: an edl/1 edit list as a Remotion project that draws the same cut.

Owned by module C2 (CONTRACTS.md, section 7). The C1 dispatcher
(:func:`cutscene.connectors.export`) is the entry point; it validates the edit,
probes the sources, checks the output folder and calls :func:`planned_files`
and :func:`export` here.

What the export writes, into ``<out_dir>/<name>_remotion/``:

- the template that ships with cutscene (``package.json`` with every version
  pinned, ``package-lock.json``, ``tsconfig.json``, ``src/index.ts``,
  ``src/Root.tsx``, ``src/Edit.tsx``, ``README.md``). It is TypeScript that
  cutscene ships as data and contains no Remotion source code;
- ``src/edit.json``, from :func:`edit_data`: one composition per rendition,
  with every frame position, crop, transition weight and overlay box computed
  here from the edit's time model, so the components only draw them;
- ``public/``: a symbolic link to the folder of every source, asset and font
  (never a copy, so disk use stays flat; Remotion's file server refuses a
  path that is itself a link and serves a file inside a linked folder), and a
  filled HTML page for each card template.

How the edit maps:

- each storyline segment is a ``Sequence`` at the frames ``edl.layout`` gives.
  A clip is ``OffthreadVideo`` with ``startFrom``, ``endAt`` and
  ``playbackRate``; a speed ramp becomes the constant-speed pieces of
  ``edl.speed_pieces``. Media times sit on the source's frame grid, placed
  inside each frame by :func:`safe_offset`, so the frame Remotion extracts is
  the frame ``edl.frame_map`` names;
- crops are ``edl.effective_crop`` per rendition, drawn as CSS position and
  size; moving crops are listed frame by frame;
- dissolves, dips and spins use the renderer's own weights and angles;
- a look's color part is measured: the look runs through ffmpeg (M6's
  ``apply_look``) on a calibration image, and an SVG color matrix plus
  per-channel curves are fitted to the result. The fit's error is in
  edit.json and the fidelity line. Blur and vignette map to SVG and CSS; sharpening and
  grain have no counterpart and are listed as dropped;
- overlays, captions and cards are components with the boxes, sizes and
  colors of cutscene's renderer; text is drawn by the browser;
- music, voice files, ambience and sound effects are ``Audio``; mix
  automation (ducking, the voice chain, the loudness target) is dropped.

No network inside a call: :func:`export` never runs ``npm install``. The round
trip reads ``src/edit.json`` back, compares it with the edit and follows every
link in ``public/``; the linked sources are the user's files and are not
listed as written or hashed. With
``options["verify"]`` true and ``node_modules`` in the project,
:func:`verify_project` also runs ``npx remotion compositions`` and compares
each composition's ``durationInFrames``.

Error codes added here: ``remotion_timeout`` (``npx remotion compositions``
ran past its time limit). Others come from the shared set: ``not_found``,
``invalid_input``, ``exists`` (refused: a real file or folder where the
export puts a link), ``unavailable`` (feature ``node`` or ``chrome``).
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cutscene import __version__
from cutscene.core import edl as e
from cutscene.errors import NotFound, Refused, ToolError, Unavailable
from cutscene.schemas.base import pointer
from cutscene.schemas.export import ExportedFile, ExportRequest, ExportResult, Fidelity, RoundTrip

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle, PackCaptions

__all__ = [
    "EDIT_FORMAT",
    "OPTIONS",
    "REMOTION_VERSION",
    "TEMPLATE_FILES",
    "TIME_EPSILON",
    "edit_data",
    "export",
    "parse_compositions",
    "planned_files",
    "project_dir",
    "safe_offset",
    "verify_project",
]

REMOTION_VERSION = "4.0.542"
"""The one Remotion version the template's ``package.json`` and ``package-lock.json`` pin."""

OPTIONS: dict[str, str] = {
    "verify": "true: when the project has node_modules, also run npx remotion compositions and compare durationInFrames",
}
"""The options the remotion target takes, for the dispatcher's option check."""

EDIT_FORMAT = "cutscene.remotion-edit/1"
"""The ``format`` value of ``src/edit.json``."""

TEMPLATE_FILES: tuple[str, ...] = (
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "src/index.ts",
    "src/Root.tsx",
    "src/Edit.tsx",
    "README.md",
)
"""The template's files, copied into every project in this order."""

BROWSER_TEXT = "browser text in cutscene's boxes"
"""How cards, text overlays and caption styling are drawn: the browser shapes the glyphs."""

LICENSE_NOTE = (
    "free for individuals, non-profits and companies of up to 3; "
    "others need a company license (remotion.dev/license)."
)

VERIFY_TIMEOUT_S = 300.0
IDENTITY_RMS = 1.0
"""A look whose color part moves colors by less than this RMS (and at most 3 levels) draws no filter.

ffmpeg's round trip through YUV alone moves colors by about 0.4 levels on
average and 2 at most, so a look this close to unchanged is that noise.
"""
TABLE_SIZE = 65
"""Entries in each per-channel curve of a fitted look (feComponentTransfer table)."""

_SPATIAL_FILTERS = frozenset({"unsharp", "vignette", "noise", "gblur"})
_CALIBRATION_LEVELS = 9
_BLOCK = 4
_VIGNETTE_STOPS = 33
_DEFAULT_SFX_GAIN_DB = -6.0
_ROLE_BY_TEMPLATE = {
    "package.json": "project",
    "package-lock.json": "project",
    "tsconfig.json": "project",
    "src/index.ts": "project",
    "src/Root.tsx": "project",
    "src/Edit.tsx": "project",
    "README.md": "readme",
}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------- small helpers


def project_dir(request: ExportRequest) -> Path:
    """The project folder an export writes: ``<out_dir>/<name>_remotion``."""
    return request.out_dir / f"{request.name}_remotion"


def _composition_id(rendition_id: str) -> str:
    """A Remotion composition id for a rendition: underscores become hyphens, the only change Remotion needs."""
    return rendition_id.replace("_", "-")


def _gain(db: float) -> float:
    return round(math.pow(10.0, db / 20.0), 6)


def _r(value: float, digits: int = 6) -> float:
    out = round(float(value), digits)
    return 0.0 if out == 0 else out


def _rect(values: Sequence[int]) -> list[int]:
    return [int(v) for v in values]


def _pixel(value: float) -> int:
    """The whole pixel nearest a position, halves up: the rule cutscene's overlays use."""
    return math.floor(value + 0.5)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _template_root() -> Any:
    from importlib.resources import files

    return files("cutscene.connectors").joinpath("remotion_template")


def _template_bytes(rel: str) -> bytes:
    node = _template_root()
    for part in rel.split("/"):
        node = node.joinpath(part)
    data: bytes = node.read_bytes()
    return data


# ---------------------------------------------------------------- safe arithmetic for filter options


_CONSTANTS = {"PI": math.pi, "E": math.e, "PHI": (1.0 + math.sqrt(5.0)) / 2.0}


def _evaluate(text: str | float | int, names: Mapping[str, float] | None = None) -> float | None:
    """A filter option as a number: a number, or arithmetic on numbers, PI, E, PHI and the given names.

    Returns ``None`` for anything else, such as an expression in ``t`` (time),
    which changes per frame and has no fixed CSS value.
    """
    if isinstance(text, (int, float)):
        return float(text)
    scope = {**_CONSTANTS, **(names or {})}
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, RecursionError, MemoryError):
        return None

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in scope:
            return scope[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        raise ValueError(type(node).__name__)

    try:
        value = walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------- the public folder


@dataclass
class _Public:
    """What the project's ``public/`` folder holds: links to real folders and generated pages.

    Remotion's file server answers 404 for a path that is itself a symbolic
    link, and serves a file inside a linked folder. So each folder that holds
    a source, an asset or a font is linked once (``media/<key>`` points at the
    real folder) and edit.json names the file inside it.
    """

    dirs: dict[str, Path] = field(default_factory=dict)
    """Link path under public/ -> the real folder it points at."""
    files: dict[str, Path] = field(default_factory=dict)
    """Published file path under public/ (through a link) -> the real file."""
    pages: dict[str, str] = field(default_factory=dict)
    """Published path under public/ -> generated text (card templates)."""
    _by_real: dict[tuple[str, str], str] = field(default_factory=dict)

    def link_dir(self, real: Path, folder: str) -> str:
        """Link a real folder under ``folder`` once and return the link's path under public/."""
        key = (folder, str(real))
        if key in self._by_real:
            return self._by_real[key]
        base = _SAFE_NAME.sub("_", real.name).strip("._") or "files"
        name = f"{folder}/{base}"
        n = 2
        while name in self.dirs:
            name = f"{folder}/{base}_{n}"
            n += 1
        self.dirs[name] = real
        self._by_real[key] = name
        return name

    def link(self, real: Path, folder: str) -> str:
        """Publish a real file through a link to its folder and return its path under public/."""
        published = f"{self.link_dir(real.parent, folder)}/{real.name}"
        self.files[published] = real
        return published


# ---------------------------------------------------------------- looks


def _calibration() -> tuple[np.ndarray, np.ndarray, int]:
    """The calibration colors (cube, then a gray ramp) and the image that holds them as 4x4 blocks."""
    levels = np.round(np.linspace(0.0, 255.0, _CALIBRATION_LEVELS)).astype(np.uint8)
    cube = np.array([[r, g, b] for r in levels for g in levels for b in levels], dtype=np.uint8)
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    colors = np.vstack([cube, ramp])
    cols = 32
    rows = math.ceil(len(colors) / cols)
    image = np.zeros((rows * _BLOCK, cols * _BLOCK, 3), dtype=np.uint8)
    for i, color in enumerate(colors):
        r, c = divmod(i, cols)
        image[r * _BLOCK : (r + 1) * _BLOCK, c * _BLOCK : (c + 1) * _BLOCK] = color
    return colors, image, len(cube)


def _read_blocks(image: np.ndarray, count: int) -> np.ndarray:
    cols = image.shape[1] // _BLOCK
    out = np.zeros((count, 3), dtype=np.float64)
    lo, hi = _BLOCK // 2 - 1, _BLOCK // 2 + 1
    for i in range(count):
        r, c = divmod(i, cols)
        patch = image[r * _BLOCK + lo : r * _BLOCK + hi, c * _BLOCK + lo : c * _BLOCK + hi]
        out[i] = patch.reshape(-1, 3).mean(axis=0)
    return out


def _apply_model(inp: np.ndarray, matrix: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """What the SVG filter does to colors in 0..1: the color matrix, a clamp, then each channel's table."""
    mixed = np.clip(np.hstack([inp, np.ones((len(inp), 1))]) @ matrix, 0.0, 1.0)
    grid = np.linspace(0.0, 1.0, tables.shape[1])
    return np.stack([np.interp(mixed[:, ch], grid, tables[ch]) for ch in range(3)], axis=1)


@dataclass(frozen=True)
class _ColorFit:
    matrix: list[float]
    tables: dict[str, list[float]]
    rms: float
    worst: float
    identity: bool


def _fit_color(look: e.Look, config: Config, pack: PackBundle | None) -> _ColorFit:
    """Fit an SVG color matrix and per-channel curves to what ffmpeg does with the look's color part."""
    from PIL import Image

    from cutscene.core.looks import apply_look

    colors, image, cube_count = _calibration()
    graded = apply_look(Image.fromarray(image), look, config=config, pack=pack)
    out = _read_blocks(np.asarray(graded.convert("RGB"), dtype=np.uint8), len(colors)) / 255.0
    inp = colors.astype(np.float64) / 255.0
    x = np.hstack([inp, np.ones((len(inp), 1))])
    matrix, *_ = np.linalg.lstsq(x[:cube_count], out[:cube_count], rcond=None)
    ramp_in = x[cube_count:]
    ramp_out = out[cube_count:]
    mixed = np.clip(ramp_in @ matrix, 0.0, 1.0)
    grid = np.linspace(0.0, 1.0, TABLE_SIZE)
    tables = np.zeros((3, TABLE_SIZE))
    for ch in range(3):
        xs = mixed[:, ch]
        residual = ramp_out[:, ch] - xs
        order = np.argsort(xs, kind="stable")
        xs_sorted, res_sorted = xs[order], residual[order]
        unique, index = np.unique(xs_sorted, return_index=True)
        if len(unique) < 2:
            tables[ch] = grid
            continue
        means = np.array(
            [
                res_sorted[a:b].mean()
                for a, b in zip(index, [*index[1:], len(xs_sorted)], strict=True)
            ]
        )
        tables[ch] = np.clip(grid + np.interp(grid, unique, means), 0.0, 1.0)
    predicted = _apply_model(inp, matrix, tables)
    error = (predicted - out) * 255.0
    rms = float(np.sqrt(np.mean(error**2)))
    worst = float(np.max(np.abs(error)))
    change = (out - inp) * 255.0
    identity = bool(
        float(np.sqrt(np.mean(change**2))) < IDENTITY_RMS and float(np.max(np.abs(change))) <= 3.0
    )
    rows = []
    for ch in range(3):
        rows += [
            _r(matrix[0, ch], 5),
            _r(matrix[1, ch], 5),
            _r(matrix[2, ch], 5),
            0.0,
            _r(matrix[3, ch], 5),
        ]
    rows += [0.0, 0.0, 0.0, 1.0, 0.0]
    return _ColorFit(
        matrix=rows,
        tables={name: [_r(v, 5) for v in tables[ch]] for ch, name in enumerate("rgb")},
        rms=round(rms, 2),
        worst=round(worst, 1),
        identity=identity,
    )


def _vignette_stops(angle: float) -> list[float]:
    """The vignette's gain from the center (0) to the half diagonal (1): cos(angle * d) to the 4th power."""
    stops = []
    for i in range(_VIGNETTE_STOPS):
        d = i / (_VIGNETTE_STOPS - 1)
        c = math.cos(angle * d)
        stops.append(_r(max(c, 0.0) ** 4, 5))
    return stops


def _fraction_of(text: str | float | int, size_name: str) -> float | None:
    """A position option that ffmpeg evaluates with w and h, as a fraction of that size, when it scales with it."""
    one = _evaluate(text, {"w": 1.0, "h": 1.0, "W": 1.0, "H": 1.0})
    two = _evaluate(text, {"w": 2.0, "h": 2.0, "W": 2.0, "H": 2.0})
    if one is None or two is None or abs(two - 2.0 * one) > 1e-9:
        return None
    return one


def _look_data(
    look_id: str, look: e.Look, config: Config, pack: PackBundle | None, *, measure: bool = True
) -> tuple[dict[str, Any], str]:
    """A look as edit.json holds it, and what its blur, vignette and dropped filters became.

    The color part's fit error goes into the data as ``fitRms`` and
    ``fitWorst`` (levels of 255 against ffmpeg's own output).

    ``measure=False`` skips the ffmpeg measurement of the color part (the
    planning pass needs only the file list).
    """
    color_filters = [f for f in look.filters if f.name not in _SPATIAL_FILTERS]
    parts: list[str] = []
    dropped: list[str] = []
    data: dict[str, Any] = {
        "id": look_id,
        "filter": False,
        "matrix": None,
        "tables": None,
        "blurPx": 0.0,
        "vignette": None,
    }
    if (look.lut is not None or color_filters) and measure:
        color_look = e.Look(intent=look.intent, lut=look.lut, filters=color_filters)
        fit = _fit_color(color_look, config, pack)
        if not fit.identity:
            data["matrix"] = fit.matrix
            data["tables"] = fit.tables
            data["filter"] = True
        data["fitRms"] = fit.rms
        data["fitWorst"] = fit.worst
    for flt in look.filters:
        name = str(flt.name)
        args = dict(flt.args)
        if name == "gblur":
            sigma = _evaluate(args.get("sigma", 0.5))
            if sigma is None:
                dropped.append("gblur with a sigma that changes per frame")
                continue
            data["blurPx"] = _r(float(data["blurPx"]) + sigma, 4)
            data["filter"] = True
            parts.append(f"gblur as a {sigma:g} px SVG blur")
        elif name == "vignette":
            angle = _evaluate(args.get("angle", "PI/5"))
            cx = _fraction_of(args.get("x0", "w/2"), "w")
            cy = _fraction_of(args.get("y0", "h/2"), "h")
            mode = str(args.get("mode", "forward"))
            aspect = _evaluate(args.get("aspect", 1))
            if angle is None or cx is None or cy is None or mode != "forward":
                dropped.append(
                    "vignette with options CSS cannot hold (a per-frame value or backward mode)"
                )
                continue
            data["vignette"] = {"cx": _r(cx, 5), "cy": _r(cy, 5), "stops": _vignette_stops(angle)}
            note = "vignette as a radial gradient"
            if aspect is not None and abs(aspect - 1.0) > 1e-9:
                note += " (drawn round; the look asks for aspect " + f"{aspect:g})"
            parts.append(note)
        elif name == "unsharp":
            dropped.append("unsharp (sharpening has no CSS counterpart)")
        elif name == "noise":
            dropped.append("noise (grain has no CSS counterpart)")
    line = "; ".join(parts)
    if dropped:
        line += ("; " if line else "") + "dropped " + ", ".join(dropped)
    return data, line


# ---------------------------------------------------------------- clips and their pieces


TIME_EPSILON = Fraction(1, 1_000_000)
"""The smallest offset, in source frames, :func:`safe_offset` places a media time past its frame's start."""


def safe_offset(
    start: Fraction | float, per_frame: Fraction | float, count: int
) -> Fraction | float:
    """How far past ``start`` to place a run of media times so each lands in the frame the frame map names.

    The frame map shows source frame ``floor(start + j * per_frame)`` at
    output frame ``j`` (in source frames). Remotion's extractor returns the
    frame that holds the time it is asked for, after rounding that time to
    the stream's time base, so a time just under the next frame's start can
    come back as the next frame. Measured on the generated set: a time 0.0023
    of a frame under a boundary of a 120 fps file with a 1/15360 time base
    came back as the later frame. So each time sits as far from the next
    boundary as the run allows: ``TIME_EPSILON`` past the frame map's value,
    which clears floating-point error at a frame's start, and never more than
    half of the room the run leaves (``1 - max frac(start + j * per_frame)``).
    Exact for fractions; floats (ramp pieces) use the same rule on floats.
    """
    if count <= 0:
        return TIME_EPSILON
    if isinstance(start, Fraction) and isinstance(per_frame, Fraction):
        den = start.denominator * per_frame.denominator
        a = start.numerator * per_frame.denominator
        step = per_frame.numerator * start.denominator
        worst = 0
        for j in range(min(count, den)):
            worst = max(worst, (a + j * step) % den)
        room = 1 - Fraction(worst, den)
        return min(TIME_EPSILON, room / 2)
    values = float(start) + np.arange(count, dtype=np.float64) * float(per_frame)
    fracs = values - np.floor(values)
    room_f = 1.0 - float(np.max(fracs))
    return min(float(TIME_EPSILON), room_f / 2.0)


def _pieces(
    seg: e.ClipSegment,
    *,
    frames: int,
    head: int,
    tail: int,
    fps: Fraction,
    src_fps: Fraction,
) -> list[dict[str, Any]]:
    """The OffthreadVideo pieces of a clip, in frames of the composition, from the start of its head.

    A clip at one constant speed is one piece whose media time at output
    frame ``j`` is the in point's source frame plus ``j`` times the source
    frames per output frame, the arithmetic of ``edl.frame_map``, placed
    inside each frame by :func:`safe_offset`. A ramp is the pieces of
    ``edl.speed_pieces``, each starting at its snapped frame with its source
    time carried across the snap, so the pieces join without a jump. Handles
    for a dissolve or a spin extend the first piece back and the last piece
    forward at their own speeds.
    """
    total = head + frames + tail
    if total <= 0:
        return []
    in_frame = e.snap_source_frame(seg.in_, src_fps)
    raw: list[tuple[int, int, float, float]] = []
    if isinstance(seg.speed, (int, float)):
        if seg.duration is not None:
            rate: Fraction = (e.to_fraction(seg.out) - e.to_fraction(seg.in_)) / e.to_fraction(
                seg.duration
            )
        else:
            rate = e.to_fraction(seg.speed)
        per_frame = rate * src_fps / fps
        first = Fraction(in_frame) - head * per_frame
        offset = safe_offset(first, per_frame, total)
        raw.append((0, total, float((first + offset) / src_fps), float(rate)))
    else:
        pieces = e.speed_pieces(seg)
        bounds = [0]
        elapsed = 0.0
        for piece in pieces[:-1]:
            elapsed += piece.duration_s
            bounds.append(min(max(e.seconds_to_frame(elapsed, fps), bounds[-1]), frames))
        bounds.append(frames)
        exact = 0.0
        shift = in_frame / float(src_fps) - seg.in_
        for k, piece in enumerate(pieces):
            lo = 0 if k == 0 else bounds[k] + head
            hi = bounds[k + 1] + head + (tail if k == len(pieces) - 1 else 0)
            body_frame = lo - head
            media = piece.source_start_s + shift + (body_frame / float(fps) - exact) * piece.speed
            exact += piece.duration_s
            if hi <= lo:
                continue
            per = piece.speed * float(src_fps) / float(fps)
            first_frames = media * float(src_fps)
            offset_f = float(safe_offset(first_frames, per, hi - lo))
            raw.append((lo, hi - lo, (first_frames + offset_f) / float(src_fps), piece.speed))
    out: list[dict[str, Any]] = []
    for lo, count, start_s, step in raw:
        start_cf = start_s * float(fps)
        if start_cf < 0.0:
            skip = min(math.ceil(-start_cf / step), count)
            if skip > 0:
                out.append(_piece(lo, skip, 0.5 / float(src_fps) * float(fps), step))
            lo, count, start_cf = lo + skip, count - skip, start_cf + skip * step
            if count <= 0:
                continue
        out.append(_piece(lo, count, start_cf, step))
    return out


def _piece(lo: int, count: int, start_cf: float, rate: float) -> dict[str, Any]:
    return {
        "from": lo,
        "durationInFrames": count,
        "startFrom": _r(start_cf, 9),
        "endAt": _r(start_cf + count * rate, 9),
        "playbackRate": _r(rate, 12),
    }


def _is_keyed(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], (list, tuple))


def _clip_crops(
    edl: e.Edl,
    seg: e.ClipSegment,
    rendition: e.Rendition,
    info: MediaInfo,
    *,
    frames: int,
    head: int,
    tail: int,
    fps: Fraction,
) -> tuple[list[int] | None, list[list[int]] | None]:
    """A clip's crop on a rendition: one rectangle, or one per frame (head and tail included) when it moves."""
    v = info.video
    assert v is not None and v.fps is not None
    override = rendition.crops.get(seg.id)
    if not _is_keyed(override if override is not None else seg.crop):
        return _rect(e.effective_crop(edl, seg, rendition, 0.0, v.width, v.height)), None
    from cutscene.core.render.video import extended_frames

    src_fps = e.parse_fps(v.fps)
    indices = extended_frames(
        seg,
        body=frames,
        head=head,
        tail=tail,
        timeline_fps=fps,
        source_fps=src_fps,
        source_frames=v.frames,
    )
    span = seg.out - seg.in_
    crops: list[list[int]] = []
    for i in indices:
        position = min(max((i / float(src_fps) - seg.in_) / span, 0.0), 1.0) if span > 0 else 0.0
        crops.append(_rect(e.effective_crop(edl, seg, rendition, position, v.width, v.height)))
    return None, crops


def _still_crops(
    edl: e.Edl,
    seg: e.StillSegment,
    rendition: e.Rendition,
    width: int,
    height: int,
    *,
    frames: int,
    head: int,
    tail: int,
) -> tuple[list[int] | None, list[list[int]] | None]:
    override = rendition.crops.get(seg.id)
    if not _is_keyed(override if override is not None else seg.crop):
        return _rect(e.effective_crop(edl, seg, rendition, 0.0, width, height)), None
    positions = [0.0] * head
    positions += [(j / (frames - 1)) if frames > 1 else 0.0 for j in range(frames)]
    positions += [1.0] * tail
    return None, [_rect(e.effective_crop(edl, seg, rendition, p, width, height)) for p in positions]


# ---------------------------------------------------------------- transitions


@dataclass(frozen=True)
class _Transition:
    into: str
    kind: str
    start: int
    cut: int
    end: int
    index: int | None
    tr: Any


def _plan_transitions(edl: e.Edl, lay: e.Layout) -> list[_Transition]:
    """Every transition other than a cut, as the frames it covers, by the rule cutscene's renderer plans with."""
    out: list[_Transition] = []
    fps = lay.fps
    targets: list[tuple[str, int | None]] = [(s.id, s.index) for s in lay.spans]
    targets.append(("end", None))
    for target, index in targets:
        tr = edl.transition_into(target)
        if tr is None or tr.kind == "cut":
            continue
        duration = e.to_fraction(tr.duration)
        if index is None:
            n = min(max(e.seconds_to_frame(duration, fps), 1), lay.total_frames)
            out.append(
                _Transition(
                    "end",
                    tr.kind,
                    lay.total_frames - n,
                    lay.total_frames,
                    lay.total_frames,
                    None,
                    tr,
                )
            )
            continue
        cut = lay.cut_frames[index]
        if index == 0:
            n = min(max(e.seconds_to_frame(duration, fps), 1), lay.total_frames)
            out.append(_Transition(target, tr.kind, 0, 0, n, 0, tr))
            continue
        before, after = e.transition_frames(float(duration), fps)
        out.append(
            _Transition(
                target,
                tr.kind,
                max(cut - before, 0),
                cut,
                min(cut + after, lay.total_frames),
                index,
                tr,
            )
        )
    return out


def _handles(
    transitions: Sequence[_Transition], shown: Sequence[int]
) -> tuple[dict[int, int], dict[int, int]]:
    head: dict[int, int] = {}
    tail: dict[int, int] = {}
    for t in transitions:
        if t.kind not in ("dissolve", "spin") or t.index is None or t.index == 0:
            continue
        pos = shown.index(t.index) if t.index in shown else -1
        if pos <= 0:
            continue
        head[t.index] = t.cut - t.start
        tail[shown[pos - 1]] = t.end - t.cut
    return head, tail


def _blends_and_dips(
    edl: e.Edl,
    lay: e.Layout,
    transitions: Sequence[_Transition],
    shown: Sequence[int],
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from cutscene.core.render.video import cover_zoom, spin_params

    blends: list[dict[str, Any]] = []
    dips: list[dict[str, Any]] = []
    short = min(width, height)
    for t in transitions:
        if t.kind in ("dissolve", "spin"):
            if t.index is None or t.index not in shown or shown.index(t.index) == 0:
                continue
            prev = edl.video[shown[shown.index(t.index) - 1]].id
            before, after = t.cut - t.start, t.end - t.cut
            n = max(before + after, 1)
            frames: list[dict[str, Any]] = []
            for k in range(t.end - t.start):
                if t.kind == "dissolve":
                    identity = {"angle": 0.0, "blurPx": 0.0, "zoom": 1.0}
                    frames.append({"alpha": _r((k + 0.5) / n), "out": identity, "in": identity})
                    continue
                out_side, in_side, alpha = spin_params(k, before, after, float(t.tr.degrees))

                def side(values: Mapping[str, float] | None) -> dict[str, float] | None:
                    if values is None:
                        return None
                    zoom = cover_zoom(values["angle"], width, height)
                    radius = values["blur"] * short
                    return {
                        "angle": _r(values["angle"], 4),
                        "blurPx": _r(radius / zoom if radius >= 0.25 else 0.0, 4),
                        "zoom": _r(zoom, 6),
                    }

                frames.append({"alpha": _r(alpha), "out": side(out_side), "in": side(in_side)})
            blends.append(
                {
                    "kind": t.kind,
                    "from": prev,
                    "into": t.into,
                    "startFrame": t.start,
                    "cutFrame": t.cut,
                    "endFrame": t.end,
                    "frames": frames,
                }
            )
            continue
        color = (getattr(t.tr, "color", None) or edl.timeline.background).upper()
        if t.index is None:
            n = t.end - t.start
            amounts = [_r((k + 1) / (n + 1)) for k in range(n)]
            dips.append(
                {"startFrame": t.start, "endFrame": t.end, "color": color, "amounts": amounts}
            )
        elif t.index == 0:
            n = t.end - t.start
            amounts = [_r(1.0 - (k + 1) / (n + 1)) for k in range(n)]
            dips.append({"startFrame": 0, "endFrame": t.end, "color": color, "amounts": amounts})
        else:
            n_out = t.cut - t.start
            n_in = t.end - t.cut
            if n_out > 0:
                dips.append(
                    {
                        "startFrame": t.start,
                        "endFrame": t.cut,
                        "color": color,
                        "amounts": [_r((k + 1) / (n_out + 1)) for k in range(n_out)],
                    }
                )
            if n_in > 0:
                dips.append(
                    {
                        "startFrame": t.cut,
                        "endFrame": t.end,
                        "color": color,
                        "amounts": [_r(1.0 - (k + 1) / (n_in + 1)) for k in range(n_in)],
                    }
                )
    return blends, dips


# ---------------------------------------------------------------- text


def _font_family(path: Path) -> str:
    return "cutscene-" + _SAFE_NAME.sub("-", path.stem).strip("-").lower()


@dataclass
class _Fonts:
    public: _Public
    files: dict[str, dict[str, str]] = field(default_factory=dict)

    def family(self, path: Path | None) -> str | None:
        if path is None:
            return None
        published = self.public.link(path, "fonts")
        family = _font_family(path)
        self.files.setdefault(published, {"family": family, "src": published})
        return family


def _style_font(style: PackCaptions, pack: PackBundle | None) -> Path | None:
    if pack is None:
        return None
    named = pack.pack.brand.fonts.get(style.font)
    if named is not None:
        return pack.resolve(named)
    if style.font.lower().endswith((".ttf", ".otf", ".ttc", ".otc", ".woff", ".woff2")):
        return pack.resolve(style.font)
    return None


def _runs(lines: Sequence[str], phrases: Sequence[str]) -> list[list[dict[str, Any]]]:
    """Each line as runs of plain and emphasized text; a phrase matches without regard to case, at word edges first."""
    joined = " ".join(lines)
    low = joined.lower()
    marks = [False] * len(joined)
    for phrase in phrases:
        wanted = " ".join(phrase.split()).lower()
        if not wanted:
            continue
        spans: list[tuple[int, int]] = []
        start = 0
        while True:
            i = low.find(wanted, start)
            if i < 0:
                break
            end = i + len(wanted)
            if (i == 0 or not low[i - 1].isalnum()) and (end == len(low) or not low[end].isalnum()):
                spans.append((i, end))
            start = i + 1
        if not spans:
            i = low.find(wanted)
            spans = [(i, i + len(wanted))] if i >= 0 else []
        for a, b in spans:
            for k in range(a, b):
                marks[k] = True
    out: list[list[dict[str, Any]]] = []
    pos = 0
    for line in lines:
        runs: list[dict[str, Any]] = []
        for ch, mark in zip(line, marks[pos : pos + len(line)], strict=True):
            if runs and runs[-1]["em"] == mark:
                runs[-1]["text"] += ch
            else:
                runs.append({"text": ch, "em": mark})
        out.append(runs)
        pos += len(line) + 1
    return out


def _text_lines(text: str, style: PackCaptions) -> list[str]:
    from cutscene.core.text import apply_case, wrap_lines

    return wrap_lines(apply_case(text, style.case), style.max_chars_per_line, style.max_lines)


def _text_style(
    style: PackCaptions, pack: PackBundle | None, scale: float, fonts: _Fonts
) -> dict[str, Any]:
    from cutscene.core.text import resolve_color

    plate = None
    if style.plate is not None:
        plate = {
            "color": resolve_color(style.plate.color, pack),
            "opacity": _r(style.plate.opacity, 4),
            "padX": _r(style.plate.pad_x * scale, 3),
            "padY": _r(style.plate.pad_y * scale, 3),
            "radius": _r(style.plate.radius * scale, 3),
        }
    return {
        "font": fonts.family(_style_font(style, pack)),
        "fontPx": _r(style.size_px * scale, 3),
        "lineHeight": 1.2,
        "ink": resolve_color(style.ink, pack),
        "accent": resolve_color(style.emphasis.color, pack),
        "outlinePx": _r(style.outline_px * scale, 3),
        "outlineColor": resolve_color("ground", pack),
        "plate": plate,
        "shadow": plate is None,
    }


def _fill_template(text: str, values: Mapping[str, str], base_href: str) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return html.escape(values[key]) if key in values else match.group(0)

    filled = re.sub(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", replace, text)
    tag = f'<base href="{html.escape(base_href)}">'
    head = re.search(r"<head[^>]*>", filled, flags=re.IGNORECASE)
    if head:
        return filled[: head.end()] + tag + filled[head.end() :]
    return tag + filled


# ---------------------------------------------------------------- the build


@dataclass
class _Build:
    data: dict[str, Any]
    public: _Public
    look_lines: dict[str, str]
    """Look id -> how its look was drawn."""
    kinds: dict[str, str]
    """Transition target -> transition kind, for every transition other than a cut."""
    card_pages: dict[str, str]
    """Card segment id -> its filled template page under public/."""


def _beats(
    edl: e.Edl, lay: e.Layout, config: Config, pack: PackBundle | None
) -> list[float] | None:
    """The music's beats on the timeline, when the edit uses beat anchors; else ``None``."""
    if "anchor.beat" not in e.features_used(edl) or edl.audio.music is None:
        return None
    from cutscene.core.beats import beat_grid
    from cutscene.core.render.plan import timeline_beat_times
    from cutscene.schemas.pack import resolve_asset

    track = resolve_asset(edl.audio.music.file, config, pack)
    grid = beat_grid(track, config=config)
    cue_starts = [c.from_ for c in edl.captions.cues] if edl.captions else []
    return timeline_beat_times(edl, grid, lay, cue_starts=cue_starts)


def _frame_span(
    start_ref: Any,
    end_ref: Any,
    lay: e.Layout,
    beats: Sequence[float] | None,
    cues: Sequence[float],
) -> tuple[int, int, float]:
    start_s = e.resolve_time(start_ref, lay, beats=beats, cue_starts=cues)
    end_s = e.resolve_time(end_ref, lay, beats=beats, cue_starts=cues)
    start = min(max(e.seconds_to_frame(start_s, lay.fps), 0), lay.total_frames)
    end = min(max(e.seconds_to_frame(end_s, lay.fps), 0), lay.total_frames)
    return start, end, start_s


def _fade_frames(fade_in: float, fade_out: float, fps: Fraction, length: int) -> tuple[int, int]:
    fi = e.seconds_to_frame(fade_in, fps) if fade_in > 0 else 0
    fo = e.seconds_to_frame(fade_out, fps) if fade_out > 0 else 0
    if fi + fo > length and fi + fo > 0:
        fi_new = math.floor(length * fi / (fi + fo))
        fo = length - fi_new if fo else 0
        fi = fi_new
    return fi, fo


def _build(
    edl: e.Edl,
    media: Mapping[str, MediaInfo],
    config: Config,
    pack: PackBundle | None,
    *,
    measure: bool = True,
) -> _Build:
    """Everything the project needs: edit.json's content, the public folder and the fidelity lists.

    ``measure=False`` leaves out the looks' color measurement, which is the
    only part that runs ffmpeg; :func:`planned_files` uses it.
    """
    from cutscene.core.text import canvas_factor, resolve_color, resolve_style
    from cutscene.schemas.pack import resolve_asset

    lay = e.layout(edl)
    fps = lay.fps
    public = _Public()
    fonts = _Fonts(public)
    cues_start = [c.from_ for c in edl.captions.cues] if edl.captions else []
    beats = _beats(edl, lay, config, pack)

    for sid in edl.sources:
        if sid not in media:
            raise NotFound(
                f"source {sid} has no probe result",
                fix="probe every source of the edit before exporting it",
                details={"path": pointer("sources", sid, "path")},
            )

    source_src: dict[str, str] = {}
    for sid, source in edl.sources.items():
        real = resolve_asset(source.path, config, pack)
        source_src[sid] = public.link(real, "media")

    # Looks, measured once each.
    looks: list[dict[str, Any]] = []
    look_lines: dict[str, str] = {}
    for lid, look in edl.looks.items():
        data, line = _look_data(lid, look, config, pack, measure=measure)
        looks.append(data)
        look_lines[lid] = line

    transitions = _plan_transitions(edl, lay)
    shown = [s.index for s in lay.spans if s.frames > 0]
    head, tail = _handles(transitions, shown)

    factor = canvas_factor(edl.timeline.width, pack)
    base_style = resolve_style(None, pack)
    card_font: str | None = None
    if any(isinstance(s, e.CardSegment) and s.template is None for s in edl.video):
        if pack is not None and pack.pack.brand.fonts.get("card"):
            card_font = fonts.family(pack.resolve(pack.pack.brand.fonts["card"]))
        else:
            card_font = fonts.family(_style_font(base_style, pack))

    card_pages: dict[str, str] = {}
    for seg in edl.video:
        if isinstance(seg, e.CardSegment) and seg.template is not None:
            template = resolve_asset(seg.template, config, pack)
            folder = public.link_dir(template.parent, "templates")
            ink, ground = _card_colors(seg, edl, pack)
            values = {
                "text": seg.text or "",
                "sub": seg.sub or "",
                "ink": ink,
                "ground": ground,
                "accent": resolve_color("accent", pack),
                "width": str(edl.timeline.width),
                "height": str(edl.timeline.height),
            }
            page = f"cards/{seg.id}.html"
            public.pages[page] = _fill_template(
                template.read_text(encoding="utf-8"), values, f"../{folder}/"
            )
            card_pages[seg.id] = page

    compositions: list[dict[str, Any]] = []
    for rendition in edl.output_renditions():
        gmap = e.graphics_map(edl.timeline, rendition)
        width, height = rendition.width, rendition.height
        segments: list[dict[str, Any]] = []
        for span in lay.spans:
            if span.frames <= 0:
                continue
            seg = edl.video[span.index]
            h, t = head.get(span.index, 0), tail.get(span.index, 0)
            item: dict[str, Any] = {
                "id": seg.id,
                "kind": seg.kind,
                "from": span.start_frame,
                "durationInFrames": span.frames,
                "head": h,
                "tail": t,
                "look": getattr(seg, "look", None),
            }
            if isinstance(seg, e.ClipSegment):
                info = media[seg.source]
                v = info.video
                if v is None or v.fps is None:
                    raise NotFound(
                        f"segment {seg.id}: source {seg.source} has no video stream",
                        fix=f"point {seg.id} at a video source",
                    )
                src_fps = e.parse_fps(v.fps)
                crop, crops = _clip_crops(
                    edl, seg, rendition, info, frames=span.frames, head=h, tail=t, fps=fps
                )
                bus = e.clip_audio_bus(seg)
                item.update(
                    {
                        "src": source_src[seg.source],
                        "sourceWidth": v.width,
                        "sourceHeight": v.height,
                        "crop": crop,
                        "crops": crops,
                        "pieces": _pieces(
                            seg, frames=span.frames, head=h, tail=t, fps=fps, src_fps=src_fps
                        ),
                        "volume": _gain(seg.gain_db),
                        "muted": bus == "none" or info.audio is None,
                    }
                )
            elif isinstance(seg, e.StillSegment):
                info = media[seg.source]
                sw, sh = _display_size(info)
                crop, crops = _still_crops(
                    edl, seg, rendition, sw, sh, frames=span.frames, head=h, tail=t
                )
                item.update(
                    {
                        "src": source_src[seg.source],
                        "sourceWidth": sw,
                        "sourceHeight": sh,
                        "crop": crop,
                        "crops": crops,
                    }
                )
            else:
                assert isinstance(seg, e.CardSegment)
                ink, ground = _card_colors(seg, edl, pack)
                size = base_style.size_px * factor
                item.update(
                    {
                        "ground": ground,
                        "ink": ink,
                        "text": seg.text or "",
                        "sub": seg.sub or "",
                        "textPx": _r(size * 1.5, 3),
                        "subPx": _r(size * 0.85, 3),
                        "gapPx": float(round(size * 1.5 * 0.5)),
                        "font": card_font,
                        "html": card_pages.get(seg.id),
                    }
                )
            segments.append(item)
        blends, dips = _blends_and_dips(edl, lay, transitions, shown, width, height)
        overlays = _overlays(
            edl,
            rendition,
            gmap,
            lay,
            beats,
            cues_start,
            media,
            source_src,
            public,
            fonts,
            config,
            pack,
            factor,
        )
        captions = _captions(edl, rendition, gmap, lay, fonts, pack, factor)
        compositions.append(
            {
                "id": _composition_id(rendition.id),
                "rendition": rendition.id,
                "width": width,
                "height": height,
                "canvas": {
                    "width": edl.timeline.width,
                    "height": edl.timeline.height,
                    "scale": _r(gmap.scale, 9),
                    "dx": _r(gmap.dx, 6),
                    "dy": _r(gmap.dy, 6),
                },
                "segments": segments,
                "blends": blends,
                "dips": dips,
                "overlays": overlays,
                "captions": captions,
            }
        )

    audio = _audio(edl, lay, beats, cues_start, public, config, pack)

    data = {
        "format": EDIT_FORMAT,
        "generator": f"cutscene {__version__}",
        "remotion": REMOTION_VERSION,
        "title": edl.title or "edit",
        "fps": float(fps),
        "fpsRational": e.format_fps(fps),
        "durationInFrames": lay.total_frames,
        "width": edl.timeline.width,
        "height": edl.timeline.height,
        "background": edl.timeline.background.upper(),
        "looks": looks,
        "fonts": sorted(fonts.files.values(), key=lambda f: f["src"]),
        "audio": audio,
        "compositions": compositions,
    }
    return _Build(
        data=data,
        public=public,
        look_lines=look_lines,
        kinds={t.into: t.kind for t in transitions},
        card_pages=card_pages,
    )


def _display_size(info: MediaInfo) -> tuple[int, int]:
    if info.video is None:
        raise NotFound(f"{info.path} has no picture", fix="point the still at an image file")
    return info.video.width, info.video.height


def _card_colors(seg: e.CardSegment, edl: e.Edl, pack: PackBundle | None) -> tuple[str, str]:
    from cutscene.core.text import resolve_color

    ink = seg.ink or (
        resolve_color("ink", pack) if pack and "ink" in pack.pack.brand.colors else "#FFFFFF"
    )
    ground = seg.ground or (
        resolve_color("ground", pack)
        if pack and "ground" in pack.pack.brand.colors
        else edl.timeline.background
    )
    return ink.upper(), ground.upper()


def _overlays(
    edl: e.Edl,
    rendition: e.Rendition,
    gmap: e.GraphicsMap,
    lay: e.Layout,
    beats: Sequence[float] | None,
    cues: Sequence[float],
    media: Mapping[str, MediaInfo],
    source_src: Mapping[str, str],
    public: _Public,
    fonts: _Fonts,
    config: Config,
    pack: PackBundle | None,
    factor: float,
) -> list[dict[str, Any]]:
    """Every overlay on one rendition, in the edit's order, with cutscene's boxes and fade frames."""
    from PIL import Image, ImageOps

    from cutscene.core.text import resolve_style
    from cutscene.schemas.pack import resolve_asset

    out: list[dict[str, Any]] = []
    for ov in edl.overlays:
        start, end, _ = _frame_span(ov.from_, ov.to, lay, beats, cues)
        if end <= start:
            continue
        fade_in, fade_out = _fade_frames(ov.fade_in, ov.fade_out, lay.fps, end - start)
        placed: dict[str, Any] = {
            "from": start,
            "durationInFrames": end - start,
            "opacity": _r(ov.opacity, 4),
            "fadeIn": fade_in,
            "fadeOut": fade_out,
        }
        if isinstance(ov, e.ImageOverlay):
            path = resolve_asset(ov.image, config, pack)
            with Image.open(path) as opened:
                iw, ih = ImageOps.exif_transpose(opened).size
            if ov.w is not None and ov.h is not None:
                w_m, h_m = ov.w, ov.h
            elif ov.w is not None:
                w_m, h_m = ov.w, ov.w * ih / iw
            elif ov.h is not None:
                w_m, h_m = ov.h * iw / ih, ov.h
            else:
                w_m, h_m = float(iw), float(ih)
            rect = gmap.rect(ov.x, ov.y, w_m, h_m)
            x, y = _pixel(rect.x), _pixel(rect.y)
            placed.update(
                {
                    "kind": "image",
                    "src": public.link(path, "images"),
                    "x": x,
                    "y": y,
                    "w": max(_pixel(rect.x + rect.w) - x, 1),
                    "h": max(_pixel(rect.y + rect.h) - y, 1),
                }
            )
        elif isinstance(ov, e.ClipOverlay):
            info = media[ov.source]
            v = info.video
            if v is None or v.fps is None:
                raise NotFound(
                    f"cutaway source {ov.source} has no video stream",
                    fix="point the clip overlay at a video source",
                )
            sw, sh = v.width, v.height
            content = (
                e.Rect(*(float(c) for c in ov.crop))
                if ov.crop is not None
                else e.Rect(0.0, 0.0, float(sw), float(sh))
            )
            w_m = ov.w if ov.w is not None else float(edl.timeline.width)
            h_m = ov.h if ov.h is not None else w_m / (content.w / content.h)
            rect = gmap.rect(ov.x, ov.y, w_m, h_m)
            w = max(e.even_round(rect.w), 2)
            h = max(e.even_round(rect.h), 2)
            aspect = w / h
            source_rect = content if ov.crop is not None else e.default_crop(sw, sh, aspect)
            if abs(source_rect.w / source_rect.h - aspect) > 0.5 / min(w, h):
                source_rect = e.reframe_crop(source_rect, sw, sh, aspect)
            src_fps = e.parse_fps(v.fps)
            in_frame = e.snap_source_frame(ov.in_, src_fps)
            per_frame = e.to_fraction(ov.speed) * src_fps / lay.fps
            offset = safe_offset(Fraction(in_frame), per_frame, end - start)
            start_cf = float((in_frame + offset) / src_fps * lay.fps)
            placed.update(
                {
                    "kind": "clip",
                    "src": source_src[ov.source],
                    "sourceWidth": sw,
                    "sourceHeight": sh,
                    "crop": _rect(e.snap_crop(source_rect, sw, sh)),
                    "crops": None,
                    "x": _pixel(rect.x),
                    "y": _pixel(rect.y),
                    "w": w,
                    "h": h,
                    "startFrom": _r(start_cf, 9),
                    "playbackRate": _r(ov.speed, 12),
                    "volume": _gain(ov.gain_db),
                    "muted": ov.audio == "none" or info.audio is None,
                    "look": ov.look,
                }
            )
        else:
            assert isinstance(ov, e.TextOverlay)
            style = resolve_style(ov.style, pack)
            scale = factor * gmap.scale
            w_m = ov.w if ov.w is not None else float(edl.timeline.width) - ov.x
            rect = gmap.rect(ov.x, ov.y, w_m, ov.h if ov.h is not None else 1.0)
            x, y = _pixel(rect.x), _pixel(rect.y)
            placed.update(
                {
                    "kind": "text",
                    "x": x,
                    "y": y,
                    "w": max(_pixel(rect.x + rect.w) - x, 1),
                    "h": max(_pixel(rect.y + rect.h) - y, 1) if ov.h is not None else 0,
                    "lines": _runs(_text_lines(ov.text, style), []),
                    "align": ov.align,
                    "middle": ov.h is not None,
                    "style": _text_style(style, pack, scale, fonts),
                }
            )
        out.append(placed)
    return out


def _captions(
    edl: e.Edl,
    rendition: e.Rendition,
    gmap: e.GraphicsMap,
    lay: e.Layout,
    fonts: _Fonts,
    pack: PackBundle | None,
    factor: float,
) -> dict[str, Any] | None:
    """The caption cues on one rendition, placed by the rule cutscene's caption renderer uses.

    With ``burn_in`` false the cues are still written, with ``burnIn`` false,
    and the template does not draw them, as cutscene's renderer does not.
    """
    from cutscene.core.text import DEFAULT_CANVAS_WIDTH, resolve_style

    captions = edl.captions
    if captions is None or not captions.cues:
        return None
    style = resolve_style(captions.style, pack)
    canvas_w = float(pack.pack.canvas.width) if pack is not None else float(DEFAULT_CANVAS_WIDTH)
    safe = pack.pack.brand.safe_area if pack is not None else None
    left_c = safe.left if safe is not None else 0.0
    right_c = safe.right if safe is not None and safe.right is not None else canvas_w
    window = gmap.window
    room_left = max(left_c * factor, window.x)
    room_right = min(right_c * factor, window.x + window.w)
    if room_right <= room_left:
        room_left, room_right = window.x, window.x + window.w
    center_x, _ = gmap.point((room_left + room_right) / 2.0, 0.0)
    _, center_y = gmap.point(0.0, style.center_y * factor)
    box_width = max(1, round((room_right - room_left) * gmap.scale))
    scale = factor * gmap.scale
    cues: list[dict[str, Any]] = []
    for cue in captions.cues:
        start = min(max(e.seconds_to_frame(cue.from_, lay.fps), 0), lay.total_frames)
        end = min(max(e.seconds_to_frame(cue.to, lay.fps), 0), lay.total_frames)
        if end <= start:
            continue
        cues.append(
            {
                "from": start,
                "durationInFrames": end - start,
                "lines": _runs(_text_lines(cue.text, style), cue.emphasis),
            }
        )
    return {
        "burnIn": captions.burn_in,
        "centerX": _r(center_x, 3),
        "centerY": _r(center_y, 3),
        "boxWidth": box_width,
        "style": _text_style(style, pack, scale, fonts),
        "cues": cues,
    }


def _audio(
    edl: e.Edl,
    lay: e.Layout,
    beats: Sequence[float] | None,
    cues: Sequence[float],
    public: _Public,
    config: Config,
    pack: PackBundle | None,
) -> list[dict[str, Any]]:
    """Music, a voice file, ambience beds and sound effects as Audio tracks, in frames of the composition."""
    from cutscene.schemas.pack import resolve_asset

    fps = lay.fps
    total = lay.total_frames
    tracks: list[dict[str, Any]] = []

    def add(
        ref: str,
        start_s: float,
        end_frame: int,
        in_s: float,
        gain_db: float,
        fade_in_s: float,
        fade_out_s: float,
        loop: bool,
    ) -> None:
        path = resolve_asset(ref, config, pack)
        start = e.seconds_to_frame(start_s, fps)
        skip = 0.0
        if start < 0:
            skip = -start / float(fps)
            start = 0
        start = min(start, total)
        end = min(max(end_frame, start), total)
        if end <= start:
            return
        tracks.append(
            {
                "src": public.link(path, "audio"),
                "from": start,
                "durationInFrames": end - start,
                "startFrom": _r((in_s + skip) * float(fps)),
                "volume": _gain(gain_db),
                "fadeIn": e.seconds_to_frame(fade_in_s, fps) if fade_in_s > 0 else 0,
                "fadeOut": e.seconds_to_frame(fade_out_s, fps) if fade_out_s > 0 else 0,
                "loop": loop,
            }
        )

    audio = edl.audio
    if audio.voice.file:
        start_s = e.resolve_time(audio.voice.start, lay, beats=beats, cue_starts=cues)
        add(audio.voice.file, start_s, total, audio.voice.in_, audio.voice.gain_db, 0.0, 0.0, False)
    for bed in audio.ambience:
        start_s = e.resolve_time(bed.start, lay, beats=beats, cue_starts=cues)
        end_s = e.resolve_time(bed.end, lay, beats=beats, cue_starts=cues)
        add(
            bed.file,
            start_s,
            e.seconds_to_frame(end_s, fps),
            bed.in_,
            bed.gain_db,
            bed.fade_in,
            bed.fade_out,
            bed.loop,
        )
    if audio.music is not None:
        music = audio.music
        start_s = e.resolve_time(music.start, lay, cue_starts=cues)
        end_s = e.resolve_time(music.end, lay, beats=beats, cue_starts=cues)
        add(
            music.file,
            start_s,
            e.seconds_to_frame(end_s, fps),
            music.in_,
            music.gain_db,
            music.fade_in,
            music.fade_out,
            music.loop,
        )
    for sfx in audio.sfx:
        at = e.resolve_time(sfx.at, lay, beats=beats, cue_starts=cues)
        hit, gain = sfx.hit_s, sfx.gain_db
        if (hit is None or gain is None) and pack is not None and sfx.file.startswith("pack:"):
            entry = pack.asset(sfx.file[len("pack:") :])
            if entry is not None:
                hit = entry.hit_s if hit is None else hit
                gain = entry.start_gain_db if gain is None else gain
        add(
            sfx.file,
            at - (hit or 0.0),
            total,
            0.0,
            _DEFAULT_SFX_GAIN_DB if gain is None else gain,
            0.0,
            0.0,
            False,
        )
    return tracks


def _fidelity(edl: e.Edl, build: _Build) -> Fidelity:
    """Every part of the edit filed once under kept, approximated or dropped, with C1's part names."""
    from cutscene.connectors._plan import FidelityBuilder, overlay_label

    fb = FidelityBuilder(edl)
    for seg in edl.video:
        if isinstance(seg, e.ClipSegment):
            fb.put("segment", [seg.id], "kept", "Sequence of OffthreadVideo at the layout's frames")
        elif isinstance(seg, e.StillSegment):
            fb.put("segment", [seg.id], "kept", "Sequence of Img at the layout's frames")
        elif seg.id in build.card_pages:
            fb.put("segment", [seg.id], "kept", "the pack's template, filled, in an IFrame")
        else:
            fb.put(
                "segment",
                [seg.id],
                "approximated",
                BROWSER_TEXT,
            )
    changed = set(fb.pending("speed"))
    for seg in edl.video:
        if not isinstance(seg, e.ClipSegment) or seg.id not in changed:
            continue
        if isinstance(seg.speed, (int, float)):
            fb.put(
                "speed",
                [seg.id],
                "kept",
                "playbackRate on the frame map's source frames",
            )
        else:
            fb.put(
                "speed",
                [seg.id],
                "approximated",
                "constant-speed pieces (edl.speed_pieces)",
            )
    fb.put(
        "crop",
        fb.pending("crop"),
        "kept",
        "CSS from edl.effective_crop per rendition and frame",
    )
    fb.put("zoom", fb.pending("zoom"), "kept", "inside edl.effective_crop")
    fits = [lk for lk in build.data["looks"] if "fitRms" in lk]
    color = ""
    if fits:
        worst = max(float(lk["fitRms"]) for lk in fits)
        color = f"SVG color fit to ffmpeg, RMS up to {worst:g} of 255"
    has_color = {lk["id"] for lk in fits}
    for look_id in edl.looks:
        how = "; ".join(
            part
            for part in (color if look_id in has_color else "", build.look_lines[look_id])
            if part
        )
        fb.put("look", [look_id], "approximated", how or "drawn without a filter")
    how_transition = {
        "dissolve": ("kept", "opacity at the renderer's weights"),
        "dip": ("kept", "color layer at the renderer's amounts"),
        "spin": (
            "approximated",
            "CSS rotate, scale and blur",
        ),
    }
    for into in fb.pending("transition"):
        disposition, how = how_transition[build.kinds[into]]
        fb.put("transition", [into], disposition, how)  # type: ignore[arg-type]
    for i, ov in enumerate(edl.overlays):
        label = overlay_label(i, ov)
        if isinstance(ov, e.ImageOverlay):
            fb.put("overlay", [label], "kept", "Img in the renderer's box and fades")
        elif isinstance(ov, e.ClipOverlay):
            fb.put(
                "overlay",
                [label],
                "kept",
                "OffthreadVideo in the renderer's box, crop and fades",
            )
        else:
            fb.put(
                "overlay",
                [label],
                "approximated",
                BROWSER_TEXT,
            )
    if edl.captions is not None and edl.captions.cues:
        if edl.captions.burn_in:
            fb.put("caption", ["cues"], "kept", "cue frames and cutscene's line breaks")
            if "emphasis" in fb.pending("caption"):
                fb.put("caption", ["emphasis"], "kept", "accent color on the words")
            fb.put(
                "caption",
                ["style"],
                "approximated",
                BROWSER_TEXT,
            )
        else:
            fb.put(
                "caption",
                fb.pending("caption"),
                "kept",
                "in edit.json, not drawn (burn_in false)",
            )
    audio = edl.audio
    for bus in fb.pending("audio"):
        if bus == "voice":
            fb.put(
                "audio",
                ["voice"],
                "approximated",
                "at its gain, without the voice chain",
            )
        elif bus == "ambience":
            fb.put("audio", ["ambience"], "kept", "Audio with gain, fades and looping")
        elif bus == "music":
            fb.put("audio", ["music"], "kept", "Audio with in point, gain, fades and looping")
        elif bus == "sfx":
            fb.put("audio", ["sfx"], "kept", "Audio at each hit point")
        elif bus == "mix":
            duck = "ducking, " if audio.music is not None and audio.music.duck else ""
            fb.put(
                "audio",
                ["mix"],
                "dropped",
                f"{duck}mix automation and the {audio.master.lufs:g} LUFS target not applied",
            )
    for rendition in fb.pending("rendition"):
        fb.put(
            "rendition",
            [rendition],
            "kept",
            "one Composition each",
        )
    return fb.build()


# ---------------------------------------------------------------- public functions


def edit_data(edl: e.Edl, media: Mapping[str, MediaInfo], *, config: Config) -> dict[str, Any]:
    """What ``src/edit.json`` holds for an edit: one composition per rendition, in frames and pixels.

    ``media`` maps each source id to its probe result. The edit's pack, when
    it names one, is loaded through M10's ``pack_for``. Raises ``NotFound``
    when a source has no probe result, and whatever resolving a file raises.
    """
    from cutscene.packs.load import pack_for

    return _build(edl, media, config, pack_for(edl, config)).data


def planned_files(request: ExportRequest) -> list[Path]:
    """Every file :func:`export` would write, before it writes: the template, edit.json and the card pages.

    The folder links in ``public/`` are left out. The export never writes
    through them: it removes a link an earlier export made and makes it
    again. Listing them, or a file reached through them, would make the
    dispatcher's write-root check follow an existing link into the footage
    root and refuse every export into the same folder, ``overwrite`` or not.
    """
    project = project_dir(request)
    out = [project / rel for rel in TEMPLATE_FILES]
    out.append(project / "src" / "edit.json")
    build = _build(request.edl, request.media, request.config, request.pack, measure=False)
    out += [project / "public" / name for name in sorted(build.public.pages)]
    return out


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _place_link(link: Path, target: Path) -> None:
    """Point ``link`` at ``target``, replacing a link an earlier export made. A real file or folder there is refused."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise Refused(
            f"{link} is a real file or folder where the export puts a link to {target.name}",
            code="exists",
            fix=f"move {link} out of the project's public folder, or export to another out_dir",
        )
    os.symlink(target, link, target_is_directory=target.is_dir())


def _clear_stale_links(public_dir: Path, keep: Iterable[str]) -> None:
    """Remove symbolic links an earlier export left in public/ that this one does not make. Real files stay."""
    if not public_dir.is_dir():
        return
    wanted = {os.path.normpath(public_dir / name) for name in keep}
    for root, dirnames, filenames in os.walk(public_dir):
        for name in [*dirnames, *filenames]:
            path = os.path.join(root, name)
            if os.path.islink(path) and os.path.normpath(path) not in wanted:
                os.unlink(path)


def export(request: ExportRequest) -> ExportResult:
    """Write the Remotion project for ``request.edl`` and read ``src/edit.json`` back.

    The project goes to ``<out_dir>/<name>_remotion/``. An existing
    ``node_modules`` there is left alone, so a project that was installed
    can be exported into again with ``overwrite``. ``options["verify"]``
    true runs :func:`verify_project` when ``node_modules`` exists.
    """
    config = request.config
    build = _build(request.edl, request.media, config, request.pack)
    project = project_dir(request)
    project.mkdir(parents=True, exist_ok=True)
    files: list[ExportedFile] = []

    def record(path: Path, role: str, digest: str | None = None) -> None:
        files.append(
            ExportedFile(
                path=config.display_path(path),
                sha256=digest or _sha256(path),
                size_bytes=path.stat().st_size,
                role=role,
            )
        )

    for rel in TEMPLATE_FILES:
        target = project / rel
        _write_bytes(target, _template_bytes(rel))
        record(target, _ROLE_BY_TEMPLATE[rel])
    edit_json = project / "src" / "edit.json"
    _write_bytes(
        edit_json, (json.dumps(build.data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    )
    record(edit_json, "timeline")

    public_dir = project / "public"
    # public/ planted as a link to a folder outside the output root is refused before anything in it is touched.
    config.resolve_write(public_dir)
    _clear_stale_links(public_dir, build.public.dirs)
    for name, text in sorted(build.public.pages.items()):
        target = public_dir / name
        if target.is_symlink():
            target.unlink()
        _write_bytes(target, text.encode("utf-8"))
        record(target, "project")
    for name, real in sorted(build.public.dirs.items()):
        link = public_dir / name
        # A folder planted in place of public/ or public/<kind>/ must not carry the links outside the output root.
        config.resolve_write(link.parent)
        _place_link(link, real)

    round_trip = _readback(edit_json, request.edl, build.data, build.public)
    app_versions = {"remotion": REMOTION_VERSION}
    notes = [
        f"Pins Remotion {REMOTION_VERSION}, whose license is " + LICENSE_NOTE,
    ]
    if request.options.get("verify"):
        if (project / "node_modules").is_dir():
            checked = verify_project(project)
            app_versions["node"] = _node_version()
            round_trip = RoundTrip(
                ok=None
                if round_trip.ok is None or checked.ok is None
                else bool(round_trip.ok and checked.ok),
                detail=f"{round_trip.detail} {checked.detail}",
                checked=[*round_trip.checked, *checked.checked],
            )
        else:
            notes.append(
                "verify skipped: the project has no node_modules; run npm ci in it, then export again."
            )
    return ExportResult(
        target="remotion",
        files=files,
        fidelity=_fidelity(request.edl, build),
        round_trip=round_trip,
        app_versions=app_versions,
        notes=notes,
    )


def _readback(
    edit_json: Path, edl: e.Edl, written: Mapping[str, Any], public: _Public
) -> RoundTrip:
    """Parse edit.json from disk, compare it with the edit's own layout, and follow every link in public/.

    The links point at the user's own files, so they are checked by where
    they lead (each link resolves to its folder and each named file is
    there), not hashed: hashing camera originals on every export would read
    gigabytes.
    """
    checked = [
        "durationInFrames",
        "fps",
        "compositions",
        "sequence frames",
        "clip in points",
        "crops",
        "caption cues",
        "public links",
    ]
    try:
        data = json.loads(edit_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return RoundTrip(ok=False, detail=f"edit.json did not parse back: {exc}.", checked=checked)
    problems: list[str] = []
    lay = e.layout(edl)
    if data != json.loads(json.dumps(written)):
        problems.append("edit.json on disk differs from what was written")
    if data.get("durationInFrames") != lay.total_frames:
        problems.append(
            f"durationInFrames {data.get('durationInFrames')} is not {lay.total_frames}"
        )
    if data.get("fpsRational") != e.format_fps(lay.fps):
        problems.append(f"fps {data.get('fpsRational')} is not {e.format_fps(lay.fps)}")
    renditions = [r.id for r in edl.output_renditions()]
    comps = data.get("compositions", [])
    if [c.get("rendition") for c in comps] != renditions:
        problems.append("the compositions do not match the renditions")
    shown = [s for s in lay.spans if s.frames > 0]
    for comp in comps:
        segs = comp.get("segments", [])
        if [s.get("id") for s in segs] != [s.id for s in shown]:
            problems.append(
                f"composition {comp.get('id')}: the sequences are not the segments in order"
            )
            continue
        for item, span in zip(segs, shown, strict=True):
            if item.get("from") != span.start_frame or item.get("durationInFrames") != span.frames:
                problems.append(
                    f"{span.id}: frames {item.get('from')}+{item.get('durationInFrames')} are not {span.start_frame}+{span.frames}"
                )
            if item.get("kind") == "clip":
                covered = sum(p["durationInFrames"] for p in item.get("pieces", []))
                expected = item["head"] + span.frames + item["tail"]
                if covered != expected:
                    problems.append(f"{span.id}: the pieces cover {covered} frames, not {expected}")
        captions = comp.get("captions")
        if edl.captions and edl.captions.cues:
            drawn = sum(
                1
                for c in edl.captions.cues
                if min(e.seconds_to_frame(c.to, lay.fps), lay.total_frames)
                > min(max(e.seconds_to_frame(c.from_, lay.fps), 0), lay.total_frames)
            )
            if (
                captions is None
                or len(captions.get("cues", [])) != drawn
                or captions.get("burnIn") is not edl.captions.burn_in
            ):
                problems.append(f"composition {comp.get('id')}: caption cues do not match")
    public_dir = edit_json.parent.parent / "public"
    for name, real in sorted(public.dirs.items()):
        link = public_dir / name
        if not link.is_symlink() or link.resolve() != real.resolve():
            problems.append(f"public/{name} does not link to {real.name}")
    for name in sorted(public.files):
        if not (public_dir / name).is_file():
            problems.append(f"public/{name} is not reachable")
    if problems:
        return RoundTrip(
            ok=False,
            detail="edit.json read back with problems: " + "; ".join(problems[:5]) + ".",
            checked=checked,
        )
    n_seq = len(shown)
    return RoundTrip(
        ok=True,
        detail=(
            f"edit.json read back: {n_seq} sequences on {lay.total_frames} frames, "
            f"{len(public.files)} links"
        ),
        checked=checked,
    )


# ---------------------------------------------------------------- verify with Remotion


def _node_version() -> str:
    node = shutil.which("node")
    if node is None:
        return ""
    try:
        done = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def _browser_args(project: Path) -> list[str]:
    """The browser flag for Remotion: its own downloaded headless shell when present, else a Chrome on this machine."""
    cache = project / "node_modules" / ".remotion"
    if cache.is_dir() and any(cache.rglob("chrome-headless-shell*")):
        return []
    from cutscene.doctor import find_chrome

    chrome = find_chrome(None)
    if chrome is None:
        raise Unavailable(
            "Remotion needs a Chrome to list compositions, and none is installed or downloaded for this project",
            feature="chrome",
            fix=f"run npx remotion browser ensure in {project} (it downloads Chrome Headless Shell), or install Google Chrome",
        )
    return [f"--browser-executable={chrome}"]


_COMPOSITION_LINE = re.compile(
    r"^\s*(?P<id>[A-Za-z0-9\-一-鿿]+)\s+(?P<fps>[0-9.]+)\s+(?P<w>[0-9]+)x(?P<h>[0-9]+)\s+(?P<frames>[0-9]+)\b"
)


def parse_compositions(text: str) -> dict[str, dict[str, float]]:
    """Composition rows from the output of ``npx remotion compositions``: id, fps, width, height and durationInFrames."""
    found: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        m = _COMPOSITION_LINE.match(line)
        if m is None:
            continue
        found[m.group("id")] = {
            "fps": float(m.group("fps")),
            "width": float(m.group("w")),
            "height": float(m.group("h")),
            "durationInFrames": float(m.group("frames")),
        }
    return found


def verify_project(project: Path, *, timeout_s: float = VERIFY_TIMEOUT_S) -> RoundTrip:
    """Run ``npx remotion compositions`` in a project and compare every composition with ``src/edit.json``.

    Needs node and the project's ``node_modules``; raises ``Unavailable``
    (feature ``node``) without them, and (feature ``chrome``) when no browser
    is available without a download. Runs with an argument list, no shell,
    and never installs anything (``npx --no``). A run past ``timeout_s``
    raises ``ToolError`` with code ``remotion_timeout``.
    """
    project = Path(project)
    edit_json = project / "src" / "edit.json"
    if not edit_json.is_file():
        raise NotFound(
            f"{edit_json} does not exist",
            fix="export the edit with target remotion first",
        )
    npx = shutil.which("npx")
    if shutil.which("node") is None or npx is None:
        raise Unavailable(
            "node and npx are not on PATH, so Remotion cannot run here",
            feature="node",
            fix="install Node.js 20 or later (nodejs.org), then run npm ci in the project",
        )
    if not (project / "node_modules" / "remotion").is_dir():
        raise Unavailable(
            f"{project.name} has no node_modules with Remotion in it",
            feature="node",
            fix=f"run npm ci in {project}",
        )
    data = json.loads(edit_json.read_text(encoding="utf-8"))
    expected = {
        c["id"]: {
            "fps": float(data["fps"]),
            "width": float(c["width"]),
            "height": float(c["height"]),
            "durationInFrames": float(data["durationInFrames"]),
        }
        for c in data.get("compositions", [])
    }
    args = [
        npx,
        "--no",
        "remotion",
        "compositions",
        "src/index.ts",
        "--log=info",
        *_browser_args(project),
    ]
    env = dict(os.environ)
    env.setdefault("REMOTION_DISABLE_TELEMETRY", "1")
    started = time.monotonic()
    try:
        done = subprocess.run(
            args,
            cwd=project,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(
            f"npx remotion compositions ran past {timeout_s:g} s",
            code="remotion_timeout",
            fix="run it by hand in the project to see where it stops, or raise the time limit",
        ) from None
    elapsed = time.monotonic() - started
    checked = [
        "remotion composition ids",
        "remotion durationInFrames",
        "remotion fps",
        "remotion size",
    ]
    found = parse_compositions(done.stdout)
    if done.returncode != 0 or not found:
        tail = [ln for ln in (done.stderr or done.stdout).splitlines() if ln.strip()][-4:]
        return RoundTrip(
            ok=False,
            detail=f"npx remotion compositions exited {done.returncode} and listed {len(found)} composition(s): "
            + " | ".join(tail)[:400],
            checked=checked,
        )
    problems: list[str] = []
    for cid, want in expected.items():
        got = found.get(cid)
        if got is None:
            problems.append(f"{cid} is missing")
            continue
        if got["durationInFrames"] != want["durationInFrames"]:
            problems.append(
                f"{cid} has durationInFrames {got['durationInFrames']:g}, not {want['durationInFrames']:g}"
            )
        if (got["width"], got["height"]) != (want["width"], want["height"]):
            problems.append(
                f"{cid} is {got['width']:g}x{got['height']:g}, not {want['width']:g}x{want['height']:g}"
            )
        if abs(got["fps"] - want["fps"]) > 0.01:
            problems.append(f"{cid} runs at {got['fps']:g} fps, not {want['fps']:g}")
    if problems:
        return RoundTrip(
            ok=False, detail="Remotion lists: " + "; ".join(problems) + ".", checked=checked
        )
    frames = int(data["durationInFrames"])
    return RoundTrip(
        ok=True,
        detail=f"npx remotion compositions ({REMOTION_VERSION}) lists {len(expected)} of {len(expected)} composition(s) at {frames} frames, in {elapsed:.1f} s.",
        checked=checked,
    )

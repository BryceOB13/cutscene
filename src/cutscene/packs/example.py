"""The generator of the example pack's drawn and generated files.

``packs/example-studio/`` is a synthetic studio. Its hand-written files
(``pack.toml``, ``rules.md``, the HTML templates, the caption style and the
notes) are committed as text. Everything else is made here from code and
fixed seeds, so the pack can be rebuilt and checked byte for byte:

- ``logos/bug.png``: the logo bug, a geometric mark with no lettering.
- ``looks/warm.cube``: a 17-point 3D LUT as text.
- ``sfx/tick.wav``, ``sfx/pop.wav``, ``sfx/whoosh.wav``, ``sfx/room_tone.wav``:
  48 kHz mono 16-bit sounds.
- ``references/frame_open.png``, ``frame_caption.png``, ``frame_card.png``:
  three frames of "past work" at a quarter of the pack's canvas, drawn as
  shapes, that show where the logo, the caption plate and the end card sit.
- ``style.json``: targets derived from the talking-head examples in
  ``examples/edl/`` with :func:`cutscene.packs.derive.derive_style`.
- ``assets.json``: every asset with its sha256, role and license.

Run ``python -m cutscene.packs.example`` to rebuild the checkout's own
``packs/example-studio/`` (a developer step, like ``make schema``). With a
folder argument, ``python -m cutscene.packs.example DIR`` writes into ``DIR``
through the configured output root (``cutscene.toml``), and a folder outside
it is refused. Either way files are written by temporary file and rename,
never through a link.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cutscene import safefs
from cutscene.config import Config, data_dir, load_config
from cutscene.errors import CutsceneError
from cutscene.schemas.pack import AssetEntry, AssetManifest, StyleSource, StyleTargets

__all__ = [
    "ASSETS",
    "GENERATED",
    "LICENSE",
    "STYLE_EXAMPLES",
    "build_assets_manifest",
    "build_example_pack",
    "build_style",
    "generated_files",
]

LICENSE = "MIT, part of cutscene"
"""The license of every file cutscene made for the example pack."""

SAMPLE_RATE = 48000
ACCENT = (0xF2, 0xC1, 0x4E)
INK = (0xFF, 0xFF, 0xFF)
GROUND = (0x00, 0x00, 0x00)

STYLE_EXAMPLES: tuple[str, ...] = ("talking_head.json", "talking_head_pack.json")
"""The example edit lists ``style.json`` is derived from."""

_STYLE_LEFT_OUT = frozenset({"duration_s"})
"""Targets left out of the example style: a task's spec sets the length, not the house style."""


# ---------------------------------------------------------------- sounds


def _wav_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _db(value: float) -> float:
    return float(10.0 ** (value / 20.0))


def tick() -> bytes:
    """50 ms: a 2 kHz tone, 2 ms attack, exponential decay, peak -6 dBFS."""
    n = int(0.05 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    env = np.minimum(t / 0.002, 1.0) * np.exp(-t / 0.012)
    return _wav_bytes(_db(-6.0) * env * np.sin(2 * np.pi * 2000.0 * t))


def pop() -> bytes:
    """90 ms: a sine falling from 900 to 300 Hz, 4 ms attack, fast decay, peak -6 dBFS."""
    n = int(0.09 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    freq = 300.0 + 600.0 * np.exp(-t / 0.015)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t / 0.02)
    return _wav_bytes(_db(-6.0) * env * np.sin(phase))


def _one_pole(x: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """A one-pole low-pass whose coefficient may change per sample."""
    y = np.empty_like(x)
    state = 0.0
    for i in range(x.size):
        state += float(coeff[i]) * (float(x[i]) - state)
        y[i] = state
    return y


def whoosh() -> bytes:
    """0.6 s of filtered noise that opens up and swells to its loudest at 0.40 s, then falls away."""
    n = int(0.6 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    noise = np.random.default_rng(7).standard_normal(n)
    cutoff = 300.0 + 5000.0 * np.clip(t / 0.4, 0.0, 1.0) ** 2
    coeff = 1.0 - np.exp(-2 * np.pi * cutoff / SAMPLE_RATE)
    band = _one_pole(noise, coeff) - _one_pole(
        noise, np.full(n, 1.0 - math.exp(-2 * math.pi * 150.0 / SAMPLE_RATE))
    )
    env = np.where(t < 0.4, (t / 0.4) ** 2, np.exp(-(t - 0.4) / 0.05))
    shaped = band * env
    return _wav_bytes(_db(-6.0) * shaped / float(np.max(np.abs(shaped))))


def room_tone() -> bytes:
    """2 s of soft brown-tinted noise near -42 dBFS RMS that loops without a seam."""
    n = 2 * SAMPLE_RATE
    fade = int(0.25 * SAMPLE_RATE)
    noise = np.random.default_rng(11).standard_normal(n + fade)
    low = _one_pole(noise, np.full(noise.size, 1.0 - math.exp(-2 * math.pi * 700.0 / SAMPLE_RATE)))
    body = low[:n].copy()
    ramp = np.linspace(0.0, 1.0, fade)
    body[:fade] = body[:fade] * ramp + low[n : n + fade] * (1.0 - ramp)
    rms = float(np.sqrt(np.mean(body**2)))
    return _wav_bytes(body * _db(-42.0) / rms)


# ---------------------------------------------------------------- the LUT


def warm_cube(size: int = 17) -> bytes:
    """A warm look as a 3D LUT: reds up 3 %, blues down 7 %, a light S-curve, red changing fastest."""

    def curve(x: float) -> float:
        return x + 0.08 * x * (1.0 - x) * (2.0 * x - 1.0)

    lines = ['TITLE "warm"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    step = 1.0 / (size - 1)
    for bi in range(size):
        for gi in range(size):
            for ri in range(size):
                r, g, b = ri * step, gi * step, bi * step
                out = (
                    min(curve(r) * 1.03 + 0.012, 1.0),
                    min(curve(g) * 1.0 + 0.004, 1.0),
                    max(curve(b) * 0.93, 0.0),
                )
                lines.append(" ".join(f"{v:.6f}" for v in out))
    return ("\n".join(lines) + "\n").encode("ascii")


# ---------------------------------------------------------------- pictures


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _supersampled(
    size: tuple[int, int], mode: str, draw: Callable[[Image.Image, int], None]
) -> Image.Image:
    scale = 4
    big = Image.new(
        mode, (size[0] * scale, size[1] * scale), (0, 0, 0, 0) if mode == "RGBA" else GROUND
    )
    draw(big, scale)
    return big.resize(size, Image.Resampling.LANCZOS)


def _draw_logo(image: Image.Image, s: int) -> None:
    d = ImageDraw.Draw(image)
    w, h = image.size
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=22 * s, fill=(*ACCENT, 255))
    # Three frames of a film strip in ground, growing left to right.
    x = 26 * s
    for k, bar_h in enumerate((44, 60, 76)):
        top = (h - bar_h * s) // 2
        d.rounded_rectangle(
            (x, top, x + 42 * s, top + bar_h * s), radius=7 * s, fill=(*GROUND, 255)
        )
        x += (54 + 6 * k) * s
    # An ink dot after the strip: the record mark.
    cx, cy, r = w - 52 * s, h // 2, 18 * s
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*GROUND, 255))
    d.ellipse((cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2), fill=(*INK, 255))


def logo() -> bytes:
    """The logo bug: 360 x 120, an accent tile with a film strip and a record mark. Shown 180 px wide on the canvas."""
    return _png_bytes(_supersampled((360, 120), "RGBA", _draw_logo))


_FRAME = (270, 480)
_QUARTER = 0.25


def _backdrop(image: Image.Image) -> None:
    w, h = image.size
    top, bottom = np.array([58, 44, 36], float), np.array([18, 14, 12], float)
    rows = np.linspace(0.0, 1.0, h)[:, None] * (bottom - top) + top
    pixels = np.repeat(rows[:, None, :], w, axis=1).round().astype(np.uint8)
    image.paste(Image.fromarray(pixels, "RGB"))


def _speaker(d: ImageDraw.ImageDraw, w: int, h: int, s: int) -> None:
    skin, shirt = (176, 132, 104), (52, 72, 92)
    d.ellipse((w * 0.36, h * 0.30, w * 0.64, h * 0.47), fill=skin)
    d.rounded_rectangle((w * 0.18, h * 0.50, w * 0.82, h * 1.05), radius=60 * s, fill=shirt)
    d.rectangle((w * 0.45, h * 0.45, w * 0.55, h * 0.52), fill=skin)


def _bug(d: ImageDraw.ImageDraw, s: int) -> None:
    # The logo at canvas x 60, y 350, 180 px wide, drawn on a quarter-size frame.
    x, y, w = 60 * _QUARTER * s, 350 * _QUARTER * s, 180 * _QUARTER * s
    d.rounded_rectangle((x, y, x + w, y + w / 3), radius=11 * _QUARTER * s, fill=ACCENT)


def _draw_open(image: Image.Image, s: int) -> None:
    _backdrop(image)
    d = ImageDraw.Draw(image)
    w, h = image.size
    _speaker(d, w, h, s)
    _bug(d, s)


def _draw_caption(image: Image.Image, s: int) -> None:
    _draw_open(image, s)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    w = image.size[0]
    cy, line = 1350 * _QUARTER * s, 46 * _QUARTER * s
    left, right = w * 0.17, w * 0.83
    d.rounded_rectangle(
        (left, cy - line * 1.75, right, cy + line * 1.75),
        radius=12 * _QUARTER * s,
        fill=(0, 0, 0, 153),
    )
    composed = Image.alpha_composite(image.convert("RGBA"), overlay)
    d = ImageDraw.Draw(composed)
    bar = line * 0.72
    d.rounded_rectangle(
        (
            left + 24 * _QUARTER * s,
            cy - line - bar / 2,
            right - 24 * _QUARTER * s,
            cy - line + bar / 2,
        ),
        radius=bar / 2,
        fill=(*INK, 255),
    )
    d.rounded_rectangle(
        (left + 24 * _QUARTER * s, cy + line - bar / 2, w * 0.55, cy + line + bar / 2),
        radius=bar / 2,
        fill=(*INK, 255),
    )
    d.rounded_rectangle(
        (w * 0.57, cy + line - bar / 2, right - 24 * _QUARTER * s, cy + line + bar / 2),
        radius=bar / 2,
        fill=(*ACCENT, 255),
    )
    image.paste(composed.convert("RGB"))


def _draw_card(image: Image.Image, s: int) -> None:
    d = ImageDraw.Draw(image)
    w, h = image.size
    d.rectangle((0, 0, w, h), fill=GROUND)
    d.rectangle((w * 0.12, h * 0.47, w * 0.30, h * 0.47 + 6 * s), fill=ACCENT)
    for k, length in enumerate((0.76, 0.58)):
        top = h * 0.50 + k * 34 * s
        d.rounded_rectangle(
            (w * 0.12, top, w * (0.12 + length), top + 20 * s), radius=10 * s, fill=INK
        )
    d.rounded_rectangle(
        (w * 0.12, h * 0.50 + 88 * s, w * 0.42, h * 0.50 + 100 * s),
        radius=6 * s,
        fill=(150, 150, 150),
    )


def frame(kind: str) -> bytes:
    """One reference frame, 270 x 480: ``open`` (speaker and logo), ``caption`` (with the caption plate) or ``card``."""
    draw = {"open": _draw_open, "caption": _draw_caption, "card": _draw_card}[kind]
    return _png_bytes(_supersampled(_FRAME, "RGB", draw))


# ---------------------------------------------------------------- the manifest


GENERATED: dict[str, Callable[[], bytes]] = {
    "logos/bug.png": logo,
    "looks/warm.cube": warm_cube,
    "references/frame_caption.png": lambda: frame("caption"),
    "references/frame_card.png": lambda: frame("card"),
    "references/frame_open.png": lambda: frame("open"),
    "sfx/pop.wav": pop,
    "sfx/room_tone.wav": room_tone,
    "sfx/tick.wav": tick,
    "sfx/whoosh.wav": whoosh,
}
"""Every file this module makes, by its path inside the pack."""

ASSETS: dict[str, dict[str, Any]] = {
    "captions/bold.json": {
        "role": "caption_style",
        "source": "Written for cutscene.",
        "notes": "Upper case with an outline and a shadow, no plate.",
    },
    "captions/lower-third.json": {
        "role": "caption_style",
        "source": "Written for cutscene.",
        "notes": "One left-aligned line on a solid plate, for names.",
    },
    "captions/plate.json": {
        "role": "caption_style",
        "source": "Written for cutscene.",
        "notes": "Captions on a ground plate at 60 % opacity.",
    },
    "logos/bug.png": {
        "role": "logo",
        "source": "Drawn by cutscene.packs.example.",
        "notes": "360 x 120, transparent corners.",
    },
    "looks/warm.cube": {
        "role": "look",
        "source": "Computed by cutscene.packs.example.",
        "notes": "Warm: reds up 3 %, blues down 7 %, light S-curve.",
    },
    "notes/2026-11-20_intro_v1.json": {
        "role": "note",
        "source": "Written for cutscene.",
    },
    "references/frame_caption.png": {
        "role": "reference",
        "source": "Drawn by cutscene.packs.example.",
        "notes": "Where the caption plate sits, at a quarter of the canvas.",
    },
    "references/frame_card.png": {
        "role": "reference",
        "source": "Drawn by cutscene.packs.example.",
        "notes": "The end card: an accent rule over the title and the studio line.",
    },
    "references/frame_open.png": {
        "role": "reference",
        "source": "Drawn by cutscene.packs.example.",
        "notes": "The opening frame: speaker centered, logo bug top left.",
    },
    "sfx/pop.wav": {
        "role": "sfx",
        "source": "Synthesized by cutscene.packs.example.",
        "hit_s": 0.004,
        "start_gain_db": -12.0,
        "notes": "90 ms, for a caption or graphic landing.",
    },
    "sfx/room_tone.wav": {
        "role": "sfx",
        "source": "Synthesized by cutscene.packs.example.",
        "start_gain_db": -30.0,
        "notes": "2 s, loops without a seam; an ambience bed.",
    },
    "sfx/tick.wav": {
        "role": "sfx",
        "source": "Synthesized by cutscene.packs.example.",
        "hit_s": 0.0,
        "start_gain_db": -12.0,
        "notes": "50 ms marker tone.",
    },
    "sfx/whoosh.wav": {
        "role": "sfx",
        "source": "Synthesized by cutscene.packs.example.",
        "hit_s": 0.4,
        "start_gain_db": -7.0,
        "notes": "0.6 s; put the hit on the cut.",
    },
    "templates/card-9x16.html": {
        "role": "template",
        "source": "Written for cutscene.",
        "notes": "End card for 9:16, title in the lower half; uses text and sub. Needs Chrome.",
    },
    "templates/card.html": {
        "role": "template",
        "source": "Written for cutscene.",
        "notes": "End card for any shape, title centered; uses text and sub. Needs Chrome.",
    },
}
"""Role, source and notes of every asset of the example pack."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generated_files() -> dict[str, bytes]:
    """The bytes of every generated file, by path inside the pack."""
    return {rel: make() for rel, make in sorted(GENERATED.items())}


def _real_folder(folder: Path) -> Path:
    return safefs.canonical(Path(os.path.realpath(folder)))


def _read_pack_file(folder: Path, rel: str, config: Config | None) -> bytes:
    """A file of the pack folder; no link inside the folder is followed."""
    path = _real_folder(folder) / rel
    if config is not None:
        return config.read_bytes(path, builtin_packs=True)
    with safefs.open_read(path) as handle:
        return handle.read()


def build_assets_manifest(folder: Path, *, config: Config | None = None) -> AssetManifest:
    """``assets.json`` for the files in ``folder``, which must all exist.

    With ``config`` each file is read through its read roots (and the packs
    that ship with cutscene); either way a file that is a link is refused.
    """
    entries = []
    for rel in sorted(ASSETS):
        meta = dict(ASSETS[rel])
        data = _read_pack_file(folder, rel, config)
        entries.append(AssetEntry(path=rel, sha256=_sha256(data), license=LICENSE, **meta))
    return AssetManifest(assets=entries)


def build_style() -> StyleTargets:
    """``style.json``: targets from the talking-head examples, without ``duration_s``."""
    from cutscene.core.edl import load_edl
    from cutscene.packs.derive import derive_style

    folder = data_dir("examples") / "edl"
    edls, sources = [], []
    for name in STYLE_EXAMPLES:
        data = (folder / name).read_bytes()
        edls.append(load_edl(json.loads(data)))
        sources.append(StyleSource(file=f"examples/edl/{name}", kind="edl", sha256=_sha256(data)))
    style = derive_style(edls, sources=sources)
    return StyleTargets(
        targets=[t for t in style.targets if t.name not in _STYLE_LEFT_OUT], sources=style.sources
    )


def _write_pack_file(path: Path, data: bytes, config: Config | None) -> Path:
    if config is not None:
        return config.write_bytes(path, data)
    with safefs.open_write(path) as handle:
        handle.write(data)
    return path


def build_example_pack(folder: Path, *, config: Config | None = None) -> list[Path]:
    """Write the generated files, ``style.json`` and ``assets.json`` into ``folder``; return what was written.

    The hand-written files must already be in ``folder``. With ``config``,
    every file goes through ``Config.write_bytes``, so ``folder`` must be
    inside the output root. Without one (the checkout's own pack, rebuilt by a
    developer) files are written directly. Either way each file is written by
    temporary file and rename, folders are reached without following a link,
    and a target that is a link is refused.
    """
    real = config.resolve_write(folder) if config is not None else _real_folder(folder)
    written = [
        _write_pack_file(real / rel, data, config) for rel, data in generated_files().items()
    ]
    style = _write_pack_file(
        real / "style.json", (build_style().to_json(indent=2) + "\n").encode("utf-8"), config
    )
    manifest_text = build_assets_manifest(real, config=config).to_json(indent=2) + "\n"
    manifest = _write_pack_file(real / "assets.json", manifest_text.encode("utf-8"), config)
    return [*written, style, manifest]


def main(argv: list[str]) -> int:
    """Rebuild the checkout's example pack, or (with a folder) write it into that folder inside the output root."""
    try:
        if argv:
            paths = build_example_pack(Path(argv[0]), config=load_config())
        else:
            paths = build_example_pack(data_dir("packs") / "example-studio")
    except CutsceneError as exc:
        sys.stderr.write(f"{exc.message}\n" + (f"fix: {exc.fix}\n" if exc.fix else ""))
        return 3 if exc.status == "refused" else 1
    for path in paths:
        sys.stdout.write(f"wrote {path.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

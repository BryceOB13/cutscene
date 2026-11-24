"""Shared helpers for the C1 connector tests: the example edits, a stand-in pack and its loader.

The pack loader (module M10) may not be in the build. ``make_pack`` writes a
pack folder holding every file ``examples/edl/talking_head_pack.json`` names,
each listed in its manifest with a license, and ``install_pack_loader``
puts a ``cutscene.packs.load`` with ``pack_for`` in ``sys.modules`` for one
test, so the dispatcher and the validator find the pack either way.
"""

from __future__ import annotations

import hashlib
import json
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config
from cutscene.core.edl import Edl
from cutscene.errors import NotFound
from cutscene.schemas.pack import AssetEntry, Pack, PackBundle

REPO = Path(__file__).resolve().parents[2]


def example(name: str) -> dict[str, Any]:
    """One of the format examples under ``examples/edl/``, as a dict."""
    data: dict[str, Any] = json.loads(
        (REPO / "examples" / "edl" / f"{name}.json").read_text("utf-8")
    )
    return data


def _wav(path: Path, seconds: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        frames = bytearray()
        for i in range(int(48000 * seconds)):
            value = 4000 if (i // 40) % 2 else -4000
            frames += int(value).to_bytes(2, "little", signed=True)
        handle.writeframes(bytes(frames))


def make_pack(root: Path) -> PackBundle:
    """A pack named example-studio with the logo, LUT, card template, caption style and sounds the pack example uses."""
    from PIL import Image

    root = root / "example-studio"
    (root / "logos").mkdir(parents=True)
    Image.new("RGBA", (60, 24), (240, 190, 70, 255)).save(root / "logos" / "bug.png")
    (root / "looks").mkdir()
    (root / "looks" / "warm.cube").write_text(
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n", encoding="utf-8"
    )
    (root / "templates").mkdir()
    (root / "templates" / "card.html").write_text(
        "<html><body><h1>{{text}}</h1><p>{{sub}}</p></body></html>\n", encoding="utf-8"
    )
    (root / "captions").mkdir()
    (root / "captions" / "plate.json").write_text(
        json.dumps({"plate": {"color": "ground", "opacity": 0.6}}), encoding="utf-8"
    )
    for name in ("room_tone", "whoosh", "pop"):
        _wav(root / "sfx" / f"{name}.wav", 2.0 if name == "room_tone" else 0.3)
    listed = {
        "logos/bug.png": "logo",
        "looks/warm.cube": "look",
        "templates/card.html": "template",
        "captions/plate.json": "caption_style",
        "sfx/room_tone.wav": "sfx",
        "sfx/whoosh.wav": "sfx",
        "sfx/pop.wav": "sfx",
    }
    assets = [
        AssetEntry.model_validate(
            {
                "path": rel,
                "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest(),
                "role": role,
                "license": "MIT",
                "source": "Made by the test.",
            }
        )
        for rel, role in listed.items()
    ]
    pack = Pack.model_validate(
        {
            "schema": "pack/1",
            "name": "example-studio",
            "version": "test",
            "brand": {
                "colors": {"accent": "#F2C14E", "ink": "#FFFFFF", "ground": "#101418"},
                "safe_area": {"top": 220, "bottom": 1500},
            },
            "captions": {"size_px": 46, "center_y": 1350, "max_chars_per_line": 30},
        }
    )
    return PackBundle(root=root.resolve(), pack=pack, assets=assets)


def install_pack_loader(monkeypatch: pytest.MonkeyPatch, bundle: PackBundle) -> None:
    """Make ``cutscene.packs.load.pack_for`` return ``bundle`` for the pack named example-studio."""

    def pack_for(edl: Edl, config: Config) -> PackBundle | None:
        del config
        if edl.pack is None:
            return None
        if edl.pack == bundle.pack.name:
            return bundle
        raise NotFound(f"there is no pack named {edl.pack!r}", fix="use example-studio")

    module = types.ModuleType("cutscene.packs.load")
    module.pack_for = pack_for  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "cutscene.packs.load", module)

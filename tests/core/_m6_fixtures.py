"""Small fakes the M6 tests share: a context pack built on disk and a render plan built from the layout.

The pack mirrors the example pack's settings (DESIGN.md section 9) so the
tests do not depend on the pack module or on files another module ships. The
plan holds what ``cutscene.core.render.build_plan`` would put there for
these tests: the layout's segments, the renditions and optional beats.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from cutscene.core.edl import Edl, edl_sha256, format_fps, layout
from cutscene.schemas.pack import Pack, PackBundle
from cutscene.schemas.render import PlannedRendition, PlannedSegment, RenderPlan

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXAMPLES = REPO_ROOT / "examples" / "edl"

ACCENT = "#F2C14E"
LOGO_RGBA = (40, 160, 220, 255)

CAPTION_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><style>
html, body { margin: 0; }
.plate { display: inline-block; padding: 8px 14px; border-radius: 10px;
         background: rgba(0, 0, 0, 0.6); color: {{ink}}; text-align: {{align}};
         font: {{size_px}}px sans-serif; }
.emphasis { color: {{accent}}; }
</style></head><body><div class="plate">{{html}}</div></body></html>
"""

CARD_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><style>
html, body { margin: 0; width: {{width}}px; height: {{height}}px; }
body { background: {{ground}}; color: {{ink}}; display: flex; flex-direction: column;
       align-items: center; justify-content: center; font-family: sans-serif; }
h1 { font-size: 28px; margin: 0; }
p { font-size: 14px; color: {{accent}}; margin: 8px 0 0; }
</style></head><body><h1>{{text}}</h1><p>{{sub}}</p></body></html>
"""


def write_pack(root: Path) -> PackBundle:
    """Write a pack folder like the example pack and return it loaded."""
    for folder in ("logos", "captions", "looks", "templates"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    logo = Image.new("RGBA", (180, 60), (0, 0, 0, 0))
    ImageDraw.Draw(logo).rounded_rectangle((0, 0, 179, 59), radius=12, fill=LOGO_RGBA)
    logo.save(root / "logos" / "bug.png")
    (root / "captions" / "plate.json").write_text(
        json.dumps({"plate": {"color": "ground", "opacity": 0.6}}), encoding="utf-8"
    )
    lines = ['TITLE "warm"', "LUT_3D_SIZE 2"]
    for b in (0.0, 0.94):
        for g in (0.0, 1.0):
            for r in (0.04, 1.0):
                lines.append(f"{r:.4f} {g:.4f} {b:.4f}")
    (root / "looks" / "warm.cube").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "templates" / "caption.html").write_text(CAPTION_TEMPLATE, encoding="utf-8")
    (root / "templates" / "card.html").write_text(CARD_TEMPLATE, encoding="utf-8")
    pack = Pack.model_validate(
        {
            "schema": "pack/1",
            "name": "example-studio",
            "version": "2026.11.23",
            "brand": {
                "colors": {"accent": ACCENT, "ink": "#FFFFFF", "ground": "#000000"},
                "logo": {"file": "logos/bug.png", "x": 60, "y": 350, "w": 180},
                "safe_area": {"top": 220, "bottom": 1500},
            },
            "captions": {
                "size_px": 46,
                "center_y": 1350,
                "max_chars_per_line": 30,
                "max_lines": 2,
                "case": "sentence",
                "emphasis": {"color": "accent", "max_per_cue": 1},
            },
        }
    )
    return PackBundle(root=root.resolve(), pack=pack)


def load_example(name: str) -> Edl:
    from cutscene.core.edl import load_edl

    return load_edl(json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8")))


def make_plan(
    edl: Edl, *, draft: bool = False, beats: list[float] | None = None, out_dir: str = "out"
) -> RenderPlan:
    """A plan with the layout's segments and every rendition, as the renderer would build it."""
    lay = layout(edl)
    segments = [
        PlannedSegment(
            index=span.index,
            id=span.id,
            kind=span.kind,  # type: ignore[arg-type]
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            start_s=span.start_s,
            end_s=span.end_s,
        )
        for span in lay.spans
    ]
    renditions = []
    for rendition in edl.output_renditions():
        width, height = rendition.width, rendition.height
        if draft:
            width = max(2, 2 * round(width / 4))
            height = max(2, 2 * round(height / 4))
        renditions.append(
            PlannedRendition(
                id=rendition.id,
                width=width,
                height=height,
                reframe=rendition.reframe,
                path=f"{out_dir}/edit_{rendition.id}.mp4",
            )
        )
    return RenderPlan(
        edl_sha256=edl_sha256(edl),
        draft=draft,
        scale=0.5 if draft else 1.0,
        fps=format_fps(lay.fps),
        total_frames=lay.total_frames,
        duration_s=lay.duration_s,
        cut_frames=list(lay.cut_frames),
        segments=segments,
        renditions=renditions,
        beats_s=list(beats or []),
    )

"""The output grid: one PNG with a row per output and frames at fractions of its length.

``build_grid`` lays every video output of the given records side by side, so
a reader sees what each run made without opening a player. Each row starts
with a label (task, model, arm, profile and rep; the output's folder for a
batch run) and holds one frame per entry of ``times``, each a fraction of
the output's length from 0 to 1. Frames come from M1's ``frame_at``, upright
and tone-mapped like a contact sheet; text is drawn with Pillow. Rows are
sorted by task, model, arm, profile and rep, so the same records give the
same picture.

The grid names runs, so it is a report, not a review item: judges score
outputs on the blind page before they see it.

Error codes: ``invalid_input`` (no video output, a time outside 0 to 1),
``not_found`` (a record's output folder is missing).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cutscene.bench.report import emit, profile_label
from cutscene.bench.results import latest_attempts
from cutscene.config import Config
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.results import RunRecord
from cutscene.tools.registry import ToolContext, command

__all__ = ["MAX_ROWS", "TILE_HEIGHT", "build_grid"]

TILE_HEIGHT = 240
"""Height of every frame in the grid, in pixels."""

LABEL_WIDTH = 360
GAP = 8
MAX_ROWS = 120
"""At most this many rows; more raise ``invalid_input`` with the count, so a grid stays one readable picture."""

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _duration(path: Path, recorded: float | None) -> float:
    if recorded:
        return float(recorded)
    from cutscene.core.probe import probe_file

    info = probe_file(path)
    return float(info.duration_s or 0.0)


def build_grid(
    records: Sequence[RunRecord],
    out: Path,
    *,
    times: Sequence[float] = (0.0, 0.25, 0.5, 0.75),
    config: Config,
    roots: Sequence[Path] = (),
) -> Path:
    """Write one PNG with a row per video output and a frame at each fraction in ``times``; return its path.

    Each output contributes its first video file (the first rendition) as
    its row. ``roots`` are where run folders are searched (see
    :func:`cutscene.bench.regrade.output_folder`).
    """
    from PIL import Image, ImageDraw

    from cutscene.bench.regrade import output_folder, output_groups
    from cutscene.core.sheets import frame_at

    if not times:
        raise InvalidInput("times is empty", fix="use times 0, 0.25, 0.5 and 0.75")
    bad = [t for t in times if not 0.0 <= float(t) <= 1.0]
    if bad:
        raise InvalidInput(
            f"time {bad[0]} is outside 0 to 1; times are fractions of each output's length",
            fix="use times 0, 0.25, 0.5 and 0.75",
        )
    chosen = latest_attempts(r for r in records if r.outcome != "aborted_outage" and r.outputs)
    chosen.sort(key=lambda r: (r.task, r.model, r.variant, r.profile, r.rep, r.run_id))
    rows: list[tuple[str, Path, float]] = []
    for record in chosen:
        folder = output_folder(record, roots)
        if folder is None:
            raise NotFound(
                f"the outputs of run {record.run_id} are not in any searched folder",
                fix="pass the folder that holds the run folders, or store record.extra['out_dir']",
            )
        for name, outs in output_groups(record):
            videos = [o for o in outs if Path(o.name).suffix.lower() in VIDEO_SUFFIXES]
            if not videos:
                continue
            path = folder / videos[0].name
            label = (
                f"{record.task}\n{record.model}, {record.harness}\n"
                f"variant {record.variant}\n{profile_label(record.profile)}, rep {record.rep}"
                + (f", output {name}" if name else "")
            )
            rows.append((label, path, _duration(path, videos[0].duration_s)))
    if not rows:
        raise InvalidInput(
            "no record has a video output", fix="pass records of runs that saved a video"
        )
    if len(rows) > MAX_ROWS:
        raise InvalidInput(
            f"{len(rows)} outputs would make {len(rows)} rows; a grid holds at most {MAX_ROWS}",
            fix="narrow the records with --task or --suite",
        )
    tiles: list[list[Image.Image]] = []
    for _, path, duration in rows:
        row = []
        for t in times:
            at = min(max(0.0, float(t) * duration), max(0.0, duration - 0.05))
            frame = frame_at(path, at)
            width = max(1, round(frame.width * TILE_HEIGHT / frame.height))
            row.append(frame.resize((width, TILE_HEIGHT), Image.Resampling.LANCZOS))
        tiles.append(row)
    widest = max(sum(t.width for t in row) + GAP * (len(row) - 1) for row in tiles)
    width = LABEL_WIDTH + GAP + widest + 2 * GAP
    height = len(rows) * (TILE_HEIGHT + GAP) + GAP + 36
    canvas = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    small = _font(18)
    header = (
        "frames at " + ", ".join(f"{100 * float(t):g}%" for t in times) + " of each output's length"
    )
    draw.text((GAP, 8), header, fill=(200, 200, 200), font=small)
    y = 36
    for (label, _, _), row in zip(rows, tiles, strict=True):
        draw.multiline_text((GAP, y + 6), label, fill=(235, 235, 235), font=small, spacing=6)
        x = LABEL_WIDTH + GAP
        for tile in row:
            canvas.paste(tile, (x, y))
            x += tile.width + GAP
        y += TILE_HEIGHT + GAP
    target = Path(out)
    if target.suffix.lower() != ".png":
        target = target / "grid.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG", optimize=True)
    return target


@command(
    "bench grid",
    summary="Write one PNG with a row per run output and frames at fractions of its length.",
)
def bench_grid(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench grid [--ledger PATH ...] [--task T] [--out FILE] [--times 0,0.25,0.5,0.75]``."""
    from cutscene.bench.regrade import load_ledgers

    parser = argparse.ArgumentParser(prog="cutscene bench grid")
    parser.add_argument(
        "--ledger",
        action="append",
        default=[],
        help="A ledger.jsonl to read (repeatable). Default: every ledger found.",
    )
    parser.add_argument("--suite", help="Only records of this suite.")
    parser.add_argument("--task", help="Only records of this task.")
    parser.add_argument(
        "--out", help="A .png file or a folder. Default: <output root>/reports/grid.png."
    )
    parser.add_argument(
        "--times",
        default="0,0.25,0.5,0.75",
        help="Fractions of each output's length, comma separated.",
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    def body() -> dict[str, Any]:
        try:
            times = [float(t) for t in ns.times.split(",") if t.strip()]
        except ValueError:
            raise InvalidInput(
                f"--times {ns.times!r} is not a list of numbers", fix="--times 0,0.25,0.5,0.75"
            ) from None
        records, paths = load_ledgers(ctx, ns)
        default = (ctx.config.output_root or Path("out")) / "reports" / "grid.png"
        path = build_grid(
            records,
            ctx.config.resolve_write(ns.out or default),
            times=times,
            config=ctx.config,
            roots=sorted({p.parent for p in paths}),
        )
        from PIL import Image

        with Image.open(path) as image:
            size = image.size
        return {"png": ctx.config.display_path(path), "width": size[0], "height": size[1]}

    return emit("bench grid", body)

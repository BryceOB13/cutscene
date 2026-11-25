"""Regression tests for the second review round of the core modules: provenance and names outside the dense blocks.

Split from ``test_review_round2.py`` so each file stays well under 60 s. The
provenance tests render small generated sources that the check failed
before (an encode-blurred neighbor led, or a flat draft tied every
neighbor); the name tests hold ``probe`` and ``contact_sheet`` to their
budgets with file names the token estimate used to undercount.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cutscene.config import Config, explicit_config

pytestmark = pytest.mark.needs_ffmpeg


@pytest.fixture
def box(tmp_path: Path) -> Path:
    """``foot/`` (read root), ``out/`` (write root) and ``outside/`` (neither), all inside ``tmp_path``."""
    for name in ("foot", "out", "outside"):
        (tmp_path / name).mkdir()
    return tmp_path


def _config(box: Path) -> Config:
    return explicit_config([box / "foot"], box / "out", base_dir=box, env={})


def _ctx(box: Path) -> object:
    from cutscene.tools.registry import ToolContext

    return ToolContext.create(_config(box), surface="test")


# ---------------------------------------------------------------- provenance


def _lavfi_render(box: Path, source: str, size: str, *, draft: bool, name: str) -> Path:
    """Render 1.6 s of a generated source at its own size and return the folder with the receipt."""
    from cutscene.core import ffmpeg as ff
    from cutscene.tools.registry import call_tool

    clip = box / "foot" / f"{name}.mp4"
    ff.run_ffmpeg(
        ["-f", "lavfi", "-i", source.format(s=size), "-t", "2", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-y", str(clip)]
    )  # fmt: skip
    width, height = (int(v) for v in size.split("x"))
    edl = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": width, "height": height},
        "sources": {"s": {"path": f"foot/{name}.mp4"}},
        "video": [{"id": "a", "kind": "clip", "source": "s", "in": 0.2, "out": 1.8}],
    }
    env = call_tool("render", {"edl": edl, "out_dir": f"out/{name}", "draft": draft}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    return box / "out" / name / ("draft" if draft else "")


def _provenance(box: Path, folder: Path) -> object:
    from cutscene.core.checks import run_checks
    from cutscene.schemas.task import CheckSet, CheckSetEntry

    report = run_checks(
        folder,
        config=_config(box),
        check_set=CheckSet(name="provenance_only", checks=[CheckSetEntry(name="provenance")]),
        write=False,
    )
    return next(c for c in report.checks if c.name == "provenance")


@pytest.mark.needs_ffmpeg
@pytest.mark.parametrize(
    ("source", "size"),
    [
        ("mandelbrot=s={s}:r=30", "64x64"),
        ("color=c=gray:s={s}:r=30,noise=alls=60:allf=t+u", "64x64"),
        ("color=c=gray:s={s}:r=30,noise=alls=60:allf=t+u", "160x120"),
        ("testsrc2=s={s}:r=30", "66x38"),
    ],
    ids=["mandelbrot_64", "grain_64", "grain_160", "testsrc2_66x38"],
)
def test_correct_small_and_fine_grained_drafts_pass_provenance(
    box: Path, source: str, size: str
) -> None:
    """Each failed before: an encode-blurred neighbor led, or a flat draft tied every neighbor."""
    folder = _lavfi_render(box, source, size, draft=True, name="ok")
    result = _provenance(box, folder)
    assert result.ok is True, result.detail  # type: ignore[attr-defined]


@pytest.mark.needs_ffmpeg
def test_a_small_draft_one_frame_off_still_fails_provenance(box: Path) -> None:
    import csv

    folder = _lavfi_render(
        box, "cellauto=s={s}:r=30:rule=110:random_fill_ratio=0.5", "64x64", draft=True, name="off"
    )
    path = folder / "provenance.csv"
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    for row in rows[1:]:
        row[4] = str(int(row[4]) + 1)
    with path.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    result = _provenance(box, folder)
    assert result.ok is False, result.detail  # type: ignore[attr-defined]


def test_the_neighbor_rule() -> None:
    from cutscene.core.checks.content import NEIGHBOR_MARGIN_DB, _shows_listed

    # A neighbor that differs more than the encode does must score below the listed frame.
    assert _shows_listed(19.7, [(19.4, 12.0), (19.3, 12.5)])
    assert not _shows_listed(19.7, [(19.8, 12.0)])
    # A neighbor closer to the listed frame than the encode error leans by less than the margin.
    assert _shows_listed(20.3, [(20.3 + NEIGHBOR_MARGIN_DB - 0.1, 26.0)])
    assert not _shows_listed(20.3, [(20.3 + NEIGHBOR_MARGIN_DB, 26.0)])
    # A frame shifted by one: the neighbor it shows scores the encode's own PSNR.
    assert not _shows_listed(21.0, [(30.0, 21.5)])


def test_the_floor_follows_the_encode_but_not_below_ten() -> None:
    from types import SimpleNamespace

    from cutscene.core.checks.content import (
        PROVENANCE_ABS_MIN_DB,
        PROVENANCE_MIN_DB,
        _sample_floor,
    )

    final = SimpleNamespace(draft=False)
    assert _sample_floor(final, None) == PROVENANCE_MIN_DB  # type: ignore[arg-type]
    assert _sample_floor(final, 40.0) == PROVENANCE_MIN_DB  # type: ignore[arg-type]
    assert _sample_floor(final, 20.3) == pytest.approx(14.3)  # type: ignore[arg-type]
    assert _sample_floor(final, 12.0) == PROVENANCE_ABS_MIN_DB  # type: ignore[arg-type]


@pytest.mark.needs_ffmpeg
def test_an_edited_receipt_cannot_put_words_into_the_calibration_encode() -> None:
    import numpy as np

    from cutscene.core.checks.content import _expected_db
    from cutscene.schemas.render import EncodeSettings

    refs = {0: np.full((32, 32, 3), 128, dtype=np.uint8)}
    good = EncodeSettings(preset="ultrafast", crf=30, threads=4, profile="baseline")
    assert set(_expected_db(_receipt_with(good), refs, 32, 32)) == {0}  # type: ignore[arg-type]
    for bad in (
        good.model_copy(update={"preset": "medium -vf drawtext"}),
        good.model_copy(update={"profile": "high444 -y"}),
        good.model_copy(update={"crf": 99}),
        good.model_copy(update={"video_codec": "libx265"}),
    ):
        assert _expected_db(_receipt_with(bad), refs, 32, 32) == {}  # type: ignore[arg-type]


def _receipt_with(encode: object) -> object:
    from types import SimpleNamespace

    return SimpleNamespace(encode=encode, draft=True)


# ---------------------------------------------------------------- names outside the dense blocks


def _tiny_clip(path: Path) -> None:
    from cutscene.core import ffmpeg as ff

    ff.run_ffmpeg(
        ["-f", "lavfi", "-i", "testsrc2=s=32x32:r=10", "-t", "0.5", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-y", str(path)]
    )  # fmt: skip


@pytest.mark.needs_ffmpeg
def test_probe_of_many_hieroglyph_names_stays_under_the_ceiling(box: Path) -> None:
    import shutil

    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import call_tool

    folder = box / "foot" / "many"
    folder.mkdir()
    _tiny_clip(box / "one.mp4")
    for k in range(185):
        name = "".join(chr(0x13000 + (k * 55 + j) % 1000) for j in range(55))
        shutil.copy(box / "one.mp4", folder / f"{name}.mp4")
    env = call_tool("probe", {"paths": ["foot/many"], "limit": 180}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    rows = len((env.result or {})["rows"])
    assert json_tokens(env.to_compact_dict()) <= min(14_000, 150 + 75 * rows)


@pytest.mark.needs_ffmpeg
def test_contact_sheet_of_emoji_names_fits_its_budget(box: Path) -> None:
    import shutil

    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import call_tool

    folder = box / "foot" / "emoji"
    folder.mkdir()
    _tiny_clip(box / "one.mp4")
    for k in range(30):
        name = "".join(chr(0x1F300 + (k * 40 + j) % 500) for j in range(40))
        shutil.copy(box / "one.mp4", folder / f"{name}.mp4")
    env = call_tool("contact_sheet", {"paths": ["foot/emoji"], "count": 32}, _ctx(box))  # type: ignore[arg-type]
    assert env.status == "ok", env.error
    listed = len((env.result or {}).get("files", []))
    assert json_tokens(env.to_compact_dict()) <= 250 + 35 * listed

"""Gate (d), picture-shift ladder: the graphics distance rises as a burned-in label moves down.

This ladder needs text recognition (the label is found as text), so it is
skipped where the Apple Vision helper is unavailable. Clips are 6 s at 270x480
with three sources: on a 4 s clip of two sources a static corner of the
generated pictures reads as the persistent graphic instead of the label.
Speech recognition is off.
"""

from __future__ import annotations

from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.reference.match import match
from cutscene.reference.measure import analyze

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def test_picture_shift_ladder_raises_the_graphics_distance(
    r1_media: Path, r1_config: Config
) -> None:
    from cutscene.reference._detect import text

    helper, reason = text.find_vision_helper(r1_config)
    if helper is None:
        pytest.skip(f"needs text recognition: {reason}")
    base = fx.interval_clip(r1_media, 2.0, seconds=6.0)
    height = fx.H
    ref_clip = fx.with_label(base, r1_media / "label_0.mp4", y_share=0.05, height=height)
    ref = analyze(str(ref_clip), config=r1_config, asr=False)
    names = {t.name for t in ref.style.targets}
    assert {"graphic_present", "graphic_y_share"} <= names
    last = -1.0
    for k, shift in enumerate((0.02, 0.05, 0.10)):
        moved = fx.with_label(
            base, r1_media / f"label_{k + 1}.mp4", y_share=0.05 + shift, height=height
        )
        m = match(moved, ref.style, config=r1_config)
        d = fx.group_distance(m.path, Path(r1_config.base_dir), "graphics")
        assert d > last, (shift, d)
        last = d

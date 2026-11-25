"""Gate (d), brightness ladder: the color distance rises with each lift of the picture.

The base clip (4 s at 180x320, a cut every 2 s) is measured once; each step
lifts luma by a known share of full scale. Speech and text recognition are off.
"""

from __future__ import annotations

from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.reference.match import match
from cutscene.reference.measure import analyze

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def test_brightness_ladder_raises_the_color_distance(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    base_clip = fx.ladder_clip(r1_media, 2.0)
    base = analyze(str(base_clip), config=r1_config, asr=False)
    last = -1.0
    for k, lift in enumerate((0.0185, 0.055, 0.123)):
        shifted = fx.shifted(base_clip, r1_media / f"ladder_color_{k}.mp4", brightness=lift)
        m = match(shifted, base.style, config=r1_config)
        d = fx.group_distance(m.path, Path(r1_config.base_dir), "color")
        assert d > last, (lift, d)
        last = d

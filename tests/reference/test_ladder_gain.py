"""Gate (d), gain ladder: the loudness distance rises with each cut in level.

The base clip (4 s at 180x320 over a click bed) is measured once; each step
lowers the sound by a known number of dB. Speech and text recognition are off.
"""

from __future__ import annotations

from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.reference.match import match
from cutscene.reference.measure import analyze

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def test_gain_ladder_raises_the_loudness_distance(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    base_clip = fx.ladder_clip(r1_media, 2.0)
    base = analyze(str(base_clip), config=r1_config, asr=False)
    last = -1.0
    for k, gain in enumerate((-2.0, -4.0, -8.0)):
        shifted = fx.shifted(base_clip, r1_media / f"ladder_loud_{k}.mp4", gain_db=gain)
        m = match(shifted, base.style, config=r1_config)
        d = fx.group_distance(m.path, Path(r1_config.base_dir), "loudness")
        assert d > last, (gain, d)
        last = d

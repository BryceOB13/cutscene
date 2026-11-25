"""Gate (d), cut-interval ladder: the pacing distance rises as the cut interval moves from the reference's.

The reference cuts every 0.5 s; the candidates cut every 1 s and 2 s. Clips
are 4 s at 180x320, measured with speech and text recognition off.
"""

from __future__ import annotations

from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.reference.match import match
from cutscene.reference.measure import analyze

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def test_cut_interval_ladder_raises_the_pacing_distance(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    ref = analyze(str(fx.ladder_clip(r1_media, 0.5)), config=r1_config, asr=False)
    last = -1.0
    for interval in (1.0, 2.0):
        m = match(fx.ladder_clip(r1_media, interval), ref.style, config=r1_config)
        d = fx.group_distance(m.path, Path(r1_config.base_dir), "pacing")
        assert d > last, (interval, d)
        last = d

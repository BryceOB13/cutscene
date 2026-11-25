"""The AAC coder choice of the final encode (D1 contract note 1).

ffmpeg's default AAC coder (twoloop) can push a loud, limited mix well over
its true-peak ceiling: an instrumental at -2.0 dBTP came out at +3.4 dBTP. The
renderer encodes the mix alone first and switches to the fast coder only when
the default one passes the master's ceiling.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cutscene.config import explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.render import _aac_coder
from cutscene.core.render.encode import TRUE_PEAK_FALLBACK_CODER
from cutscene.safefs import WriteLog

pytestmark = pytest.mark.needs_ffmpeg

LIMITED = (
    "aevalsrc=exprs='clip(3*(sin(2*PI*55*t)+0.6*sin(2*PI*110.5*t)+0.4*sin(2*PI*3001*t)),-1,1)"
    "*0.79':s=48000:d=3"
)
GENTLE = "aevalsrc=exprs='0.5*sin(2*PI*440*t)':s=48000:d=3"


def _mix(root: Path, source: str) -> Path:
    path = root / "out" / "work" / "mix.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    ff.run_ffmpeg(["-f", "lavfi", "-i", source, "-ac", "2", "-y", str(path)])
    return path


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")
def test_a_limited_mix_gets_the_fallback_coder_and_a_gentle_one_the_default(
    tmp_path: Path,
) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    work = tmp_path / "out" / "work"
    limited = _mix(tmp_path, LIMITED)
    # The limited mix peaks near -4.7 dBTP; twoloop lands near -0.5.
    assert _aac_coder(limited, -2.0, work, config, WriteLog()) == TRUE_PEAK_FALLBACK_CODER
    gentle = _mix(tmp_path, GENTLE)
    assert _aac_coder(gentle, -1.0, work, config, WriteLog()) is None
    assert not (work / "aac_trial.m4a").exists()

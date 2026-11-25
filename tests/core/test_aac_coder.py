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


def _trial_peak(mix: Path, root: Path) -> float:
    """The true peak of the mix encoded with the default coder, the number the choice rests on."""
    from cutscene.core.loudness import measure_loudness
    from cutscene.core.render.encode import trial_true_peak

    out = root / "trial.m4a"
    ff.run_ffmpeg(trial_true_peak(str(mix), str(out)))
    peak = measure_loudness(out).true_peak_db
    assert peak is not None
    return peak


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")
def test_the_fallback_coder_is_chosen_only_over_the_ceiling(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    work = tmp_path / "out" / "work"
    limited = _mix(tmp_path, LIMITED)
    peak = _trial_peak(limited, tmp_path)
    # The decision is the trial's true peak against the master's ceiling, on any ffmpeg build.
    assert _aac_coder(limited, peak - 0.5, work, config, WriteLog()) == TRUE_PEAK_FALLBACK_CODER
    assert _aac_coder(limited, peak + 0.5, work, config, WriteLog()) is None
    gentle = _mix(tmp_path, GENTLE)
    assert _aac_coder(gentle, -1.0, work, config, WriteLog()) is None
    assert not (work / "aac_trial.m4a").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")
def test_the_fast_coder_keeps_a_limited_mix_nearer_its_peak(tmp_path: Path) -> None:
    """On the limited mix the fast coder overshoots less than the default (0.3 dB against 4.2 dB on ffmpeg 8.1)."""
    from cutscene.core.loudness import measure_loudness

    limited = _mix(tmp_path, LIMITED)
    default = _trial_peak(limited, tmp_path)
    fast = tmp_path / "fast.m4a"
    ff.run_ffmpeg(
        ["-i", str(limited), "-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k", "-y", str(fast)]
    )
    fast_peak = measure_loudness(fast).true_peak_db
    assert fast_peak is not None and fast_peak <= default + 0.05

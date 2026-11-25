"""Two calls that make the same cache artifact at once both succeed.

CI (ubuntu, Nov 24) found a render refused with ``link_in_the_way`` on a beat
grid's click track: two renders of one edit wrote the same cached file, and
the one that found the other's file in place was refused. The click track and
the draft proxy are the same bytes either way, so the file in place is used.
The race did not show on this Mac in four runs without the fix; this test
guards the path on the runners, where it did.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import explicit_config
from cutscene.core import beats

pytestmark = pytest.mark.needs_ffmpeg


def test_parallel_click_tracks_of_one_grid_all_succeed(synth_set: Any, tmp_path: Path) -> None:
    config = explicit_config([synth_set.root], tmp_path / "out", base_dir=tmp_path, env={})
    track = synth_set.root / "audio" / "music.wav"
    grid = beats.beat_grid(track, config=config)
    out = tmp_path / "out" / ".cache" / "beats" / "same.click.m4a"
    errors: list[BaseException] = []
    threads = [
        threading.Thread(target=_click, args=(track, grid, out, config, errors)) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert out.is_file() and out.stat().st_size > 0 and out.stat().st_nlink == 1


def _click(track: Path, grid: Any, out: Path, config: Any, errors: list[BaseException]) -> None:
    try:
        beats.write_click(track, grid, out, config=config)
    except BaseException as exc:  # noqa: BLE001 - the test collects every failure
        errors.append(exc)

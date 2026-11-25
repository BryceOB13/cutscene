"""Gate (f), memory: a generated 180 s, 60 fps reference stays under 2 GB peak resident memory.

The analysis runs in a child process so its peak is its own. ``max_seconds``
is raised to 180 for the child only; the shipped limit stays 60 until this
test has passed on CI.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from cutscene.core import ffmpeg as ff

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]

CHILD = textwrap.dedent(
    """\
    import json, resource, sys
    from pathlib import Path
    from cutscene.config import explicit_config
    from cutscene.reference import measure
    from cutscene.reference._detect import text
    measure.MAX_SECONDS = 180.0
    text.DISABLED_REASON = "memory test"
    clip = Path(sys.argv[1])
    cfg = explicit_config([clip.parent], clip.parent / "out", base_dir=clip.parent, cache_dir=clip.parent / "cache", env={})
    # The [reference] table's max_seconds (docs/internals/contracts.md 8.0 item 1) wins over the module default.
    cfg = cfg.model_copy(update={"reference": cfg.reference.model_copy(update={"max_seconds": 180})})
    a = measure.analyze(str(clip), config=cfg, asr=False)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    print(json.dumps({"peak_bytes": peak * scale, "shots": a.shots, "duration_s": a.duration_s}))
    """
)


def test_180_seconds_at_60_fps_stays_under_2_gb(
    tmp_path: Path, subprocess_env: dict[str, str]
) -> None:
    clip = tmp_path / "long.mp4"
    sources = (
        "testsrc2=s=320x180:r=60:d=60",
        "smptehdbars=s=320x180:r=60:d=60",
        "testsrc=s=320x180:r=60:d=60",
    )
    args = ["-y"]
    for src in sources:
        args += ["-f", "lavfi", "-i", src]
    args += ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]"]
    args += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        str(clip),
    ]
    ff.run_ffmpeg(args, timeout_s=1200.0)
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(clip)],
        capture_output=True,
        text=True,
        env=subprocess_env,
        timeout=3600,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    print("memory test", report)
    assert report["duration_s"] >= 179.0
    assert report["shots"] == 3
    assert report["peak_bytes"] < 2 * 1024**3

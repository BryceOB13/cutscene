"""Progress and text-recognition plumbing of the analyzer: heartbeats, row matching and helper messages.

A blocking stage (the file hash, speech recognition) is covered by heartbeats while the
blocking call stays on the calling thread; Vision rows are matched to frames
by file, never by position; a failed helper build names no absolute path.
"""

from __future__ import annotations

import stat
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import _r1_fixtures as fx
import numpy as np
import pytest

from cutscene.config import Config
from cutscene.errors import NotFound
from cutscene.reference import measure
from cutscene.reference._detect import media, zoom
from cutscene.reference._detect import text as text_mod
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg


def test_the_heartbeat_is_within_the_contract() -> None:
    assert measure.BEAT_S <= 1.0, "progress at least every 5 s, with room for a GIL-holding call"
    stages = [done for _, done in measure.STAGES]
    assert stages == sorted(stages) and stages[-1] < 1.0


def test_hash_and_speech_are_covered_by_heartbeats_on_the_calling_thread(
    r1_media: Path, r1_config: Config, no_text_recognition: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = fx.shifted(fx.ladder_clip(r1_media, 2.0), r1_media / "progress.mp4", gain_db=-1.0)
    monkeypatch.setattr(measure, "BEAT_S", 0.3)
    caller = threading.get_ident()
    asr_threads: list[int] = []
    window: dict[str, float] = {}

    def slow_transcribe(path: Path, config: Config, progress: Any, *, forget: bool) -> Any:
        asr_threads.append(threading.get_ident())
        window["start"] = time.monotonic()
        if progress is not None:
            progress(0.0)
        time.sleep(2.0)
        window["end"] = time.monotonic()
        raise NotFound("no speech in the clip")

    from cutscene.core import probe

    real_fingerprint = probe.file_fingerprint

    def slow_fingerprint(path: Path, config: Config | None = None) -> Any:
        time.sleep(1.0)
        return real_fingerprint(path, config)

    monkeypatch.setattr(measure, "_transcribe", slow_transcribe)
    monkeypatch.setattr(probe, "file_fingerprint", slow_fingerprint)
    reports: list[tuple[float, float, str]] = []
    lock = threading.Lock()

    def record(done: float, total: float | None, message: str) -> None:
        with lock:
            reports.append((time.monotonic(), done, message))

    env = call_tool(
        "reference_analyze",
        {"video": clip.name},
        ToolContext.create(r1_config, surface="test", progress=record),
    )
    assert env.status == "ok", env.to_compact_dict()
    assert asr_threads == [caller], "the recognizer must run on the thread that called it"
    dones = [d for _, d, _ in reports]
    assert dones == sorted(dones) and len(set(dones)) == len(dones), "reports only go forward"
    assert 0.0 < dones[0] and dones[-1] <= 1.0
    hashing = [r for r in reports if r[2].startswith("fingerprint ")]
    assert len(hashing) >= 2 and all(0.0 < d < 0.02 for _, d, _ in hashing), reports[:8]
    during = [r for r in reports if window["start"] <= r[0] <= window["end"]]
    beats = [r for r in during if r[2].startswith("speech ")]
    assert len(beats) >= 3, during
    assert all(0.06 < d < 0.2 for _, d, _ in beats), beats
    times = [window["start"], *(t for t, _, _ in during), window["end"]]
    gaps = [b - a for a, b in zip(times[:-1], times[1:], strict=False)]
    assert max(gaps) <= 1.0, gaps
    assert not any(t.name == "reference-progress" for t in threading.enumerate())


def test_no_progress_receiver_starts_no_thread() -> None:
    clock = measure._Clock(None, None)
    clock.stage("probe_hash", 0.03)
    clock.report(0.5, "decode")
    clock.close()
    assert clock._thread is None


def _fake_helper(folder: Path, body: str) -> Path:
    exe = folder / "fake_vision"
    exe.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def test_vision_rows_are_matched_by_file_not_by_position(tmp_path: Path) -> None:
    helper = _fake_helper(
        tmp_path,
        """\
        import json, sys
        paths = open(sys.argv[2], encoding="utf-8").read().split()
        print(json.dumps({"revision": 3}))
        # Reversed, and the second image has no row at all.
        for p in reversed(paths):
            if p.endswith("f_1.png"):
                continue
            print(json.dumps({"file": p, "w": 10, "h": 10, "text": [{"s": p[-7:]}]}))
        """,
    )
    files = [tmp_path / f"f_{k}.png" for k in range(4)]
    rows = text_mod.run_vision(helper, files, tmp_path)
    assert [r["file"] for r in rows] == [str(p) for p in files]
    assert rows[1] == {"file": str(files[1]), "missing": True}
    assert [r["text"][0]["s"] for k, r in enumerate(rows) if k != 1] == [
        "f_0.png",
        "f_2.png",
        "f_3.png",
    ]


def test_missing_vision_rows_count_as_no_text_and_warn(
    tmp_path: Path, r1_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 40
    frames = [(k, tmp_path / f"f_{k}.png") for k in range(n)]
    dropped = {3, 9, 17}

    def rows(helper: Path, files: list[Path], work: Path, **_: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in files:
            k = int(p.stem.split("_")[1])
            if k in dropped:
                out.append({"file": str(p), "missing": True})
            else:
                box = [10.0, 20.0 + k, 50.0, 12.0]
                out.append({"file": str(p), "w": 270, "h": 480, "text": [{"s": "x", "box": box}]})
        return out

    monkeypatch.setattr(text_mod, "find_vision_helper", lambda config: (tmp_path / "h", ""))
    monkeypatch.setattr(text_mod, "run_vision", rows)
    monkeypatch.setattr(media, "extract_every", lambda facts, **_: frames)
    warnings: list[str] = []
    samples, reason = measure._ocr(
        None,  # type: ignore[arg-type]
        r1_config,
        None,
        (0, 0, 270, 480),
        tmp_path,
        np.arange(n, dtype=float) / 4.0,
        measure._Clock(None, None),
        warnings,
    )
    assert reason == "" and len(samples) == n
    for s in samples:
        k = s["frame"]
        if k in dropped:
            assert s["text"] == []
        else:
            assert s["text"][0]["box"][1] == 20.0 + k, "a row must stay with its own frame"
    assert any("read 37 of 40 frames" in w for w in warnings), warnings
    warnings.clear()
    dropped.clear()
    dropped.add(5)
    measure._ocr(
        None,  # type: ignore[arg-type]
        r1_config,
        None,
        (0, 0, 270, 480),
        tmp_path,
        np.arange(n, dtype=float) / 4.0,
        measure._Clock(None, None),
        warnings,
    )
    assert warnings == [], "1 of 40 (2.5%) is under the 5% warning line"


def test_helper_builds_that_start_together_do_not_take_each_others_files(
    r1_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three analyses on a fresh cache each build the helper; all three must get it.

    They used to share one build folder, so the first to finish deleted the
    sources and moved the binary the others were still making, and those calls
    failed with a missing-file error.
    """
    started = threading.Barrier(3)

    def fake_swiftc(argv: list[str], **kwargs: Any) -> Any:
        started.wait(timeout=10)
        source, out = Path(argv[2]), Path(argv[4])
        assert source.is_file()
        time.sleep(0.05)
        out.write_bytes(b"#!/bin/sh\n")
        out.chmod(out.stat().st_mode | stat.S_IXUSR)

        class Done:
            returncode = 0
            stderr = ""

        return Done()

    monkeypatch.setattr(text_mod, "DISABLED_REASON", None)
    monkeypatch.setattr(text_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(text_mod.shutil, "which", lambda name: "/usr/bin/swiftc")
    monkeypatch.setattr(text_mod, "os_build", lambda: "test-build")
    monkeypatch.setattr(text_mod.subprocess, "run", fake_swiftc)
    results: list[Any] = []

    def build() -> None:
        try:
            results.append(text_mod.find_vision_helper(r1_config))
        except BaseException as exc:  # the old code raised FileNotFoundError here
            results.append(exc)

    threads = [threading.Thread(target=build) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert len(results) == 3
    for item in results:
        assert not isinstance(item, BaseException), item
        helper, reason = item
        assert reason == "" and helper is not None and helper.is_file()
    leftovers = [p.name for p in results[0][0].parent.iterdir() if p.name.endswith(".build")]
    assert leftovers == []


def test_a_failed_helper_build_names_no_path() -> None:
    stderr = (
        "/var/cache/cutscene/reference/vision0a1b.build/vision_ocr.swift:"
        "41:9: error: cannot find 'VNThing' in scope\n"
        "        VNThing()\n"
        "        ^~~~~~~\n"
    )
    msg = text_mod.build_error(stderr)
    assert msg == "line 41: error: cannot find 'VNThing' in scope"
    assert "/" not in msg and len(msg) <= 120
    assert text_mod.build_error("") == "no output"
    assert text_mod.without_paths("cannot read list ~/x/work/frames.txt") == (
        "cannot read list frames.txt"
    )
    assert text_mod.without_paths("and/or 3/4") == "and/or 3/4"


def test_a_degenerate_zoom_fit_is_unknown() -> None:
    fit = {"inliers": 60, "inlier_ratio": 0.6, "rot_deg": 0.0}
    assert zoom.classify_scale({**fit, "scale": 0.0}) == ("unknown", 0.0)
    assert zoom.classify_scale({**fit, "scale": 9.0}) == ("unknown", 0.0)
    assert zoom.classify_scale({**fit, "scale": float("nan")}) == ("unknown", 0.0)
    assert zoom.classify_scale({**fit, "scale": 1.1})[0] == "punch_in"
    assert zoom.classify_scale({**fit, "scale": 0.9})[0] == "punch_out"


def test_a_file_named_like_a_host_is_analyzed_as_a_file(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    src = fx.ladder_clip(r1_media, 2.0)
    named = r1_media / "www.reel.mp4"
    named.write_bytes(src.read_bytes())
    assert not measure._looks_like_url("www.reel.mp4", r1_config)
    assert measure._looks_like_url("www.reel.mp4")
    assert measure._looks_like_url("www.example.com/reel.mp4", r1_config)
    assert measure._looks_like_url("pin.it/abc", r1_config)
    assert measure._looks_like_url("https://www.reel.mp4", r1_config)
    ctx = ToolContext.create(r1_config, surface="test")
    env = call_tool("reference_analyze", {"video": "www.reel.mp4"}, ctx)
    assert env.status == "ok", env.to_compact_dict()
    env = call_tool("reference_analyze", {"video": "www.example.com/reel.mp4"}, ctx)
    assert env.status == "refused" and env.error is not None
    assert env.error.code == "use_file"

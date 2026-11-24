"""Tests for cutscene.core.beats (module M3): the beat tracker, its cache, the click track and the tool."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from cutscene.config import Config, explicit_config
from cutscene.core import beats as B
from cutscene.core import ffmpeg as ff
from cutscene.core.loudness import decode_mono
from cutscene.errors import InvalidInput, NotFound, ToolError
from cutscene.schemas.audio import BeatGrid, LoudSection
from cutscene.schemas.tools import BeatGridOutput
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

BEAT_GRID_BUDGET = 350


@pytest.fixture
def config(synth_set, tmp_path: Path) -> Config:  # type: ignore[no-untyped-def]
    """The generated set as the footage root, with a cache of its own per test."""
    return explicit_config(
        [synth_set.root],
        tmp_path / "out",
        base_dir=synth_set.root,
        cache_dir=tmp_path / "cache",
        env={},
    )


def test_generated_music_reads_120_bpm(synth_set, config: Config) -> None:  # type: ignore[no-untyped-def]
    grid = B.beat_grid(synth_set.path("music"), config=config, click=False)
    assert abs(grid.bpm - 120.0) <= 1.0
    assert abs(grid.first_beat_s - 0.1) <= 0.020
    assert abs(grid.period_s - 0.5) <= 0.005
    truth = B.load_beats(synth_set.path("beats"))
    assert len(grid.beats) == len(truth.beats)
    for want in truth.beats:
        assert float(np.min(np.abs(np.asarray(grid.beats) - want))) <= 0.020
    assert len(grid.downbeats) == len(truth.downbeats)
    for got, want in zip(grid.downbeats, truth.downbeats, strict=True):
        assert abs(got - want) <= 0.020
    assert grid.snapped
    assert grid.confidence is not None and grid.confidence >= 0.9
    assert grid.source == "audio/music.wav"
    assert abs(grid.duration_s - 8.0) < 0.01
    assert len(grid.summary.splitlines()) <= B.SUMMARY_LINES


def test_librosa_agrees_within_one_bpm(synth_set, config: Config) -> None:  # type: ignore[no-untyped-def]
    librosa = pytest.importorskip("librosa")
    ours = B.beat_grid(synth_set.path("music"), config=config, click=False)
    y = decode_mono(synth_set.path("music"), sample_rate=22050)
    # librosa's own tempo value is quantized to its tempogram lags (117.5 or 123.0 near 120
    # BPM at the default hop), so the oracle is the slope of a line through its beat times.
    _, beats = librosa.beat.beat_track(y=y.astype(np.float32), sr=22050, units="time")
    times = np.asarray(beats, dtype=np.float64)
    assert times.size >= 8
    slope = float(np.polyfit(np.arange(times.size), times, 1)[0])
    theirs = 60.0 / slope
    assert abs(ours.bpm - theirs) <= 1.0


def test_snap_settings(synth_set, config: Config) -> None:  # type: ignore[no-untyped-def]
    raw = B.beat_grid(synth_set.path("music"), config=config, snap=False, click=False)
    assert not raw.snapped
    assert abs(raw.bpm - 120.0) <= 1.0
    forced = B.beat_grid(synth_set.path("music"), config=config, snap=True, click=False)
    assert forced.snapped
    steps = np.diff(forced.beats)
    assert float(steps.max() - steps.min()) < 0.001


def test_second_call_comes_from_the_cache(synth_set, config: Config) -> None:  # type: ignore[no-untyped-def]
    first, grid_path, click_path, cached = B.beat_grid_entry(synth_set.path("music"), config=config)
    assert not cached
    assert grid_path.is_file() and grid_path.parent.name == "beats"
    assert len(grid_path.stem) == 16
    assert click_path is not None and click_path.is_file()
    started = time.perf_counter()
    second, grid_path2, click_path2, cached2 = B.beat_grid_entry(
        synth_set.path("music"), config=config
    )
    assert time.perf_counter() - started < 1.0
    assert cached2
    assert grid_path2 == grid_path and click_path2 == click_path
    assert second == first
    keyed = json.loads(grid_path.with_name(grid_path.stem + ".key.json").read_text())
    assert keyed["version"] == B.MODULE_CACHE_VERSION
    assert keyed["sha256"] == first.sha256
    _, grid_path3, _, cached3 = B.beat_grid_entry(
        synth_set.path("music"), config=config, snap=False, click=False
    )
    assert not cached3 and grid_path3 != grid_path


def test_stale_cache_entry_is_not_trusted(synth_set, config: Config) -> None:  # type: ignore[no-untyped-def]
    _, grid_path, _, _ = B.beat_grid_entry(synth_set.path("music"), config=config, click=False)
    key_path = grid_path.with_name(grid_path.stem + ".key.json")
    key_path.write_text(json.dumps({"sha256": "0" * 64}))
    _, _, _, cached = B.beat_grid_entry(synth_set.path("music"), config=config, click=False)
    assert not cached


def test_click_track_has_a_tone_on_every_beat(synth_set, config: Config, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    grid = B.beat_grid(synth_set.path("music"), config=config, click=False)
    out = B.write_click(synth_set.path("music"), grid, tmp_path / "click.wav")
    x = decode_mono(out, sample_rate=44100).astype(np.float64)
    assert abs(len(x) / 44100 - 8.0) < 0.01
    t = np.arange(int(0.03 * 44100)) / 44100
    ref = np.sin(2 * np.pi * 1500 * t)
    on = [abs(float(np.dot(x[int(b * 44100) : int(b * 44100) + len(t)], ref))) for b in grid.beats]
    mid = [
        abs(float(np.dot(x[int((b + 0.25) * 44100) : int((b + 0.25) * 44100) + len(t)], ref)))
        for b in grid.beats[:-1]
    ]
    assert min(on[i] for i in range(len(on)) if grid.beats[i] not in grid.downbeats) > 5 * max(mid)
    m4a = B.write_click(synth_set.path("music"), grid, tmp_path / "click.m4a")
    assert m4a.stat().st_size > 0
    assert abs(len(decode_mono(m4a, sample_rate=44100)) / 44100 - 8.0) < 0.05


def test_load_beats_reads_the_fixture_and_refuses_others(synth_set, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    grid = B.load_beats(synth_set.path("beats"))
    assert grid.bpm == 120.0 and len(grid.beats) == 16
    with pytest.raises(NotFound):
        B.load_beats(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "beats/1", "source": "x"}))
    with pytest.raises(InvalidInput):
        B.load_beats(bad)


def test_summary_stays_within_ten_lines() -> None:
    sections = [LoudSection(start=10.0 * i, end=10.0 * i + 8.0, rms_db=-9.0 - i) for i in range(12)]
    beats = [round(0.5 * k, 3) for k in range(260)]
    grid = BeatGrid(
        source="track.wav",
        duration_s=130.0,
        bpm=120.0,
        first_beat_s=0.0,
        period_s=0.5,
        beats=beats,
        downbeats=beats[::4],
        snapped=True,
        loud_sections=sections,
    )
    text = B.summarize(grid)
    lines = text.splitlines()
    assert len(lines) == B.SUMMARY_LINES
    assert lines[0].startswith("120 BPM")
    assert "beat k is at 0.000 + k * 0.50000 s" in lines[1]
    assert lines[-1] == "7 more loud sections are in the beats file."
    loose = grid.model_copy(
        update={"snapped": False, "confidence": 0.42, "downbeats": [], "loud_sections": []}
    )
    text = B.summarize(loose)
    assert "regularity 0.42" in text and "not marked" in text


def test_silence_and_short_tracks_have_no_beats(synth_set, config: Config, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ToolError) as info:
        B.beat_grid(synth_set.path("silent"), config=config, click=False)
    assert info.value.code == "no_beats"
    short = tmp_path / "out" / "short.wav"
    short.parent.mkdir(parents=True, exist_ok=True)
    ff.run_ffmpeg(["-y", "-f", "lavfi", "-i", "sine=f=440:d=0.05", str(short)])
    with pytest.raises(ToolError) as info:
        B.beat_grid(short, config=config, click=False)
    assert info.value.code == "no_beats"
    with pytest.raises(NotFound):
        B.beat_grid(tmp_path / "nope.wav", config=config)


def test_slow_kicks_do_not_read_at_double_tempo(config: Config, tmp_path: Path) -> None:
    """One kick per beat at 70 BPM and nothing between: the grid must not put every other beat on silence."""
    sr = 22050
    seconds = 30.0
    y = np.zeros(int(seconds * sr))
    truth = 0.2 + np.arange(0, 35) * 60.0 / 70.0
    truth = truth[truth < seconds - 0.1]
    for i, t in enumerate(truth):
        a = int(round(t * sr))
        seg = np.arange(min(len(y) - a, int(0.08 * sr))) / sr
        amp = 0.9 if i % 4 == 0 else 0.5
        y[a : a + len(seg)] += amp * np.exp(-seg / 0.02) * np.sin(2 * np.pi * 80 * seg)
    (tmp_path / "out").mkdir()
    path = tmp_path / "out" / "slow_kicks.wav"
    ff.run_ffmpeg(
        ["-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", str(path)],
        stdin=y.astype(np.float32).tobytes(),
    )
    grid = B.beat_grid(path, config=config, click=False)
    assert abs(grid.bpm - 70.0) <= 1.0, grid.bpm
    assert len(grid.beats) == len(truth)


def test_tempo_in_the_file_name_is_a_hint(tmp_path: Path) -> None:
    path = tmp_path / "loop (95 BPM F minor).wav"
    path.write_bytes(b"")
    assert B._bpm_hint(path) == 95.0
    assert B._bpm_hint(tmp_path / "no tempo here.wav") is None


def test_fingerprint_comes_from_probe_when_it_is_installed(  # type: ignore[no-untyped-def]
    synth_set, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def file_fingerprint(path: Path, config: Config | None = None) -> tuple[str, str]:
        calls.append(path)
        return "ab" * 32, "full"

    fake = types.ModuleType("cutscene.core.probe")
    fake.file_fingerprint = file_fingerprint  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutscene.core.probe", fake)
    grid = B.beat_grid(synth_set.path("music"), config=config, click=False)
    assert grid.sha256 == "ab" * 32
    assert calls == [synth_set.path("music").resolve()]


def test_fingerprint_without_probe_hashes_the_file(  # type: ignore[no-untyped-def]
    synth_set, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.core.probe", None)
    grid = B.beat_grid(synth_set.path("music"), config=config, click=False)
    assert grid.sha256 == hashlib.sha256(synth_set.path("music").read_bytes()).hexdigest()


# ---------------------------------------------------------------- the tool


def test_tool_result_and_budget(tool_ctx: ToolContext) -> None:
    envelope = call_tool("beat_grid", {"track": "audio/music.wav"}, tool_ctx)
    assert envelope.status == "ok", envelope.error
    result = envelope.result_as(BeatGridOutput)
    assert abs(result.bpm - 120.0) <= 1.0
    assert result.beat_count == 16
    assert abs(result.bar_length_s - 4 * result.period_s) < 0.001
    assert result.click is not None and result.click.endswith(".click.m4a")
    grid = B.load_beats(Path(tool_ctx.config.base_dir) / result.beats)
    assert grid.beats[0] == result.first_beat_s
    assert not result.cached
    tokens = json_tokens(envelope.to_compact_dict())
    assert tokens <= BEAT_GRID_BUDGET, tokens
    again = call_tool("beat_grid", {"track": "audio/music.wav"}, tool_ctx)
    assert again.status == "ok" and again.result_as(BeatGridOutput).cached


def test_tool_error_statuses(tool_ctx: ToolContext, tmp_path: Path) -> None:
    missing = call_tool("beat_grid", {"track": "audio/nope.wav"}, tool_ctx)
    assert missing.status == "error" and missing.error is not None
    assert missing.error.code == "not_found"
    outside = call_tool("beat_grid", {"track": str(Path(sys.prefix) / "pyvenv.cfg")}, tool_ctx)
    assert outside.status == "refused"
    silent = call_tool("beat_grid", {"track": "clips/silent.mov"}, tool_ctx)
    assert silent.status == "error" and silent.error is not None
    assert silent.error.code == "no_beats"
    assert tool_ctx.config.output_root is not None
    video = Path(tool_ctx.config.output_root) / "picture_only.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    ff.run_ffmpeg(
        ["-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=0.5", "-c:v", "libx264", str(video)]
    )
    no_audio = call_tool("beat_grid", {"track": str(video)}, tool_ctx)
    assert no_audio.status == "error" and no_audio.error is not None
    assert no_audio.error.code == "no_audio"
    bad_input = call_tool("beat_grid", {"track": 5}, tool_ctx)
    assert bad_input.status == "error" and bad_input.error is not None
    assert bad_input.error.code == "invalid_input"


def test_tool_through_the_cli(run_cli, synth_set, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "cutscene.toml"
    cfg.write_text(
        f'[roots]\nfootage = ["{synth_set.root.as_posix()}"]\noutput = "{(tmp_path / "out").as_posix()}"\n'
        f'[cache]\ndir = "{(tmp_path / "cache").as_posix()}"\n'
    )
    proc = run_cli(
        ["beats", str(synth_set.path("music")), "--config", str(cfg)], cwd=synth_set.root
    )
    assert proc.returncode == 0, proc.stderr
    envelope = json.loads(proc.stdout)
    assert envelope["status"] == "ok"
    assert abs(envelope["result"]["bpm"] - 120.0) <= 1.0

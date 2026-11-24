"""Tests for cutscene.core.audio (M7): the audio graph, its stems and the master.

The plan comes from a small stand-in for M5's ``build_plan`` (frames from
``edl.layout``), and the loudness meter is M3's ``measure_loudness`` when that
module is installed, else a stand-in that reads ffmpeg's ``ebur128`` summary.
Every file is generated: the synth set, plus sound effects made with lavfi.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import types
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cutscene import errors
from cutscene.config import Config, explicit_config
from cutscene.core import audio as A
from cutscene.core import edl as E
from cutscene.core import ffmpeg as ff
from cutscene.schemas.audio import LoudnessReport
from cutscene.schemas.media import AudioInfo, MediaInfo
from cutscene.schemas.pack import AssetEntry, Pack, PackBundle
from cutscene.schemas.render import (
    AudioResult,
    PlacedCutaway,
    PlannedRendition,
    PlannedSegment,
    RenderPlan,
)

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]
SR = A.SAMPLE_RATE


# ---------------------------------------------------------------- stand-ins


def _ebur128(path: Path) -> LoudnessReport:
    """Integrated loudness, range and true peak from ffmpeg's ebur128 summary."""
    res = ff.run_ffmpeg(
        ["-i", str(path), "-af", "ebur128=peak=true+sample", "-f", "null", "-"], quiet=False
    )
    text = res.stderr[res.stderr.rfind("Summary:") :]

    def grab(label: str) -> float | None:
        m = re.search(rf"{label}:\s+(-?[0-9.]+|-inf)", text)
        if not m or m.group(1) == "-inf":
            return None
        return float(m.group(1))

    peak = grab("Peak")
    samples = _read(path)
    silent = not bool(np.any(samples))
    tp_match = re.search(r"True peak:\s+Peak:\s+(-?[0-9.]+|-inf)", text)
    sp_match = re.search(r"Sample peak:\s+Peak:\s+(-?[0-9.]+|-inf)", text)
    tp = float(tp_match.group(1)) if tp_match and tp_match.group(1) != "-inf" else peak
    sp = float(sp_match.group(1)) if sp_match and sp_match.group(1) != "-inf" else None
    integrated = grab("I")
    return LoudnessReport(
        path=str(path),
        duration_s=len(samples) / SR,
        integrated_lufs=None if silent or integrated is None or integrated <= -70 else integrated,
        loudness_range_lu=None if silent else grab("LRA"),
        true_peak_db=None if silent else tp,
        sample_peak_db=None if silent else sp,
        digital_silence=silent,
    )


@pytest.fixture(scope="module", autouse=True)
def loudness_meter() -> Iterator[None]:
    """Use M3's meter when it is installed; otherwise install a stand-in module for this file."""
    if importlib.util.find_spec("cutscene.core.loudness") is not None:
        yield
        return
    fake = types.ModuleType("cutscene.core.loudness")
    fake.measure_loudness = _ebur128  # type: ignore[attr-defined]
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "cutscene.core.loudness", fake)
        yield


def high_band_energy(
    samples: np.ndarray, sample_rate: int, *, frame_s: float = 0.005
) -> np.ndarray:
    """Energy above 6 kHz per frame, in dB: M3's function when installed, else this one."""
    try:
        from cutscene.core.loudness import high_band_energy as real

        return np.asarray(real(samples, sample_rate, frame_s=frame_s, above_hz=6000.0))
    except (ImportError, AttributeError):
        pass
    spectrum = np.fft.rfft(samples.astype(np.float64))
    spectrum[np.fft.rfftfreq(len(samples), 1.0 / sample_rate) < 6000.0] = 0.0
    high = np.fft.irfft(spectrum, n=len(samples))
    frame = int(sample_rate * frame_s)
    count = len(high) // frame
    energy = (high[: count * frame].reshape(count, frame) ** 2).mean(axis=1)
    return np.asarray(10.0 * np.log10(np.maximum(energy, 1e-14)))


def _read(path: Path) -> np.ndarray:
    res = ff.run_ffmpeg(["-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1"])
    return np.frombuffer(res.stdout, dtype="<f4").reshape(-1, 2)


def _probe_fps(path: Path) -> Fraction | None:
    data = ff.run_ffprobe_json(["-show_entries", "stream=codec_type,avg_frame_rate", str(path)])
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            return E.parse_fps(s["avg_frame_rate"])
    return None


def make_plan(edl: E.Edl, config: Config) -> RenderPlan:
    """The parts of M5's plan the mixer reads: frames per segment, source frames, beats."""
    lay = E.layout(edl)
    segments = []
    for span, seg in zip(lay.spans, edl.video, strict=True):
        kw: dict[str, Any] = {}
        if isinstance(seg, (E.ClipSegment, E.StillSegment)):
            kw["source_id"] = seg.source
        if isinstance(seg, E.ClipSegment):
            fps = _probe_fps(config.resolve_read(edl.sources[seg.source].path))
            assert fps is not None
            kw["source_fps"] = E.format_fps(fps)
            kw["source_in_frame"] = E.snap_source_frame(seg.in_, fps)
            kw["audio_bus"] = E.clip_audio_bus(seg)
        segments.append(
            PlannedSegment(
                index=span.index,
                id=span.id,
                kind=span.kind,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                start_s=span.start_s,
                end_s=span.end_s,
                **kw,
            )
        )
    beats: list[float] = []
    if edl.audio.music is not None and edl.audio.music.file == "audio/music.wav":
        grid = json.loads((config.footage_roots[0] / "fixtures" / "music.beats.json").read_text())
        beats = E.timeline_beats(
            grid["beats"],
            music_in=edl.audio.music.in_,
            music_start=float(edl.audio.music.start)
            if isinstance(edl.audio.music.start, (int, float))
            else 0.0,
            duration_s=lay.duration_s,
        )
    return RenderPlan(
        edl_sha256=E.edl_sha256(edl),
        draft=False,
        scale=1.0,
        fps=edl.timeline.fps,
        total_frames=lay.total_frames,
        duration_s=lay.duration_s,
        cut_frames=list(lay.cut_frames),
        segments=segments,
        renditions=[
            PlannedRendition(
                id="master",
                width=edl.timeline.width,
                height=edl.timeline.height,
                reframe="crop_master",
                path="out/edit_master.mp4",
            )
        ],
        beats_s=beats,
    )


# ---------------------------------------------------------------- fixtures and helpers


@pytest.fixture(scope="module")
def sfx_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Sound effects made with lavfi: a tick whose peak is 0.18 s into the file, and a loud thump."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not on PATH")
    root = tmp_path_factory.mktemp("sfx")
    # A 1.5 kHz tone that starts at 0.18 s at full level and decays over about 40 ms.
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(gte(t\\,0.18)\\,0.8*exp(-(t-0.18)*60)*sin(2*PI*1500*(t-0.18)+PI/2)\\,0):s=48000:d=0.5",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(root / "tick.wav"),
        ]
    )
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(lt(t\\,0.004)\\,0.99\\,0.99*exp(-(t-0.004)*30)*sin(2*PI*90*t)):s=48000:d=0.3",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(root / "thump.wav"),
        ]
    )
    return root


@pytest.fixture(scope="module")
def cfg(synth_set: Any, sfx_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Config:
    root = tmp_path_factory.mktemp("audio")
    return explicit_config(
        [synth_set.root, sfx_dir],
        root / "out",
        base_dir=synth_set.root,
        cache_dir=root / "cache",
        env={},
    )


def load_example(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REPO / "examples" / "edl" / f"{name}.json").read_text())
    return data


def talking_head() -> dict[str, Any]:
    return load_example("talking_head")


def mix(
    data: dict[str, Any],
    cfg: Config,
    tmp_path: Path,
    *,
    name: str = "run",
    pack: PackBundle | None = None,
    media: dict[str, MediaInfo] | None = None,
    cutaways: tuple[PlacedCutaway, ...] = (),
) -> tuple[E.Edl, RenderPlan, AudioResult]:
    edl = E.load_edl(data)
    plan = make_plan(edl, cfg)
    assert cfg.output_root is not None
    out = cfg.output_root / f"{tmp_path.name}_{name}"
    work = cfg.cache_dir / "render" / f"{tmp_path.name}_{name}"
    result = A.render_audio(
        edl,
        plan,
        config=cfg,
        pack=pack,
        media=media or {},
        work_dir=work,
        out_dir=out,
        cutaways=cutaways,
    )
    assert not (work / "audio").exists(), "work files are deleted on success"
    return edl, plan, result


def stem(result: AudioResult, bus: str) -> Path:
    return Path(next(s.path for s in result.stems if s.bus == bus))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms_db(x: np.ndarray) -> float:
    e = float(np.mean(x.astype(np.float64) ** 2))
    return 10 * math.log10(e) if e > 0 else -math.inf


def timeline_words(edl: E.Edl, synth_root: Path) -> list[tuple[float, float]]:
    """Each fixture word that is heard, as (start, end) on the output timeline."""
    fixture = json.loads((synth_root / "fixtures" / "talk.words.json").read_text())
    lay = E.layout(edl)
    out = []
    for span, seg in zip(lay.spans, edl.video, strict=True):
        if not isinstance(seg, E.ClipSegment) or seg.source != "talk":
            continue
        for s in fixture["segments"]:
            for w in s["words"]:
                a = E.source_to_output(seg, span.start_s, w["start"])
                b = E.source_to_output(seg, span.start_s, w["end"] - 0.001)
                if a is not None and b is not None:
                    out.append((a, b))
    return out


@pytest.fixture(scope="module")
def plain(
    cfg: Config, tmp_path_factory: pytest.TempPathFactory
) -> tuple[E.Edl, RenderPlan, AudioResult]:
    """The talking_head example mixed once for the tests that only read it."""
    return mix(talking_head(), cfg, tmp_path_factory.mktemp("plain"))


# ---------------------------------------------------------------- the contract's tests


def test_talking_head_mix_meets_the_master(
    plain: tuple[E.Edl, RenderPlan, AudioResult],
) -> None:
    edl, plan, result = plain
    n = A.timeline_samples(plan.total_frames, E.parse_fps(plan.fps))
    assert n == round(plan.total_frames * SR / E.parse_fps(plan.fps))
    assert result.normalization == "linear"
    assert result.loudness.integrated_lufs is not None
    assert abs(result.loudness.integrated_lufs - (-14.0)) <= 0.5
    assert result.loudness.true_peak_db is not None and result.loudness.true_peak_db <= -1.0
    assert result.lra_target_lu is not None and result.lra_target_lu >= 7.0
    assert result.has_voice
    assert result.crossfades == 3  # v1|v2, v2|v3, v3|v4; v4 meets a card
    assert [s.bus for s in result.stems] == ["voice", "ambience", "music", "sfx", "mix"]
    for s in result.stems:
        samples = _read(Path(s.path))
        assert samples.shape == (n, 2), s.bus
        assert s.sha256 == sha(Path(s.path))
        assert s.duration_s == pytest.approx(n / SR)
    assert {s.bus: s.silent for s in result.stems} == {
        "voice": False,
        "ambience": True,
        "music": False,
        "sfx": True,
        "mix": False,
    }
    assert result.duration_s == pytest.approx(n / SR)
    assert result.mix == str(stem(result, "mix"))


def test_music_sits_under_the_voice_during_speech(
    plain: tuple[E.Edl, RenderPlan, AudioResult], synth_set: Any
) -> None:
    edl, _plan, result = plain
    voice = _read(stem(result, "voice"))
    music = _read(stem(result, "music"))
    spoken = timeline_words(edl, synth_set.root)
    assert len(spoken) == 14
    for a, b in spoken:
        lo, hi = round(a * SR), round(b * SR)
        gap = rms_db(voice[lo:hi]) - rms_db(music[lo:hi])
        assert gap >= 10.0, f"word at {a:.2f} s: music only {gap:.1f} dB under the voice"
    # The music_under_voice check's own statistic: M3's short_term_rms (400 ms windows,
    # 100 ms hop) at every window centered inside one of M3's speech regions.
    try:
        from cutscene.core.loudness import short_term_rms, speech_regions
    except ImportError:
        return
    regions = speech_regions(voice.mean(axis=1), SR)
    assert regions
    v_st = short_term_rms(voice.mean(axis=1), SR)
    m_st = short_term_rms(music.mean(axis=1), SR)
    windows = [h for a, b in regions for h in range(math.ceil(a / 0.1), math.floor(b / 0.1) + 1)]
    assert windows
    for h in windows:
        assert v_st[h] - m_st[h] >= 10.0, f"window at {h / 10:.1f} s"


def test_ducked_music_comes_back_after_speech(
    cfg: Config, tmp_path: Path, plain: tuple[E.Edl, RenderPlan, AudioResult], synth_set: Any
) -> None:
    """Against the same bed without ducking: lower under every word, level over the end card."""
    edl, _plan, ducked = plain
    data = talking_head()
    data["audio"]["music"]["duck"] = None
    _, _, flat = mix(data, cfg, tmp_path)
    down = _read(stem(ducked, "music"))
    level = _read(stem(flat, "music"))
    for a, b in timeline_words(edl, synth_set.root):
        lo, hi = round(a * SR), round(b * SR)
        assert rms_db(level[lo:hi]) - rms_db(down[lo:hi]) > 1.0, a
    card = E.layout(edl).span("v5")
    lo, hi = round((card.start_s + 0.6) * SR), round(card.end_s * SR)
    assert abs(rms_db(level[lo:hi]) - rms_db(down[lo:hi])) < 0.5


def _click_edl() -> dict[str, Any]:
    """Two voice clips whose cut lands inside a word on both sides, with no music."""
    data = talking_head()
    data["video"] = [
        {"id": "a", "kind": "clip", "source": "talk", "in": 0.2, "out": 0.4},
        {"id": "b", "kind": "clip", "source": "talk", "in": 1.1333, "out": 1.4333},
    ]
    data["transitions"] = []
    data["overlays"] = []
    data["captions"] = None
    data["renditions"] = []
    data["audio"] = {"voice": {"denoise_db": 0, "crossfade_ms": 20}}
    return data


def test_join_between_voice_clips_has_no_high_band_spike(cfg: Config, tmp_path: Path) -> None:
    edl, plan, result = mix(_click_edl(), cfg, tmp_path)
    cut_s = E.layout(edl).cut_times[1]
    cut = round(cut_s * SR)
    frame = round(0.005 * SR)

    def spike(signal: np.ndarray) -> float:
        hb = np.maximum(high_band_energy(signal, SR, frame_s=0.005), -120.0)
        k = cut // frame
        near = float(hb[k - 1 : k + 2].max())
        either = float(max(hb[k - 10 - 1 : k - 10 + 2].max(), hb[k + 10 - 1 : k + 10 + 2].max()))
        return near - either

    for bus in ("voice", "mix"):
        mono = _read(stem(result, bus)).mean(axis=1)
        assert spike(mono) <= 12.0, bus

    # The same cut as a butt splice does click, so the measurement can see one.
    talk = _read(cfg.resolve_read("clips/talk.mp4")).mean(axis=1)
    lay = E.layout(edl)
    a_len = round(lay.spans[0].end_s * SR)
    b_in = round(Fraction(34, 30) * SR)  # 1.1333 s snaps to source frame 34 at 30 fps
    butt = np.concatenate(
        [talk[round(0.2 * SR) : round(0.2 * SR) + a_len], talk[b_in : b_in + round(0.3 * SR)]]
    )
    assert spike(butt) > 12.0
    assert result.crossfades == 1
    _ = plan, frame


def test_silent_clip_on_the_voice_bus_gives_a_silent_voice_stem(
    cfg: Config, tmp_path: Path
) -> None:
    data = talking_head()
    data["sources"] = {"silent": {"path": "clips/silent.mov"}}
    data["video"] = [
        {"id": "s1", "kind": "clip", "source": "silent", "in": 0.2, "out": 2.5, "audio": "voice"}
    ]
    data["transitions"] = []
    data["overlays"] = []
    data["captions"] = None
    edl, _plan, result = mix(data, cfg, tmp_path)
    voice = next(s for s in result.stems if s.bus == "voice")
    assert voice.silent
    assert not np.any(_read(Path(voice.path)))
    assert result.has_voice
    # The music has nothing to duck under, so it plays at one level and is mastered on its own.
    assert result.loudness.integrated_lufs is not None
    assert abs(result.loudness.integrated_lufs + 14.0) <= 0.5


def test_silent_source_known_from_probe_is_skipped(cfg: Config, tmp_path: Path) -> None:
    """A source that probe says has no audio stream feeds nothing and is not probed again."""
    data = _click_edl()
    data["audio"]["music"] = {"file": "audio/music.wav", "in": 0.1}
    media = {
        "talk": MediaInfo(path="clips/talk.mp4", kind="video", size_bytes=1, container="mov"),
    }
    _edl, _plan, result = mix(data, cfg, tmp_path, media=media)
    assert not result.has_voice
    assert next(s for s in result.stems if s.bus == "voice").silent


def test_sfx_hit_lands_on_its_anchor(cfg: Config, tmp_path: Path) -> None:
    data = talking_head()
    data["audio"]["sfx"] = [{"file": str(_sfx(cfg, "tick.wav")), "at": "cut:2", "hit_s": 0.18}]
    edl, _plan, result = mix(data, cfg, tmp_path)
    anchor = E.layout(edl).cut_times[2]
    sfx = _read(stem(result, "sfx"))[:, 0]
    peak = int(np.argmax(np.abs(sfx)))
    assert abs(peak / SR - anchor) <= 0.005
    # Default gain is -6 dB.
    source_peak = float(np.abs(_read(_sfx(cfg, "tick.wav"))).max())
    assert float(np.abs(sfx).max()) == pytest.approx(source_peak * 10 ** (-6 / 20), rel=0.02)


def test_sfx_takes_hit_point_and_gain_from_the_pack_manifest(
    cfg: Config, tmp_path: Path, sfx_dir: Path
) -> None:
    pack = PackBundle(
        root=sfx_dir,
        pack=Pack.model_validate({"schema": "pack/1", "name": "test-pack", "version": "1"}),
        assets=[
            AssetEntry(
                path="tick.wav",
                sha256=sha(sfx_dir / "tick.wav"),
                role="sfx",
                license="CC0-1.0",
                source="Generated by the test.",
                hit_s=0.18,
                start_gain_db=-12.0,
            )
        ],
    )
    data = talking_head()
    data["pack"] = "test-pack"
    data["audio"]["sfx"] = [{"file": "pack:tick.wav", "at": "caption:1"}]
    edl, _plan, result = mix(data, cfg, tmp_path, pack=pack)
    sfx = _read(stem(result, "sfx"))[:, 0]
    peak = int(np.argmax(np.abs(sfx)))
    assert abs(peak / SR - 1.05) <= 0.005  # caption:1 starts at 1.05 s
    source_peak = float(np.abs(_read(sfx_dir / "tick.wav")).max())
    assert float(np.abs(sfx).max()) == pytest.approx(source_peak * 10 ** (-12 / 20), rel=0.02)
    _ = edl


def test_changing_only_music_gain_keeps_the_voice_stem(
    cfg: Config, tmp_path: Path, plain: tuple[E.Edl, RenderPlan, AudioResult]
) -> None:
    second = copy.deepcopy(talking_head())
    second["audio"]["music"]["gain_db"] = -3
    a = plain[2]
    _, _, b = mix(second, cfg, tmp_path, name="b")
    assert sha(stem(a, "voice")) == sha(stem(b, "voice"))
    assert sha(stem(a, "music")) != sha(stem(b, "music"))


# ---------------------------------------------------------------- more behavior


def test_same_edit_gives_the_same_bytes(cfg: Config, tmp_path: Path) -> None:
    data = _click_edl()
    data["audio"]["music"] = {
        "file": "audio/music.wav",
        "in": 0.1,
        "gain_db": -6,
        "duck": {"depth_db": 12},
    }
    _, _, a = mix(data, cfg, tmp_path, name="a")
    _, _, b = mix(data, cfg, tmp_path, name="b")
    assert [s.sha256 for s in a.stems] == [s.sha256 for s in b.stems]


def test_loud_peak_runs_the_limiter_and_stays_under_the_ceiling(
    cfg: Config, tmp_path: Path
) -> None:
    data = _click_edl()
    data["audio"]["sfx"] = [{"file": str(_sfx(cfg, "thump.wav")), "at": 0.25, "gain_db": 6}]
    _edl, _plan, result = mix(data, cfg, tmp_path)
    assert result.limiter
    assert result.loudness.true_peak_db is not None
    assert result.loudness.true_peak_db <= -1.0
    assert result.loudness.integrated_lufs is not None
    assert abs(result.loudness.integrated_lufs + 14.0) <= 0.5


def test_second_pass_that_is_not_linear_raises(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = A._Job._second_pass

    def dynamic(self: Any, *args: Any, **kwargs: Any) -> Any:
        out, loud = real(self, *args, **kwargs)
        loud.normalization = "dynamic"
        return out, loud

    monkeypatch.setattr(A._Job, "_second_pass", dynamic)
    with pytest.raises(errors.ToolError) as caught:
        mix(_click_edl(), cfg, tmp_path)
    assert caught.value.code == "loudnorm_not_linear"


def test_ceiling_with_no_room_for_the_target_is_master_unreachable(
    cfg: Config, tmp_path: Path
) -> None:
    """A -5 LUFS target under a -20 dBTP ceiling fails with a fix that passes when applied."""
    data = _click_edl()
    data["audio"]["master"] = {"lufs": -5, "true_peak_db": -20}
    with pytest.raises(errors.ToolError) as caught:
        mix(data, cfg, tmp_path, name="tight")
    assert caught.value.code == "master_unreachable"
    fix = caught.value.fix or ""
    found = re.search(r"audio\.master\.lufs: (-?[0-9.]+)", fix)
    assert found, fix
    data["audio"]["master"]["lufs"] = float(found.group(1))
    _, _, result = mix(data, cfg, tmp_path, name="loose")
    assert result.loudness.true_peak_db is not None and result.loudness.true_peak_db <= -20.0
    assert result.loudness.integrated_lufs is not None
    assert abs(result.loudness.integrated_lufs - float(found.group(1))) <= 0.5


def test_align_run_finds_a_flat_top_from_a_rounded_start() -> None:
    t = np.arange(400, dtype=np.float64)
    v = 0.9 * np.sin(2 * np.pi * t / 200.0)
    v = np.minimum(v, 0.8)
    run = np.flatnonzero(v[:200] >= 0.8)
    first, length = int(run[0]), len(run)
    for guess in range(first - 3, first + 4):
        assert A._align_run(v, guess, length) == first


def test_anchor_that_does_not_resolve_is_invalid_input(cfg: Config, tmp_path: Path) -> None:
    data = talking_head()
    data["audio"]["sfx"] = [{"file": str(_sfx(cfg, "tick.wav")), "at": "caption:9"}]
    with pytest.raises(errors.InvalidInput) as caught:
        mix(data, cfg, tmp_path)
    assert caught.value.details["path"] == "/audio/sfx/0/at"
    assert "caption" in (caught.value.fix or "")


def test_voice_file_starts_at_its_start(cfg: Config, tmp_path: Path) -> None:
    """ramp.json: the voice is a file placed at 0.5 s; the ramped clips send no sound."""
    edl, _plan, result = mix(load_example("ramp"), cfg, tmp_path)
    voice = _read(stem(result, "voice"))
    assert not np.any(voice[: round(0.5 * SR)])
    # speech.wav's first word starts at 0.3 s; played from 0.3 s it is heard at 0.5 s.
    first = int(np.flatnonzero(np.abs(voice[:, 0]) > 0.01)[0])
    assert abs(first / SR - 0.5) <= 0.01
    assert result.has_voice
    assert result.crossfades == 0
    assert abs((result.loudness.integrated_lufs or 0.0) + 14.0) <= 0.5
    _ = edl


def test_cutaway_sound_and_a_looped_bed_go_to_ambience(cfg: Config, tmp_path: Path) -> None:
    data = _click_edl()
    data["overlays"] = [
        {
            "kind": "clip",
            "source": "wide",
            "in": 1.0,
            "from": 0.05,
            "to": 0.25,
            "audio": "ambience",
            "gain_db": -6,
        }
    ]
    data["sources"]["wide"] = {"path": "clips/wide.mp4"}
    data["audio"]["ambience"] = [
        {"file": str(_sfx(cfg, "tick.wav")), "gain_db": -20, "loop": True, "fade_in": 0}
    ]
    edl, _plan, result = mix(data, cfg, tmp_path)
    amb = _read(stem(result, "ambience"))[:, 0]
    dur = E.layout(edl).duration_s
    # The tick loops every 0.5 s: its hit is heard at 0.18, 0.68, ...
    ticks = [t for t in (0.18, 0.68) if t < dur]
    for t in ticks:
        window = np.abs(amb[round((t - 0.01) * SR) : round((t + 0.01) * SR)])
        assert window.max() > 0.05
    # The cutaway's sound is there from 0.05 s to 0.25 s and not after it.
    assert np.any(amb[round(0.07 * SR) : round(0.15 * SR)])
    assert result.stems[1].bus == "ambience" and not result.stems[1].silent


def test_cutaways_from_the_renderer_are_used_when_given(cfg: Config, tmp_path: Path) -> None:
    data = _click_edl()
    data["sources"]["wide"] = {"path": "clips/wide.mp4"}
    given = (
        PlacedCutaway(
            ref="/overlays/0",
            source_id="wide",
            in_s=1.0,
            speed=0.5,
            x=0,
            y=0,
            w=2,
            h=2,
            start_frame=3,
            end_frame=9,
            audio="ambience",
        ),
    )
    _edl, _plan, result = mix(data, cfg, tmp_path, cutaways=given)
    amb = _read(stem(result, "ambience"))
    assert np.any(amb[round(0.12 * SR) : round(0.28 * SR)])
    assert not np.any(amb[round(0.32 * SR) :])


def test_silent_edit_is_not_normalized(cfg: Config, tmp_path: Path) -> None:
    data = _click_edl()
    data["sources"] = {"silent": {"path": "clips/silent.mov"}}
    for seg in data["video"]:
        seg["source"] = "silent"
    _edl, _plan, result = mix(data, cfg, tmp_path)
    assert all(s.silent for s in result.stems)
    assert result.loudness.digital_silence
    assert any("digital silence" in w for w in result.warnings)


def test_zero_frame_timeline_is_refused(cfg: Config, tmp_path: Path) -> None:
    edl = E.load_edl(_click_edl())
    plan = make_plan(edl, cfg).model_copy(update={"total_frames": 0})
    with pytest.raises(errors.InvalidInput):
        A.render_audio(
            edl,
            plan,
            config=cfg,
            pack=None,
            media={},
            work_dir=tmp_path / "w",
            out_dir=(cfg.output_root or tmp_path) / "z",
        )


def test_out_dir_outside_the_output_root_is_refused(cfg: Config, tmp_path: Path) -> None:
    edl = E.load_edl(_click_edl())
    with pytest.raises(errors.PathRefused):
        A.render_audio(
            edl,
            make_plan(edl, cfg),
            config=cfg,
            pack=None,
            media={},
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "elsewhere",
        )


def test_atempo_factors_stay_in_range() -> None:
    for speed in (0.05, 0.25, 0.5, 1.7, 3.0, 20.0):
        factors = A._atempo_factors(speed)
        assert all(0.5 <= f <= 2.0 for f in factors)
        assert math.prod(factors) == pytest.approx(speed)


def test_loop_repeats_from_the_start_of_the_file() -> None:
    whole = np.zeros((100, 2), dtype=np.float32)
    whole[10] = 1.0
    out = A._loop(whole, 50, 260, 2)
    hits = np.flatnonzero(out[:, 0] > 0.5)
    assert list(hits) == [60, 160]


def test_media_info_with_audio_still_probes_offsets(cfg: Config, tmp_path: Path) -> None:
    """A media entry with an audio stream is trusted for presence; offsets come from ffprobe."""
    media = {
        "talk": MediaInfo(
            path="clips/talk.mp4",
            kind="video",
            size_bytes=1,
            container="mov",
            audio=AudioInfo(codec="aac", sample_rate=48000, channels=1),
        )
    }
    _edl, _plan, result = mix(_click_edl(), cfg, tmp_path, media=media)
    assert result.has_voice and not result.stems[0].silent


def _sfx(cfg: Config, name: str) -> Path:
    for root in cfg.footage_roots:
        if (root / name).exists():
            return root / name
    raise AssertionError(name)

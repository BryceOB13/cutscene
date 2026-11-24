"""Tests for cutscene.core.loudness (module M3): decoding, loudness, clipping and the speech gate.

Media comes from the generated set or is written here from numpy arrays
through ffmpeg; nothing is read from outside the test's temporary folder.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from cutscene.core import ffmpeg as ff
from cutscene.core import loudness as L
from cutscene.errors import InvalidInput, NotFound

pytestmark = pytest.mark.needs_ffmpeg

SR = 48000


def write_audio(path: Path, samples: np.ndarray, *, codec: str = "pcm_s16le") -> Path:
    """Write float samples (n,) or (n, channels) at 48 kHz with ffmpeg."""
    x = np.asarray(samples, dtype=np.float32)
    channels = 1 if x.ndim == 1 else x.shape[1]
    args = [
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(SR),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-c:a",
        codec,
    ]
    if codec == "aac":
        args += ["-b:a", "256k"]
    args.append(str(path))
    ff.run_ffmpeg(args, stdin=x.tobytes())
    return path


def db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def sine(freq: float, seconds: float, peak_db: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return db_to_amp(peak_db) * np.sin(2 * np.pi * freq * t)


# ---------------------------------------------------------------- decoding


def test_decode_mono_and_stereo_shapes(synth_set) -> None:  # type: ignore[no-untyped-def]
    music = synth_set.path("music")
    mono = L.decode_mono(music)
    assert mono.dtype == np.float32
    assert mono.ndim == 1
    assert abs(len(mono) / 48000 - 8.0) < 0.01
    assert float(np.abs(mono).max()) <= 1.0
    part = L.decode_mono(music, sample_rate=16000, start_s=2.0, duration_s=1.5)
    assert abs(len(part) - 24000) <= 2
    stereo = L.decode_stereo(music, sample_rate=44100)
    assert stereo.shape[1] == 2
    assert abs(stereo.shape[0] / 44100 - 8.0) < 0.01
    assert np.allclose(stereo[:, 0], stereo[:, 1])


def test_decode_errors(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        L.decode_mono(tmp_path / "missing.wav")
    video = tmp_path / "picture_only.mp4"
    ff.run_ffmpeg(
        ["-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=0.5", "-c:v", "libx264", str(video)]
    )
    with pytest.raises(InvalidInput) as info:
        L.decode_mono(video)
    assert info.value.code == "no_audio"
    with pytest.raises(InvalidInput) as info:
        L.measure_loudness(video)
    assert info.value.code == "no_audio"
    with pytest.raises(InvalidInput) as info:
        L.detect_clipping(video)
    assert info.value.code == "no_audio"


# ---------------------------------------------------------------- loudness


def test_sine_at_known_level(tmp_path: Path) -> None:
    """EBU Tech 3341 case 1: a 1 kHz sine at -23 dBFS in both channels reads -23 LUFS."""
    tone = sine(1000.0, 20.0, -23.0)
    path = write_audio(tmp_path / "tone.wav", np.stack([tone, tone], axis=1), codec="pcm_f32le")
    report = L.measure_loudness(path)
    assert report.integrated_lufs is not None
    assert abs(report.integrated_lufs - (-23.0)) <= 0.2
    assert report.true_peak_db is not None
    assert abs(report.true_peak_db - (-23.0)) <= 0.2
    assert report.sample_peak_db is not None
    assert abs(report.sample_peak_db - (-23.0)) <= 0.2
    assert report.loudness_range_lu is not None and report.loudness_range_lu < 0.5
    assert abs(report.duration_s - 20.0) <= 0.02
    assert not report.digital_silence


def test_digital_silence(synth_set) -> None:  # type: ignore[no-untyped-def]
    report = L.measure_loudness(synth_set.path("silent"))
    assert report.digital_silence
    assert report.integrated_lufs is None
    assert report.true_peak_db is None
    assert report.sample_peak_db is None
    assert report.loudness_range_lu is None
    assert report.duration_s > 2.5


def test_stream_with_no_samples_reads_as_silence(tmp_path: Path) -> None:
    """ebur128 prints 0.0 dBFS peaks for an empty stream; that must not read as full scale."""
    empty = tmp_path / "empty.wav"
    ff.run_ffmpeg(["-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "0", str(empty)])
    report = L.measure_loudness(empty)
    assert report.digital_silence
    assert report.sample_peak_db is None and report.true_peak_db is None
    assert report.integrated_lufs is None and report.loudness_range_lu is None
    assert report.duration_s == 0.0


def test_level_functions_refuse_a_rate_of_zero() -> None:
    x = np.ones(100)
    for fn in (L.short_term_rms, L.speech_regions, L.high_band_energy):
        with pytest.raises(InvalidInput):
            fn(x, 0)


def test_too_short_to_gate(tmp_path: Path) -> None:
    path = write_audio(tmp_path / "blip.wav", sine(440.0, 0.2, -12.0))
    report = L.measure_loudness(path)
    assert report.integrated_lufs is None
    assert report.sample_peak_db is not None and abs(report.sample_peak_db + 12.0) < 0.2
    assert not report.digital_silence


# ---------------------------------------------------------------- clipping


@pytest.mark.parametrize("codec", ["pcm_s16le", "aac"])
def test_clipped_and_attenuated_sine_is_found(tmp_path: Path, codec: str) -> None:
    """A sine clipped 6 dB deep, then lowered to -4.9 dBFS: a peak meter passes it, the detector does not."""
    s = np.sin(2 * np.pi * 440.0 * np.arange(2 * SR) / SR)
    clipped = np.clip(2.0 * s, -1.0, 1.0) * db_to_amp(-4.9)
    ext = "wav" if codec == "pcm_s16le" else "m4a"
    path = write_audio(tmp_path / f"clipped.{ext}", clipped, codec=codec)
    peak = L.measure_loudness(path).sample_peak_db
    assert peak is not None and peak < -4.0
    report = L.detect_clipping(path)
    assert report.clipped
    assert report.full_scale_samples == 0
    assert report.flat_tops > 100
    assert report.longest_flat_top >= 30
    assert report.worst_at_s is not None


@pytest.mark.parametrize("codec", ["pcm_s16le", "aac"])
def test_clean_sine_is_not_flagged(tmp_path: Path, codec: str) -> None:
    ext = "wav" if codec == "pcm_s16le" else "m4a"
    for freq in (100.0, 440.0, 3000.0):
        path = write_audio(
            tmp_path / f"clean_{int(freq)}.{ext}", sine(freq, 2.0, -4.9), codec=codec
        )
        report = L.detect_clipping(path)
        assert not report.clipped, (freq, report)
        assert report.flat_tops == 0


def _one_flat_top(seconds: float = 2.0) -> tuple[np.ndarray, int]:
    """Quiet tone plus one short pulse whose top 30 samples are held at -4.9 dBFS."""
    t = np.arange(int(seconds * SR)) / SR
    base = 0.08 * np.sin(2 * np.pi * 220 * t)
    t0 = 1.2
    pulse = np.exp(-(((t - t0) / 0.0015) ** 2)) * np.cos(2 * np.pi * 250 * (t - t0))
    x = base + 0.9 * pulse
    i0 = int(t0 * SR)
    level = np.sort(x[i0 - 40 : i0 + 40])[-30]
    x = np.minimum(x, level) * db_to_amp(-4.9) / level
    return x, i0


def test_one_thirty_sample_flat_top_below_full_scale(tmp_path: Path) -> None:
    x, i0 = _one_flat_top()
    path = write_audio(tmp_path / "one.wav", x)
    report = L.detect_clipping(path)
    assert report.full_scale_samples == 0
    assert report.flat_tops == 1
    assert 30 <= report.longest_flat_top <= 34
    assert report.worst_at_s is not None and abs(report.worst_at_s - i0 / SR) < 0.002
    (top,) = L.flat_top_runs(path)
    assert top.kind == "exact"
    assert abs(top.level_db - (-4.9)) < 0.1
    assert top.overshoot_db > 0.5


def test_plosive_overload_through_aac(tmp_path: Path) -> None:
    """A low thump clipped 3 dB deep, through AAC: no exact values survive, the plosive rule finds it."""
    t = np.arange(2 * SR) / SR
    base = 0.08 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    thump = np.exp(-(((t - 1.2) / 0.006) ** 2)) * np.cos(2 * np.pi * 70 * (t - 1.2))
    x = base + thump
    level = float(x.max()) * db_to_amp(-3.0)
    x = np.minimum(x, level) * db_to_amp(-4.9) / level
    path = write_audio(tmp_path / "thump.m4a", x, codec="aac")
    tops = L.flat_top_runs(path)
    assert [t.kind for t in tops] == ["plosive"]
    assert tops[0].samples >= 100
    assert abs(tops[0].at_s - 1.2) < 0.01
    assert L.detect_clipping(path).clipped


def test_full_scale_samples_are_counted(tmp_path: Path) -> None:
    hard = np.clip(3.0 * sine(440.0, 1.0, 0.0), -1.0, 1.0)
    path = write_audio(tmp_path / "hard.wav", np.stack([hard, hard], axis=1))
    report = L.detect_clipping(path)
    assert report.full_scale_samples > 1000
    assert report.clipped


def test_identical_channels_count_once_and_differing_ones_are_labeled(tmp_path: Path) -> None:
    x, _ = _one_flat_top()
    both = write_audio(tmp_path / "both.wav", np.stack([x, x], axis=1))
    assert L.detect_clipping(both).flat_tops == 1
    (top,) = L.flat_top_runs(both)
    assert top.channel is None
    other = 0.1 * np.sin(2 * np.pi * 330 * np.arange(len(x)) / SR)
    left = write_audio(tmp_path / "left.wav", np.stack([x, other], axis=1))
    tops = L.flat_top_runs(left)
    assert [t.channel for t in tops] == [0]
    scaled = write_audio(tmp_path / "scaled.wav", np.stack([x, 0.9 * x], axis=1))
    tops = L.flat_top_runs(scaled)
    assert len(tops) == 1 and tops[0].channel is None


def test_min_run_must_be_two_or_more(tmp_path: Path) -> None:
    path = write_audio(tmp_path / "t.wav", sine(440.0, 0.5, -6.0))
    with pytest.raises(InvalidInput):
        L.detect_clipping(path, min_run=1)


# ---------------------------------------------------------------- levels and the speech gate


def test_short_term_rms() -> None:
    x = np.concatenate([np.zeros(SR), np.sin(2 * np.pi * 1000 * np.arange(SR) / SR)])
    rms = L.short_term_rms(x, SR)
    assert len(rms) == 20
    assert rms[2] == -math.inf
    assert abs(rms[15] - (-3.0103)) < 0.05
    stereo = np.stack([x, x], axis=1)
    assert np.allclose(L.short_term_rms(stereo, SR)[10:], rms[10:])
    with pytest.raises(InvalidInput):
        L.short_term_rms(x, SR, window_s=0.0)


def test_speech_regions_find_every_word(synth_set) -> None:  # type: ignore[no-untyped-def]
    fixture = json.loads(synth_set.path("transcript").read_text(encoding="utf-8"))
    words = [w for seg in fixture["segments"] for w in seg["words"]]
    samples = L.decode_mono(synth_set.path("speech"))
    regions = L.speech_regions(samples, SR)
    assert len(regions) == len(words)
    for word, (start, end) in zip(words, regions, strict=True):
        assert abs(start - word["start"]) <= 0.020
        assert abs(end - word["end"]) <= 0.020


def test_speech_regions_through_aac(synth_set) -> None:  # type: ignore[no-untyped-def]
    fixture = json.loads(synth_set.path("transcript").read_text(encoding="utf-8"))
    words = [w for seg in fixture["segments"] for w in seg["words"]]
    regions = L.speech_regions(L.decode_mono(synth_set.path("talk")), SR)
    starts = [s for s, _ in regions]
    for word in words:
        assert min(abs(s - word["start"]) for s in starts) <= 0.020


def test_speech_regions_floor_over_room_noise() -> None:
    rng = np.random.default_rng(0)
    n = 4 * SR
    noise = db_to_amp(-60.0) * rng.standard_normal(n)
    x = noise.copy()
    t = np.arange(n) / SR
    for a, b in ((0.5, 1.0), (2.0, 2.6)):
        m = (t >= a) & (t < b)
        x[m] += 0.3 * np.sin(2 * np.pi * 200 * t[m])
    regions = L.speech_regions(x, SR)
    assert len(regions) == 2
    for (s, e), (a, b) in zip(regions, ((0.5, 1.0), (2.0, 2.6)), strict=True):
        assert abs(s - a) <= 0.02 and abs(e - b) <= 0.02
    assert L.speech_regions(np.zeros(SR), SR) == []
    assert L.speech_regions(x, SR, floor_db=0.0) == []


def test_high_band_energy_shows_a_click() -> None:
    t = np.arange(SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 300 * t)
    x[SR // 2] += 0.5
    band = L.high_band_energy(x, SR)
    assert len(band) == 200
    k = (SR // 2) // int(0.005 * SR)
    around = np.concatenate([band[k - 12 : k - 2], band[k + 3 : k + 13]])
    assert band[k] > float(around.max()) + 12.0
    assert np.all(np.isneginf(L.high_band_energy(np.zeros(1000), SR)))
    with pytest.raises(InvalidInput):
        L.high_band_energy(x, SR, above_hz=30000.0)


def test_running_max_matches_a_direct_window() -> None:
    rng = np.random.default_rng(3)
    for n in (1, 2, 7, 50, 333):
        x = rng.standard_normal(n)
        for size in (1, 3, 9, 31, 2 * n + 1, 5 * n + 3):
            half = (size | 1) // 2
            direct = np.array([x[max(0, i - half) : i + half + 1].max() for i in range(n)])
            assert np.array_equal(L._running_max(x, size), direct)


def test_speech_regions_over_a_music_bed_ending_in_silence() -> None:
    """A bed 18 dB under the voice and a silent tail: the bed is the floor, not the tail."""
    n = 6 * SR
    t = np.arange(n) / SR
    bed = db_to_amp(-30.0) * np.sin(2 * np.pi * 110 * t)
    voice = np.zeros(n)
    for a, b in ((1.7, 2.4), (2.8, 3.5)):
        m = (t >= a) & (t < b)
        voice[m] = db_to_amp(-12.0) * np.sin(2 * np.pi * 220 * t[m])
    x = bed + voice
    x[t >= 4.0] = 0.0
    regions = L.speech_regions(x, SR)
    assert [round(s, 1) for s, _ in regions] == [1.7, 2.8]


def test_speech_regions_raise_no_numpy_warning(synth_set) -> None:  # type: ignore[no-untyped-def]
    samples = L.decode_mono(synth_set.path("silent"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert L.speech_regions(samples, SR) == []
        silence_then_tone = np.concatenate([np.zeros(SR), 0.3 * np.sin(np.arange(SR) * 0.05)])
        assert len(L.speech_regions(silence_then_tone, SR)) == 1

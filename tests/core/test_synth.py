"""Tests for cutscene.core.synth: build time, frame ids, transcript timing and byte stability."""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from cutscene.core import ffmpeg as ff
from cutscene.core import synth
from cutscene.schemas.audio import BeatGrid
from cutscene.schemas.transcript import TranscriptSegment

pytestmark = pytest.mark.needs_ffmpeg

if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
    pytest.skip("ffmpeg and ffprobe are not on PATH", allow_module_level=True)

SMALL_BUILD_LIMIT_S = 10.0


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[synth.SynthSet, float]:
    out = tmp_path_factory.mktemp("synth_a")
    t0 = time.monotonic()
    s = synth.build_set(out, seed=0, profile="small")
    return s, time.monotonic() - t0


@pytest.fixture(scope="module")
def synth_set(built: tuple[synth.SynthSet, float]) -> synth.SynthSet:
    return built[0]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decode_audio(path: Path) -> np.ndarray:
    res = ff.run_ffmpeg(
        ["-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]
    )
    return np.frombuffer(res.stdout, dtype="<i2").astype(np.float64) / 32768.0


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    return data, rate


def test_builds_within_limit(built: tuple[synth.SynthSet, float]) -> None:
    s, wall = built
    assert wall < SMALL_BUILD_LIMIT_S, f"small profile took {wall:.2f} s"
    assert s.elapsed_s < SMALL_BUILD_LIMIT_S


def test_manifest_lists_every_file(synth_set: synth.SynthSet) -> None:
    manifest = json.loads(synth_set.manifest_path.read_text())
    assert manifest["schema"] == "cutscene.synth/1"
    assert manifest["seed"] == 0 and manifest["profile"] == "small"
    listed = {f["path"] for f in manifest["files"]}
    on_disk = {
        p.relative_to(synth_set.root).as_posix() for p in synth_set.root.rglob("*") if p.is_file()
    }
    assert on_disk - listed == {"manifest.json"}
    for f in manifest["files"]:
        p = synth_set.root / f["path"]
        assert _sha(p) == f["sha256"], f["path"]
        assert p.stat().st_size == f["size_bytes"]
        assert f["role"]
        if f["kind"] == "video":
            assert f["fps"] and f["duration_s"] > 0
    roles = {f.role for f in synth_set.files}
    assert {
        "broll",
        "talking_head",
        "slowmo",
        "rotated",
        "silent",
        "speech",
        "music",
        "photo",
        "transcript",
        "beats",
    } <= roles
    assert len(synth_set.by_role("photo")) == 3


def test_clips_have_the_promised_shapes(synth_set: synth.SynthSet) -> None:
    clips = {c.id: c for c in synth_set.clips()}
    rates = {c.fps for c in clips.values()}
    assert {"30000/1001", "24000/1001", "120/1", "30/1", "25/1"} <= rates
    assert len({(c.width, c.height) for c in clips.values()}) >= 4
    for c in clips.values():
        info = ff.run_ffprobe_json(["-show_streams", str(synth_set.path(c.id))])
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        assert v["r_frame_rate"] == c.fps
        assert v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
        assert v.get("color_primaries") == "bt709" and v.get("color_transfer") == "bt709"
        assert ff.count_frames(synth_set.path(c.id)) == c.frames
        assert abs(c.duration_s - float(c.frames / Fraction(c.fps))) < 0.05  # type: ignore[operator]
    rot = clips["rotated"]
    assert rot.rotation == -90
    assert (rot.stored_width, rot.stored_height) == (320, 180)
    assert (rot.width, rot.height) == (180, 320)


def test_silent_clip_is_digital_silence(synth_set: synth.SynthSet) -> None:
    samples = _decode_audio(synth_set.path("silent"))
    assert samples.size > 48000
    assert np.count_nonzero(samples) == 0
    talk = _decode_audio(synth_set.path("talk"))
    assert np.abs(talk).max() > 0.2


def test_frame_id_roundtrip() -> None:
    img = Image.new("RGB", (300, 200), (90, 140, 30))
    for fid in (0, 1, synth.encode_frame_id(5, 1234), (1 << 24) - 1):
        synth.draw_frame_id(img, fid)
        assert synth.read_frame_id(img) == fid
    assert synth.split_frame_id(synth.encode_frame_id(7, 99)) == (7, 99)
    with pytest.raises(synth.FrameIdNotFound):
        synth.read_frame_id(Image.new("RGB", (300, 200), (90, 140, 30)))
    with pytest.raises(ValueError):
        synth.encode_frame_id(64, 0)


@pytest.mark.parametrize("clip_id", ["wide", "talk", "slowmo", "rotated", "silent", "square"])
def test_frame_ids_survive_downscale_and_h264(
    synth_set: synth.SynthSet, clip_id: str, tmp_path: Path
) -> None:
    clip = synth_set.file(clip_id)
    assert clip.width and clip.height and clip.clip_index is not None and clip.frames
    out = tmp_path / f"{clip_id}_half.mp4"
    half_w, half_h = clip.width // 2, clip.height // 2
    ff.run_ffmpeg(
        [
            "-y",
            "-i",
            str(synth_set.path(clip_id)),
            "-vf",
            f"scale={half_w}:{half_h}:flags=bicubic",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-an",
            *ff.bitexact_output_args(threads=2),
            str(out),
        ]
    )
    raw = ff.decode_raw(out, half_w, half_h)
    assert len(raw.frames) == clip.frames
    for n, buf in enumerate(raw.frames):
        fid = synth.read_frame_id(Image.frombytes("RGB", (half_w, half_h), buf))
        assert synth.split_frame_id(fid) == (clip.clip_index, n), f"{clip_id} frame {n}"


def test_frame_ids_survive_center_crop(synth_set: synth.SynthSet) -> None:
    clip = synth_set.file("wide")
    # 9:16 center crop of a 16:9 clip, scaled up to 270x480.
    raw = ff.decode_raw(synth_set.path("wide"), 270, 480, vf="crop=ih*9/16:ih", max_frames=10)
    for n, buf in enumerate(raw.frames):
        assert synth.split_frame_id(
            synth.read_frame_id(Image.frombytes("RGB", (270, 480), buf))
        ) == (clip.clip_index, n)


def test_read_frame_id_inputs_and_orientation(synth_set: synth.SynthSet) -> None:
    square = synth_set.file("square")
    assert square.clip_index is not None
    raw = ff.decode_raw(synth_set.path("square"), 240, 240, max_frames=3)
    img = Image.frombytes("RGB", (240, 240), raw.frames[2])
    expected = synth.encode_frame_id(square.clip_index, 2)
    rgb = np.asarray(img)
    assert synth.read_frame_id(img) == expected
    assert synth.read_frame_id(rgb) == expected
    assert synth.read_frame_id(np.asarray(img.convert("L"))) == expected
    assert synth.read_frame_id(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])) == expected
    with pytest.raises(TypeError):
        synth.read_frame_id(rgb.astype(np.float32))
    # A turned or mirrored code does not read, so a read also shows the frame is upright.
    for turn in (
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
        Image.Transpose.FLIP_LEFT_RIGHT,
        Image.Transpose.FLIP_TOP_BOTTOM,
    ):
        with pytest.raises(synth.FrameIdNotFound):
            synth.read_frame_id(img.transpose(turn))


def test_rotated_clip_reads_only_upright(synth_set: synth.SynthSet) -> None:
    rot = synth_set.file("rotated")
    assert rot.stored_width and rot.stored_height and rot.clip_index is not None
    size = (rot.stored_width, rot.stored_height)
    stored = ff.decode_raw(synth_set.path("rotated"), *size, autorotate=False, max_frames=2)
    sideways = Image.frombytes("RGB", size, stored.frames[1])
    with pytest.raises(synth.FrameIdNotFound):
        synth.read_frame_id(sideways)
    # Rotation -90: the display is the stored picture turned 90 degrees clockwise.
    upright = sideways.transpose(Image.Transpose.ROTATE_270)
    assert synth.split_frame_id(synth.read_frame_id(upright)) == (rot.clip_index, 1)


def test_off_center_code_reads_after_a_crop_around_it() -> None:
    frame = Image.new("RGB", (320, 180), (30, 90, 160))
    synth.draw_frame_id(frame, 4242)
    left, top, cell = synth.code_box(320, 180)
    side = cell * synth.CODE_CELLS
    assert (left, top, cell, side) == (124, 54, 9, 72)
    # A 9:16 window 4 px off center still reads; one 9 px (a whole cell) off does not.
    assert synth.read_frame_id(frame.crop((113, 0, 215, 180))) == 4242
    window = frame.crop((100, 0, 202, 180))
    with pytest.raises(synth.FrameIdNotFound):
        synth.read_frame_id(window)
    # code_box says where the code is, so the caller can crop around it.
    x, y = left - 100, top
    assert synth.read_frame_id(window.crop((x, y, x + side, y + side))) == 4242


def test_failed_build_leaves_no_process_or_partial_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    class Recording(real_popen):  # type: ignore[valid-type,misc]
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            started.append(self)

    calls = itertools.count()
    real_draw = synth.draw_frame_id

    def failing_draw(image: Image.Image, frame_id: int) -> None:
        if next(calls) >= 5:
            raise RuntimeError("drawing failed")
        real_draw(image, frame_id)

    monkeypatch.setattr(subprocess, "Popen", Recording)
    monkeypatch.setattr(synth, "draw_frame_id", failing_draw)
    with pytest.raises(RuntimeError, match="drawing failed"):
        synth.build_set(tmp_path, seed=0)
    assert started and all(p.returncode is not None for p in started)
    assert sorted(p.name for p in (tmp_path / "clips").iterdir()) == []


def test_fixtures_load_as_shared_models(synth_set: synth.SynthSet) -> None:
    grid = BeatGrid.from_json(synth_set.path("beats").read_text())
    assert grid.source == "audio/music.wav" and grid.duration_s == 8.0
    assert (grid.bpm, grid.first_beat_s, grid.period_s, grid.meter) == (120.0, 0.1, 0.5, 4)
    assert len(grid.beats) == 16 and grid.downbeats == grid.beats[::4] and grid.snapped
    data = json.loads(synth_set.path("transcript").read_text())
    assert data["source"] == "clips/talk.mp4" and data["also_matches"] == ["audio/speech.wav"]
    segments = [TranscriptSegment.model_validate(s) for s in data["segments"]]
    assert len(segments) == 4 and sum(len(s.words) for s in segments) == 14


def test_photos(synth_set: synth.SynthSet) -> None:
    for photo in synth_set.by_role("photo"):
        with Image.open(synth_set.path(photo.id)) as opened:
            img = ImageOps.exif_transpose(opened)
        assert img.size == (photo.width, photo.height)
        assert synth.split_frame_id(synth.read_frame_id(img)) == (photo.clip_index, 0)
        # A path opens with its EXIF orientation applied.
        assert synth.split_frame_id(synth.read_frame_id(synth_set.path(photo.id))) == (
            photo.clip_index,
            0,
        )
    exif = synth_set.file("photo_exif")
    with Image.open(synth_set.path("photo_exif")) as stored:
        assert stored.size == (exif.stored_width, exif.stored_height)
        assert (exif.stored_width, exif.stored_height) != (exif.width, exif.height)
        with pytest.raises(synth.FrameIdNotFound):
            synth.read_frame_id(stored)


def _edges(
    samples: np.ndarray, rate: int, lo_s: float, hi_s: float, thr: float
) -> tuple[float, float]:
    a = max(0, int(lo_s * rate))
    b = min(samples.size, int(hi_s * rate))
    idx = np.nonzero(np.abs(samples[a:b]) > thr)[0]
    assert idx.size, f"no burst between {lo_s:.3f} and {hi_s:.3f} s"
    return (a + idx[0]) / rate, (a + idx[-1] + 1) / rate


def _words(synth_set: synth.SynthSet) -> list[dict[str, float]]:
    data = json.loads(synth_set.path("transcript").read_text())
    words = [w for seg in data["segments"] for w in seg["words"]]
    for seg in data["segments"]:
        assert seg["start"] == seg["words"][0]["start"] and seg["end"] == seg["words"][-1]["end"]
        assert seg["text"] == " ".join(w["word"] for w in seg["words"])
    for w in words:
        assert set(w) == {"word", "start", "end", "probability"}
        assert 0 < w["probability"] <= 1 and w["start"] < w["end"]
    return words


def test_transcript_matches_bursts_in_wav(synth_set: synth.SynthSet) -> None:
    samples, rate = _read_wav(synth_set.path("speech"))
    words = _words(synth_set)
    assert len(words) == 14
    bounds = (
        [0.0]
        + [(words[i]["end"] + words[i + 1]["start"]) / 2 for i in range(len(words) - 1)]
        + [samples.size / rate]
    )
    for i, w in enumerate(words):
        start, end = _edges(samples, rate, bounds[i], bounds[i + 1], 0.01)
        assert abs(start - w["start"]) <= 0.005, (w, start)
        assert abs(end - w["end"]) <= 0.005, (w, end)
    # Nothing sounds before the first word or between words.
    assert np.abs(samples[: int(words[0]["start"] * rate) - 1]).max() == 0


def test_transcript_matches_bursts_in_talk_clip(synth_set: synth.SynthSet) -> None:
    samples = _decode_audio(synth_set.path("talk"))
    rate = 48000
    # RMS in 1 ms windows; AAC smears a little energy around each edge.
    win = rate // 1000
    n = samples.size // win
    rms = np.sqrt((samples[: n * win].reshape(n, win) ** 2).mean(axis=1))
    words = _words(synth_set)
    for i, w in enumerate(words):
        lo = 0 if i == 0 else int((words[i - 1]["end"] + w["start"]) / 2 * 1000)
        hi = n if i == len(words) - 1 else int((w["end"] + words[i + 1]["start"]) / 2 * 1000)
        on = np.nonzero(rms[lo:hi] > 0.05)[0]
        assert on.size
        start_ms, end_ms = lo + on[0], lo + on[-1] + 1
        assert abs(start_ms / 1000 - w["start"]) <= 0.005, (w, start_ms)
        assert abs(end_ms / 1000 - w["end"]) <= 0.005, (w, end_ms)


def test_music_beats_line_up(synth_set: synth.SynthSet) -> None:
    samples, rate = _read_wav(synth_set.path("music"))
    beats = json.loads(synth_set.path("beats").read_text())
    assert beats["bpm"] == 120.0 and beats["meter"] == 4
    assert beats["downbeats"] == beats["beats"][::4]
    period = beats["period_s"]
    for b in beats["beats"][1:-1]:
        after = samples[int(b * rate) : int((b + 0.05) * rate)]
        before = samples[int((b - 0.05) * rate) : int(b * rate)]
        assert np.sqrt((after**2).mean()) > 3 * np.sqrt((before**2).mean()), b
    assert all(
        abs((y - x) - period) < 1e-6
        for x, y in zip(beats["beats"], beats["beats"][1:], strict=False)
    )


def test_same_seed_same_bytes(synth_set: synth.SynthSet, tmp_path: Path) -> None:
    again = synth.build_set(tmp_path / "b", seed=0, profile="small")
    assert [f.path for f in again.files] == [f.path for f in synth_set.files]
    for a, b in zip(synth_set.files, again.files, strict=True):
        assert a.sha256 == b.sha256, a.path
    assert (synth_set.root / "manifest.json").read_bytes() == (
        again.root / "manifest.json"
    ).read_bytes()
    other = synth.build_set(tmp_path / "c", seed=1, profile="small")
    changed = {
        a.id for a, b in zip(synth_set.files, other.files, strict=True) if a.sha256 != b.sha256
    }
    assert {"talk", "slowmo", "silent", "speech", "transcript", "photo_landscape"} <= changed


def test_bad_profile(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        synth.build_set(tmp_path, profile="huge")  # type: ignore[arg-type]

"""Tests for cutscene.core.ffmpeg against this machine's ffmpeg build."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from cutscene.core import ffmpeg as ff
from cutscene.errors import NotFound

pytestmark = pytest.mark.needs_ffmpeg

if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
    pytest.skip("ffmpeg and ffprobe are not on PATH", allow_module_level=True)


def _independent_has_filter(name: str) -> bool:
    """Ask ffmpeg about one filter directly, without the module's parser."""
    proc = subprocess.run(
        [ff.ffmpeg_path(), "-hide_banner", "-h", f"filter={name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    text = proc.stdout + proc.stderr
    return f"Filter {name}" in text and "Unknown filter" not in text


def _make_clip(path: Path, *, seconds: int = 1, rate: int = 25) -> None:
    ff.run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=160x90:r={rate}:d={seconds}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            *ff.bitexact_output_args(threads=1),
            str(path),
        ]
    )


def test_capabilities_match_this_build() -> None:
    caps = ff.capabilities()
    proc = subprocess.run(
        [caps.ffmpeg_path, "-hide_banner", "-version"], capture_output=True, text=True, check=True
    )
    first = proc.stdout.splitlines()[0]
    assert first.startswith(f"ffmpeg version {caps.version}")
    conf = next(line for line in proc.stdout.splitlines() if line.startswith("configuration:"))
    assert (
        caps.configuration_sha256
        == hashlib.sha256(conf.split(":", 1)[1].strip().encode()).hexdigest()
    )
    # Filters every ffmpeg build has.
    for name in ("scale", "overlay", "loudnorm", "ebur128", "aevalsrc", "testsrc2"):
        assert caps.has_filter(name), name
    assert caps.has_encoder("ffv1") and caps.has_encoder("aac")
    assert caps.has_decoder("h264")
    # Filters that vary between builds agree with a direct question to ffmpeg.
    for name in ("drawtext", "zscale", "libplacebo", "scale_vt", "tonemap"):
        assert caps.has_filter(name) == _independent_has_filter(name), name
    assert len(caps.filters) > 100 and len(caps.encoders) > 20 and len(caps.decoders) > 50


def test_hdr_routes_follow_filters() -> None:
    caps = ff.capabilities()
    assert ("zscale" in caps.hdr_routes) == (
        caps.has_filter("zscale") and caps.has_filter("tonemap")
    )
    assert ("libplacebo" in caps.hdr_routes) == caps.has_filter("libplacebo")
    assert ("scale_vt" in caps.hdr_routes) == (
        caps.has_filter("scale_vt") and "videotoolbox" in caps.hwaccels
    )
    assert ff.has("hdr") == bool(caps.hdr_routes)
    assert list(caps.hdr_routes) == [r for r in ff.HDR_ROUTES if r in caps.hdr_routes]


def test_capabilities_are_cached() -> None:
    assert ff.capabilities() is ff.capabilities()
    summary = ff.capabilities().summary()
    assert summary["version"] == ff.capabilities().version
    assert isinstance(summary["missing"], list)


def test_require_names_missing_feature() -> None:
    with pytest.raises(ff.Unavailable) as info:
        ff.require("no_such_filter_cutscene")
    assert info.value.feature == "no_such_filter_cutscene"
    assert "no_such_filter_cutscene" in str(info.value)
    assert info.value.status == "unavailable"
    ff.require("scale")
    ff.require("ffv1")
    for feature in ("drawtext", "zscale", "hdr:scale_vt", "libplacebo"):
        if ff.has(feature):
            ff.require(feature)
        else:
            with pytest.raises(ff.Unavailable) as missing:
                ff.require(feature)
            assert missing.value.provided_by == ff.FEATURES[feature].provided_by
            assert ff.FEATURES[feature].provided_by in str(missing.value)


def test_unavailable_fix_names_a_command() -> None:
    # The error class on its own, as the registry's tests build it.
    assert ff.Unavailable("zscale", "libzimg").fix == "install an ffmpeg build with libzimg"
    zscale = ff.FEATURES["zscale"].fix
    assert "brew install ffmpeg-full" in zscale and "--enable-libzimg" in zscale
    assert "CUTSCENE_FFMPEG" in zscale and "CUTSCENE_FFPROBE" in zscale
    assert "brew install ffmpeg" in ff.FEATURES["scale_vt"].fix
    for name, feature in ff.FEATURES.items():
        assert "install" in feature.fix, name
    # Every known feature this build lacks raises with that feature's own fix.
    for name in sorted(ff.FEATURES):
        if ff.has(name):
            continue
        with pytest.raises(ff.Unavailable) as info:
            ff.require(name)
        assert info.value.fix == ff.FEATURES[name].fix
    with pytest.raises(ff.Unavailable) as unknown:
        ff.require("no_such_filter_cutscene")
    assert "no_such_filter_cutscene" in (unknown.value.fix or "")


def test_errors_carry_stderr(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"
    with pytest.raises(ff.FFmpegError) as info:
        ff.run_ffmpeg(["-i", str(missing), "-f", "null", "-"])
    err = info.value
    assert err.returncode != 0
    assert "No such file or directory" in err.stderr_tail
    assert "No such file or directory" in str(err)
    assert err.argv[0] == ff.ffmpeg_path()
    assert err.elapsed_s >= 0
    with pytest.raises(ff.FFmpegError) as bad_filter:
        ff.run_ffmpeg(["-f", "lavfi", "-i", "no_such_source_cutscene", "-f", "null", "-"])
    assert "no_such_source_cutscene" in bad_filter.value.stderr_tail


def test_no_check_returns_result(tmp_path: Path) -> None:
    res = ff.run_ffmpeg(["-i", str(tmp_path / "missing.mp4"), "-f", "null", "-"], check=False)
    assert res.returncode != 0 and "No such file" in res.stderr_tail


def test_string_arguments_are_refused() -> None:
    with pytest.raises(TypeError):
        ff.run_ffmpeg("-version")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ff.run_ffmpeg(["-i", 3])  # type: ignore[list-item]


def test_timeout_kills_process() -> None:
    with pytest.raises(ff.FFmpegTimeout) as info:
        ff.run_ffmpeg(
            ["-re", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=25", "-f", "null", "-"], timeout_s=0.5
        )
    assert info.value.timeout_s == 0.5
    assert "timeout" in str(info.value)


def test_ffprobe_json_and_frame_count(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _make_clip(clip, seconds=1, rate=25)
    data = ff.run_ffprobe_json(["-show_streams", "-show_format", str(clip)])
    assert data["streams"][0]["codec_name"] == "h264"
    assert data["streams"][0]["r_frame_rate"] == "25/1"
    assert ff.count_frames(clip) == 25
    with pytest.raises(ff.FFmpegError):
        ff.run_ffprobe_json(["-show_streams", str(tmp_path / "missing.mp4")])


def test_bitexact_encodes_are_identical(tmp_path: Path) -> None:
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _make_clip(a)
    _make_clip(b)
    assert a.read_bytes() == b.read_bytes()
    assert b"Lavf" not in a.read_bytes()


def test_framemd5(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    lossless = tmp_path / "clip.mkv"
    _make_clip(clip)
    ff.run_ffmpeg(
        ["-y", "-i", str(clip), "-c:v", "ffv1", *ff.bitexact_output_args(threads=1), str(lossless)]
    )
    digests = ff.framemd5(clip)
    assert len(digests) == 25
    assert [d.pts for d in digests] == sorted(d.pts for d in digests)
    assert all(len(d.md5) == 32 for d in digests)
    assert len({d.md5 for d in digests}) == 25
    # A lossless copy decodes to the same pixels, so the digests match.
    assert [d.md5 for d in ff.framemd5(lossless)] == [d.md5 for d in digests]
    assert ff.framemd5_sha256(lossless) == ff.framemd5_sha256(clip)


def test_decode_raw(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _make_clip(clip)
    raw = ff.decode_raw(clip, 80, 45, pix_fmt="gray", start_frame=20)
    assert len(raw.frames) == 5
    assert all(len(f) == 80 * 45 for f in raw.frames)
    first = ff.decode_raw(clip, 160, 90, max_frames=2)
    assert len(first.frames) == 2 and len(first.frames[0]) == 160 * 90 * 3
    with pytest.raises(ValueError):
        ff.decode_raw(clip, 80, 45, pix_fmt="yuv420p")


def _record_popen(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen[bytes]]:
    """Record every process started from now on, including those subprocess.run starts."""
    started: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    class Recording(real_popen):  # type: ignore[valid-type,misc]
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(subprocess, "Popen", Recording)
    return started


def test_iter_raw_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    _make_clip(clip, seconds=2, rate=25)
    whole = ff.decode_raw(clip, 80, 45, pix_fmt="gray")
    streamed = list(ff.iter_raw_frames(clip, 80, 45, pix_fmt="gray"))
    assert len(streamed) == 50 and streamed == whole.frames
    assert (
        list(ff.iter_raw_frames(clip, 80, 45, pix_fmt="gray", start_frame=48)) == whole.frames[48:]
    )
    # Stopping early stops and reaps ffmpeg instead of leaving it blocked on a full pipe.
    started = _record_popen(monkeypatch)
    frames = ff.iter_raw_frames(clip, 160, 90)
    assert len(next(frames)) == 160 * 90 * 3
    frames.close()
    assert len(started) == 1
    assert started[0].returncode is not None
    assert started[0].stdout is not None and started[0].stdout.closed
    monkeypatch.undo()
    # A missing file is refused before ffmpeg starts: the file is opened here, by descriptor.
    with pytest.raises(NotFound):
        list(ff.iter_raw_frames(tmp_path / "missing.mp4", 80, 45))
    # A failed decode raises with ffmpeg's stderr once the frames run out.
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video file at all" * 64)
    with pytest.raises(ff.FFmpegError) as info:
        list(ff.iter_raw_frames(broken, 80, 45))
    assert info.value.stderr_tail


def test_stop_popen_reaps_a_running_process() -> None:
    proc = ff.popen_ffmpeg(
        ["-f", "lavfi", "-i", "testsrc2=s=64x64:r=25", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout_pipe=True,
    )
    assert proc.stdout is not None and len(proc.stdout.read(64 * 64 * 3)) == 64 * 64 * 3
    ff.stop_popen(proc)
    assert proc.returncode is not None
    assert proc.stdout.closed and proc.stderr is not None and proc.stderr.closed
    ff.stop_popen(proc)  # a second call on a finished process does nothing


def test_binary_lookup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real = ff.ffmpeg_path()
    try:
        ff.set_binaries(ffmpeg=tmp_path / "nope" / "ffmpeg")
        with pytest.raises(ff.FFmpegNotFound) as info:
            ff.ffmpeg_path()
        assert "config=" in str(info.value)
        ff.set_binaries()
        monkeypatch.setenv("CUTSCENE_FFMPEG", real)
        ff.reset_cache()
        assert ff.ffmpeg_path() == str(Path(real).resolve())
        monkeypatch.setenv("CUTSCENE_FFMPEG", str(tmp_path / "missing"))
        ff.reset_cache()
        with pytest.raises(ff.FFmpegNotFound):
            ff.ffmpeg_path()
    finally:
        monkeypatch.delenv("CUTSCENE_FFMPEG", raising=False)
        ff.set_binaries()
    assert ff.ffmpeg_path() == real

"""Tests for cutscene.core.probe (M1): probe_file, probe_paths, fingerprints, media_for_edl and the probe tool."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any, BinaryIO

import pytest

from cutscene import safefs
from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg, probe
from cutscene.core.edl import load_edl
from cutscene.errors import InvalidInput, NotFound, PathRefused
from cutscene.schemas.audio import LoudnessReport
from cutscene.schemas.media import MediaReport
from cutscene.schemas.tools import PROBE_COLUMNS, PROBE_LOUDNESS_COLUMNS
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

MEDIA_KINDS = ("video", "audio", "image")


def _fake_loudness_module() -> types.ModuleType:
    """A stand-in for M3's cutscene.core.loudness: the silent clip is digital silence, the rest -20 LUFS."""
    module = types.ModuleType("cutscene.core.loudness")

    def measure_loudness(path: Path | safefs.FileArg) -> LoudnessReport:
        # Probe hands the file over by descriptor; its display path names it.
        shown = path.display if isinstance(path, safefs.FileArg) else str(path)
        silent = Path(shown).stem == "silent"
        return LoudnessReport(
            path=shown,
            duration_s=1.0,
            integrated_lufs=None if silent else -20.04,
            true_peak_db=None if silent else -3.21,
            sample_peak_db=None if silent else -3.5,
            digital_silence=silent,
        )

    module.measure_loudness = measure_loudness  # type: ignore[attr-defined]
    return module


def _ok(envelope: Any) -> dict[str, Any]:
    assert envelope.status == "ok", envelope.to_compact_dict()
    assert envelope.result is not None
    return dict(envelope.result)


# ---------------------------------------------------------------- probe_file


def test_every_file_matches_the_manifest(synth_set, tool_config: Config) -> None:
    for f in synth_set.files:
        if f.kind not in MEDIA_KINDS:
            continue
        info = probe.probe_file(synth_set.path(f.id), config=tool_config)
        assert info.kind == f.kind, f.id
        assert info.path == f.path
        assert info.size_bytes == f.size_bytes
        if f.kind == "audio":
            assert info.video is None
            assert info.audio is not None
            assert info.duration_s == pytest.approx(f.duration_s, abs=1e-3)
            continue
        assert info.video is not None
        assert (info.video.width, info.video.height) == (f.width, f.height), f.id
        assert info.video.rotation == f.rotation % 360, f.id
        if f.kind == "video":
            assert info.video.fps == f.fps, f.id
            assert info.video.frames == f.frames, f.id
            assert info.duration_s == pytest.approx(f.duration_s, abs=1e-3), f.id
            assert info.audio is not None
        else:
            assert info.duration_s is None
            assert info.video.fps is None
            assert info.audio is None


def test_rotated_clip_reports_display_size_and_270(synth_set, tool_config: Config) -> None:
    info = probe.probe_file(synth_set.path("rotated"), config=tool_config)
    assert info.video is not None
    assert (info.video.stored_width, info.video.stored_height) == (320, 180)
    assert (info.video.width, info.video.height) == (180, 320)
    assert info.video.rotation == 270
    assert info.video.hdr is False


def test_exif_photo_reports_display_size(synth_set, tool_config: Config) -> None:
    info = probe.probe_file(synth_set.path("photo_exif"), config=tool_config)
    assert info.kind == "image"
    assert info.video is not None
    assert (info.video.stored_width, info.video.stored_height) == (640, 480)
    assert (info.video.width, info.video.height) == (480, 640)
    assert info.video.rotation == 270
    assert info.extra["exif_orientation"] == 6


def test_probe_file_without_config_prints_the_real_path(synth_set) -> None:
    real = synth_set.path("wide")
    info = probe.probe_file(real)
    assert info.path == real.as_posix()
    assert info.sha256 is None


def test_frame_at_is_reachable_from_probe(synth_set) -> None:
    # M8 looks frame_at up on cutscene.core.probe; it must be sheets.frame_at.
    from cutscene.core import sheets
    from cutscene.core.synth import read_frame_id, split_frame_id

    frame = probe.frame_at(synth_set.path("wide"), 1.0, width=160)
    assert frame.size == (160, 90)
    assert split_frame_id(read_frame_id(frame)) == split_frame_id(
        read_frame_id(sheets.frame_at(synth_set.path("wide"), 1.0, width=160))
    )


def test_not_media_raises(tmp_path: Path) -> None:
    junk = tmp_path / "notes.mp4"
    junk.write_text("this is text, not video\n", encoding="utf-8")
    with pytest.raises(InvalidInput) as caught:
        probe.probe_file(junk)
    assert caught.value.code == "not_media"
    # ffprobe's own error line starts with the absolute path; the message keeps only the name.
    assert tmp_path.as_posix() not in caught.value.message
    empty = tmp_path / "empty.mov"
    empty.write_bytes(b"")
    with pytest.raises(InvalidInput) as caught_empty:
        probe.probe_file(empty)
    assert caught_empty.value.code == "not_media"
    assert tmp_path.as_posix() not in caught_empty.value.message


def test_attached_picture_only_file_is_audio(tmp_path: Path) -> None:
    cover = tmp_path / "cover.png"
    from PIL import Image

    Image.new("RGB", (64, 64), (200, 30, 30)).save(cover)
    song = tmp_path / "song.m4a"
    ffmpeg.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-i",
            cover.as_posix(),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:a",
            "aac",
            "-c:v",
            "png",
            "-disposition:v",
            "attached_pic",
            "-y",
            song.as_posix(),
        ]
    )
    info = probe.probe_file(song)
    assert info.kind == "audio"
    assert info.video is None
    assert info.audio is not None and info.audio.sample_rate > 0


# ---------------------------------------------------------------- loudness


def test_loudness_through_a_fake_measure_loudness(
    synth_set, tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.core.loudness", _fake_loudness_module())
    result = _ok(
        call_tool(
            "probe", {"paths": ["clips/silent.mov", "clips/talk.mp4"], "loudness": True}, tool_ctx
        )
    )
    assert result["columns"] == list(PROBE_COLUMNS) + list(PROBE_LOUDNESS_COLUMNS)
    by_path = {row[0]: dict(zip(result["columns"], row, strict=True)) for row in result["rows"]}
    silent = by_path["clips/silent.mov"]
    assert silent["silent"] is True
    assert silent["lufs"] is None and silent["true_peak_db"] is None
    talk = by_path["clips/talk.mp4"]
    assert talk["silent"] is False
    assert talk["lufs"] == -20.04 and talk["true_peak_db"] == -3.21


def test_loudness_with_the_real_module(synth_set, tool_config: Config) -> None:
    pytest.importorskip("cutscene.core.loudness")
    silent = probe.probe_file(synth_set.path("silent"), config=tool_config, loudness=True)
    assert silent.audio is not None and silent.audio.silent is True
    talk = probe.probe_file(synth_set.path("talk"), config=tool_config, loudness=True)
    assert talk.audio is not None and talk.audio.silent is False
    assert talk.audio.lufs is not None


def test_loudness_without_the_module_is_unavailable(
    synth_set, tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.core.loudness", None)
    envelope = call_tool("probe", {"paths": ["clips/talk.mp4"], "loudness": True}, tool_ctx)
    assert envelope.status == "unavailable"
    assert envelope.error is not None and envelope.error.fix


# ---------------------------------------------------------------- expanding paths


def test_folder_glob_and_explicit_paths(synth_set, tool_config: Config) -> None:
    whole = probe.probe_paths(["."], tool_config)
    assert [m.path for m in whole.files] == sorted(
        f.path for f in synth_set.files if f.kind in MEDIA_KINDS
    )
    assert whole.skipped == []

    globbed = probe.probe_paths(["clips/*.mp4"], tool_config)
    assert [m.path for m in globbed.files] == [
        "clips/slowmo.mp4",
        "clips/square.mp4",
        "clips/talk.mp4",
        "clips/wide.mp4",
    ]
    deep = probe.probe_paths(["**/*.jpg"], tool_config)
    assert [m.path for m in deep.files] == ["photos/photo_exif.jpg", "photos/photo_landscape.jpg"]

    folder = probe.probe_paths(["photos/", "photos/photo_exif.jpg"], tool_config)
    assert len(folder.files) == 3

    nothing = probe.probe_paths(["clips/*.mkv"], tool_config)
    assert nothing.files == []
    assert nothing.skipped[0].reason == "the pattern matched no media files"


def test_refused_paths(synth_set, tool_config: Config, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere.mp4"
    shutil.copy(synth_set.path("wide"), outside)
    with pytest.raises(PathRefused) as caught:
        probe.probe_paths([outside.as_posix()], tool_config)
    assert caught.value.code == "path_outside_roots"
    with pytest.raises(PathRefused):
        probe.probe_paths(["../" + outside.name], tool_config)
    link = tmp_path / "linkroot"
    link.mkdir()
    (link / "in.mp4").symlink_to(outside)
    linked = explicit_config([link], tmp_path / "o2", base_dir=link, env={})
    with pytest.raises(PathRefused):
        probe.probe_paths(["in.mp4"], linked)
    report = probe.probe_paths(["."], linked)
    assert report.files == []
    assert report.skipped and "outside" in report.skipped[0].reason


def test_skipped_files_and_hidden_files(synth_set, tmp_path: Path) -> None:
    root = tmp_path / "footage"
    root.mkdir()
    shutil.copy(synth_set.path("wide"), root / "wide.mp4")
    (root / "notes.mp4").write_text("not a video", encoding="utf-8")
    (root / "readme.txt").write_text("text", encoding="utf-8")
    (root / "._wide.mp4").write_bytes(b"\x00\x05\x16\x07")
    config = explicit_config([root], tmp_path / "out", base_dir=root, env={})
    report = probe.probe_paths(["."], config)
    assert [m.path for m in report.files] == ["wide.mp4"]
    assert [s.path for s in report.skipped] == ["notes.mp4"]
    explicit = probe.probe_paths(["readme.txt"], config)
    assert explicit.files == [] and explicit.skipped[0].path == "readme.txt"


# ---------------------------------------------------------------- fingerprints


def test_hash_is_cached(synth_set, tool_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_hash = probe._hash_handle

    def counting(handle: BinaryIO, size: int) -> tuple[str, Any]:
        calls.append(size)
        return real_hash(handle, size)

    monkeypatch.setattr(probe, "_hash_handle", counting)
    wide = synth_set.path("wide")
    assert probe.cached_fingerprint(wide, tool_config) is None
    first = probe.probe_paths(["clips/wide.mp4"], tool_config, hash=True)
    second = probe.probe_paths(["clips/wide.mp4"], tool_config, hash=True)
    assert len(calls) == 1
    digest = hashlib.sha256(wide.read_bytes()).hexdigest()
    assert first.files[0].sha256 == second.files[0].sha256 == digest
    assert first.files[0].hash_kind == "full"
    assert probe.cached_fingerprint(wide, tool_config) == digest
    # A later probe without hash still reports the cached value.
    plain = probe.probe_file(wide, config=tool_config)
    assert plain.sha256 == digest
    assert len(calls) == 1


def test_head_tail_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "FULL_HASH_LIMIT", 1000)
    monkeypatch.setattr(probe, "HEAD_TAIL_BYTES", 100)
    data = bytes(range(256)) * 10
    big = tmp_path / "big.bin"
    big.write_bytes(data)
    digest, kind = probe.file_fingerprint(big)
    assert kind == "head_tail_8mb"
    expected = hashlib.sha256(str(len(data)).encode() + data[:100] + data[-100:]).hexdigest()
    assert digest == expected


def test_changed_file_is_not_served_from_the_cache(synth_set, tmp_path: Path) -> None:
    root = tmp_path / "footage"
    root.mkdir()
    clip = root / "clip.mp4"
    shutil.copy(synth_set.path("wide"), clip)
    config = explicit_config([root], tmp_path / "out", base_dir=root, env={})
    first = probe.probe_file(clip, config=config, hash=True)
    shutil.copy(synth_set.path("square"), clip)
    second = probe.probe_file(clip, config=config)
    assert second.sha256 is None
    assert second.video is not None and (second.video.width, second.video.height) == (240, 240)
    assert first.video is not None and first.video.width == 320


# ---------------------------------------------------------------- media_for_edl


def _lineup(repo_root: Path) -> dict[str, Any]:
    data = json.loads((repo_root / "examples" / "edl" / "lineup.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_media_for_edl(repo_root: Path, tool_config: Config) -> None:
    data = _lineup(repo_root)
    edl = load_edl(data, tool_config)
    media = probe.media_for_edl(edl, tool_config)
    assert list(media) == list(edl.sources)
    rotated = media["rotated"].video
    assert rotated is not None and (rotated.width, rotated.height, rotated.rotation) == (
        180,
        320,
        270,
    )
    assert media["photo_exif"].kind == "image"
    hashed = probe.media_for_edl(edl, tool_config, hash=True)
    assert all(m.sha256 for m in hashed.values())


def test_media_for_edl_missing_source(repo_root: Path, tool_config: Config) -> None:
    data = _lineup(repo_root)
    data["sources"]["wide"]["path"] = "clips/missing.mp4"
    edl = load_edl(data, tool_config)
    with pytest.raises(NotFound) as caught:
        probe.media_for_edl(edl, tool_config)
    assert caught.value.details["path"] == "/sources/wide/path"


# ---------------------------------------------------------------- the tool


def test_probe_result_for_the_whole_set_fits_the_budget(tool_ctx: ToolContext) -> None:
    envelope = call_tool("probe", {"paths": ["."]}, tool_ctx)
    result = _ok(envelope)
    assert result["count"] == 11
    assert result["columns"] == list(PROBE_COLUMNS)
    assert len(result["rows"]) == 11
    assert "truncated" not in result and "skipped" not in result
    assert json_tokens(envelope.to_compact_dict()) <= 450
    rows = {row[0]: row for row in result["rows"]}
    assert rows["clips/rotated.mov"] == [
        "clips/rotated.mov",
        "video",
        3.0,
        "30/1",
        180,
        320,
        270,
        None,
        True,
    ]
    assert rows["audio/music.wav"][1:] == ["audio", 8.0, None, None, None, None, None, True]
    assert rows["photos/photo_exif.jpg"][1:] == ["image", None, None, 480, 640, 270, None, False]
    detail_path = tool_ctx.config.resolve_read(result["detail"], kind="file")
    detail = MediaReport.from_json(detail_path.read_text(encoding="utf-8"))
    assert len(detail.files) == 11
    assert all(m.sha256 is None for m in detail.files)


def test_probe_is_deterministic_and_limited(tool_ctx: ToolContext) -> None:
    first = call_tool("probe", {"paths": ["clips"]}, tool_ctx).to_compact_dict()
    second = call_tool("probe", {"paths": ["clips"]}, tool_ctx).to_compact_dict()
    first.pop("elapsed_ms", None)
    second.pop("elapsed_ms", None)
    assert first == second
    limited = _ok(call_tool("probe", {"paths": ["clips"], "limit": 2}, tool_ctx))
    assert limited["count"] == 6 and len(limited["rows"]) == 2 and limited["truncated"] == 4


def test_probe_hash_in_detail_not_in_result(tool_ctx: ToolContext) -> None:
    envelope = call_tool("probe", {"paths": ["clips/wide.mp4"], "hash": True}, tool_ctx)
    result = _ok(envelope)
    assert "sha256" not in json.dumps(envelope.to_compact_dict())
    detail = MediaReport.from_json(
        tool_ctx.config.resolve_read(result["detail"], kind="file").read_text(encoding="utf-8")
    )
    assert detail.files[0].sha256 is not None


def test_probe_statuses(
    synth_set, tool_ctx: ToolContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = call_tool("probe", {"paths": []}, tool_ctx)
    assert empty.status == "error" and empty.error is not None
    assert empty.error.code == "invalid_input"

    missing = call_tool("probe", {"paths": ["clips/missing.mp4"]}, tool_ctx)
    assert missing.status == "error" and missing.error is not None
    assert missing.error.code == "not_found"

    refused = call_tool("probe", {"paths": ["/etc/hosts"]}, tool_ctx)
    assert refused.status == "refused" and refused.error is not None
    assert refused.error.code == "path_outside_roots"

    no_roots = ToolContext.create(explicit_config([], tmp_path / "o", env={}), surface="test")
    nothing = call_tool("probe", {"paths": [synth_set.path("wide").as_posix()]}, no_roots)
    assert nothing.status == "refused" and nothing.error is not None
    assert nothing.error.code == "no_roots"

    monkeypatch.setenv("CUTSCENE_FFPROBE", (tmp_path / "no-ffprobe").as_posix())
    ffmpeg.reset_cache()
    try:
        gone = call_tool("probe", {"paths": ["clips/wide.mp4"]}, tool_ctx)
    finally:
        monkeypatch.delenv("CUTSCENE_FFPROBE")
        ffmpeg.reset_cache()
    assert gone.status == "unavailable" and gone.error is not None
    assert gone.error.code == "ffmpeg_not_found"


def test_probe_reports_progress_and_cancels(synth_set, tool_config: Config) -> None:
    seen: list[tuple[float, float | None]] = []
    ctx = ToolContext.create(
        tool_config, surface="test", progress=lambda d, t, m: seen.append((d, t))
    )
    _ok(call_tool("probe", {"paths": ["."]}, ctx))
    assert seen and seen[-1] == (11.0, 11.0)
    cancelled = ToolContext.create(tool_config, surface="test", cancelled=lambda: True)
    envelope = call_tool("probe", {"paths": ["."]}, cancelled)
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "cancelled"


def test_probe_cli(synth_set, run_cli, tmp_path: Path) -> None:
    done = run_cli(
        ["probe", "clips/wide.mp4", "clips/rotated.mov", "--compact"],
        cwd=synth_set.root,
        env={"CUTSCENE_CACHE_DIR": (tmp_path / "cache").as_posix()},
    )
    assert done.returncode == 0, done.stderr
    envelope = json.loads(done.stdout)
    assert envelope["status"] == "ok"
    assert envelope["result"]["count"] == 2


# ---------------------------------------------------------------- regressions from the first code review


def _case(tmp_path: Path) -> tuple[Path, Path, Config]:
    """A footage root, a folder outside every root, and a config whose output root is tmp_path/out."""
    footage, outside = tmp_path / "footage", tmp_path / "outside"
    footage.mkdir()
    outside.mkdir()
    return footage, outside, explicit_config([footage], tmp_path / "out", base_dir=tmp_path, env={})


def _long_audio(path: Path) -> Path:
    """1 s of 30 fps video beside 2 s of audio: the container says 2.0 s."""
    ffmpeg.run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=30:duration=1",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
            "-c:v", "ffv1", "-c:a", "pcm_s16le", "-y", path.as_posix(),
        ],
        timeout_s=60,
    )  # fmt: skip
    return path


def test_frames_come_from_the_video_stream_not_the_container(tmp_path: Path) -> None:
    footage, _, config = _case(tmp_path)
    clip = _long_audio(footage / "long_audio.mkv")
    info = probe.probe_file(clip, config=config)
    assert info.video is not None
    assert info.video.frames == 30 == ffmpeg.count_frames(clip)
    assert info.duration_s == pytest.approx(2.0)
    assert info.extra["video_duration_s"] == pytest.approx(1.0)
    assert info.audio is not None and info.audio.duration_s == pytest.approx(2.0)


def test_frames_are_counted_when_only_the_container_has_a_duration(tmp_path: Path) -> None:
    # NUT stores no per-stream duration or frame count; with audio beside the
    # video the container duration is the audio's, so the packets are counted.
    footage, _, config = _case(tmp_path)
    clip = footage / "long_audio.nut"
    ffmpeg.run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=30:duration=1",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
            "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-y", clip.as_posix(),
        ],
        timeout_s=60,
    )  # fmt: skip
    info = probe.probe_file(clip, config=config)
    assert info.video is not None and info.video.frames == 30
    assert info.extra.get("frames_counted") is True
    assert (info.duration_s or 0) > 1.9


def test_validate_refuses_an_out_point_past_the_video(tmp_path: Path) -> None:
    footage, _, config = _case(tmp_path)
    _long_audio(footage / "long_audio.mkv")
    edl = {
        "schema": "edl/1",
        "timeline": {"width": 64, "height": 64, "fps": "30/1"},
        "sources": {"s": {"path": "footage/long_audio.mkv"}},
        "video": [
            {"id": "s1", "kind": "clip", "source": "s", "in": 0, "out": 1.5, "audio": "none"}
        ],
    }
    envelope = call_tool("validate_edl", {"edl": edl}, ToolContext.create(config))
    result = _ok(envelope)
    assert result["ok"] is False and result["errors"] == 1
    issue = result["issues"][0]
    assert issue["path"] == "/video/0/out" and issue["fix"] == "set out to 1"


def test_probe_file_refuses_a_path_outside_the_roots(synth_set, tmp_path: Path) -> None:
    _, outside, config = _case(tmp_path)
    secret = outside / "secret.mp4"
    shutil.copy(synth_set.path("wide"), secret)
    with pytest.raises(PathRefused):
        probe.probe_file(secret, config=config)
    with pytest.raises(PathRefused):
        probe.file_fingerprint(secret, config)


def test_a_file_swapped_for_a_link_before_ffprobe_is_refused(
    synth_set, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    footage, outside, config = _case(tmp_path)
    clip = footage / "clip.mp4"
    shutil.copy(synth_set.path("wide"), clip)
    secret = outside / "secret.mp4"
    shutil.copy(synth_set.path("square"), secret)
    real_stat = probe._stat_media

    def stat_then_swap(real: Path, cfg: Config | None) -> Any:
        st = real_stat(real, cfg)
        clip.unlink()
        clip.symlink_to(secret)
        return st

    monkeypatch.setattr(probe, "_stat_media", stat_then_swap)
    with pytest.raises(PathRefused):
        probe.probe_file(clip, config=config)


def test_probe_cache_links_are_never_followed(synth_set, tmp_path: Path) -> None:
    footage, outside, config = _case(tmp_path)
    clip = footage / "clip.mp4"
    shutil.copy(synth_set.path("wide"), clip)
    ctx = ToolContext.create(config)
    # A cache namespace replaced by a link to a folder outside the roots.
    namespace = config.cache_dir / "probe"
    namespace.parent.mkdir(parents=True)
    namespace.symlink_to(outside, target_is_directory=True)
    envelope = call_tool("probe", {"paths": ["footage/clip.mp4"]}, ctx)
    assert envelope.status == "refused"
    assert list(outside.iterdir()) == []
    namespace.unlink()
    # An entry name planted as a link to a forged entry outside the roots.
    real = config.resolve_read(clip)
    keyed_on = probe._entry_keyed_on(real, real.stat(), False)
    entry = probe._entry_path(config, keyed_on)
    forged = outside / "forged.json"
    info = probe._probe_uncached(real, real.stat(), config).model_copy(
        update={"container": "forged"}
    )
    forged_text = json.dumps(
        {"schema": probe._ENTRY_SCHEMA, "keyed_on": keyed_on, "info": info.to_json_dict()}
    )
    forged.write_text(forged_text, encoding="utf-8")
    entry.symlink_to(forged)
    # The forged entry is not read (it would answer "forged"), and the write
    # that follows refuses the link instead of replacing or following it.
    with pytest.raises(PathRefused):
        probe.probe_file(clip, config=config)
    assert forged.read_text(encoding="utf-8") == forged_text
    entry.unlink()
    assert probe.probe_file(clip, config=config).container != "forged"


def test_walks_and_patterns_never_list_a_linked_folder_outside(synth_set, tmp_path: Path) -> None:
    footage, outside, config = _case(tmp_path)
    shutil.copy(synth_set.path("wide"), footage / "wide.mp4")
    (footage / "sub").mkdir()
    shutil.copy(synth_set.path("square"), footage / "sub" / "square.mp4")
    shutil.copy(synth_set.path("talk"), outside / "secret_name.mp4")
    (footage / "linked").symlink_to(outside, target_is_directory=True)
    (footage / "single.mp4").symlink_to(outside / "secret_name.mp4")
    ctx = ToolContext.create(config)
    for paths in (["footage"], ["footage/**/*.mp4"], ["footage/*/*.mp4"], ["footage/**"]):
        envelope = call_tool("probe", {"paths": paths}, ctx)
        result = _ok(envelope)
        names = sorted(Path(row[0]).name for row in result["rows"])
        assert "secret_name.mp4" not in names, paths
        detail = config.resolve_read(result["detail"])
        assert "secret_name" not in detail.read_text(encoding="utf-8"), paths
    files, skipped = probe.expand_paths(["footage/**/*.mp4"], config)
    assert sorted(f.name for f in files) == ["square.mp4", "wide.mp4"]
    assert [s.path for s in skipped] == ["footage/single.mp4"]


def test_pipes_and_broken_links_in_a_folder_are_skipped(synth_set, tmp_path: Path) -> None:
    footage, _, config = _case(tmp_path)
    shutil.copy(synth_set.path("wide"), footage / "wide.mp4")
    os.mkfifo(footage / "pipe.mp4")
    (footage / "broken.mp4").symlink_to(footage / "gone.mp4")
    report = probe.probe_paths(["footage"], config)
    assert [Path(m.path).name for m in report.files] == ["wide.mp4"]
    assert sorted(s.path for s in report.skipped) == ["footage/broken.mp4", "footage/pipe.mp4"]
    with pytest.raises(NotFound):
        probe.probe_file(footage / "pipe.mp4", config=config)


def test_not_media_names_the_file_by_its_display_path(tmp_path: Path) -> None:
    footage, _, config = _case(tmp_path)
    junk = footage / "notes.mp4"
    junk.write_text("text\n", encoding="utf-8")
    with pytest.raises(InvalidInput) as caught:
        probe.probe_file(junk, config=config)
    assert caught.value.details["path"] == "footage/notes.mp4"

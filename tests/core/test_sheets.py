"""Tests for cutscene.core.sheets (M1): contact sheets, frame_at, image_tokens and the contact_sheet tool."""

from __future__ import annotations

import json
import math
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg, sheets
from cutscene.core.synth import read_frame_id, split_frame_id
from cutscene.errors import InvalidInput
from cutscene.schemas.media import ContactSheet
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool, images_of

pytestmark = pytest.mark.needs_ffmpeg


def _png(config: Config, sheet: ContactSheet) -> Image.Image:
    path = config.resolve_read(sheet.png, kind="file")
    with Image.open(path) as img:
        return img.convert("RGB")


def _tile_ids(config: Config, sheet: ContactSheet) -> list[tuple[int, int]]:
    """(clip index, frame) read from the code at the center of every tile."""
    image = _png(config, sheet)
    out = []
    for tile in sheet.tiles:
        crop = image.crop((tile.x, tile.y, tile.x + tile.w, tile.y + tile.h))
        out.append(split_frame_id(read_frame_id(crop)))
    return out


def _rate(synth_set: Any, file_id: str) -> Fraction:
    num, _, den = synth_set.file(file_id).fps.partition("/")
    return Fraction(int(num), int(den))


def _ok(envelope: Any) -> dict[str, Any]:
    assert envelope.status == "ok", envelope.to_compact_dict()
    assert envelope.result is not None
    return dict(envelope.result)


# ---------------------------------------------------------------- frames on the sheet


def test_talk_sheet_has_the_asked_tiles_and_each_frame_matches_its_time(
    synth_set, tool_config: Config
) -> None:
    sheet = sheets.contact_sheet([synth_set.path("talk")], config=tool_config, count=8)
    assert len(sheet.tiles) == 8 and sheet.dropped == 0
    assert (sheet.cols, sheet.rows) == (4, 2)
    fps = _rate(synth_set, "talk")
    clip = synth_set.file("talk").clip_index
    for tile, (clip_index, frame) in zip(sheet.tiles, _tile_ids(tool_config, sheet), strict=True):
        assert clip_index == clip
        # Generated times sit on frame starts, so the time names its frame exactly.
        assert frame == round(tile.time_s * fps), tile
    assert max(sheet.width, sheet.height) <= sheets.MAX_LONG_EDGE
    assert sheet.sources == ["clips/talk.mp4"]


def test_default_count_is_twelve(synth_set, tool_config: Config) -> None:
    sheet = sheets.contact_sheet([synth_set.path("wide")], config=tool_config)
    assert len(sheet.tiles) == sheets.DEFAULT_COUNT
    times = [t.time_s for t in sheet.tiles]
    assert times == sorted(times) and times[0] > 0 and times[-1] < 4.004


def test_explicit_times_show_the_frame_on_screen(synth_set, tool_config: Config) -> None:
    asked = [0.5, 1.0, 2.25, 3.9]
    sheet = sheets.contact_sheet([synth_set.path("wide")], config=tool_config, times=asked)
    assert [t.time_s for t in sheet.tiles] == asked
    fps = _rate(synth_set, "wide")
    frames = [frame for _, frame in _tile_ids(tool_config, sheet)]
    assert frames == [
        math.floor(t * fps + Fraction(1, 10**6)) for t in map(Fraction, map(str, asked))
    ]


def test_every_s_with_start_and_end(synth_set, tool_config: Config) -> None:
    sheet = sheets.contact_sheet(
        [synth_set.path("slowmo")], config=tool_config, every_s=0.25, start=0.5, end=1.5
    )
    assert [t.time_s for t in sheet.tiles] == [0.5, 0.75, 1.0, 1.25]
    fps = _rate(synth_set, "slowmo")
    assert [f for _, f in _tile_ids(tool_config, sheet)] == [
        round(t.time_s * fps) for t in sheet.tiles
    ]


def test_rotated_clip_and_exif_photo_are_upright(synth_set, tool_config: Config) -> None:
    rotated = sheets.contact_sheet([synth_set.path("rotated")], config=tool_config, count=3)
    for tile in rotated.tiles:
        assert tile.h > tile.w
    # read_frame_id reads only upright codes, so a read proves the orientation.
    assert [c for c, _ in _tile_ids(tool_config, rotated)] == [
        synth_set.file("rotated").clip_index
    ] * 3
    photo = sheets.contact_sheet([synth_set.path("photo_exif")], config=tool_config)
    assert len(photo.tiles) == 1 and photo.tiles[0].time_s == 0.0
    assert photo.tiles[0].h > photo.tiles[0].w
    _tile_ids(tool_config, photo)


def test_all_six_clips_on_one_sheet(synth_set, tool_config: Config) -> None:
    clips = synth_set.clips()
    assert len(clips) == 6
    sheet = sheets.contact_sheet([synth_set.path(c.id) for c in clips], config=tool_config)
    assert len(sheet.tiles) == 6
    assert sheet.sources == [c.path for c in clips]
    assert [t.file for t in sheet.tiles] == list(range(6))
    ids = _tile_ids(tool_config, sheet)
    assert [c for c, _ in ids] == [c.clip_index for c in clips]
    for tile, clip in zip(sheet.tiles, clips, strict=True):
        duration = clip.duration_s or 0.0
        assert abs(tile.time_s - duration / 2) <= 1 / float(_rate(synth_set, clip.id)) + 1e-3


def test_sheet_caps_at_64_tiles_and_1568_px(synth_set, tool_config: Config) -> None:
    sheet = sheets.contact_sheet([synth_set.path("talk")], config=tool_config, every_s=0.05)
    assert len(sheet.tiles) == sheets.MAX_TILES
    assert sheet.dropped == math.ceil(7.3 / 0.05) - sheets.MAX_TILES
    assert max(sheet.width, sheet.height) <= sheets.MAX_LONG_EDGE
    image = _png(tool_config, sheet)
    assert image.size == (sheet.width, sheet.height)


def test_sheet_is_cached(synth_set, tool_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    first = sheets.contact_sheet([synth_set.path("square")], config=tool_config, count=4)
    assert first.cached is False
    png = tool_config.resolve_read(first.png, kind="file").read_bytes()

    def no_decode(*args: Any, **kwargs: Any) -> Image.Image:
        raise AssertionError("a cached sheet must not decode frames")

    monkeypatch.setattr(sheets, "_frame", no_decode)
    second = sheets.contact_sheet([synth_set.path("square")], config=tool_config, count=4)
    assert second.cached is True
    assert second.model_copy(update={"cached": False}) == first
    assert tool_config.resolve_read(second.png, kind="file").read_bytes() == png


def test_one_column_of_64_portrait_tiles_still_fits(synth_set, tool_config: Config) -> None:
    # One column of 64 portrait tiles is taller than 1568 px even at the
    # smallest tile width, so the sheet takes more columns instead.
    sheet = sheets.contact_sheet([synth_set.path("talk")], config=tool_config, every_s=0.05, cols=1)
    assert len(sheet.tiles) == sheets.MAX_TILES
    assert max(sheet.width, sheet.height) <= sheets.MAX_LONG_EDGE
    assert sheet.cols > 1
    assert _png(tool_config, sheet).size == (sheet.width, sheet.height)


def test_frame_at_keeps_odd_display_sizes(
    tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tool_config.output_root
    assert out is not None
    out.mkdir(parents=True, exist_ok=True)
    clip = out / "odd.mp4"
    ffmpeg.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=25",
            "-t",
            "0.4",
            "-vf",
            "scale=321:181",
            "-pix_fmt",
            "yuv444p",
            "-c:v",
            "libx264",
            "-y",
            clip.as_posix(),
        ]
    )
    probes: list[Path] = []
    real_probe = sheets.probe_file

    def counting(path: Path, **kwargs: Any) -> Any:
        probes.append(path)
        return real_probe(path, **kwargs)

    monkeypatch.setattr(sheets, "probe_file", counting)
    assert sheets.frame_at(clip, 0.2).size == (321, 181)
    assert sheets.frame_at(clip, 0.2, width=101).size == (101, 57)
    # Many frames of one unchanged file cost one ffprobe call.
    assert len(probes) == 1


def test_option_errors(synth_set, tool_config: Config) -> None:
    wide, talk = synth_set.path("wide"), synth_set.path("talk")
    cases: list[dict[str, Any]] = [
        {"paths": [wide, talk], "times": [1.0]},
        {"paths": [wide], "times": [9.0]},
        {"paths": [wide], "count": 4, "every_s": 1.0},
        {"paths": [wide], "start": 9.0},
        {"paths": [wide], "start": 2.0, "end": 1.0},
        {"paths": [wide], "start": -1.0},
        {"paths": [wide], "end": -1.0},
    ]
    for case in cases:
        paths = case.pop("paths")
        with pytest.raises(InvalidInput) as caught:
            sheets.contact_sheet(paths, config=tool_config, **case)
        assert caught.value.fix, case
    with pytest.raises(InvalidInput) as audio:
        sheets.contact_sheet([synth_set.path("music")], config=tool_config)
    assert audio.value.code == "no_picture"


# ---------------------------------------------------------------- frame_at and image_tokens


def test_frame_at(synth_set) -> None:
    frame = sheets.frame_at(synth_set.path("rotated"), 1.0)
    assert frame.size == (180, 320)
    clip, number = split_frame_id(read_frame_id(frame))
    assert clip == synth_set.file("rotated").clip_index and number == 30
    small = sheets.frame_at(synth_set.path("wide"), 2.0, width=160)
    assert small.size == (160, 90)
    photo = sheets.frame_at(synth_set.path("photo_exif"), 0.0)
    assert photo.size == (480, 640)
    with pytest.raises(InvalidInput):
        sheets.frame_at(synth_set.path("speech"), 1.0)


def test_image_tokens_follow_the_published_rules() -> None:
    # The Anthropic examples are the high-resolution column of the published table.
    assert sheets.image_tokens(200, 200)["anthropic"] == 64
    assert sheets.image_tokens(1000, 1000)["anthropic"] == 1296
    assert sheets.image_tokens(1920, 1080)["anthropic"] == 2691
    assert sheets.image_tokens(3840, 2160)["anthropic"] == 4784
    # OpenAI patch rule: ceil(w / 32) * ceil(h / 32) * 1.2, rounded up.
    assert sheets.image_tokens(1024, 1024)["openai"] == 1229
    assert sheets.image_tokens(1568, 1176)["openai"] == math.ceil(49 * 37 * 1.2)
    with pytest.raises(ValueError):
        sheets.image_tokens(0, 10)


# ---------------------------------------------------------------- HDR


def _hlg_clip(path: Path) -> None:
    ffmpeg.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30",
            "-t",
            "1",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv,"
            "format=yuv420p10le",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-colorspace",
            "bt2020nc",
            "-tag:v",
            "hvc1",
            "-y",
            path.as_posix(),
        ],
        timeout_s=60,
    )


def test_hdr_clip_goes_through_the_hdr_route(tool_ctx: ToolContext) -> None:
    if not ffmpeg.has("libx265"):
        pytest.skip("this ffmpeg cannot encode the HLG test clip (no libx265)")
    out = tool_ctx.config.output_root
    assert out is not None
    out.mkdir(parents=True, exist_ok=True)
    clip = out / "hlg.mp4"
    _hlg_clip(clip)
    probed = _ok(call_tool("probe", {"paths": [clip.as_posix()]}, tool_ctx))
    assert probed["rows"][0][7] == "hlg"
    envelope = call_tool("contact_sheet", {"paths": [clip.as_posix()], "count": 2}, tool_ctx)
    if sheets.hdr_route() is None:
        assert envelope.status == "unavailable"
        return
    result = _ok(envelope)
    assert len(result["times"]) == 2
    with Image.open(images_of(envelope)[0]) as img:
        tile = img.convert("RGB").crop((10, 40, 150, 80))
    assert len(np.unique(np.asarray(tile).reshape(-1, 3), axis=0)) > 4


def test_hdr_without_a_route_is_unavailable(
    tool_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not ffmpeg.has("libx265"):
        pytest.skip("this ffmpeg cannot encode the HLG test clip (no libx265)")
    out = tool_ctx.config.output_root
    assert out is not None
    out.mkdir(parents=True, exist_ok=True)
    clip = out / "hlg.mp4"
    _hlg_clip(clip)

    def no_route(feature: str) -> None:
        raise ffmpeg.Unavailable(feature, "an HDR route", "test build", fix="install one")

    monkeypatch.setattr(sheets, "hdr_route", lambda: None)
    monkeypatch.setattr(ffmpeg, "require", no_route)
    envelope = call_tool("contact_sheet", {"paths": [clip.as_posix()]}, tool_ctx)
    assert envelope.status == "unavailable"
    assert envelope.error is not None and envelope.error.fix == "install one"


# ---------------------------------------------------------------- the tool


def test_tool_result_budget_and_image(tool_ctx: ToolContext) -> None:
    envelope = call_tool("contact_sheet", {"paths": ["clips/talk.mp4"]}, tool_ctx)
    result = _ok(envelope)
    assert len(result["times"]) == 12
    assert set(result["image_tokens"]) == {"anthropic", "openai"}
    assert "files" not in result and "file_of" not in result
    assert json_tokens(envelope.to_compact_dict()) <= 250
    images = images_of(envelope)
    assert len(images) == 1 and Path(images[0]).is_file()
    with Image.open(images[0]) as img:
        assert img.size == (result["width"], result["height"])

    again = call_tool("contact_sheet", {"paths": ["clips/talk.mp4"]}, tool_ctx)
    assert _ok(again)["cached"] is True
    assert images_of(again) == images


def test_tool_with_several_files_and_a_folder(synth_set, tool_ctx: ToolContext) -> None:
    envelope = call_tool("contact_sheet", {"paths": ["clips", "photos/photo_exif.jpg"]}, tool_ctx)
    result = _ok(envelope)
    assert result["files"] == [c.path for c in sorted(synth_set.clips(), key=lambda c: c.path)] + [
        "photos/photo_exif.jpg"
    ]
    assert result["file_of"] == list(range(7))
    assert json_tokens(envelope.to_compact_dict()) <= 250


def test_tool_statuses(tool_ctx: ToolContext) -> None:
    bad = call_tool(
        "contact_sheet", {"paths": ["clips/wide.mp4", "clips/talk.mp4"], "times": [1.0]}, tool_ctx
    )
    assert bad.status == "error" and bad.error is not None and bad.error.code == "invalid_input"
    schema = call_tool("contact_sheet", {"paths": ["clips/wide.mp4"], "cols": 0}, tool_ctx)
    assert schema.status == "error" and schema.error is not None
    assert schema.error.code == "invalid_input"
    audio = call_tool("contact_sheet", {"paths": ["audio/music.wav"]}, tool_ctx)
    assert audio.status == "error" and audio.error is not None and audio.error.code == "no_picture"
    none = call_tool("contact_sheet", {"paths": ["clips/*.mkv"]}, tool_ctx)
    assert none.status == "error" and none.error is not None and none.error.code == "not_found"
    missing = call_tool("contact_sheet", {"paths": ["clips/missing.mp4"]}, tool_ctx)
    assert missing.status == "error" and missing.error is not None
    assert missing.error.code == "not_found"
    refused = call_tool("contact_sheet", {"paths": ["/etc/hosts"]}, tool_ctx)
    assert refused.status == "refused"
    assert images_of(refused) == []


# ---------------------------------------------------------------- regressions from the first code review


def _case(tmp_path: Path) -> tuple[Path, Path, Config, ToolContext]:
    """A footage root, a folder outside every root, a config and a tool context."""
    footage, outside = tmp_path / "footage", tmp_path / "outside"
    footage.mkdir()
    outside.mkdir()
    config = explicit_config([footage], tmp_path / "out", base_dir=tmp_path, env={})
    return footage, outside, config, ToolContext.create(config, surface="test")


def _lavfi(path: Path, *args: str) -> Path:
    ffmpeg.run_ffmpeg([*args, "-y", path.as_posix()], timeout_s=60)
    return path


def test_sheet_of_a_clip_whose_audio_outlasts_its_video(tmp_path: Path) -> None:
    footage, _, config, ctx = _case(tmp_path)
    _lavfi(
        footage / "long_audio.mkv",
        "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=30:duration=1",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
        "-c:v", "ffv1", "-c:a", "pcm_s16le",
    )  # fmt: skip
    result = _ok(call_tool("contact_sheet", {"paths": ["footage/long_audio.mkv"], "count": 4}, ctx))
    assert len(result["times"]) == 4 and max(result["times"]) < 1.0
    bad = call_tool("contact_sheet", {"paths": ["footage/long_audio.mkv"], "times": [1.5]}, ctx)
    assert bad.status == "error" and bad.error is not None
    assert bad.error.fix == "use times from 0 to 1.000"


def test_sheet_cache_links_are_never_followed(synth_set, tmp_path: Path) -> None:
    footage, outside, config, ctx = _case(tmp_path)
    shutil.copy(synth_set.path("wide"), footage / "wide.mp4")
    Image.new("RGB", (64, 64), "red").save(footage / "decoy.png")
    # A cache namespace replaced by a link to a folder outside the roots.
    namespace = config.cache_dir / "sheets"
    namespace.parent.mkdir(parents=True)
    namespace.symlink_to(outside, target_is_directory=True)
    refused = call_tool("contact_sheet", {"paths": ["footage/wide.mp4"], "count": 2}, ctx)
    assert refused.status == "refused"
    assert list(outside.iterdir()) == []
    namespace.unlink()
    # A cached sheet whose PNG was swapped for a link to another image.
    first = call_tool("contact_sheet", {"paths": ["footage/wide.mp4"], "count": 2}, ctx)
    png = Path(images_of(first)[0])
    png.unlink()
    png.symlink_to(footage / "decoy.png")
    again = call_tool("contact_sheet", {"paths": ["footage/wide.mp4"], "count": 2}, ctx)
    assert again.status == "refused"
    assert images_of(again) == []
    with Image.open(footage / "decoy.png") as decoy:
        assert decoy.size == (64, 64)


def test_skipped_paths_are_summed_up_in_one_warning(synth_set, tmp_path: Path) -> None:
    footage, _, config, ctx = _case(tmp_path)
    shutil.copy(synth_set.path("wide"), footage / "wide.mp4")
    for i in range(30):
        (footage / f"broken_clip_with_a_long_name_{i:02d}.mp4").symlink_to(footage / "gone.mp4")
    envelope = call_tool("contact_sheet", {"paths": ["footage"], "count": 1}, ctx)
    _ok(envelope)
    assert len(envelope.warnings) == 1 and "29 more" in envelope.warnings[0]
    assert json_tokens(envelope.to_compact_dict()) <= 250
    detail = next(
        p for p in (config.cache_dir / "sheets").iterdir() if p.name.endswith(".skipped.json")
    )
    assert len(json.loads(detail.read_text(encoding="utf-8"))["skipped"]) == 30
    (footage / "wide.mp4").unlink()
    none = call_tool("contact_sheet", {"paths": ["footage"]}, ctx)
    assert none.status == "error" and none.error is not None and none.error.code == "not_found"
    assert len(none.error.details["skipped"]) == 5 and none.error.details["skipped_left_out"] == 25
    assert json_tokens(none.to_compact_dict()) <= 500


def _failing_ffmpeg(monkeypatch: pytest.MonkeyPatch, *, when: str) -> None:
    """Make every ffmpeg call whose arguments contain ``when`` fail with 60 long stderr lines."""
    real = ffmpeg.run_ffmpeg
    stderr = "\n".join(
        f"[filter @ 0x{i:08x}] " + "could not allocate a frame " * 15 for i in range(60)
    )

    def run(args: list[str], **kwargs: Any) -> Any:
        if any(when in str(a) for a in args):
            raise ffmpeg.FFmpegError("ffmpeg", args, 244, stderr, 0.1)
        return real(args, **kwargs)

    monkeypatch.setattr(ffmpeg, "run_ffmpeg", run)


def test_a_failed_videotoolbox_hdr_route_is_unavailable_and_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    footage, _, _, ctx = _case(tmp_path)
    _lavfi(
        footage / "hlg.mkv",
        "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=30:duration=0.5",
        "-vf", "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc",
        "-c:v", "ffv1",
    )  # fmt: skip
    monkeypatch.setattr(sheets, "hdr_route", lambda: "scale_vt")
    _failing_ffmpeg(monkeypatch, when="scale_vt")
    envelope = call_tool("contact_sheet", {"paths": ["footage/hlg.mkv"], "count": 1}, ctx)
    assert envelope.status == "unavailable", envelope.to_compact_dict()
    assert envelope.error is not None and envelope.error.fix == ffmpeg.FEATURES["hdr"].fix
    assert json_tokens(envelope.to_compact_dict()) <= 500


def test_a_failed_decode_keeps_the_error_short(
    synth_set, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    footage, _, _, ctx = _case(tmp_path)
    shutil.copy(synth_set.path("wide"), footage / "wide.mp4")
    _failing_ffmpeg(monkeypatch, when="rawvideo")
    envelope = call_tool("contact_sheet", {"paths": ["footage/wide.mp4"], "count": 1}, ctx)
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "ffmpeg_failed"
    assert len(envelope.error.details["stderr_tail"].splitlines()) <= 4
    assert json_tokens(envelope.to_compact_dict()) <= 500


def test_frame_at_takes_a_path_through_a_linked_folder(synth_set, tmp_path: Path) -> None:
    (tmp_path / "clips").symlink_to(synth_set.path("wide").parent, target_is_directory=True)
    frame = sheets.frame_at(tmp_path / "clips" / "wide.mp4", 1.0, width=160)
    assert split_frame_id(read_frame_id(frame)) == split_frame_id(
        read_frame_id(sheets.frame_at(synth_set.path("wide"), 1.0, width=160))
    )

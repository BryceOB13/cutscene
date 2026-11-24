"""Delivery checks and the run_checks tool on generated media.

Renders come from ``checks_fakes.make_render`` (the generated talk clip laid
out the way a cutscene render folder is) and from ffmpeg lavfi sources. The
test of a real final render through ``cutscene.core.render.render`` runs once
the renderer is in the build.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import checks_fakes as cf
import numpy as np
import pytest

from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.checks import base, problems_of, run_checks, to_outcomes
from cutscene.core.checks.delivery import top_level_boxes
from cutscene.schemas.task import CheckSet, CheckSetEntry, Spec
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

DELIVERY = (
    "container",
    "size",
    "fps",
    "color_tags",
    "faststart",
    "audio_format",
    "loudness",
    "true_peak",
    "no_clipping",
    "no_black",
    "no_freeze",
)

TALK_SPEC = Spec(
    format="talking_head",
    renditions=[{"id": "9x16", "width": 180, "height": 320}],  # type: ignore[list-item]
)


def only(*names: str, **params: Any) -> CheckSet:
    """A set of just these checks."""
    return CheckSet(name="test", checks=[CheckSetEntry(name=n, params=params) for n in names])


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("checks_delivery")


@pytest.fixture(scope="module")
def render_dir(synth_set: Any, work: Path) -> Path:
    doc = cf.talk_edl(captions=[(0.0, 1.0, "every frame has"), (1.05, 2.1, "a receipt and")])
    return cf.make_render(work / "render", synth_set.root, doc)


@pytest.fixture
def cfg(synth_set: Any, work: Path, tmp_path: Path) -> Config:
    return explicit_config([synth_set.root], work, base_dir=synth_set.root, env={}).model_copy(
        update={"asr_engine": "fixture"}
    )


@pytest.fixture
def seams(monkeypatch: pytest.MonkeyPatch, synth_set: Any) -> list[str]:
    patched = cf.install(monkeypatch)
    monkeypatch.setattr(base, "reference_frame", cf.source_reference_frame(synth_set.root))
    return patched


def lavfi_clip(
    path: Path,
    *,
    video: str = "testsrc2=size=180x320:rate=30",
    audio: str = "sine=frequency=440:sample_rate=48000",
    seconds: float = 3.0,
    audio_filter: str | None = None,
    extra: list[str] | None = None,
) -> Path:
    args = [
        "-f",
        "lavfi",
        "-i",
        f"{video}:duration={seconds}" if "duration" not in video else video,
        "-f",
        "lavfi",
        "-i",
        f"{audio}:duration={seconds}",
    ]
    if audio_filter:
        args += ["-af", audio_filter]
    args += [*(extra or cf.encode_args()), "-shortest", str(path)]
    ff.run_ffmpeg(args)
    return path


def by_name(report: Any) -> dict[str, Any]:
    return {c.name: c for c in report.checks}


# ---------------------------------------------------------------- whole renders


def test_every_delivery_check_passes_on_a_render_folder(
    seams: list[str], cfg: Config, render_dir: Path
) -> None:
    report = run_checks(render_dir, config=cfg, spec=TALK_SPEC)
    got = by_name(report)
    for name in DELIVERY:
        assert got[name].ok is True, (name, got[name].detail)
    assert report.ok, [(c.name, c.detail) for c in report.checks if c.ok is not True]
    assert report.check_set == "house@1"
    assert report.check_set_sha256 and len(report.check_set_sha256) == 64
    assert (render_dir / "checks.json").is_file()
    saved = json.loads((render_dir / "checks.json").read_text())
    assert saved["schema"] == "checks/1" and saved["total"] == report.total
    outcomes = to_outcomes(report)
    assert len(outcomes) == report.total and all(o.ok for o in outcomes)


@pytest.mark.slow
def test_a_final_render_of_talking_head_passes_every_delivery_check(
    seams: list[str], synth_set: Any, tmp_path: Path, repo_root: Path
) -> None:
    render_mod = pytest.importorskip("cutscene.core.render")
    if not callable(getattr(render_mod, "render", None)):
        pytest.skip("cutscene.core.render has no render function in this build")
    config = explicit_config(
        [synth_set.root],
        tmp_path / "out",
        base_dir=synth_set.root,
        pack_dirs=[repo_root / "packs"],
        env={},
    ).model_copy(update={"asr_engine": "fixture"})
    edl_doc = json.loads((repo_root / "examples/edl/talking_head.json").read_text())
    out = tmp_path / "out" / "th"
    render_mod.render(edl_doc, out, config=config, draft=False)
    report = run_checks(
        out, config=config, spec=Spec(format="talking_head"), check_set=only(*DELIVERY)
    )
    got = [c for c in report.checks if c.name in DELIVERY]
    assert got, "no delivery checks ran"
    assert all(c.ok is True for c in got), [
        (c.name, c.rendition, c.detail) for c in got if not c.ok
    ]


# ---------------------------------------------------------------- single faults


def test_a_file_at_minus_9_lufs_fails_loudness(
    seams: list[str], cfg: Config, render_dir: Path, work: Path
) -> None:
    src = render_dir / "checks_test_9x16.mp4"
    loud = work / "loud.mp4"
    if not loud.exists():
        ff.run_ffmpeg(
            [
                "-i",
                str(src),
                "-c:v",
                "copy",
                "-af",
                "volume=5dB",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(loud),
            ]
        )
    report = run_checks([loud], config=cfg, check_set=only("loudness"))
    result = report.checks[0]
    assert result.ok is False
    assert result.measured == pytest.approx(-9.0, abs=0.6)
    assert "LUFS" in result.detail


def _flat_top_sine(path: Path) -> Path:
    """One second of a 440 Hz sine clipped into 30-sample flat tops, lowered to -4.9 dBFS, as PCM in a mov."""
    sr = 48000
    t = np.arange(sr) / sr
    ceiling = float(np.sin(np.pi / 2 * (1 - 30 / (sr / 440 / 2))))
    x = np.clip(np.sin(2 * np.pi * 440 * t), -ceiling, ceiling) / ceiling
    x *= 10 ** (-4.9 / 20)
    pcm = np.round(x * 32767).astype("<i2").tobytes()
    wav = path.with_suffix(".raw")
    wav.write_bytes(pcm)
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=180x320:rate=30:duration=1",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-shortest",
            str(path),
        ]
    )
    wav.unlink()
    return path


def test_a_flat_topped_sine_fails_no_clipping(seams: list[str], cfg: Config, work: Path) -> None:
    clip = _flat_top_sine(work / "flat.mov")
    report = run_checks([clip], config=cfg, check_set=only("no_clipping"))
    result = report.checks[0]
    assert result.ok is False
    assert result.measured["flat_tops"] >= 1
    assert result.measured["full_scale"] == 0


def test_a_clean_sine_passes_no_clipping(seams: list[str], cfg: Config, work: Path) -> None:
    clip = lavfi_clip(work / "clean.mp4", audio_filter="volume=-12dB")
    report = run_checks([clip], config=cfg, check_set=only("no_clipping"))
    assert report.checks[0].ok is True


def test_two_seconds_of_black_fail_no_black(seams: list[str], cfg: Config, work: Path) -> None:
    path = work / "black.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=black:size=180x320:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=180x320:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            *cf.encode_args(),
            str(path),
        ]
    )
    report = run_checks([path], config=cfg, check_set=only("no_black", "no_freeze"))
    black, freeze = report.checks
    assert black.ok is False
    assert black.measured == pytest.approx(2.0, abs=0.1)
    assert freeze.ok is False  # a black frame repeated for 2 s is also frozen
    assert freeze.measured == pytest.approx(2.0, abs=0.15)


def test_files_without_a_receipt_skip_the_receipt_checks_as_soft(
    seams: list[str], cfg: Config, render_dir: Path, work: Path
) -> None:
    alone = work / "alone"
    alone.mkdir(exist_ok=True)
    shutil.copy2(render_dir / "checks_test_9x16.mp4", alone / "cut.mp4")
    report = run_checks(alone, config=cfg, spec=TALK_SPEC)
    got = by_name(report)
    for name in DELIVERY:
        assert got[name].ok is True, (name, got[name].detail)
        assert got[name].rendition == "file1"
    for name in ("provenance", "joins_clean", "originals_untouched", "music_under_voice"):
        assert got[name].ok is None and got[name].hard is False
        assert got[name].skipped == base.NO_RECEIPT
    for name in ("cuts_between_words", "caption_coverage", "edl_matches_render"):
        assert got[name].ok is None and got[name].hard is False
    speech = got["speech_at_start"]
    assert speech.hard is False and speech.ok is True
    assert speech.instrument is not None and "delivered mix" in speech.instrument
    assert report.ok
    assert report.receipt is None
    written = list((cfg.output_root or Path()).glob("checks/*/checks.json"))
    assert written


def test_faststart_size_and_color_tags_fail_when_wrong(
    seams: list[str], cfg: Config, work: Path
) -> None:
    path = lavfi_clip(
        work / "plain.mp4",
        video="testsrc2=size=200x320:rate=25",
        extra=["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100"],
    )
    assert top_level_boxes(path).index("mdat") < top_level_boxes(path).index("moov")
    report = run_checks(
        [path],
        config=cfg,
        spec=TALK_SPEC,
        check_set=only("faststart", "size", "fps", "color_tags", "audio_format", "container"),
    )
    got = by_name(report)
    assert got["faststart"].ok is False
    assert got["size"].ok is False and got["size"].measured == "200x320"
    assert got["fps"].ok is False and got["fps"].measured == "25/1"
    assert got["color_tags"].ok is False
    assert got["audio_format"].ok is False
    assert got["container"].ok is True
    assert not report.ok


# ---------------------------------------------------------------- the tool


def test_run_checks_result_size_for_a_passing_render(
    seams: list[str], cfg: Config, render_dir: Path
) -> None:
    ctx = ToolContext.create(cfg, surface="test")
    env = call_tool(
        "run_checks", {"out_dir": str(render_dir), "spec": TALK_SPEC.to_json_dict()}, ctx
    )
    assert env.status == "ok", env.error
    assert env.result is not None and env.result["ok"] is True
    assert "problems" not in env.result
    assert json_tokens(env.to_compact_dict()) <= 120


def test_each_problem_adds_at_most_80_tokens(seams: list[str], cfg: Config, work: Path) -> None:
    path = lavfi_clip(
        work / "bad.mp4",
        video="testsrc2=size=200x320:rate=25",
        extra=["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100"],
    )
    ctx = ToolContext.create(cfg, surface="test")
    env = call_tool("run_checks", {"files": [str(path)], "spec": TALK_SPEC.to_json_dict()}, ctx)
    assert env.status == "ok", env.error
    result = env.result or {}
    problems = result.get("problems", [])
    assert result["ok"] is False and problems
    passing = dict(result)
    passing.pop("problems")
    for p in problems:
        assert json_tokens(p) <= 80, p
    assert json_tokens(env.to_compact_dict()) <= 120 + 80 * len(problems)
    assert len(problems) <= 20


def test_run_checks_tool_statuses(
    seams: list[str], cfg: Config, work: Path, tmp_path: Path
) -> None:
    ctx = ToolContext.create(cfg, surface="test")
    both = call_tool("run_checks", {"out_dir": str(work), "files": ["x.mp4"]}, ctx)
    assert both.status == "error" and both.error is not None and both.error.code == "invalid_input"
    neither = call_tool("run_checks", {}, ctx)
    assert neither.status == "error"
    outside = tmp_path.parent / "elsewhere"
    outside.mkdir(exist_ok=True)
    refused = call_tool("run_checks", {"out_dir": str(outside)}, ctx)
    assert refused.status == "refused"
    empty = work / "empty"
    empty.mkdir(exist_ok=True)
    missing = call_tool("run_checks", {"out_dir": str(empty)}, ctx)
    assert missing.status == "error" and missing.error is not None
    assert missing.error.code == "not_found"


def test_problems_put_failed_hard_checks_first(seams: list[str], cfg: Config, work: Path) -> None:
    path = lavfi_clip(work / "order.mp4", audio_filter="volume=10dB")
    report = run_checks(
        [path], config=cfg, check_set=only("loudness", "provenance", "size"), spec=TALK_SPEC
    )
    problems = problems_of(report)
    assert [p.name for p in problems][:1] == ["loudness"]
    assert any(p.skipped and p.soft for p in problems)


def test_a_file_without_audio_fails_the_audio_checks_with_a_reason(
    seams: list[str], cfg: Config, work: Path
) -> None:
    path = work / "noaudio.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=180x320:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(path),
        ]
    )
    report = run_checks(
        [path],
        config=cfg,
        spec=TALK_SPEC,
        check_set=only("loudness", "true_peak", "no_clipping", "speech_at_start"),
    )
    got = by_name(report)
    for name in ("loudness", "true_peak", "no_clipping"):
        assert got[name].ok is False and got[name].hard is True
        assert got[name].measured == "no audio"
        assert "no audio stream" in got[name].detail
    speech = got["speech_at_start"]
    assert speech.ok is False and speech.hard is False
    assert "no audio stream" in speech.detail
    assert not any("crashed" in c.detail for c in report.checks)


def test_a_zero_threshold_is_a_value_not_the_house_default(
    seams: list[str], cfg: Config, work: Path
) -> None:
    from cutscene.core.checks.content import _number

    ctx = base.CheckContext(
        config=cfg,
        out_dir=None,
        files={},
        spec=Spec(caption_coverage_min=0.0, music_under_voice_min_db=0.0),
        receipt=None,
        edl=None,
        pack=None,
        media={},
        transcripts={},
        task=None,
    )
    entry = CheckSetEntry(name="caption_coverage")
    assert _number(ctx, entry, "caption_coverage_min", 1.0) == 0.0
    assert _number(ctx, entry, "music_under_voice_min_db", 10.0) == 0.0
    assert _number(ctx, entry, "logo_min_share", 0.99) == 0.99
    pinned = CheckSetEntry(name="caption_coverage", params={"caption_coverage_min": 0.0})
    assert _number(ctx, pinned, "caption_coverage_min", 1.0) == 0.0


def test_a_file_that_is_not_media_is_refused_once_not_crashed_per_check(
    seams: list[str], cfg: Config, work: Path
) -> None:
    junk = work / "junk.mp4"
    junk.write_bytes(b"not a video file\n")
    ctx = ToolContext.create(cfg, surface="test")
    env = call_tool("run_checks", {"files": [str(junk)], "spec": TALK_SPEC.to_json_dict()}, ctx)
    assert env.status == "error" and env.error is not None
    assert env.error.code == "not_media"


def test_problems_from_an_hdr_phone_file_stay_within_80_tokens(
    monkeypatch: pytest.MonkeyPatch, cfg: Config, work: Path
) -> None:
    from cutscene.schemas.media import MediaInfo, VideoInfo

    info = MediaInfo(
        path="clip.mov",
        kind="video",
        size_bytes=1,
        container="mov,mp4,m4a,3gp,3g2,mj2",
        duration_s=56.4,
        video=VideoInfo(
            codec="hevc",
            pix_fmt="yuv420p10le",
            stored_width=3840,
            stored_height=2160,
            width=2160,
            height=3840,
            rotation=270,
            fps="120/1",
            color_primaries="bt2020",
            color_transfer="arib-std-b67",
            color_matrix="bt2020nc",
        ),
    )
    monkeypatch.setattr(base, "probe_file", lambda path: info)
    clip = work / "hdr_stand_in.mp4"
    clip.write_bytes(b"\0\0\0\x08moov")
    report = run_checks(
        [clip], config=cfg, spec=TALK_SPEC, check_set=only("container", "size", "fps", "color_tags")
    )
    got = by_name(report)
    assert got["container"].measured == "mp4 hevc yuv420p10le"
    assert got["color_tags"].measured == "bt2020/arib-std-b67/bt2020nc"
    problems = problems_of(report)
    assert len(problems) == 4
    for p in problems:
        assert json_tokens(p.to_json_dict()) <= 80, p

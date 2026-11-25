"""The demo (module D1): the whole loop through the registry, on the generated set.

The demo itself runs only on the committed sample set. These tests pass
``media_root`` (the generated set) and ``edits_dir`` (``examples/edl/``), as
docs/internals/contracts.md section 8, D1, says, and never read ``examples/media/``.

When ``cutscene.profiles`` (T1) is not in the tree yet, a small stand-in with
the same functions and the section 2 budgets takes its place, so the demo's
own behavior is tested either way.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from cutscene import demo
from cutscene.config import Config, explicit_config
from cutscene.core import edl as e
from cutscene.errors import InvalidInput, Unavailable
from cutscene.schemas.cost import DEFAULT_PROFILE
from cutscene.schemas.post import Post
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, get_command, load_commands, load_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

_BASE = {
    "probe": 450,
    "contact_sheet": 250,
    "beat_grid": 350,
    "validate_edl": 60,
    "estimate_cost": 250,
    "render": 300,
    "run_checks": 120,
    "export": 350,
    "reference_analyze": 400,
    "style_match": 400,
}


def _stand_in_budget_for(
    name: str,
    *,
    generated_set: bool = True,
    issues: int = 0,
    rows: int = 0,
    files: int = 0,
    budget_tokens: int = 0,
    checks_listed: int = 0,
) -> int:
    """docs/internals/contracts.md section 2 and T1's bounds, for the stand-in."""
    if name == "transcribe":
        return 250 + math.ceil(budget_tokens * 1.15)
    if name == "load_context":
        return 200 + math.ceil(budget_tokens * 1.15)
    if name == "probe" and not generated_set:
        return 150 + 75 * rows
    if name == "contact_sheet" and not generated_set:
        return 250 + 35 * files
    per_issue = {"validate_edl": 90, "render": 80, "run_checks": 80}.get(name, 0)
    return _BASE[name] + per_issue * issues + (40 * checks_listed if name == "run_checks" else 0)


def _stand_in_profiles() -> types.ModuleType:
    module = types.ModuleType("cutscene.profiles")
    short = {"quality_max": "quality", "token_min": "lean", "token_max": "max"}

    def current(config: Any = None, *, env: Any = None) -> str:
        value = getattr(config, "profile", None)
        return str(value) if value else DEFAULT_PROFILE

    def label(profile: str) -> str:
        return f"{short[profile]} ({profile})"

    def settings(profile: Any = None) -> Any:
        return types.SimpleNamespace(transcript_budget_tokens=6000, checks_detail="failures")

    module.current = current  # type: ignore[attr-defined]
    module.label = label  # type: ignore[attr-defined]
    module.settings = settings  # type: ignore[attr-defined]
    module.budget_for = _stand_in_budget_for  # type: ignore[attr-defined]
    module.ERROR_BUDGET = 500  # type: ignore[attr-defined]
    return module


@pytest.fixture(scope="module")
def profiles_module() -> Any:
    """The real ``cutscene.profiles`` when it imports, else the stand-in."""
    try:
        import cutscene.profiles as real
    except ImportError:
        stand_in = _stand_in_profiles()
        saved = sys.modules.get("cutscene.profiles")
        sys.modules["cutscene.profiles"] = stand_in
        yield stand_in
        if saved is None:
            sys.modules.pop("cutscene.profiles", None)
        else:
            sys.modules["cutscene.profiles"] = saved
        return
    yield real


def _base_config(root: Path) -> Config:
    return explicit_config(
        [root], root / "out", base_dir=root, pack_dirs=[REPO_ROOT / "packs"], env={}
    )


def _limit_s() -> float:
    """60 s, scaled by how far the 1-minute load average is over the CPU count on a shared machine."""
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = 0.0
    cpus = os.cpu_count() or 1
    return demo.DEMO_LIMIT_S * max(1.0, load / cpus)


@pytest.fixture(scope="module")
def demo_run(
    synth_set: Any, tmp_path_factory: pytest.TempPathFactory, profiles_module: Any
) -> tuple[demo.DemoReport, Path, Any]:
    out = tmp_path_factory.mktemp("demo") / "project"
    config = _base_config(synth_set.root)
    seen: list[tuple[float, float | None, str]] = []
    report = demo.run_demo(
        out,
        config=config,
        media_root=synth_set.root,
        edits_dir=REPO_ROOT / "examples" / "edl",
        progress=lambda done, total, message: seen.append((done, total, message)),
    )
    return report, out, seen


# ---------------------------------------------------------------- the whole loop


@pytest.mark.slow
@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_every_step_is_ok_within_budget_and_logged(
    demo_run: tuple[demo.DemoReport, Path, Any], profiles_module: Any
) -> None:
    report, out, seen = demo_run
    # Until 8.0 item 4 lands, the default sheet of six clips is over the
    # profile's image budget; that is the only failure allowed here.
    failures = [
        (s.name, s.status, s.summary)
        for s in report.steps
        if s.status != "ok"
        and not (s.name == "contact_sheet" and s.summary.startswith("image over budget:"))
    ]
    assert not failures

    names = [s.name for s in report.steps]
    head = ["probe", "transcribe", "beat_grid", "load_context", "contact_sheet"]
    assert names[:5] == head, names
    assert names[-1] == "estimate_cost"
    edits = ("lineup", "ramp", "talking_head", "talking_head_pack")
    if demo._render_is_compound():
        assert [n for n in names if n.startswith("render ")] == [f"render {x}" for x in edits]
    else:
        for x in edits:
            i = names.index(f"validate_edl {x}")
            assert names[i + 1 : i + 3] == [f"render {x}", f"run_checks {x}"]
    exports = [n for n in names if n.startswith("export ")]
    assert exports[:2] == ["export srt", "export fcpxml"]

    # Every summary is one line; the progress callback saw every step.
    assert all("\n" not in s.summary and s.summary for s in report.steps)
    assert len(seen) == len(report.steps)
    assert seen[-1][0] == seen[-1][1] == len(report.steps)

    # Tokens handed are the sum of the steps, and the sheet's image is counted.
    assert report.handed_tokens == sum(s.tokens for s in report.steps)
    assert report.image_tokens == sum(s.image_tokens for s in report.steps)
    sheet = next(s for s in report.steps if s.name == "contact_sheet")
    assert sheet.image_tokens > 0
    assert report.profile == profiles_module.current(None)

    # One call-log line per step, naming the step's tool and status.
    lines = [json.loads(x) for x in Path(report.call_log).read_text().splitlines() if x.strip()]
    assert Path(report.call_log) == out / "calls.jsonl"
    assert len(lines) == len(report.steps)
    tools = sorted(line["tool"] for line in lines)
    assert tools == sorted(s.name.split(" ", 1)[0] for s in report.steps)
    assert all(line["status"] == "ok" for line in lines)
    assert report.ok == all(s.status == "ok" for s in report.steps)

    # The files it made exist; renders and exports land under out/.
    for path in report.outputs:
        assert Path(path).exists(), path
    mp4s = [p for p in report.outputs if p.endswith(".mp4")]
    assert len(mp4s) == 7  # lineup 1, ramp 2, talking_head 2, talking_head_pack 2
    assert all(Path(p).is_relative_to(out / "out") for p in mp4s)


@pytest.mark.slow
@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_the_whole_loop_is_ok_with_the_sheet_within_its_image_budget(
    demo_run: tuple[demo.DemoReport, Path, Any], profiles_module: Any
) -> None:
    report, _, _ = demo_run
    sheet = next(s for s in report.steps if s.name == "contact_sheet")
    assert sheet.image_tokens <= profiles_module.settings(None).sheet_image_budget
    assert report.ok, [(s.name, s.summary) for s in report.steps if s.status != "ok"]


@pytest.mark.slow
@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_the_demo_finishes_within_its_time_limit(
    demo_run: tuple[demo.DemoReport, Path, Any],
) -> None:
    report, _, _ = demo_run
    assert report.elapsed_s > 0
    assert report.elapsed_s < _limit_s(), (report.elapsed_s, os.getloadavg())


@pytest.mark.slow
@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_each_step_token_count_matches_its_envelope(
    demo_run: tuple[demo.DemoReport, Path, Any], profiles_module: Any
) -> None:
    report, _, _ = demo_run
    budgets = {
        "probe": profiles_module.budget_for("probe"),
        "beat_grid": profiles_module.budget_for("beat_grid"),
        "contact_sheet": profiles_module.budget_for("contact_sheet", files=6),
        "export": profiles_module.budget_for("export"),
        "estimate_cost": profiles_module.budget_for("estimate_cost"),
        "render": profiles_module.budget_for("render"),
        "validate_edl": profiles_module.budget_for("validate_edl"),
        "run_checks": profiles_module.budget_for("run_checks", issues=20, checks_listed=40),
    }
    for step in report.steps:
        tool = step.name.split(" ", 1)[0]
        if tool in budgets:
            assert 0 < step.tokens <= budgets[tool], (step.name, step.tokens, budgets[tool])


@pytest.mark.slow
@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_the_printout_names_steps_totals_profile_and_files(
    demo_run: tuple[demo.DemoReport, Path, Any], profiles_module: Any
) -> None:
    report, out, _ = demo_run
    text = demo.format_report(report, cwd=out)
    lines = text.splitlines()
    for step in report.steps:
        assert any(
            line.startswith(step.name) and f"{step.tokens:,d} tokens" in line for line in lines
        )
    assert f"tokens handed: {report.handed_tokens:,}" in lines
    assert f"image tokens: {report.image_tokens:,}" in lines
    assert demo.MODEL_TOKENS_LINE in lines
    assert f"profile: {profiles_module.label(report.profile)}" in lines
    assert "call log: calls.jsonl" in lines
    assert any(line.startswith("  out/lineup/") and line.endswith(".mp4") for line in lines)
    assert (lines[-1] if lines else "").startswith("call log")

    # The JSON form is the report model.
    again = demo.DemoReport.model_validate(json.loads(json.dumps(report.to_json_dict())))
    assert again == report


# ---------------------------------------------------------------- the sample set


def _write_sample(folder: Path, synth_set: Any, *, break_hash: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for rel in ("clips/wide.mp4", "audio/music.wav"):
        src = synth_set.root / rel
        dest = folder / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        files.append(
            {
                "path": rel,
                "sha256": "0" * 64 if break_hash else demo._sha256(dest),
                "size_bytes": dest.stat().st_size,
                "kind": "video" if rel.endswith(".mp4") else "audio",
                "role": "lineup" if rel.endswith(".mp4") else "music",
            }
        )
    (folder / "LICENSE.md").write_text("Media license for the test.\n")
    manifest = {
        "schema": "sample/1",
        "license": "LICENSE.md",
        "rights_holder": "The test",
        "files": files,
        "edits": ["../demo/lineup_reel.json"],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))


def test_a_missing_sample_set_is_unavailable_and_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles_module: Any
) -> None:
    monkeypatch.setattr(demo, "_sample_root", lambda: tmp_path / "examples" / "media")
    called: list[str] = []
    monkeypatch.setattr(demo, "call_tool", lambda *a, **k: called.append("x"))
    with pytest.raises(Unavailable) as caught:
        demo.run_demo(tmp_path / "out", config=_base_config(tmp_path))
    assert caught.value.code == "sample_set_missing"
    assert caught.value.status == "unavailable"
    assert "sample set" in caught.value.message
    assert caught.value.fix
    assert called == []
    assert not (tmp_path / "out" / "calls.jsonl").exists()


def test_a_manifest_that_is_not_sample_1_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles_module: Any
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    (media / "manifest.json").write_text(json.dumps({"files": []}))
    monkeypatch.setattr(demo, "_sample_root", lambda: media)
    with pytest.raises(Unavailable) as caught:
        demo.run_demo(tmp_path / "out", config=_base_config(tmp_path))
    assert caught.value.code == "sample_set_missing"
    assert "sample/1" in caught.value.message


@pytest.mark.needs_ffmpeg
def test_the_sample_set_is_checked_against_its_manifest(
    synth_set: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = tmp_path / "good" / "media"
    _write_sample(good, synth_set)
    monkeypatch.setattr(demo, "_sample_root", lambda: good)
    media = demo._sample_media()
    assert media.sample and not media.generated
    assert media.files == ["LICENSE.md", "audio/music.wav", "clips/wide.mp4", "manifest.json"]
    assert media.edits == [(good / "../demo/lineup_reel.json").resolve()]

    bad = tmp_path / "bad" / "media"
    _write_sample(bad, synth_set, break_hash=True)
    monkeypatch.setattr(demo, "_sample_root", lambda: bad)
    with pytest.raises(Unavailable) as caught:
        demo._sample_media()
    assert caught.value.code == "sample_set_missing"
    assert "clips/wide.mp4" in caught.value.message


def test_the_cli_reports_a_missing_sample_set_with_exit_4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profiles_module: Any,
) -> None:
    from cutscene import cli

    monkeypatch.setattr(demo, "_sample_root", lambda: tmp_path / "nothing")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    code = cli.main(["demo", "--out", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 4
    assert "sample set" in captured.err
    assert "fix:" in captured.err


def test_the_demo_command_is_registered() -> None:
    load_commands("demo")
    spec = get_command("demo")
    assert spec is not None
    assert spec.fn is demo.demo_command


# ---------------------------------------------------------------- inputs and budgets


def test_the_demo_folder_must_be_outside_the_media_folder(
    tmp_path: Path, profiles_module: Any
) -> None:
    media = tmp_path / "media"
    (media / "clips").mkdir(parents=True)
    with pytest.raises(InvalidInput) as caught:
        demo.run_demo(media / "demo", config=_base_config(tmp_path), media_root=media)
    assert "outside the media folder" in caught.value.message
    assert caught.value.fix == "pass --out out/demo"


def test_a_demo_folder_with_other_files_is_refused_and_left_alone(
    tmp_path: Path, profiles_module: Any
) -> None:
    media = tmp_path / "media"
    (media / "clips").mkdir(parents=True)
    (media / "clips" / "a.mp4").write_bytes(b"set")
    edits = tmp_path / "edits"
    edits.mkdir()
    (edits / "lineup.json").write_text(json.dumps({"schema": "edl/1"}))
    busy = tmp_path / "busy"
    (busy / "clips").mkdir(parents=True)
    (busy / "clips" / "a.mp4").write_bytes(b"mine")
    with pytest.raises(InvalidInput) as caught:
        demo.run_demo(busy, config=_base_config(tmp_path), media_root=media, edits_dir=edits)
    assert "already holds files" in caught.value.message
    assert (busy / "clips" / "a.mp4").read_bytes() == b"mine"
    assert not (busy / "calls.jsonl").exists()

    a_file = tmp_path / "a_file"
    a_file.write_text("x")
    with pytest.raises(InvalidInput) as caught:
        demo.run_demo(a_file, config=_base_config(tmp_path), media_root=media, edits_dir=edits)
    assert "is a file" in caught.value.message


def test_a_sheet_image_over_the_profile_budget_fails_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles_module: Any
) -> None:
    from cutscene.tools.registry import Envelope

    result: dict[str, Any] = {
        "png": "out/sheet.png",
        "width": 1300,
        "height": 1148,
        "times": [0.0],
        "image_tokens": {"anthropic": 1927},
    }
    monkeypatch.setattr(
        demo, "call_tool", lambda *_a, **_k: Envelope(status="ok", result=result, elapsed_ms=1)
    )
    run = _fake_run(tmp_path, profiles_module)
    step, _ = demo._step(run, "contact_sheet", "contact_sheet", {"paths": ["clips"]})
    limit = profiles_module.settings(run.ctx.config).sheet_image_budget
    assert step.image_tokens == 1927
    assert (step.status == "error") == (1927 > limit)
    if 1927 > limit:
        assert step.summary.startswith(f"image over budget: 1927 image tokens against {limit};")


def test_an_edits_folder_without_edit_lists_is_invalid(
    tmp_path: Path, profiles_module: Any
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    (media / "a.wav").write_bytes(b"")
    empty = tmp_path / "edits"
    empty.mkdir()
    (empty / "not_an_edit.json").write_text(json.dumps({"schema": "post/1"}))
    with pytest.raises(InvalidInput) as caught:
        demo.run_demo(
            tmp_path / "out", config=_base_config(tmp_path), media_root=media, edits_dir=empty
        )
    assert "no edl/1 edit list" in caught.value.message


@pytest.mark.needs_ffmpeg
def test_a_step_over_its_budget_is_a_failed_step(
    synth_set: Any, tmp_path: Path, profiles_module: Any
) -> None:
    load_tools()
    config = _base_config(synth_set.root)
    ctx = ToolContext.create(config, call_log=tmp_path / "calls.jsonl", surface="test")
    tight = types.SimpleNamespace(
        budget_for=lambda name, **_: 5,
        settings=profiles_module.settings,
        ERROR_BUDGET=500,
    )
    run = demo._Run(
        ctx=ctx,
        profiles=tight,  # type: ignore[arg-type]
        generated=True,
        project=synth_set.root,
        progress=None,
        total=1,
    )
    step, result = demo._step(run, "beat_grid", "beat_grid", {"track": "audio/music.wav"})
    assert result is not None and result["bpm"] > 0
    assert step.status == "error"
    assert step.summary.startswith(f"over budget: {step.tokens} tokens against 5;")

    roomy = types.SimpleNamespace(
        budget_for=profiles_module.budget_for, settings=profiles_module.settings, ERROR_BUDGET=500
    )
    run = demo._Run(
        ctx=ctx,
        profiles=roomy,  # type: ignore[arg-type]
        generated=True,
        project=synth_set.root,
        progress=None,
        total=1,
    )
    step, _ = demo._step(run, "beat_grid", "beat_grid", {"track": "audio/music.wav"})
    assert step.status == "ok"
    assert " BPM, 16 beats," in step.summary

    step, result = demo._step(run, "beat_grid", "beat_grid", {"track": "/outside/x.wav"})
    assert result is None
    assert step.status == "refused"
    assert step.summary.startswith("path_outside_roots")
    assert step.tokens <= 500


def test_spec_formats_follow_the_edit_names() -> None:
    assert demo._spec_for("lineup_reel") == {"format": "lineup"}
    assert demo._spec_for("ramp") == {"format": "ramp"}
    assert demo._spec_for("talking_head_pack") == {"format": "talking_head"}
    assert demo._spec_for("grade_match") == {"format": "grade"}
    assert demo._spec_for("something_else") == {"format": "free"}


def test_the_report_model_is_compact_and_strict() -> None:
    step = demo.DemoStep(
        name="probe", status="ok", elapsed_ms=12, summary="2 media files", tokens=40
    )
    assert step.image_tokens == 0
    with pytest.raises(ValueError):
        demo.DemoStep(name="probe", status="fine", elapsed_ms=1, summary="x", tokens=1)
    report = demo.DemoReport(
        steps=[step],
        outputs=[],
        elapsed_s=0.5,
        ok=True,
        profile=DEFAULT_PROFILE,
        handed_tokens=40,
        image_tokens=0,
        call_log="calls.jsonl",
    )
    assert json_tokens(report.to_json_dict()) < 200


# ---------------------------------------------------------------- the demo's own edit lists


def test_the_demo_edit_lists_and_post_parse() -> None:
    folder = REPO_ROOT / "examples" / "demo"
    edits = sorted(folder.glob("*.json"))
    assert [p.stem for p in edits] == ["carousel", "lineup_reel", "ramp_reel"]
    for path in edits:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["schema"] == "post/1":
            post = Post.model_validate(doc)
            assert post.width == 1080 and post.height == 1350
            assert all(s.alt for s in post.slides)
            continue
        edl = e.Edl.model_validate(doc)
        assert demo._spec_for(path.stem)["format"] in ("lineup", "ramp")
        assert all(
            src.path.split("/", 1)[0] in ("clips", "photos", "audio")
            for src in edl.sources.values()
        )
        assert edl.audio.music is not None and edl.audio.music.file == "audio/beat_125bpm.m4a"
        lay = e.layout(edl)
        # Every cut lands within one frame of a 0.48 s beat of the 125 BPM track.
        for t in lay.cut_times[1:-1]:
            beats = t / 0.48
            assert abs(beats - round(beats)) * 0.48 <= 1 / 30 + 1e-9, (path.stem, t)
        for seg in edl.video:
            if isinstance(seg, e.ClipSegment):
                fps = 60000 / 1001 if seg.source == "leaves" else 30000 / 1001
                assert fps * e.slowest_speed(seg) >= 23.976, (path.stem, seg.id)
        for rendition in edl.output_renditions():
            assert rendition.width <= 360 and rendition.height <= 640


# ---------------------------------------------------------------- the compound render (8.0 item 5)


def _fake_run(tmp_path: Path, profiles_module: Any) -> demo._Run:
    config = _base_config(tmp_path)
    ctx = ToolContext.create(config, surface="test")
    return demo._Run(
        ctx=ctx, profiles=profiles_module, generated=True, project=tmp_path, progress=None, total=1
    )


def test_a_compound_render_is_one_step_and_its_failure_fails_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles_module: Any
) -> None:
    from cutscene.tools.registry import Envelope

    seen: list[tuple[str, dict[str, Any]]] = []
    results = {
        "good": {
            "draft": False,
            "frames": 210,
            "duration_s": 7.0,
            "files": [
                {
                    "rendition": "master",
                    "path": "out/good/good_master.mp4",
                    "width": 360,
                    "height": 640,
                }
            ],
            "plan": "out/good/plan.json",
            "cuts": 7,
            "ok": True,
            "review_sheet": "out/good/review.png",
            "checks": {"passed": 17, "total": 17},
        },
        "lineup_bad": {
            "draft": False,
            "frames": 210,
            "duration_s": 7.0,
            "plan": "out/lineup_bad/plan.json",
            "cuts": 7,
            "ok": False,
            "stage": "checks",
            "problems": [
                {"name": "true_peak", "detail": "True peak 2.2 dBTP is 3.2 dB over the ceiling."}
            ],
        },
    }

    def fake_call(name: str, payload: dict[str, Any], ctx: Any) -> Envelope:
        seen.append((name, payload))
        key = payload["out_dir"].split("/")[-1]
        return Envelope(status="ok", result=results[key], elapsed_ms=5)

    monkeypatch.setattr(demo, "call_tool", fake_call)
    run = _fake_run(tmp_path, profiles_module)

    good = demo._one_edit(run, "good", {"schema": "edl/1"}, compound=True)
    assert [s.name for s in good.steps] == ["render good"]
    assert good.steps[0].status == "ok"
    assert "checks 17 of 17 passed" in good.steps[0].summary
    assert good.outputs == [
        str(tmp_path / "out/good/good_master.mp4"),
        str(tmp_path / "out/good/review.png"),
    ]

    bad = demo._one_edit(run, "lineup_bad", {"schema": "edl/1"}, compound=True)
    assert bad.steps[0].status == "error"
    assert bad.steps[0].summary.startswith("stopped at checks: 1 problem(s); first: true_peak")

    name, payload = seen[0]
    assert name == "render"
    assert payload["draft"] is False and payload["overwrite"] is True
    assert payload["spec"] == {"format": "free"}
    assert seen[1][1]["spec"] == {"format": "lineup"}


def test_the_demo_renders_through_the_compound_render() -> None:
    assert demo._render_is_compound()


def test_the_demo_runs_under_the_configured_profile(tmp_path: Path) -> None:
    config = _base_config(tmp_path).model_copy(update={"profile": "token_min"})
    built = demo._project_config(config, tmp_path / "project")
    assert built.profile == "token_min"  # type: ignore[attr-defined]


def test_the_command_prints_a_table_or_one_json_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profiles_module: Any,
) -> None:
    canned = demo.DemoReport(
        steps=[
            demo.DemoStep(
                name="probe", status="ok", elapsed_ms=40, summary="16 media files", tokens=463
            ),
            demo.DemoStep(
                name="run_checks lineup_reel",
                status="error",
                elapsed_ms=9000,
                summary="2 failed, 0 skipped of 17: no_clipping, true_peak",
                tokens=165,
            ),
        ],
        outputs=[str(tmp_path / "out" / "demo" / "out" / "lineup_reel" / "lineup_reel_master.mp4")],
        elapsed_s=34.0,
        ok=False,
        profile=DEFAULT_PROFILE,
        handed_tokens=628,
        image_tokens=0,
        call_log=str(tmp_path / "out" / "demo" / "calls.jsonl"),
    )
    asked: list[Path] = []

    def fake_run(out: Path, **_: Any) -> demo.DemoReport:
        asked.append(out)
        return canned

    monkeypatch.setattr(demo, "run_demo", fake_run)
    monkeypatch.chdir(tmp_path)
    ctx = ToolContext.create(_base_config(tmp_path), surface="cli")

    assert demo.demo_command(["--out", "out/demo"], ctx) == 1
    text = capsys.readouterr().out
    assert asked[-1] == tmp_path / "out" / "demo"
    assert "result: 1 step(s) failed: run_checks lineup_reel" in text
    assert "  out/demo/out/lineup_reel/lineup_reel_master.mp4" in text
    assert demo.MODEL_TOKENS_LINE in text

    assert demo.demo_command(["--json"], ctx) == 1
    out = capsys.readouterr().out
    assert asked[-1] == tmp_path / "out" / "demo"
    assert out.count("\n") == 1
    assert demo.DemoReport.model_validate(json.loads(out)) == canned


def test_a_render_line_counts_hard_checks_apart_from_style_targets(tmp_path: Path) -> None:
    report = {
        "checks": [
            {"name": "container", "layer": "delivery", "hard": True, "ok": True},
            {"name": "loudness", "layer": "delivery", "hard": True, "ok": True},
            {"name": "style_dissolve_share", "layer": "style", "hard": False, "ok": False},
            {"name": "style_cuts_per_minute", "layer": "style", "hard": False, "ok": True},
            {"name": "style_punch_in_median", "layer": "style", "hard": False, "skipped": "x"},
        ]
    }
    (tmp_path / "checks.json").write_text(json.dumps(report), encoding="utf-8")
    result = {
        "files": [{}],
        "frames": 30,
        "duration_s": 1.0,
        "checks": {"passed": 3, "total": 5, "report": "checks.json"},
    }
    line = demo._summary("render", result, base=tmp_path)
    assert line.endswith("hard checks 2 of 2, style targets 1 of 3")
    # Without a readable report the line falls back to the counts in the result.
    assert demo._summary("render", result, base=tmp_path / "missing").endswith(
        "checks 3 of 5 passed"
    )
    assert demo._summary("render", result).endswith("checks 3 of 5 passed")


def test_the_estimate_line_names_the_model_it_priced() -> None:
    result = {
        "label": "range from 3 reference jobs (min, max), not a forecast",
        "total_tokens": {"low": 2_008_000, "high": 9_793_000},
        "list_usd": {"low": 0.37, "high": 1.76},
    }
    line = demo._summary("estimate_cost", result, payload={"model": "claude-sonnet-5-5"})
    assert line.endswith("$0.37 to $1.76 at claude-sonnet-5-5 list prices")
    assert demo._summary("estimate_cost", result).endswith("$0.37 to $1.76")

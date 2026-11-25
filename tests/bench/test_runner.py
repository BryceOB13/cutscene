"""Tests for the benchmark runner (module B1: bench/runner.py), with the mock adapter: no model, no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _b1_fixtures import (
    CALL_LOG,
    CLAUDE_TRANSCRIPT,
    CODEX_TRANSCRIPT,
    HAS_FFMPEG,
    BenchEnv,
    make_env,
    profiles_module,
)

from cutscene.bench.adapters import make_adapter
from cutscene.bench.runner import (
    RunSpec,
    build_matrix,
    count_readbacks,
    effective_outcome,
    record_field,
    run_matrix,
    run_one,
    summarize_call_log,
)
from cutscene.schemas.results import RunRecord, read_ledger
from cutscene.schemas.task import Limits

__all__ = ["profiles_module"]

ffmpeg_only = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> BenchEnv:
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    return make_env(tmp_path_factory.mktemp("bench_runner"))


def _spec(env: BenchEnv, **kw: Any) -> RunSpec:
    base: dict[str, Any] = {
        "suite": "runner",
        "task": "talking_head",
        "model": "mock",
        "harness": "mock",
        "variant": "tooled",
        "rep": 1,
        "limits": Limits(minutes=5),
        "footage": str(env.synthetic),
    }
    base.update(kw)
    return RunSpec(**base)


def test_matrix_runs_every_cell_once_before_any_second_rep() -> None:
    specs = build_matrix(
        ["talking_head", "lineup_reel"],
        ["mock", "codex:gpt-6-luna", "claude-opus-5-5"],
        variants=["tooled", "mcp"],
        reps=3,
        suite="m",
        seed=7,
    )
    cells = 2 * 3 * 2
    assert len(specs) == cells * 3
    assert [s.rep for s in specs] == [1] * cells + [2] * cells + [3] * cells
    first = [(s.task, s.model, s.variant) for s in specs[:cells]]
    assert len(set(first)) == cells
    assert first != [(s.task, s.model, s.variant) for s in specs[cells : 2 * cells]]
    again = build_matrix(
        ["talking_head", "lineup_reel"],
        ["mock", "codex:gpt-6-luna", "claude-opus-5-5"],
        variants=["tooled", "mcp"],
        reps=3,
        suite="m",
        seed=7,
    )
    assert [s.run_id() for s in again] == [s.run_id() for s in specs]
    harness = {s.model: s.harness for s in specs}
    assert harness == {"mock": "mock", "gpt-6-luna": "codex", "claude-opus-5-5": "claude-code"}


def test_run_id_names_the_cell() -> None:
    spec = RunSpec(
        suite="s1",
        task="talking_head",
        model="gpt-6.1-sol",
        harness="codex",
        variant="raw",
        profile="token_min",
        guide=False,
        rep=2,
        attempt=3,
        footage="synthetic",
    )
    assert spec.run_id() == "s1-talking_head-gpt-6.1-sol-raw-token_min-noguide-r2-a3"
    assert (
        RunSpec(
            suite="s", task="t1", model="m", harness="mock", variant="mcp", rep=1, footage="x"
        ).run_id()
        == "s-t1-m-mcp-quality_max-r1-a1"
    )


def test_call_log_summary_skips_the_header(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    log.write_text(CALL_LOG, encoding="utf-8")
    summary = summarize_call_log(log)
    assert summary.handed.tool_calls == 8
    assert summary.handed.tool_list_tokens == 2464
    assert summary.handed.result_tokens == 310 + 1400 + 180 + 220 + 380 + 300 + 110 + 260
    assert summary.handed.image_tokens == 1645 and summary.handed.sheets == 1
    assert summary.handed.transcript_tokens == 1150
    assert summary.render_calls == 3
    assert summary.fix_rounds == 2
    assert summary.invalid_input_errors == 1
    assert summarize_call_log(tmp_path / "missing.jsonl").handed.tool_calls == 0


def test_readbacks_from_a_transcript(tmp_path: Path, env: BenchEnv) -> None:
    run = tmp_path / "run"
    (run / "out" / "draft").mkdir(parents=True)
    (run / "out" / "draft" / "checks.json").write_text("{}", encoding="utf-8")
    (run / "out" / "edl.json").write_text("{}", encoding="utf-8")
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(CLAUDE_TRANSCRIPT, encoding="utf-8")
    count, tokens = count_readbacks(
        make_adapter("claude-code"), transcript, run_dir=run, config=env.config
    )
    assert count == 2
    assert tokens > 0


def test_codex_shell_wrapped_cutscene_calls_are_not_readbacks(tmp_path: Path) -> None:
    from cutscene.bench.adapters import ToolCallInfo
    from cutscene.bench.runner import _is_cutscene_call

    run = tmp_path / "run"
    (run / "out" / "draft" / "draft").mkdir(parents=True)
    (run / "out" / "draft" / "draft" / "checks.json").write_text("{}", encoding="utf-8")
    transcript = tmp_path / "codex.jsonl"
    transcript.write_text(CODEX_TRANSCRIPT, encoding="utf-8")
    adapter = make_adapter("codex")
    calls = list(adapter.tool_calls(transcript))
    assert [_is_cutscene_call(c) for c in calls] == [True, False, True, False]
    count, tokens = count_readbacks(adapter, transcript, run_dir=run, config=None)  # type: ignore[arg-type]
    assert count == 2  # the mixed pipeline that reads checks.json, and the cache read
    assert tokens == calls[1].result_tokens + calls[3].result_tokens

    def shell(command: str) -> bool:
        return _is_cutscene_call(ToolCallInfo(name="command_execution", arguments=command))

    assert shell("cutscene probe footage")
    assert shell("/bin/bash -lc 'bin/cutscene validate edl.json; ./bin/cutscene render edl.json'")
    assert shell("/usr/bin/env zsh -c 'cutscene check out/draft --spec task.toml'")
    assert not shell("/bin/zsh -lc 'cutscene check out/draft | head -5'")
    assert not shell("/bin/zsh -lc 'cd out && cutscene check draft'")
    assert not shell("/bin/zsh -lc 'cat receipt.json'")
    assert not shell("python3 cutscene.py")


@ffmpeg_only
def test_warm_transcripts_reuses_the_set_cache_and_copies_only_the_runs_clips(
    tmp_path: Path, env: BenchEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.bench.runner import _copy_footage, _warm_transcripts
    from cutscene.bench.sets import load_manifest
    from cutscene.config import explicit_config
    from cutscene.core.asr.fixture import FixtureEngine
    from cutscene.core.transcribe import cached_transcript, transcribe_file
    from cutscene.schemas.transcript import Transcript

    manifest = load_manifest(env.synthetic)
    config = env.config.model_copy(update={"cache_dir": tmp_path / "harness-cache"})
    # Unrelated footage in the harness cache must never reach a run.
    (tmp_path / "harness-cache" / "transcribe").mkdir(parents=True)
    (tmp_path / "harness-cache" / "transcribe" / "feedfacefeedface.json").write_text(
        "{}", encoding="utf-8"
    )

    def warm(name: str) -> tuple[str, Path]:
        run = tmp_path / name
        run.mkdir()
        _copy_footage(manifest, run)
        return _warm_transcripts(manifest, run, config), run

    first, run1 = warm("run1")
    done, total = (int(x) for x in first.split(" in the run cache")[0].split(" of "))
    # The fixture engine knows the generated set's speech files only (3 of its 8 files with sound).
    assert 0 < done <= total and ", 0 from the set cache" in first

    # The second run calls the recognizer only for the files it could not transcribe the first
    # time: every transcript it made comes from the set cache.
    made = {
        Path(Transcript.from_json(p.read_bytes()).extra["cache"]["path"]).name
        for p in (run1 / "out" / ".cache" / "transcribe").glob("*.json")
    }
    assert len(made) == done
    asked: list[str] = []
    original = FixtureEngine.transcribe

    def counting(self: Any, path: Path, **kw: Any) -> Any:
        asked.append(Path(path).name)
        return original(self, path, **kw)

    monkeypatch.setattr(FixtureEngine, "transcribe", counting)
    second, run2 = warm("run2")
    assert second.startswith(f"{done} of {total} in the run cache, {done} from the set cache")
    assert asked and not made & set(asked)

    run_cfg = explicit_config(
        [run2], run2 / "out", base_dir=run2, cache_dir=run2 / "out" / ".cache"
    ).model_copy(update={"asr_engine": "fixture"})
    entries = sorted((run2 / "out" / ".cache" / "transcribe").glob("*.json"))
    assert len(entries) == done
    for entry in entries:
        meta = Transcript.from_json(entry.read_bytes()).extra["cache"]
        assert Path(meta["path"]).is_relative_to((run2 / "footage").resolve())
    clips = [
        f.path
        for f in manifest.files
        if f.duration_s and f.role not in ("transcript", "beats", "photo")
    ]
    hits = 0
    for clip in clips:
        if cached_transcript(run2 / "footage" / clip, run_cfg) is None:
            continue
        # A transcribe call on the clone inside the run answers from the seeded entry.
        transcribe_file(run2 / "footage" / clip, config=run_cfg)
        hits += 1
    assert hits == done


@ffmpeg_only
def test_a_lean_mcp_mock_run_records_the_profile_and_validates(
    env: BenchEnv, profiles_module: Any
) -> None:
    spec = _spec(env, variant="mcp", profile="token_min")
    record = run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert record.outcome == "finished" and record.tokens.total == 0
    assert record.profile == "token_min"
    lines = read_ledger(env.ledger)
    stored = [r for r in lines if r.run_id == spec.run_id()]
    assert (
        len(stored) == 1
        and RunRecord.model_validate(stored[0].model_dump(by_alias=True)) == stored[0]
    )
    run_dir = env.work / "runs" / spec.run_id()
    command = json.loads((run_dir / ".mcp-command.json").read_text(encoding="utf-8"))["command"]
    assert command[command.index("--profile") + 1] == "lean"
    assert "--no-user-config" in command and command[command.index("--out") + 1].endswith("/out")
    assert record_field(record, "guide_sha256") == profiles_module.guide_sha256("token_min")
    assert record_field(record, "pool_clips") == 6 and record_field(record, "outputs_planned") == 1
    assert record_field(record, "budget_tokens") is not None
    assert (
        record.extra["features"]["profile"] == "token_min"
        and record.extra["features"]["mcp"] is True
    )
    assert record.footage_manifest_sha256 and record.brief_sha256
    assert record.rendered_by == "cutscene" and record.checks_total > 1
    assert record.estimate is not None and record.estimate.basis == "reference_range"
    assert record.handed is not None and record.handed.tool_calls == 0
    assert "mcp" in record.capabilities
    logs = env.work / "logs" / spec.run_id()
    assert (logs / "transcript.jsonl").is_file() and (logs / "stderr.txt").is_file()
    assert not (run_dir / "transcript.jsonl").exists()


@ffmpeg_only
def test_a_usage_limit_is_an_unscored_outage_and_is_retried(
    env: BenchEnv, profiles_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUTSCENE_MOCK_OUTAGE", "usage_limit")
    waits: list[float] = []
    spec = _spec(env, suite="outage")
    records = run_matrix(
        [spec],
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sleep=waits.append,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert [r.attempt for r in records] == [1, 2, 3, 4]
    assert all(r.outcome == "aborted_outage" and r.scored is False for r in records)
    assert records[0].outage_kind == "usage_limit"
    assert len(waits) == 3 and all(0 <= w <= 120 for w in waits)
    assert len([r for r in read_ledger(env.ledger) if r.suite == "outage"]) == 4


@ffmpeg_only
def test_a_run_past_its_time_limit_is_capped_by_time(
    env: BenchEnv, profiles_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUTSCENE_MOCK_SLEEP_S", "30")
    spec = _spec(env, suite="timeout", limits=Limits(minutes=0.04))
    record = run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert record.outcome == "timeout" and record.capped_by == "time"
    assert record.wall_minutes < 0.5
    assert record.passed is False and record.hard_ok is None
    assert effective_outcome(record) == "timeout"


@ffmpeg_only
def test_a_finished_run_in_the_ledger_is_skipped(env: BenchEnv, profiles_module: Any) -> None:
    spec = _spec(env, suite="resume", variant="lean")
    first = run_matrix(
        [spec],
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert len(first) == 1 and first[0].outcome == "finished"
    second = run_matrix(
        [spec],
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert second == []


@ffmpeg_only
def test_bench_status_prints_one_line_per_cell(
    env: BenchEnv, profiles_module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.bench.runner import bench_status
    from cutscene.tools.registry import ToolContext

    spec = _spec(env, suite="status", variant="guided")
    run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    capsys.readouterr()
    ctx = ToolContext.create(env.config, surface="test")
    assert bench_status(["--ledger", str(env.ledger), "--suite", "status"], ctx) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert "variant=guided" in lines[0] and "passed" in lines[0] and "1" in lines[0]


def test_a_long_run_id_keeps_its_rep_and_attempt_apart(tmp_path: Path) -> None:
    from cutscene.bench.isolation import make_run_dir

    base = RunSpec(
        suite="a_nightly_comparison_suite_with_a_long_name",
        task="talking_head",
        model="claude-opus-5-5-20261101",
        harness="claude-code",
        variant="tooled",
        rep=1,
        footage="synthetic",
    )
    ids = {
        base.run_id(),
        base.model_copy(update={"rep": 2}).run_id(),
        base.model_copy(update={"attempt": 2}).run_id(),
        base.model_copy(update={"guide": False}).run_id(),
    }
    assert len(ids) == 4
    for rid in ids:
        assert len(rid) <= 96
        assert make_run_dir(tmp_path, rid).name == rid
    assert base.run_id() == base.model_copy().run_id()


def test_build_matrix_refuses_a_variant_a_task_does_not_support() -> None:
    from cutscene.errors import InvalidInput

    with pytest.raises(InvalidInput) as caught:
        build_matrix(["revision", "talking_head"], ["mock"], variants=["raw"], suite="m")
    assert "revision raw" in caught.value.message
    assert "talking_head raw" not in caught.value.message


@ffmpeg_only
def test_a_resumed_suite_goes_on_after_a_recorded_outage(
    env: BenchEnv, profiles_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(env, suite="resume_outage", variant="lean")
    monkeypatch.setenv("CUTSCENE_MOCK_OUTAGE", "usage_limit")
    first = run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert first.outcome == "aborted_outage" and first.attempt == 1
    monkeypatch.delenv("CUTSCENE_MOCK_OUTAGE")
    kwargs: dict[str, Any] = {
        "config": env.config,
        "work_root": env.work,
        "ledger": env.ledger,
        "yes": True,
        "sets_root": env.sets,
        "say": lambda _: None,
        "sleep": lambda _: None,
    }
    resumed = run_matrix([spec], **kwargs)
    assert [(r.attempt, r.outcome) for r in resumed] == [(2, "finished")]
    assert run_matrix([spec], **kwargs) == []


def test_a_parallel_matrix_makes_every_run_folder_before_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutscene.bench.runner as runner_module

    specs = [
        RunSpec(
            suite="par",
            task="talking_head",
            model="mock",
            harness="mock",
            variant="lean",
            rep=rep,
            footage="synthetic",
        )
        for rep in (1, 2, 3)
    ]
    seen: list[list[str]] = []

    def fake_run_one(spec: RunSpec, **_: Any) -> Any:
        seen.append(sorted(p.name for p in (tmp_path / "work" / "runs").iterdir()))
        raise RuntimeError("stop after the check")

    monkeypatch.setattr(runner_module, "run_one", fake_run_one)
    with pytest.raises(RuntimeError):
        run_matrix(
            specs,
            config=None,  # type: ignore[arg-type]
            work_root=tmp_path / "work",
            ledger=tmp_path / "ledger.jsonl",
            parallel=2,
            say=lambda _: None,
        )
    assert seen and seen[0] == sorted(s.run_id() for s in specs)

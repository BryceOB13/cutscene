"""Tests for the benchmark tasks and the handoff (module B1: bench/tasks.py and tasks/).

Every task loads, carries the canary, and on the generated set its solution
passes every hard check and its negative control fails the checks named in
``must_fail``, run end to end through ``run_one`` with the ``oracle`` and
``broken`` adapters. Those runs live in one file per task
(``test_task_run_<task>.py``, marked slow), so each file stays under 60 s. The
handoff is byte-identical across repetitions, holds no date, time or absolute
path, and records the guide's sha256. The Harbor export writes a runnable task
folder, the revision task's base cut and verifier included.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from _b1_fixtures import REPO_ROOT, BenchEnv, make_env, profiles_module

from cutscene.bench.sets import load_manifest
from cutscene.bench.tasks import (
    BRIEF_NAME,
    SHELL_GUIDE,
    SHELL_GUIDE_SHA256,
    canary_line,
    guide_for,
    instruction,
    list_tasks,
    load_task_by_id,
    write_handoff,
)
from cutscene.errors import InvalidInput
from cutscene.tokens import count_tokens

__all__ = ["profiles_module"]

TASK_IDS = ("carousel", "grade_match", "lineup_reel", "ramp_reel", "revision", "talking_head")
DATE = re.compile(
    r"\b(19|20)\d\d-\d\d-\d\d\b|\b\d{1,2}:\d\d:\d\d\b|\b\d{1,2}:\d\d\s?(am|pm|AM|PM)\b|T\d\d:\d\d"
)
"""A date, a clock time with seconds or am/pm, or an ISO time. Aspect ratios such as 9:16 do not match."""
ABS_PATH = re.compile(r"(?<![\w.])/(Users|private|tmp|var|home|Volumes)/")


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> BenchEnv:
    if not shutil_ok():
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    return make_env(tmp_path_factory.mktemp("bench_tasks"))


def shutil_ok() -> bool:
    import shutil

    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def test_every_task_loads_and_carries_the_canary() -> None:
    tasks = list_tasks()
    assert tuple(t.id for t in tasks) == TASK_IDS
    canary = canary_line()
    assert "canary GUID" in canary
    guid = canary.rsplit(" ", 1)[-1]
    for task in tasks:
        assert task.canary == canary
        folder = REPO_ROOT / "tasks" / task.id
        files = [p for p in folder.rglob("*") if p.is_file()]
        assert {"task.toml", "checks.toml", "instruction.md"} <= {p.name for p in files}
        assert (folder / "solution").is_dir() and (folder / "broken").is_dir()
        for path in files:
            assert guid in path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT)
        assert task.must_fail, task.id


def test_shell_guide_is_frozen() -> None:
    assert hashlib.sha256(SHELL_GUIDE.encode("utf-8")).hexdigest() == SHELL_GUIDE_SHA256
    assert count_tokens(SHELL_GUIDE) <= 380
    assert guide_for("raw", "token_max") == SHELL_GUIDE


def test_handoffs_of_two_reps_are_equal_and_stable(env: BenchEnv, profiles_module: Any) -> None:
    footage = load_manifest(env.synthetic)
    from cutscene.packs.load import load_pack

    task = load_task_by_id("talking_head")
    pack = load_pack("example-studio", env.config)
    briefs = []
    for rep in (1, 2):
        run_dir = env.root / f"handoff_r{rep}" / "runs" / f"cell-r{rep}-a1"
        handoff = write_handoff(
            task,
            run_dir,
            variant="tooled",
            profile="quality_max",
            footage=footage,
            pack=pack,
            config=env.config,
        )
        data = (run_dir / BRIEF_NAME).read_bytes()
        assert hashlib.sha256(data).hexdigest() == handoff.brief_sha256
        text = data.decode("utf-8")
        assert DATE.search(text) is None, DATE.search(text)
        assert ABS_PATH.search(text) is None, ABS_PATH.search(text)
        assert str(run_dir) not in text and f"r{rep}-a1" not in text
        assert "solution" not in text.lower() or "solution/" not in text
        assert handoff.guide_sha256 == profiles_module.guide_sha256("quality_max")
        assert handoff.files == ["bin/cutscene", "cutscene.toml", "instruction.md", "task.toml"]
        assert not (run_dir / "checks.toml").exists() and not (run_dir / "solution").exists()
        briefs.append(data)
    assert briefs[0] == briefs[1]
    off = write_handoff(
        task,
        env.root / "handoff_off" / "runs" / "x",
        variant="mcp",
        profile="quality_max",
        footage=footage,
        pack=pack,
        config=env.config,
        guide=False,
    )
    assert off.guide_sha256 is None and off.mcp is True
    raw = write_handoff(
        task,
        env.root / "handoff_raw" / "runs" / "x",
        variant="raw",
        profile="token_min",
        footage=footage,
        pack=pack,
        config=env.config,
    )
    assert raw.guide_sha256 == SHELL_GUIDE_SHA256 and raw.tools == ["ffmpeg", "ffprobe"]


def test_brief_names_the_budget_and_rejects_unknown_variants(
    env: BenchEnv, profiles_module: Any
) -> None:
    footage = load_manifest(env.synthetic)
    task = load_task_by_id("lineup_reel")
    text = instruction(
        task, variant="tooled", profile="token_max", footage=footage, token_budget=2_000_000
    )
    assert "2,000,000 tokens" in text
    assert "Clip choice and framing are scored" in text
    assert "footage/audio/music.wav" in text
    carousel = load_task_by_id("carousel")
    with pytest.raises(InvalidInput) as caught:
        instruction(carousel, variant="raw", profile="quality_max", footage=footage)
    assert "raw" in caught.value.message


def test_harbor_export_writes_a_task_folder(env: BenchEnv, profiles_module: Any) -> None:
    from cutscene.bench.harbor import export_harbor

    task = load_task_by_id("lineup_reel")
    folder = export_harbor(task, env.root / "harbor", config=env.config)
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert names == [
        "environment/Dockerfile",
        "environment/cutscene.toml",
        "environment/task.toml",
        "instruction.md",
        "solution/edl.json",
        "solution/solve.sh",
        "task.toml",
        "tests/checks.toml",
        "tests/task.toml",
        "tests/test.sh",
    ]
    guid = canary_line().rsplit(" ", 1)[-1]
    for name in ("instruction.md", "task.toml"):
        text = (folder / name).read_text(encoding="utf-8")
        assert guid in text and ABS_PATH.search(text) is None
    test_sh = (folder / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "--task lineup_reel" in test_sh and "revision" not in test_sh
    # The verifier's config sits in /task, so the agent's relative paths resolve there.
    assert "--config /task/cutscene.verify.toml" in test_sh
    assert "COPY cutscene.toml /task/cutscene.toml" in (
        folder / "environment" / "Dockerfile"
    ).read_text(encoding="utf-8")
    assert "cutscene.toml" in (folder / "instruction.md").read_text(encoding="utf-8")
    assert 'engine = "fixture"' in (folder / "environment" / "cutscene.toml").read_text(
        encoding="utf-8"
    )
    assert os.access(folder / "solution" / "solve.sh", os.X_OK)


def test_harbor_export_of_revision_carries_the_base_cut_and_its_checks(
    env: BenchEnv, profiles_module: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.bench.harbor import export_harbor, verify_revision

    task = load_task_by_id("revision")
    folder = export_harbor(task, env.root / "harbor", config=env.config)
    source = REPO_ROOT / "tasks" / "revision"
    for where in ("environment/base", "tests/base"):
        for name in ("edl.json", "notes.json"):
            assert (folder / where / name).read_bytes() == (source / "base" / name).read_bytes()
    docker = (folder / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY base /task/base" in docker
    assert "cutscene render base/edl.json --out-dir out/base --no-draft" in docker
    assert "chmod -R a-w base" in docker
    test_sh = (folder / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "--task revision" in test_sh
    assert "from cutscene.bench.harbor import verify_revision" in test_sh
    assert '"$here" /task /tmp/verify/final /tmp/verify' in test_sh
    assert "exit $status" in test_sh

    # The verifier step, run here on the oracle's and the broken control's files.
    for control, expected in (("solution", 0), ("broken", 1)):
        task_dir = tmp_path / control
        task_dir.mkdir()
        for name in ("edl.json", "notes.json"):
            (task_dir / name).write_bytes((source / control / name).read_bytes())
        code = verify_revision(
            [str(folder / "tests"), str(task_dir), str(tmp_path / "none"), str(tmp_path / "w")]
        )
        line = json.loads(capsys.readouterr().out)
        assert code == expected, (control, line)
        assert set(line["checks"]) == {
            "revision_answered",
            "revision_direction",
            "revision_untouched",
            "revision_voice_unchanged",
        }
        if control == "broken":
            assert line["checks"]["revision_direction"] is False
    # An agent that rewrites every note in its own notes.json still gets the harness's notes.
    cheat = tmp_path / "cheat"
    cheat.mkdir()
    (cheat / "edl.json").write_bytes((source / "base" / "edl.json").read_bytes())
    notes = json.loads((source / "solution" / "notes.json").read_text(encoding="utf-8"))
    for note in notes["notes"]:
        note["fix"] = "other"
    (cheat / "notes.json").write_text(json.dumps(notes), encoding="utf-8")
    assert verify_revision([str(folder / "tests"), str(cheat), str(tmp_path), str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["checks"]["revision_direction"] is False
    assert verify_revision(["only", "two"]) == 2


def test_bench_handoff_command(
    env: BenchEnv, profiles_module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.bench.tasks import bench_handoff
    from cutscene.tools.registry import ToolContext

    ctx = ToolContext.create(env.config, surface="test")
    code = bench_handoff(
        [
            "talking_head",
            "--into",
            str(env.root / "out" / "handoff"),
            "--set",
            str(env.synthetic),
            "--variant",
            "raw",
            "--profile",
            "lean",
        ],
        ctx,
    )
    assert code == 0
    line = json.loads(capsys.readouterr().out)
    assert line["profile"] == "lean (token_min)" and line["variant"] == "variant raw"
    assert 500 < line["tokens"] < 5000

"""End to end: the benchmark with the mock adapter on two tasks, then the blind review and the report.

No model and no network: the mock adapter writes a fixed edit, the harness
renders it with cutscene and runs the checks itself, and the records go to the
ledger. The review page and the report are then built from that ledger.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _b1_fixtures import HAS_FFMPEG, make_env

from cutscene.bench.report import write_report
from cutscene.bench.results import read_ledger
from cutscene.bench.review import build_review
from cutscene.bench.runner import build_matrix, run_matrix

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def test_two_mock_tasks_then_review_and_report(tmp_path: Path) -> None:
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    env = make_env(tmp_path)
    specs = build_matrix(
        ["lineup_reel", "grade_match"], ["mock"], variants=["tooled"], suite="e2e", seed=1
    )
    specs = [s.model_copy(update={"footage": str(env.synthetic)}) for s in specs]
    records = run_matrix(
        specs,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        parallel=2,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )
    assert sorted(r.task for r in records) == ["grade_match", "lineup_reel"]
    for record in records:
        assert record.outcome == "finished" and record.scored
        assert record.tokens.total == 0 and record.rendered_by == "cutscene"
        assert record.checks_total > 0 and record.outputs
        assert Path(record.extra["out_dir"]).is_dir()
    stored = read_ledger(env.ledger)
    assert {r.run_id for r in stored} == {r.run_id for r in records}

    page = build_review(stored, tmp_path / "review", seed=3, roots=[env.work])
    html = Path(page.html).read_text(encoding="utf-8")
    assert page.n == len(stored) + 1  # one output shown twice under two codes
    for record in stored:
        assert record.run_id not in html and "mock" not in html

    files = write_report(stored, tmp_path / "report")
    board = Path(files.scoreboard_md).read_text(encoding="utf-8")
    assert "lineup_reel" in board and "grade_match" in board
    runs = Path(files.runs_csv).read_text(encoding="utf-8").splitlines()
    assert len(runs) == len(stored) + 1

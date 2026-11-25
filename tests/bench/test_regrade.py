"""B2 regrade, verify and the leaderboard, on video files made with ffmpeg lavfi."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from cutscene.bench.regrade import (
    STYLE_FIELDS,
    file_sha256,
    leaderboard,
    output_folder,
    regrade,
    rewrite_ledger,
    verify_submission,
)
from cutscene.bench.report import record_field
from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.checks import check_set_for, run_checks, to_outcomes
from cutscene.errors import NotFound, Refused, Unavailable
from cutscene.schemas.cost import TokenCounts
from cutscene.schemas.pack import StyleTarget, StyleTargets
from cutscene.schemas.results import CheckOutcome, CheckSetRef, OutputHash, RunRecord, read_ledger
from cutscene.schemas.task import Spec, check_set_sha256

pytestmark = pytest.mark.needs_ffmpeg

SPEC = Spec(fps_allowed=["30/1"], duration_min_s=1.0, duration_max_s=3.0)


def clip(path: Path, seconds: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ff.run_ffmpeg(
        [
            "-f", "lavfi", "-i", f"testsrc2=size=180x320:rate=30:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
            "-af", "volume=-20dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(path),
        ]
    )  # fmt: skip
    return path


def scored_record(
    root: Path, run_id: str, config: Config, *, model: str = "claude-opus-5-5", rep: int = 1
) -> RunRecord:
    """A record scored the way the harness scores one: the house set for its spec, run on the saved file."""
    video = clip(root / run_id / "out" / "edit_9x16.mp4")
    check_set = check_set_for(None, SPEC)
    report = run_checks([video], config=config, spec=SPEC, check_set=check_set, write=False)
    outcomes = to_outcomes(report) + [
        CheckOutcome(name="clip_quality", layer="brief", hard=False, ok=True)
    ]
    return RunRecord.model_validate(
        {
            "run_id": run_id,
            "suite": "s1",
            "task": "custom_task",
            "task_version": 1,
            "family": "aesthetic",
            "model": model,
            "harness": "claude-code",
            "variant": "raw",
            "rep": rep,
            "started_utc": "2026-11-24T04:00:00Z",
            "ended_utc": "2026-11-24T04:10:00Z",
            "wall_minutes": 10.0,
            "outcome": "finished",
            "tokens": TokenCounts(input=10, cache_read=900, cache_write=50, output=40),
            "list_usd": 1.5,
            "check_set": CheckSetRef(
                name="house", version=1, sha256=check_set_sha256(check_set, SPEC)
            ),
            "checks": outcomes,
            "checks_passed": sum(1 for o in outcomes if o.ok is True),
            "checks_total": len(outcomes),
            "hard_ok": all(o.ok is True for o in outcomes if o.hard),
            "outputs": [
                OutputHash(
                    name="edit_9x16.mp4",
                    sha256=file_sha256(video),
                    rendition="9x16",
                    duration_s=2.0,
                )
            ],
            "extra": {"spec": SPEC.model_dump(mode="json")},
        }
    )


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Config, RunRecord]:
    root = tmp_path / "results"
    config = explicit_config([tmp_path], tmp_path / "out")
    return root, config, scored_record(root, "s1-custom-opus-raw-1", config)


def test_regrade_reproduces_checks_exactly(setup: tuple[Path, Config, RunRecord]) -> None:
    root, config, record = setup
    assert output_folder(record, [root]) == (root / record.run_id / "out").resolve()
    (again,) = regrade([record], config=config, roots=[root])
    assert again.checks == record.checks
    assert again.check_set == record.check_set
    assert (again.checks_passed, again.checks_total, again.hard_ok) == (
        record.checks_passed,
        record.checks_total,
        record.hard_ok,
    )
    assert again.checks[-1].name == "clip_quality"


def test_regrade_refuses_a_set_it_cannot_rebuild(setup: tuple[Path, Config, RunRecord]) -> None:
    root, config, record = setup
    assert record.check_set is not None
    tampered = record.model_copy(
        update={"check_set": record.check_set.model_copy(update={"sha256": "0" * 64})}
    )
    with pytest.raises(Refused) as caught:
        regrade([tampered], config=config, roots=[root])
    assert caught.value.code == "check_set_mismatch"
    with pytest.raises(NotFound):
        regrade([record], config=config, roots=[root / "nowhere"])


def test_regrade_with_style_fills_the_five_fields(
    setup: tuple[Path, Config, RunRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, record = setup
    style = tmp_path / "style.json"
    style.write_text(
        StyleTargets(
            targets=[
                StyleTarget(
                    name="shot_length_median_s", value=2.0, tolerance=0.5, unit="seconds", n=3
                )
            ]
        ).to_json()
    )
    seen: list[Any] = []

    def match(video: Path, targets: StyleTargets, *, config: Config, edl: Any = None) -> Any:
        seen.append((video.name, len(targets.targets)))
        return types.SimpleNamespace(
            score=0.75, measured=8, total=10, closeness=62.5, worst_group="pacing"
        )

    fake = types.ModuleType("cutscene.reference.match")
    fake.match = match  # type: ignore[attr-defined]
    fake.WEIGHTS = "prior-1"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutscene.reference.match", fake)
    (graded,) = regrade([record], config=config, style=str(style), roots=[root])
    assert seen == [("edit_9x16.mp4", 1)]
    values = {name: record_field(graded, name) for name in STYLE_FIELDS}
    assert values == {
        "style_within": 6,
        "style_applicable": 8,
        "style_closeness": 62.5,
        "style_worst_group": "pacing",
        "style_weights": "prior-1",
    }


def test_regrade_with_style_without_reference_module(
    setup: tuple[Path, Config, RunRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, record = setup
    style = tmp_path / "style.json"
    style.write_text(StyleTargets(targets=[]).to_json())
    monkeypatch.setitem(sys.modules, "cutscene.reference.match", None)
    with pytest.raises(Unavailable):
        regrade([record], config=config, style=str(style), roots=[root])


def test_verify_submission_catches_a_changed_byte(setup: tuple[Path, Config, RunRecord]) -> None:
    root, config, record = setup
    rewrite_ledger(root / "ledger.jsonl", [record])
    report = verify_submission(root, config=config)
    assert report.ok and report.outputs == 1 and report.regraded == 1
    video = root / record.run_id / "out" / "edit_9x16.mp4"
    data = bytearray(video.read_bytes())
    data[-1] ^= 0xFF
    video.write_bytes(bytes(data))
    report = verify_submission(root, config=config)
    assert not report.ok
    assert report.problems == [
        f"{record.run_id}: edit_9x16.mp4 does not match the hash in its record"
    ]
    with pytest.raises(NotFound):
        verify_submission(root / record.run_id, config=config)


def test_verify_submission_checks_only_what_the_folder_holds(
    setup: tuple[Path, Config, RunRecord], tmp_path: Path
) -> None:
    root, config, record = setup
    elsewhere = (root / record.run_id / "out").resolve()
    submitted = tmp_path / "submitted"
    pointing = record.model_copy(
        update={"run_id": "s1-elsewhere-1", "extra": {**record.extra, "out_dir": str(elsewhere)}}
    )
    rewrite_ledger(submitted / "ledger.jsonl", [pointing])
    report = verify_submission(submitted, config=config)
    assert not report.ok and report.regraded == 0
    assert report.problems == ["s1-elsewhere-1: its output folder is outside the submitted folder"]
    # A record whose check set cannot be rebuilt is that record's problem, and the rest still runs.
    stale = record.model_copy(
        update={
            "run_id": "s1-stale-1",
            "check_set": CheckSetRef(name="house", version=1, sha256="0" * 64),
            "extra": {**record.extra, "out_dir": record.run_id + "/out"},
        }
    )
    rewrite_ledger(root / "ledger.jsonl", [record, stale])
    report = verify_submission(root, config=config)
    assert report.regraded == 1
    assert len(report.problems) == 1 and "check_set_mismatch" in report.problems[0]


def test_leaderboard_sorts_by_dollars_per_passing_edit(
    setup: tuple[Path, Config, RunRecord], tmp_path: Path
) -> None:
    _, _, scored = setup
    record = scored.model_copy(update={"hard_ok": True})
    dear = record.model_copy(update={"run_id": "d", "model": "claude-fable-5-2", "list_usd": 9.0})
    cheap_failing = record.model_copy(
        update={"run_id": "c", "model": "claude-sonnet-5-5", "list_usd": 0.5, "hard_ok": False}
    )
    cheap = record.model_copy(update={"run_id": "e", "model": "claude-haiku-5", "list_usd": 0.5})
    rows = json.loads(
        leaderboard([dear, cheap_failing, cheap, record], tmp_path / "b.json").read_text()
    )["rows"]
    # 0.5, 1.5 and 9.0 dollars per passing edit, then the row with no pass.
    assert [r["model"] for r in rows] == [
        "claude-haiku-5",
        "claude-opus-5-5",
        "claude-fable-5-2",
        "claude-sonnet-5-5",
    ]


def test_leaderboard(setup: tuple[Path, Config, RunRecord], tmp_path: Path) -> None:
    _, _, record = setup
    codex = record.model_copy(
        update={"run_id": "x", "model": "gpt-6-luna", "harness": "codex", "list_usd": 0.1}
    )
    md = leaderboard([record, codex], tmp_path / "board")
    text = md.read_text(encoding="utf-8")
    assert md.name == "leaderboard.md"
    assert text.index("| Claude Code |") < text.index("| Codex |")
    assert "house@1" in text and "raw arm" in text
    js = leaderboard([record, codex], tmp_path / "board.json")
    rows = json.loads(js.read_text())["rows"]
    assert [r["vendor"] for r in rows] == ["Claude Code", "Codex"]


def test_bench_verify_command(
    setup: tuple[Path, Config, RunRecord],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cutscene.cli import main

    root, _, record = setup
    rewrite_ledger(root / "ledger.jsonl", [record])
    monkeypatch.chdir(root.parent)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    code = main(["bench", "verify", "results"])
    envelope = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and envelope["result"]["ok"] is True


def test_ledger_keeps_skipped_checks(setup: tuple[Path, Config, RunRecord], tmp_path: Path) -> None:
    _, _, record = setup
    assert any(
        o.ok is None for o in record.checks
    )  # files without a receipt skip the receipt checks
    rewrite_ledger(tmp_path / "l.jsonl", [record])
    assert read_ledger(tmp_path / "l.jsonl") == [record]

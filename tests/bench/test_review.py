"""B2 blind review: the page hides who made each output, duplicates, batch samples, import, reveal and the server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cutscene.bench.review import build_review, import_scores, make_review_server, reveal
from cutscene.errors import InvalidInput, NotFound, Refused
from cutscene.schemas.cost import TokenCounts
from cutscene.schemas.results import OutputHash, RunRecord, read_ledger, write_ledger

OUT_SHA = "5be1c2d39a7f4e6b8c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"
REASON = "Opening on the strongest line keeps the hook inside the first second"


def make_run(
    root: Path,
    run_id: str,
    *,
    model: str,
    harness: str = "claude-code",
    profile: str = "quality_max",
    rep: int = 1,
    outputs: int = 1,
) -> RunRecord:
    """A finished record whose output folder holds small stand-in video files, an edit list with a reason and copy."""
    out = root / run_id / "out"
    names: list[OutputHash] = []
    for k in range(1, outputs + 1):
        folder = out / str(k) if outputs > 1 else out
        folder.mkdir(parents=True, exist_ok=True)
        video = folder / f"{model}_{profile}_9x16.mp4"
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + run_id.encode() + bytes([k]))
        (folder / "edl.json").write_text(
            json.dumps({"video": [{"reason": REASON}]}), encoding="utf-8"
        )
        (folder / "caption.txt").write_text("New season, same streets.", encoding="utf-8")
        rel = video.relative_to(out).as_posix()
        names.append(OutputHash(name=rel, sha256=OUT_SHA, rendition="9x16"))
    extra: dict[str, Any] = {"outputs_planned": outputs} if outputs > 1 else {}
    return RunRecord.model_validate(
        {
            "run_id": run_id,
            "suite": "s1",
            "task": "talking_head",
            "task_version": 1,
            "family": "talking_head",
            "model": model,
            "harness": harness,
            "variant": "mcp",
            "profile": profile,
            "rep": rep,
            "started_utc": "2026-11-24T04:00:00Z",
            "ended_utc": "2026-11-24T04:10:00Z",
            "wall_minutes": 10.0,
            "outcome": "finished",
            "tokens": TokenCounts(input=10, cache_read=900, cache_write=50, output=40),
            "outputs": names,
            "hard_ok": True,
            "extra": extra,
        }
    )


@pytest.fixture
def three(tmp_path: Path) -> tuple[Path, list[RunRecord]]:
    root = tmp_path / "runs"
    records = [
        make_run(root, "s1-th-opus-mcp-quality-1", model="claude-opus-5-5"),
        make_run(
            root, "s1-th-luna-mcp-lean-1", model="gpt-6-luna", harness="codex", profile="token_min"
        ),
        make_run(root, "s1-th-sonnet-mcp-max-1", model="claude-sonnet-5-5", profile="token_max"),
    ]
    return root, records


def test_page_hides_models_profiles_and_reasons(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    root, records = three
    page = build_review(records, tmp_path / "review", roots=[root])
    html = Path(page.html).read_text(encoding="utf-8")
    hidden = [r.model for r in records] + [r.run_id for r in records]
    hidden += ["quality_max", "token_min", "token_max", "quality (", "lean (", REASON, "_9x16.mp4"]
    for text in hidden:
        assert text not in html, text
    assert "Which CLI made this?" in html
    assert (
        "New season, same streets." in html
    )  # the post copy is on the page, revealed after would-post
    # One record appears under two codes.
    assert page.n == 4 and len(page.codes) == 4
    dup = [c for c, e in page.codes.items() if e.duplicate_of]
    assert len(dup) == 1
    assert page.codes[dup[0]].run_id == page.codes[page.codes[dup[0]].duplicate_of or ""].run_id
    # Media are links named by code, and the codes file is kept out of the page.
    for code in page.codes:
        assert (tmp_path / "review" / "media" / code / "1.mp4").is_file()
    assert (tmp_path / "review" / "sealed" / "codes.json").is_file()


def test_same_seed_same_page(tmp_path: Path, three: tuple[Path, list[RunRecord]]) -> None:
    root, records = three
    a = build_review(records, tmp_path / "a", roots=[root], seed=7)
    b = build_review(list(reversed(records)), tmp_path / "b", roots=[root], seed=7)
    assert a.codes == b.codes
    assert Path(a.html).read_bytes() == Path(b.html).read_bytes()
    c = build_review(records, tmp_path / "c", roots=[root], seed=8)
    assert set(c.codes) != set(a.codes)


def test_batch_sample_per_run(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    batch = make_run(root, "s1-batch-1", model="claude-opus-5-5", outputs=12)
    page = build_review([batch], tmp_path / "r1", roots=[root], per_run=4, duplicate=False, seed=3)
    assert page.n == 4
    picked = sorted(e.output for e in page.codes.values())
    again = build_review([batch], tmp_path / "r2", roots=[root], per_run=4, duplicate=False, seed=3)
    assert sorted(e.output for e in again.codes.values()) == picked
    small = make_run(root, "s1-batch-2", model="claude-opus-5-5", outputs=4, rep=2)
    page4 = build_review([small], tmp_path / "r3", roots=[root], per_run=4, duplicate=False)
    assert sorted(e.output for e in page4.codes.values()) == ["1", "2", "3", "4"]


def test_missing_outputs_and_empty_input(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    _, records = three
    with pytest.raises(NotFound):
        build_review(records, tmp_path / "r", roots=[tmp_path / "elsewhere"])
    with pytest.raises(InvalidInput):
        build_review([], tmp_path / "r")


def test_reveal_refused_until_import_then_written(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    root, records = three
    review_dir = tmp_path / "review"
    page = build_review(records, review_dir, roots=[root])
    with pytest.raises(Refused) as caught:
        reveal(review_dir)
    assert caught.value.code == "scores_not_imported"
    ledger = tmp_path / "ledger.jsonl"
    write_ledger(ledger, records)
    page_id = json.loads((review_dir / "sealed" / "codes.json").read_text())["page"]
    items = {
        code: {
            "would_post": i % 2 == 0,
            "cli_guess": "codex",
            "scores": {"hook": 4, "bad": 9},
            "tags": [],
            "note": "",
        }
        for i, code in enumerate(sorted(page.codes))
    }
    scores = review_dir / "scores" / "judge_a.json"
    scores.write_text(
        json.dumps({"schema": "review-scores/1", "page": page_id, "judge": "a", "items": items})
    )
    changed = import_scores(scores, ledger, judge="judge_a")
    assert len(changed) == 3
    stored = read_ledger(ledger)
    assert sum(len(r.reviews) for r in stored) == 4
    for record in stored:
        for review in record.reviews:
            assert review.export_sha256 and review.judge == "judge_a"
            assert review.scores == {"hook": 4}
    assert [r.run_id for r in stored] == [r.run_id for r in records]
    # Importing the same export again changes nothing.
    assert import_scores(scores, ledger, judge="judge_a") == []
    text = reveal(review_dir).read_text(encoding="utf-8")
    assert "claude-opus-5-5" in text and "lean (token_min)" in text
    assert "guesses named the CLI" in text
    assert "are one output" in text


def test_import_rejects_a_foreign_export(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    root, records = three
    review_dir = tmp_path / "review"
    build_review(records, review_dir, roots=[root])
    bad = review_dir / "scores" / "x.json"
    bad.write_text(json.dumps({"schema": "review-scores/1", "page": "0000", "items": {}}))
    with pytest.raises(NotFound):
        import_scores(bad, tmp_path / "ledger.jsonl", judge="judge_a")
    bad.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(InvalidInput):
        import_scores(bad, tmp_path / "ledger.jsonl", judge="judge_a")


@pytest.fixture
def served(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> Iterator[tuple[str, Path, dict[str, Any]]]:
    root, records = three
    review_dir = tmp_path / "review"
    page = build_review(records, review_dir, roots=[root])
    server = make_review_server(review_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", review_dir, dict(page.codes)
    finally:
        server.shutdown()
        server.server_close()


def test_server_serves_page_and_media_only(served: tuple[str, Path, dict[str, Any]]) -> None:
    base, review_dir, codes = served
    with urllib.request.urlopen(base + "/index.html", timeout=10) as reply:
        assert reply.status == 200
    code = sorted(codes)[0]
    request = urllib.request.Request(base + f"/media/{code}/1.mp4", headers={"Range": "bytes=0-3"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        assert reply.status == 206 and len(reply.read()) == 4
    for path in ("/sealed/codes.json", "/scores/judge_a.json", "/media/../sealed/codes.json"):
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(base + path, timeout=10)
        assert caught.value.code == 404
    body = json.dumps(
        {"schema": "review-scores/1", "page": "p", "judge": "judge a/b", "items": {}}
    ).encode()
    post = urllib.request.Request(
        base + "/scores", data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(post, timeout=10) as reply:
        assert reply.status == 200
    assert (review_dir / "scores" / "judge_a_b.json").is_file()


def test_bench_review_command_reveal_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    three: tuple[Path, list[RunRecord]],
) -> None:
    from cutscene.cli import main

    root, records = three
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_LEDGER", raising=False)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    write_ledger(root / "ledger.jsonl", records)
    code = main(["bench", "review", "--ledger", "runs/ledger.jsonl", "--out", "out/review"])
    envelope = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and envelope["result"]["items"] == 4
    assert envelope["result"]["page"] == "out/review/index.html"
    code = main(["bench", "review", "--reveal", "--out", "out/review"])
    envelope = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 3 and envelope["error"]["code"] == "scores_not_imported"


def _export_all(review_dir: Path, codes: dict[str, Any], answers: dict[str, Any]) -> Path:
    page_id = json.loads((review_dir / "sealed" / "codes.json").read_text())["page"]
    scores = review_dir / "scores" / "judge_a.json"
    scores.write_text(
        json.dumps(
            {
                "schema": "review-scores/1",
                "page": page_id,
                "judge": "a",
                "items": {c: dict(answers) for c in codes},
            }
        )
    )
    return scores


def test_a_rebuilt_page_needs_its_own_import(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    root, records = three
    review_dir = tmp_path / "review"
    ledger = tmp_path / "ledger.jsonl"
    write_ledger(ledger, records)
    first = build_review(records, review_dir, roots=[root], seed=1)
    import_scores(
        _export_all(review_dir, first.codes, {"would_post": True}), ledger, judge="judge_a"
    )
    assert reveal(review_dir).is_file()
    # The same records and seed give the same page, so the import still counts.
    build_review(records, review_dir, roots=[root], seed=1)
    assert reveal(review_dir).is_file()
    # A new page in the same folder has new codes; the old import must not reveal them.
    build_review(records, review_dir, roots=[root], seed=2)
    with pytest.raises(Refused) as caught:
        reveal(review_dir)
    assert caught.value.code == "scores_not_imported"


def test_answers_the_page_hid_are_not_stored(
    tmp_path: Path, three: tuple[Path, list[RunRecord]]
) -> None:
    root, records = three
    review_dir = tmp_path / "review"
    ledger = tmp_path / "ledger.jsonl"
    write_ledger(ledger, records)
    page = build_review(records, review_dir, roots=[root], duplicate=False)
    # A judge answered "no", said the reason is in the brief, then changed to "yes".
    scores = _export_all(
        review_dir, page.codes, {"would_post": True, "reason_in_brief": True, "copy_ok": True}
    )
    import_scores(scores, ledger, judge="judge_a")
    for record in read_ledger(ledger):
        (review,) = record.reviews
        assert review.would_post is True and review.copy_ok is True
        assert review.reason_in_brief is None


def test_bench_review_command_imports_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    three: tuple[Path, list[RunRecord]],
) -> None:
    from cutscene.cli import main

    root, records = three
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_LEDGER", raising=False)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    write_ledger(root / "ledger.jsonl", records)
    main(["bench", "review", "--ledger", "runs/ledger.jsonl", "--out", "out/review"])
    capsys.readouterr()
    codes = json.loads((tmp_path / "out/review/sealed/codes.json").read_text())["codes"]
    _export_all(tmp_path / "out" / "review", codes, {"would_post": False, "cli_guess": "codex"})
    argv = [
        "bench", "review", "--ledger", "runs/ledger.jsonl",
        "--import", "out/review/scores/judge_a.json", "--judge", "judge_a",
    ]  # fmt: skip
    assert main(argv) == 0
    first = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert first["result"]["records"] == 3
    assert main(argv) == 0
    again = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert again["result"] == {"records": 0, "ledgers": 1, "already_imported": True}

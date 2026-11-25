"""Error envelopes stay within their token budget, and foundation reads never follow a link.

Each test reproduces a finding of the first code review of the core modules (commit
6ae2b95) and fails on that commit:

- F7: an edit with 1,000 duplicate ids gave an error envelope of about 53,600
  tokens; every issue was copied into ``details``.
- E1: one unknown key 6,000 characters long gave envelopes of 4,600 to 6,200
  tokens, because the key was echoed in the pointer, the message and the fix.
- E3: a 3,000-character task id was echoed whole in a NotFound error.
- E5: eight stderr lines of 165 characters each pushed an ffmpeg error past
  500 tokens.
- E7: ``ProbeInput.limit`` allowed 500 rows and ``TranscribeInput.budget_tokens``
  50,000 tokens, either of which lets one result pass 14,000 tokens.
- C6: the receipt had no field to bind ``provenance.csv`` by hash.
- Reads in ``cutscene scan`` and ``cutscene schema --check DIR`` followed links
  out of the folder they were given.

The budgets come from docs/internals/contracts.md section 2: an envelope that is not ``ok``
is at most 500 tokens, plus 90 for each issue it lists, and no envelope passes
14,000 tokens or 48,000 characters.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field, ValidationError

from cutscene import cli, errors, scan
from cutscene.config import explicit_config
from cutscene.core.ffmpeg import FFmpegError
from cutscene.schemas.base import Model
from cutscene.schemas.issues import NAME_CHARS, model_issues
from cutscene.schemas.render import Receipt, StemOutput
from cutscene.schemas.task import find_task
from cutscene.schemas.tools import ProbeInput, TranscribeInput
from cutscene.tokens import json_tokens
from cutscene.tools import registry as reg

ERROR_BUDGET = 500
ISSUE_TOKENS = 90
CEILING_TOKENS = 14_000
CEILING_CHARS = 48_000


def _measure(envelope: reg.Envelope) -> tuple[int, int, int]:
    """Tokens, characters and listed issues of the compact envelope."""
    body = envelope.to_compact_dict()
    issues = ((body.get("error") or {}).get("details") or {}).get("issues") or []
    return json_tokens(body), len(json.dumps(body, ensure_ascii=False)), len(issues)


def _assert_within_budget(envelope: reg.Envelope) -> None:
    assert envelope.status != "ok"
    tokens, chars, issues = _measure(envelope)
    assert tokens <= ERROR_BUDGET + ISSUE_TOKENS * issues, (tokens, issues)
    assert tokens <= CEILING_TOKENS and chars <= CEILING_CHARS


@pytest.fixture
def ctx(tmp_path: Path) -> reg.ToolContext:
    for name in ("footage", "out"):
        (tmp_path / name).mkdir()
    config = explicit_config([tmp_path / "footage"], tmp_path / "out", base_dir=tmp_path, env={})
    return reg.ToolContext.create(config, logger=logging.getLogger("cutscene.test"), surface="test")


class RaiseIn(Model):
    mode: str = Field(description="Which error to raise.")


class RaiseOut(Model):
    ok: bool = Field(description="Never returned.")


def _issue(n: int) -> dict[str, Any]:
    return {
        "path": f"/video/{n}/id",
        "rule": "unique_ids",
        "message": "segment id 'card' is already used by video/0",
        "fix": f'set id to "card_{n + 1}"',
        "severity": "error",
    }


@pytest.fixture
def raiser() -> Iterator[str]:
    """A tool that raises one oversized error per mode."""

    @reg.tool(
        name="zz_raise",
        summary="Raise an oversized error, for the budget tests.",
        input=RaiseIn,
        output=RaiseOut,
        writes=False,
    )
    def zz_raise(args: RaiseIn, ctx: reg.ToolContext) -> RaiseOut:
        if args.mode == "issues":
            raise errors.InvalidInput(
                "the edit list has 999 error(s)",
                fix='set id to "card_2"',
                details={"issues": [_issue(n) for n in range(1, 1000)]},
            )
        if args.mode == "long_issues":
            raise errors.InvalidInput(
                "every issue is long",
                details={
                    "issues": [
                        {"path": "/" + "p" * 900, "message": "m" * 900, "fix": "f" * 900}
                        for _ in range(60)
                    ]
                },
            )
        if args.mode == "lists":
            raise errors.NotFound(
                "x" * 5000,
                fix="y" * 5000,
                details={
                    "known": ["z" * 400 for _ in range(500)],
                    "nested": {"deeper": [{"k": "v" * 900} for _ in range(100)]},
                    "k" * 3000: "w" * 3000,
                },
            )
        if args.mode == "wide":
            # A message in another script costs about a token a character.
            raise errors.ToolError("字" * 2000, fix="字" * 2000, code="failed")
        if args.mode == "ffmpeg":
            line = "[Parsed_scale_0 @ 0x600000c8c000] " + "q" * 130
            raise FFmpegError("ffmpeg", ["ffmpeg"], 1, "\n".join([line] * 500), 0.5)
        raise errors.ToolError("small", code="failed")

    try:
        yield "zz_raise"
    finally:
        reg.unregister("zz_raise")


# ---------------------------------------------------------------- F7: the issue list


def test_a_thousand_issues_are_capped_with_a_detail_file(
    raiser: str, ctx: reg.ToolContext, tmp_path: Path
) -> None:
    envelope = reg.call_tool(raiser, {"mode": "issues"}, ctx)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    details = envelope.error.details
    kept = details["issues"]
    assert 0 < len(kept) <= reg.MAX_ERROR_ISSUES
    assert details["issues_left_out"] == 999 - len(kept)
    detail = tmp_path / details["detail"]
    assert detail.is_file() and detail.is_relative_to(tmp_path / "out" / ".cache" / "errors")
    document = json.loads(detail.read_text(encoding="utf-8"))
    assert document["schema"] == "error/1" and len(document["details"]["issues"]) == 999
    # The same call names the same detail file: results are deterministic.
    again = reg.call_tool(raiser, {"mode": "issues"}, ctx)
    assert again.error is not None and again.error.details["detail"] == details["detail"]


def test_long_issues_are_clipped_and_counted(raiser: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(raiser, {"mode": "long_issues"}, ctx)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    details = envelope.error.details
    for issue in details["issues"]:
        assert len(issue["path"]) <= 120 and len(issue["message"]) <= 200
        assert len(issue["fix"]) <= 200
    assert len(details["issues"]) + details["issues_left_out"] == 60
    assert "detail" in details


def test_long_lists_strings_and_keys_are_cut(raiser: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(raiser, {"mode": "lists"}, ctx)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    assert len(envelope.error.message) <= 600
    assert envelope.error.fix is not None and len(envelope.error.fix) <= 300
    details = envelope.error.details
    assert len(details.get("known", [])) <= 20
    assert details.get("known_left_out", 0) + len(details.get("known", [])) == 500
    assert all(len(key) <= 60 for key in details)
    assert "detail" in details


def test_text_in_another_script_fits(raiser: str, ctx: reg.ToolContext) -> None:
    _assert_within_budget(reg.call_tool(raiser, {"mode": "wide"}, ctx))


def test_a_small_error_writes_no_detail_file(
    raiser: str, ctx: reg.ToolContext, tmp_path: Path
) -> None:
    envelope = reg.call_tool(raiser, {"mode": "small"}, ctx)
    assert envelope.error is not None and "detail" not in envelope.error.details
    assert not (tmp_path / "out" / ".cache" / "errors").exists()


def test_the_review_edit_with_duplicate_ids_fits(ctx: reg.ToolContext, tmp_path: Path) -> None:
    """The review's own case, through the render tool when it loads."""
    try:
        reg.get_tool("render")
    except errors.CutsceneError as exc:
        pytest.skip(f"render did not load: {exc.message}")
    edl = {
        "schema": "edl/1",
        "timeline": {"width": 64, "height": 64, "fps": "30/1"},
        "sources": {},
        "video": [{"id": "card", "kind": "card", "text": "x", "duration": 0.5}] * 1000,
    }
    envelope = reg.call_tool("render", {"edl": edl, "out_dir": "out/bad"}, ctx)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    details = envelope.error.details
    assert len(details["issues"]) <= reg.MAX_ERROR_ISSUES
    assert len(details["issues"]) + details["issues_left_out"] == 999
    assert (tmp_path / details["detail"]).is_file()
    assert not (tmp_path / "out" / "bad").exists()


# ---------------------------------------------------------------- E1: a caller's key echoed


def test_a_long_unknown_key_is_not_echoed_in_issues() -> None:
    class Small(Model):
        paths: list[str] = Field(description="Files.")

    key = "k" * 6000
    issues = model_issues(Small, {"paths": ["a"], key: 1})
    assert len(issues) == 1
    issue = issues[0]
    assert issue.rule == "schema.extra_forbidden"
    assert len(issue.path) <= NAME_CHARS + 1
    assert len(issue.message) <= NAME_CHARS + 20
    assert len(issue.fix or "") <= NAME_CHARS + 80
    assert issue.path.startswith("/kkk") and "..." in issue.path


def test_a_long_unknown_key_fits_every_loaded_tool(ctx: reg.ToolContext) -> None:
    reg.load_tools()
    payload = {"k" * 6000: 1}
    tools = reg.list_tools()
    assert tools
    for spec in tools:
        envelope = reg.call_tool(spec.name, payload, ctx)
        assert envelope.error is not None and envelope.error.code == "invalid_input", spec.name
        _assert_within_budget(envelope)


# ---------------------------------------------------------------- E3: long ids and paths


def test_a_long_task_id_is_cut_in_not_found(tmp_path: Path) -> None:
    for n in range(30):
        folder = tmp_path / "tasks" / f"task_{n:02d}"
        folder.mkdir(parents=True)
        (folder / "task.toml").write_text("", encoding="utf-8")
    with pytest.raises(errors.NotFound) as caught:
        find_task("x" * 3000, tmp_path / "tasks")
    exc = caught.value
    assert len(exc.message) <= 100 and len(exc.details["task"]) <= 60
    assert len(exc.details["known"]) == 20 and exc.details["known_left_out"] == 10
    _assert_within_budget(reg.envelope_for_exception(exc))


def test_a_long_path_outside_the_roots_fits(ctx: reg.ToolContext) -> None:
    try:
        reg.get_tool("probe")
    except errors.CutsceneError as exc:
        pytest.skip(f"probe did not load: {exc.message}")
    envelope = reg.call_tool("probe", {"paths": ["/" + "a" * 4000]}, ctx)
    assert envelope.status == "refused"
    _assert_within_budget(envelope)


# ---------------------------------------------------------------- E5: ffmpeg's stderr


def test_ffmpeg_stderr_lines_are_cut(raiser: str, ctx: reg.ToolContext) -> None:
    envelope = reg.call_tool(raiser, {"mode": "ffmpeg"}, ctx)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    lines = envelope.error.details["stderr_tail"].splitlines()
    assert 0 < len(lines) <= reg.MAX_STDERR_LINES
    assert all(len(line) <= 40 + 3 + 80 for line in lines)
    assert all(line.startswith("[Parsed_scale_0") for line in lines)


def test_wide_filter_graph_lines_stay_whole_lines() -> None:
    """Lines of 300 characters, with the message repeating the first: the oldest lines go, none is merged."""
    line = (
        "[Parsed_scale_3 @ 0x600001a2c000] w:1920 h:1080 fmt:yuv420p10le csp:bt2020nc "
        + "in_color_matrix:bt2020 out_color_matrix:bt709 in_range:tv out_range:tv " * 4
    )[:300]
    exc = FFmpegError("ffmpeg", ["ffmpeg"], 1, "\n".join([line] * 500), 2.5)
    envelope = reg.envelope_for_exception(exc)
    _assert_within_budget(envelope)
    assert envelope.error is not None
    lines = envelope.error.details["stderr_tail"].splitlines()
    assert lines and all(x.startswith("[Parsed_scale_3") and len(x) <= 123 for x in lines)


def test_ffmpeg_error_without_a_context_fits() -> None:
    line = "[Parsed_scale_0 @ 0x600000c8c000] " + "q" * 130
    exc = FFmpegError("ffmpeg", ["ffmpeg"], 1, "\n".join([line] * 500), 0.5)
    _assert_within_budget(reg.envelope_for_exception(exc))


# ---------------------------------------------------------------- E7: input bounds


def test_probe_limit_and_transcribe_budget_are_bounded() -> None:
    ProbeInput(paths=["a"], limit=180)
    TranscribeInput(paths=["a"], budget_tokens=11_900)
    with pytest.raises(ValidationError):
        ProbeInput(paths=["a"], limit=181)
    with pytest.raises(ValidationError):
        TranscribeInput(paths=["a"], budget_tokens=11_901)


# ---------------------------------------------------------------- C6: binding by hash


def test_the_receipt_can_bind_provenance_and_stems_by_hash() -> None:
    field = Receipt.model_fields["provenance_sha256"]
    assert field.default is None and "sha256" in (field.description or "")
    assert "matches" in (StemOutput.model_fields["sha256"].description or "")


# ---------------------------------------------------------------- reads that never follow a link


def test_scan_terms_reached_through_a_link_are_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "local").mkdir(parents=True)
    (repo / "notes.txt").write_text("a line about zanzibarco\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "terms.txt").write_text("zanzibarco\n", encoding="utf-8")
    (repo / "local" / "scan_terms.txt").symlink_to(outside / "terms.txt")
    monkeypatch.delenv(scan.ENV_TERMS, raising=False)
    assert scan.load_terms(repo) == []
    report = scan.scan_tree(repo)
    assert report.terms == 0
    assert not [f for f in report.findings if f.rule == "deny_term"]


def test_scan_never_reads_through_a_linked_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "a.txt").write_text("plain text\n", encoding="utf-8")
    env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(tmp_path)}
    subprocess.run([git, "init", "-q", str(repo)], check=True, env=env)
    subprocess.run([git, "-C", str(repo), "add", "docs/a.txt"], check=True, env=env)
    outside = tmp_path / "outside"
    outside.mkdir()
    address = "someone" + "@" + "example.org"
    (outside / "a.txt").write_text(f"mail me at {address}\n", encoding="utf-8")
    shutil.rmtree(repo / "docs")
    (repo / "docs").symlink_to(outside, target_is_directory=True)
    # git is asked only about cutscene's own checkout; stand this repository in for it.
    (repo / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.setattr(scan, "_CHECKOUT", repo.resolve())
    report = scan.scan_tree(repo)
    assert report.source == "git"
    assert not [f for f in report.findings if f.rule == "email"]


def test_schema_check_does_not_read_a_linked_schema_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    assert cli.main(["schema", "--write", "out/s"]) == 0
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = project / "out" / "s" / "edl-1.schema.json"
    shutil.move(linked, outside / linked.name)
    linked.symlink_to(outside / linked.name)
    capsys.readouterr()
    assert cli.main(["schema", "--check", "out/s"]) == 1
    err = capsys.readouterr().err
    assert "edl-1.schema.json: not read" in err

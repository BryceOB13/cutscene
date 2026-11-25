"""The command line: generated flags, envelopes on stdout, summaries on stderr, exit codes, schema, doctor and scan."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import Field

from cutscene import __version__, cli, errors
from cutscene.schemas.base import Model
from cutscene.tools import registry as reg
from cutscene.tools.table import TOOL_TABLE


class DemoIn(Model):
    paths: list[str] = Field(min_length=1, description="Files to list.")
    mode: Literal["ok", "refuse", "missing", "bad"] = Field(default="ok", description="What to do.")
    count: int = Field(default=1, ge=1, description="A number.")
    ratio: float | None = Field(default=None, description="A ratio.")
    draft: bool = Field(default=True, description="A switch.")
    span: tuple[float, float] | None = Field(default=None, description="Two numbers.")
    options: dict[str, Any] = Field(default_factory=dict, description="Free options.")
    edl: str | dict[str, Any] | None = Field(default=None, description="A path or an object.")


class DemoOut(Model):
    ok: bool = Field(description="Whether it went well.")
    seen: dict[str, Any] = Field(description="The input as received.")
    issues: list[dict[str, Any]] = Field(default_factory=list, description="Problems.")


@pytest.fixture
def demo_tool() -> Iterator[str]:
    @reg.tool(
        name="zz_demo",
        summary="Echo the parsed input, for the command line tests.",
        input=DemoIn,
        output=DemoOut,
        writes=False,
        positional=("paths",),
    )
    def zz_demo(args: DemoIn, ctx: reg.ToolContext) -> DemoOut:
        if args.mode == "refuse":
            raise errors.Refused("no", fix="do something else")
        if args.mode == "missing":
            raise errors.Unavailable("no engine", feature="asr", fix="install it")
        bad = args.mode == "bad"
        issues = [{"path": "/x", "rule": "r", "message": "m", "fix": "f"}] if bad else []
        return DemoOut(ok=not bad, seen=args.model_dump(mode="json"), issues=issues)

    yield "zz-demo"
    reg.unregister("zz_demo")


def run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, Any, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    try:
        out: Any = json.loads(captured.out)
    except ValueError:
        out = captured.out
    return code, out, captured.err


# ---------------------------------------------------------------- top level


def test_help_lists_every_tool_and_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, ["--help"])
    assert code == 0
    for row in TOOL_TABLE:
        assert f"  {row.cli} " in out or f"  {row.cli}\n" in out
    for word in ("doctor", "schema", "scan", "mcp", "demo", "bench", "pack"):
        assert word in out
    assert run(capsys, [])[0] == 0


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, ["--version"])
    assert (code, out.strip()) == (0, f"cutscene {__version__}")


def test_unknown_command_and_option_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, ["frobnicate"])
    assert code == 2 and "unknown command" in err
    assert run(capsys, ["--frob"])[0] == 2


def test_module_entry_point(run_cli: Any) -> None:
    done = run_cli(["--version"])
    assert done.returncode == 0 and done.stdout.strip() == f"cutscene {__version__}"


# ---------------------------------------------------------------- generated tool commands


def test_flags_are_generated_from_the_input_model(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out, err = run(
        capsys,
        [
            demo_tool,
            "a.mov",
            "b.mov",
            "--count",
            "3",
            "--ratio",
            "0.5",
            "--no-draft",
            "--span",
            "1.5",
            "4",
            "--options",
            "template=x",
            "depth=2",
            "--edl",
            '{"schema": "edl/1"}',
        ],
    )
    assert code == 0
    assert out["status"] == "ok"
    seen = out["result"]["seen"]
    assert seen["paths"] == ["a.mov", "b.mov"]
    assert (seen["count"], seen["ratio"], seen["draft"]) == (3, 0.5, False)
    assert seen["span"] == [1.5, 4.0]
    assert seen["options"] == {"template": "x", "depth": 2}
    assert seen["edl"] == {"schema": "edl/1"}
    # stdout is a pipe here: a passing result prints once, compact, with nothing on stderr.
    assert err == ""
    assert "\n" not in out_text(capsys, demo_tool, monkeypatch, piped=True)


def out_text(
    capsys: pytest.CaptureFixture[str],
    demo_tool: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    piped: bool,
) -> str:
    """The stdout of one passing call, with stdout taken as a pipe or a terminal."""
    monkeypatch.setattr(cli, "_piped", lambda: piped)
    cli.main([demo_tool, "a.mov"])
    return capsys.readouterr().out.strip()


def test_a_terminal_gets_the_summary_line_on_stderr(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_piped", lambda: False)
    code, out, err = run(capsys, [demo_tool, "a.mov"])
    assert code == 0 and out["status"] == "ok"
    assert err.startswith("cutscene zz-demo: ok")


def test_json_payload_file_stdin_and_flag_override(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out, _ = run(
        capsys, [demo_tool, "--json", '{"paths": ["x.mov"], "count": 2}', "--count", "5"]
    )
    assert code == 0 and out["result"]["seen"]["count"] == 5
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"paths": ["y.mov"], "edl": "edit.json"}), encoding="utf-8")
    code, out, _ = run(capsys, [demo_tool, "--json", f"@{payload}"])
    assert out["result"]["seen"]["paths"] == ["y.mov"]
    assert out["result"]["seen"]["edl"] == "edit.json"
    code, out, _ = run(capsys, [demo_tool, "x.mov", "--edl", f"@{payload}"])
    assert out["result"]["seen"]["edl"] == {"paths": ["y.mov"], "edl": "edit.json"}


def test_stdout_is_the_compact_envelope_and_stderr_the_summary(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cli.main([demo_tool, "a.mov", "--compact"])
    captured = capsys.readouterr()
    assert captured.out.count("\n") == 1
    assert set(json.loads(captured.out)) == {"status", "result", "elapsed_ms"}
    code, out, err = run(capsys, [demo_tool, "a.mov", "--full-envelope", "--quiet"])
    assert list(out) == ["status", "result", "verified", "warnings", "receipt", "elapsed_ms"]
    assert err == ""
    code, out, err = run(capsys, ["-q", demo_tool, "a.mov"])
    assert err == ""


@pytest.mark.parametrize(
    ("mode", "status", "exit_code"),
    [("ok", "ok", 0), ("bad", "ok", 1), ("refuse", "refused", 3), ("missing", "unavailable", 4)],
)
def test_exit_codes(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    status: str,
    exit_code: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, [demo_tool, "a.mov", "--mode", mode])
    assert (code, out["status"]) == (exit_code, status)
    if mode == "bad":
        assert "error /x r: m Fix: f" in err
    if mode == "refuse":
        assert "fix: do something else" in err


def test_invalid_input_is_an_error_envelope_with_issues(
    demo_tool: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, [demo_tool, "--count", "0"])
    assert code == 1 and out["status"] == "error"
    assert out["error"]["code"] == "invalid_input"
    assert {i["path"] for i in out["error"]["details"]["issues"]} == {"/paths", "/count"}
    assert "/paths" in err


def test_usage_errors_exit_2(demo_tool: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([demo_tool, "a.mov", "--count", "many"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit) as stop:
        cli.main([demo_tool, "a.mov", "--json", "{not json"])
    assert stop.value.code == 2
    capsys.readouterr()


def test_tool_help_describes_flags(demo_tool: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([demo_tool, "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for flag in ("--paths", "--count", "--draft, --no-draft", "--json", "--compact", "--config"):
        assert flag in text
    assert "Echo the parsed input" in text


def test_bad_config_is_reported_as_an_envelope(
    demo_tool: str, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, _ = run(capsys, ["--config", str(tmp_path / "nope.toml"), demo_tool, "a.mov"])
    assert code == 1 and out["error"]["code"] == "not_found"


def test_unbuilt_table_tool_answers_unavailable(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = [name for name in reg.load_tools()]
    if not missing:
        pytest.skip("every tool of the table is built")
    row = next(r for r in TOOL_TABLE if r.name == missing[0])
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, [row.cli])
    assert code == 4 and out["status"] == "unavailable"
    assert "not available in this build" in err


def test_command_groups_without_modules_say_so(capsys: pytest.CaptureFixture[str]) -> None:
    for group in ("mcp", "demo", "bench", "pack", "prices", "photo"):
        if reg.list_commands(group) or not reg.load_commands(group):
            continue
        code, _, err = run(capsys, [group])
        assert code == 4 and "not available in this build" in err


# ---------------------------------------------------------------- schema, doctor, scan


def test_schema_lists_prints_and_checks(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    code, out, _ = run(capsys, ["schema"])
    assert code == 0 and "cutscene://schema/edl/1" in out and "tools" in out
    code, out, _ = run(capsys, ["schema", "edl"])
    assert code == 0 and out["$id"] == "cutscene://schema/edl/1"
    code, out, _ = run(capsys, ["schema", "tools"])
    assert len(out["tools"]) == len(TOOL_TABLE)
    assert run(capsys, ["schema", "--check"])[0] == 0
    assert run(capsys, ["schema", "--write", "out/s"])[0] == 0
    assert run(capsys, ["schema", "--check", "out/s"])[0] == 0
    (tmp_path / "out" / "s" / "edl-1.schema.json").write_text("{}", encoding="utf-8")
    code, _, err = run(capsys, ["schema", "--check", "out/s"])
    assert code == 1 and "edl-1.schema.json" in err
    # Writing outside the output root is refused (exit 3) and creates nothing.
    code, _, err = run(capsys, ["schema", "--write", str(tmp_path.parent / "elsewhere_s")])
    assert code == 3 and "outside the writable output root" in err
    assert not (tmp_path.parent / "elsewhere_s").exists()
    with pytest.raises(SystemExit):
        cli.main(["schema", "nope"])
    capsys.readouterr()


def test_doctor_reports_as_json(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out, _ = run(capsys, ["doctor", "--json"])
    assert code in (0, 1)
    assert out["version"] == __version__
    names = [c["name"] for c in out["checks"]]
    for wanted in ("python", "ffmpeg", "Pillow", "config", "output root", "cache", "tools"):
        assert wanted in names
    assert set(out["tools"]) == {row.name for row in TOOL_TABLE}
    code, text, _ = run(capsys, ["doctor"])
    assert "cutscene " in text and ("Ready." in text or "required item(s) missing" in text)


def test_doctor_flags_for_unbuilt_modules(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    monkeypatch.chdir(tmp_path)
    if importlib.util.find_spec("cutscene.bench.isolation") is None:
        code, _, err = run(capsys, ["doctor", "--ping"])
        assert code == 4 and "benchmark" in err
    if importlib.util.find_spec("cutscene.core.transcribe") is None:
        code, _, err = run(capsys, ["doctor", "--fetch-models"])
        assert code == 4 and "speech recognition" in err


def test_scan_command(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    (tmp_path / "a.txt").write_text("nothing private here\n", encoding="utf-8")
    code, out, _ = run(capsys, ["scan", str(tmp_path)])
    assert code == 0 and "clean" in out
    home = "/" + "Users" + "/someone/footage/a.mov"
    (tmp_path / "b.txt").write_text(f"see {home}\n", encoding="utf-8")
    code, out, _ = run(capsys, ["scan", str(tmp_path), "--json"])
    assert code == 1
    assert [(f["path"], f["rule"], f["line"]) for f in out["findings"]] == [
        ("b.txt", "private_path", 1)
    ]


def test_experimental_capcut_flag_sets_the_export_option() -> None:
    spec = reg.get_tool("export")
    parser = cli.build_tool_parser(spec)
    ns = parser.parse_args(
        ["--edl", "e.json", "--target", "capcut", "--out-dir", "o", "--experimental-capcut"]
    )
    payload = cli.payload_from_args(spec, parser, ns)
    assert payload["options"] == {"experimental": True}
    ns = parser.parse_args(
        ["--edl", "e.json", "--target", "capcut", "--out-dir", "o", "--options", "mode=draft"]
    )
    assert "experimental" not in cli.payload_from_args(spec, parser, ns)["options"]


# ---------------------------------------------------------------- @FILE and the read roots

CANARY = "PRIVATE_CANARY_7821"


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``footage/`` (read root), ``out/`` (output root) and ``outside/`` (neither) under tmp_path.

    ``outside/secret.json`` holds the canary, and ``footage/`` holds a link to
    that file and a link to the whole folder.
    """
    (tmp_path / "footage").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.json").write_text(
        json.dumps({"paths": [CANARY], "edl": CANARY, "options": {"k": CANARY}}),
        encoding="utf-8",
    )
    (tmp_path / "footage" / "link.json").symlink_to(tmp_path / "outside" / "secret.json")
    (tmp_path / "footage" / "dirlink").symlink_to(tmp_path / "outside")
    (tmp_path / "cutscene.toml").write_text(
        '[roots]\nfootage = ["footage"]\noutput = "out"\npacks = []\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUTSCENE_CONFIG", raising=False)
    monkeypatch.delenv("CUTSCENE_CACHE_DIR", raising=False)
    return tmp_path


@pytest.fixture
def at_tool(demo_tool: str) -> Iterator[str]:
    """A second demo tool whose positional is a structured field, so ``@FILE`` works there too."""

    @reg.tool(
        name="zz_at",
        summary="Echo the parsed input; its positional is a structured field.",
        input=DemoIn,
        output=DemoOut,
        writes=False,
        positional=("edl",),
    )
    def zz_at(args: DemoIn, ctx: reg.ToolContext) -> DemoOut:
        return DemoOut(ok=True, seen=args.model_dump(mode="json"))

    yield "zz-at"
    reg.unregister("zz_at")


def _at_forms(tool: str, positional: str, ref: str) -> list[list[str]]:
    """Every way an ``@FILE`` reaches a tool: --json, a structured flag, a dict flag, a positional."""
    return [
        [tool, "--json", ref],
        [tool, "a.mov", "--edl", ref],
        [tool, "a.mov", "--options", ref],
        [positional, ref, "--paths", "a.mov"],
    ]


def _outside_refs(root: Path) -> list[str]:
    refs = [
        "@outside/secret.json",
        f"@{root}/outside/secret.json",
        "@footage/../outside/secret.json",
        "@footage/link.json",
        "@footage/dirlink/secret.json",
    ]
    probe = root / "footage" / "CaseProbe"
    probe.mkdir()
    if (root / "footage" / "caseprobe").exists():
        refs.append(f"@{root}/OUTSIDE/secret.json")
    probe.rmdir()
    return refs


def test_at_file_outside_the_roots_is_a_refused_envelope_in_every_form(
    roots: Path, demo_tool: str, at_tool: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The review's repro: ``probe --json @outside/secret.json`` echoed the file's canary.

    Every form of ``@FILE`` (absolute, relative, ``..``, a file link and a
    folder link inside a root, a case variant) is refused before the file is
    read: exit 3, a ``path_outside_roots`` envelope on stdout within the
    500-token budget, and the canary nowhere in the output.
    """
    from cutscene.tokens import json_tokens

    for ref in _outside_refs(roots):
        for argv in _at_forms(demo_tool, at_tool, ref):
            code, out, err = run(capsys, argv)
            assert code == 3, (argv, out, err)
            assert out["status"] == "refused"
            assert out["error"]["code"] == "path_outside_roots"
            assert CANARY not in json.dumps(out) + err
            assert json_tokens(out) <= 500


def test_at_file_inside_the_roots_is_read(
    roots: Path, demo_tool: str, at_tool: str, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {"paths": ["a.mov"], "edl": "e.json", "options": {"k": 1}}
    (roots / "footage" / "p.json").write_text(json.dumps(payload), encoding="utf-8")
    for argv in _at_forms(demo_tool, at_tool, "@footage/p.json"):
        code, out, err = run(capsys, argv)
        assert code == 0, (argv, out, err)
    # A hard link inside a root may be a file outside every root under another name: refused.
    os.link(roots / "footage" / "p.json", roots / "footage" / "hard.json")
    code, out, _ = run(capsys, [demo_tool, "--json", "@footage/hard.json"])
    assert code == 3 and out["error"]["code"] == "link_in_the_way"


def test_a_long_at_file_path_is_refused_within_budget(
    roots: Path, demo_tool: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene.tokens import json_tokens

    long_ref = "@outside/" + "/".join(["d" * 90] * 45) + "/p.json"
    code, out, _ = run(capsys, [demo_tool, "--json", long_ref])
    assert code == 3 and out["error"]["code"] == "path_outside_roots"
    assert json_tokens(out) <= 500


def test_an_at_file_that_is_too_large_or_not_text_is_invalid_input(
    roots: Path, demo_tool: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "AT_FILE_LIMIT", 64)
    (roots / "footage" / "big.json").write_text(
        json.dumps({"paths": [CANARY * 10]}), encoding="utf-8"
    )
    code, out, err = run(capsys, [demo_tool, "--json", "@footage/big.json"])
    assert code == 1 and out["error"]["code"] == "invalid_input"
    assert "larger than" in out["error"]["message"]
    assert CANARY not in json.dumps(out) + err
    (roots / "footage" / "bin.json").write_bytes(b"\xff\xfe" + CANARY.encode("utf-16-le"))
    code, out, err = run(capsys, [demo_tool, "a.mov", "--edl", "@footage/bin.json"])
    assert code == 1 and out["error"]["code"] == "invalid_input"
    assert "not UTF-8" in out["error"]["message"]
    assert CANARY not in json.dumps(out) + err


def test_a_missing_at_file_is_not_found(
    roots: Path, demo_tool: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, [demo_tool, "--json", "@footage/none.json"])
    assert code == 1 and out["error"]["code"] == "not_found"


def test_schema_write_and_check_refuse_a_folder_link_inside_the_output_root(
    roots: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The review's repro: ``schema --write DIR`` wrote 8 files into a folder outside the roots."""
    (roots / "out" / "lnk").symlink_to(roots / "outside")
    assert cli.main(["schema", "--write", "out/lnk/s"]) == 3
    assert cli.main(["schema", "--write", "out/lnk"]) == 3
    assert cli.main(["schema", "--write", "outside"]) == 3
    assert cli.main(["schema", "--check", "out/lnk"]) == 3
    assert sorted(p.name for p in (roots / "outside").iterdir()) == ["secret.json"]
    err = capsys.readouterr().err
    assert "fix:" in err and CANARY not in err


def test_the_summary_lists_at_most_twenty_problems() -> None:
    problems = [{"name": f"check_{i}", "detail": "x" * 500} for i in range(30)]
    envelope = reg.Envelope(status="ok", result={"ok": False, "problems": problems})
    text = cli.summarize("checks", envelope)
    assert text.count("failed check_") == cli.SUMMARY_LINES
    assert "and 10 more" in text
    assert max(len(line) for line in text.splitlines()) < 260

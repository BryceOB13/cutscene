"""The profile table, the agent guides and the byte stability of tools/list across profiles (docs/internals/contracts.md section 8, T1)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest

from cutscene import profiles
from cutscene.config import data_dir, explicit_config
from cutscene.errors import InvalidInput
from cutscene.schemas.cost import DEFAULT_PROFILE, PROFILES
from cutscene.tokens import count_tokens
from cutscene.tools import registry as reg
from cutscene.tools.table import COMMAND_MODULES, TOOL_TABLE

ALL_PROFILES = ("token_min", "quality_max", "token_max")
SPELLINGS = {
    "lean": "token_min",
    "quality": "quality_max",
    "max": "token_max",
    "token_min": "token_min",
    "quality_max": "quality_max",
    "token_max": "token_max",
}

EXPECTED_TABLE: dict[str, dict[str, Any]] = {
    "token_min": {
        "sheet_image_budget": 1000,
        "sheet_max_edge_px": 1568,
        "transcript_view": "phrases",
        "transcript_budget_tokens": 6000,
        "checks_detail": "failures",
        "review_sheet": "on_failure",
        "looks": "when_needed",
        "looks_before_first_render": 2,
        "fix_rounds": 2,
        "after_pass": "stop",
        "taste_rounds": 0,
        "independent_review": False,
        "run_budget": "twice_estimate_high",
        "budget_lines_from": None,
        "wind_down_at": None,
    },
    "quality_max": {
        "sheet_image_budget": 1650,
        "sheet_max_edge_px": 1568,
        "transcript_view": "phrases",
        "transcript_budget_tokens": 6000,
        "checks_detail": "failures",
        "review_sheet": "final",
        "looks": "per_choice",
        "looks_before_first_render": None,
        "fix_rounds": 4,
        "after_pass": "one_look",
        "taste_rounds": 0,
        "independent_review": False,
        "run_budget": "optional",
        "budget_lines_from": None,
        "wind_down_at": None,
    },
    "token_max": {
        "sheet_image_budget": 4784,
        "sheet_max_edge_px": 2576,
        "transcript_view": "words",
        "transcript_budget_tokens": 11500,
        "checks_detail": "all",
        "review_sheet": "every_round",
        "looks": "every_clip",
        "looks_before_first_render": None,
        "fix_rounds": 6,
        "after_pass": "taste_rounds",
        "taste_rounds": 6,
        "independent_review": True,
        "run_budget": "required",
        "budget_lines_from": 0.8,
        "wind_down_at": 0.9,
    },
}

DATE = re.compile(
    r"\b(19|20)\d\d[-/.](0?[1-9]|1[0-2])\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b"
)
TIME = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2} ?(AM|PM|am|pm)\b")
VERSION = re.compile(r"\bv?\d+\.\d+(\.\d+)?\b|\bversion \d")
ABS_PATH = re.compile(
    r"(?<![\w:/])/(Users|home|tmp|private|var|Volumes|opt|usr|etc)/|~/|\b[A-Za-z]:\\"
)
BACKTICKED = re.compile(r"`([^`]+)`")

try:
    import tiktoken  # noqa: F401

    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


def _require_tiktoken() -> None:
    """Skip without tiktoken on a laptop; fail in CI, where the budget must be counted exactly."""
    if HAS_TIKTOKEN:
        return
    if os.environ.get("CI"):
        pytest.fail("tiktoken is required in CI to count o200k_base tokens", pytrace=False)
    pytest.skip("tiktoken is not installed; guide sizes are counted with o200k_base")


# ---------------------------------------------------------------- names


@pytest.mark.parametrize(("spelling", "full"), sorted(SPELLINGS.items()))
def test_both_spellings_map_to_one_canonical_name(spelling: str, full: str) -> None:
    assert profiles.canonical(spelling) == full
    assert profiles.canonical(f"  {spelling.upper()} ") == full
    assert profiles.short_name(profiles.canonical(spelling)) in ("lean", "quality", "max")


def test_unknown_profile_is_invalid_input_with_the_six_names() -> None:
    with pytest.raises(InvalidInput) as caught:
        profiles.canonical("cheap")
    error = caught.value
    assert error.code == "invalid_input"
    assert error.fix is not None
    for name in SPELLINGS:
        assert name in error.fix


def test_labels_print_both_names() -> None:
    assert profiles.label("token_min") == "lean (token_min)"
    assert profiles.label("quality_max") == "quality (quality_max)"
    assert profiles.label("token_max") == "max (token_max)"
    assert [profiles.short_name(p) for p in ALL_PROFILES] == ["lean", "quality", "max"]


def test_short_names_match_the_literal() -> None:
    assert set(get_args(profiles.ProfileName)) == {"lean", "quality", "max"}
    assert set(PROFILES) == set(ALL_PROFILES) == set(profiles.PROFILE_SETTINGS)


# ---------------------------------------------------------------- current


def test_current_reads_the_environment_then_the_default() -> None:
    assert profiles.current(env={}) == DEFAULT_PROFILE == "quality_max"
    assert profiles.current(env={"CUTSCENE_PROFILE": "lean"}) == "token_min"
    assert profiles.current(env={"CUTSCENE_PROFILE": "token_max"}) == "token_max"
    assert profiles.current(env={"CUTSCENE_PROFILE": "  "}) == DEFAULT_PROFILE
    with pytest.raises(InvalidInput):
        profiles.current(env={"CUTSCENE_PROFILE": "fast"})


def test_current_reads_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTSCENE_PROFILE", "max")
    assert profiles.current() == "token_max"
    assert profiles.settings().profile == "token_max"
    monkeypatch.delenv("CUTSCENE_PROFILE")
    assert profiles.current() == DEFAULT_PROFILE


def test_current_without_a_profile_field_falls_through_to_the_environment(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    if hasattr(config, "profile"):
        pytest.skip("the configuration has a profile field; the next test covers it")
    assert profiles.current(config, env={"CUTSCENE_PROFILE": "lean"}) == "token_min"
    assert profiles.current(config, env={}) == DEFAULT_PROFILE
    assert profiles.settings(config).profile == profiles.current(config)


def test_current_reads_the_config_field_first(tmp_path: Path) -> None:
    config = explicit_config(  # type: ignore[call-arg]
        [tmp_path], tmp_path / "out", base_dir=tmp_path, env={}, profile="lean"
    )
    assert config.profile == "token_min"  # type: ignore[attr-defined]
    assert profiles.current(config, env={"CUTSCENE_PROFILE": "max"}) == "token_min"
    assert profiles.settings(config).profile == "token_min"
    plain = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    assert profiles.current(plain, env={}) == DEFAULT_PROFILE


# ---------------------------------------------------------------- the table


def test_profile_settings_equal_the_contract_table() -> None:
    assert list(profiles.PROFILE_SETTINGS) == list(ALL_PROFILES)
    for name, expected in EXPECTED_TABLE.items():
        row = profiles.PROFILE_SETTINGS[name]  # type: ignore[index]
        dumped = row.model_dump()
        assert dumped.pop("profile") == name
        assert dumped == expected, name


def test_settings_accepts_every_form() -> None:
    for spelling, full in SPELLINGS.items():
        assert profiles.settings(spelling).profile == full
    with pytest.raises(InvalidInput):
        profiles.settings("medium")
    with pytest.raises(InvalidInput):
        profiles.settings(5)  # type: ignore[arg-type]


def test_settings_rows_are_frozen() -> None:
    row = profiles.settings("quality")
    with pytest.raises(ValueError):
        row.fix_rounds = 9


def test_sheet_tokens_is_claudes_published_rule() -> None:
    assert profiles.sheet_tokens(1080, 1920) == 2691
    assert profiles.sheet_tokens(1920, 1080) == 2691
    assert profiles.sheet_tokens(540, 960) == 700
    assert profiles.sheet_tokens(28, 28) == 1
    assert profiles.sheet_tokens(29, 28) == 2
    assert profiles.sheet_tokens(0, 100) == 0
    # The table's own examples: 12 portrait tiles on 4 columns.
    assert profiles.sheet_tokens(4 * 188, 3 * 334) == 972 <= 1000
    assert profiles.sheet_tokens(4 * 244, 3 * 434) == 1645 <= 1650
    assert profiles.sheet_tokens(4 * 414, 3 * 736) == 4740 <= 4784


# ---------------------------------------------------------------- budgets


def test_result_budgets_restate_section_2() -> None:
    b = profiles.budget_for
    assert b("probe") == 450
    assert b("probe", generated_set=False, rows=48) == 150 + 75 * 48
    assert b("transcribe", budget_tokens=6000) == 250 + 6900
    assert b("transcribe", budget_tokens=11_900) == 250 + 13_685 <= profiles.RESULT_CEILING_TOKENS
    assert b("contact_sheet") == 250
    assert b("contact_sheet", generated_set=False, files=48) == 250 + 35 * 48
    assert b("beat_grid") == 350
    assert b("load_context", budget_tokens=1500) == 200 + 1725
    assert b("validate_edl") == 60 and b("validate_edl", issues=5) == 510
    assert b("estimate_cost") == 250
    assert b("render") == 300 and b("render", issues=3) == 540
    assert b("run_checks") == 120 and b("run_checks", issues=4) == 440
    assert b("run_checks", checks_listed=30) == 120 + 1200
    assert b("export") == 350
    assert b("reference_analyze") == b("style_match") == 400
    assert b("photo validate", issues=2) == 240
    assert b("photo render") == 300
    assert b("photo check", issues=1, checks_listed=2) == 280
    assert b("probe", generated_set=False, rows=10_000) == profiles.RESULT_CEILING_TOKENS
    with pytest.raises(KeyError):
        b("no_such_tool")


def test_every_table_tool_has_a_budget_row() -> None:
    for row in TOOL_TABLE:
        assert row.name in profiles.RESULT_BUDGETS, row.name
    for name in ("photo validate", "photo render", "photo check"):
        assert name in profiles.RESULT_BUDGETS
    for name, row in profiles.RESULT_BUDGETS.items():
        assert row.name == name


def test_error_budget() -> None:
    assert profiles.error_budget() == profiles.ERROR_BUDGET == 500
    assert profiles.error_budget(3) == 500
    assert profiles.error_budget(9) == 60 + 90 * 9
    assert profiles.error_budget(400) == 60 + 90 * 50
    assert profiles.RESULT_CEILING_CHARS == 48_000
    assert profiles.ESTIMATE_ERROR == 0.15


# ---------------------------------------------------------------- what stays fixed


def test_no_tool_input_has_a_profile_field() -> None:
    models = {row.input for row in TOOL_TABLE} | {spec.input for spec in reg.list_tools()}
    for model in models:
        names = set(model.model_fields) | {f.alias for f in model.model_fields.values() if f.alias}
        assert "profile" not in names, model.__name__


def test_mcp_tools_are_the_same_under_every_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = set()
    for spelling in ("lean", "quality", "max"):
        monkeypatch.setenv("CUTSCENE_PROFILE", spelling)
        listed = reg.mcp_tools(reg.list_tools())
        whole = reg.mcp_tools()
        seen.add(json.dumps([listed, whole], separators=(",", ":"), sort_keys=False))
    assert len(seen) == 1


def _task_folders() -> list[Path]:
    root = data_dir("tasks")
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "task.toml").is_file())


def _resolved_check_sets() -> dict[str, str]:
    from cutscene.core.checks.sets import check_set_for, house_check_set
    from cutscene.schemas.task import Spec, check_set_sha256, load_task

    out: dict[str, str] = {}
    formats = get_args(Spec.model_fields["format"].annotation) or ()
    flat: list[str] = []
    for item in formats:
        flat.extend(str(x) for x in (get_args(item) or (item,)) if isinstance(x, str))
    for fmt in sorted(set(flat)) or ["talking_head"]:
        spec = Spec(format=fmt)  # type: ignore[arg-type]
        out[f"house:{fmt}"] = check_set_sha256(house_check_set(spec), spec)
    for folder in _task_folders():
        task = load_task(folder)
        chosen = check_set_for(task, task.spec)
        out[f"task:{task.id}"] = check_set_sha256(chosen, task.spec)
    return out


def test_check_sets_are_the_same_under_every_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    results = []
    for spelling in ("lean", "quality", "max"):
        monkeypatch.setenv("CUTSCENE_PROFILE", spelling)
        results.append(_resolved_check_sets())
    assert results[0], "no check set was resolved"
    assert results[0] == results[1] == results[2]


# ---------------------------------------------------------------- guides


def _guides() -> dict[str, str]:
    return {p: profiles.guide(p) for p in ALL_PROFILES}  # type: ignore[arg-type]


def test_guides_fit_their_budget() -> None:
    _require_tiktoken()
    for name, text in _guides().items():
        tokens = count_tokens(text)
        assert tokens <= profiles.GUIDE_BUDGET, (name, tokens)
    for name in ALL_PROFILES:
        text = profiles.server_instructions(name)  # type: ignore[arg-type]
        assert count_tokens(text) <= profiles.INSTRUCTIONS_BUDGET, (name, count_tokens(text))


@pytest.mark.parametrize(
    ("task", "sheet"), [(False, False), (True, True)], ids=["three_calls", "one_render_call"]
)
def test_guides_fit_their_budget_with_and_without_the_compound_render(
    monkeypatch: pytest.MonkeyPatch, task: bool, sheet: bool
) -> None:
    _require_tiktoken()
    monkeypatch.setattr(profiles, "_render_takes_task", lambda: task)
    monkeypatch.setattr(profiles, "_render_has_review_sheet", lambda: sheet)
    for name in ALL_PROFILES:
        text = profiles.guide(name)  # type: ignore[arg-type]
        assert count_tokens(text) <= profiles.GUIDE_BUDGET, (name, count_tokens(text))
        assert ("Call `render` with the task" in text) is task
        assert ("review sheet" in text) is sheet
        instructions = profiles.server_instructions(name)  # type: ignore[arg-type]
        assert count_tokens(instructions) <= profiles.INSTRUCTIONS_BUDGET


def test_guides_differ_only_in_lines_3_6_and_7_and_the_title() -> None:
    guides = {name: text.splitlines() for name, text in _guides().items()}
    lengths = {len(lines) for lines in guides.values()}
    assert len(lengths) == 1
    quality = guides["quality_max"]
    for name, lines in guides.items():
        differ = [i for i, (a, b) in enumerate(zip(lines, quality, strict=True)) if a != b]
        numbered = {lines[i].split(".", 1)[0] for i in differ if lines[i][:1].isdigit()}
        titles = [i for i in differ if lines[i].startswith("# ")]
        assert numbered <= {"3", "6", "7"}, (name, numbered)
        assert len(differ) == len(numbered) + len(titles), name
        assert lines[0] == f"# Editing with cutscene: profile {profiles.short_name(name)}"  # type: ignore[arg-type]


def test_guide_numbers_come_from_the_table() -> None:
    lean, quality, maxed = (profiles.guide(p) for p in ALL_PROFILES)  # type: ignore[arg-type]
    assert "After 2 fix rounds" in lean and "at most twice" in lean
    assert "After 4 fix rounds" in quality
    assert "after 6 rounds" in maxed and "90% of the budget" in maxed
    assert "6 fix rounds" in maxed and "subagent" in maxed
    assert "subagent" not in lean and "subagent" not in quality


def test_guides_and_instructions_hold_no_date_time_version_or_path() -> None:
    texts = list(_guides().values()) + [
        profiles.server_instructions(p)  # type: ignore[arg-type]
        for p in ALL_PROFILES
    ]
    for text in texts:
        for pattern in (DATE, TIME, VERSION, ABS_PATH):
            assert not pattern.search(text), (pattern.pattern, pattern.search(text))


def test_instructions_name_the_profile() -> None:
    for name in ALL_PROFILES:
        text = profiles.server_instructions(name)  # type: ignore[arg-type]
        assert profiles.label(name) in text  # type: ignore[arg-type]
        assert "{status, result, error: {code, message, fix}" in text


def _tool_names() -> set[str]:
    return {row.name for row in TOOL_TABLE}


def _input_fields() -> dict[str, set[str]]:
    return {row.name: set(row.input.model_fields) for row in TOOL_TABLE}


def _output_fields() -> set[str]:
    out: set[str] = set()
    for row in TOOL_TABLE:
        out |= set(row.output.model_fields)
    return out


def _edl_fields() -> set[str]:
    from cutscene.core import edl

    out: set[str] = set()
    for name in dir(edl):
        obj = getattr(edl, name)
        fields = getattr(obj, "model_fields", None)
        if isinstance(fields, dict):
            out |= {f.alias or key for key, f in fields.items()}
    return out


def _commands_exist(span: str) -> None:
    from cutscene.schemas import catalog

    words = span.split()
    assert words[0] == "cutscene", span
    for alternative in " ".join(words[1:]).split("|"):
        parts = alternative.split()
        assert parts, span
        head = parts[0]
        if head == "schema":
            assert len(parts) == 1 or parts[1] in catalog.names(), span
            continue
        if head in ("doctor", "scan"):
            continue
        if head in COMMAND_MODULES:
            continue
        assert any(head == row.cli for row in TOOL_TABLE), (span, head)


def test_every_name_in_a_guide_exists() -> None:
    tools = _tool_names()
    inputs = _input_fields()
    outputs = _output_fields()
    edl_fields = _edl_fields()
    for name, text in _guides().items():
        for line in text.splitlines():
            spans = BACKTICKED.findall(line)
            named_tools = [s for s in spans if s in tools]
            for span in spans:
                if span in tools:
                    continue
                if span.startswith("cutscene "):
                    _commands_exist(span)
                    continue
                if span.startswith("cutscene://schema/"):
                    rest = span.removeprefix("cutscene://schema/").split("/")[0]
                    from cutscene.schemas import catalog

                    assert rest in catalog.names(), span
                    continue
                if span.startswith("-") or "." in span:
                    continue
                assert re.fullmatch(r"[a-z_]+", span), (name, span)
                in_named_input = any(span in inputs[t] for t in named_tools)
                in_any_input = any(span in fields for fields in inputs.values())
                assert in_named_input or in_any_input or span in outputs or span in edl_fields, (
                    name,
                    span,
                )
        assert "`draft` false" in text
        assert "draft" in inputs["render"]


def test_guide_step_5_matches_the_render_input() -> None:
    from cutscene.schemas.tools import RenderInput

    quality = profiles.guide("quality_max")
    if "task" in RenderInput.model_fields:
        assert "Call `render` with the task" in quality
    else:
        assert "Call `validate_edl`, then `render`, then `run_checks`" in quality
        assert "with the task" not in quality


def test_guide_sha256_is_the_hash_of_the_bytes() -> None:
    import hashlib

    for name in ALL_PROFILES:
        text = profiles.guide(name)  # type: ignore[arg-type]
        digest = profiles.guide_sha256(name)  # type: ignore[arg-type]
        assert digest == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert len({profiles.guide_sha256(p) for p in ALL_PROFILES}) == 3  # type: ignore[arg-type]


_PROBE_SCRIPT = """
import hashlib, json, sys
from cutscene import profiles
from cutscene.tools import registry as reg
listed = reg.mcp_tools(reg.list_tools())
whole = reg.mcp_tools()
out = {
    "profile": profiles.current(),
    "listed": json.dumps(listed, separators=(",", ":")),
    "whole": json.dumps(whole, separators=(",", ":")),
    "guides": {p: profiles.guide(p) for p in ("token_min", "quality_max", "token_max")},
    "instructions": {p: profiles.server_instructions(p) for p in ("token_min", "quality_max", "token_max")},
}
sys.stdout.write(json.dumps(out))
"""


@pytest.fixture(scope="module")
def process_outputs(subprocess_env: dict[str, str]) -> Iterator[list[dict[str, Any]]]:
    """Three processes, one per profile, each with its own PYTHONHASHSEED."""
    outputs = []
    for seed, spelling in (("1", "lean"), ("2", "quality"), ("3", "max")):
        env = dict(subprocess_env)
        env["PYTHONHASHSEED"] = seed
        env["CUTSCENE_PROFILE"] = spelling
        done = subprocess.run(
            [sys.executable, "-c", _PROBE_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout))
    yield outputs


def test_tools_list_and_guides_are_byte_identical_across_processes_and_profiles(
    process_outputs: list[dict[str, Any]],
) -> None:
    assert [o["profile"] for o in process_outputs] == list(ALL_PROFILES)
    first = process_outputs[0]
    for other in process_outputs[1:]:
        assert other["listed"] == first["listed"]
        assert other["whole"] == first["whole"]
        assert other["guides"] == first["guides"]
        assert other["instructions"] == first["instructions"]
    assert first["guides"] == _guides()


# ---------------------------------------------------------------- the command


def test_guide_command_prints_the_named_profile(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUTSCENE_PROFILE", raising=False)
    spec = reg.get_command("guide")
    assert spec is not None and spec.module == "cutscene.profiles"
    ctx = reg.ToolContext.create(
        explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={}), surface="test"
    )
    assert spec.fn(["--profile", "max"], ctx) == 0
    assert capsys.readouterr().out == profiles.guide("token_max")
    assert spec.fn([], ctx) == 0
    assert capsys.readouterr().out == profiles.guide(profiles.current(ctx.config))
    monkeypatch.setenv("CUTSCENE_PROFILE", "lean")
    assert spec.fn([], ctx) == 0
    if not hasattr(ctx.config, "profile"):
        assert capsys.readouterr().out == profiles.guide("token_min")
    with pytest.raises(InvalidInput):
        spec.fn(["--profile", "fast"], ctx)


def test_cutscene_guide_prints_the_max_guide(run_cli: Any, tmp_path: Path) -> None:
    done = run_cli(["guide", "--profile", "max"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == profiles.guide("token_max")
    globally = run_cli(["--profile", "lean", "guide"], cwd=tmp_path)
    assert globally.returncode == 0, globally.stderr
    assert globally.stdout == profiles.guide("token_min")

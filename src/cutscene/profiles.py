"""Profiles and token budgets: the one place where values differ by profile. Owned by module T1.

A person picks one of three profiles when a session starts and keeps it for
the whole session:

- ``lean`` (stored as ``token_min``): the fewest tokens that still pass every
  hard check.
- ``quality`` (stored as ``quality_max``), the default: whatever makes the
  best cut. A token saving that lowers quality is not taken.
- ``max`` (stored as ``token_max``): spend the budget on more looks, more
  passes and more review.

People type the short names; records, estimates and run ledgers keep the
canonical names of ``cutscene.schemas.cost.PROFILES``, and every report prints
both through :func:`label`, as "lean (token_min)".

What a profile changes is the table :data:`PROFILE_SETTINGS` and nothing
else: the default size of a contact sheet's image, the transcript view and
its budget, how much ``run_checks`` lists, when a review sheet is attached,
and the agent guide's looks, round caps and stopping rule. The tools, their
names and input schemas, every task's check set and its hard checks, the
compact results and the footage pool are the same under every profile. No
tool input has a field named ``profile``, so ``tools/list`` is the same bytes
under every profile. Every module reads the profile through :func:`current`
and its values through :func:`settings`.

The module also holds the agent guide (:func:`guide`, at most 500 tokens per
profile), the MCP server's instructions (:func:`server_instructions`, at most
150 tokens) and the machine-readable result budgets of docs/internals/contracts.md section 2
(:data:`RESULT_BUDGETS`, :func:`budget_for`), which
``tests/test_token_conformance.py`` measures every registered tool against.

It registers one command, ``cutscene guide [--profile NAME]``, which prints
the guide on stdout. It adds no error code of its own: an unknown profile name
is ``invalid_input``.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import ConfigDict, Field

from cutscene.errors import InvalidInput
from cutscene.schemas.base import Model
from cutscene.schemas.cost import DEFAULT_PROFILE, Profile
from cutscene.tools.registry import ToolContext, command

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "ENV_PROFILE",
    "ERROR_BUDGET",
    "ESTIMATE_ERROR",
    "GUIDE_BUDGET",
    "INSTRUCTIONS_BUDGET",
    "PROFILE_SETTINGS",
    "RESULT_BUDGETS",
    "RESULT_CEILING_CHARS",
    "RESULT_CEILING_TOKENS",
    "SHEET_MAX_EDGE_PX",
    "SHEET_MAX_TOKENS",
    "ProfileName",
    "ProfileSettings",
    "ResultBudget",
    "budget_for",
    "canonical",
    "current",
    "error_budget",
    "guide",
    "guide_sha256",
    "label",
    "server_instructions",
    "settings",
    "sheet_tokens",
    "short_name",
]

ProfileName = Literal["lean", "quality", "max"]
"""The names people type: ``lean``, ``quality`` and ``max``."""

ENV_PROFILE = "CUTSCENE_PROFILE"
"""Environment variable that names the profile, in either spelling."""

_SHORT: Mapping[Profile, ProfileName] = MappingProxyType(
    {"token_min": "lean", "quality_max": "quality", "token_max": "max"}
)
_SPELLINGS: tuple[str, ...] = ("lean", "quality", "max", "token_min", "quality_max", "token_max")


def _name_table() -> Mapping[str, Profile]:
    """Every accepted spelling mapped to its canonical name.

    The foundation's ``cutscene.schemas.cost.PROFILE_NAMES`` (docs/internals/contracts.md
    section 8.0 item 1) is the shared statement of this mapping and is used
    when it exists; the same six entries stand in until it does.
    """
    from cutscene.schemas import cost

    shared = getattr(cost, "PROFILE_NAMES", None)
    if isinstance(shared, Mapping) and shared:
        return {str(k): cast(Profile, v) for k, v in shared.items()}
    table: dict[str, Profile] = {}
    for full, short in _SHORT.items():
        table[full] = full
        table[short] = full
    return table


def canonical(name: str) -> Profile:
    """The canonical profile for a name in either spelling: ``"lean"`` or ``"token_min"`` gives ``"token_min"``.

    Case and surrounding spaces are ignored. Raises :class:`InvalidInput` for
    any other name, with the six accepted spellings in its fix.
    """
    key = str(name).strip().lower()
    found = _name_table().get(key)
    if found is None:
        raise InvalidInput(
            f"unknown profile {name!r}",
            fix="use one of: " + ", ".join(_SPELLINGS),
            details={"profile": str(name)},
        )
    return found


def short_name(profile: Profile) -> ProfileName:
    """The name people type for a canonical profile: ``"token_min"`` gives ``"lean"``."""
    return _SHORT[canonical(profile)]


def label(profile: Profile) -> str:
    """Both names, as every report prints a profile: ``"lean (token_min)"``."""
    full = canonical(profile)
    return f"{_SHORT[full]} ({full})"


def current(config: Config | None = None, *, env: Mapping[str, str] | None = None) -> Profile:
    """The profile of this session.

    The order is the configuration's ``profile`` field, then the
    ``CUTSCENE_PROFILE`` environment variable (``env`` when given, else the
    process environment), then ``DEFAULT_PROFILE`` (``quality_max``). A
    configuration built by ``load_config`` has already read
    ``[run] profile`` and the environment, so its field wins whenever it is
    present. Raises :class:`InvalidInput` for a name that is not a profile.
    """
    if config is not None:
        value = getattr(config, "profile", None)
        if isinstance(value, str) and value.strip():
            return canonical(value)
    source = os.environ if env is None else env
    text = str(source.get(ENV_PROFILE, "") or "").strip()
    if text:
        return canonical(text)
    return DEFAULT_PROFILE


# ---------------------------------------------------------------- the table


class ProfileSettings(Model):
    """One profile's values: the only values in cutscene that differ by profile (docs/internals/contracts.md section 8, T1)."""

    model_config = ConfigDict(frozen=True)

    profile: Profile = Field(description="The canonical profile name.")
    sheet_image_budget: int = Field(
        gt=0,
        description="Most image tokens a contact sheet at default arguments may cost, by ceil(w / 28) x ceil(h / 28).",
    )
    sheet_max_edge_px: int = Field(gt=0, description="Longest side a contact sheet may reach.")
    transcript_view: Literal["phrases", "words"] = Field(
        description="phrases: one [start-end] line per phrase; words: every word with its start time."
    )
    transcript_budget_tokens: int = Field(
        gt=0, description="Default text budget of a transcribe result."
    )
    checks_detail: Literal["failures", "all"] = Field(
        description="failures: run_checks lists problems only; all: every check with its measured and wanted value."
    )
    review_sheet: Literal["on_failure", "final", "every_round"] = Field(
        description="When a render attaches its review sheet: only when a check fails, for the final render, or after every round."
    )
    looks: Literal["when_needed", "per_choice", "every_clip"] = Field(
        description="How often the guide asks for a contact sheet."
    )
    looks_before_first_render: int | None = Field(
        default=None, ge=0, description="Most looks the guide allows before the first render."
    )
    fix_rounds: int = Field(
        ge=1, description="Fix rounds before the guide says to stop and report what still fails."
    )
    after_pass: Literal["stop", "one_look", "taste_rounds"] = Field(
        description="What the guide asks for once every hard check passes."
    )
    taste_rounds: int = Field(ge=0, description="Most taste rounds after the hard checks pass.")
    independent_review: bool = Field(
        description="True when the guide asks for one reviewer that sees only the brief and the final review sheet."
    )
    run_budget: Literal["twice_estimate_high", "optional", "required"] = Field(
        description="The token budget of a run cutscene starts: twice the top of the estimate, none unless set, or required."
    )
    budget_lines_from: float | None = Field(
        default=None, gt=0, le=1, description="Share of the run budget at which budget lines start."
    )
    wind_down_at: float | None = Field(
        default=None, gt=0, le=1, description="Share of the run budget at which the run winds down."
    )


PROFILE_SETTINGS: Mapping[Profile, ProfileSettings] = MappingProxyType(
    {
        "token_min": ProfileSettings(
            profile="token_min",
            sheet_image_budget=1000,
            sheet_max_edge_px=1568,
            transcript_view="phrases",
            transcript_budget_tokens=6000,
            checks_detail="failures",
            review_sheet="on_failure",
            looks="when_needed",
            looks_before_first_render=2,
            fix_rounds=2,
            after_pass="stop",
            taste_rounds=0,
            independent_review=False,
            run_budget="twice_estimate_high",
        ),
        "quality_max": ProfileSettings(
            profile="quality_max",
            sheet_image_budget=1650,
            sheet_max_edge_px=1568,
            transcript_view="phrases",
            transcript_budget_tokens=6000,
            checks_detail="failures",
            review_sheet="final",
            looks="per_choice",
            looks_before_first_render=None,
            fix_rounds=4,
            after_pass="one_look",
            taste_rounds=0,
            independent_review=False,
            run_budget="optional",
        ),
        "token_max": ProfileSettings(
            profile="token_max",
            sheet_image_budget=4784,
            sheet_max_edge_px=2576,
            transcript_view="words",
            transcript_budget_tokens=11500,
            checks_detail="all",
            review_sheet="every_round",
            looks="every_clip",
            looks_before_first_render=None,
            fix_rounds=6,
            after_pass="taste_rounds",
            taste_rounds=6,
            independent_review=True,
            run_budget="required",
            budget_lines_from=0.8,
            wind_down_at=0.9,
        ),
    }
)
"""The table of TOKEN_EFFICIENCY.md section 2.15, one row per canonical profile.

The round caps, the ``lean`` budget multiple and the transcript budgets are
starting values that the benchmark resets. A value moves into ``quality``
only when the benchmark shows that the pass count and the blind would-post
count do not fall with it, or when it raises blind would-post; a change to
this table states the new measurements in its commit message.
"""


def settings(profile: Profile | str | Config | None = None) -> ProfileSettings:
    """The settings row of a profile.

    ``profile`` is a canonical name, a short name, a configuration (its
    profile through :func:`current`) or ``None`` (:func:`current` with no
    configuration). Raises :class:`InvalidInput` for an unknown name or for
    any other kind of value, so a wrong argument never falls back to the
    default profile without a word.
    """
    from cutscene.config import Config

    if profile is None:
        chosen = current()
    elif isinstance(profile, str):
        chosen = canonical(profile)
    elif isinstance(profile, Config):
        chosen = current(profile)
    else:
        raise InvalidInput(
            f"settings() takes a profile name or a Config, not {type(profile).__name__}",
            fix="pass one of: " + ", ".join(_SPELLINGS) + ", or the session's Config",
            details={"type": type(profile).__name__},
        )
    return PROFILE_SETTINGS[chosen]


SHEET_MAX_EDGE_PX = 2576
"""Longest side of any image Claude reads at full size (Claude 4.7 and later); no contact sheet passes it."""

SHEET_MAX_TOKENS = 4784
"""Most tokens one image costs Claude (Claude 4.7 and later); no contact sheet passes it."""


def sheet_tokens(width: int, height: int) -> int:
    """Image tokens of a ``width`` x ``height`` picture by Claude's published rule, ceil(w / 28) x ceil(h / 28).

    A 1080x1920 frame is 39 x 69 = 2,691; twelve portrait tiles of 244x434
    on four columns cost 1,645.
    """
    if width <= 0 or height <= 0:
        return 0
    return math.ceil(width / 28) * math.ceil(height / 28)


# ---------------------------------------------------------------- guide and instructions

GUIDE_BUDGET = 500
"""Most ``o200k_base`` tokens a profile's agent guide may take."""

INSTRUCTIONS_BUDGET = 150
"""Most ``o200k_base`` tokens the MCP server's instructions may take."""

_COUNT_WORDS = {1: "once", 2: "twice"}


def _render_takes_task() -> bool:
    """True when one ``render`` call can validate, render and check (docs/internals/contracts.md section 8.0 item 5)."""
    from cutscene.schemas.tools import RenderInput

    return "task" in RenderInput.model_fields


def _render_has_review_sheet() -> bool:
    from cutscene.schemas.tools import RenderOutput

    return "review_sheet" in RenderOutput.model_fields


_LOOP_TOOLS: tuple[str, ...] = (
    "probe",
    "transcribe",
    "contact_sheet",
    "beat_grid",
    "load_context",
    "validate_edl",
    "render",
    "run_checks",
)
"""The tools the guide's steps 1 to 6 name, whose CLI commands its last line lists."""


def _shell_commands() -> str:
    from cutscene.tools.table import slot

    rows = [slot(name) for name in _LOOP_TOOLS]
    return " | ".join(row.cli for row in rows if row is not None)


def _guide_lines(row: ProfileSettings) -> list[str]:
    compound = _render_takes_task()
    sheet = "the review sheet" if compound and _render_has_review_sheet() else None
    draft_sheet = sheet or "a `contact_sheet` of the draft"
    final_sheet = "its review sheet" if sheet else "a `contact_sheet` of it"
    rounds = row.fix_rounds

    if row.looks == "when_needed":
        n = row.looks_before_first_render
        limit = (
            f", at most {_COUNT_WORDS.get(n, f'{n} times')} before the first render"
            if n is not None
            else ""
        )
        look = (
            f"3. Look only when the text cannot settle a choice{limit}. "
            "Do not open single frames or play video."
        )
    elif row.looks == "per_choice":
        look = (
            "3. Look once per decision. `contact_sheet` puts timestamped frames on one image. "
            "Ask for one overview sheet of the folder, then a sheet of one clip only when the text "
            "cannot settle a choice. Do not open single frames or play video."
        )
    else:
        look = (
            "3. Look before every choice: the overview sheet, a sheet of every clip you use, "
            "and a large-tile sheet around each cut. Do not play video."
        )

    if compound:
        loop = (
            "5. Call `render` with the task. One call validates, renders a draft, runs every check "
            "and returns every problem with a fix. Apply all the fixes in one edit and call it again. "
            "Do not call `validate_edl` or `run_checks` in between."
        )
    else:
        loop = (
            "5. Call `validate_edl`, then `render`, then `run_checks`; apply every fix they list "
            "in one edit. Each returns every problem at once, with its fix."
        )

    if row.after_pass == "stop":
        stop = (
            f"6. Stop when `ok` is true. After {rounds} fix rounds, stop anyway and report what "
            "still fails."
        )
    elif row.after_pass == "one_look":
        stop = (
            f"6. Stop when `ok` is true and {draft_sheet} shows nothing to fix. After {rounds} fix "
            "rounds, stop anyway and report what still fails."
        )
    else:
        pct = round((row.wind_down_at or 0.9) * 100)
        stop = (
            f"6. When `ok` is true, keep going: look at {draft_sheet}, list what a viewer would "
            f"notice, fix it and render again. Stop when a round finds nothing, after "
            f"{row.taste_rounds} rounds, at {pct}% of the budget, or after {rounds} fix rounds "
            "without `ok`."
        )

    if row.review_sheet == "on_failure":
        opened = "Open its review sheet" if sheet else "Look at it"
        final = (
            "7. Render the final once, with `draft` false, as the last call. "
            f"{opened} only if a check failed."
        )
    elif row.review_sheet == "final":
        final = (
            f"7. Render the final with `draft` false. Look at {final_sheet} once; if you change "
            "anything, render the final again."
        )
    else:
        final = f"7. Render the final with `draft` false and look at {final_sheet}."
        if row.independent_review:
            final += (
                " If your client can start a subagent, give one only the brief and that sheet and "
                "ask what a viewer would reject; fix what it names."
            )
        final += " Report every change made after the checks passed, and why."

    return [
        f"# Editing with cutscene: profile {_SHORT[row.profile]}",
        "",
        "Every tool result stays in your context and is re-read on every later turn. Every extra "
        "turn re-reads everything. So make few calls, keep results small, and plan once.",
        "",
        "1. Start with one turn of read-only calls, issued together: `probe` and `transcribe` on "
        "the footage folder (one call for the whole folder), `beat_grid` on the music, "
        "`load_context` if the brief names a pack.",
        "2. Read before you look. The packed transcript and the probe table are your view of the "
        "footage. Do not open transcript JSON files and do not run ffprobe.",
        look,
        "4. Write the whole edit list once, to `edl.json`. The schema is `cutscene://schema/edl/1` "
        "(`cutscene schema edl`). Give each segment a short `reason`.",
        loop,
        stop,
        final,
        "8. A result is short on purpose. Its `detail` or `report` path holds the rest. Search "
        "that file for the one record you need. Do not print the whole file.",
        "9. Between steps, write one line. Put your reasons in the edit list, not in chat.",
        "",
        f"In a shell the same tools are `cutscene {_shell_commands()}`. Run ffmpeg yourself only "
        "for something cutscene cannot do, with `-hide_banner -loglevel error -nostats`.",
    ]


def guide(profile: Profile) -> str:
    """The agent guide for a profile: one page, at most :data:`GUIDE_BUDGET` tokens, ending in a newline.

    It is TOKEN_EFFICIENCY.md appendix A built from one template; lines 3, 6
    and 7 differ by profile and take their numbers from
    :data:`PROFILE_SETTINGS`. It names only tools, fields and commands that
    exist: step 5 asks for ``render`` with the task when ``RenderInput`` has
    ``task``, and otherwise for ``validate_edl``, ``render`` and
    ``run_checks`` in turn. It holds no date, time, version, run id or path
    on this machine, so its bytes are the same in every process.
    """
    row = PROFILE_SETTINGS[canonical(profile)]
    return "\n".join(_guide_lines(row)) + "\n"


def guide_sha256(profile: Profile) -> str:
    """The sha256 of :func:`guide` as UTF-8, which a run record stores to say which guide it used."""
    return hashlib.sha256(guide(profile).encode("utf-8")).hexdigest()


def server_instructions(profile: Profile) -> str:
    """The MCP server's instructions: the order of work, the result shape and the profile, at most :data:`INSTRUCTIONS_BUDGET` tokens."""
    full = canonical(profile)
    if _render_takes_task():
        loop = (
            "render with the task, which validates, renders and checks in one call; "
            "apply every fix it lists in one edit"
        )
    else:
        loop = "validate_edl, render, then run_checks; apply every fix they list in one edit"
    return (
        "cutscene edits real video and photos from an edit list (edl/1). Order of work: probe and "
        "transcribe the footage folder, one call each; contact_sheet only where the text cannot "
        f"decide; write edl.json once; {loop}. Results are compact, and detail or report paths "
        "hold the rest. Every result is {status, result, error: {code, message, fix}, warnings, "
        f"receipt, elapsed_ms}}. Profile: {label(full)}."
    )


# ---------------------------------------------------------------- result budgets

ERROR_BUDGET = 500
"""Most tokens of an envelope that is not ``ok``. An invalid payload's issues are counted per issue instead (:func:`error_budget`)."""

RESULT_CEILING_TOKENS = 14_000
"""No argument value lets one result pass this many ``o200k_base`` tokens (TOKEN_EFFICIENCY.md section 2.5)."""

RESULT_CEILING_CHARS = 48_000
"""No argument value lets one result's compact JSON pass this many characters."""

ESTIMATE_ERROR = 0.15
"""How far text bounded at run time by ``estimate_tokens`` may measure over its budget in ``o200k_base``."""


class ResultBudget(Model):
    """The budget of one tool's or one command's compact result (docs/internals/contracts.md section 2).

    On the generated test set the budget is ``base`` plus ``per_issue`` per
    issue or problem, ``per_check_listed`` per passing check listed and, when
    ``plus_budget_tokens`` is true, the caller's ``budget_tokens`` with the
    estimate's 15% error. On any other input, ``any_input_base`` (when set)
    takes the place of ``base`` and ``per_row`` and ``per_file`` are added per
    table row and per file listed.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        description='A tool name, or "photo validate", "photo render", "photo check".'
    )
    base: int = Field(ge=0, description="Tokens of the default result on the generated set.")
    per_issue: int = Field(default=0, ge=0, description="Tokens each issue or problem may add.")
    per_row: int = Field(default=0, ge=0, description="Tokens each table row may add on any input.")
    per_file: int = Field(
        default=0, ge=0, description="Tokens each file listed may add on any input."
    )
    plus_budget_tokens: bool = Field(
        default=False, description="True when the result's text is bounded by budget_tokens."
    )
    per_check_listed: int = Field(
        default=0, ge=0, description="Tokens each passing check listed under max may add."
    )
    any_input_base: int | None = Field(
        default=None,
        ge=0,
        description="Base on any input, when it differs from the generated set's.",
    )


def _budget(name: str, base: int, **extra: Any) -> tuple[str, ResultBudget]:
    return name, ResultBudget(name=name, base=base, **extra)


RESULT_BUDGETS: Mapping[str, ResultBudget] = MappingProxyType(
    dict(
        (
            _budget("probe", 450, any_input_base=150, per_row=75),
            _budget("transcribe", 250, plus_budget_tokens=True),
            _budget("contact_sheet", 250, any_input_base=250, per_file=35),
            _budget("beat_grid", 350),
            _budget("load_context", 200, plus_budget_tokens=True),
            _budget("validate_edl", 60, per_issue=90),
            _budget("estimate_cost", 250),
            _budget("render", 300, per_issue=80),
            _budget("run_checks", 120, per_issue=80, per_check_listed=40),
            _budget("export", 350),
            _budget("reference_analyze", 400),
            _budget("style_match", 400),
            _budget("photo validate", 60, per_issue=90),
            _budget("photo render", 300),
            _budget("photo check", 120, per_issue=80, per_check_listed=40),
        )
    )
)
"""Result budgets by tool or command name: docs/internals/contracts.md section 2 and the bounds of TOKEN_EFFICIENCY.md section 2.5."""


def budget_for(
    name: str,
    *,
    generated_set: bool = True,
    issues: int = 0,
    rows: int = 0,
    files: int = 0,
    budget_tokens: int = 0,
    checks_listed: int = 0,
) -> int:
    """Most tokens a compact result of ``name`` may take, never above :data:`RESULT_CEILING_TOKENS`.

    ``issues`` counts issues (``validate_edl``, ``photo validate``) or
    problems (``render`` with a task, ``run_checks``, ``photo check``) in the
    result. ``rows`` and ``files`` count table rows and files listed, and
    count only off the generated set (``generated_set=False``). ``budget_tokens``
    is the text budget the call used, allowed :data:`ESTIMATE_ERROR` over.
    ``checks_listed`` counts passing checks listed under ``max``. Raises
    ``KeyError`` for a name with no budget row.
    """
    row = RESULT_BUDGETS[name]
    if generated_set:
        total = row.base
    else:
        start = row.any_input_base if row.any_input_base is not None else row.base
        total = start + row.per_row * max(rows, 0) + row.per_file * max(files, 0)
    total += row.per_issue * max(issues, 0) + row.per_check_listed * max(checks_listed, 0)
    if row.plus_budget_tokens:
        total += math.ceil(max(budget_tokens, 0) * (1.0 + ESTIMATE_ERROR))
    return min(total, RESULT_CEILING_TOKENS)


def error_budget(issues: int = 0) -> int:
    """Most tokens of an envelope that is not ``ok``.

    :data:`ERROR_BUDGET` (500), or for an invalid payload whose envelope lists
    ``issues`` problems, 60 plus 90 per issue when that is larger, the same
    rate as ``validate_edl``. The registry lists at most 50 issues.
    """
    from cutscene.tools.registry import MAX_ERROR_ISSUES

    listed = min(max(issues, 0), MAX_ERROR_ISSUES)
    per_issue = RESULT_BUDGETS["validate_edl"]
    return max(ERROR_BUDGET, per_issue.base + per_issue.per_issue * listed)


# ---------------------------------------------------------------- command


@command("guide", summary="Print the agent guide for the configured profile.")
def guide_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene guide [--profile NAME]``: print the guide of the named or configured profile on stdout."""
    parser = argparse.ArgumentParser(
        prog="cutscene guide",
        description="Print the agent guide of a profile: the page an agent reads before it edits.",
    )
    parser.add_argument(
        "--profile",
        metavar="NAME",
        help="lean, quality or max (or token_min, quality_max, token_max). Default: the configured profile.",
    )
    ns = parser.parse_args(argv)
    profile = canonical(ns.profile) if ns.profile else current(ctx.config)
    sys.stdout.write(guide(profile))
    sys.stdout.flush()
    return 0

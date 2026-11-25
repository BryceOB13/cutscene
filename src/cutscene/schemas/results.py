"""results/1: one record per benchmark attempt.

One schema replaces the three formats the earlier harness used. The ledger
(``ledger.jsonl``) is these records, one JSON object per line. Outage attempts
are kept and marked ``scored: false``. Written by the bench runner (B1) through
``cutscene.bench.results`` (S1) and ``cutscene.cost.ledger`` (M9); read by the
reports, the estimator and ``regrade``.

Tokens and dollars sit side by side in every record. ``tokens.total`` and the
split by type are the headline for people who pay through a plan; ``list_usd``
is the same run at API list prices; ``plan_share_pct`` is the share of a plan's
rate-limit window the run used, where a CLI reports it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, ValidationError, model_validator

from cutscene import safefs
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.base import JsonObject, Model, Sha256, unit
from cutscene.schemas.cost import DEFAULT_PROFILE, AgentUsage, Profile, TokenCounts

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "AgentUsage",
    "CheckOutcome",
    "CheckSetRef",
    "EstimateRef",
    "Handed",
    "Load",
    "Outcome",
    "OutputHash",
    "Review",
    "RunLimits",
    "RunRecord",
    "TokenCounts",
    "append_ledger",
    "read_ledger",
    "write_ledger",
]

_TOKENS = unit("tokens")
_USD = unit("USD")
_MINUTES = unit("minutes")

Outcome = Literal["finished", "timeout", "turn_limit", "token_limit", "crashed", "aborted_outage"]
CappedBy = Literal["time", "turns", "tokens", "none"]


class CheckSetRef(Model):
    """The check set an attempt was scored with. ``regrade`` reruns exactly this set."""

    name: str = Field(description="Name of the set.", examples=["house"])
    version: int = Field(ge=1, description="Version of the set.", examples=[1])
    sha256: Sha256 = Field(
        description="sha256 of the set's resolved thresholds, as canonical JSON.",
        examples=["2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b"],
    )
    origin: str | None = Field(
        default=None,
        description="Where the set comes from when it is not cutscene's own, such as fork.",
        examples=["fork"],
    )

    @property
    def label(self) -> str:
        """``name@version``."""
        return f"{self.name}@{self.version}"


class CheckOutcome(Model):
    """One check's result, kept so a regrade can be compared check by check."""

    name: str = Field(description="Check name.", examples=["true_peak"])
    version: int = Field(default=1, ge=1, description="Check version.", examples=[1])
    layer: Literal["delivery", "content", "brief", "style", "taste"] = Field(
        description="Scoring layer.", examples=["delivery"]
    )
    hard: bool = Field(
        default=True, description="Whether the check decides the pass.", examples=[True]
    )
    ok: bool | None = Field(
        default=None, description="True, false, or None for skipped.", examples=[True]
    )
    rendition: str | None = Field(
        default=None,
        description="The rendition measured, for per-rendition checks.",
        examples=["9x16"],
    )


class OutputHash(Model):
    """One deliverable, by hash."""

    name: str = Field(
        description="File name inside the run's output folder.", examples=["talking_head_9x16.mp4"]
    )
    sha256: Sha256 = Field(
        description="sha256 of the file.",
        examples=["5be1c2d39a7f4e6b8c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"],
    )
    rendition: str | None = Field(
        default=None, description="The rendition it is, for video.", examples=["9x16"]
    )
    frames: int | None = Field(
        default=None,
        ge=0,
        description="Decoded frame count, for video.",
        examples=[878],
        json_schema_extra=unit("frames"),
    )
    duration_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Length, for video.",
        examples=[29.267],
        json_schema_extra=unit("seconds"),
    )


class EstimateRef(Model):
    """The estimate made before the attempt, stored beside what happened so calibration can be reported."""

    basis: Literal["reference_range", "fitted", "fitted_p90"] = Field(
        description="What the estimate was built from.", examples=["reference_range"]
    )
    runs: int = Field(
        default=0, ge=0, description="Runs or reference jobs behind the estimate.", examples=[3]
    )
    total_tokens_low: float | None = Field(
        default=None, description="Predicted tokens, low end.", json_schema_extra=_TOKENS
    )
    total_tokens_mid: float | None = Field(
        default=None, description="Predicted tokens, fitted median.", json_schema_extra=_TOKENS
    )
    total_tokens_high: float | None = Field(
        default=None, description="Predicted tokens, high end.", json_schema_extra=_TOKENS
    )
    list_usd_low: float | None = Field(
        default=None, description="Predicted dollars, low end.", json_schema_extra=_USD
    )
    list_usd_mid: float | None = Field(
        default=None, description="Predicted dollars, fitted median.", json_schema_extra=_USD
    )
    list_usd_high: float | None = Field(
        default=None, description="Predicted dollars, high end.", json_schema_extra=_USD
    )
    minutes_low: float | None = Field(
        default=None, description="Predicted minutes, low end.", json_schema_extra=_MINUTES
    )
    minutes_mid: float | None = Field(
        default=None, description="Predicted minutes, fitted median.", json_schema_extra=_MINUTES
    )
    minutes_high: float | None = Field(
        default=None, description="Predicted minutes, high end.", json_schema_extra=_MINUTES
    )
    list_usd_p90: float | None = Field(
        default=None,
        description="Predicted dollars, 90th percentile. Present only with 20 or more runs.",
        json_schema_extra=_USD,
    )


class Review(Model):
    """One judge's blind review of the attempt's output."""

    judge: str = Field(
        description="A label for the judge. Not a person's name in published results.",
        examples=["judge_a"],
    )
    blind_code: str | None = Field(
        default=None,
        description="The code the review page showed in place of the model's name.",
        examples=["K7QD"],
    )
    would_post: bool | None = Field(
        default=None,
        description="The headline taste answer, given on the video alone with the post copy hidden: would you post this as it is.",
        examples=[False],
    )
    copy_ok: bool | None = Field(
        default=None,
        description="Whether the post copy is usable, scored after the video.",
        examples=[True],
    )
    reason_in_brief: bool | None = Field(
        default=None,
        description="For a rejection: whether its reason is stated in the brief. Unstated reasons are reported apart, as taste.",
        examples=[True],
    )
    scores: dict[str, int] = Field(
        default_factory=dict,
        description="Rubric scores from 1 to 5, by dimension id.",
        examples=[{"hook": 2, "captions": 4}],
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Failure tags the judge attached.",
        examples=[["dead air"]],
    )
    note: str = Field(
        default="", description="The judge's free text.", examples=["Opens on 1.7 s of silence."]
    )
    cli_guess: str | None = Field(
        default=None,
        description="The judge's answer to 'which CLI made this?'. The share of correct guesses is the blinding check.",
        examples=["codex"],
    )
    duplicate_of: str | None = Field(
        default=None,
        description="Set on the second showing of a reel that the page included twice: the blind code of its first showing.",
        examples=["P2MX"],
    )
    export_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the scores export this review came from. Codes are revealed only after it is in the ledger.",
        examples=["6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a"],
    )


class RunLimits(Model):
    """The limits the harness held this attempt to. They are the harness's own and the same for every CLI."""

    minutes: float | None = Field(
        default=None,
        gt=0.0,
        description="Wall-clock limit.",
        examples=[60.0],
        json_schema_extra=_MINUTES,
    )
    turns: int | None = Field(
        default=None,
        ge=1,
        description="Turn limit, counted as tool calls so it means the same for every CLI. None: no turn limit.",
        examples=[250],
    )
    usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Dollar reserve for a user's own run. None in comparison runs, which carry no dollar cap.",
        examples=[25.0],
        json_schema_extra=_USD,
    )
    tokens: int | None = Field(
        default=None,
        ge=1,
        description="Token budget (--budget-tokens). The run stops within one usage event of it. None: no token limit.",
        examples=[2000000],
        json_schema_extra=_TOKENS,
    )


class Load(Model):
    """What else the machine was doing, because wall minutes depend on it."""

    concurrent_runs: int = Field(
        ge=0, description="Other benchmark runs in progress when this one started.", examples=[2]
    )
    load_avg_1m_start: float | None = Field(
        default=None, description="1-minute load average at the start.", examples=[3.1]
    )
    load_avg_1m: list[float] = Field(
        default_factory=list,
        description="1-minute load average sampled every 5 minutes.",
        examples=[[3.1, 6.4, 5.9]],
    )
    disk: str | None = Field(
        default=None,
        description="The kind of disk the run folder was on, with no volume name.",
        examples=["internal-ssd"],
    )


class Handed(Model):
    """What cutscene's own tools handed the agent during the attempt, from the tool call log."""

    tool_calls: int = Field(default=0, ge=0, description="Calls to cutscene tools.", examples=[31])
    result_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated tokens of every tool result returned, as compact JSON.",
        examples=[18400],
        json_schema_extra=_TOKENS,
    )
    image_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated tokens of the contact sheets returned.",
        examples=[7374],
        json_schema_extra=_TOKENS,
    )
    sheets: int = Field(default=0, ge=0, description="Contact sheets returned.", examples=[6])
    transcript_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated tokens of packed transcript text returned.",
        examples=[5200],
        json_schema_extra=_TOKENS,
    )
    tool_list_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Size of the MCP tool list the client was sent, for the mcp variant.",
        examples=[2400],
        json_schema_extra=_TOKENS,
    )


class RunRecord(Model):
    """One attempt at one task by one model. A retry after an outage is a new record with the next ``attempt``."""

    schema_: Literal["results/1"] = Field(
        default="results/1",
        alias="schema",
        description="Format name and version.",
        examples=["results/1"],
    )
    run_id: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$",
        description="Unique id of the attempt.",
        examples=["intro_talking_head-opus55-guided-r1-a1"],
    )
    suite: str = Field(
        description="The batch this attempt belongs to.", examples=["launch-2026-11"]
    )
    task: str = Field(description="Task id.", examples=["intro_talking_head"])
    task_version: int = Field(ge=1, description="Task version.", examples=[1])
    family: Literal["talking_head", "aesthetic"] | None = Field(
        default=None,
        description="The task family. The scoreboard is printed per family and then overall.",
        examples=["talking_head"],
    )
    model: str = Field(description="Model id.", examples=["claude-opus-5-5"])
    harness: str = Field(
        description="Agent CLI or baseline: claude-code, codex, oracle, broken, mock, auto-editor, human.",
        examples=["claude-code"],
    )
    cli_version: str | None = Field(
        default=None, description="The CLI's version.", examples=["2.1.301"]
    )
    effort: str | None = Field(
        default=None,
        description="The effort or reasoning setting the CLI was started with.",
        examples=["high"],
    )
    variant: Literal["lean", "guided", "tooled", "mcp", "raw"] = Field(
        description="Handoff variant. raw is the guided handoff with a shell and ffmpeg and without cutscene's renderer, validator or server.",
        examples=["guided"],
    )
    profile: Profile = Field(
        default=DEFAULT_PROFILE,
        description="Run profile: quality_max (the default), token_min or token_max. Reports print quality and total tokens per profile.",
        examples=["quality_max"],
    )
    rendered_by: Literal["cutscene", "agent"] | None = Field(
        default=None,
        description="Who made the output files: cutscene's renderer from an edit list, or the agent's own ffmpeg calls.",
        examples=["cutscene"],
    )
    pack: str | None = Field(
        default=None,
        description="Context pack handed over, as name@version. None for a run without one.",
        examples=["example-studio@2026.11.23"],
    )
    rep: int = Field(ge=1, description="Repetition number, from 1.", examples=[1])
    attempt: int = Field(
        default=1,
        ge=1,
        description="Attempt number within the repetition, from 1. Above 1 after an outage retry.",
        examples=[1],
    )
    brief_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the handoff the agent received, byte for byte.",
        examples=["0d4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f"],
    )
    footage_manifest_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the footage set's manifest.",
        examples=["1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f"],
    )
    started_utc: str = Field(
        description="When the attempt started, ISO 8601 in UTC.", examples=["2026-11-24T04:00:00Z"]
    )
    ended_utc: str = Field(
        description="When it ended, ISO 8601 in UTC.", examples=["2026-11-24T04:48:12Z"]
    )
    wall_minutes: float = Field(
        ge=0.0, description="Wall-clock length.", examples=[48.2], json_schema_extra=_MINUTES
    )
    minutes_to_first_draft: float | None = Field(
        default=None,
        ge=0.0,
        description="Time until the first draft render appeared.",
        examples=[11.4],
        json_schema_extra=_MINUTES,
    )
    render_minutes: float | None = Field(
        default=None,
        ge=0.0,
        description="Renderer time for the final, separate from agent time.",
        examples=[1.9],
        json_schema_extra=_MINUTES,
    )
    check_minutes: float | None = Field(
        default=None,
        ge=0.0,
        description="Time the harness spent rerunning the checks, separate from agent time.",
        examples=[0.6],
        json_schema_extra=_MINUTES,
    )
    outcome: Outcome = Field(
        description="How the attempt ended. timeout, turn_limit and token_limit are runs the harness stopped at a limit. aborted_outage: a usage cap, rate limit, lost login or outage; retried and never scored.",
        examples=["finished"],
    )
    capped_by: CappedBy = Field(
        default="none",
        description="Which harness limit ended the run: time for a timeout, turns for a turn_limit, tokens for a token_limit, none otherwise.",
        examples=["none"],
    )
    limits: RunLimits = Field(
        default_factory=RunLimits,
        description="The limits in force.",
        examples=[{"minutes": 60.0}],
    )
    outage_kind: str | None = Field(
        default=None,
        description="For aborted_outage: usage_limit, rate_limit, auth, overloaded or network.",
        examples=["usage_limit"],
    )
    scored: bool = Field(
        default=True,
        description="False for attempts that must not count: outages, and pilots on an old brief.",
        examples=[True],
    )
    exit_code: int | None = Field(default=None, description="The CLI's exit code.", examples=[0])
    tokens: TokenCounts = Field(
        default_factory=TokenCounts,
        description="Tokens by type, with the total. The headline for plan users.",
        examples=[
            {
                "total": 35132544,
                "input": 256,
                "cache_read": 34520454,
                "cache_write": 435237,
                "cache_write_short": 435237,
                "cache_write_long": 0,
                "output": 176597,
            }
        ],
        json_schema_extra=_TOKENS,
    )
    turns: int | None = Field(
        default=None, ge=0, description="Agent turns as the CLI counts them.", examples=[120]
    )
    tool_calls: int = Field(default=0, ge=0, description="Tool calls made.", examples=[134])
    permission_denials: int = Field(
        default=0, ge=0, description="Tool calls the sandbox refused.", examples=[0]
    )
    list_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="List-price dollars from the token counts and the price snapshot, cache writes included. None when the model has no known price; reports print n/a.",
        examples=[12.61],
        json_schema_extra=_USD,
    )
    cli_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="The CLI's own cost figure, where it reports one.",
        examples=[12.58],
        json_schema_extra=_USD,
    )
    price_snapshot: str | None = Field(
        default=None,
        description="The price snapshot list_usd was computed from.",
        examples=["2026-11-23"],
    )
    priced_per_request: bool | None = Field(
        default=None,
        description="True when each request was priced at its own context tier. False: the transcript gave no per-request counts, so the short-context tier was used and the figure is flagged.",
        examples=[True],
    )
    billing: Literal["plan", "api"] | None = Field(
        default=None,
        description="How the run was paid for. A plan run's list_usd is an API-equivalent figure, and reports say so.",
        examples=["plan"],
    )
    plan_share_pct: float | None = Field(
        default=None,
        description="Change in the plan's rate-limit window over the attempt. Filled only when the CLI reports the window and no other run on that CLI overlapped.",
        examples=[3.5],
        json_schema_extra=unit("percentage points"),
    )
    estimate: EstimateRef | None = Field(
        default=None,
        description="The estimate made before the attempt.",
        examples=[
            {"basis": "reference_range", "runs": 3, "list_usd_low": 4.0, "list_usd_high": 40.0}
        ],
    )
    handed: Handed | None = Field(
        default=None,
        description="What cutscene's tools handed the agent, for the tooled and mcp variants.",
        examples=[{"tool_calls": 31, "result_tokens": 18400, "image_tokens": 7374, "sheets": 6}],
    )
    load: Load | None = Field(
        default=None,
        description="Machine load during the attempt.",
        examples=[{"concurrent_runs": 2, "load_avg_1m_start": 3.1}],
    )
    capabilities: dict[str, str] = Field(
        default_factory=dict,
        description="What the capability probe found inside this contestant's sandbox, by capability.",
        examples=[{"image_tool": "ok", "hdr_route": "scale_vt", "plates": "harness render_plate"}],
    )
    tools_enabled: list[str] = Field(
        default_factory=list,
        description="The CLI tools the contestant could use.",
        examples=[["Bash", "Read", "Write", "Edit", "Glob", "Grep"]],
    )
    check_set: CheckSetRef | None = Field(
        default=None,
        description="The check set that ran.",
        examples=[
            {
                "name": "house",
                "version": 1,
                "sha256": "2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b",
            }
        ],
    )
    checks_passed: int = Field(default=0, ge=0, description="Checks that passed.", examples=[27])
    checks_total: int = Field(
        default=0, ge=0, description="Checks that ran or were skipped.", examples=[29]
    )
    hard_ok: bool | None = Field(
        default=None,
        description="True when every hard check passed. None when no checks ran.",
        examples=[False],
    )
    checks: list[CheckOutcome] = Field(
        default_factory=list,
        description="Every check's result.",
        examples=[
            [
                {
                    "name": "true_peak",
                    "version": 1,
                    "layer": "delivery",
                    "hard": True,
                    "ok": True,
                    "rendition": "9x16",
                }
            ]
        ],
    )
    outputs: list[OutputHash] = Field(
        default_factory=list,
        description="The deliverables, by hash.",
        examples=[
            [
                {
                    "name": "talking_head_9x16.mp4",
                    "sha256": "5be1c2d39a7f4e6b8c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b",
                    "rendition": "9x16",
                    "frames": 878,
                    "duration_s": 29.267,
                }
            ]
        ],
    )
    reviews: list[Review] = Field(
        default_factory=list,
        description="Blind human reviews, merged in after the run.",
        examples=[[{"judge": "judge_a", "would_post": False, "tags": ["dead air"]}]],
    )
    cutscene_version: str | None = Field(
        default=None, description="Version of cutscene that ran the attempt.", examples=["0.1.0"]
    )
    machine: str | None = Field(
        default=None,
        description="A short label for the machine, with no user or host name.",
        examples=["apple-m4-24gb"],
    )
    error: str | None = Field(
        default=None,
        description="The failure, for attempts that did not finish.",
        examples=["timeout after 60.0 minutes"],
    )
    requests: int | None = Field(
        default=None, ge=0, description="Model requests the run made.", examples=[34]
    )
    first_request_input_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Input tokens of the first request: the system prompt, the tool list and the brief.",
        examples=[20934],
        json_schema_extra=_TOKENS,
    )
    guide_sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the agent guide handed over. None: the guide was off.",
        examples=["83ca68be6227af2feb15f227485ed18aff8ecae99416a4bd6df3be1b5e8059b4"],
    )
    codex_credits: float | None = Field(
        default=None,
        ge=0.0,
        description="Plan credits the run used, from the snapshot's Codex rate card. None for other CLIs or an unknown rate.",
        examples=[12.4],
        json_schema_extra=unit("credits"),
    )
    plan_window: Literal["five_hour", "seven_day", "weekly"] | None = Field(
        default=None,
        description="The plan window plan_share_pct was read from.",
        examples=["seven_day"],
    )
    plan_resolution_pct: float | None = Field(
        default=None,
        ge=0.0,
        description="The smallest change of the plan window the CLI reports.",
        examples=[1.0],
        json_schema_extra=unit("percentage points"),
    )
    plan_overlap: bool | None = Field(
        default=None,
        description="True when another run on the same CLI overlapped, so plan_share_pct is not this run's alone.",
        examples=[False],
    )
    subagents: list[AgentUsage] = Field(
        default_factory=list,
        description="Each agent of the run with its tokens and turns.",
        examples=[[{"role": "main", "model": "claude-opus-5-5", "tokens": 812345, "turns": 41}]],
    )
    pool_clips: int | None = Field(
        default=None, ge=0, description="Clips in the footage pool handed over.", examples=[8]
    )
    pool_minutes: float | None = Field(
        default=None,
        ge=0.0,
        description="Minutes of footage in the pool.",
        examples=[1.29],
        json_schema_extra=_MINUTES,
    )
    outputs_planned: int | None = Field(
        default=None, ge=0, description="Outputs the task asked for (Task.outputs).", examples=[1]
    )
    outputs_finished: int | None = Field(
        default=None, ge=0, description="Outputs the run delivered.", examples=[1]
    )
    outputs_passing: int | None = Field(
        default=None,
        ge=0,
        description="Delivered outputs that pass every hard check.",
        examples=[1],
    )
    render_calls: int | None = Field(
        default=None, ge=0, description="Render calls made.", examples=[3]
    )
    fix_rounds: int | None = Field(
        default=None,
        ge=0,
        description="Render or check calls that followed a call whose ok was false.",
        examples=[1],
    )
    readbacks: int | None = Field(
        default=None, ge=0, description="Reads of files a cutscene result named.", examples=[1]
    )
    readback_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Estimated tokens of those reads.",
        examples=[1499],
        json_schema_extra=_TOKENS,
    )
    invalid_input_errors: int | None = Field(
        default=None, ge=0, description="Tool results with code invalid_input.", examples=[0]
    )
    budget_tokens: int | None = Field(
        default=None,
        ge=1,
        description="The run's token budget, when one was set.",
        examples=[2000000],
        json_schema_extra=_TOKENS,
    )
    style_within: int | None = Field(
        default=None,
        ge=0,
        description="Style targets the outputs are within (reference edits).",
        examples=[27],
    )
    style_applicable: int | None = Field(
        default=None,
        ge=0,
        description="Style targets that could be measured on the outputs.",
        examples=[31],
    )
    style_closeness: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Mean closeness of the outputs to the style, 0 to 100.",
        examples=[86.7],
    )
    style_worst_group: str | None = Field(
        default=None, description="The style group farthest from its targets.", examples=["color"]
    )
    style_weights: str | None = Field(
        default=None,
        description="Name of the group weight set closeness was computed with (reference.match.WEIGHTS).",
        examples=["prior-1"],
    )
    extra: JsonObject = Field(
        default_factory=dict,
        description="Anything else worth keeping. Reports do not rely on it.",
        examples=[{"note": "pilot"}],
    )

    @model_validator(mode="after")
    def _consistent(self) -> RunRecord:
        wanted = {"timeout": "time", "turn_limit": "turns", "token_limit": "tokens"}.get(
            self.outcome, "none"
        )
        if self.capped_by != wanted:
            raise ValueError(
                f'outcome "{self.outcome}" goes with capped_by "{wanted}", not "{self.capped_by}"'
            )
        if self.outcome == "aborted_outage" and self.scored:
            raise ValueError("an aborted_outage attempt is never scored; set scored to false")
        if self.checks_passed > self.checks_total:
            raise ValueError("checks_passed cannot be larger than checks_total")
        return self

    @property
    def passed(self) -> bool:
        """True when the attempt finished, is scored and passed every hard check."""
        return self.outcome == "finished" and self.scored and self.hard_ok is True


def read_ledger(path: str | os.PathLike[str], *, config: Config | None = None) -> list[RunRecord]:
    """Read a ledger: one results/1 record per line, blank lines skipped.

    A missing file is an empty ledger. A line that is not a valid record
    raises :class:`cutscene.errors.InvalidInput` naming the line number, so a
    damaged ledger is never read as a shorter one. With ``config`` the file
    must be inside its read roots and is opened without following links;
    pass one for any ledger path a caller supplied or a glob found.
    """
    file = Path(os.fspath(path))
    if config is not None:
        try:
            raw = config.read_bytes(file)
        except NotFound:
            return []
        lines = raw.decode("utf-8").split("\n")
    else:
        if not file.is_file():
            return []
        lines = file.read_text(encoding="utf-8").split("\n")
    records: list[RunRecord] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(RunRecord.model_validate_json(line))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "(top level)"
            raise InvalidInput(
                f"{file.name} line {number} is not a results/1 record: {where}: {first['msg']}",
                details={"line": number},
            ) from None
    return records


def _line(record: RunRecord) -> str:
    return json.dumps(record.to_json_dict(), separators=(",", ":"), ensure_ascii=False) + "\n"


def append_ledger(
    path: str | os.PathLike[str], record: RunRecord, *, config: Config | None = None
) -> None:
    """Append one record to a ledger as one line, creating the file and its folder when needed.

    With ``config`` the ledger must be inside its write roots, and neither its
    folders nor the file may be links. Without one (an operator's own ledger
    path) the file itself is still never opened through a link.
    """
    file = Path(os.fspath(path))
    data = _line(record).encode("utf-8")
    if config is not None:
        with config.open_append(file) as handle:
            handle.write(data)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with safefs.open_append(file, walk=False) as handle:
        handle.write(data)


def write_ledger(
    path: str | os.PathLike[str], records: Iterable[RunRecord], *, config: Config | None = None
) -> None:
    """Replace a ledger with the given records, by a fresh temporary file renamed over it.

    With ``config`` the ledger must be inside its write roots (see
    :meth:`cutscene.config.Config.open_write`). Without one the temporary file
    still gets an unguessable name, created with ``O_EXCL``.
    """
    file = Path(os.fspath(path))
    data = "".join(_line(record) for record in records).encode("utf-8")
    if config is not None:
        config.write_bytes(file, data)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    real = Path(os.path.realpath(file.parent)) / file.name
    with safefs.open_write(real, overwrite=True) as handle:
        handle.write(data)

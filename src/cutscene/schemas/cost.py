"""Token counts, usage, price snapshots and cost estimates. Produced by module M9.

Tokens are a headline number beside dollars, because most people pay for an
agent through a plan and not per token. Every count is kept by type:

``input``
    fresh input: read by the model, not from cache and not written to it;
``cache_read``
    input read from the provider's prompt cache;
``cache_write``
    input written to the cache, split by lifetime (``short``, ``long``) where
    the transcript gives the split;
``output``
    output as the provider bills it;
``reasoning``
    reasoning tokens where the transcript reports them, with a flag that says
    whether they are already inside ``output``;
``image``
    the part of the input that was images, where the transcript shows it.

``total`` is input + cache_read + cache_write + output, plus reasoning only
when it is known to be billed outside output. Dollars are list prices from a
dated snapshot; a model with no known price has no dollar figure, never $0.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import Field, model_validator

from cutscene.schemas.base import JsonObject, Model, unit

__all__ = [
    "DEFAULT_PROFILE",
    "AgentUsage",
    "CreditRates",
    "PROFILES",
    "PROFILE_NAMES",
    "TOKEN_TYPES",
    "CostBreakdown",
    "Estimate",
    "EstimateFeatures",
    "LongContextTier",
    "ModelPrice",
    "Outage",
    "P90",
    "PriceSnapshot",
    "Profile",
    "ProfileName",
    "Range",
    "TokenCounts",
    "Usage",
]

_TOKENS = unit("tokens")
_USD = unit("USD")
_RATE = unit("USD per million tokens")

TOKEN_TYPES: tuple[str, ...] = (
    "input",
    "cache_read",
    "cache_write",
    "output",
    "reasoning",
    "image",
)
"""The token types every report prints, in this order."""

Profile = Literal["quality_max", "token_min", "token_max"]

PROFILES: dict[str, str] = {
    "quality_max": "The default. Whatever makes the best cut; a token saving that lowers quality is not taken.",
    "token_min": "The fewest tokens that still pass every hard check.",
    "token_max": "Spend the whole budget: more looks, more passes, more review.",
}
"""The three run profiles a user can pick. Quality comes first when goals conflict, then tokens.

The benchmark reports quality and total tokens for each profile, so the trade
is visible. The brief (M10) and the bench runner (B1) read the profile; the
tools themselves behave the same under every profile.
"""

DEFAULT_PROFILE: Profile = "quality_max"
"""The profile used when none is named."""

ProfileName = Literal["lean", "quality", "max"]
"""The short names people type: ``lean``, ``quality`` and ``max``."""

PROFILE_NAMES: dict[str, Profile] = {
    "lean": "token_min",
    "quality": "quality_max",
    "max": "token_max",
    "token_min": "token_min",
    "quality_max": "quality_max",
    "token_max": "token_max",
}
"""Each of the six spellings of a profile, mapped to the canonical name records keep."""


class TokenCounts(Model):
    """Tokens by type for one attempt, one session or one sum of them."""

    total: int = Field(
        default=0,
        ge=0,
        description="Every token the provider processed: input + cache_read + cache_write + output, plus reasoning when it is billed outside output. Filled from the parts when omitted.",
        examples=[35132544],
        json_schema_extra=_TOKENS,
    )
    input: int = Field(
        default=0,
        ge=0,
        description="Fresh input tokens: not read from cache and not written to it.",
        examples=[256],
        json_schema_extra=_TOKENS,
    )
    cache_read: int = Field(
        default=0,
        ge=0,
        description="Input tokens read from cache.",
        examples=[34520454],
        json_schema_extra=_TOKENS,
    )
    cache_write: int = Field(
        default=0,
        ge=0,
        description="Input tokens written to cache, both lifetimes together.",
        examples=[435237],
        json_schema_extra=_TOKENS,
    )
    cache_write_short: int | None = Field(
        default=None,
        ge=0,
        description="Cache writes with the short lifetime (5 minutes at Anthropic, 30 minutes at OpenAI), when the transcript splits them.",
        examples=[435237],
        json_schema_extra=_TOKENS,
    )
    cache_write_long: int | None = Field(
        default=None,
        ge=0,
        description="Cache writes with the long lifetime (1 hour at Anthropic, 12 hours at OpenAI), when the transcript splits them.",
        examples=[0],
        json_schema_extra=_TOKENS,
    )
    output: int = Field(
        default=0,
        ge=0,
        description="Output tokens as the provider bills them.",
        examples=[176597],
        json_schema_extra=_TOKENS,
    )
    reasoning: int | None = Field(
        default=None,
        ge=0,
        description="Reasoning tokens, where the transcript reports them.",
        examples=[41200],
        json_schema_extra=_TOKENS,
    )
    reasoning_in_output: bool | None = Field(
        default=None,
        description="True: reasoning is already counted inside output. False: it is billed on top. None: not known, and treated as inside output.",
        examples=[True],
        json_schema_extra=unit("boolean"),
    )
    image: int | None = Field(
        default=None,
        ge=0,
        description="The part of the input that was images, where the transcript shows it. Already inside the input counts.",
        examples=[12720],
        json_schema_extra=_TOKENS,
    )

    @model_validator(mode="after")
    def _check_total(self) -> TokenCounts:
        expected = self.input + self.cache_read + self.cache_write + self.output
        if self.reasoning and self.reasoning_in_output is False:
            expected += self.reasoning
        if self.total == 0:
            object.__setattr__(self, "total", expected)
        elif self.total != expected:
            raise ValueError(
                f"total is {self.total} but the parts add up to {expected}; leave total out to have it filled in"
            )
        if self.cache_write_short is not None or self.cache_write_long is not None:
            split = (self.cache_write_short or 0) + (self.cache_write_long or 0)
            if split != self.cache_write:
                raise ValueError(
                    f"cache_write is {self.cache_write} but cache_write_short + cache_write_long is {split}"
                )
        return self

    @property
    def total_input(self) -> int:
        """Fresh input plus cache reads plus cache writes."""
        return self.input + self.cache_read + self.cache_write

    @property
    def uncached(self) -> int:
        """Everything except cache reads: the tokens a provider had to process fresh."""
        return self.total - self.cache_read

    @property
    def cache_read_share(self) -> float:
        """Cache reads as a share of all input tokens. 0.0 when there was no input."""
        return self.cache_read / self.total_input if self.total_input else 0.0

    def plus(self, other: TokenCounts) -> TokenCounts:
        """The sum of two counts. An optional part is None in the sum only when it is None in both."""

        def add(a: int | None, b: int | None) -> int | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        if self.reasoning_in_output == other.reasoning_in_output:
            inside = self.reasoning_in_output
        elif self.reasoning is None:
            inside = other.reasoning_in_output
        elif other.reasoning is None:
            inside = self.reasoning_in_output
        else:
            raise ValueError(
                "cannot add token counts that disagree on whether reasoning is inside output"
            )
        return TokenCounts(
            input=self.input + other.input,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            cache_write_short=add(self.cache_write_short, other.cache_write_short),
            cache_write_long=add(self.cache_write_long, other.cache_write_long),
            output=self.output + other.output,
            reasoning=add(self.reasoning, other.reasoning),
            reasoning_in_output=inside,
            image=add(self.image, other.image),
        )

    @classmethod
    def sum(cls, counts: Iterable[TokenCounts]) -> TokenCounts:
        """The sum of any number of counts. An empty input gives all zeros."""
        out = cls()
        for item in counts:
            out = out.plus(item)
        return out


class Outage(Model):
    """Why a run stopped for a reason that is not the agent's fault. Such a run is retried and never scored."""

    kind: Literal["usage_limit", "rate_limit", "auth", "overloaded", "network"] = Field(
        description="What stopped it."
    )
    detail: str = Field(
        description="The line of the CLI's own error text that matched. Tool output is never matched."
    )
    resets_at: int | None = Field(
        default=None,
        description="When the cap lifts, as Unix time, when the message says.",
        json_schema_extra=unit("seconds since 1970"),
    )


class Usage(Model):
    """What one agent run consumed, parsed from its CLI transcript."""

    harness: str = Field(description="The agent CLI.", examples=["claude-code"])
    model: str | None = Field(
        default=None, description="The model id the transcript names.", examples=["claude-opus-5-5"]
    )
    cli_version: str | None = Field(
        default=None, description="The CLI's version.", examples=["2.1.301"]
    )
    tokens: TokenCounts = Field(default_factory=TokenCounts, description="Tokens by type.")
    request_input_tokens: list[int] | None = Field(
        default=None,
        description="Input size of each model request (fresh + cache read + cache write), when the transcript gives per-request counts. Long-context pricing needs it.",
    )
    request_tokens: list[TokenCounts] | None = Field(
        default=None,
        description="Tokens by type of each model request, in order, when the transcript gives per-request counts. With it, long-context pricing bills each request at its own tier exactly.",
    )
    turns: int | None = Field(
        default=None,
        ge=0,
        description="Agent turns as the CLI counts them. None where the CLI has no such count.",
    )
    tool_calls: int = Field(
        default=0,
        ge=0,
        description="Tool calls made, counted the same way for every CLI: one per shell command, file edit or MCP call.",
    )
    permission_denials: int = Field(default=0, ge=0, description="Tool calls the sandbox refused.")
    subagents: int = Field(default=0, ge=0, description="Subagent runs started.")
    agents: list[AgentUsage] = Field(
        default_factory=list,
        description="Each agent of the run with its tokens and turns, the main one first, where the transcript tells them apart.",
    )
    cli_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="The CLI's own cost figure, where it reports one. Kept as a cross-check.",
        json_schema_extra=_USD,
    )
    duration_ms: int | None = Field(
        default=None,
        ge=0,
        description="Run time as the CLI reports it.",
        json_schema_extra=unit("milliseconds"),
    )
    api_duration_ms: int | None = Field(
        default=None,
        ge=0,
        description="Time spent waiting on the model, as the CLI reports it.",
        json_schema_extra=unit("milliseconds"),
    )
    plan_used_percent_delta: float | None = Field(
        default=None,
        description="Change in the plan's rate-limit window during the run, where the CLI reports the window.",
        json_schema_extra=unit("percentage points"),
    )
    completed: bool = Field(
        default=False, description="True when the transcript ends in a successful result."
    )
    partial: bool = Field(
        default=False,
        description="True when the run was killed or crashed and the counts come from the turns seen so far.",
    )
    error: str | None = Field(
        default=None, description="The failure, when the run did not complete."
    )
    outage: Outage | None = Field(
        default=None,
        description="Set when the failure is a usage cap, a rate limit, a lost login or an outage.",
    )
    final_text: str = Field(default="", description="The agent's last message.")
    by_model: JsonObject = Field(
        default_factory=dict,
        description="Token counts per model id, summed from the transcript's messages; fast mode is keyed '<model> (fast)'.",
    )


class LongContextTier(Model):
    """Prices that apply to a request whose input is above a threshold. None means the short-context price applies."""

    threshold_tokens: int = Field(
        gt=0,
        description="A request with more input tokens than this is billed at this tier.",
        examples=[272000],
        json_schema_extra=_TOKENS,
    )
    input: float | None = Field(
        default=None, ge=0.0, description="Fresh input.", json_schema_extra=_RATE
    )
    cache_read: float | None = Field(
        default=None, ge=0.0, description="Input read from cache.", json_schema_extra=_RATE
    )
    cache_write_short: float | None = Field(
        default=None, ge=0.0, description="Short-lifetime cache writes.", json_schema_extra=_RATE
    )
    cache_write_long: float | None = Field(
        default=None, ge=0.0, description="Long-lifetime cache writes.", json_schema_extra=_RATE
    )
    output: float | None = Field(
        default=None, ge=0.0, description="Output.", json_schema_extra=_RATE
    )


class CreditRates(Model):
    """A plan's credit rate card for one model: credits per million tokens of each type."""

    input: float = Field(
        ge=0.0, description="Fresh input.", json_schema_extra=unit("credits per million tokens")
    )
    cache_read: float = Field(
        ge=0.0,
        description="Input read from cache.",
        json_schema_extra=unit("credits per million tokens"),
    )
    output: float = Field(
        ge=0.0,
        description="Output, reasoning included.",
        json_schema_extra=unit("credits per million tokens"),
    )


class AgentUsage(Model):
    """One agent of a run, the main one or a subagent, with what it used."""

    role: str = Field(description="main, or the subagent's name or type.", examples=["main"])
    model: str | None = Field(default=None, description="The model the agent ran on.")
    tokens: int = Field(
        default=0, ge=0, description="Every token it processed.", json_schema_extra=_TOKENS
    )
    turns: int | None = Field(
        default=None, ge=0, description="Its turns, where the CLI counts them."
    )


class ModelPrice(Model):
    """List prices of one model, in dollars per million tokens. None means not published where it was checked."""

    id: str = Field(description="The model id agent CLIs use.", examples=["claude-opus-5-5"])
    name: str = Field(description="The model's display name.", examples=["Claude Opus 5.5"])
    provider: str = Field(description="Who sells it.", examples=["anthropic"])
    aliases: list[str] = Field(
        default_factory=list, description="Other ids that name the same model."
    )
    input: float | None = Field(
        default=None, ge=0.0, description="Fresh input.", json_schema_extra=_RATE
    )
    cache_read: float | None = Field(
        default=None, ge=0.0, description="Input read from cache.", json_schema_extra=_RATE
    )
    cache_write_short: float | None = Field(
        default=None,
        ge=0.0,
        description="Input written to cache with the short lifetime.",
        json_schema_extra=_RATE,
    )
    cache_write_long: float | None = Field(
        default=None,
        ge=0.0,
        description="Input written to cache with the long lifetime.",
        json_schema_extra=_RATE,
    )
    cache_lifetimes: tuple[str, str] | None = Field(
        default=None,
        description="What short and long mean for this provider.",
        examples=[["5m", "1h"]],
    )
    output: float | None = Field(
        default=None, ge=0.0, description="Output.", json_schema_extra=_RATE
    )
    long_context: LongContextTier | None = Field(
        default=None,
        description="The tier for requests above a context threshold, where the provider has one.",
    )
    credits: CreditRates | None = Field(
        default=None,
        description="The plan's credit rate card for this model, where the provider bills plan use in credits (Codex).",
    )
    source_url: str = Field(description="The page the numbers were read from.")
    read_on: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="The date the page was read.",
        examples=["2026-11-24"],
    )
    notes: str = Field(
        default="",
        description="Anything a reader needs to know, such as a value read through a fetch tool and not yet confirmed by a person.",
    )


class PriceSnapshot(Model):
    """``prices/<date>.json``: prices pinned into every run record, so an old report reproduces."""

    schema_: Literal["prices/1"] = Field(
        default="prices/1", alias="schema", description="Format name and version."
    )
    id: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="The snapshot's date, which is its id.",
        examples=["2026-11-23"],
    )
    currency: Literal["USD"] = Field(default="USD", description="Currency of every price.")
    models: list[ModelPrice] = Field(description="One entry per model.")
    notes: str = Field(default="", description="What was checked and what could not be confirmed.")

    def find(self, model_id: str) -> ModelPrice | None:
        """The price entry for a model id or alias, compared without case."""
        wanted = model_id.strip().lower()
        for entry in self.models:
            if wanted == entry.id.lower() or wanted in (a.lower() for a in entry.aliases):
                return entry
        return None


class CostBreakdown(Model):
    """List-price dollars for one run's usage. Every amount is None when a needed price is unknown."""

    snapshot: str = Field(description="The price snapshot used.", examples=["2026-11-23"])
    model: str = Field(description="The model id that was priced.")
    priced: bool = Field(
        description="False when a needed price is unknown. Reports then print n/a, never $0."
    )
    input_usd: float | None = Field(
        default=None, description="Fresh input.", json_schema_extra=_USD
    )
    cache_read_usd: float | None = Field(
        default=None, description="Cache reads.", json_schema_extra=_USD
    )
    cache_write_usd: float | None = Field(
        default=None, description="Cache writes, both lifetimes.", json_schema_extra=_USD
    )
    output_usd: float | None = Field(default=None, description="Output.", json_schema_extra=_USD)
    total_usd: float | None = Field(default=None, description="The sum.", json_schema_extra=_USD)
    per_request: bool = Field(
        default=False,
        description="True when each request was priced at its own context tier. False: priced at the short-context tier.",
    )
    long_context_requests: int | None = Field(
        default=None,
        description="Requests billed at the long-context tier, when requests were priced one by one.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything assumed, such as cache writes with no lifetime split priced at the short lifetime.",
    )


class Range(Model):
    """A low, an optional middle and a high value. What they mean is in the estimate's ``label``."""

    low: float = Field(description="The low end.")
    mid: float | None = Field(
        default=None, description="The fitted median. None for a range taken from reference jobs."
    )
    high: float = Field(description="The high end.")


class P90(Model):
    """A 90th-percentile bound, printed only once 20 finished runs stand behind it."""

    total_tokens: float = Field(
        description="Nine in ten comparable runs used fewer tokens.", json_schema_extra=_TOKENS
    )
    list_usd: float | None = Field(
        default=None, description="The same bound in list-price dollars.", json_schema_extra=_USD
    )
    minutes: float = Field(
        description="The same bound in wall minutes.", json_schema_extra=unit("minutes")
    )
    coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Share of past runs that came in under their own bound. Near 0.9 when the bound is honest.",
        json_schema_extra=unit("fraction"),
    )
    n: int = Field(ge=20, description="Finished runs behind the bound.")


class EstimateFeatures(Model):
    """What the estimator knows about a job before it runs."""

    footage_minutes: float = Field(
        default=0.0,
        ge=0.0,
        description="Total length of the footage in the set.",
        json_schema_extra=unit("minutes"),
    )
    clip_count: int = Field(default=0, ge=0, description="Files in the set.")
    transcript_words: int = Field(default=0, ge=0, description="Words in the set's transcripts.")
    output_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Length of the deliverable.",
        json_schema_extra=unit("seconds"),
    )
    rendition_count: int = Field(default=1, ge=1, description="Output sizes asked for.")
    handoff_tokens: int = Field(
        default=0, ge=0, description="Size of the brief.", json_schema_extra=_TOKENS
    )
    variant: str = Field(
        default="guided", description="Handoff variant: lean, guided, tooled, mcp or raw."
    )
    mcp: bool = Field(default=False, description="True when the MCP server is attached.")
    profile: Profile = Field(
        default=DEFAULT_PROFILE,
        description="Run profile: quality_max (default), token_min or token_max.",
    )


class Estimate(Model):
    """A token, cost and time estimate for one run, made before it starts.

    The ``estimate_cost`` tool returns exactly this. It does not repeat the
    model, harness, variant or task it was asked about. What ``basis`` says
    decides how the numbers may be quoted: a range from reference jobs is
    never a forecast, and ``p90`` is absent until 20 runs exist.
    """

    basis: Literal["reference_range", "fitted", "fitted_p90"] = Field(
        description="reference_range: no history for this model and task family, so low and high are the smallest and largest reference jobs. fitted: a fitted median with the observed minimum and maximum. fitted_p90: 20 or more runs, so p90 is filled."
    )
    label: str = Field(
        description="The sentence to print beside the numbers.",
        examples=["range from 3 reference jobs (min, max), not a forecast"],
    )
    runs: int = Field(ge=0, description="Finished runs, or reference jobs, behind the estimate.")
    total_tokens: Range = Field(description="All tokens, every type together.")
    tokens: TokenCounts | None = Field(
        default=None,
        description="Expected tokens by type at the middle of the range. None for a reference range.",
    )
    list_usd: Range | None = Field(
        default=None, description="List-price dollars. None when the model has no known price."
    )
    minutes: Range = Field(description="Wall-clock minutes.")
    p90: P90 | None = Field(
        default=None, description="The 90th-percentile bound. None with fewer than 20 runs."
    )
    price_snapshot: str = Field(description="The price snapshot used.", examples=["2026-11-23"])
    over_cap: bool = Field(
        default=False,
        description="True when the high end exceeds the caller's cap, so the runner asks before starting.",
    )
    notes: list[str] = Field(
        default_factory=list, description="Caveats, such as an unpublished price."
    )

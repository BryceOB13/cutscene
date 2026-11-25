# What an edit costs: tokens, dollars and minutes

This page explains how cutscene counts what an agent's edit costs, what `cutscene estimate` prints, what two recorded sessions with cutscene cost, and one baseline edit, made before cutscene existed, measured in full. cutscene itself spends no tokens and has no account, credits or paid tier; the agent is the paid part. Dollar figures here are list prices times token counts, not invoices. On a subscription plan they are the API-equivalent cost.

## How cost is counted

The cost layer (`src/cutscene/cost/`) reads the transcripts Claude Code and Codex write and prices each run by token type at a dated price snapshot:

| Token type | Priced at |
|---|---|
| Fresh input | the model's input rate |
| Cache reads | the cache-read rate |
| Cache writes | the short or long cache-write rate, by the cache lifetime each write used |
| Output, including reasoning | the output rate |

A snapshot is `prices/<date>.json`, one row per model with its source page and the date it was read. A run record pins the snapshot it was priced at, and a snapshot is never edited after that; a price change is a new dated file.

```
cutscene prices show                 # the newest snapshot
cutscene prices show 2026-11-23      # an older one
```

Counting traps the parsers handle:

- **Claude Code writes one response's usage on several rows.** Summing rows reported 62.2M cache reads for one run; deduplicated by message id and request id, it was 34.5M. cutscene deduplicates.
- **Codex's per-response records summed 1.6% above its session counter** on one long session. cutscene uses the per-response records.
- **Codex long-context pricing.** Requests above 272,000 input tokens cost more. When a Codex event stream carries no per-request input sizes, its runs are priced at the short-context tier, and the record says so.
- **Token budgets are counted with `o200k_base`.** Claude's own count of the same tool-result text ran a median 1.34 times higher in earlier transcripts (n = 156 results of 2,000 or more characters).

## Estimate before you run

```
cutscene estimate --model claude-opus-5-5 --task talking_head
```

```json
{"status":"ok","result":{"basis":"reference_range","label":"range from 3 reference jobs (min, max), not a forecast","runs":3,"total_tokens":{"low":1598000.0,"high":7794000.0},"list_usd":{"low":0.59,"high":2.8},"minutes":{"low":2.2,"high":10.7},"price_snapshot":"2026-11-24","notes":["minutes from one timed job: 35.1M tokens in 48.2 min"]},"elapsed_ms":235}
```

(Output of Nov 24, 2026.) Until 20 runs of history exist for a task family, the estimate is a labeled range drawn from three reference jobs, and it says it is not a forecast. The range moves with the model's prices and with how the job is sized. `cutscene demo` sizes its own edit list and prices it for Claude Sonnet 5.5: 2,008,000 to 9,793,000 tokens, $0.37 to $1.76. `cutscene estimate --model gpt-6-astra --harness codex --task lineup_reel --variant mcp` prints 1,721,000 to 8,393,000 tokens and $2.41 to $11.66; the recorded Codex run below used 1,068,587 tokens and $2.21, under that range. `--edl` sizes the job from an edit list instead of a task; `--harness codex` and `--variant` change the assumptions. The benchmark stops a run within one usage event of its token budget.

## Two recorded sessions with cutscene

Two agent sessions on the sample media in `examples/media/`, both to the brief "cut a short vertical reel on the beat", both through the MCP server, on Nov 24, 2026:

| | Codex | Claude Code |
|---|---|---|
| Model | GPT-6 Astra | Claude Opus 5.5 |
| Client | Codex CLI 0.163.0 | Claude Code 2.1.331 |
| cutscene calls | 10: `probe`, `beat_grid`, `transcribe`, 5 `contact_sheet`, 2 `render` | 9: `probe`, `beat_grid`, `contact_sheet`, 2 `render`, `run_checks`, and 3 refused calls |
| Tokens | 1,068,587 | 1,258,359 |
| By type | 109,153 fresh input, 956,160 cached input, 3,274 output | 38 fresh input, 101,480 cache write, 1,146,430 cache read, 10,411 output |
| List price | $2.21 | $1.25 |
| Minutes | 2.7 | 2.3 |
| Result | 6.7 s, 6 of 6 cuts on the beat, 19 of 19 checks | 7.2 s, 6 of 6 cuts on the beat, 18 of 18 checks |


One run each, on different setups: the Codex run was started by `cutscene bench run` in a fenced folder, and the Claude Code run by `claude -p` with an MCP config file and the person's own plugins loaded. They show that both clients work and what a session costs. They do not compare the models. Cached input was 89% of the Codex run's tokens and 91% of the Claude Code run's. The three refused calls came from starting that server with `uv --directory`, which moves its working folder to the clone; `uv run --project` and `uvx` keep the client's folder. The full records are in [assets/agent_runs.json](assets/agent_runs.json).

No session on speech footage has been recorded with cutscene, so there is no with-cutscene figure for a talking-head cut.

## A baseline edit, measured in full

One agent cutting a 30-second talking-head intro from five clips of event footage, with a shell and ffmpeg, before cutscene existed (Claude Opus 5.5 in Claude Code, priced at the 2026-11-23 snapshot): 35.1M tokens, $12.61 at list price, 48 minutes, 120 turns and 134 tool calls.

| Token type | Tokens | Share of tokens | Dollars at list | Share of dollars |
|---|---|---|---|---|
| Cache reads | 34,520,454 | 98.3% | $6.90 | 55% |
| Cache writes (5-minute) | 435,237 | 1.2% | $2.18 | 17% |
| Fresh input | 256 | under 0.01% | $0.001 | under 0.1% |
| Output, including 103,321 thinking | 176,597 | 0.5% | $3.53 | 28% |
| Total | 35,132,544 | | $12.61 | |

Shares of tokens are of the total; cache reads were 98.8% of input tokens. cutscene's parser reproduces the hand price to the cent.

What drove it: turns times the context re-read on each turn, about 291,000 tokens here, not the length of the answers. In this run the system prompt and tool definitions the client loaded were 37% of all tokens. Across 15 earlier agent runs, images were 59% of the tokens that tool results added.

Four checking agents on that cut cost $11.62 more (92% of the edit's dollars, 71% of its tokens) and missed the problems a person saw on first viewing. Those standards are code checks in cutscene now ([checks.md](checks.md)). The edit and its checkers together: 60.14M tokens, $24.24, 89.6 minutes summed.

A second baseline, also before cutscene: cutting 22 short clips from one staged studio shoot in one job (Codex, three GPT-6 models) took 37.8M tokens and $35.79 at list, about 1.7M tokens and $1.63 per clip. Not a controlled comparison (different tasks, agents and output complexity), but the job that studied a whole shoot once and cut 22 clips spent about one twentieth per clip of what one talking-head cut spent.

None of the baseline numbers is a result of cutscene, and the baseline is a larger task than the two recorded sessions above, so the two are not a comparison. This release has no measurement of whether cutscene changes what an edit costs. The benchmark ([benchmark.md](benchmark.md)) is the instrument that would measure it.

## In the benchmark

Every benchmark run record (`results/1`) carries tokens by type, the cached share, list dollars at its pinned snapshot, the share of a plan's window where the CLI reports it, minutes, turns, tool calls and the size of everything cutscene handed the agent. `cutscene bench report` writes `cost.md` and `runs.csv` with tokens per finished, per passing and per would-post edit.

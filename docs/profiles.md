# Profiles and token efficiency

This page covers the three profiles (what each changes and what none of them change) and how cutscene keeps what it hands an agent small: compact results, contact sheets instead of frames, a schema the agent reads once, and a tool list with a budget. The tables of settings, guide sizes and result budgets are generated from `src/cutscene/profiles.py`.

Token counts on this page use tiktoken's `o200k_base` encoding on the compact JSON an agent receives, and image tokens use Claude's published rule, ceil(w / 28) x ceil(h / 28). Claude's own count of tool-result text ran a median 1.34 times higher than `o200k_base` in earlier transcripts (n = 156 results of 2,000 or more characters).

## The three profiles

You pick one profile when a session starts and it holds for the whole session:

- **`lean`** (stored as `token_min`): the fewest tokens that still pass every hard check.
- **`quality`** (stored as `quality_max`), the default: whatever makes the best cut. A token saving that lowers quality is not taken.
- **`max`** (stored as `token_max`): spend the budget on more looks, more passes and more review.

```
cutscene --profile lean render edl.json --out-dir out/cut --task talking_head
cutscene mcp --profile max --root /path/to/footage --out /path/to/project/out
```

`[run] profile` in `cutscene.toml` or the `CUTSCENE_PROFILE` environment variable sets it too. Records, estimates and reports print both names, as "lean (token_min)".

### What a profile changes

<!-- BEGIN GENERATED: profiles -->
| Setting | `lean` (token_min) | `quality` (quality_max) | `max` (token_max) | What it controls |
|---|---|---|---|---|
| `sheet_image_budget` | `1000` | `1650` | `4784` | Most image tokens a contact sheet at default arguments may cost, by ceil(w / 28) x ceil(h / 28). |
| `sheet_max_edge_px` | `1568` | `1568` | `2576` | Longest side a contact sheet may reach. |
| `transcript_view` | `phrases` | `phrases` | `words` | phrases: one [start-end] line per phrase; words: every word with its start time. |
| `transcript_budget_tokens` | `6000` | `6000` | `11500` | Default text budget of a transcribe result. |
| `checks_detail` | `failures` | `failures` | `all` | failures: run_checks lists problems only; all: every check with its measured and wanted value. |
| `review_sheet` | `on_failure` | `final` | `every_round` | When a render attaches its review sheet: only when a check fails, for the final render, or after every round. |
| `looks` | `when_needed` | `per_choice` | `every_clip` | How often the guide asks for a contact sheet. |
| `looks_before_first_render` | `2` |  |  | Most looks the guide allows before the first render. |
| `fix_rounds` | `2` | `4` | `6` | Fix rounds before the guide says to stop and report what still fails. |
| `after_pass` | `stop` | `one_look` | `taste_rounds` | What the guide asks for once every hard check passes. |
| `taste_rounds` | `0` | `0` | `6` | Most taste rounds after the hard checks pass. |
| `independent_review` | `False` | `False` | `True` | True when the guide asks for one reviewer that sees only the brief and the final review sheet. |
| `run_budget` | `twice_estimate_high` | `optional` | `required` | The token budget of a run cutscene starts: twice the top of the estimate, none unless set, or required. |
| `budget_lines_from` |  |  | `0.8` | Share of the run budget at which budget lines start. |
| `wind_down_at` |  |  | `0.9` | Share of the run budget at which the run winds down. |
<!-- END GENERATED: profiles -->

### What no profile changes

The tools, their names and input schemas, every task's check set and its hard checks, the compact results and the footage. No tool input has a field named `profile`, so `tools/list` is the same bytes under every profile, and a client's cached tool list stays valid when you switch.

### The agent guide

Each profile has a short agent guide: the order of work, how many looks to take, when to stop. `cutscene guide` prints it; the MCP prompt `edit_from_brief` and the server's instructions carry it.

<!-- BEGIN GENERATED: guide-sizes -->
| Profile | Agent guide (`cutscene guide`) | MCP server instructions |
|---|---|---|
| `lean` | 427 tokens | 116 tokens |
| `quality` | 458 tokens | 116 tokens |
| `max` | 500 tokens | 116 tokens |

Limits held by tests: 500 tokens for a guide, 150 for the server instructions.
<!-- END GENERATED: guide-sizes -->

## How results stay small

A tool result stays in the model's context for the rest of the session and is read again on every later turn. So every tool returns a compact result: counts, paths and the few numbers the next decision needs. Anything longer goes to a file, and the result names it in `detail`, `report`, `plan` or a similar field.

The rules every tool follows:

- Lists are capped at 20 entries (50 issues for `validate_edl`), and a capped list says how many it left out and where the full list is.
- A per-file table is `columns` plus `rows`, so key names are sent once.
- No result repeats its input or carries a hash; hashes are in the receipt.
- Empty and default fields are left out of the JSON.
- No result carries ffmpeg output. A failure carries at most 8 lines of stderr, each cut to its first 40 and last 80 characters.
- Paths print relative to the project folder where they can, and cache file names are 16 hex characters. A path outside the project folder prints absolute and can cost 40 to 50 tokens, so keep the output root inside the project.
- Results are deterministic: sorted, with no timestamps or random ids, so a repeated call returns the same text.

### Result budgets

Each tool's compact result has a budget, and `tests/test_token_conformance.py` measures every registered tool against it under all three profiles, including refused and failing calls:

<!-- BEGIN GENERATED: result-budgets -->
| Tool or command | Budget |
|---|---|
| `probe` | 450 tokens + 75 per table row |
| `transcribe` | 250 tokens + the call's own `budget_tokens` |
| `contact_sheet` | 250 tokens + 35 per file |
| `beat_grid` | 350 tokens |
| `load_context` | 200 tokens + the call's own `budget_tokens` |
| `validate_edl` | 60 tokens + 90 per issue |
| `estimate_cost` | 250 tokens |
| `render` | 300 tokens + 80 per issue |
| `run_checks` | 120 tokens + 80 per issue + 40 per check listed |
| `export` | 350 tokens |
| `reference_analyze` | 400 tokens |
| `style_match` | 400 tokens |
| `photo validate` | 60 tokens + 90 per issue |
| `photo render` | 300 tokens |
| `photo check` | 120 tokens + 80 per issue + 40 per check listed |

No result passes 14,000 tokens or 48,000 characters, whatever its input.
<!-- END GENERATED: result-budgets -->

An envelope that is not `ok` stays within 500 tokens, or 60 plus 90 per listed issue.

### Measured sizes

| What | Size | How it was measured |
|---|---|---|
| The demo's whole loop on the sample set | 3,428 tokens of results plus 896 image tokens | `cutscene demo`, Nov 24, 2026; see [quickstart.md](quickstart.md#run-the-demo) |
| Validating a 60-segment, 30 s edit | 31 tokens | `validate_edl` on a valid edit with 2 renditions, 900 frames |
| An edit list with 18 planted mistakes | 17 errors in one call, each with a fix, 1,000 tokens | The 18th mistake, an overlay timed to `beat:9999`, depended on one of the others: the music's start was itself a beat anchor, which `music_start_anchor` reported |
| A beat-cut reel's full pass on real footage | 1,887 tokens over 10 calls; no result over 238 | beat grid, validate, draft, final, two check runs, four exports; no model ran |
| A talking-head cut's full pass on real footage | 2,994 tokens over 12 calls; the largest result 586 | transcribe, validate, draft, checks, final, checks, six exports; no model ran |
| Probing 43 camera files (65 minutes of footage) | 2,599 tokens | One `cutscene probe` call. Default `ffprobe` output for the same files is 40,682 tokens and its JSON form 68,132. A shell agent that scripts `ffprobe -show_entries -of csv` reads about as little; cutscene makes the compact form the default |
| A packed transcript | 184 tokens for a 21-second clip of 51 words | `transcribe` with mlx-whisper large-v3-turbo: phrase lines with times |
| A context pack's brief | cut to the budget given, 1,500 tokens by default | `load_context`; the example pack's brief measured 1,190 tokens in the demo |
| The edl/1 schema | 12,909 tokens | Served as the resource `cutscene://schema/edl/1` and by `cutscene schema edl`, read once, never part of a tool definition |

The two full passes were measured on real footage in the Nov 24 integration run, before the profiles existed; the demo row is from the current build.

### Contact sheets instead of frames

By Claude's image rule one 1080x1920 frame is 2,691 image tokens, and twelve of them are 32,292. A contact sheet puts many time-stamped frames of one or more clips into one image and returns its cost in image tokens for two providers. Under the default profile a sheet at default arguments stays within 1,650 image tokens (1,000 under `lean`, 4,784 under `max`). In the demo, one sheet of all 7 clips was 1564x448 pixels and about 896 image tokens.

### The tool list

`cutscene mcp` lists the nine core tools by default. A client that sends every tool definition on every turn pays for the list again each turn, and the other three tools are called once per job at most. The sizes are in [mcp.md](mcp.md#tools), and `tests/test_tool_budget.py` fails the build when the core list passes 2,600 tokens, the full list passes 3,000, or one tool passes 450.

## What cutscene does not claim

This release has no measurement of whether cutscene lowers the tokens, dollars or minutes an agent spends on an edit. The sizes above are the sizes of what cutscene hands an agent. What a whole edit costs depends on the agent's turns and the context it re-reads on each one; [cost.md](cost.md) shows how cost is counted and a baseline measured before cutscene existed.

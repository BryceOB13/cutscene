# Benchmark

This page describes cutscene's benchmark: the tasks, the arms and adapters, how runs are isolated and limited, the blind review, the statistics rules, how to run it on the generated set or your own footage, and every agent run recorded so far with its method. The task table is generated from `tasks/*/task.toml`.

The benchmark answers questions like "which agent, in which harness, passes every hard check on this task, at what cost in tokens, dollars and minutes, and would a person post the result". It records everything needed to answer them; this release does not publish a comparison between models (see [Results](#results)).

## Tasks

<!-- BEGIN GENERATED: tasks -->
| Task | Family | What it asks | Renditions | Default set |
|---|---|---|---|---|
| `carousel` | aesthetic | Carousel: three to ten photos, one grade, a caption | slides (post/1) | synthetic |
| `grade_match` | aesthetic | Grade match: one look across clips shot differently | 9x16 | synthetic |
| `lineup_reel` | aesthetic | Lineup reel: one look per beat, cut to the music | 9x16 | synthetic |
| `ramp_reel` | aesthetic | Speed-ramp reel: slow motion and ramps fitted to the beat | 9x16, 1x1 | synthetic |
| `revision` | talking_head | Revision: answer a reviewer's notes on a base cut, and change nothing else | 9x16, 4x5 | synthetic |
| `talking_head` | talking_head | Talking head: one answer, captions, the pack's logo, a music bed | 9x16, 4x5 | synthetic |
<!-- END GENERATED: tasks -->

Each task is a folder under `tasks/`: `task.toml` (the spec, limits, rubric and failure tags), `checks.toml`, `instruction.md` (the brief, with placeholders the harness fills), `solution/` (the reference answer on the generated set, which passes every hard check there) and `broken/` (a negative control that must fail the checks `checks.toml` names in `must_fail`). Every task file carries a canary line (`tasks/CANARY.md`) so the data can be filtered out of training corpora. `revision` starts from a base cut and a reviewer's notes, and its check set may add checks to the base task's set but never remove or loosen one.

Footage sets: `synthetic` (the generated test set, made on the fly), `sample` (the committed sample set in `examples/media/`), a set you froze with `cutscene bench prep`, or a folder.

## Arms, variants and adapters

The handoff is the folder an agent starts in: `instruction.md` with the brief filled in, `task.toml`, and what its variant adds.

| Variant | The agent gets | Arm |
|---|---|---|
| `raw` | a shell and ffmpeg, and its own guide | shell |
| `tooled` | a `cutscene` command and a `cutscene.toml` | cli |
| `mcp` | `cutscene mcp` as an MCP server | mcp |
| `guided` | the edit-list format and a paragraph on the working method | |
| `lean` | the edit-list format without the method paragraph | |

The guide is a separate axis (`--guide on|off|both`): with it on, the brief opens with the profile's agent guide (or the shell guide for `raw`). The brief holds no date, time, run id or absolute path, so repetitions of one cell get the same bytes.

| Adapter | `--model` | What it runs |
|---|---|---|
| Claude Code | `claude-code:<model>`, or a bare model id such as `claude-opus-5-5` | the `claude` CLI, logged in |
| Codex | `codex:<model>`, such as `codex:gpt-6-luna` | the `codex` CLI, logged in |
| oracle | `oracle` | the task's reference solution; needs no key |
| broken | `broken` | the task's negative control; needs no key |
| mock | `mock` | a fixed 1.5 s edit; needs no key |
| auto-editor | `auto-editor` | the non-LLM `auto-editor` tool on cleanup tasks, when it is installed |

The four key-less adapters let the whole loop (run, check, review, report) run offline, which is how the test suite covers it.

## Isolation and limits

- Every run gets an empty folder outside any repository: no parent of it may hold `AGENTS.md`, `CLAUDE.md`, `.agents` or `.git`, and nothing from the task's `solution/`, `broken/` or `checks.toml` may be inside it. The check runs before the handoff is copied in and again after.
- Claude Code and Codex runs get read fences, so the agent cannot read outside its run folder and its footage.
- Before the agent starts, the harness transcribes every file with sound into the run's own cache, so an agent whose sandbox has no GPU access still gets transcripts.
- Each run has a wall-clock limit (`--minutes`), a turn limit counted as tool calls (`--turns`), a token budget (`--budget-tokens`, stopped within one usage event) and a dollar cap (`--cap-usd`). `run` prints an estimate first and refuses a run whose estimate passes the budget or cap unless you pass `--yes`.
- After the agent finishes, the harness renders and checks the deliverable itself. It never takes an agent's word that a check passed.
- `cutscene doctor --ping` probes what each logged-in CLI's sandbox offers (image tool, MCP start). It spends tokens.

## Run it

`bench run` refuses a work folder inside a repository, so run it from a folder outside the clone:

```
mkdir -p ~/cutscene-bench && cd ~/cutscene-bench
alias cutscene='uv run --project ~/cutscene cutscene'      # where you cloned it

cutscene bench run --task lineup_reel --task grade_match --model oracle --model broken --set synthetic
cutscene bench status
cutscene bench report
```

Real output of the `run` above (Nov 24, 2026, Apple M4, load average 9; 24 s):

```
local-grade_match-broken-tooled-quality_max-r1-a1: finished, 0 tokens (cache read 0), n/a, 0.0 min, 18 of 19 checks, hard checks fail
local-grade_match-oracle-tooled-quality_max-r1-a1: finished, 0 tokens (cache read 0), n/a, 0.0 min, 19 of 19 checks, hard checks pass
local-lineup_reel-broken-tooled-quality_max-r1-a1: finished, 0 tokens (cache read 0), n/a, 0.0 min, 18 of 19 checks, hard checks fail
local-lineup_reel-oracle-tooled-quality_max-r1-a1: finished, 0 tokens (cache read 0), n/a, 0.0 min, 19 of 19 checks, hard checks pass
{"runs":4,"finished":4,"passed":2,"ledger":"out/runs/local/ledger.jsonl"}
```

Every attempt is appended to `out/runs/<suite>/ledger.jsonl` as a `results/1` record: the task, model, harness and CLI version, variant, profile, outcome, every check result, tokens by type, list dollars at the pinned price snapshot, minutes, turns, tool calls, the size of what cutscene handed the agent, and the hashes of the brief, the footage manifest and the check set.

`bench report` writes `out/reports/`: `scoreboard.md` and `scoreboard.csv` (one row per model, task, arm and profile), `runs.csv`, `cost.md`, `failures.md`, `profiles.md`, `pools.md`, `readme_table.md` and `dial.svg`.

With a logged-in CLI, the same command runs a real agent:

```
cutscene bench run --task lineup_reel --model codex:gpt-6-luna --variant tooled --variant mcp --reps 3 --set synthetic
```

That spends tokens; the estimate printed first says roughly how many.

### On your own footage

The footage must be inside a footage root, so name its folder in a `cutscene.toml` in the bench folder:

```toml
[roots]
footage = [".", "/path/to/footage"]
output = "out"
```

```
cutscene bench prep my_shoot /path/to/footage      # freeze a set: read-only clones, manifest, proxies, transcripts, beats
cutscene bench run --task lineup_reel --model codex:gpt-6-luna --set my_shoot
```

`prep` clones every source into the set folder (an APFS clone on macOS, so camera originals cost no disk space until a file changes), makes the clones read-only and fingerprints them, then writes proxies, transcripts and beat grids beside them where an engine is available. A run record pins the manifest's hash, and `originals_untouched` re-reads every file after the run. `prep` makes a beat grid of every audio file it is given, and an audio file with no sound in it stops the prep ("holds no sound, so it has no beats"); pass the files you want one by one, or add `--no-beats`.

### Other commands

| Command | What it does |
|---|---|
| `bench handoff <task> --into out/handoff` | Write one task's handoff, to read the brief an agent would get |
| `bench review` | Build the blind review page; `--serve` serves it on 127.0.0.1; `--import` stores exported scores; `--reveal` writes the code-to-run mapping after scores are in |
| `bench grid` | One PNG with a row per run output and frames at fractions of its length |
| `bench leaderboard` | Per task, rows grouped by vendor and sorted by dollars per passing edit |
| `bench regrade` | Rerun the pinned checks on saved run outputs, with no agent, and write new records beside the old ones |
| `bench verify <folder>` | Check a submitted results folder: every record's outputs are inside it and its checks reproduce |
| `bench export --harbor --out out/harbor` | Write the tasks as Harbor task folders |

`regrade` needs every run's footage still in place. On the generated set, where each run's footage folder is removed after the run, `provenance` and `originals_untouched` cannot be rechecked and come back changed.

## Blind review

The review page shows each output under a random 4-character code and never a model name, harness, profile, run id, file name or any agent prose. The mapping from codes to runs is kept in `sealed/codes.json`, which the local server never serves. "Would you post this?" is answered on the video first, with the post copy hidden; the copy question comes after. A rejection asks whether its reason is stated in the brief. Every item asks which CLI made it. One output appears twice under two codes to measure the judge's self-consistency. Scores are exported as JSON, imported into the ledgers, and only then can the codes be revealed. The same records and seed give the same page bytes.

## Statistics rules

- Under 10 runs, a cell prints counts ("3 of 3"), not rates.
- Pass rates carry Wilson intervals; two arms are compared with Fisher's exact test on pass counts, and tokens with a paired, task-nested bootstrap.
- Small samples say so: 3 of 3 against 0 of 3 is p = 0.10 by Fisher's exact test, so the report prints the counts and "no detectable difference".
- Token counts are never ranked across vendors, because their tokenizers differ. Rows are grouped by vendor.
- `pass^k` (every one of k repetitions passes) is reported beside pass@1.
- Clip quality and framing are scored against a quality map of the footage and stay soft until the map's agreement with the footage owner's picks is reported.

## Results

This release publishes no comparison between models or arms: no suite has been run with enough repetitions and a blind review.

### Runs on the sample media

Three runs on Nov 24, 2026, on an Apple M4 with 24 GB, each cutting one short vertical reel on the beat of the sample track (task `lineup_reel`, profile `quality`). One run per setup, so they show what a session looks like and what it cost, not which model is better. Priced at the 2026-11-24 snapshot. The full records are in [assets/agent_runs.json](assets/agent_runs.json).

| Run | Model, client | Started by | Tokens | List $ | Minutes | Result |
|---|---|---|---|---|---|---|
| MCP arm | GPT-6 Astra, Codex CLI 0.163.0 | `cutscene bench run --variant mcp` on the prepared sample set | 1,068,587 (109,153 fresh input, 956,160 cached input, 3,274 output) | $2.21 | 2.7 | 10 cutscene calls, one fix round; 202 frames, 6 of 6 cuts on the beat, 19 of 19 checks on the harness's render |
| MCP, outside the harness | Claude Opus 5.5, Claude Code 2.1.331 | `claude -p` with an MCP config file, the person's own plugins loaded | 1,258,359 (38 fresh input, 101,480 cache write, 1,146,430 cache read, 10,411 output) | $1.25 | 2.3 | 9 cutscene calls, 3 of them refused (see [mcp.md](mcp.md#setup)); 7.2 s, 6 of 6 cuts on the beat, 18 of 18 checks |
| Asked for the MCP arm, ran with a shell | Claude Opus 5.5, Claude Code 2.1.331 | `cutscene bench run --variant mcp` on the prepared sample set | 1,048,043 (46 fresh input, 67,059 cache write, 968,114 cache read, 12,824 output) | $0.99 | 3.1 | The fenced session started with no MCP server connected, so the agent ran the CLI; see [failures.md](failures.md#an-agent-patched-cutscene-to-finish). 230 frames, 19 of 19 checks on the harness's render |

The Codex run's tokens were counted by cutscene's cost layer from the client's per-request records. The two Claude Code runs are counted from the client's own result record: for the third run, cutscene's parser read 303 output tokens from the streamed rows and priced the run at $0.74, against 12,824 and $0.99 in the client's final record, so the parser undercounts that kind of stream.

### Harness shakedown runs

Four earlier runs were made while the harness was built, to prove the Codex adapter end to end. Method: `run_one` with the Codex adapter (codex-cli 0.163.0), model `gpt-6-luna`, task `lineup_reel`, variant `tooled` (the cli arm), profile `quality`, guide on, a 30-minute limit and an 8,000,000-token budget, on a prepared set of 8 Rec.709 clips from a staged studio shoot and one instrumental. Priced at the 2026-11-24 snapshot. Each run changed the harness, so the four are not repetitions of one cell.

| Run | What changed before it | Tokens (cached share) | List $ | Minutes | Checks | What happened |
|---|---|---|---|---|---|---|
| 1 | | 183,878 (90%) | $0.0047 | 1.1 | did not load | Codex's sandbox denied whole parent folders, so the `cutscene` command could not start. The agent wrote `edl.json` without validating it, with the schema URI where `"edl/1"` belongs, and the harness could not load it |
| 2 | read fences fixed | 1,529,305 (94%) | $0.0285 | 6.7 | 18 of 19 | `transcribe` failed inside the sandbox (no Metal device). The one failure, `no_clipping`, is true: the instrumental is clipped at its source |
| 3 | `cutscene.toml` opened to the run folder; the brief names the spec | 983,904 (95%) | $0.0185 | 4.6 | 19 of 19 | Every hard check passed in the harness's own rerun |
| 4 | every file with sound transcribed into the run cache before the agent starts | 983,116 (94%) | $0.0185 | 4.6 | 18 of 19 | `transcribe` answered from the cache inside the sandbox. `no_clipping` failed again, truly: this passage of the instrumental has flat tops at its source |

Machine: an Apple silicon Mac shared with other jobs, at load averages of 65 to 157 when the runs started, so the minutes are upper bounds.

# Contributing to cutscene

Thank you for helping. This page covers setup, the two commands every change must pass, and how to add the three things people most often add: a check, a benchmark task and an agent adapter. [`AGENTS.md`](AGENTS.md) has the layout and the house rules in full, and applies to people and coding agents alike.

## Set up

You need Python 3.10 or newer, [uv](https://docs.astral.sh/uv/) and ffmpeg 6 or newer. cutscene runs on macOS and Linux; Windows is untested.

```sh
git clone https://github.com/BryceOB13/cutscene
cd cutscene
make sync                 # uv sync --all-extras, then a path fix for macOS
uv run cutscene doctor    # what this machine's ffmpeg, Chrome, node and speech engines can do
uv run cutscene demo      # the whole loop on the sample media, no API key
```

`uvx pre-commit install` runs ruff, the schema check and the privacy scan on every commit, with local hooks only.

## Before you open a pull request

```sh
make check    # ruff lint and format, mypy (strict), the schema files, the generated docs, the privacy scan
make test     # the whole pytest suite, offline, no API keys
```

Both must pass. CI runs them on macOS and Ubuntu, and also runs `cutscene demo` on the sample media with a 60-second limit.

If you change a tool, a check, a validator rule, a schema, a profile or a task, also run:

```sh
make schema                                   # regenerate schema/ from the models
uv run python docs/internals/generate.py      # regenerate the generated parts of docs/
```

## Rules that shape a change

- **Finished work only.** A feature that is not built is absent: no field, tool, flag, export target or document line for it, and no placeholder or note that promises it. If something cannot work on a machine, the code raises `Unavailable` with a message that says why and what provides it.
- **Tests use generated media.** Tests are offline pytest files with no API keys and no media files in git. They draw footage with `cutscene.core.synth.build_set` or ffmpeg's `lavfi`, keep each file under 60 seconds, and render at 360x640 or smaller. No test reads `examples/media/`.
- **Paths and processes.** Every caller-supplied path goes through `Config.resolve_read` or `Config.resolve_write`. ffmpeg and ffprobe run through `cutscene.core.ffmpeg` with argument lists, never a shell.
- **Small results.** Every tool returns a compact result with full detail in a file it points to. Per-tool token budgets are held by tests (`tests/test_tool_budget.py`).
- **Privacy.** No client, partner, event, brand or person names, no paths under a home folder or an external volume, no email addresses. `make check` runs `cutscene scan`, which enforces what it can.
- **Plain writing.** Docstrings, comments, docs and messages use plain sentences and specific numbers, with no hype words, no em dashes and no emoji.
- **Contracts.** [`docs/internals/contracts.md`](docs/internals/contracts.md) defines each module's public functions and the calls between modules. A change to a public signature changes that document in the same pull request.

## Add a check

Checks measure rendered files; they never take the agent's word.

1. Write the check function in the matching layer under `src/cutscene/core/checks/`: `delivery.py` (container, loudness, frames), `content.py` (what is in the picture and the sound) or `brief.py` (what the task or pack asked for).
2. Add its name to `CHECK_NAMES` in `src/cutscene/schemas/checks.py`, register the function with the `@register("<name>")` decorator from `src/cutscene/core/checks/base.py`, and list it in a check set under `src/cutscene/core/checks/sets/` (for example `house-1.toml`) if it should run by default. A released check set never changes; a change is a new version file.
3. Add a test under `tests/core/` that fails on a generated file built to break it and passes on a good one.
4. Regenerate `docs/` so `docs/checks.md` lists it.

## Add a benchmark task

A task is a folder under `tasks/<id>/`. Look at `tasks/carousel/` for a complete one.

| File | What it holds |
|---|---|
| `task.toml` | Id, title, family, the footage set, variants, time limit, the spec the edit must meet, and the rubric for blind review |
| `instruction.md` | The brief an agent receives, complete on its own |
| `checks.toml` | The checks that score it |
| `solution/` | A reference answer that passes every hard check |
| `broken/` | An answer that must fail, so the checks are known to catch it |

Every file carries the canary line from [`tasks/CANARY.md`](tasks/CANARY.md). Task ids are generic (`talking_head`, `lineup_reel`); never name a client, an event or a person. `tests/bench/test_tasks.py` loads every task and checks the canary; add a `tests/bench/test_task_run_<id>.py` like the others, which runs the solution and the broken answer through the checks.

## Add an agent adapter

Adapters live in `src/cutscene/bench/adapters/`. `claude_code.py` and `codex.py` drive real agent CLIs; `oracle.py`, `mock.py`, `broken.py` and `auto_editor.py` need no key, so the whole benchmark loop runs offline in tests. A new adapter starts the agent in the task's isolated folder, records the transcript, and reports tokens by type so the cost layer can price them. Add an offline test that runs it against a recorded transcript.

## Commits and pull requests

- One topic per pull request. Say what changed and how you checked it, with the commands you ran.
- Commit messages say what changed in plain words.
- New media files go only in `examples/media/`, listed in its `manifest.json`, and only with the rights holder's license. `cutscene scan` fails on any other file over 5 MB.

By contributing you agree that your contribution is licensed under the MIT license in [`LICENSE`](LICENSE).

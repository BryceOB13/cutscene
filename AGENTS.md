# Working in this repository

This file is for anyone who changes cutscene, person or agent. `CLAUDE.md` points here.

cutscene is a Python package, a CLI and an MCP server that let a coding agent edit real video and photos without generating pixels, plus a benchmark harness that measures the result. The agent writes an edit decision list in `edl/1` (JSON). An ffmpeg renderer turns it into files, the same frames for the same edit, and writes one provenance row per output frame. Checks run on the rendered files. A cost layer records tokens, dollars and minutes per finished edit.

Status: pre-release (0.1.0.dev0). Interfaces can change until the v0.1.0 tag, when `edl/1` freezes.

## Where things are defined

- `docs/internals/contracts.md` is the source of truth for which module owns which file, the public functions each module exports, the tools it registers, how it reports errors, the tests it ships, and every call between modules. Read it before you write code. Where it and any other document differ, it wins.
- `src/cutscene/schemas/` holds the shared Pydantic models. `src/cutscene/core/edl.py` holds `edl/1` and its time model.
- `src/cutscene/tools/table.py` lists every tool; `src/cutscene/tools/registry.py` runs them for the CLI, the MCP server and the benchmark.
- `schema/` holds the JSON Schema files generated from the models. Regenerate them with `make schema`; `make check` fails when they are stale.
- `docs/` holds the user documentation (index in `docs/README.md`). Its field tables, rule and check lists, tool table and profile tables are generated from the code; after you change a tool, a check, a rule, a schema, a profile or a task, run `uv run python docs/internals/generate.py`. A command a page shows must run as written.

## Layout

```
src/cutscene/
  cli.py config.py doctor.py errors.py safefs.py scan.py tokens.py   foundation
  profiles.py  demo.py
  tools/       tool table and registry
  schemas/     shared models (edl/1 companions, results/1, pack/1, post/1, notes/1 and the rest)
  core/        edl, ffmpeg, synth (foundation); probe, sheets, transcribe, asr/, beats, loudness,
               validate, rules/, render/, provenance, text, captions, overlays, looks, audio, checks/
  cost/        prices, usage, ledger, estimate
  packs/       load, brief, importer, derive, example
  connectors/  srt, otio, fcpxml, capcut, remotion (and its template)
  bench/       stats, results, tasks, sets, adapters/, runner, isolation, quality, review, report,
               grid, regrade, revision, harbor
  mcp/         server
  photo/       post/1 carousels
  reference/   reference edits: measure a style, score a match
docs/          user documentation; docs/internals/ holds the contracts and the docs generator
schema/        JSON Schema files (generated)
examples/      edl/, post/, notes/ (format examples on the generated test set), demo/, media/ (the sample set)
packs/example-studio/   the example context pack
prices/        dated price snapshots
tasks/         benchmark tasks
tests/         pytest, one folder per package
```

Test fixtures and demo assets are separate. Automated tests use generated media only (`cutscene.core.synth.build_set`, or ffmpeg lavfi). `examples/media/` is a small committed set of real footage with its own media license; the demo and every README visual are rendered from it, and no test reads it.

## Commands

All commands run through uv, so the locked environment in `.venv` is the one used.

| Command | What it does |
|---|---|
| `make sync` | `uv sync --all-extras`, then the path fix below |
| `make check` | ruff lint and format check, mypy (strict), the schema files, the generated docs and quoted demo figures, the privacy scan |
| `make test` | the whole pytest suite |
| `make test-fast` | the tests not marked `slow` |
| `make fmt` | format and apply safe lint fixes |
| `make schema` | regenerate `schema/` from the models |
| `make demo` | `cutscene demo` on the sample set |
| `uvx pre-commit install` | run ruff, the schema check and the privacy scan on every commit (local hooks, nothing fetched) |
| `uv run cutscene doctor` | what this machine's ffmpeg, Chrome, node and speech engines can do |
| `uv run cutscene schema [name]` | print a JSON Schema |
| `uv run cutscene scan` | the privacy scan on its own |
| `uv run cutscene <tool> --help` | flags for any tool, generated from its input model |
| `uv run python docs/internals/generate.py` | rewrite the generated blocks in `docs/` from the code; `--check` exits 1 when one is stale |
| `uv run python docs/internals/check_demo_quotes.py` | compare the demo figures quoted in `README.md`, `docs/quickstart.md` and `examples/demo/README.md` with the demo edit lists |

`make check` and `make test` must pass before work is done.

### If `import cutscene` fails

On a Mac whose Desktop or Documents folder syncs to iCloud, files in dot-folders get marked hidden, and Python 3.12 skips hidden `.pth` files, which is how the editable install finds `src`. The symptom is "No module named cutscene.core". `make sync` writes a `sitecustomize.py` into the environment that puts `src` on the path, and `make nosync-venv` moves the environment into `venv.nosync` (a folder iCloud leaves alone) with `.venv` linked to it. `pytest` and every `make` target also put `src` on the path themselves.

## House rules

1. Own only the files your task lists in `docs/internals/contracts.md`. Never edit another module's files; report what you need changed.
2. No placeholders in tracked files: no placeholder markers, no notes that promise later work, no stub functions or `NotImplementedError` for behavior your module covers. If something cannot work on a machine, implement the code path and raise `cutscene.errors.Unavailable` (or `Refused`) with a message that says why and what provides it.
3. A feature that is not built is absent, never listed and refused. This covers `edl/1` fields, tools and export targets.
4. Tests are pytest files under `tests/`, offline, with no API keys and no media files in git. Keep each test file under 60 s and renders at 360x640 or smaller.
5. ffmpeg and ffprobe run through `cutscene.core.ffmpeg` with argument lists, never through a shell. No ffmpeg argument comes from a caller except through the look allowlist.
6. Every caller-supplied path goes through `Config.resolve_read` or `Config.resolve_write`; every file reference in an edit list goes through `cutscene.schemas.pack.resolve_asset`.
7. Every tool returns a compact result by default: counts, paths and the few numbers an agent needs, with full detail written to a file the result points to. The rules and per-tool token budgets are in `docs/internals/contracts.md` section 2 and `docs/profiles.md`, and tests hold them.
8. Privacy: tracked files contain no client, partner, event, brand or person names, no paths under a home folder or an external volume, and no email addresses. "Bryce Bailey" as the author is fine. Public task names are generic. `cutscene scan` enforces what it can.
9. Writing in docstrings, comments, docs and messages: plain declarative sentences, specific numbers, no hype words, no em dashes, no emoji.
10. Python 3.10+ syntax, type hints everywhere, Pydantic v2 models for tool inputs and outputs and for anything written to disk, ruff and mypy clean.
11. Heavy optional packages (`mlx_whisper`, `faster_whisper`, `cv2`, `opentimelineio`, `pillow_heif`, `rawpy`, `mcp`) are imported inside the function that needs them. The base package imports with pydantic, jsonschema, pillow and numpy only.
12. Keep caches and renders small and delete scratch files; FFV1 intermediates run near 1 GB a minute at 1080x1920.
13. Do not run `gh`. Run `git` only when your task says so.
14. Do not open issues, pull requests or discussions on the yt-dlp repository, and do not interact with it in any other way; its CONTRIBUTING file asks projects that build on it not to. cutscene runs only the person's own yt-dlp, never one it installs.

## Extras

The MCP server is in the core install. `uv sync --inexact --extra NAME` adds one extra to a clone and keeps the others: `otio` for OpenTimelineIO export, `asr` or `asr-mlx` for speech recognition, `reference` for reference-edit analysis (OpenCV 5), `photo` for HEIC and raw photos, `dev` for the test and lint tools. `make sync` installs all of them. cutscene is not on PyPI, so a fix line never says `pip install cutscene`; `cutscene.errors.install_hint` writes the command that works for the install. cutscene ships no downloader extra: a reference given as a URL is fetched, when the person asks for it at a terminal, with their own yt-dlp.

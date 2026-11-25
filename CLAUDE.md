# CLAUDE.md

cutscene lets a coding agent edit real video and photos without generating pixels: the agent writes an edit decision list (`edl/1`, JSON), an ffmpeg renderer turns it into files with one provenance row per output frame, and checks measure the result. It is a Python package, a CLI and an MCP server.

- `make sync` installs the locked environment with every extra; `make check` runs ruff, mypy (strict), the schema check and the privacy scan; `make test` runs the suite. Both must pass before you finish.
- `AGENTS.md` says how to work in this repository: layout, commands and house rules. It applies in full to Claude Code sessions.
- `docs/internals/contracts.md` defines module ownership, every public function and every call between modules.
- `docs/edl.md` is the edl/1 reference; `schema/` holds the JSON Schema files; `examples/` holds complete edit lists and the sample media.
- After a change to a tool, check, rule, schema, profile or task, run `uv run python docs/internals/generate.py` so the generated parts of `docs/` stay current.

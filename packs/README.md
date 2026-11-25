# Context packs

A context pack is a folder that holds a house style: brand colors, a logo, caption styles, a grade, sound effects, end-card templates, house rules and style targets measured from past edits. An edit list names a pack with `"pack": "<name>"` and its files as `pack:<path>`. cutscene renders the pack into a brief for the agent (`uv run cutscene context <name>`, or the `load_context` tool) and into validator rules and checks for the edit.

This folder ships one pack, [`example-studio/`](example-studio/), the house style of a fictional studio. Its README lists every file, the edit-list field that uses it and the rule or check that reads it, and shows how to copy it to start your own.

Your own packs go in `local/packs/<name>/`, which git ignores. cutscene looks there first and then here. `uv run cutscene scan` fails if a pack other than `example-studio` is committed under `packs/`, so a private pack cannot be committed by accident.

| Command | What it does |
|---|---|
| `uv run cutscene context example-studio` | Print the brief an agent gets, cut to the profile's token budget |
| `uv run cutscene pack check example-studio` | Check that every file in `assets.json` exists, matches its sha256 and has a license |
| `uv run cutscene pack import` | Measure a past timeline, SRT or render and merge its style targets into a pack's `style.json` |

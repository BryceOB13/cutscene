# cutscene docs

Every page opens with the question it answers. Commands on these pages run from a clone as written; outputs were pasted from real runs, with the machine and date beside them.

| Page | What it answers |
|---|---|
| [quickstart.md](quickstart.md) | Install from a clone, run the demo, and make a first edit on your own footage with the CLI |
| [mcp.md](mcp.md) | Set up `cutscene mcp` in Claude Code, Codex, Claude Desktop, Cursor or another MCP client; its flags, tools, resources, prompt and scope |
| [edl.md](edl.md) | The edl/1 format: time model, anchors, every field, the rendering features and every validator rule |
| [checks.md](checks.md) | What the checks measure, the check sets and thresholds, and what the checks cannot see |
| [export.md](export.md) | SRT, VTT, OpenTimelineIO, Final Cut Pro 7 XML, Remotion and the CapCut handoff: what each keeps and drops |
| [packs.md](packs.md) | Context packs: a house style as a folder, the brief, style targets, building one from finished edits |
| [reference-edits.md](reference-edits.md) | Measure a saved video's editing style into targets and score a render against them |
| [photo.md](photo.md) | Photo carousels in post/1 |
| [profiles.md](profiles.md) | The lean, quality and max profiles, result budgets and measured result sizes |
| [cost.md](cost.md) | How tokens, dollars and minutes are counted, `cutscene estimate`, and a baseline edit measured in full |
| [benchmark.md](benchmark.md) | The tasks, arms, adapters, isolation, blind review and statistics; how to run it; every run recorded so far |
| [measurements.md](measurements.md) | What cutscene's tools measured on real footage, each number with its method |
| [failures.md](failures.md) | Failures seen on real footage, how each was caught and what changed |
| [decisions.md](decisions.md) | The design decisions, what each turned down, and the measurement behind it |
| [faq.md](faq.md) | Short answers to the questions people ask first |
| [architecture.md](architecture.md) | How the pieces fit: the loop, the modules, the envelope, the render stages and what a render writes |
| [assets/README.md](assets/README.md) | How every picture in the README was made, command by command, and the recorded agent runs |
| [internals/contracts.md](internals/contracts.md) | For contributors: every module's public functions, the calls between modules, error codes, check names and tests |

## Generated parts

Blocks between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->` are written from the code by `docs/internals/generate.py`: the edl/1, pack/1 and post/1 field tables, the validator rules, the rendering features, the checks and check sets, the tool table with token counts, the profile settings, the result budgets and the task list. After a change to any of those sources:

```
uv run --extra dev python docs/internals/generate.py          # rewrite the blocks
uv run --extra dev python docs/internals/generate.py --check  # exit 1 when a block is stale
```

Everything outside the markers is written by hand.

The README, [quickstart.md](quickstart.md) and `examples/demo/README.md` quote figures from `cutscene demo`. `docs/internals/check_demo_quotes.py` compares the frame counts, lengths and cut counts they quote with the demo's edit lists, and in CI with what the demo printed. `make check` runs both checks.

# Contracts

This file says which module owns which file, what every module must export, and the exact call wherever two modules meet. Builders work in parallel and do not talk to each other, so this file is the interface. Where it and any other document differ on ownership or on a cross-module call, this file wins.

The foundation in section 4 is built and tested. Sections 6 and 7 (Wave 1 and 1b) are built, reviewed and integrated as of Nov 24, 2026; the integrator folded each module's notes into its section, section 9 and section 10. Section 8 (Wave 2) was revised on Nov 24 at about 9 AM, built against all of it, and integrated on the evening of Nov 24 with every change its section 8.0 lists.

Inputs, in order of precedence: Bryce's decisions in `Cutscene/docs/DECIDED.md`, this file, then `Cutscene/docs/DESIGN.md` (revised Nov 24, 2026, 12:26 AM) and the documents it names. Those planning documents live outside the repository and are never copied into it.

Contents:

1. Ground rules
2. The token rule: compact results from every tool
3. Layout: source tree, data folders, test fixtures and demo assets
4. The foundation (built: call it, do not edit it)
5. Files written at run time
6. Wave 1: M1 to M10
7. Wave 1b: C1, C2, C3, S1
8. Wave 2: 8.0 (changes before it starts), T1, X1, B1, B2, P1, R1, D1
9. Seams: every cross-module call in one table
10. Names: rule ids, check names, error codes, cache namespaces
11. Tests

## 1. Ground rules

1. Own only the files your module lists. To change a shared model or helper, report what you need; do not edit the file. The foundation owns `src/cutscene/{__init__,__main__,cli,config,doctor,errors,scan,tokens}.py`, `src/cutscene/tools/`, `src/cutscene/schemas/`, `src/cutscene/core/edl.py`, `schema/`, `examples/edl/`, `examples/post/`, `examples/notes/`, `tests/conftest.py` and the top-level test files section 11 names as the foundation's. `src/cutscene/profiles.py`, `tests/test_profiles.py` and `tests/test_token_conformance.py` belong to T1 (section 8). `src/cutscene/core/ffmpeg.py` and `src/cutscene/core/synth.py` belong to the second foundation agent.
2. Every package folder exists today with a docstring-only `__init__.py`, so imports resolve. Replace the `__init__.py` of a package you own; add files inside it freely.
3. No placeholders in tracked files: no TODO, FIXME, "coming soon", stub functions or `NotImplementedError` for behavior your module covers. If something cannot work on a machine, implement the code path and raise `cutscene.errors.Unavailable` with a message that names what provides the missing thing.
4. A feature that is not built is absent. It is never listed and refused. This holds for edl/1 fields (section 4.9, freeze rule), for tools (the MCP server lists only tools that loaded) and for export targets.
5. ffmpeg and ffprobe run through `cutscene.core.ffmpeg` with argument lists. Nothing builds a shell command, and no ffmpeg argument comes from a caller, an edit list or a pack except through the look allowlist (M6).
6. Every path a caller supplies goes through `Config.resolve_read` or `Config.resolve_write` (file references in an edit list or a post go through `cutscene.schemas.pack.resolve_asset`). Every path in a result is printed with `Config.display_path`.
7. Tool input and output models live in `cutscene.schemas.tools`. Import them; do not redefine them. A tool function takes `(args, ctx)` and is registered with `@tool(name="...")`; the table in `cutscene.tools.table` supplies its summary, flags and models.
8. Errors are the typed errors of `cutscene.errors` (section 4.1). A tool never returns a result that describes a failure; it raises.
9. Python 3.10 syntax, type hints everywhere, Pydantic v2 models for anything that crosses a module boundary or is written to disk, `ruff` and `mypy` clean (`make check`).
10. Writing in docstrings, comments, docs and messages: plain declarative sentences, specific numbers, no hype words, no em dashes, no emoji. An error message says what is wrong and its `fix` says what to change, with a value that would pass, in the caller's own units.
11. Privacy: tracked files hold no client, partner, event, brand or person names (the author's name is fine), no paths under a home folder or an external volume, and no email addresses. `make check` runs `cutscene scan`, which enforces the last two and, when `local/scan_terms.txt` exists, the first.
12. Do not run `gh`. Run `git` only if your task says so.
13. Heavy optional packages are imported inside the function that needs them, never at module import: `mlx_whisper`, `faster_whisper`, `cv2`, `opentimelineio`, `yt_dlp`, `pillow_heif`, `mcp`. The base package must import with only pydantic, jsonschema, pillow and numpy installed. `cv2` and `faster_whisper` (through PyAV) each bundle their own ffmpeg libraries; importing both in one process prints an Objective-C duplicate-class warning on macOS, so a process imports at most one of them.

## 2. The token rule: compact results from every tool

Most people pay for an agent through a plan, not per token, so tokens per finished edit is a headline number beside list-price dollars. A tool result stays in the model's context for the rest of the session and is read again on every later turn. One measured edit read about 288,000 tokens of context on each of its 120 turns, and cache reads were 55% of its cost. So the cheapest edit is the one with the fewest turns and the smallest context per turn, and every tool is built for both.

These rules bind every tool, in every module. The registry enforces the ones it can; tests enforce the rest.

Results:

1. A result holds what the agent needs for its next decision: counts, paths and a few numbers. Anything longer goes to a file and the result carries its path in `detail` (or `report`, `plan`, `packed`, `beats`, `style` where the model names it so).
2. A list in a result is capped. `validate_edl` returns at most `ISSUE_LIMIT` (50) issues; every other list returns at most `LINE_LIMIT` (20) entries. A capped result says how many entries were left out and where the full list is. One exception: `contact_sheet`'s `times` and `file_of` hold one entry per tile, up to the sheet's 64, because each entry names a tile of the image in the same result (a 64-tile sheet of one file measured 374 tokens; the default 12-tile call stays within its 250-token budget). Its `files` is capped: over `LINE_LIMIT` files it names the first 19, each cut to 20 estimated tokens, and its last entry reads `<N> more files, all listed in <path>`, a `sheets` cache file with every file and the file of every tile; `file_of` points the tiles of the files left out at that entry. A value a result quotes back from the caller (a key, an id, a union tag, a path cell) is cut in the middle by estimated tokens (`cutscene.tokens.fit_tokens`), never by characters, so text in a script that runs one token per character is held as short as Latin text: an issue's key at 12 tokens, a quoted value at 16, Pydantic's own message at 30, an issue in a `validate_edl` result or an error envelope past 75 estimated tokens cut, message first and fix last, until it fits (`cutscene.schemas.issues.fit_issue`, which keeps it at or under the 90 counted tokens each issue may add; its full text goes to the detail file), a `probe` path cell at 24.
3. A per-file table is `columns` plus `rows` (arrays), so key names are sent once. `probe` returns this form.
4. No result repeats its input. No result carries a sha256: hashes are in the receipt and in detail files.
5. An optional output field defaults to `None`, `False`, `0` or empty, and all of those mean "nothing to report". The registry leaves such fields out of the JSON (`exclude_none`, `exclude_defaults`). A field whose value always matters is required. `tests/test_registry.py::test_output_models_follow_the_compact_rules` checks every output model.
6. Text meant to be read (packed transcripts, a pack's brief) is bounded by `budget_tokens`, measured with `cutscene.tokens.estimate_tokens`, and cut at a line break with `cutscene.tokens.truncate_to_tokens`. The result says `truncated` and names the file that holds all of it. `estimate_tokens` counts a character outside ASCII as one token when its block runs near one o200k token per character even on random text (Latin-1 and Latin Extended-A, Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic scripts, Thai, kana, the main CJK block, Hangul syllables) and as its UTF-8 length otherwise, the most byte-level BPE can spend on it: an emoji or an Egyptian hieroglyph counts 4, a Yi syllable 3. A space character outside ASCII counts the same way. Random text drawn from the main CJK block or from Hangul syllables still measures up to 2.4 o200k tokens a character; ordinary CJK and Korean text runs near 1.
7. No tool returns ffmpeg or ffprobe output. An ffmpeg failure carries at most 8 lines of stderr (`MAX_STDERR_LINES`); the registry trims it.
8. Warnings are for things the agent should act on. The registry keeps at most 8 (`MAX_WARNINGS`), each at most 300 characters, and counts the rest.
9. Paths in results are relative to the project folder where possible, and cache file names are 16 hex characters (`Config.cache_path`), about half the tokens of a 32-character name. A path outside the project folder prints absolute (`Config.display_path`), which can cost 40 to 50 tokens a path; the result budgets below are measured with the output root inside the project folder, as the default `./out` is. `export` prints `files` relative to its `out_dir` and folds a subfolder of four or more files into one line.
10. Results are deterministic: sorted, no timestamps, no random ids. A repeated call returns the same text, and a cached answer sets `cached`.

Calls:

11. Batch inputs. `probe`, `transcribe` and `contact_sheet` take many paths (files, folders, globs) in one call, because each extra call is one more turn and one more read of the whole context.
12. Everything at once. `validate_edl` returns every problem in one call, each with a `fix` that holds values that would pass, so the agent does not need the schema or a second call. A payload that does not match a tool's input returns every problem in one envelope.
13. Cheap looks. `contact_sheet` puts up to 64 frames in one image and can cover several files with one sheet. Over MCP the image comes back in the same result (`ToolResult.images`), so looking costs no extra turn. `render` drafts by default, and `render` with `plan: true` reports beat alignment without rendering. `validate_edl` returns the edit's length, so nobody renders to learn it.
14. Caches. A repeated call on the same file with the same parameters answers from the cache in under a second.

The tool list:

15. At most 12 tools (`MAX_TOOLS`). `tools/list` as compact JSON, output schemas and annotations included, is at most 3,000 `o200k_base` tokens with all tools (`ALL_TOOLS_BUDGET`) and at most 2,600 with the core nine (`CORE_TOOLS_BUDGET`). The core budget was 2,500 until section 8.0 landed: the compound render's inputs and output keys (item 5) and the `alwaysLoad` key (item 6) brought the core list to 2,560 tokens, measured at integration on Nov 24, 2026, with 2,950 for all twelve. No single entry passes 450 tokens (`render` is the largest at 435). The MCP server's default `text` result mode lists no output schemas, so a client receives about 1,550 tokens for the core list. `tests/test_tool_budget.py` holds all three.
16. The MCP server lists the core nine by default (`DEFAULT_MCP_LIST = "core"`): a client that sends schemas on every turn pays for the list on every turn, and the other three tools are called once per job at most. `cutscene mcp --tools all` lists all twelve. Every tool is in the CLI either way.
17. A tool description is at most 30 tokens and an input field description at most 30 tokens. An input schema never embeds the edl/1 schema; `edl` is typed as a string or an object and described by the resource `cutscene://schema/edl/1`.
18. An output schema names the envelope's `status` and the top-level keys of `result` with their JSON types, and nothing deeper (`registry.output_schema`).

Result budgets. Each module ships a test that calls its tool on the generated test set and measures `cutscene.tokens.json_tokens(envelope.to_compact_dict())`:

| Tool | Default result on the generated set, at most |
|---|---|
| `probe` (all 11 media files, one call) | 450 tokens |
| `transcribe` | `budget_tokens` + 250 |
| `contact_sheet` | 250 tokens, the image apart |
| `beat_grid` | 350 tokens |
| `load_context` | `budget_tokens` + 200 |
| `validate_edl`, valid edit | 60 tokens; each issue adds at most 90 |
| `estimate_cost` | 250 tokens |
| `render` | 300 tokens |
| `run_checks`, all passing | 120 tokens; each problem adds at most 80 |
| `export` | 350 tokens |
| `reference_analyze`, `style_match` | 400 tokens each |

T1 (section 8) holds this table as `cutscene.profiles.RESULT_BUDGETS`, with the bounds on any input, the 500-token budget for an envelope that is not `ok`, the ceiling of 14,000 tokens and 48,000 characters for any result, and the budgets of the `photo` commands; `tests/test_token_conformance.py` measures every registered tool against it.

The last guard. Each tool holds its own budget; the registry also cuts any `ok` result whose compact JSON passes 48,000 characters, whose token estimate times 1.15 passes 14,000, or whose exact `o200k_base` count passes 14,000 where tiktoken is installed (`RESULT_CEILING_CHARS`, `RESULT_CEILING_TOKENS`). It writes the whole result to `<cache>/results/<key>.json`, halves the result's longest lists (then cuts its longest strings in the middle) until it fits, and adds a warning that names the file.

What the run records. When `ToolContext.call_log` is set (the benchmark sets `CUTSCENE_CALL_LOG` for its tooled and mcp variants), the registry appends one JSON line per call with the tool, status, elapsed time and the result's size in tokens. `results/1` stores the sums in `handed`, so a report can say how many tokens cutscene's own tools put into the agent's context.

## 3. Layout

```
cutscene/
  src/cutscene/
    __init__.py  __main__.py  cli.py  config.py  doctor.py  errors.py  scan.py  tokens.py   foundation
    profiles.py                                                                             T1
    tools/        registry.py  table.py                                                     foundation
    schemas/      shared Pydantic models (section 4.10)                                     foundation
    core/
      edl.py                                                                                foundation
      ffmpeg.py  synth.py                                                                   foundation (second agent)
      probe.py  sheets.py                                                                   M1
      transcribe.py  asr/                                                                   M2
      beats.py  loudness.py                                                                 M3
      validate.py  rules/                                                                   M4
      render/  provenance.py                                                                M5
      text.py  captions.py  overlays.py  looks.py                                           M6
      audio.py                                                                              M7
      checks/                                                                               M8
    cost/         prices.py  usage.py  ledger.py  estimate.py                               M9
    packs/        load.py  brief.py  importer.py  derive.py                                 M10
    connectors/   __init__.py  srt.py  otio.py  fcpxml.py                                   C1
                  remotion.py  remotion_template/                                           C2
                  capcut.py                                                                 C3
    bench/        stats.py  results.py                                                      S1
                  __init__.py  tasks.py  sets.py  quality.py  revision.py  runner.py  isolation.py  harbor.py
                  adapters/                                                                 B1
                  review.py  report.py  grid.py  regrade.py  templates/                     B2
    mcp/          server.py                                                                 X1
    photo/                                                                                  P1
    reference/                                                                              R1
    demo.py                                                                                 D1
  schema/         JSON Schema files, generated by `make schema`                             foundation
  examples/
    edl/  post/  notes/   format examples that validate against the schemas                 foundation
    demo/         the demo's edit lists and post for the sample set                         D1
    media/        the committed sample set: real footage, its license, manifest.json        a later job
  packs/example-studio/                                                                     M10
  prices/2026-11-23.json                                                                    M9
  tasks/          talking_head, lineup_reel, ramp_reel, grade_match, carousel, revision,
                  CANARY.md (public ids are generic; DECIDED.md, Nov 24)                    B1
  tests/          conftest.py and the foundation's tests at the top level                   foundation
    core/  cost/  packs/  connectors/  bench/  mcp/  photo/  reference/                     the owning modules
    fixtures/invalid/                                                                       M4
  docs/           written in the documentation pass
```

Files outside the build plan, and who writes them:

| File | Owner | When |
|---|---|---|
| `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `Makefile`, `pyproject.toml`, `uv.lock`, `.gitignore` | foundation | now; a module that needs a dependency, a CI job or a make target reports it, and the foundation owner adds it |
| `README.md` (the product page), `docs/` (`design.md` for shipped behavior only, `methodology.md`, `interop.md`), `CHANGELOG.md`, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `llms.txt`, `skills/cutscene/SKILL.md`, `examples/config.example.json` | the documentation pass | after Wave 2, from measured results only |
| `examples/media/` (the sample set, its media license and `manifest.json`) | the sample-set job | before the demo and the README visuals |
| `server.json` (MCP Registry) | X1 | after the first PyPI release, which is Bryce's step |

The planning documents this file cites by name (DESIGN.md, DECIDED.md, REFERENCE_EDITS.md) stay outside the repository. Before the repository goes public, the documentation pass replaces each citation in tracked files with the public `docs/design.md` section that covers the same behavior, or drops it.

Test fixtures and demo assets are separate, and stay separate:

- Automated tests read generated media only: `cutscene.core.synth.build_set` (the `synth_set` fixture in `tests/conftest.py`) or ffmpeg lavfi sources. No test reads `examples/media/`. No media file is committed for tests.
- `examples/edl/`, `examples/post/` and `examples/notes/` are format examples. They name files of the generated set by source id (`wide`, `talk`, `slowmo`, `rotated`, `silent`, `square`, the three photos, `audio/music.wav`, `audio/speech.wav`), and the tests render them on that set. Nothing rendered from the generated set appears in the README, the docs or the demo.
- `examples/media/` is the committed sample set: real footage with a media license that names the rights holder and a `manifest.json` in `sample/1` (`cutscene.schemas.media.SampleManifest`). `cutscene demo` and every README visual are rendered from it. A later job adds it; until then `cutscene demo` answers `unavailable` and says the sample set is missing. `examples/demo/` holds the edit lists and the post the demo renders on it.
- The top-level data folders ship inside the wheel under `cutscene/_data/`. Read them with `cutscene.config.data_dir("schema" | "prices" | "packs" | "tasks" | "examples")`, never with a path relative to a source file.

The environment. `make sync` runs `uv sync --all-extras` and then writes a `sitecustomize.py` into the environment that puts `src` on the path. The second step matters on a Mac whose Desktop or Documents folder syncs to iCloud: the system marks files inside a dot-folder hidden within minutes, Python 3.12 skips hidden `.pth` files, and the editable install's `.pth` file is how `import cutscene` normally finds the source tree. The symptom is "No module named cutscene.core". On this machine the environment lives in `venv.nosync` with `.venv` linked to it, and the `sitecustomize.py` is in place, so `uv run python`, `uv run cutscene` and `uv run pytest` all work. `make` targets and `pytest` also put `src` on the path themselves. If the environment is ever rebuilt, run `make sync` again. A test that starts a subprocess passes the `subprocess_env` fixture as its environment.

## 4. The foundation

Built and tested. Call these; do not edit them.

### 4.1 Errors: `cutscene.errors`

```python
Status = Literal["ok", "error", "refused", "unavailable", "contradiction"]

class CutsceneError(Exception):          # .status, .code, .message, .fix, .details
    def __init__(self, message: str, *, code: str | None = None, fix: str | None = None,
                 details: dict[str, Any] | None = None) -> None
class ToolError(CutsceneError)           # status "error", code "failed"
class InvalidInput(ToolError)            # code "invalid_input"
class NotFound(ToolError)                # code "not_found"
class Cancelled(ToolError)               # code "cancelled"
class Refused(CutsceneError)             # status "refused"
class PathRefused(Refused)               # code "path_outside_roots", "no_roots" or "no_output_root"
class Unavailable(CutsceneError):        # status "unavailable"
    def __init__(self, message: str, *, feature: str | None = None, code: str | None = None,
                 fix: str | None = None, details: dict[str, Any] | None = None) -> None
class Contradiction(CutsceneError):      # status "contradiction", code "readback_mismatch"
    def __init__(self, message: str, *, result: Any = None, verified: dict[str, Any] | None = None,
                 code: str | None = None, fix: str | None = None,
                 details: dict[str, Any] | None = None) -> None
```

When to raise which:

| Raise | When |
|---|---|
| `InvalidInput` | a value is wrong and the caller can fix it: put the pointer and a passing value in `fix`; for many problems put `details["issues"]` (a list of `Issue.to_json_dict()`) |
| `NotFound` | a file, source id, pack, task or tool does not exist |
| `ToolError` | the work failed for another reason; give it a `code` |
| `Refused` | the request is outside policy: a path outside the roots, an overwrite without `overwrite`, a filter off the allowlist, a file that must not be changed |
| `Unavailable` | this machine or install lacks something: an optional extra, model weights, an HDR route, Chrome, node. Set `feature`, and make `fix` the command that provides it. Never use it for "not built yet" |
| `Contradiction` | the write finished and the readback disagrees. Pass the output model as `result` and the measurements as `verified`, so the caller sees the file that exists and why it is not what was asked |
| `Cancelled` | `ctx.check_cancelled()` raises it |

`cutscene.core.ffmpeg.FFmpegNotFound` (unavailable), `FFmpegError` and `FFmpegTimeout` (error) and `ffmpeg.Unavailable` (unavailable) are `CutsceneError` subclasses. Let them propagate; the registry maps them. Any other exception becomes `error` with code `internal` and is logged with its traceback.

### 4.2 Configuration and paths: `cutscene.config`

```python
class Config(BaseModel):                 # frozen; every path absolute
    source: Path | None
    base_dir: Path                       # relative paths in tool inputs and edit lists resolve against this
    footage_roots: tuple[Path, ...]      # read-only; may be empty
    output_root: Path | None             # the one writable folder; may be None
    cache_dir: Path
    pack_dirs: tuple[Path, ...]
    ffmpeg: str | None; ffprobe: str | None; chrome: str | None
    asr_engine: str | None; asr_model: str | None

    def read_roots(self) -> tuple[Path, ...]          # footage roots, pack folders, output root, cache
    def write_roots(self) -> tuple[Path, ...]         # output root (when set) and cache
    def pack_search_dirs(self) -> tuple[Path, ...]    # pack_dirs, then the packs that ship with cutscene
    def with_roots(self, footage_roots: Sequence[PathLike], output_root: PathLike | None) -> Config
    def can_read(self, path: PathLike) -> bool
    def can_write(self, path: PathLike) -> bool
    def resolve_read(self, path: PathLike, *, must_exist: bool = True,
                     kind: Literal["any", "file", "dir"] = "any") -> Path   # PathRefused, NotFound
    def resolve_write(self, path: PathLike) -> Path                         # PathRefused; creates nothing
    def recheck(self, real: Path, *, write: bool = False) -> Path           # PathRefused when real now leads elsewhere
    def display_path(self, path: PathLike) -> str     # relative to base_dir when inside it
    # files, every one reached through cutscene.safefs (walked without following a link)
    def read_bytes / read_text / open_read(path, *, builtin_packs=False)
    def write_bytes / write_text / open_write(path, ..., *, overwrite=True, log: WriteLog | None = None)
    def open_arg(self, path, *, builtin_packs=False) -> safefs.FileArg      # a file for ffmpeg to read as /dev/fd/N
    def staged_arg(self, path, *, overwrite=True, log=None, finish=None) -> ContextManager[safefs.FileArg]
                                                      # a fresh file ffmpeg writes as /dev/fd/N; lands at path on exit
    def make_dirs / make_link / work_dir / remove / remove_tree / open_append
    def manifest_key(self) -> bytes                   # 32 random bytes in <cache>/manifest/key, made on first use
    def write_manifest(self, folder, log: WriteLog) -> Path                 # signed; see section 5
    def read_manifest(self, folder) -> list[dict] | None                    # None unless it verifies for this folder
    def clear_written(self, folder, *, select: Callable[[str], bool] | None = None) -> ClearResult
    def cache_path(self, namespace: str, key: str, suffix: str = "") -> Path   # <cache>/<namespace>/<key><suffix>
    def describe(self) -> dict[str, Any]

def load_config(path: PathLike | None = None, *, cwd: PathLike | None = None,
                env: Mapping[str, str] | None = None) -> Config
def default_config(base_dir: PathLike | None = None, *, env: Mapping[str, str] | None = None) -> Config
def explicit_config(footage_roots: Sequence[PathLike] = (), output_root: PathLike | None = None, *,
                    base_dir: PathLike | None = None, cache_dir: PathLike | None = None,
                    pack_dirs: Sequence[PathLike] = (), env: Mapping[str, str] | None = None) -> Config
def cache_key(*parts: object) -> str     # 16 hex characters
def data_dir(name: str) -> Path          # "schema", "prices", "packs", "tasks", "examples"
def user_cache_dir(env: Mapping[str, str] | None = None) -> Path
```

Lookup order for `load_config`: the explicit path, then `CUTSCENE_CONFIG`, then `./cutscene.toml`, then defaults (the working directory is the one footage root, `./out` the output root, `./out/.cache` the cache). `CUTSCENE_CACHE_DIR` overrides the cache.

Path policy. `resolve_read` and `resolve_write` expand `~`, resolve symlinks and `..`, and then test the real path against the roots. A link inside a root that points outside it is refused. A regular file with more than one hard link is refused for reading (code `link_in_the_way`), by `resolve_read` and again by the open itself, because its other name may lie outside every root and anyone who can read a file can make a hard link to it inside one; the packs that ship with cutscene are exempt, because package installers hard-link installed files. A path handed to another program is handed as an open descriptor (`open_arg`, `staged_arg`), never by name, so nothing can change between the check and the program's open. cutscene's own data folders are not read roots, so a caller-supplied path never reaches `tasks/<id>/solution/`. With no footage root configured every read is refused with code `no_roots` and a fix that names `--root`; with no output root every write is refused with code `no_output_root` and a fix that names `--out`. The MCP server and the benchmark build their configuration with `explicit_config`, never with the defaults.

A cache entry is keyed by everything its content depends on: `cache_key(fingerprint, parameters..., MODULE_CACHE_VERSION)`. The fingerprint of a file is its sha256 when known, else `(real path, size, mtime_ns)`. Because a key is 64 bits, an entry also stores the values it was keyed on and a reader compares them before trusting it.

### 4.3 The registry: `cutscene.tools.registry`

```python
def tool(*, name: str, summary: str | None = None, input: type[BaseModel] | None = None,
         output: type[BaseModel] | None = None, writes: bool | None = None,
         cli_name: str | None = None, positional: Sequence[str] | None = None,
         idempotent: bool = True, open_world: bool = False) -> Callable[[F], F]
def command(name: str, *, summary: str) -> Callable[[CommandFn], CommandFn]   # CommandFn = (argv: list[str], ctx: ToolContext) -> int
def call_tool(name: str, payload: Mapping[str, Any] | BaseModel | None = None,
              context: ToolContext | None = None) -> Envelope                 # never raises for a failing tool
def images_of(envelope: Envelope) -> list[str]        # the images a tool attached; read once, right after call_tool
def get_tool(name: str) -> ToolSpec                   # NotFound, or Unavailable for a table tool that did not load
def list_tools(*, load: bool = True) -> list[ToolSpec]   # only the tools that loaded
def load_tools(names: Iterable[str] | None = None) -> dict[str, str]   # {tool: why it did not load}
def mcp_tools(rows: Iterable[ToolSlot | ToolSpec] | None = None, *, core_only: bool = False) -> list[dict[str, Any]]
def input_schema(model: type[BaseModel], *, compact: bool = True) -> dict[str, Any]
def output_schema(model: type[BaseModel]) -> dict[str, Any]
def tool_annotations(row: ToolSlot | ToolSpec) -> dict[str, bool]
def envelope_for_exception(exc: BaseException, *, elapsed_ms: int = 0) -> Envelope

@dataclass(frozen=True)
class ToolContext:
    config: Config
    cache_dir: Path
    logger: logging.Logger
    progress: Callable[[float, float | None, str], None]
    cancelled: Callable[[], bool]
    call_log: Path | None
    surface: str                                      # "cli", "mcp", "bench", "python", "test"
    @classmethod
    def create(cls, config: Config | None = None, *, cache_dir: Path | None = None,
               logger: logging.Logger | None = None, progress=None, cancelled=None,
               call_log: Path | str | None = None, surface: str = "python") -> ToolContext
    def report(self, done: float, total: float | None = None, message: str = "") -> None
    def check_cancelled(self) -> None                 # raises Cancelled

@dataclass
class ToolResult(Generic[OutT]):
    result: OutT
    verified: dict[str, Any] | None = None
    warnings: list[str] = []
    receipt: str | None = None
    images: list[str] = []                            # image files the agent should see

class Envelope(Model):
    status: Status
    result: dict[str, Any] | None
    error: ErrorInfo | None                           # {code, message, fix, details}; present when status is not ok
    verified: dict[str, Any] | None
    warnings: list[str]
    receipt: str | None
    elapsed_ms: int
    def to_json_dict(self, *, exclude_none: bool = False) -> dict[str, Any]   # all six keys
    def to_compact_dict(self) -> dict[str, Any]       # empty keys left out; what an MCP client receives
    def one_line(self, tool: str = "") -> str         # at most 240 characters
    def result_as(self, model: type[M]) -> M
    def exit_code(self) -> int                        # ok 0 (1 when result.ok is false), error 1, refused 3, unavailable 4, contradiction 5
```

How a tool is written:

```python
from cutscene.schemas.tools import ProbeInput, ProbeOutput
from cutscene.tools.registry import ToolContext, ToolResult, tool

@tool(name="probe")
def probe_tool(args: ProbeInput, ctx: ToolContext) -> ProbeOutput:
    report = probe_paths(args.paths, ctx.config, hash=args.hash, loudness=args.loudness)
    ...
    return ProbeOutput(count=..., columns=[...], rows=[...], detail=ctx.config.display_path(detail_file))
```

- The registration must happen when the module named in the table's `module` column is imported. For `render`, `run_checks`, `export`, `reference_analyze` and `style_match` that module is a package, so its `__init__.py` defines or imports the tool function.
- Return the output model, or `ToolResult(result=..., verified=..., warnings=[...], receipt=..., images=[...])`.
- A tool that can run past 5 seconds calls `ctx.report(done, total, message)` as it goes and `ctx.check_cancelled()` between units of work (per file, per segment). The MCP server turns these into progress notifications and request cancellation.
- A tool that writes into the output root reads its output back (probe and full decode for media, parse for text) before it returns, and puts what it measured in `verified`. A mismatch raises `Contradiction`.
- A tool never prints. `ctx.logger` goes to stderr.
- A CLI command that is not a tool is registered with `@command("bench run", summary="...")` in a module listed for its group in `cutscene.tools.table.COMMAND_MODULES`.

### 4.4 The tool table and the tool models

`cutscene.tools.table.TOOL_TABLE` is the single statement of the tool surface:

| Tool | CLI | Owner | Module that registers it | Writes | Core | Input, output models (`cutscene.schemas.tools`) |
|---|---|---|---|---|---|---|
| `probe` | `probe` | M1 | `cutscene.core.probe` | cache | yes | `ProbeInput`, `ProbeOutput` |
| `transcribe` | `transcribe` | M2 | `cutscene.core.transcribe` | cache | yes | `TranscribeInput`, `TranscribeOutput` |
| `contact_sheet` | `sheet` | M1 | `cutscene.core.sheets` | cache | yes | `ContactSheetInput`, `ContactSheetOutput` |
| `beat_grid` | `beats` | M3 | `cutscene.core.beats` | cache | yes | `BeatGridInput`, `BeatGridOutput` |
| `load_context` | `context` | M10 | `cutscene.packs.load` | cache | yes | `LoadContextInput`, `LoadContextOutput` |
| `validate_edl` | `validate` | M4 | `cutscene.core.validate` | cache | yes | `ValidateEdlInput`, `ValidateEdlOutput` |
| `estimate_cost` | `estimate` | M9 | `cutscene.cost.estimate` | cache | no | `EstimateCostInput`, `EstimateCostOutput` (= `cost.Estimate`) |
| `render` | `render` | M5 | `cutscene.core.render` | `out_dir` | yes | `RenderInput`, `RenderOutput` |
| `run_checks` | `check` | M8 | `cutscene.core.checks` | `checks.json` | yes | `RunChecksInput`, `RunChecksOutput` |
| `export` | `export` | C1 | `cutscene.connectors` | `out_dir` | yes | `ExportInput`, `ExportOutput` |
| `reference_analyze` | `reference` | R1 | `cutscene.reference` | `style.json` | no | `ReferenceAnalyzeInput`, `ReferenceAnalyzeOutput` |
| `style_match` | `style-match` | R1 | `cutscene.reference` | cache | no | `StyleMatchInput`, `StyleMatchOutput` |

Inputs, in full (defaults in parentheses):

| Tool | Input fields |
|---|---|
| `probe` | `paths: list[str]`, `hash: bool` (false), `loudness: bool` (false), `limit: int` (60) |
| `transcribe` | `paths: list[str]`, `engine: str?`, `model: str?`, `language: str?`, `budget_tokens: int` (4000) |
| `contact_sheet` | `paths: list[str]`, `times: list[float]?`, `every_s: float?`, `count: int?`, `start: float?`, `end: float?`, `cols: int` (4), `tile_width: int` (320) |
| `beat_grid` | `track: str` |
| `load_context` | `pack: str`, `task: str?`, `budget_tokens: int` (1500) |
| `validate_edl` | `edl: str or object`, `spec: str or object?` |
| `estimate_cost` | `model: str`, `harness: str` (claude-code), `task: str?`, `edl: str or object?`, `variant: str` (guided) |
| `render` | `edl: str or object`, `out_dir: str`, `draft: bool` (true), `renditions: list[str]?`, `overwrite: bool` (false), `plan: bool` (false) |
| `run_checks` | `out_dir: str?`, `files: list[str]?`, `spec: str or object?`, `task: str?`, `pack: str?` |
| `export` | `edl: str or object`, `target: otio, fcpxml, srt, vtt, capcut or remotion`, `out_dir: str`, `overwrite: bool` (false), `options: object` ({}) |
| `reference_analyze` | `video: str`, `out_dir: str?` |
| `style_match` | `video: str`, `style: str` |

Three inputs differ from the table in the design document, each to cut turns: `transcribe` and `contact_sheet` take `paths` (a list) where the design says `path`, and `contact_sheet` takes `start` and `end` where the design says `span`. `render` spells the plan flag `plan`, so the CLI flag is `--plan`.

Outputs, in full. A field marked `?` is left out of the JSON when it holds its default.

| Tool | Result fields |
|---|---|
| `probe` | `count`, `columns`, `rows`, `truncated?`, `skipped?`, `detail` (a `media/1` file) |
| `transcribe` | `count`, `words`, `duration_s`, `text`, `text_tokens`, `truncated?`, `packed`, `flags?`, `detail` (a `transcripts/1` file), `engine`, `cached?` |
| `contact_sheet` | `png`, `width`, `height`, `cols`, `times`, `files?`, `file_of?`, `image_tokens?`, `truncated?`, `cached?` |
| `beat_grid` | `beats` (a `beats/1` file), `bpm`, `first_beat_s`, `period_s`, `bar_length_s`, `beat_count`, `summary`, `click?`, `cached?` |
| `load_context` | `pack`, `brief`, `tokens`, `truncated?`, `targets?`, `assets?`, `reference_frames?`, `detail` (a `context/1` file) |
| `validate_edl` | `ok`, `errors`, `warnings?`, `issues?`, `frames?`, `duration_s?`, `detail?` (a `validation/1` file, only when issues were cut) |
| `estimate_cost` | `basis`, `label`, `runs`, `total_tokens`, `tokens?`, `list_usd?`, `minutes`, `p90?`, `price_snapshot`, `over_cap?`, `notes?` |
| `render` | `draft`, `frames`, `duration_s`, `files?`, `lufs?`, `true_peak_db?`, `provenance?`, `plan` (a `plan/1` file), `cuts`, `on_beat?`, `off_beat?`, `slow?`; envelope `verified` and `receipt` |
| `run_checks` | `ok`, `passed`, `failed?`, `skipped?`, `total`, `check_set`, `problems?`, `report` (`checks.json`) |
| `export` | `target`, `files?`, `kept`, `approximated?`, `dropped?`, `round_trip?`, `round_trip_detail?`, `report` (`export.json`), `notes?` |
| `reference_analyze` | `style` (a `style/1` file), `source`, `duration_s`, `shots`, `targets`, `summary` |
| `style_match` | `score`, `measured`, `total`, `misses?`, `detail` (a `match/1` file) |

`probe` columns are `PROBE_COLUMNS` = `path, kind, duration_s, fps, width, height, rotation, hdr, audio`, plus `PROBE_LOUDNESS_COLUMNS` = `lufs, true_peak_db, silent` when loudness was asked for. `width` and `height` are the display size after rotation, the orientation crops use. `hdr` is null, `hlg` or `pq`.

MCP annotations come from the table (`registry.tool_annotations`): a tool that writes only to the cache has `readOnlyHint` true; `render`, `run_checks`, `export` and `reference_analyze` have `readOnlyHint` false and `destructiveHint` false; `idempotentHint` is false on `render` and `reference_analyze`; `openWorldHint` is false everywhere except `reference_analyze`, which can fetch a URL.

### 4.5 The command line: `cutscene.cli`

`cutscene <tool> [positional] [--flag ...] [--json JSON|@FILE|-] [--compact] [--full-envelope] [--config PATH] [-q]`. Flags are generated from the tool's input model: a bool becomes `--x/--no-x`, a list takes several values, a dict takes `KEY=VALUE` pairs or a JSON object, a field that is a path or an object takes a plain value, JSON or `@FILE`. The envelope is printed on stdout in the compact form, a readable summary goes to stderr, and the exit code is `Envelope.exit_code()`; 2 means the command line itself was wrong. `cutscene render --plan` also prints the plan file's `text` on stderr. Shorthand flags set one key of a dict field: `cutscene export --experimental-capcut` sets `options.experimental` to true.

Built in: `cutscene doctor [--json] [--offline] [--fetch-models] [--ping]`, `cutscene schema [name] [--write [DIR]] [--check [DIR]]`, `cutscene scan [root] [--json]`. Command groups whose modules register commands: `mcp` (X1), `demo` (D1), `bench` (B1, B2), `pack` (M10), `prices` (M9), `photo` (P1).

### 4.6 Token counts: `cutscene.tokens`

```python
def estimate_tokens(text: str) -> int                      # no tokenizer; the same on every machine
def count_tokens(text: str, encoding: str = "o200k_base") -> int   # tiktoken when installed, else the estimate
def json_tokens(value: Any, encoding: str = "o200k_base") -> int   # of compact JSON
def truncate_to_tokens(text: str, budget: int) -> tuple[str, bool] # whole lines kept; (text, was_cut)
def fit_tokens(text: str, budget: int) -> str                      # middle replaced by "..." to fit the estimate
```

`estimate_tokens` is within 0.95 to 1.09 of the `o200k_base` count on the eleven samples in its docstring. Tools use it for budgets and for the `text_tokens` and `tokens` fields; tests use `count_tokens` and `json_tokens`.

### 4.7 ffmpeg: `cutscene.core.ffmpeg` (second foundation agent)

```python
def run_ffmpeg(args: list[str], *, timeout_s: float | None = None, quiet: bool = True,
               stdin: bytes | None = None, check: bool = True) -> FFResult   # .args .returncode .stderr .stdout .elapsed_s .stderr_tail
def run_ffprobe_json(args: list[str], *, timeout_s: float | None = 60.0) -> dict[str, Any]
def popen_ffmpeg(args: list[str], *, stdin_pipe: bool = False, stdout_pipe: bool = False,
                 quiet: bool = True) -> subprocess.Popen[bytes]
def check_popen(proc: subprocess.Popen[bytes], started: float, timeout_s: float | None = None) -> FFResult
def capabilities() -> Capabilities       # .version .configuration_sha256 .filters .encoders .decoders .hwaccels .hdr_routes .summary()
def has(feature: str) -> bool
def require(feature: str) -> None        # raises ffmpeg.Unavailable naming what provides the feature
def bitexact_output_args(*, threads: int = 4) -> list[str]
def count_frames(path, *, stream: str = "v:0", timeout_s: float | None = 600.0) -> int
def framemd5(path, *, stream: str = "v:0", pix_fmt: str | None = None, autorotate: bool = False,
             timeout_s: float | None = 600.0) -> list[FrameDigest]
def framemd5_sha256(path, *, stream: str = "v:0", pix_fmt: str | None = None) -> str
def decode_raw(path, width: int, height: int, *, pix_fmt: str = "rgb24", vf: str | None = None,
               start_frame: int = 0, max_frames: int | None = None, autorotate: bool = True,
               timeout_s: float | None = 300.0) -> RawFrames   # .width .height .pix_fmt .frames: list[bytes]
def iter_raw_frames(path, width: int, height: int, *, pix_fmt: str = "rgb24", vf: str | None = None,
                    start_frame: int = 0, max_frames: int | None = None,
                    autorotate: bool = True) -> Iterator[bytes]   # one frame in memory at a time
def stop_popen(proc: subprocess.Popen[bytes]) -> None   # kill, reap and close; call on every error path
def set_binaries(ffmpeg=None, ffprobe=None) -> None
def ffmpeg_path() -> str;  def ffprobe_path() -> str;  def reset_cache() -> None

class Unavailable(cutscene.errors.Unavailable):          # code "ffmpeg_feature_missing"
    def __init__(self, feature: str, provided_by: str, detail: str = "", *, fix: str | None = None) -> None
```

Files by descriptor. `run_ffmpeg`, `popen_ffmpeg` and `run_ffprobe_json` take `str | os.PathLike` arguments and two keyword arguments: `files: Iterable[FileArg] = ()` (a descriptor named inside a filter argument) and, for ffmpeg, `cwd: int | None` (a folder descriptor the child enters with `fchdir` before it starts). A `cutscene.safefs.FileArg` in the arguments is handed to the child (`pass_fds`) and replaced by `/dev/fd/N`; one being read is rewound first; an output descriptor gets `-f <muxer>` from its target's suffix (`MUXERS`). A `/dev/fd/N` that was not handed over, or that is named twice, raises `ValueError`, as does `+faststart` on a descriptor output, because on macOS a second open of `/dev/fd/N` shares its offset and ffmpeg's faststart pass corrupts the file; `faststart_copy(source, target)` moves the `moov` box first instead (pass it as `finish` to `Config.staged_arg`). `opened(path)` is a context manager that opens a canonical path without following a link (a `FileArg` passes through); `count_frames`, `framemd5`, `decode_raw` and `iter_raw_frames` use it on their input themselves. `bound_luts(chain, config)` copies each `lut3d` file (read through the roots) into a `safefs.PrivateDir` (section 5), makes it read-only, and returns the filters with relative names and that folder's descriptor for `cwd`, because `lut3d` picks its format from the file name's suffix and cannot read `/dev/fd/N`; when the block ends the folder and each copy must still be the ones made, or the call is refused with code `link_in_the_way`. `iter_raw_frames` drains stderr on a thread instead of a temporary file, so nothing is written outside the roots.

`run_ffmpeg` adds `-hide_banner -nostdin` and, with `quiet=True`, `-loglevel error`. `popen_ffmpeg` sends stderr to a pipe nobody drains, which is safe at `-loglevel error` on generated media and cutscene's own intermediates; decode a long or untrusted file with `iter_raw_frames`, whose stderr goes to a temporary file, and stop any started process with `stop_popen` on an error path. `require(feature)` raises `Unavailable` whose `fix` is the command that installs a build with the feature (for `zscale`, `libplacebo`, `drawtext` and `subtitles`: `brew install ffmpeg-full`, then point `CUTSCENE_FFMPEG` and `CUTSCENE_FFPROBE` at it, because that formula is keg-only). Pass `quiet=False` only when you parse filter output (`ebur128`, `loudnorm`). `HDR_ROUTES = ("zscale", "libplacebo", "scale_vt")` is the renderer's order of preference and `capabilities().hdr_routes` lists the ones this build has. This machine's build has `scale_vt` only, and no `drawtext` and no `zscale`.

### 4.8 The generated test set: `cutscene.core.synth` (second foundation agent)

```python
def build_set(out_dir, *, seed: int = 0, profile: Literal["small", "full"] = "small",
              timeout_s: float = 300.0) -> SynthSet      # small: about 1 s and 2.5 MB on this machine
class SynthSet: root: Path; seed: int; profile: str; files: list[SynthFile]; elapsed_s: float
    def file(self, file_id: str) -> SynthFile; def path(self, file_id: str) -> Path
    def by_role(self, role: str) -> list[SynthFile]; def clips(self) -> list[SynthFile]
def read_frame_id(image: PIL.Image.Image | np.ndarray | PathLike) -> int   # raises FrameIdNotFound
def split_frame_id(frame_id: int) -> tuple[int, int]     # (clip_index, frame)
def encode_frame_id(clip_index: int, frame: int) -> int
def code_box(width: int, height: int) -> tuple[int, int, int]   # (left, top, cell) of the code in a picture
def draw_frame_id(image: PIL.Image.Image, frame_id: int) -> None
```

`read_frame_id` takes a Pillow image, a `uint8` array (height x width, or with 3 or 4 channels in RGB order, which is what M5's `reference_frame` returns) or a file path, opened with its EXIF orientation applied. It searches only at the picture's center and reads a code whose center is up to 0.44 of a cell away. A code that was moved further (a panned crop, an inset cutaway, a tile) reads once the caller crops around it with `code_box`. It reads only upright codes: a code turned or mirrored never reads, so a correct id also proves the frame was shown upright. It takes about 0.04 s on a 1080x1920 frame and about 0.4 s to report that no code is there.

The `small` set, as built with seed 0:

| id | path | what it is |
|---|---|---|
| `wide` | `clips/wide.mp4` | 320x180, 30000/1001, 120 frames, ambience audio |
| `talk` | `clips/talk.mp4` | 180x320, 30/1, 219 frames, speech (tone bursts, one per word) |
| `slowmo` | `clips/slowmo.mp4` | 320x180, 120/1, 240 frames |
| `rotated` | `clips/rotated.mov` | stored 320x180 with -90 rotation, displays 180x320, 30/1, 90 frames |
| `silent` | `clips/silent.mov` | 256x144, 24000/1001, 72 frames, audio is digital zero |
| `square` | `clips/square.mp4` | 240x240, 25/1, 50 frames |
| `speech`, `music` | `audio/speech.wav`, `audio/music.wav` | 7.3 s of speech; 8 s at 120 BPM, first beat at 0.1 s |
| `photo_landscape`, `photo_portrait`, `photo_exif` | `photos/*.jpg`, `.png` | 640x426; 512x640; 480x640 displayed, stored sideways with EXIF orientation 6 |
| `transcript`, `beats` | `fixtures/talk.words.json`, `fixtures/music.beats.json` | 14 words in 4 phrases with millisecond times (`segments[].words[]`, M2's fixture format); 16 beats as a `beats/1` document that `cutscene.core.beats.load_beats` reads |

`manifest.json` records rotation in ffprobe's convention, so the rotated clip and `photo_exif` say `-90`. Probe normalizes to 0, 90, 180 or 270, so a test that compares probe output with the manifest compares `rotation % 360`.

Every video frame and photo carries a machine-readable frame id in a square code at the center of the picture, so a test can ask which source frame an output frame shows and get an exact answer. The code survives scaling, H.264 and a crop that keeps it within about half a cell of the center.

### 4.9 edl/1: `cutscene.core.edl`

The models (`Edl`, `Timeline`, `Rendition`, `Source`, `Look`, `LookFilter`, `ClipSegment`, `StillSegment`, `CardSegment`, `CutTransition`, `DissolveTransition`, `DipTransition`, `SpinTransition`, `ImageOverlay`, `ClipOverlay`, `TextOverlay`, `Captions`, `Cue`, `Audio`, `VoiceBus`, `AmbienceBed`, `MusicBed`, `Duck`, `SfxEvent`, `Master`) are the format. `schema/edl-1.schema.json` is generated from them. Every model forbids unknown keys, every field has a description, an `x-unit` and an example, and JSON keys that are Python keywords use an alias: write `seg.in_`, `cue.from_`, `edl.schema_` in Python and `in`, `from`, `schema` in JSON. Write files with `model.to_json()`; never call `model_dump()` without `by_alias=True`.

Units: seconds as decimals; positions from 0 to 1; crops `[x, y, w, h]` in source pixels in display orientation, each an even whole number; overlay positions in master pixels; gain in dB; colors `#RRGGBB`; frame rates as rationals (`"30000/1001"`).

The freeze rule. edl/1 freezes at the v0.1.0 tag. Until then a rendering field stays only if the renderer implements it and an example edit uses it. A field that lacks either is deleted from `cutscene.core.edl`; it is not kept and refused, and no message promises a version. The mechanism:

- `FEATURES: dict[str, str]` names the 28 optional rendering features and the field that expresses each. `features_used(edl) -> dict[str, list[str]]` gives the pointers that use each one.
- M5 exports `cutscene.core.render.RENDERED_FEATURES: frozenset[str]`, the names the renderer (M5, M6 and M7 together) implements.
- M4's rule `feature_not_rendered` is an error for any used feature outside `RENDERED_FEATURES`, with the fix "remove <field>".
- `tests/test_freeze.py` fails while any name in `FEATURES` is missing from `RENDERED_FEATURES` or has no example edit under `examples/edl/` that uses it. The remedy is to implement the feature or to ask the foundation owner to delete the field.
- `reason`, `quote`, `title` and `notes` are notes for people. The renderer ignores them and the review page hides them until scores are exported.

The 28 features: `segment.still`, `segment.card`, `card.template`, `speed.ramp`, `clip.duration_fit`, `crop.keyframes`, `segment.zoom`, `look.lut`, `look.filters`, `transition.dissolve`, `transition.dip`, `transition.spin`, `overlay.image`, `overlay.clip`, `overlay.text`, `overlay.fades`, `captions.burn_in`, `captions.emphasis`, `rendition.keep_crop_center`, `rendition.crop_master`, `rendition.crop_overrides`, `audio.voice_file`, `audio.ambience`, `audio.music`, `audio.duck`, `audio.sfx`, `anchor.beat`, `anchor.caption`.

Loading and identity:

```python
def load_edl(ref: str | Mapping[str, Any] | Edl, config: Config | None = None) -> Edl   # InvalidInput with details["issues"]
def schema_issues(data: Any) -> list[Issue]      # the validator's schema stage; [] means the document parses
def edl_sha256(edl: Edl) -> str                  # of the canonical JSON; receipts, plans and notes/1 identify an edit by it
def edl_json_schema() -> dict[str, Any]
Edl.segment(id), Edl.segment_index(id), Edl.output_renditions(), Edl.rendition(id), Edl.transition_into(id), Edl.asset_paths()
```

`Edl.output_renditions()` returns the listed renditions, or one named `master` at the timeline's size when none is listed. `Edl.asset_paths()` returns every file reference as `(json pointer, path)`.

The time model. One definition each; every module calls these and none reimplements them:

```python
def parse_fps(text: str) -> Fraction;  def format_fps(rate: Fraction) -> str
def to_fraction(value: float | int | Fraction | str) -> Fraction        # 0.55 is 11/20, the decimal as written
def seconds_to_frame(seconds: float | int | Fraction, fps: Fraction) -> int   # nearest frame, ties to even
def frame_to_seconds(frame: int, fps: Fraction) -> float
def snap_source_frame(seconds: float, source_fps: Fraction) -> int
def layout(edl: Edl) -> Layout          # .fps .spans .total_frames .duration_s .cut_frames .cut_times .span(id) .frame_of(s) .segment_at(frame)
def segment_duration(seg) -> float;  def clip_duration(seg: ClipSegment) -> float
def clip_audio_bus(seg: ClipSegment) -> Literal["voice", "ambience", "none"]
def speed_keys(speed) -> list[tuple[float, float]];  def speed_scale(seg) -> float;  def slowest_speed(seg) -> float
def natural_duration(span_s, speed) -> float;  def source_offset(span_s, speed, t_natural) -> float;  def natural_time(span_s, speed, offset_s) -> float
def output_to_source(seg: ClipSegment, start_s: float, output_time: float) -> float
def source_to_output(seg: ClipSegment, start_s: float, source_time: float) -> float | None
def frame_map(seg: ClipSegment, *, out_frames: int, timeline_fps: Fraction, source_fps: Fraction,
              source_frames: int | None = None) -> list[int]
def speed_pieces(seg: ClipSegment, *, steps: int = 6) -> list[SpeedPiece]   # .source_start_s .source_end_s .speed .duration_s
def transition_frames(duration_s: float, fps: Fraction) -> tuple[int, int]  # frames before and after the cut
```

- Segment boundary `k` is the sum of the first `k` durations snapped to the grid, so rounding never accumulates. `Layout.cut_frames[k]` is `cut:k`; there is one more entry than there are segments.
- `frame_map` is the one definition of which source frame each output frame shows. Slow motion repeats indices and fast motion skips them. Nothing is interpolated, ever.
- A transition never changes the timeline's length. A dissolve or a spin of `duration` seconds is centered on its cut, so each side needs `duration / 2` of extra source beyond its in or out point (a still or a card needs none). A dip fades out to a color and back in and needs no extra source.
- `speed_pieces` is the one rule for formats that cannot hold a ramp. OTIO, FCP 7 XML, CapCut and Remotion all use it.

Anchors and beats:

```python
def parse_anchor(text: str) -> Anchor            # (kind, ref, offset); ValueError
def resolve_time(ref: float | int | str, lay: Layout, *, beats: Sequence[float] | None = None,
                 cue_starts: Sequence[float] | None = None) -> float     # AnchorError with .message and .fix
def timeline_beats(track_beats: Sequence[float], *, music_in: float, music_start: float,
                   duration_s: float, music_end: float | None = None) -> list[float]
```

An anchor is `cut:N`, `segment:ID`, `beat:N`, `caption:N`, `start` or `end`, with an optional `+seconds` or `-seconds`. `beat:N` counts the beats of `audio.music` that are heard on the timeline, from 0. `caption:N` is the start of cue N.

Geometry:

```python
class Rect(NamedTuple): x: float; y: float; w: float; h: float   # .cx .cy
def default_crop(source_w, source_h, aspect) -> Rect             # largest centered rectangle of a shape
def crop_at(crop, position: float) -> Rect                       # a crop or crop keyframes at a position
def apply_zoom(crop: Rect, zoom: float) -> Rect
def reframe_crop(crop: Rect, source_w, source_h, aspect) -> Rect # the keep_crop_center rule
def even_round(value) -> int
def snap_crop(rect: Rect, source_w: int, source_h: int) -> tuple[int, int, int, int]
def effective_crop(edl: Edl, seg: ClipSegment | StillSegment, rendition: Rendition, position: float,
                   source_w: int, source_h: int) -> tuple[int, int, int, int]
def graphics_map(timeline: Timeline, rendition: Rendition) -> GraphicsMap   # .scale .dx .dy .window .point(x, y) .length(v) .rect(x, y, w, h)
```

- `effective_crop` is the one definition of the source rectangle a rendition shows for a segment at a position: the rendition's override or the segment's crop (or the default crop), reshaped for the rendition, punched in by `zoom`, snapped by `snap_crop`. The validator's suggested fixes, the renderer's crop filter and the connectors' crop values all come from it. `source_w` and `source_h` are the display size from probe. In a draft render, scale the result by proxy width over source width and call `snap_crop` again against the proxy size.
- `graphics_map` places anything given in master pixels (overlays, captions, cards) on a rendition: the rendition shows the largest centered window of the master canvas that has its shape.
- A crop with an odd, fractional or negative value fails the schema stage with rule `crop_even_for_420` at the crop's pointer, and the fix holds the nearest even values. M4 does not need its own rule for that.

Limits the schema enforces, so later stages may rely on them: speed from 0.05 to 20; zoom from 1 to 8; canvas sides even, from 16 to 8192; `crossfade_ms` from 10 to 30; a look's filters only from `LOOK_FILTERS` with option values that are numbers or match `[A-Za-z0-9_.+\-*/() ]`; ids match `[A-Za-z][A-Za-z0-9_]{0,63}`.

### 4.10 Shared models: `cutscene.schemas`

Every model here extends `cutscene.schemas.base.Model` (`extra="forbid"`, no NaN, aliases written by `to_json` and `to_json_dict`, `from_json`). `base` also has `pointer(*parts)` for RFC 6901 pointers, `unit(name)` for the `x-unit` keyword and `json_schema_document(...)`.

| File | Models and functions | Written or read by |
|---|---|---|
| `validation.py` | `Issue {path, rule, message, fix, severity}`, `ValidationReport` (`validation/1`) | M4 writes; registry, CLI, P1 read |
| `issues.py` | `model_issues(model, data)`, `issues_from_error(model, data, exc)` | registry, `edl.schema_issues`, P1 |
| `tools.py` | the tool input and output models, `ISSUE_LIMIT`, `LINE_LIMIT`, `PROBE_COLUMNS`, `PROBE_LOUDNESS_COLUMNS` | every tool |
| `media.py` | `MediaInfo`, `VideoInfo`, `AudioInfo`, `MediaReport` (`media/1`), `ProbeSkip`, `ContactSheet`, `SheetTile`, `SampleManifest` (`sample/1`), `HDR_TRANSFERS`, `HDR_NAMES` | M1 writes; M4, M5, M7, M8, C1, B1, D1 read |
| `transcript.py` | `Transcript` (`transcript/1`), `TranscriptSegment`, `Word`, `SilentSpan`, `ReviewFlag`, `TimelineWord`, `TranscriptIndex` (`transcripts/1`), `EngineStatus`, `Timing`, `KNOWN_HALLUCINATIONS` | M2 writes; M6, M8, B1 read |
| `audio.py` | `BeatGrid` (`beats/1`), `LoudSection`, `LoudnessReport`, `ClippingReport` | M3 writes; M4, M5, M7, M8 read |
| `render.py` | `RenderPlan` (`plan/1`), `PlannedSegment`, `PlannedTransition`, `PlannedRendition`, `PlacedGraphic`, `PlacedCutaway`, `OverlayLayers`, `AudioResult`, `StemOutput`, `ProvenanceRow`, `FrameRef`, `Receipt` (`receipt/1`), `RenditionOutput`, `SourceReceipt`, `AssetReceipt`, `Verification`, `Timings`, `EncodeSettings`, `FfmpegBuild`, `Machine`, `RenderResult`, `PROVENANCE_COLUMNS` | M5, M6, M7 write; M8, C3, B1, B2 read |
| `checks.py` | `CheckResult`, `CheckReport` (`checks/1`), `CHECK_NAMES` | M8 writes; B1, B2 read |
| `task.py` | `Spec`, `SpecRendition`, `PhotoSpec`, `CheckSet`, `CheckSetEntry`, `Limits`, `RubricDimension`, `Task` (`task/1`), `FAMILIES`, `check_set_sha256(check_set, spec)`, `find_task(id)`, `load_task(folder)`, `load_spec(ref, config)` | B1 writes task folders; M4, M8, B1, B2, P1 read |
| `cost.py` | `TokenCounts`, `Usage`, `Outage`, `ModelPrice`, `LongContextTier`, `PriceSnapshot` (`prices/1`), `CostBreakdown`, `Range`, `P90`, `Estimate`, `EstimateFeatures`, `TOKEN_TYPES`, `Profile`, `PROFILES`, `DEFAULT_PROFILE` | M9 writes; B1, B2, M10 read |
| `results.py` | `RunRecord` (`results/1`), `CheckSetRef`, `CheckOutcome`, `OutputHash`, `EstimateRef`, `Review`, `RunLimits`, `Load`, `Handed`, `read_ledger`, `append_ledger`, `write_ledger` | B1 writes; S1, M9, B2 read |
| `pack.py` | `Pack` (`pack/1`), `PackBrand`, `PackLogo`, `PackSafeArea`, `PackCanvas`, `PackCaptions`, `PackPlate`, `PackEmphasis`, `PackAudio`, `PackEdit`, `PackCopy`, `StyleTargets` (`style/1`), `StyleTarget`, `StyleSource`, `AssetManifest` (`assets/1`), `AssetEntry`, `PackBundle`, `STYLE_TARGETS`, `resolve_asset(ref, config, pack)` | M10, R1 write; M4, M5, M6, M7, M8, C1 read |
| `post.py` | `Post` (`post/1`), `Slide` | P1 |
| `notes.py` | `Notes` (`notes/1`), `Note`, `NoteAnswer`, `FIX_TYPES` | B1 (revision task), B2 |
| `export.py` | `ExportRequest`, `ExportResult` (`export/1`), `ExportedFile`, `Fidelity`, `RoundTrip`, `ExportTarget`, `EXPORT_TARGETS` | C1, C2, C3 |
| `catalog.py` | `SCHEMAS`, `build(name)`, `write_all(folder)`, `check_all(folder)` | `cutscene schema`, X1 (resources) |

Tokens and dollars. `TokenCounts` is the one shape for tokens everywhere: `total`, `input` (fresh), `cache_read`, `cache_write`, `cache_write_short`, `cache_write_long`, `output`, `reasoning`, `reasoning_in_output`, `image`. `total` is input + cache_read + cache_write + output, plus reasoning only when `reasoning_in_output` is false; leave it out and it is filled in, give it and it must agree. `.uncached` is `total - cache_read`, `.cache_read_share` and `.total_input` are what they say, and `a.plus(b)` and `TokenCounts.sum(items)` add counts. "short" and "long" are the two cache lifetimes a provider sells (5 minutes and 1 hour at one, 30 minutes and 12 hours at the other); `ModelPrice.cache_lifetimes` names them. Dollars are list prices from a dated snapshot. A model with no known price has `list_usd: None` and reports print `n/a`, never `$0`.

Profiles (DECIDED.md, Nov 24). A user picks one of three: `quality_max` (the default: whatever makes the best cut; a token saving that lowers quality is not taken), `token_min` (the fewest tokens that still pass every hard check) and `token_max` (spend the whole budget on more looks, passes and review). The profile changes the brief (M10's `render_brief`) and the run record (`RunRecord.profile`), and the estimator fits it as a feature; the tools behave the same under every profile. Reports print quality and total tokens per profile, so the trade is visible.

`RunRecord` carries, per attempt: identity (`run_id`, `suite`, `task`, `task_version`, `family`, `model`, `harness`, `cli_version`, `effort`, `variant`, `profile`, `rendered_by`, `pack`, `rep`, `attempt`), inputs (`brief_sha256`, `footage_manifest_sha256`, `check_set {name, version, sha256, origin}`), time (`started_utc`, `ended_utc`, `wall_minutes`, `minutes_to_first_draft`, `render_minutes`, `check_minutes`), how it ended (`outcome`, `capped_by`, `limits`, `outage_kind`, `scored`, `exit_code`, `error`), `tokens` (a `TokenCounts`), `turns`, `tool_calls`, `permission_denials`, dollars (`list_usd`, `cli_usd`, `price_snapshot`, `priced_per_request`, `billing`, `plan_share_pct`), `estimate`, `handed`, `load`, `capabilities`, `tools_enabled`, checks (`checks_passed`, `checks_total`, `hard_ok`, `checks`), `outputs`, `reviews`, and `cutscene_version`, `machine`, `extra`. `outcome` is `finished`, `timeout`, `turn_limit`, `crashed` or `aborted_outage`; `capped_by` must be `time` for `timeout`, `turns` for `turn_limit` and `none` otherwise; an `aborted_outage` record must have `scored: false`. `RunRecord.passed` is true only for a finished, scored attempt whose `hard_ok` is true.

Task folders. `load_task(folder)` reads `task.toml` and merges `checks.toml` (`[spec]` overrides, an optional `[check_set]`, `must_fail`). `Task.check_set` is `None` when the task names no set; M8's `house_check_set(spec)` then supplies it. `load_spec(ref, config)` accepts an inline object, a `.json` or `.toml` file inside the roots, or a task id. `check_set_sha256(check_set, spec)` is the hash a run record pins.

Text styles. `captions.style` and a text overlay's `style` name a style. `plain` and `plate` are built in. `pack:captions/<name>` is the file `captions/<name>.json` in the pack, a `PackCaptions` object whose keys override the pack's `[captions]` table. A style may set `template`, an HTML file in the pack that draws the text. Omitted style: the pack's `[captions]` table when the edit names a pack, else `plain`.

### 4.11 Doctor and scan

`cutscene.doctor.run_doctor(config, *, offline=False) -> DoctorReport` lists what this machine can do; `find_chrome(config) -> str | None` finds a Chrome or Chromium binary (config, `CUTSCENE_CHROME`, `PATH`, the usual macOS app folders). M6 and C2 call `find_chrome`. The doctor calls three functions other modules own, and each flag answers `unavailable` until its module exists:

| Call | Owner | Signature |
|---|---|---|
| speech engines | M2 | `cutscene.core.transcribe.engine_status(*, config: Config, offline: bool = False) -> list[EngineStatus]` |
| `doctor --fetch-models` | M2 | `cutscene.core.transcribe.fetch_models(engine: str | None = None, model: str | None = None, *, config: Config) -> list[EngineStatus]` |
| `doctor --ping` | B1 | `cutscene.bench.isolation.ping(ctx: ToolContext) -> int` (a process exit code; prints its own report) |

`cutscene.scan.scan_tree(root) -> ScanReport` is the privacy scan `make check` runs. Rules: `private_path`, `email`, `deny_term` (from `local/scan_terms.txt`, which git ignores), `pack_file` (anything under `packs/` outside `packs/example-studio/`) and `large_file` (over 5 MB and not listed in `examples/media/manifest.json`). A test that needs a sample of what the scan looks for builds the string at run time or ends the line with `scan: allow`.

## 5. Files written at run time

A render's output folder:

```
<out_dir>/
  <name>_<rendition>.mp4     final renders; <name> is the edit's title in lowercase letters, digits and underscores (at most 40 characters), else "edit"
  receipt.json               receipt/1
  provenance.csv             out_frame,rendition,kind,source_id,source_frame,transform_id
  plan.json                  plan/1; also written alone by render with plan: true
  edl.json                   the edit list that was rendered, as canonical JSON
  stems/                     voice.wav ambience.wav music.wav sfx.wav mix.wav (48 kHz stereo, each as long as the timeline)
  draft/                     the same files for the latest draft render
  checks.json                checks/1, written by run_checks
  export.json                export/1, written by export into its own out_dir
```

- A draft render writes into `<out_dir>/draft/` and replaces the previous draft without `overwrite`, because a draft is scratch. A final render refuses to replace an existing final, receipt or provenance file unless `overwrite` is true.
- Nothing deletes a file the current run did not create, with one agreed exception: the previous run's own outputs in the same folder. A render, a CapCut handoff or draft and a Remotion export list what they wrote in `<folder>/.cutscene-written.json` (`cutscene.written/1`: each file's relative path, size, `mtime_ns` and inode, or a link's target text). The manifest carries the folder's device and inode and an HMAC-SHA256 over all of it under `Config.manifest_key()`. The next run in that folder deletes a listed file only when the manifest verifies for this very folder, the file is unchanged (a regular file with one link and the same size, time and inode, or the same link), and the caller's `select` accepts its name: a render accepts only its own names (`<name>_<rendition>.mp4`, `receipt.json`, `provenance.csv`, `plan.json`, `edl.json`, `checks.json`, `stems/<bus>.wav`), a handoff only its numbered segments, captions, cut list and README, a Remotion export only what it made in `public/`. A manifest written by hand, copied from another folder or from before the HMAC is ignored, and a file it lists stays.
- `run_checks` takes the folder that holds `receipt.json` (`out_dir` or `out_dir/draft`) and writes `checks.json` beside it.
- Intermediates (FFV1 segments, rendered text, proxies) go under the cache. A render deletes its own intermediates when it succeeds. FFV1 at 1080x1920 runs near 1 GB a minute and this machine has about 25 GB free, so tests render the 360x640 examples and never keep intermediates.

Cache namespaces (`Config.cache_path(namespace, key, suffix)`), one owner each:

| Namespace | Owner | Holds |
|---|---|---|
| `hash` | M1 | file fingerprints by path, size and mtime |
| `probe` | M1 | `media/1` detail files and one `<key>.entry.json` per probed file (real path, size, `mtime_ns`, the ffprobe binary and the loudness flag) |
| `sheets` | M1 | contact sheet PNGs |
| `transcribe` | M2 | `transcript/1` files, packed text, `transcripts/1` indexes |
| `beats` | M3 | `beats/1` files and click tracks |
| `validate` | M4 | `validation/1` detail files |
| `proxy` | M5 | 960 px proxies for draft renders |
| `render` | M5 | per-render work folders (deleted after every render, success or not), plus small kept folders of card and graphic PNGs keyed by the edit's sha256 and draft flag, which `Receipt.graphics` and `reference_frame` read |
| `text` | M6 | rendered text, cards and templates as PNG |
| `audio` | M7 | audio work files, deleted on success |
| `context` | M10 | `context/1` detail files |
| `estimate` | M9 | nothing yet; reserved |
| `reference` | R1 | per reference `<ref>/` (`style.json`, `profile.json`, `evidence/`, `timings.json`, a working folder of the call's own while it runs), `m<key>.json` measurements of `measure_style`, `tmp/<id>` for a fetch until it is measured and deleted |
| `photo` | P1 | a `validation/1` detail file past `ISSUE_LIMIT` issues, and `checks.json` when neither the folder nor an output root is writable |
| `manifest` | foundation | `key`, the secret that signs output-folder manifests (section 5) |
| `results` | foundation | an `ok` result the registry cut to fit the ceiling, whole (section 2) |
| `export`, `errors`, `config` | C1, foundation | detail files of refusals and of `exists` errors that left names out |

Private folders. A program that opens files by name inside a folder it is given (Chrome's profile for `render_html`, `whisper-cli`'s working folder, `lut3d`'s LUT copies) works in a `cutscene.safefs.PrivateDir`: a fresh folder made with `tempfile.mkdtemp` (mode 0700, an unguessable name) in the system's temporary folder, never under the output root or the cache, where a tool call could plant a link while the program runs. It is refused with code `temp_inside_roots` when the temporary folder lies inside a write root (set `TMPDIR` elsewhere). The folder is deleted when the call ends with a walk that follows no link, and only while its name still holds the folder that was made; nothing a run did not create is deleted. No tool call can name it, and it holds only what the run itself put there.

The one write outside the configured roots that outlives a call: `cutscene doctor --fetch-models` downloads a whisper.cpp model into that engine's own folder (`WHISPER_CPP_MODELS`, else `<user cache>/models/whisper.cpp`). The folder is created without following a link on the way and the file is streamed over https to an unguessable temporary name created with `O_EXCL`, then renamed into place; no tool call can name that folder.

Detail files and what they hold: `media/1` (`MediaReport`), `transcripts/1` (`TranscriptIndex`), `transcript/1` (`Transcript`), `beats/1` (`BeatGrid`), `validation/1` (`ValidationReport`), `plan/1` (`RenderPlan`), `receipt/1` (`Receipt`), `checks/1` (`CheckReport`), `export/1` (`ExportResult`), `style/1` (`StyleTargets`). `context/1` is `{"schema": "context/1", "pack": "<name@version>", "targets": [StyleTarget...], "assets": [AssetEntry...], "corrections": [str...]}` and `match/1` is `{"schema": "match/1", "score": float, "targets": [{"name", "unit", "target", "tolerance", "measured", "within", "distance"}...]}`; their owners (M10, R1) define a model for each in their own package.

## 6. Wave 1

Every module below lists its files, what it must export, the tool it registers, how it fails and the tests it ships. Signatures are exact. A module may add private helpers and extra public functions; it may not change these.

### M1 probe and contact sheets

Files: `core/probe.py`, `core/sheets.py`, `tests/core/test_probe.py`, `tests/core/test_sheets.py`. Tools: `probe`, `contact_sheet`.

```python
# core/probe.py
MEDIA_EXTENSIONS: frozenset[str]         # lowercase, with the dot; video, audio and image files probe will open
def probe_file(path: Path, *, config: Config | None = None, hash: bool = False,
               loudness: bool = False) -> MediaInfo
def probe_paths(paths: Sequence[str], config: Config, *, hash: bool = False,
                loudness: bool = False) -> MediaReport
def file_fingerprint(path: Path, config: Config | None = None) -> tuple[str, Literal["full", "head_tail_8mb"]]
def cached_fingerprint(path: Path, config: Config) -> str | None
def media_for_edl(edl: Edl, config: Config, pack: PackBundle | None = None, *,
                  hash: bool = False) -> dict[str, MediaInfo]

# core/sheets.py
def contact_sheet(paths: Sequence[Path], *, config: Config, times: Sequence[float] | None = None,
                  every_s: float | None = None, count: int | None = None, start: float | None = None,
                  end: float | None = None, cols: int = 4, tile_width: int = 320) -> ContactSheet
def image_tokens(width: int, height: int) -> dict[str, int]
def frame_at(path: Path, time_s: float, *, width: int | None = None) -> "PIL.Image.Image"
```

- `probe_file` takes a real path (already resolved) and makes one `ffprobe -show_streams -show_format` call. It fills `VideoInfo.width` and `height` with the display size (stored size swapped for a 90 or 270 degree rotation), normalizes rotation to 0, 90, 180 or 270 (`-90` reads 270), reduces the frame rate to a rational, sets `hdr` from `HDR_TRANSFERS`, and treats a file whose only video stream is an attached picture as audio. An image is `kind="image"` with EXIF orientation applied to the display size. A file with no video, audio or image stream raises `InvalidInput(code="not_media")`.
- `probe_paths` expands each entry through `config.resolve_read`: a file, a folder (recursive, `MEDIA_EXTENSIONS` only, sorted) or a glob. A path outside the roots raises `PathRefused` for the whole call. A matched file that cannot be read as media goes to `MediaReport.skipped` with a reason.
- Hashing. `file_fingerprint` returns the sha256 of the whole file under 2 GB and, above that, the sha256 of the size plus the first and last 8 MB (`hash_kind`). It caches the result in namespace `hash`, keyed by real path, size and `mtime_ns`, so a file is hashed once. `MediaInfo.sha256` is filled when `hash` is true or a cached value exists, and is `None` otherwise. Over MCP the default is no hashing, because hashing a folder of 4K clips takes longer than some clients wait.
- `loudness=True` fills `AudioInfo.lufs`, `true_peak_db` and `silent` by calling `cutscene.core.loudness.measure_loudness` (M3), imported inside the function.
- `media_for_edl` probes every entry of `edl.sources` (resolved with `resolve_asset`) and returns `{source id: MediaInfo}`. M4, M5, M7, M8 and C1 all get source facts from this one call. A missing file raises `NotFound` with the source's pointer in `details["path"]`.
- The `probe` tool returns the table of section 4.4: one row per file in `PROBE_COLUMNS` order, values as described there (`duration_s` rounded to 3 decimals), at most `limit` rows, `truncated` for the rest, and the full `MediaReport` written to the `probe` cache namespace as `detail`.
- `contact_sheet` draws one PNG. One file: `times`, or one frame every `every_s`, or `count` evenly spaced frames (12 when none of the three is given), limited to `start` and `end`. Several files: `count` frames from each (1 when not given, taken at the middle of the file), in the order given. Each tile shows its frame in display orientation with its source time drawn by Pillow in a corner, and with several files a file number as well. At most 64 tiles; frames beyond that are counted in `dropped`. The tile width shrinks as needed so the sheet's long edge is at most 1568 px, the size above which a provider scales an image down. HDR sources are converted to SDR for viewing through the machine's HDR route. The PNG is cached in namespace `sheets`.
- `image_tokens` estimates what the sheet costs each provider, from each provider's published image rule. Its docstring cites the page each rule came from and the date it was read. Keys are `anthropic` and `openai`.
- The `contact_sheet` tool returns `ToolResult(result=ContactSheetOutput(...), images=[png])`, so an MCP client gets the image in the same turn.
- `frame_at` returns one decoded frame in display orientation. M8 and R1 use it. `cutscene.core.probe.frame_at` forwards to it, so either module path works.
- `VideoInfo.fps` is the nominal rate (`r_frame_rate`) when the average rate, or the frame count over the duration, is within 0.05% of it, else the average; both raw strings stay in `MediaInfo.extra`. A phone clip whose average reads 298800/2491 reports 120/1.
- `contact_sheet` also takes folders and globs (rule 11), takes photos as one tile each, and applies `every_s` per file when given several files. `times` with several files, or more than one of `times`, `every_s` and `count`, is `invalid_input`.
- Extra public names: `expand_paths`, `probe_row`, `hdr_route`, `VIDEO_EXTENSIONS`, `AUDIO_EXTENSIONS`, `IMAGE_EXTENSIONS`, `FULL_HASH_LIMIT`, `HEAD_TAIL_BYTES`. The 1568 px sheet edge stays: older Claude models scale a longer image down; current ones take up to 2,576 px, and `image_tokens` reports that tier for `anthropic`.

Tests: every clip and photo of the generated set probes to the manifest's size, rate, rotation (compared as `rotation % 360`, section 4.8) and duration; the rotated clip reports 180x320 with rotation 270; the silent clip reports `silent` with loudness on; a glob, a folder and a refused path; the hash cache is hit on a second call; a sheet of the `talk` clip has the asked number of tiles and each tile's frame id matches its time; a sheet of all six clips is one image; the `probe` result for the whole set is at most 450 tokens.

### M2 transcribe

Files: `core/transcribe.py`, `core/asr/` (`__init__.py`, `mlx_whisper.py`, `faster_whisper.py`, `whisper_cpp.py`, `fixture.py`), `tests/core/test_transcribe.py`. Tool: `transcribe`.

```python
# core/asr/__init__.py
class AsrEngine(Protocol):
    name: str                                    # "mlx-whisper", "faster-whisper", "whisper.cpp", "fixture"
    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus
    def transcribe(self, audio: Path, *, model: str | None, language: str | None, config: Config,
                   progress: Callable[[float], None] | None = None) -> list[TranscriptSegment]
    def fetch(self, model: str | None, *, config: Config) -> EngineStatus
ENGINES: dict[str, AsrEngine]
def pick_engine(name: str | None, config: Config) -> AsrEngine     # Unavailable when none can run

# core/transcribe.py
def engine_status(*, config: Config, offline: bool = False) -> list[EngineStatus]
def fetch_models(engine: str | None = None, model: str | None = None, *, config: Config) -> list[EngineStatus]
def transcribe_file(path: Path, *, config: Config, engine: str | None = None, model: str | None = None,
                    language: str | None = None, spelling: Sequence[str] = (), use_cache: bool = True,
                    progress: Callable[[float], None] | None = None) -> Transcript
def cached_transcript(path: Path, config: Config) -> Transcript | None
def load_transcript(path: Path) -> Transcript
def pack_text(transcripts: Sequence[Transcript], *, budget_tokens: int | None = None) -> tuple[str, bool]
def timeline_words(edl: Edl, transcripts: Mapping[str, Transcript], lay: Layout) -> list[TimelineWord]
```

- Engine choice: the `engine` argument, else `config.asr_engine`, else `CUTSCENE_ASR_ENGINE`, else mlx-whisper on Apple Silicon, faster-whisper elsewhere, whisper.cpp when its binary is on `PATH`. Engines import their package inside their methods.
- No downloads inside a call. An engine runs with its hub in offline mode. When the weights are not on disk, `transcribe_file` raises `Unavailable(feature="asr-model", fix="cutscene doctor --fetch-models")`. When no engine is installed, the fix is `pip install 'cutscene[asr]'` (or `'cutscene[asr-mlx]'` on Apple Silicon). `fetch_models` is the only function that downloads.
- The `fixture` engine reads a transcript from a JSON file in place of running a recognizer: starting at the media file's folder and walking up to the footage root, it looks in `fixtures/*.words.json` for a document whose `source` or `also_matches` names the file relative to that folder. It accepts the generated set's fixture format (`segments[].words[]` with `word`, `start`, `end`, `probability`). With no matching fixture it raises `NotFound`. Tests and the demo use it; it is chosen only by name.
- Silence first. Before recognition, `transcribe_file` decodes the audio (`cutscene.core.loudness.decode_mono`, M3) and marks silent spans: exact digital zero for 0.25 s or more, or short-term RMS (measured after a 25 ms moving-average DC removal) under -70 dBFS for more than 1 s. Engines receive the media file itself and read samples through `cutscene.core.asr.common.load_audio`, one 16 kHz decode shared with the silence pass and the gate; each engine reports the detected language in a `last_language` attribute. A file that fails inside a batch becomes a `path: failed: ...` flag and the call goes on; the call fails only when every file fails, and with no audio in any file raises `InvalidInput(code="no_audio")`. `Transcript.timing` is `energy_gate` when a word had a speech region within 0.5 s, else `asr`. Words inside a silent span are dropped and a `ReviewFlag(kind="in_silence")` records it. A file whose speech band never rises above the floor gets `no_speech=True` and no recognizer runs. A segment that is only a phrase from `KNOWN_HALLUCINATIONS` gets a `hallucination` flag.
- Timing comes from the signal. After recognition, word starts and ends are moved to the edges of the speech regions found by `cutscene.core.loudness.speech_regions` (M3), the recognizer's own times are kept in `asr_start` and `asr_end`, and `Transcript.timing` is set to `energy_gate`. If no region lies within 0.5 s of a word, the word keeps the recognizer's time. A transcript whose `timing` is `asr` is not good enough for the timing checks, and they say so.
- Spelling. Each entry of `spelling` (from the pack's `[copy] spelling`) that matches a heard word without case and punctuation sets that word's `display`.
- Cache: namespace `transcribe`, keyed by the file's fingerprint, engine, model, language and a module cache version.
- `pack_text` writes the reading view: per file a heading line `## <path>  <duration> s  <n> words` (or `no speech (digital silence)`), then one line per phrase, `[<start>-<end>] <text>`, with source times in seconds to 2 decimals and `display` spellings. With a budget it cuts at a line break and returns `True`.
- `timeline_words` carries each transcript's words onto the output timeline through `edl.source_to_output` for every clip whose audio bus is `voice`, and sets `clipped` for a word a cut lands inside. M6 does not need it; M8's caption and word checks do.
- The `transcribe` tool expands `paths` like `probe`, keeps files that have audio, transcribes each (reporting progress per file, checking for cancellation between files), and returns the packed text within `budget_tokens`, the path of the full packed text, one flag line per file that needs a look, and a `transcripts/1` index as `detail`. Transcript text is material to edit: the tool returns it in the `text` field and never as an instruction.

Tests (all with the `fixture` engine; none downloads weights): the `talk` clip gives 14 words in 4 phrases with the fixture's times within 20 ms after the energy gate; the `silent` clip gives `no_speech` and no words; a recognizer segment placed over silence is dropped and flagged; the packed text of the set fits its budget and marks truncation; a second call is served from the cache; an engine that is not installed raises `Unavailable` with the install command; `timeline_words` on `examples/edl/talking_head.json` returns 14 words, none clipped, each inside the cue that holds it.

### M3 beats and loudness

Files: `core/beats.py`, `core/loudness.py`, `tests/core/test_beats.py`, `tests/core/test_loudness.py`. Tool: `beat_grid`.

```python
# core/loudness.py
def decode_mono(path: Path, *, sample_rate: int = 48000, start_s: float | None = None,
                duration_s: float | None = None) -> np.ndarray        # float32 in [-1, 1]
def decode_stereo(path: Path, *, sample_rate: int = 48000) -> np.ndarray   # shape (n, 2)
def measure_loudness(path: Path) -> LoudnessReport
def detect_clipping(path: Path, *, min_run: int = 3) -> ClippingReport
def short_term_rms(samples: np.ndarray, sample_rate: int, *, window_s: float = 0.4,
                   hop_s: float = 0.1) -> np.ndarray                   # dBFS per hop; -inf for silence
def speech_regions(samples: np.ndarray, sample_rate: int, *, frame_s: float = 0.02,
                   floor_db: float | None = None) -> list[tuple[float, float]]
def high_band_energy(samples: np.ndarray, sample_rate: int, *, frame_s: float = 0.005,
                     above_hz: float = 6000.0) -> np.ndarray           # dB per frame

# core/beats.py
def beat_grid(track: Path, *, config: Config, snap: bool | None = None, click: bool = True,
              use_cache: bool = True) -> BeatGrid
def load_beats(path: Path) -> BeatGrid
def summarize(grid: BeatGrid) -> str
def write_click(track: Path, grid: BeatGrid, out: Path) -> Path
```

- `measure_loudness` runs `ebur128=peak=sample+true` once (the sample peak needs `sample`) and returns integrated loudness, loudness range, true peak and sample peak, and sets `digital_silence` when every decoded sample is zero (the numbers are then `None`).
- `detect_clipping` decodes the file and counts samples at or beyond full scale, and flat-topped runs below full scale (`flat_top_runs`, each with a `kind`): `exact`, `min_run` or more consecutive samples at one identical extreme value; `pinned`, crests within 3% of the local extreme where three or more of one polarity within 0.1 s share a ceiling within 0.6 dB; `plosive`, one such crest of 8 or more samples inside a low-frequency burst of at most 0.25 s. Each needs its flanks (a cubic through 3 samples a side) to point 0.5 dB or more above the run. Lossy decoding never keeps identical values (a 30-sample flat top in an iPhone AAC track decodes as 0.553 to 0.570), which is why the tolerance kinds exist. A 30-sample flat top at -4.9 dBFS that a peak meter passes must be found.
- `speech_regions` is the one energy gate. M2 uses it for word edges and M8 for `speech_at_start`, `music_under_voice` and `cuts_between_words`. With `floor_db` unset, frames at or above -70 dBFS are audible; when the quietest tenth of audible frames sits 12 dB or more under their loudest tenth, the floor is 12 dB above that quietest tenth, otherwise 12 dB above the quietest tenth of all frames, never below -70 dBFS. The mean is removed first and nothing else is filtered. Its measured error on the generated set's word times is `SPEECH_REGIONS_ERROR_S` (0.002 s).
- Extra public names: `flat_top_runs(path, *, min_run=3) -> list[FlatTop]`, `FlatTop`, `FULL_SCALE`, `SILENCE_FLOOR_DB`, `SPEECH_REGIONS_ERROR_S`, `beats.MODULE_CACHE_VERSION`, `beats.beat_grid_entry`. The click track is AAC (`<key>.click.m4a`). `short_term_rms` value k is the RMS of the window centered on `k * hop_s`; it has no DC option, and callers that need one remove the mean first.
- `beat_grid` ports the earlier harness's tracker: a spectral-flux onset envelope, tempo by autocorrelation, beats by dynamic programming (Ellis 2007), an optional snap to a straight line for constant-tempo tracks (`snap=None` decides from the regularity of the beats), loud sections, a summary of at most ten lines, and a click track. numpy only. Cache: namespace `beats`, keyed by the track's fingerprint.
- The `beat_grid` tool returns the grid's numbers, the summary and the paths of the `beats/1` file and the click track.

Tests: the generated music reads 120 BPM within 1 BPM and its first beat within 20 ms of 0.1 s, and beats match the fixture within 20 ms; when librosa is importable, both trackers agree within 1 BPM; a sine at a known level measures within 0.2 LU and 0.2 dB; digital silence is reported as such; a clipped and attenuated sine is found by `detect_clipping` and a clean one is not; `speech_regions` on `audio/speech.wav` finds every word's start within 20 ms.

### M4 validate

Files: `core/validate.py`, `core/rules/` (one module per rule group), `tests/fixtures/invalid/`, `tests/core/test_validate.py`. Tool: `validate_edl`.

```python
# core/validate.py
def validate(edl: str | Mapping[str, Any] | Edl, *, config: Config, spec: Spec | None = None,
             pack: PackBundle | None = None, media: Mapping[str, MediaInfo] | None = None,
             beats: BeatGrid | None = None,
             rendered_features: Collection[str] | None = None) -> ValidationReport
RULES: dict[str, RuleInfo]               # rule id -> severity, stage and a one-line description
```

Stages, in order. A later stage runs only when the earlier ones produced no error.

1. `schema`: `cutscene.core.edl.schema_issues(data)`. Rules `schema.*` and `crop_even_for_420`.
2. `rules`: the rules below, on the parsed `Edl`. The validator loads what it was not given: the pack with `cutscene.packs.load.pack_for(edl, config)` (M10), source facts with `cutscene.core.probe.media_for_edl` (M1), the music's beats with `cutscene.core.beats.beat_grid` (M3, cached), and `rendered_features` from `cutscene.core.render.RENDERED_FEATURES` (M5). Each is imported inside the function, and a rule that needs a module that is not installed is skipped with a warning of rule `rule_skipped`.
3. `spec`: only when a spec is given.

Every issue has `path` (a JSON pointer), `rule`, `message` (with the offending value) and `fix` (a field and a value that would pass, in the file's own units; every crop a fix suggests comes from `edl.snap_crop`). The report also carries `frames` and `duration_s` from `edl.layout` once stage 1 passes.

Rules stage:

| Rule | Severity | Fails when |
|---|---|---|
| `unique_ids` | error | two segments, two renditions or two overlays share an id |
| `source_exists` | error | a segment or cutaway names a source id that is not in `sources` |
| `asset_inside_roots` | error | a file reference resolves outside the allowed roots |
| `asset_exists` | error | a file reference names a file that is not there |
| `pack_declared` | error | a `pack:` path is used and the edit names no pack, or the pack is not found |
| `pack_asset_licensed` | error | a `pack:` file is not listed in the pack's `assets.json` with a license |
| `source_kind` | error | a clip names an image, or a still names a video |
| `sha256_matches` | error | a source's `sha256` differs from the file's fingerprint |
| `in_before_out` | error | a clip's `in` is not before its `out` |
| `span_inside_source` | error | `in` or `out` (or a cutaway's span) lies outside the source |
| `crop_inside_source` | error | a crop runs past the display frame |
| `crop_aspect` | error | a crop is not at the rendition's shape within 1 px |
| `keyframes_ordered` | error | speed or crop keyframe positions go backwards |
| `segment_zero_frames` | error | a segment snaps to zero frames |
| `voice_needs_unit_speed` | error | a clip asks for the voice bus at a speed other than 1 |
| `real_fps_low` | warning | source rate times slowest speed is under `spec.min_real_fps` (23.976) |
| `look_exists` | error | a segment or cutaway names a look that is not in `looks` |
| `look_options` | error | a look's filter has an option the filter does not take (`cutscene.core.looks.check_look`, M6) |
| `transition_target` | error | `into` names no segment; `end` on anything but a dip; a dissolve or spin into the first segment |
| `transition_needs_source` | error | a dissolve or spin lacks `duration / 2` of source beyond the in or out point |
| `transition_too_long` | error | a transition is longer than a segment it touches |
| `anchor_resolves` | error | an anchor names a cut, segment, beat or caption that does not exist (`edl.resolve_time`) |
| `time_order` | error | an overlay's `from` is not before its `to`, or a bed's `start` is not before its `end` |
| `overlay_on_canvas` | warning | an overlay lies outside the master canvas, or outside a rendition's window |
| `caption_order` | error | cues are out of order, overlap, or run past the end of the timeline |
| `caption_lines` | error | a cue needs more lines than the style allows (`cutscene.core.text.wrap_lines`, M6) |
| `caption_chars` | error | a line is longer than the style's characters per line |
| `caption_safe_area` | error | the caption block leaves the pack's safe area in some rendition |
| `caption_emphasis` | error | an emphasis phrase does not occur in its cue's text |
| `music_start_anchor` | error | `audio.music.start` is a beat anchor |
| `banned_words` | error | card, overlay or caption text holds a word from the pack's or the spec's banned list |
| `feature_not_rendered` | error | the edit uses a feature outside `RENDERED_FEATURES` |

Spec stage: `spec_fps`, `spec_renditions`, `spec_duration`, `spec_cuts_on_beat`, `spec_no_repeat_look`, `spec_min_sources`, `spec_ramp_share`, `spec_end_card` (errors) and `spec_loudness` (a warning when `audio.master` differs from the spec's target).

The `validate_edl` tool calls `validate` and returns the compact form: `ok`, the counts, at most `ISSUE_LIMIT` issues with errors first, `frames` and `duration_s`. When issues were cut it writes the full `ValidationReport` to namespace `validate` and returns its path.

`tests/fixtures/invalid/` holds at least 24 fixtures, one JSON file each:

```json
{"base": "talking_head", "note": "crop past the bottom edge",
 "change": [{"op": "replace", "path": "/video/2/crop", "value": [0, 100, 180, 320]}],
 "expect": [{"path": "/video/2/crop", "rule": "crop_inside_source"}]}
```

`base` is the name of an example under `examples/edl/`; `change` is a list of RFC 6902 operations (`add`, `replace`, `remove`); `expect` lists the pointer and rule of every error the change must produce. Tests: each fixture produces exactly its expected errors on the generated set; every rule in `RULES` has at least one fixture; the four examples validate with no errors; every `fix` that names a crop passes when applied; the `validate_edl` result for a valid edit is at most 60 tokens.

### M5 render: plan, video, encode, verify, receipt, provenance

Files: `core/render/__init__.py`, `core/render/plan.py`, `video.py`, `encode.py`, `verify.py`, `receipt.py`, `core/provenance.py`, `tests/core/test_render.py`, `tests/core/test_provenance.py`. Tool: `render`.

```python
# core/render/__init__.py
RENDERED_FEATURES: frozenset[str]
def render(edl: str | Mapping[str, Any] | Edl, out_dir: Path, *, config: Config, draft: bool = True,
           renditions: Sequence[str] | None = None, overwrite: bool = False, plan_only: bool = False,
           pack: PackBundle | None = None, name: str | None = None,
           progress: Callable[[float, float | None, str], None] | None = None,
           cancelled: Callable[[], bool] | None = None) -> RenderResult
def build_plan(edl: Edl, *, config: Config, draft: bool = False, renditions: Sequence[str] | None = None,
               pack: PackBundle | None = None, media: Mapping[str, MediaInfo] | None = None,
               beats: BeatGrid | None = None, out_dir: Path | None = None,
               name: str | None = None) -> RenderPlan
def reference_frame(receipt: Receipt, rendition: str, out_frame: int, *, config: Config,
                    source_frame: int | None = None, look: bool = True) -> np.ndarray
def render_segment_files(edl: Edl, out_dir: Path, *, config: Config, rendition: str | None = None,
                         pack: PackBundle | None = None) -> list[Path]
def ensure_proxy(path: Path, info: MediaInfo, config: Config) -> Path
def load_receipt(path: Path) -> Receipt

# core/provenance.py
def write_provenance(rows: Iterable[ProvenanceRow], path: Path) -> int      # rows written
def read_provenance(path: Path, *, rendition: str | None = None) -> Iterator[ProvenanceRow]
def count_rows(path: Path) -> dict[str, int]                               # rows per rendition
```

Stages of `render`: validate (M4's `validate`; any error raises `InvalidInput` with the issues in `details["issues"]`), plan, render each segment, compose overlays and captions, render the audio graph, encode each rendition, verify, write the receipt.

- Plan. `build_plan` resolves sources (`media_for_edl`), snaps every time with the helpers of section 4.9, fills `PlannedSegment` (frames, source frames, `min_real_fps`, audio bus, look, HDR route, `beat_offset_s`), `PlannedTransition`, `PlannedRendition` and `beats_s`, and writes `text`: one line per segment with its cut time, its offset from the nearest beat and its slowest real frame rate. `plan_only` writes `plan.json` and stops.
- Segments. Each clip renders through `frame_map` (frame selection only: `minterpolate`, `framerate` blending and any frame synthesis are never used), `effective_crop` per rendition, the look's filters from `cutscene.core.looks.look_filters` (M6), and scales to the rendition's size. Stills hold a photo with its pan. Cards come from `cutscene.core.text.render_card` (M6). Intermediates are FFV1 at the rendition's size; segments join on exact frame boundaries; each rendition is encoded once.
- HDR. A source whose transfer is HLG or PQ is converted to BT.709 SDR by the first route in `ff.capabilities().hdr_routes` (`zscale` with `tonemap`, `libplacebo`, `scale_vt`). With no route, `render` raises `ffmpeg.Unavailable` through `ff.require("hdr")`. The route goes into the plan and the receipt.
- Look order: the renderer crops, scales to the rendition size, then applies the look, so spatial filters (vignette, unsharp, gblur, noise) act on the framed picture; `reference_frame` uses the same order. Draft proxies have a short side of 960 px; an SDR source at or under that is read directly and `ensure_proxy` returns its path; HLG and PQ sources are always proxied with the HDR route baked in, and every proxy keeps every frame. Source frame k is the frame on screen at k / fps after the video stream's first timestamp. Spin: the outgoing picture turns from 0 to `degrees` (quadratic ease), the incoming from `-degrees` to 0, each pushed in to cover the frame and blurred in proportion to its turn, crossing over the middle third (rows `blend`). Dip: before the cut the picture moves toward the color by (k+1)/(n+1), after it back by the mirror amount; a dip into the first segment or into `end` is one fade of `round(duration * fps)` frames; no frame is a pure color. Transforms of composite rows carry `op` (`dissolve`, `spin`, `dip`, `cutaway`, `place`, `graphic`) and `parts`; leaf rows have no `op`.
- Overlays and captions. For each rendition `render` calls `cutscene.core.overlays.build_layers` (M6) and composites what it returns: cutaways first (rendered through the same clip pipeline at the placed size), then graphics in list order, each on for frames `start_frame` to `end_frame - 1` with its opacity and fades. Captions are last in the list and so on top.
- Audio. `render` calls `cutscene.core.audio.render_audio` (M7) once and muxes `AudioResult.mix` into every rendition as AAC at 48 kHz.
- Encode. Final: H.264 High, yuv420p, BT.709 tags (every encode ends its filter chain with `setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv`, because ffmpeg 8 takes the stream tags from the frames), `+faststart`, `-map_metadata -1`, `ff.bitexact_output_args(threads=4)`, CRF 16, preset medium. Draft: half the rendition's size rounded to even, from 960 px proxies (`ensure_proxy`, namespace `proxy`), preset ultrafast (Constrained Baseline), CRF 30, into `<out_dir>/draft/`. Finals encode to `<name>.partial.mp4` and are renamed when the encoder exits cleanly; the receipt is written before a `Contradiction` is raised. `render_segment_files` works on three segments at a time. Error code `source_too_short`; a missing sibling module raises `Unavailable` with `feature` set to the module's last name.
- Verify. Each output is probed and fully decoded (`ff.count_frames`, `ff.framemd5_sha256`), its frame count is compared with its provenance rows and with the plan, its audio length with its video length, and its loudness and true peak are measured with `measure_loudness` (M3). Anything that disagrees raises `Contradiction` with the `RenderResult` as `result` and the `Verification` as `verified`.
- Receipt. `receipt.json` is a `Receipt`: the edit's sha256, every source's fingerprint and frame count, the ffmpeg version and configuration hash, the machine's OS build and chip, encode settings, routes, the plan, the transforms table, every placed graphic, the outputs with their digests, the stems, timings and warnings.
- Provenance. One row per output frame per rendition. `kind` is `clip`, `still`, `card`, `graphic` or `blend`. A dissolve frame is a `blend` that lists the outgoing source frame first. A frame fully covered by an opaque cutaway is a `clip` row for the cutaway's source; a partly covered one is a `blend`. Logos, captions and text are not sources; they are in `Receipt.graphics`. `transform_id` is `t` plus 7 hex characters of the sha256 of the transform's canonical JSON, and `Receipt.transforms[transform_id]` holds `{crop, scale, zoom, look, route, rotation}`.
- `reference_frame` returns the picture the plan puts at `out_frame` of a rendition with no overlays or captions, as an RGB array at the rendered size. With `source_frame` it applies the same transform to that source frame, and with `look=False` it leaves the grade off. M8's provenance check compares the delivered frame with `reference_frame(..., source_frame=k)` for the listed frame and its neighbors.
- `render_segment_files` writes each storyline segment as its own H.264 file with its audio, named `NN_<segment id>.mp4`. C3's CapCut handoff uses it.
- Refusals: a final render onto existing outputs without `overwrite` raises `Refused(code="exists")`; an `out_dir` outside the output root raises `PathRefused`.
- The `render` tool maps `args.plan` to `plan_only`, passes `ctx.report` and `ctx.cancelled`, and returns `ToolResult(result=RenderOutput(...), verified=<Verification as a dict>, receipt=<path>, warnings=...)`. `RenderOutput.cuts` is the number of segments minus one; `on_beat` and `off_beat` come from `beat_offset_s` against the spec's tolerance (70 ms when no spec is known) and are left out without a beat grid; `slow` lists segments under 23.976 real frames per second.

Tests: the four examples render as drafts on the generated set, and `talking_head` as a draft returns in under 30 s; a final render of `lineup` has provenance rows equal to decoded frames for every rendition, and for 10 sampled `clip` rows the frame id read from the output (`synth.read_frame_id`) equals the row's `source_frame` (sample `clip` rows only: frames inside a spin or a dissolve, and panned stills, do not carry an upright centered code; where a crop moves the code off center, crop the output around `synth.code_box` mapped through the transform first); slow motion at 0.25x on the 120 fps clip shows 60 distinct source frames in 60 output frames; two final renders of one edit give identical `framemd5_sha256` on the CPU route; a second final render without `overwrite` is refused; an output truncated on disk before verification raises `Contradiction`; the `render` result is at most 300 tokens; `RENDERED_FEATURES` equals `set(edl.FEATURES)` or the missing names are reported to the foundation owner.

### M6 text, captions, overlays, looks

Files: `core/text.py`, `core/captions.py`, `core/overlays.py`, `core/looks.py`, `tests/core/test_text.py`, `test_captions.py`, `test_overlays.py`, `test_looks.py`. No tool.

```python
# core/text.py
def resolve_style(ref: str | None, pack: PackBundle | None) -> PackCaptions
def wrap_lines(text: str, max_chars: int, max_lines: int) -> list[str]     # may return more than max_lines; callers check
def render_text(text: str, style: PackCaptions, *, pack: PackBundle | None, config: Config, scale: float,
                box_width: int, align: Literal["left", "center", "right"] = "center",
                emphasis: Sequence[str] = (), out: Path) -> RenderedText   # .png .width .height .lines .renderer
def render_card(seg: CardSegment, *, timeline: Timeline, pack: PackBundle | None, config: Config,
                out: Path) -> Path
def render_html(template: Path, values: Mapping[str, str], *, width: int, height: int, out: Path,
                config: Config, transparent: bool = True) -> Path

# core/captions.py
def cue_frames(cue: Cue, fps: Fraction, total_frames: int) -> tuple[int, int]   # [start, end) on the grid
def caption_graphics(edl: Edl, plan: RenderPlan, rendition: PlannedRendition, *, config: Config,
                     pack: PackBundle | None, work_dir: Path) -> list[PlacedGraphic]

# core/overlays.py
def build_layers(edl: Edl, plan: RenderPlan, rendition: PlannedRendition, *, config: Config,
                 pack: PackBundle | None, media: Mapping[str, MediaInfo], work_dir: Path) -> OverlayLayers

# core/looks.py
LOOK_OPTIONS: dict[str, frozenset[str]]          # the option names each allowlisted filter takes
def check_look(look: Look) -> list[tuple[str, str]]   # (pointer relative to the look, problem); [] when fine
def look_filters(look: Look, *, config: Config, pack: PackBundle | None) -> list[str]
def apply_look(image: "PIL.Image.Image", look: Look, *, config: Config, pack: PackBundle | None) -> "PIL.Image.Image"
def lab_patch(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float]
def delta_e2000(lab_a: tuple[float, float, float], lab_b: tuple[float, float, float]) -> float
```

- Text never goes through `drawtext`. `render_text` draws with Pillow from the style's font (a pack font file, else Pillow's built-in face through `ImageFont.load_default(size=...)`), applies the style's case, wraps with `wrap_lines`, draws emphasis phrases in the emphasis color and an optional plate, and writes an RGBA PNG exactly as large as the text block. `scale` is `GraphicsMap.scale` times the pack's canvas factor (`PackBundle.scale_for(timeline.width)`). When the style has a `template`, the text is drawn by `render_html` instead, and `RenderedText.renderer` says `chrome`. Text without a plate gets a fixed soft shadow (the ground color at 60% opacity, offset down by 4% of the text size, blurred by 10% of it); `PackCaptions` has no shadow field. Characters the font cannot draw: en and em dashes and the minus sign are drawn as a hyphen, every other one is listed in `RenderedText.missing_glyphs` (at most 8) and becomes a warning. `render_html` drives headless Chrome over the DevTools protocol on a pipe with scripts disabled and every network URL blocked; it needs a POSIX system and raises `Unavailable(feature="chrome")` elsewhere. Template placeholders: captions get `{{text}}`, `{{html}}`, `{{size_px}}`, `{{ink}}`, `{{accent}}`, `{{ground}}`, `{{align}}`, `{{max_width_px}}`; cards get `{{text}}`, `{{sub}}`, `{{ink}}`, `{{ground}}`, `{{accent}}`, `{{width}}`, `{{height}}`.
- `render_html` screenshots an HTML file with headless Chrome (`doctor.find_chrome`), a throwaway profile in a private temporary folder (section 5) and no network access, filling `{{name}}` placeholders with HTML-escaped values. Without Chrome it raises `Unavailable(feature="chrome")`.
- `render_card` draws a full-frame card at master size: the template when the card has one, else `text` and `sub` centered on the ground color. Colors default to the pack's `ink` and `ground`, else white on the timeline's background.
- `caption_graphics` turns each cue into one `PlacedGraphic` (role `caption`) placed with `graphics_map`, centered horizontally on the middle of the pack's safe area where the rendition shows it (M4's `caption_safe_area` uses the same center) and vertically on the style's `center_y`, on for `cue_frames`. One cue list feeds this and the SRT export, so they match by construction. `captions.burn_in: false` returns an empty list.
- `build_layers` resolves every overlay's `from` and `to` with `edl.resolve_time` (beats from `plan.beats_s`, cue starts from the captions), snaps them to frames, and returns image and text overlays as `PlacedGraphic` in list order, cutaways as `PlacedCutaway` (crop from `effective_crop` at the placed shape), and the captions last. An image overlay keeps its shape when only `w` is given. Positions are whole rendition pixels.
- Looks. `look_filters` returns ffmpeg filter strings in order: `lut3d=file=<resolved .cube>:interp=tetrahedral` when the look has a LUT, then one string per filter. It refuses (raises `Refused(code="look_not_allowed")`) a filter outside `LOOK_FILTERS`, an option outside `LOOK_OPTIONS`, and a LUT that is not a `.cube` file inside the pack or the roots. `check_look` gives M4 the same test without raising. `apply_look` grades a still through the same filters (P1 uses it), and `lab_patch` with `delta_e2000` (CIEDE2000) serve M8's `looks_consistent` and P1's spread check.

Tests: a caption renders to a PNG whose size matches `RenderedText`; wrapping at 30 characters and 2 lines; emphasis pixels carry the accent color; the same cue placed on the 9x16 and 4x5 renditions of `talking_head` lands at the mapped position; `build_layers` on `talking_head_pack` returns the logo for every frame and four caption graphics with the right frame ranges; a look with `movie` or an unknown option is refused; `delta_e2000` matches three published reference pairs within 0.01; `render_html` renders the example pack's card template (marked `needs_chrome`).

### M7 audio

Files: `core/audio.py`, `tests/core/test_audio.py`. No tool.

```python
def render_audio(edl: Edl, plan: RenderPlan, *, config: Config, pack: PackBundle | None,
                 media: Mapping[str, MediaInfo], work_dir: Path, out_dir: Path,
                 cutaways: Sequence[PlacedCutaway] = (), draft: bool = False) -> AudioResult
```

- One continuous graph over the timeline. Every stem and the mix are 48 kHz stereo WAV and exactly `round(plan.total_frames * 48000 / fps)` samples long. Encoded AAC is never concatenated.
- Voice bus: the sound of every clip whose `clip_audio_bus` is `voice`, placed at its segment's start, or `audio.voice.file` from `in` at `start`. Chain, in order and each switchable by its `VoiceBus` field: per clip `adeclip`, a crest rebuild of the flat tops M3's `flat_top_runs` reports (a cubic through each crest's flanks), `highpass` at `highpass_hz`, `afftdn` at `denoise_db`, then levels matched across clips to `audio.master.lufs` (`match_levels`) plus the clip's `gain_db`; after the crossfades, the bus `acompressor` and bus `gain_db`. Ducking is keyed from M3's `speech_regions` and measured with `short_term_rms`, so the music's 90th percentile window sits `depth_db` under the voice's median window per phrase. The mix WAV is held at `master.true_peak_db - 0.5` so the AAC encode still meets the ceiling. Stems are 32-bit float WAV, `mix.wav` 24-bit PCM; `draft` does not change the sound. A target with no room under the ceiling raises `ToolError(code="master_unreachable")`. At every cut the two sides crossfade over `crossfade_ms`, using source beyond the in and out points where it exists.
- Ambience bus: clips and cutaways routed to `ambience` and every `AmbienceBed`, looped when asked, with fades.
- Music bus: `audio.music` from `in`, placed at `start`, ducked by the voice with `sidechaincompress` so the bed sits `duck.depth_db` under active speech, with `attack_ms` and `release_ms`.
- SFX bus: each `SfxEvent` placed so its hit point (`hit_s`, else the pack manifest's, else 0) lands on `at`, at `gain_db` (else the pack manifest's `start_gain_db`, else -6).
- Master: two-pass `loudnorm` in linear mode to `master.lufs`, with the second pass's range target set to the larger of the measured range and 7. The renderer reads `normalization_type` from the second pass and raises `ToolError(code="loudnorm_not_linear")` when it is not `linear`. When the gain would push true peak past `master.true_peak_db`, a true-peak limiter on 4x oversampled audio runs before the second pass and `AudioResult.limiter` is true. `aresample=48000` follows loudnorm.
- Stems for checks: `stems/voice.wav`, `ambience.wav`, `music.wav` (after ducking), `sfx.wav` and `mix.wav` in `out_dir`, each with its sha256 in `StemOutput`. An edit with no sound on a bus gets a silent stem marked `silent`.
- `AudioResult.loudness` is `measure_loudness(mix)` (M3).

Tests: the mix of `talking_head` measures -14 LUFS within 0.5 LU and at or under -1.0 dBTP, `normalization` is `linear`, and its length matches the plan to the sample; during speech the music stem sits at least 10 dB under the voice stem; a join between two voice clips shows no high-band spike (`high_band_energy`) above the level 50 ms either side by more than 12 dB; the silent clip on the voice bus gives a silent voice stem and no error; an SFX with `hit_s` lands its peak within 5 ms of its anchor; changing only `audio.music.gain_db` leaves the voice stem's sha256 unchanged.

### M8 checks

Files: `core/checks/__init__.py`, `core/checks/base.py`, `core/checks/delivery.py`, `core/checks/content.py`, `core/checks/brief.py`, `core/checks/style.py`, `core/checks/sets.py`, `core/checks/sets/house-1.toml`, `core/checks/sets/social-1.toml`, `tests/core/test_checks_delivery.py`, `test_checks_content.py`, `test_checks_sets.py`. Tool: `run_checks`.

```python
# core/checks/base.py
@dataclass(frozen=True)
class CheckContext:
    config: Config
    out_dir: Path | None                  # the folder that holds receipt.json, when cutscene rendered
    files: dict[str, Path]                # rendition id -> delivered file ("file1", "file2" ... when given as files)
    spec: Spec
    receipt: Receipt | None
    edl: Edl | None                       # out_dir/edl.json, else None
    pack: PackBundle | None
    media: Mapping[str, MediaInfo]        # media_for_edl(edl), empty without an edl
    transcripts: Mapping[str, Transcript] # source id -> transcript, for voice sources that have one
    task: Task | None

CheckFn = Callable[[CheckContext, CheckSetEntry], list[CheckResult]]

@dataclass(frozen=True)
class CheckInfo:
    name: str
    layer: Literal["delivery", "content", "brief", "style"]
    version: int
    needs: frozenset[str]                 # any of "receipt", "edl", "transcript", "stems", "beats", "pack"
    per_rendition: bool
    fn: CheckFn

# core/checks/__init__.py
CHECKS: dict[str, CheckInfo]              # every name in cutscene.schemas.checks.CHECK_NAMES
def run_checks(target: Path | Sequence[Path], *, config: Config, spec: Spec | None = None,
               task: Task | None = None, check_set: CheckSet | None = None,
               pack: PackBundle | None = None,
               progress: Callable[[float, float | None, str], None] | None = None,
               cancelled: Callable[[], bool] | None = None, write: bool = True) -> CheckReport
def house_check_set(spec: Spec) -> CheckSet   # the format turns checks on; a set spec field always does; house defaults sit as params in house-1.toml and apply only where the spec is unset
def load_check_set(label: str) -> CheckSet            # "house@1", "social@1"; NotFound otherwise
def check_set_for(task: Task | None, spec: Spec, pack: PackBundle | None = None) -> CheckSet
def style_entries(pack: PackBundle) -> list[CheckSetEntry]
def to_outcomes(report: CheckReport) -> list[CheckOutcome]   # what a results/1 record stores
```

- `target` is a folder that holds `receipt.json` (cutscene rendered it) or one or more video files (the agent rendered them). With a folder, `run_checks` reads `receipt.json` (`cutscene.core.render.load_receipt`), `edl.json` (`edl.load_edl`), `provenance.csv` and `stems/`. With files there is no receipt: every check whose `needs` holds `receipt`, `edl` or `stems` is reported as skipped with `hard: false` and the detail "no receipt: these files were not rendered by cutscene", and `edl_matches_render` uses the agent tolerance below. When the files' folder holds an `edl.json`, checks that need only the edit list run (`edl_matches_render` with the agent tolerance and cut times from `scdet`); checks that need the receipt or stems are skipped soft. `speech_at_start` on files measures the delivered mix (speech band, floor 15 dB under the loud 20 ms frames) as a soft result. Soft skips that share a reason fold into one problem. A file probe cannot read raises `InvalidInput(code="not_media")` once.
- Order of precedence for the set: the `check_set` argument, else `task.check_set`, else `house_check_set(spec)`. `check_set_for` adds `style_entries(pack)` when a pack is given. `CheckReport.check_set` is `set.label()` and `check_set_sha256` is `cutscene.schemas.task.check_set_sha256(set, spec)`.
- A revision task (`task.base` set) inherits its base task's set in full. `check_set_for` raises `InvalidInput(code="check_set_loosened")` when the revision's set leaves out a check of the base set or loosens one of its thresholds.
- Thresholds come from the spec fields of section 4.10 (`lufs`, `lufs_tolerance`, `true_peak_max_db`, `max_black_s`, `max_freeze_s`, `beat_tolerance_s`, `cuts_on_beat_min`, `speech_at_start_max_s`, `word_edge_clearance_s`, `caption_coverage_min`, `caption_sync_max_s`, `logo_min_share`, `logo_tolerance_px`, `music_under_voice_min_db`, `must_say`, `names_spelled`, `end_card`, `require_report`), overridden by a `CheckSetEntry.params` key of the same name. A check whose spec field is `None` is not in the house set.
- Transcripts. For every source on the voice bus, `run_checks` calls `cutscene.core.transcribe.cached_transcript(path, config)` (M2). When none is cached it calls `transcribe_file(path, config=config)`; if that raises `Unavailable`, every check that needs a transcript is skipped with that message and stays hard, so the run does not pass on a check that did not run.
- Timing checks state their instrument. `speech_at_start`, `caption_sync` and `cuts_between_words` take word edges and onsets from `cutscene.core.loudness.speech_regions` (M3) on the voice stem, fill `CheckResult.instrument` with `"energy gate on 20 ms frames"` and `instrument_error_s` with the error M3's docstring states, and never use a tolerance tighter than that error.
- Each check writes one `CheckResult` per rendition when `per_rendition` is true, else one. `measured` and `wanted` are a number, a short string or a small object; `detail` is one sentence with both values and their units.
- `write=True` writes `checks.json` (`CheckReport.to_json()`) beside the receipt, or into the output root's `checks/<cache_key(files)>/` for files. `run_checks` never writes anywhere else.
- Errors: a folder with neither `receipt.json` nor a video raises `NotFound`; a path outside the roots raises `PathRefused`; a check that crashes becomes a failed `CheckResult` with `detail` "check crashed: <exception class>" and the traceback in the log, and the other checks still run.

How each launch check measures (thresholds from the spec):

| Check | Needs | Measures |
|---|---|---|
| `container`, `size`, `fps`, `color_tags`, `faststart`, `audio_format` | file | one ffprobe call per file (`cutscene.core.probe.probe_file`, plus `run_ffprobe_json` for atom order); `size` compares the display size with the spec rendition of the same id |
| `duration` | file | container duration against `duration_min_s` and `duration_max_s` |
| `loudness`, `true_peak` | file | `cutscene.core.loudness.measure_loudness` on the delivered file |
| `no_clipping` | file | `detect_clipping` on the delivered file: zero full-scale samples and zero flat-topped runs |
| `no_black`, `no_freeze` | file | ffmpeg `blackdetect` and `freezedetect` (`run_ffmpeg(quiet=False)`), spans inside cards, stills and declared dips subtracted using the plan when there is one |
| `provenance` | receipt | rows per rendition equal `count_frames`; `out_frame` runs 0 to n-1 without gaps; every `source_frame` is below the source's frame count; neighbor test on 10 frames sampled where the frame-to-frame difference inside a shot is largest (a frame counts only when the frame before it shows the same source, so a cut does not rank it): PSNR of the delivered frame against `cutscene.core.render.reference_frame(receipt, rendition, out_frame, source_frame=k, look=True)` for k from listed-2 to listed+2 (the delivered frame carries the grade, so the references do too; ungraded references put listed frames near 25 dB on a real lineup with a warm look), overlay and caption boxes from `Receipt.graphics` masked; the delivered frame must reach the floor against its listed frame (18 dB, 16 for a draft, lowered to the picture's own loss when the listed references are encoded at the receipt's settings, minus 6 dB, never under 10) and no neighbor may show it better (the rule of section 7, after the second review) |
| `edl_matches_render` | edl | duration and cut times against `edl.layout`: one frame when cutscene rendered; `max(0.75 s, 5%)` when the agent rendered (cut times from ffmpeg `scdet`) |
| `speech_at_start` | stems, transcript | first speech onset on `stems/voice.wav` within `speech_at_start_max_s` of 0 |
| `cuts_between_words` | edl, transcript | every cut at least `word_edge_clearance_s` from every word edge of `transcribe.timeline_words` |
| `caption_coverage`, `caption_sync`, `caption_layout` | edl, transcript | DESIGN.md section 5.9; `caption_layout` reuses `cutscene.core.text.wrap_lines` and the pack's limits. `caption_sync` moves a cue's first-word onset to a speech-region start on `stems/voice.wav` within 0.25 s only when the word follows a pause of at least 0.08 s and the region starts between the previous word's end and the word's own end; a word inside continuous speech keeps its transcript time, since the gate merges it with its neighbors |
| `logo_persistent` | pack (edl when present) | normalized cross-correlation of the edges inside the pack logo (its opaque pixels 2 px in from its outline, so the picture behind it does not count) at its placed size against frames sampled at 2 fps; share of samples matched within `logo_tolerance_px`. Without an edit list the pack canvas maps onto the file's frame |
| `music_under_voice` | stems | during voice regions, the 90th percentile over 0.4 s windows (each placed at its center, as `short_term_rms` defines it) of `short_term_rms(music) - short_term_rms(voice)` at most minus `music_under_voice_min_db` |
| `joins_clean` | receipt, stems | `high_band_energy` on `mix.wav` 5 ms each side of every cut is at most 12 dB above its level 50 ms away; a rise the music or sfx stem carries at the cut (its own rise, or its level, within 6 dB of the mix's: stems are written before the master gain) or one 50 dB under the mix's loud level is not counted |
| `cuts_on_beat` | edl, beats | share of cuts within `beat_tolerance_s` of a beat of `edl.timeline_beats` |
| `looks_consistent` | receipt | `cutscene.core.looks.lab_patch` and `delta_e2000` per segment against the median; limit from `params.max_delta_e` (4.0 by default) |
| `originals_untouched` | receipt | `cutscene.core.probe.file_fingerprint` of every source equals `Receipt.sources[].sha256` |
| `must_say`, `names_spelled` | transcript | phrases in the output's timeline words, compared without case and punctuation; spellings in burned-in cue text |
| `end_card` | edl | the last storyline segment is a card |
| `renditions_present` | file | one delivered file per spec rendition |
| `report` | out_dir | when `require_report`, a non-empty `REPORT.md` in the folder |
| `style_<target>` | pack | the measured value (`cutscene.packs.derive.measure_edl_style` for edit targets, `measure_loudness` for audio targets) within the target's tolerance; hard only when the target says `hard` |

Check sets. `core/checks/sets/house-1.toml` holds the house set (DESIGN.md section 5.12 defaults). `social-1.toml` holds the comparison set ported from the earlier harness: 45 characters a caption line, 3.0 s freeze, 0.8 s black, 50 ms at word edges, -14 LUFS and -1.0 dBTP. A set file is `CheckSet` as TOML. A set, once released, never changes; a change is a new version file.

The `run_checks` tool resolves `out_dir` or `files`, loads the spec (`load_spec`), the task (`find_task` and `load_task`) and the pack (`cutscene.packs.load.load_pack`), calls `run_checks`, and returns `RunChecksOutput`: the counts, `check_set`, at most `LINE_LIMIT` problems (failed hard checks first, then skipped, then soft) and `report`. Passed checks are only in `checks.json`.

Tests: on a final render of `talking_head` (made with M5's `render`) every delivery check passes; a file re-encoded at -9 LUFS fails `loudness` with `measured` near -9; a sine with a 30-sample flat top at -4.9 dBFS fails `no_clipping`; an edit with 2 s of black fails `no_black`; a provenance file with two rows swapped fails `provenance` and the true one passes; files given without a receipt skip the receipt checks as soft and still pass delivery; a revision set that drops `loudness` raises `check_set_loosened`; `house_check_set` for a `talking_head` spec holds the speech and caption checks and no beat check, and for a `lineup` spec the reverse; the `run_checks` result for a passing render is at most 120 tokens; `CHECKS` has an entry for every name in `CHECK_NAMES`.

### M9 cost

Files: `cost/__init__.py`, `cost/prices.py`, `cost/usage.py`, `cost/ledger.py`, `cost/estimate.py`, `prices/2026-11-23.json`, `tests/cost/test_prices.py`, `test_usage.py`, `test_ledger.py`, `test_estimate.py`, and transcript fixtures under `tests/cost/fixtures/` written by hand (short, synthetic, no real session text). Tool: `estimate_cost`. Commands: `prices show`, `prices update`.

```python
# cost/prices.py
def list_snapshots() -> list[str]                                    # ids in data_dir("prices"), oldest first
def load_snapshot(snapshot_id: str | None = None) -> PriceSnapshot  # newest when None; NotFound
def price(tokens: TokenCounts, model: str, snapshot: PriceSnapshot, *,
          request_input_tokens: Sequence[int] | None = None) -> CostBreakdown

# cost/usage.py
def parse_claude_code(path: Path, *, model: str | None = None, stderr_text: str = "") -> Usage
def parse_codex(path: Path, *, model: str | None = None, stderr_text: str = "") -> Usage
def parse_transcript(path: Path, harness: Literal["claude-code", "codex"], *, model: str | None = None,
                     exit_code: int | None = None, stderr_text: str = "") -> Usage
def classify_outage(texts: Sequence[str], *, now: float | None = None) -> Outage | None

# cost/ledger.py
def apply_usage(record: RunRecord, usage: Usage, snapshot: PriceSnapshot) -> RunRecord   # a copy
class CostRow(Model):
    key: dict[str, str]                   # the grouping fields and their values
    attempts: int; scored: int; passed: int; outages: int
    tokens: TokenCounts                   # summed over non-outage attempts
    tokens_per_passing_edit: float | None # None with no passing edit
    list_usd: float | None                # None when any attempt is unpriced
    usd_per_passing_edit: float | None
    outage_usd: float | None
    minutes_per_passing_edit: float | None
    plan_share_pct: float | None          # mean over attempts that have it
    def usd_text(self) -> str             # "$12.61", "n/a (0 of 3)" or "n/a (unpriced)"
def cost_rows(records: Iterable[RunRecord], *,
              by: Sequence[str] = ("family", "task", "model", "variant", "profile")) -> list[CostRow]

# cost/estimate.py
REFERENCE_JOBS: tuple[ReferenceJob, ...]  # the three reference jobs of DESIGN.md section 10.3, described generically
def features_for(*, task: Task | None = None, edl: Edl | None = None, config: Config,
                 variant: str = "guided", profile: Profile = DEFAULT_PROFILE,
                 mcp: bool = False) -> EstimateFeatures
def estimate(model: str, *, harness: str = "claude-code", features: EstimateFeatures,
             history: Sequence[RunRecord] = (), snapshot: PriceSnapshot | None = None,
             cap_usd: float | None = None) -> Estimate
def calibration(records: Sequence[RunRecord]) -> Calibration   # .n .mdape .mdape_usd .in_range .p90_coverage .p90_n
def relevant_history(records: Sequence[RunRecord], *, family: str | None = None, harness: str | None = None) -> list[RunRecord]
```

- `estimate` uses the history it is given; the caller filters it to the task's family with `relevant_history` (the `estimate_cost` tool does). The fit reads each record's features from `record.extra["features"]` (an `EstimateFeatures` dump, which B1 stores on every record) and falls back to what the record shows. `parse_claude_code` also reads Claude Code's own session logs (no `result` event: turns are distinct message ids, duration is the timestamp span). `parse_codex` reads cumulative `token_count` events when present, else sums `turn.completed` usage; without a rollout file (`--ephemeral`) Codex runs have no plan share and are priced at the short-context tier. `Usage.by_model` holds per-model token counts summed from the messages, fast mode keyed `<model> (fast)` and unpriced. OpenAI long-context cache writes are priced at the short-context rate, since no long-context rate is published.

- Prices. `prices/2026-11-23.json` is a `PriceSnapshot` with every row of DESIGN.md section 10.1, each with `source_url`, `read_on` and the long-context tier where one exists. A model with any needed price missing gives `CostBreakdown(priced=False)` and every dollar field `None`. Cache writes are always priced: by lifetime when the counts are split, else at the short lifetime with that assumption listed in `assumptions`. With `request_input_tokens`, each request is priced at its own tier and `per_request` is true; otherwise the short-context tier is used and an assumption says so.
- `prices show` prints the newest snapshot as a table. `prices update --from <file>` reads rows a person pasted (JSON or TOML in `PriceSnapshot` shape), validates them, merges them onto the newest earlier snapshot and writes `prices/<date>.json` (`--date YYYY-MM-DD`, default today; `--dir FOLDER`, resolved with `Config.resolve_write`, else `data_dir("prices")`); a different snapshot already holding the date is refused with `exists`. It never fetches a page. Old snapshots are never edited, because run records pin them.
- Usage. `parse_claude_code` reads Claude Code's `stream-json` transcript: assistant messages are summed once per message id, `cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens` become `cache_write_short` and `cache_write_long`, `cache_read_input_tokens` is `cache_read`, `input_tokens` is `input`, and the final `result` event gives `num_turns`, `total_cost_usd` (as `cli_cost_usd`), `duration_ms` and `duration_api_ms`. `parse_codex` reads `codex exec --json` events: the last cumulative `token_count` event gives the counts, `cached_input_tokens` is `cache_read` and is subtracted from `input_tokens` to give `input`, `reasoning_output_tokens` is `reasoning` with `reasoning_in_output=True`, and `rate_limits.primary.used_percent` at the first and last event gives `plan_used_percent_delta`. Tool calls are counted the same way for both: one per shell command, file edit or MCP call. Both port the earlier harness's parsers and keep its outage patterns; `classify_outage` matches only the CLI's own error text, never tool output.
- `apply_usage` copies tokens, turns, tool calls, permission denials, `cli_usd`, `list_usd`, `price_snapshot`, `priced_per_request`, the outage and `plan_share_pct` into a record. `plan_share_pct` is set only when the record's `extra["ran_alone"]` is true, because overlapping runs on one CLI share the window.
- Dollars per passing edit: list-price spend on every non-outage attempt in a cell, failed attempts included, divided by passing edits. Tokens per passing edit is defined the same way. Outage spend is its own number.
- Estimate. With no finished run of the model on the task's family, `basis="reference_range"`: low and high of `REFERENCE_JOBS` scaled by input tokens per output second, `mid` and `tokens` `None`, and `label` "range from 3 reference jobs (min, max), not a forecast". With history, the fit pools models (shared slopes, one intercept per model) over the features and returns `basis="fitted"` with the median and the observed minimum and maximum. With 20 or more finished runs it adds `P90` from split-conformal residuals and `basis="fitted_p90"`. `over_cap` is true when `list_usd.high` exceeds `cap_usd`. The profile is a feature: `token_min` and `token_max` runs are fitted with their own intercept.
- The `estimate_cost` tool builds features from `task` (through `find_task` and `load_task`) or `edl`, reads history with `cutscene.bench.results.find_ledgers(ctx.config)` and `load_results` (S1, imported inside the function; no history when S1 is absent), and returns the `Estimate`. Neither `task` nor `edl` raises `InvalidInput`.

Tests: the worked example of DESIGN.md section 10.2 prices to $12.61 from its token counts (34,520,454 cache read, 435,237 short cache write, 256 input, 176,597 output at Opus 5.5 rates) and to $10.44 with the cache-write line removed; an unknown model gives `n/a` and never 0; a Claude Code fixture with a repeated message id counts it once; a Codex fixture gives `reasoning_in_output` true and a total that does not count reasoning twice; a usage-limit line is an `Outage` with `resets_at`, and the same words inside a tool result are not; dollars per passing edit for 1 pass in 3 attempts at $2 each is $6; zero passes prints `n/a (0 of 3)`; the estimate with no history is a `reference_range` whose label says it is not a forecast; with 19 runs there is no `p90` and with 20 there is; the `estimate_cost` result is at most 250 tokens.

### M10 packs

Files: `packs/__init__.py`, `packs/load.py`, `packs/brief.py`, `packs/importer.py`, `packs/derive.py`, the top-level `packs/example-studio/` (every file in it), `tests/packs/test_load.py`, `test_brief.py`, `test_derive.py`, `test_importer.py`. Tool: `load_context`. Commands: `pack brief`, `pack import`, `pack check`.

```python
# packs/load.py
def find_pack(name: str, config: Config) -> Path                    # NotFound naming the folders searched
def load_pack(name_or_path: str | Path, config: Config) -> PackBundle   # InvalidInput with details["issues"]
def pack_for(doc: Edl | Post, config: Config) -> PackBundle | None  # the pack doc.pack names; None when it names none
def check_pack(bundle: PackBundle) -> list[Issue]                   # every file in assets.json exists, matches its sha256 and has a license

# packs/brief.py
class Brief(Model):
    pack: str                             # name@version
    text: str                             # the Markdown section
    tokens: int                           # estimate_tokens(text)
    truncated: bool
    targets: list[StyleTarget]
    assets: list[AssetEntry]              # with roles; licenses in the detail file
    reference_frames: list[str]           # 2 or 3 paths
    corrections: list[str]                # from past notes/1, newest first, at most 8
def render_brief(pack: PackBundle, *, task: Task | None = None, budget_tokens: int = 1500,
                 profile: Profile = DEFAULT_PROFILE) -> Brief
def write_context(brief: Brief, config: Config) -> Path             # context/1 in namespace "context"

# packs/derive.py
def measure_edl_style(edl: Edl, *, beats: Sequence[float] | None = None,
                      words: Sequence[TimelineWord] | None = None) -> dict[str, float]
def derive_style(edls: Sequence[Edl], *, renders: Sequence[LoudnessReport] = (),
                 sources: Sequence[StyleSource] = ()) -> StyleTargets
def merge_style(existing: StyleTargets, new: StyleTargets) -> StyleTargets

# packs/importer.py
def import_timeline(pack: str | Path, file: Path, kind: Literal["otio", "fcpxml", "capcut", "srt", "render"],
                    *, config: Config, write: bool = True) -> StyleTargets
```

- `find_pack` looks in `config.pack_search_dirs()` for a folder of that name holding `pack.toml`; a path to such a folder also works. `load_pack` reads `pack.toml` (`Pack`), `style.json` (`StyleTargets`, empty when absent), `assets.json` (`AssetManifest`), `rules.md` and every `notes/*.json` (`Notes`), and returns a `PackBundle` whose `root` is the real path.
- Every `pack:` reference goes through `PackBundle.resolve` (from `resolve_asset`); nothing in this module resolves paths another way.
- `render_brief` writes, in order: the rules in plain words (from `pack.toml` and `rules.md`), the style targets with units and tolerances, the assets with their roles, two or three reference frame paths, and the corrections from past notes. The `profile` adds one line that tells the agent what to spend: `quality_max` "Make the best cut; spend what that takes", `token_min` "Use the fewest calls and looks that still pass the checks", `token_max` "Use the whole budget: more looks, more passes, more review". The text is cut to `budget_tokens` with `cutscene.tokens.truncate_to_tokens`, and a cut brief says so in its last line. Same inputs give the same bytes.
- `measure_edl_style` measures from an edit list alone every `STYLE_TARGETS` name it can: shot lengths, cuts per minute, speed and slow-motion share, dissolve share and transition length, end-card length, punch-in median (`zoom`), first word time (with `words`, from M2's `timeline_words`), caption characters per line, cue length and coverage (coverage with `words`), cuts on beat (with `beats`, from `edl.timeline_beats`). A target it cannot measure is left out of the result, never set to 0. M8's `style_<target>` checks and R1's `style_match` (when an edit list is at hand) call it, so a target means the same thing everywhere.
- `import_timeline` turns a past timeline into an `Edl` with the connector readers and measures it: `.otio` through `cutscene.connectors.otio.read_otio`, FCP 7 XML through `cutscene.connectors.fcpxml.read_fcpxml`, a CapCut draft folder through `cutscene.connectors.capcut.read_draft`, SRT through `cutscene.connectors.srt.parse_srt` (caption targets only), and a rendered file through `measure_loudness` (audio targets only). Each reader is imported inside the function; a missing extra raises `Unavailable` with its install command. With `write`, the targets merge into the pack's `style.json`, each with the count of edits behind it (`StyleTarget.n`).
- The `load_context` tool loads the pack, renders the brief within `budget_tokens`, writes `context/1` and returns `LoadContextOutput`. An unknown pack raises `NotFound`; a pack whose `assets.json` disagrees with its files raises `InvalidInput` with the issues.
- `packs/example-studio/` is a synthetic studio: `pack.toml` as in DESIGN.md section 9 with the colors there, `rules.md`, `assets.json`, `style.json`, `logos/bug.png` (drawn by a script, under 20 KB), `looks/warm.cube` (a 17-point LUT as text), `templates/card-9x16.html` and `templates/card.html`, `captions/plate.json`, `sfx/tick.wav` (a generated 50 ms tone, under 20 KB), `sfx/room_tone.wav`, `sfx/whoosh.wav` and `sfx/pop.wav` (the files `examples/edl/talking_head_pack.json` names), three drawn reference frames under `references/` and `notes/` with one example `notes/1` file. `src/cutscene/packs/example.py` regenerates every non-text file from fixed seeds, and a test compares the rebuild with the committed files. `assets.json` lists asset files only, not `pack.toml`, `style.json`, `rules.md` or `assets.json` itself. Fonts: a font file ships only under the SIL Open Font License with its license file beside it; otherwise the pack names no font and text falls back to Pillow's built-in face. Every file is listed in `assets.json` with its sha256 and license (`MIT, part of cutscene` for the files cutscene made). No real brand, person or client appears.

Tests: `example-studio` loads and `check_pack` returns no issues; a changed byte in a pack file gives a `sha256` issue; the brief for `example-studio` with the `talking_head` task fits 1,500 tokens, is identical on two calls, and holds the line for each profile; a 300-token budget cuts at a line break and marks it; `measure_edl_style` on `examples/edl/lineup.json` gives the shot lengths and cut count that `edl.layout` implies; `derive_style` over two edits gives `n=2` on each target; the `load_context` result is at most `budget_tokens + 200` tokens.

## 7. Wave 1b

### C1 connectors: dispatcher, SRT and VTT, OpenTimelineIO, Final Cut Pro 7 XML

Files: `connectors/__init__.py`, `connectors/srt.py`, `connectors/otio.py`, `connectors/fcpxml.py`, `tests/connectors/test_export.py`, `test_srt.py`, `test_otio.py`, `test_fcpxml.py`, `tests/connectors/fixtures/` (an FCP 7 XML file written by hand for the import test). Tool: `export`.

```python
# connectors/__init__.py
def export(edl: str | Mapping[str, Any] | Edl, target: str, out_dir: Path, *, config: Config,
           pack: PackBundle | None = None, overwrite: bool = False,
           options: Mapping[str, Any] | None = None, name: str | None = None) -> ExportResult
def available_targets() -> dict[str, str]          # target -> "" when it works here, else why not

# every target module (srt, otio, fcpxml, capcut, remotion)
def planned_files(request: ExportRequest) -> list[Path]   # what export would write, before it writes
def export(request: ExportRequest) -> ExportResult

# connectors/srt.py
def cues_to_srt(cues: Sequence[Cue]) -> str
def cues_to_vtt(cues: Sequence[Cue]) -> str
def parse_srt(text: str) -> list[Cue]
def parse_vtt(text: str) -> list[Cue]

# connectors/otio.py
def to_otio(edl: Edl, media: Mapping[str, MediaInfo], *, config: Config, pack: PackBundle | None,
            url_style: Literal["path", "file_url"] = "path") -> Any          # an opentimelineio Timeline
def read_otio(path: Path, *, config: Config) -> Edl

# connectors/fcpxml.py
def to_fcp7_xml(edl: Edl, media: Mapping[str, MediaInfo], *, config: Config,
                pack: PackBundle | None) -> bytes
def read_fcpxml(path: Path, *, config: Config) -> Edl
```

- The dispatcher is the only entry point. It loads the edit (`load_edl`), validates it with M4's `validate` (errors raise `InvalidInput` with the issues), probes sources once (`media_for_edl`), checks `out_dir` with `config.resolve_write` and creates it, asks the target module for `planned_files` and raises `Refused(code="exists")` when any exists and `overwrite` is false, builds the `ExportRequest`, calls the target module's `export` (looked up in `EXPORT_TARGETS`, imported inside the function), writes `export.json`, and reads back: every listed file exists with its recorded sha256. A missing or changed file, or `round_trip.ok` false, raises `Contradiction` with the `ExportResult` as `result`.
- A target module may define `OPTIONS: dict[str, str]` (unknown option keys are then `invalid_input`) and `unavailable_reason() -> str` (a non-empty reason becomes `Unavailable` before any work). The shared plan, fidelity accounting, LUT baking and file records live in the private `connectors/_plan.py` (`build_plan`, `FidelityBuilder`, `fidelity_parts`, `fidelity_index`, `merge_lines`, `snapped_cues`, `exported_file`, `write_text`), which C2 and C3 call; `connectors/_importing.py` holds what `read_otio` and `read_fcpxml` share. Every planned file and `export.json` pass `config.resolve_write`, so a link planted in `out_dir` is refused. A second export into the same `out_dir` replaces `export.json`. Error codes: `no_cues`, `fcp_rate`. An edit naming a pack when `cutscene.packs.load` is missing raises `Unavailable(feature="packs")`. Looks are baked into a 33-point `.cube` beside the timeline for `otio` and `fcpxml`, leaving out `vignette`, `unsharp`, `noise` and `gblur`.
- A target whose extra is missing raises `Unavailable` with its install command (`pip install 'cutscene[otio]'` for `otio`; `fcpxml` needs no extra). `available_targets` reports the same thing without raising.
- Fidelity is computed, not written by hand: every part of the edit (each segment, each speed ramp, each crop and zoom, each look, each overlay, the captions, each audio bus) lands in exactly one of `kept`, `approximated` or `dropped`, with the segment ids in the line. The `export` tool's `kept` is the length of `Fidelity.kept`; its `approximated` and `dropped` are the lines, at most `LINE_LIMIT` each.
- Times. Every connector takes frame positions from `edl.layout` and source frames from `edl.snap_source_frame`; none rounds seconds on its own. Ramps become `edl.speed_pieces`. Media references are absolute real paths, or `file://` URLs when `options["url_style"]` is `file_url`.
- SRT and VTT: one file from `edl.captions.cues`, times on the timeline's frame grid written to the millisecond; emphasis becomes plain text (approximated); styling is dropped. Round trip: parse the file back and compare text and times within 1 ms.
- OpenTimelineIO: tracks V1 (storyline), V2 and up (overlays and cutaways, one track per overlay that overlaps another), A1 voice, A2 ambience, A3 music, A4 SFX; constant speed as `LinearTimeWarp`; markers for cuts that carry `reason`. Crop, zoom and position go into each clip's `metadata["cutscene"]` and a marker and are listed as dropped, because the OTIO core schema has no spatial transform. Looks are written beside the file as `.cube` files and listed as dropped with that location. Captions go to an SRT sidecar. Round trip: read back with opentimelineio, duration within 1 frame and every source range equal.
- FCP 7 XML (`xmeml` version 5) is written by cutscene with `xml.etree.ElementTree`, not by the OpenTimelineIO adapter, because the adapter does not carry crop. Each clip item gets in, out, start and end in frames, `rate` with `timebase` and `ntsc`, a Basic Motion filter (scale in percent, center in the sequence's normalized coordinates) and a Crop filter (left, right, top, bottom in percent of the source), and constant speed as a Time Remap filter. Crop and zoom are kept; looks, caption styling and mix automation are dropped. `read_fcpxml` imports a sequence into an `Edl` (clips, ranges, order, constant speed, crop and scale); a clip that names a file outside the roots raises `PathRefused`. Round trip: parse the written XML with `read_fcpxml` and compare segment count, ranges and crops.
- The `export` tool maps its input to `export`, with `options` passed through, and returns `ExportOutput`. `target="capcut"` and `target="remotion"` dispatch to C3 and C2.

Tests: SRT and VTT of `talking_head` parse back to the same cues; OTIO of `ramp` reads back with duration within one frame and lists the ramp as approximated and the crops as dropped; FCP 7 XML of `talking_head` reads back with the 4x5 crop override's values within one pixel; the hand-written fixture imports to an `Edl` that validates; an export onto existing files without `overwrite` is refused; a target whose extra is missing returns `unavailable` through `call_tool`; a file deleted between write and readback raises `Contradiction`; every part of `talking_head_pack` appears in exactly one fidelity list for every target; the `export` result is at most 350 tokens.

### C2 Remotion

Files: `connectors/remotion.py`, `connectors/remotion_template/` (`package.json`, `package-lock.json`, `tsconfig.json`, `src/index.ts`, `src/Root.tsx`, `src/Edit.tsx`, `README.md`), `tests/connectors/test_remotion.py`.

```python
REMOTION_VERSION: str                                   # one exact version, pinned in the template's package.json
def planned_files(request: ExportRequest) -> list[Path]
def export(request: ExportRequest) -> ExportResult
def edit_data(edl: Edl, media: Mapping[str, MediaInfo], *, config: Config) -> dict[str, Any]   # what src/edit.json holds
def verify_project(project: Path, *, timeout_s: float = 300.0) -> RoundTrip
```

- `export` copies the template into `<out_dir>/<name>_remotion/`, writes `src/edit.json` from `edit_data` and links each source into `public/` (a symbolic link, never a copy, to keep disk use flat). The template reads `edit.json`: a `Sequence` per segment with `OffthreadVideo` and its `startFrom` and `endAt`, `Img` for stills, a card component, `Audio` for music and SFX, captions as a component, constant speed as `playbackRate`, looks as CSS filters where one maps (else a note). Ramps become `speed_pieces`; mix automation is dropped.
- The template is TypeScript that cutscene ships as data; it contains no Remotion source code. The export's `notes` carry Remotion's license terms in one sentence and the pinned version.
- No network inside a call. `export` never runs `npm install`. Round trip: `edit.json` is read back and compared with the edit. The remotion target takes no options and runs nothing: `verify_project(project)` runs `npx remotion compositions` (argument list, no shell) and compares `durationInFrames`, but it runs the third-party code the project's `node_modules` holds, so no tool call reaches it; an operator calls it on a project they installed with `npm ci`. It refuses a `node_modules` or `node_modules/remotion` that is a link (code `link_in_the_way`) and reads `src/edit.json` without following a link; without node it raises `Unavailable(feature="node")`.

Tests: `edit_data` of `lineup` has one sequence per segment and a total `durationInFrames` equal to `layout(edl).total_frames`; the written project holds the pinned version; `verify_project` on a generated project (marked `needs_node` and `slow`, run only where `node_modules` was installed by the CI job); in the same optional job, 10 frames rendered by Remotion from the `lineup` project pass the neighbor test of DESIGN.md section 5.8, with frame ids read by `synth.read_frame_id` (DESIGN.md section 7). C2 reports the CI job it needs (node 20, `npm ci` in the generated project, `pytest -m needs_node`); the foundation owner adds it to `.github/workflows/ci.yml`.

### C3 CapCut

Files: `connectors/capcut.py`, `tests/connectors/test_capcut.py`.

```python
VERIFIED_VERSIONS: tuple[VerifiedCapcut, ...]           # (app version, platform, layout files) rows with a recorded manual import
def planned_files(request: ExportRequest) -> list[Path]
def export(request: ExportRequest) -> ExportResult
def read_draft(folder: Path, *, config: Config) -> Edl
```

- Default mode, `options["mode"] = "handoff"`: `cutscene.core.render.render_segment_files` (M5) writes each storyline segment as `NN_<segment id>.mp4`; `cutscene.connectors.srt.cues_to_srt` writes the captions; `cutlist.json` lists the files in order with their durations; `README.txt` says to drop the files onto the timeline in order and import the SRT. Round trip: probe each segment file and compare its duration with the plan within one frame.
- Draft mode, `options["mode"] = "draft"`, needs `options["experimental"] = true` (the CLI flag `--experimental-capcut` sets it) and `options["template"]`, a draft folder the user made in their own CapCut. Without the flag it raises `Refused(code="capcut_experimental")`. It refuses before writing anything: while CapCut runs (`pgrep -x CapCut`, an argument list) or a `.locked` file exists (`Refused(code="capcut_busy")`), unless the folder's layout and the app version match a row of `VERIFIED_VERSIONS` (`Refused(code="capcut_version_unverified")`, naming the versions that are verified), for a template with no clip (`InvalidInput(code="capcut_template_empty")`) and for existing output (`exists`). Then it backs the template up as `<out_dir>/<name>_capcut_template.zip` and converts seconds to microseconds, writes clips, ranges, order, constant speed, text and audio, and reads the draft back with `read_draft` to compare. The writer is clean-room code; it copies no code from another CapCut project.
- `read_draft` reads `draft_content.json`, or `draft_info.json` where a version writes that instead, into an `Edl` (clips, ranges, order, constant speed). M10's importer uses it.

Tests: the handoff of `talking_head` writes one file per segment with durations within one frame of the plan, an SRT and `cutlist.json`; draft mode without the flag is refused; draft mode with an unknown version is refused and the message names the verified versions; `read_draft` on a draft JSON written by the test from a published field layout returns the right ranges.

### S1 statistics and results

Files: `bench/stats.py`, `bench/results.py`, `tests/bench/test_stats.py`, `tests/bench/test_results.py`.

```python
# bench/stats.py
MIN_N_FOR_RATE = 10        # below this a rate prints as "k of n"
MIN_TASKS = 8              # pass^k and the paired bootstrap need this many tasks
MIN_KAPPA_N = 20           # below this agreement prints as raw counts
def wilson(k: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]
def fisher_exact(a_pass: int, a_n: int, b_pass: int, b_n: int) -> float          # two-sided p
def pass_at_1(per_task: Mapping[str, Sequence[bool]]) -> float | None             # None under MIN_TASKS tasks
def pass_hat_k(per_task: Mapping[str, Sequence[bool]], k: int) -> float | None   # None under MIN_TASKS tasks
def paired_bootstrap(a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]], *,
                     resamples: int = 10_000, seed: int = 0) -> BootstrapResult | None   # None under MIN_TASKS shared tasks
def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float
def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> Agreement   # .agreed .n .kappa (None under MIN_KAPPA_N) .text()
def rate_text(k: int, n: int) -> str          # "2 of 3"; "67% (95% CI 39 to 86%, n = 12)"
def compare_text(a_pass: int, a_n: int, b_pass: int, b_n: int, *, alpha: float = 0.05) -> str

# bench/results.py
def find_ledgers(config: Config, extra: Sequence[Path] = ()) -> list[Path]
def load_results(paths: Sequence[Path]) -> list[RunRecord]
def write_result(record: RunRecord, ledger: Path) -> None
def latest_attempts(records: Iterable[RunRecord]) -> list[RunRecord]
def cells(records: Iterable[RunRecord], *,
          by: Sequence[str] = ("family", "task", "model", "variant", "profile")) -> dict[tuple[str, ...], Cell]
class Cell(Model):
    key: dict[str, str]
    reps: int; passed: int; outages: int
    per_rep: list[bool]               # in rep order
    rate_text: str                    # stats.rate_text
    total_tokens_median: float | None
    tokens_by_type_median: TokenCounts | None
    list_usd_median: float | None
    minutes_median: float | None
    unscored: int = 0                 # scored: false attempts that are not outages
def write_runs_csv(records: Iterable[RunRecord], path: Path) -> Path
```

- `compare(a_pass, a_n, b_pass, b_n, *, alpha=0.05, a="a", b="b") -> Comparison` (`.p`, `.detectable`, `.text()`) names the two sides; `compare_text` is `compare(...).text()`. `pass_hat_k` counts a task with n > k reps and c passes as C(c, k) / C(n, k) and leaves out a task with fewer than k reps. A rep attempted more than once counts once, by its latest attempt. `tokens_by_type_median.total` is the sum of the per-type medians; `list_usd_median` is None when any rep is unpriced. A field with no value keys as an empty string; `check_set` keys as `name@version`; an unknown field raises `invalid_input`. When two records share `(run_id, attempt)` but differ, `load_results` keeps the one read last. `write_result` locks a sidecar `<ledger>.lock`.
- `BootstrapResult` holds `diff`, `low`, `high`, `n_tasks`, `resamples`, `seed`, `detectable` and `text(*, a, b, percent, digits)`, which says "no detectable difference at this n" when the interval contains zero. Resampling is over tasks with reps nested, seeded, so a report reproduces.
- `find_ledgers` returns every `<output_root>/runs/*/ledger.jsonl` and each path in `CUTSCENE_LEDGER` (colon-separated), sorted. `load_results` reads with `cutscene.schemas.results.read_ledger` and drops exact duplicates of `(run_id, attempt)`. `write_result` appends with `append_ledger` under a file lock.
- `runs.csv` has one row per attempt with the identity fields, outcome, `profile`, `tokens.total` and each type in `TOKEN_TYPES` order, `list_usd`, `plan_share_pct`, wall minutes and checks passed out of total.

Tests (the fixtures of DESIGN.md section 11.5): `wilson(2, 3)` is (0.208, 0.939) to 3 decimals; 3 of 3 against 0 of 3 gives `fisher_exact` 0.1 and `compare_text` says no detectable difference at alpha 0.05; two identical models give no detectable difference in the bootstrap; `pass_hat_k` of a one-task suite is `None`; `agreement` on 18 labels has `kappa` `None` and says "agreed on 14 of 18"; `rate_text(2, 3)` is "2 of 3"; `cells` puts outage attempts in `outages` and not in `reps`.

### Changes after the wave 1 review

The cross-vendor review of wave 1 and the fix jobs that followed changed these contract signatures, fields and meanings. Every change is additive: each new parameter is keyword-only with a default that keeps the old call working.

- `config` (keyword-only, default `None`) on `core.provenance.write_provenance`, `read_provenance` and `count_rows`, `core.render.load_receipt`, `core.transcribe.load_transcript`, `core.beats.load_beats` and `write_click`, and `cost.usage.parse_claude_code`, `parse_codex` and `parse_transcript`. With a configuration the file is reached through its roots without following a link; without one it is still never written through or read through a link.
- `cost.prices.price(..., request_input_tokens=None, request_tokens=None)`. `Usage.request_tokens: list[TokenCounts] | None` holds each request's tokens by type. With `request_tokens` (and a long-context tier) each request is priced at its own tier exactly and `per_request` is true; `request_input_tokens` alone still picks the tier per request by its input size, and with neither the short tier is used with an assumption saying so. This replaces the last sentence of the M9 prices bullet.
- `Receipt.provenance_sha256: str | None`, the sha256 of `provenance.csv`, so the checks notice a provenance file changed after the render.
- `core.render` refuses a look a segment or overlay uses that grades frames by their place in time (`eval=frame`, a frame variable such as `n` or `t` in an `eq`, `hue` or `vignette` expression, or temporal noise): code `look_not_allowed`. `reference_frame` grades one frame on its own, so such a look would render one picture and rebuild another.
- `core.render.render_segment_files(..., log=None)` records what it writes in the caller's `WriteLog`, so CapCut's handoff lists the segment files in its manifest.
- The provenance neighbor test passes a sampled frame when its listed source frame beats every distinguishable neighbor by 1 dB, or when it is the best match and each neighbor within 1 dB is a picture closer to the listed frame than the delivered frame is (low motion and small drafts, where encoding noise exceeds the step between frames).
- `run_checks` given the `out_dir` of a draft render (no `receipt.json` at its top, one in `draft/`) checks the draft.
- The Remotion and CapCut connectors write through `Config` (temporary name and rename, never through a link), make Remotion's folder links with `Config.make_link`, and clear only what their signed manifest lists (section 5). CapCut's experimental draft writer reads the template and writes the copy, the backup zip and the meta file the same way.
- `cutscene.core.ffmpeg` hands files by descriptor and gains `FileArg`, `opened`, `bound_luts`, `LutBinding`, `faststart_copy` and `MUXERS` (section 4.7); `cutscene.safefs` gains `FileArg`, `open_arg`, `staged_arg`, `open_folder`, `read_manifest`, `hard_link_refusal` and `fd_paths`, and `open_read(path, *, allow_hard_links=False)`.

The second attack round on wave 1 changed these:

- A look expression (`eq`, `hue` and `vignette` options that take one) may use numbers, operators, `PI`, `E`, `PHI`, the pure functions of `cutscene.core.looks.EXPRESSION_FUNCTIONS` and, in `vignette`, the frame size. Any other name (the frame variables, `time`, `random`, `ld`, `st`) is refused with code `look_not_allowed` by `look_filters`, reported by `validate_edl` and refused by `render` before it validates. This allowlist replaces the list of frame variables above.
- The provenance neighbor test fails a sample when a neighbor that differs from the listed frame by more than the encode does matches at least as well, or when a neighbor closer to the listed frame than the encode error leads by 1 dB; a sample whose delivered frame matches its listed picture less than 1 dB better than a flat field of that picture's color skips the neighbor comparison and is held to the floor alone. The floor follows the encode (section 6, M8). This replaces the neighbor bullet above.
- `transcribe`'s `model` is a model name or a Hugging Face repository id (`cutscene.core.asr.common.check_model_name`); a path, `~`, `..` or a `.bin` file is `invalid_input`. A local model folder or file comes only from `asr_model` or `WHISPER_CPP_MODELS`, as an absolute path. A library's own error text goes to the log, not the result. `transcribe` expands its globs with M1's `expand_paths`.
- A pack font is read through `Config.read_bytes` (no link, one hard link) and drawn from those bytes; its cache identity is their sha256.
- Error envelopes fit 500 tokens, or 60 plus 90 per issue kept when that is larger (`registry.ISSUE_BASE`, the formula of `profiles.error_budget`), and `load_edl` cuts each issue with `fit_issue`.
- `cutscene scan` asks git only about cutscene's own checkout, with `core.fsmonitor`, the untracked cache and hooks turned off and no system or global configuration; any other folder is walked.

## 8. Wave 2

### Changelog

Integrated Nov 24, 2026, evening. All seven modules are built, reviewed and integrated; section 8.0's ten items landed (its status list says how each settled); each module section carries a "Settled at integration" paragraph from its builder's and reviewer's notes; sections 2, 9 and 10 carry the raised core tool-list budget, the new seams, error codes, `Unavailable` features, rule ids, check names and formats. P1's grade order is now crop, resize, grade. R1's `nothing_measured` no longer names an audio-only file.

Revised Nov 24, 2026, about 9 AM, before any Wave 2 builder started. It replaces the text of 2:27 AM.

- New contract T1, profiles and token conformance. `profiles.py` holds the one table of what differs between the three profiles, the agent guide and the server instructions, and the machine-readable result budgets. `tests/test_token_conformance.py` measures every registered tool's compact result and error envelopes against those budgets. Source: TOKEN_EFFICIENCY.md sections 2.5, 2.11, 2.15 and 6.
- Profiles. People type `lean`, `quality` (the default) and `max`; records keep `token_min`, `quality_max` and `token_max`. No tool input takes a profile, and `tools/list` is the same bytes under every profile: an input whose default differs by profile defaults to `None`, meaning the profile's value.
- New section 8.0 lists the foundation and Wave 1 changes these contracts rely on, the tool-list sizes measured at 8:48 AM that they must stay within, and the one rule for a builder who finds an item missing.
- X1: `--profile`; `--result-mode text|structured`, with `text` as the default so every client receives each result once; `--handed-budget`; the guide as the `edit_from_brief` prompt; server instructions of at most 150 tokens; a call-log header line with the tool list's size; prefix-stability and parallel-call tests.
- B1: `--budget-tokens` with the estimate printed first and a stop within one usage event (`outcome: token_limit`, `capped_by: tokens`); profile defaults for the budget; the guide on or off, recorded by its sha256; the shell arm's guide; the run-record fields the benchmark tables need; handoffs that are byte-identical across repetitions; Codex runs that keep their rollout file, so plan share and per-request prices are recorded. Wave 1's handoff notes are folded in.
- B2: the token columns and rules of TOKEN_EFFICIENCY.md sections 3.1, 3.4, 3.6 and 3.7 (per finished, passing and would-post edit; cached share; tokens by type; per profile, per pool size and per batch), the ratio of geometric means with its two fixtures, review sampling for batches, and `regrade --style`.
- R1: rewritten to REFERENCE_EDITS.md revision 2. Input order: a saved file, then a screen recording the person made, then a URL fetch that is off by default and runs only through a yt-dlp the person installed. Person-only `refs` commands; the analyzer files; 52 targets with method and confidence; the count, worst group and closeness; `style_issues` for M4 and `render_style_section` for M10; gates (a), (b), (d), (e), (f) and (g) as tests.
- P1 and D1: compact envelopes with budgets for the photo commands; the demo prints the tokens each step handed over, its call log and its profile.
- Sections 1, 2, 3, 9, 10 and 11 carry the new file owner, the pointer to the new budgets, the new seams, names and test files.

### 8.0 Before the builders start

These changes are in files no Wave 2 builder owns: the foundation and Wave 1 modules. The integrator makes them, with their tests, before the builders start, and T1 lands before X1, B1, B2, P1 and D1, which call it. A builder who finds an item missing writes a contract note, codes against this section as written, imports the missing piece inside the function that needs it, and marks only the tests that need the item `pytest.mark.xfail(strict=True, reason="CONTRACTS.md 8.0 item N")`, so the test fails the day the item lands and the mark has to come off. A run-record field that `results/1` does not have yet is written under `record.extra["<field name>"]`; B2 reads the field first and `extra` second.

| # | Change | Owner | Used by |
|---|---|---|---|
| 1 | `schemas/cost.py`: `ProfileName = Literal["lean", "quality", "max"]` and `PROFILE_NAMES: dict[str, Profile]` mapping the three short names and the three canonical names to the canonical ones. `Config`: `profile: Profile` (default `DEFAULT_PROFILE`), read from `[run] profile` in either spelling and then from `CUTSCENE_PROFILE`; `budget_tokens: int \| None` from `[budget] total_tokens`; a `[reference]` table with `ytdlp` (a path), `max_height` (720) and `max_seconds` (60). `explicit_config(..., profile=...)`. `pack_search_dirs()` puts `<output root>/packs` after the configured folders and before the shipped packs. | foundation | T1, X1, B1, D1, R1 |
| 2 | CLI: a global `--profile lean\|quality\|max`. When stdout is not a terminal, an `ok` envelope prints as one compact JSON line and nothing goes to stderr (TOKEN_EFFICIENCY.md rule 16). `COMMAND_MODULES` gains `"guide": ("cutscene.profiles",)` and `"refs": ("cutscene.reference",)`. The registry cuts each kept stderr line to its first 40 and last 80 characters (rule 4: eight filter-graph lines of 160 characters made a 609-token envelope). | foundation | T1, R1, every tool |
| 3 | Inputs whose default differs by profile default to `None`, described "Default: the profile's value": `TranscribeInput.budget_tokens` (upper bound 11,900, so 11,900 x 1.15 + 250 stays under 14,000) and `ContactSheetInput.tile_width` (chosen from the profile's image budget and the tile count). `ProbeInput.limit` gets an upper bound of 180 rows (150 + 75 per row stays under 14,000). | foundation | T1, M1, M2 |
| 4 | Wave 1 tools read `cutscene.profiles.settings(ctx.config)`: M1 sizes a default sheet to `sheet_image_budget` and lets its long edge reach `sheet_max_edge_px` (today's default of 4 columns at 320 px costs 2,806 tokens for 12 portrait tiles, and the 1,568 px edge caps a sheet near 2,352 tokens; M1 note 4); M2 packs `transcript_view` within `transcript_budget_tokens`; M8 lists every check with its measured and wanted value when `checks_detail` is `all`; M5 attaches the review sheet as `review_sheet` says; M10's `load_context` renders the brief with `current(ctx.config)` instead of `DEFAULT_PROFILE`. | M1, M2, M5, M8, M10 | T1's conformance test |
| 5 | The compound render (TOKEN_EFFICIENCY.md section 2.1, rule 10). `RenderInput` gains `task: str \| None` and `spec: str \| object \| None`. With either, one call validates, renders a draft, runs that task's check set and writes a review sheet (first frame, the frame after each cut, last frame). A failed validation or check is an `ok` envelope whose result has `ok: false`, the `stage` that stopped (`validate`, `render` or `checks`) and at most 20 problems, each with its fix; an invalid edit writes no output file. `RenderOutput` gains `ok?`, `stage?`, `problems?`, `review_sheet?` and `checks?`. Budget: 300 tokens plus 80 per problem. | foundation (models), M5 (calling M4 and M8) | T1 guide, X1, D1 |
| 6 | Registry: each core tool's `tools/list` entry sets `_meta: {"anthropic/alwaysLoad": true}` (rule 31). Measured at 8:48 AM on Nov 24: the core nine 2,365 tokens and all twelve 2,967; with the key on the core nine, 2,464 and 3,066. With R1's new fields (item 8) the full list must come back under 3,000; the non-core tools' output schemas give way first (TOKEN_EFFICIENCY.md section 2.3). The call-log line gains `code` for a result that is not `ok`, `ok` when the result has one, and `profile`. | foundation | X1, B1 |
| 7 | `results/1`, additive and optional: outcome `token_limit` with `capped_by: "tokens"`; `RunLimits.tokens`; record fields `requests`, `first_request_input_tokens`, `guide_sha256`, `codex_credits`, `plan_window` (`five_hour`, `seven_day` or `weekly`), `plan_resolution_pct`, `plan_overlap`, `subagents: list[AgentUsage]` (`role`, `model`, `tokens`, `turns`), `pool_clips`, `pool_minutes`, `outputs_planned`, `outputs_finished`, `outputs_passing`, `render_calls`, `fix_rounds`, `readbacks`, `readback_tokens`, `invalid_input_errors`, `budget_tokens`, and R1's `style_within`, `style_applicable`, `style_closeness`, `style_worst_group`, `style_weights`. `task/1`: `Task.outputs: int = 1` for a batch task. `Usage.agents: list[AgentUsage]` filled by M9's parsers, which already read subagent files. M9: `credits_for(usage, snapshot) -> float \| None` with the Codex rate card in the snapshot (credits per million input, cached input and output tokens: GPT-6 Astra 250, 25, 1,250; GPT-6.1 Sol 50, 2.5, 250; GPT-6 Luna 2.5, 0.25, 12.5). | foundation, M9 | B1, B2 |
| 8 | R1's shared models (REFERENCE_EDITS.md section 5.5, items 5 to 9 and 13). `StyleTarget` gains `method: str \| None` and `confidence: float \| None` (0 to 1), and `n` is described as the observations behind the value, or the member references once styles merge. `STYLE_TARGETS` gains the 31 names of REFERENCE_EDITS.md section 3.3 with their units. `ReferenceAnalyzeInput` gains `pack`, and `video` is described "A reference video file you have the right to use." `ReferenceAnalyzeOutput` gains `ref`, `unmeasured` and `pack`. `StyleMatchInput.style` also takes a reference id. `StyleMatchOutput` gains `closeness`, `worst_group` and `unmeasured`, and `misses` is capped at `MISS_LIMIT`. Constants `MISS_LIMIT = 8` and `UNMEASURED_LIMIT = 12` beside `LINE_LIMIT`. `LoadContextOutput.reference_frames` is described "paths of evidence sheets the person allowed the agent to see". `catalog.SCHEMAS` gains `reference/1` from R1's model. `pyproject.toml` drops the `fetch` extra and sets `reference = ["opencv-python-headless>=5.1,<6"]`; `reference/ocr/vision_ocr.swift` ships as package data. `cutscene scan` fails on a reference `evidence/` folder, a reference `sheet.jpg`, or a `profile.json` that holds a URL or an absolute path, in a tracked path. AGENTS.md gains one line asking agents not to interact with the yt-dlp repository, as its CONTRIBUTING file asks. | foundation | R1, M10 |
| 9 | After R1 lands: M4 calls `style_issues` in its rules stage, `style.source_is_reference` included as an error; M8 builds the `style_<target>` checks from `measure_style` and `compare`; M10 renders a brief's style part with `render_style_section`, adds `cutscene pack import <pack> --reference <file or ref id>`, and lists an evidence sheet in `reference_frames` only for a reference measured with `--own` or `--show-agent`. | M4, M8, M10 | R1's gate (e) |
| 10 | CI: `tests/test_tool_budget.py` and T1's conformance test fail, not skip, when tiktoken is missing and `CI` is set; `cutscene demo` runs on both runners once `examples/media/` is committed. | foundation | T1, D1 |

Status at integration (Nov 24, 2026, evening): all ten items are in the tree and every strict `xfail` that waited on one has been removed. Where the code settled a point the table left open:

- Item 1: `Config.profile`, `budget_tokens` and `reference` (`ReferenceSettings`: `ytdlp`, `max_height`, `max_seconds`) exist; once the field exists it always holds a value, so `current(config)` reads it and the environment only when there is no configuration. A test that sets `CUTSCENE_PROFILE` on an existing configuration must set the field instead. `pack_search_dirs()` holds the configured folders, `<output root>/packs` and the shipped packs, in that order.
- Item 2: a passing `ok` envelope on a piped stdout prints as one compact line with nothing on stderr; an envelope whose result says `ok: false` keeps its one-line summary on stderr. `cutscene mcp --no-user-config` builds its context from defaults, so a broken `./cutscene.toml` cannot stop it.
- Item 3: `TranscribeInput.budget_tokens` and `ContactSheetInput.tile_width` default to `None`. M2 then uses `transcript_budget_tokens` and `transcript_view` (`words` gives each phrase line every word's start time); M1 starts a default sheet at 960 px tiles and narrows them until the sheet costs at most `sheet_image_budget` by `sheet_tokens`, with its long edge at most `sheet_max_edge_px` (an explicit `tile_width` keeps that edge limit too).
- Item 4: `RunChecksOutput.checks` lists every passing check as `CheckPassed` (`name`, `ok`, `rendition`, `measured`, `wanted`) when `checks_detail` is `all`, at most 120; P1's command keeps its own field name, `passing`.
- Item 5: a failed stage's problems are `RenderProblem` (`name`, `path`, `detail`, `fix`, `soft`); `RenderOutput.checks` is `RenderChecks` (`passed`, `total`, `check_set`, `report`); `plan` is `None` when validation stopped the call. The review sheet is always written and its image is attached by the profile's `review_sheet`: `on_failure` when a check failed, `final` for a final render or a failure, `every_round` always.
- Item 6: the non-core tools' output schemas are left out of `tools/list`, and the core budget became 2,600 (section 2, rule 15).
- Item 7: `style_weights` is the name of R1's weight set (`"prior-1"`), a string. A record with a skipped check reads back from the compact ledger line (`CheckOutcome.ok` defaults to `None`), so B1's and B2's workarounds are gone. S1's rep identity includes `pool_clips`. B1 stores `extra["out_dir"]` (the folder of the scored outputs, under the run's log folder) and `extra["spec"]` on every record for B2.
- Item 8: the `fetch` extra is gone, `reference` pins OpenCV 5, `photo` adds `rawpy`, `catalog.SCHEMAS` holds `reference/1`, the scan rule is `reference_evidence`, and AGENTS.md has the yt-dlp line. The Swift helper ships because the wheel takes every file under `src/cutscene`.
- Item 9: M4 runs `style.source_is_reference` whenever the cache holds a reference measured without `--own`, and the other `style.*` rules against the pack's reference-measured targets (those with a `method`); targets derived from past edits stay with M8's `style_<target>` checks, so the example edits draw no new warning against their own pack. It resolves each source through the roots before calling `style_issues`, since R1's function takes no configuration; a failed style stage is a `rule_skipped` warning. M8 measures a target that has a `method` (a reference target) with `measure_style` and judges it with `compare`; a target without one is still measured from the edit list as before, and a reference target under confidence 0.3 is not pinned into the check set. The brief renders reference targets with `render_style_section` and past-edit targets with its own table. `load_context` lists an evidence sheet (at most four) only for a reference whose `profile.json` says `own` or `show_agent`. `pack import --reference FILE_OR_REF` merges with R1's `merge` and keeps past-edit targets as they are.
- Item 10: done; the demo step runs only when `examples/media/manifest.json` exists.

Not taken up in Wave 2, and why:

- Renaming the handoff variant `lean` to `spec_only` and `synth.build_set`'s `profile` argument to `size` (TOKEN_EFFICIENCY.md section 7) is Bryce's call. Until then a report prints a profile as "lean (token_min)" and a variant as "variant lean", never a bare "lean".
- The two-stage and ladder variants of TOKEN_EFFICIENCY.md section 2.9, and `lean`'s ladder, need new variant names in `results/1` and the cheap model's pass rate from the experiment first. A `lean` run uses the user's model until a later contract adds them.
- Fetching a reference over MCP through elicitation (REFERENCE_EDITS.md section 2.3). Over MCP every URL is refused.

What every Wave 2 builder must know from Wave 1 (`.build/WAVE1_REPORT.md`):

- A tool that joins two audio inputs in one ffmpeg graph pads both and cuts back to length, because `sidechaincompress` drops trailing samples at random (M7).
- A value of `short_term_rms` at index k sits at k x 0.1 s. Stems are written before the master gain, so a measurement on a stem compares the stem with itself, never with the mix.
- Result budgets hold with the output root inside the project folder; a root outside it prints absolute paths of 40 to 50 tokens each.
- On this Mac, reads inside the checkout sometimes block for minutes while iCloud syncs the Desktop under load. A scan or test that hangs in `read()` is retried, not debugged. Three Wave 1 test files passed 60 s at load averages of 160 to 175, so Wave 2 tests render at 360x640 or smaller and reuse the session's generated set.
- Every real-footage timing is recorded with the 1-minute load average beside it; the machine runs other jobs at load averages of 70 to 270.

### T1 profiles and token conformance

Files: `profiles.py`, `tests/test_profiles.py`, `tests/test_token_conformance.py`. Command: `guide`. No tool.

```python
# profiles.py
def canonical(name: str) -> Profile               # "lean" or "token_min" -> "token_min"; InvalidInput whose fix lists the six spellings
def short_name(profile: Profile) -> ProfileName   # "token_min" -> "lean"
def label(profile: Profile) -> str                # "lean (token_min)"; every report prints profiles this way
def current(config: Config | None = None, *, env: Mapping[str, str] | None = None) -> Profile
                                                  # config.profile, then CUTSCENE_PROFILE, then DEFAULT_PROFILE
class ProfileSettings(Model):                     # frozen; one row of the table below
    profile: Profile
    sheet_image_budget: int; sheet_max_edge_px: int
    transcript_view: Literal["phrases", "words"]; transcript_budget_tokens: int
    checks_detail: Literal["failures", "all"]
    review_sheet: Literal["on_failure", "final", "every_round"]
    looks: Literal["when_needed", "per_choice", "every_clip"]; looks_before_first_render: int | None
    fix_rounds: int
    after_pass: Literal["stop", "one_look", "taste_rounds"]; taste_rounds: int
    independent_review: bool
    run_budget: Literal["twice_estimate_high", "optional", "required"]
    budget_lines_from: float | None; wind_down_at: float | None
PROFILE_SETTINGS: Mapping[Profile, ProfileSettings]
def settings(profile: Profile | str | Config | None = None) -> ProfileSettings   # None: current()
def guide(profile: Profile) -> str                # the agent guide, at most GUIDE_BUDGET tokens
def guide_sha256(profile: Profile) -> str
def server_instructions(profile: Profile) -> str  # at most INSTRUCTIONS_BUDGET tokens; names the profile
def sheet_tokens(width: int, height: int) -> int  # ceil(width / 28) x ceil(height / 28), Claude's published rule
GUIDE_BUDGET = 500; INSTRUCTIONS_BUDGET = 150

class ResultBudget(Model):                        # one row of section 2's table, plus the bounds below
    name: str                                     # a tool name, or "photo validate", "photo render", "photo check"
    base: int; per_issue: int = 0; per_row: int = 0; per_file: int = 0
    plus_budget_tokens: bool = False; per_check_listed: int = 0
RESULT_BUDGETS: Mapping[str, ResultBudget]
ERROR_BUDGET = 500; RESULT_CEILING_TOKENS = 14_000; RESULT_CEILING_CHARS = 48_000; ESTIMATE_ERROR = 0.15
def budget_for(name: str, *, generated_set: bool = True, issues: int = 0, rows: int = 0, files: int = 0,
               budget_tokens: int = 0, checks_listed: int = 0) -> int
```

The table, the only values that differ by profile (TOKEN_EFFICIENCY.md section 2.15):

| Setting | `lean` (`token_min`) | `quality` (`quality_max`, default) | `max` (`token_max`) |
|---|---|---|---|
| `sheet_image_budget`, tokens at default arguments | 1,000 (12 portrait tiles of 188x334 cost 972) | 1,650 (244x434 cost 1,645) | 4,784 (414x736 cost 4,740) |
| `sheet_max_edge_px` | 1,568 | 1,568 | 2,576 |
| `transcript_view`, `transcript_budget_tokens` | phrases, 6,000 | phrases, 6,000 | words with start times (615 tokens per 100 words measured), 11,500 |
| `checks_detail` | failures | failures | all |
| `review_sheet` | on_failure | final | every_round |
| `looks`, `looks_before_first_render` | when_needed, 2 | per_choice, None | every_clip, None |
| `fix_rounds` before the guide says stop and report | 2 | 4 | 6 |
| `after_pass`, `taste_rounds` | stop, 0 | one_look, 0 | taste_rounds, 6 (also stop at a round that finds nothing or at 90% of the budget) |
| `independent_review` | false | false | true: the agent's own subagent, given only the brief and the final review sheet, under the six conditions of TOKEN_EFFICIENCY.md section 2.2 |
| `run_budget`, `budget_lines_from`, `wind_down_at` | twice_estimate_high, None, None | optional, None, None | required, 0.8, 0.9 |
| Guide size, appendix A drafts | 425 | 456 | 494 |

- Fixed in every profile: the tools and their names, every input schema (8.0 item 3), each task's check set and its hard checks, compact results with their detail files, and the user's footage pool. No tool input has a field named `profile`, and no profile sets the model's effort. A `lean` run is held to exactly the checks a `quality` run is.
- The profile is chosen once, at start (`--profile`, `[run] profile`, `CUTSCENE_PROFILE`, `bench run --profile`), and never changes during a session. Every module reads it through `current` and `settings`; nothing else holds a value that differs by profile.
- How a value moves between profiles: a change that raises blind would-post on the benchmark enters `quality` whatever it costs in tokens; a saving enters `quality` only when the benchmark shows the pass count and the blind would-post count do not fall with it; until measured it stays in `lean` or `max`. The round caps, the `lean` budget multiple and the transcript budgets are starting values the experiment resets; before block P, each round cap is at least the number of fix rounds 9 in 10 passing runs of sitting 1 needed. A change to the table states the new measurements in its commit message.
- `guide(profile)` is the page of TOKEN_EFFICIENCY.md appendix A, built from one template with three line sets (lines 3, 6 and 7 differ) and titled "Editing with cutscene: profile <short name>". It names only tools, fields and commands that exist: step 5 says "call `render` with the task" when `RenderInput` has `task` (8.0 item 5), and otherwise "call `validate_edl`, then `render`, then `run_checks`; apply every fix they list in one edit". It holds no date, time, version, run id or absolute path. `server_instructions` is appendix A's 109-token draft with the profile named, at most 150 tokens. The repository's `skills/cutscene/SKILL.md` (documentation pass) is the `quality` guide.
- `cutscene guide [--profile NAME]` prints the guide of the configured profile on stdout.
- `RESULT_BUDGETS` restates section 2 so tests can read it, and adds the bounds of TOKEN_EFFICIENCY.md section 2.5: `probe` 450 on the generated set and 150 + 75 per row on any input; `transcribe` `budget_tokens` + 250, its text allowed 15% over `budget_tokens` (the estimate's tested error); `contact_sheet` 250 on the generated set and 250 + 35 per file listed on any input, its image within `sheet_image_budget`; `beat_grid` 350; `load_context` `budget_tokens` + 200; `validate_edl` 60 + 90 per issue; `estimate_cost` 250; `render` 300, + 80 per problem with a task; `run_checks` 120 + 80 per problem, + 40 per passing check listed under `max`; `export` 350; `reference_analyze` and `style_match` 400 each; `photo validate` 60 + 90 per issue, `photo render` 300, `photo check` 120 + 80 per problem (+ 40 per passing check under `max`). Every envelope that is not `ok` is at most 500 tokens, validation issues counted per issue instead. No argument value lets one result pass 14,000 tokens or 48,000 characters.

Settled at integration (T1's notes): `ResultBudget.any_input_base` holds `probe`'s base on any input (150) beside its generated-set base (450); `error_budget(issues)` is `max(500, 60 + 90 x issues)` with at most 50 issues counted; `budget_for` allows `budget_tokens x 1.15` for `transcribe` and `load_context`. The `max` guide keeps the table's fix-round cap and measures 500 tokens; its step 1 asks for `load_context` only when the brief names a pack.

`tests/test_token_conformance.py`:

- It builds its list from `list_tools()` (every tool that loaded) and a table `DEFAULT_CALLS` of one payload per tool on the generated set (`tool_config`). A loaded tool with no payload or no `RESULT_BUDGETS` row fails the test, so no tool ships without a budget.
- Default results: each tool's result at default arguments is within `budget_for(...)`, counted with `cutscene.tokens.json_tokens(envelope.to_compact_dict())`, under each of the three profiles.
- Error envelopes: for each tool, a path outside the roots (`refused`) and a payload of the wrong type (`invalid_input`, every problem in one envelope) are each at most 500 tokens; so is an `FFmpegError` carrying 500 lines of stderr passed through `envelope_for_exception`.
- Worst cases, each at most 14,000 tokens and 48,000 characters and each stating what it left out: `probe` on 300 files (links to the generated clips under `tmp_path`, `limit` at its maximum), `transcribe` of a 20,000-word fixture-engine transcript at the largest `budget_tokens`, `contact_sheet` with 64 tiles at the widest tiles, `validate_edl` of an edit with 200 errors, `run_checks` with every check failing, `export` of an edit with 300 cues, and `style_match` with every target missed when R1 is loaded.
- Images: default sheets of a 16:9 and a 9:16 generated clip are within the profile's `sheet_image_budget` by `sheet_tokens`, and no sheet passes 2,576 px or 4,784 tokens.
- Assertions that need 8.0 items 3, 4 or 5 carry the strict `xfail` of section 8.0. Without tiktoken the file skips locally and fails when `CI` is set. It runs in under 60 s on the session's generated set.

`tests/test_profiles.py`: both spellings map to one canonical name and an unknown one is `invalid_input` with the six names in its fix; `current` reads the config field, then the environment, then the default; `PROFILE_SETTINGS` equals the table above; the three profiles give byte-identical `mcp_tools()` output and the same resolved check set for every task under `tasks/`; no tool input model has a field named `profile`; each guide is at most 500 tokens and the instructions at most 150 (tiktoken `o200k_base`); no guide or instruction text matches a date, time, version or absolute-path pattern; every backticked tool name in a guide is in `TOOL_TABLE`, every field it names is in that tool's input model and every `cutscene <command>` it names exists; the guide's bytes are equal from two processes started with different `PYTHONHASHSEED`; `cutscene guide --profile max` prints the `max` guide.

### X1 MCP server

Files: `mcp/__init__.py`, `mcp/server.py`, `tests/mcp/test_server.py`, `tests/mcp/test_contract.py`. Command: `mcp`.

```python
def build_server(config: Config, *, tools: Literal["core", "all"] = DEFAULT_MCP_LIST,
                 call_log: Path | None = None, result_mode: Literal["text", "structured"] = "text",
                 handed_budget: int | None = None) -> Any            # an mcp.server.lowlevel.Server
def listed_tools(tools: Literal["core", "all"], *, result_mode: Literal["text", "structured"]) -> list[dict[str, Any]]
def serve(argv: list[str], ctx: ToolContext) -> int                 # registered as @command("mcp")
RESOURCES: tuple[str, ...]   # "cutscene://schema/edl/1", "cutscene://schema/style/1", "cutscene://packs/{name}/brief", "cutscene://runs/{id}/receipt"
PROMPTS: tuple[str, ...]     # "edit_from_brief"
HANDED_KEEP: tuple[str, ...] # result keys a result keeps once the handed budget is spent
```

- Flags: `--root PATH` (repeatable, read-only), `--out PATH` (writable), `--tools core|all` (default `DEFAULT_MCP_LIST`), `--profile lean|quality|max`, `--result-mode text|structured` (default `text`), `--handed-budget N`, `--no-user-config`, `--config PATH`. `~` is expanded by the server, since clients start it without a shell. With `--no-user-config` the configuration is `explicit_config(roots, out, base_dir=<working directory>, profile=...)` and nothing else is read; otherwise `load_config(...)`, then `Config.with_roots` when flags are given. With no root, every path is refused (`no_roots`) and the fix names `--root`. The profile is fixed for the life of the process.
- Paths. `base_dir` is the process's working directory, which clients set to the project folder, so results print relative paths. In `load_config` mode with no `--out` the default output root `./out` applies, inside the project folder. A root outside the project folder prints absolute paths of 40 to 50 tokens each, and section 2's budgets assume it does not. The benchmark starts the server with the run folder as its working directory.
- Built on the official SDK (`mcp>=1.25,<2`), low-level `Server`, stdio transport.
- `tools/list` is exactly `listed_tools(...)`. In `structured` mode that is `registry.mcp_tools(list_tools(), core_only=tools == "core")` unchanged. In `text` mode it is the same entries without `outputSchema`: the MCP specification requires structured content that matches a declared output schema, so a server that answers in text declares none. The server adds nothing else, so the budget tests measure what clients receive. The list is byte-identical across server processes and across profiles, holds the table's order, and never changes after startup: a tool that did not load is not listed, and no tool is added or removed later.
- `tools/call` runs `call_tool(name, arguments, ctx)` in a worker thread with a `ToolContext` whose `surface` is `"mcp"`, whose `progress` sends `notifications/progress` when the request carries a progress token (at most one every second and at least one every 5 seconds while a tool reports), and whose `cancelled` turns true on `notifications/cancelled`. Calls run concurrently, so read-only calls sent in one turn run at the same time.
- Replies, so the model receives each result once (TOKEN_EFFICIENCY.md section 2.4):
  - `text` mode: `CallToolResult(content=[TextContent(<envelope.to_compact_dict() as compact JSON>)] + one ImageContent per file of images_of(envelope), isError=envelope.status != "ok")`, with no `structuredContent`.
  - `structured` mode: `content=[TextContent(envelope.one_line(name))] + images`, `structuredContent=envelope.to_compact_dict()`, the same `isError`. For an envelope that is not `ok` the text block is the compact JSON of the envelope's `error`, so the code, the message and the whole fix reach a client that reads text only.
  - Images are PNG, base64, read once. `text` is the default because it is the one mode in which every client gets the rows exactly once without a measurement; B1's `ping` records per client which mode does, and the documented setup for that client names it.
- Handed budget (TOKEN_EFFICIENCY.md section 2.12). With `--handed-budget N` the server sums the tokens of every result text it returns (`estimate_tokens`) and the `image_tokens["anthropic"]` of every sheet. From 80% of N, each result carries one warning, "handed 12,400 of 15,000 tokens". Past N, a result keeps only its status, its error and the result keys in `HANDED_KEEP` (`ok`, `passed`, `failed`, `total`, `errors`, `frames`, `duration_s`, `detail`, `report`, `plan`, `packed`, `png`, `style`, `beats`), attaches no image (the sheet's path stays in `png`), is at most 150 tokens and says that the handed budget is spent.
- Instructions and prompt. The server's instructions are `profiles.server_instructions(profile)`. Prompt `edit_from_brief` takes `brief` and `footage` and returns `profiles.guide(profile)`, then the brief, then the footage line. Neither holds a date, a time, a run id or a temporary path; the same inputs give the same bytes.
- Resources: the edl/1 and style/1 schemas (`cutscene.schemas.catalog`), a pack's brief (`render_brief`, M10, at the session's profile), and a run's receipt, where `{id}` is the output folder's path relative to the output root. A resource outside the roots is refused the same way a tool path is.
- The call log. `CUTSCENE_CALL_LOG` or `call_log` sets `ToolContext.call_log`. At start the server appends one header line, `{"tool": "tools/list", "surface": "mcp", "profile": ..., "result_mode": ..., "tools": k, "list_tokens": N}`, with N the `json_tokens` of the list it serves; B1 stores N as `Handed.tool_list_tokens` and skips the header when it sums calls.
- Packs. The server adds the shipped packs folder (`data_dir("packs")`) to `pack_dirs`, so `contact_sheet` can open the reference frames `load_context` returns for a shipped pack. `load_context` renders with the session's profile once 8.0 item 4 lands, and with `DEFAULT_PROFILE` before that; a client cannot choose a profile.
- The server never prints to stdout outside the protocol; logs go to stderr. It starts in under 2 seconds on this machine: it imports no ASR engine, no `cv2` and no `opentimelineio` at start.
- `server.json` (MCP Registry) follows the first PyPI release, which is Bryce's step.

Settled at integration (X1's notes):

- A cancel aimed at a `tools/call` in flight is read before the SDK sees it: it sets that call's `cancelled` flag and is not passed on, so the tool stops at its next `check_cancelled` and the reply is the `cancelled` envelope. A cancel of any other request reaches the SDK unchanged. The MCP specification advises against replying to a cancelled request; this server replies with the envelope because this contract asks for it, and a client that dropped the request ignores it. A tool step with no `check_cancelled` (one long ffmpeg call) stops when that step ends.
- A refused or invalid resource read raises an MCP error (JSON-RPC -32602, or -32002 for not found) whose `data` holds `status`, `code` and `fix`. A pack name in a resource URI must be a bare name (`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`); a run id must resolve inside the output root.
- The call log's header counts `list_tokens` as `json_tokens({"tools": listed})`, the payload `tests/test_tool_budget.py` measures. Under `--handed-budget N` the first result that would take the running total past N is cut to its verdict, and so is every later one; the 80% line counts itself; the count is the compact envelope JSON plus each sheet's `image_tokens["anthropic"]`. A loaded tool the server does not list returns `not_found` with the fix `--tools all`.
- `serve` moves file descriptor 1 to stderr for the life of the server and hands the transport a duplicate of the real stdout, so no library or child process can write into the protocol stream.

Tests: a stdio client from the SDK lists the core nine by default and twelve with `--tools all`; the serialized list stays under `CORE_TOOLS_BUDGET` and `ALL_TOOLS_BUDGET` tokens in both result modes; the core entries carry `anthropic/alwaysLoad` (8.0 item 6); the list's bytes are equal from two server processes started with different `PYTHONHASHSEED` values and from servers started with `--profile lean` and `--profile max`; in `text` mode `probe` on the generated set returns one text block whose JSON equals `call_tool`'s compact envelope, no `structuredContent`, and a list without `outputSchema`; in `structured` mode `structuredContent` equals the compact envelope and the text is the one line; a refused call's text holds the code, message and whole fix in both modes; a path outside the roots returns `isError` true with status `refused`; a symlink inside a root that points outside is refused; `contact_sheet` returns one image content item; `probe`, `transcribe`, `beat_grid` and `contact_sheet` sent together, twice, return identical results; a draft render of `talking_head` returns within 30 s and sends at least one progress notification; a cancelled render stops and returns `error` with code `cancelled`; the server with no `--root` refuses every path; with `--handed-budget 2000` a result past 80% carries the budget warning and the first result past 2,000 is at most 150 tokens and says the budget is spent; the instructions are at most 150 tokens and name the profile; the prompt starts with the profile's guide; the call log's first line is the header with the measured list size.

### B1 bench runner

Files: `bench/__init__.py`, `bench/tasks.py`, `bench/sets.py`, `bench/quality.py`, `bench/revision.py`, `bench/isolation.py`, `bench/runner.py`, `bench/harbor.py`, `bench/adapters/__init__.py`, `bench/adapters/claude_code.py`, `codex.py`, `oracle.py`, `broken.py`, `mock.py`, `auto_editor.py`, the top-level `tasks/` (every file in it), `tests/bench/test_tasks.py`, `test_sets.py`, `test_quality.py`, `test_revision.py`, `test_isolation.py`, `test_runner.py`, `test_adapters.py`, `test_budget.py`, the six task-run files `test_task_run_<task>.py` (one task's oracle and broken runs each, marked `slow`), and the helper `_b1_fixtures.py`. Commands: `bench prep`, `bench handoff`, `bench run`, `bench status`, `bench export`.

Public task ids are generic (DECIDED.md, Nov 24): `talking_head`, `lineup_reel`, `ramp_reel`, `grade_match`, `carousel` and `revision`. Each is a folder under `tasks/` as DESIGN.md section 11.1 lays out, runnable on the generated set (its `solution/edl.json` or `solution/post.json` passes every hard check there, and its `broken/` file fails the checks named in `must_fail`), on the committed sample set, or on a user's footage. `tasks/CANARY.md` holds the canary line every task file carries. Private task ids and the event tasks never enter the repository; they live in run folders outside it.

```python
# bench/tasks.py
def list_tasks(tasks_dir: Path | None = None) -> list[Task]
def instruction(task: Task, *, variant: Variant, profile: Profile, footage: SetManifest,
                pack: PackBundle | None = None, guide: bool = True,
                token_budget: int | None = None) -> str                      # the brief, fields filled
def write_handoff(task: Task, run_dir: Path, *, variant: Variant, profile: Profile,
                  footage: SetManifest, pack: PackBundle | None, config: Config,
                  guide: bool = True, token_budget: int | None = None) -> Handoff
class Handoff(Model):
    run_dir: str; brief: str; brief_sha256: str; files: list[str]; tools: list[str]; mcp: bool
    guide_sha256: str | None
SHELL_GUIDE: str      # TOKEN_EFFICIENCY.md appendix B, the shell arm's guide, frozen by sha256
def guide_for(variant: Variant, profile: Profile) -> str      # profiles.guide(profile), or SHELL_GUIDE for raw

# bench/sets.py
class SetFile(Model): path: str; size_bytes: int; sha256: str; duration_s: float | None; fps: str | None
                      codec: str | None; transfer: str | None; role: str
class SetManifest(Model):            # set/1, written as manifest.json in the set folder
    name: str; root: str; files: list[SetFile]; proxies: bool; transcripts: bool; beats: bool
    def sha256(self) -> str          # of the canonical JSON; run records pin it
    def clips(self) -> int; def minutes(self) -> float   # the pool a run draws from
def prep_set(name: str, sources: Sequence[Path], out_root: Path, *, config: Config,
             proxies: bool = True, transcripts: bool = True, beats: bool = True) -> SetManifest
def synthetic_set(out_root: Path, *, seed: int = 0, profile: str = "small") -> SetManifest
def sample_set(config: Config) -> SetManifest           # examples/media; Unavailable(code="sample_set_missing")
def verify_set(manifest: SetManifest) -> list[str]      # files whose fingerprint changed; [] when untouched

# bench/isolation.py
FORBIDDEN_NAMES = ("AGENTS.md", "CLAUDE.md", ".agents", ".git")
def make_run_dir(work_root: Path, run_id: str) -> Path  # empty, outside any repository
def assert_isolated(run_dir: Path) -> None              # Refused(code="not_isolated") naming the parent that holds a forbidden name
def lock_tree(root: Path) -> None; def unlock_tree(root: Path) -> None
def probe_capabilities(adapter: AgentAdapter, run_dir: Path, *, model: str) -> dict[str, str]
def ping(ctx: ToolContext) -> int                       # doctor --ping

# bench/adapters/__init__.py
class ToolCallInfo(Model): name: str; arguments: str; result_tokens: int
class AgentAdapter(Protocol):
    name: str                                           # "claude-code", "codex", "oracle", "broken", "mock", "auto-editor"
    def available(self) -> str | None                   # None when it can run here, else why not
    def version(self) -> str | None
    def command(self, run: RunSpec, run_dir: Path) -> list[str]
    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]
    def parse(self, transcript: Path, *, model: str | None, exit_code: int | None, stderr_text: str) -> Usage
    def usage_so_far(self, line: str) -> TokenCounts | None   # cumulative usage after this transcript line, None when the line carries none
    def tool_calls(self, transcript: Path) -> Iterator[ToolCallInfo]
ADAPTERS: dict[str, AgentAdapter]
def get_adapter(name: str) -> AgentAdapter              # NotFound, or Unavailable from available()

# bench/runner.py
class RunSpec(Model):
    suite: str; task: str; model: str; harness: str; variant: Variant; profile: Profile = DEFAULT_PROFILE
    guide: bool = True; token_budget: int | None = None    # recorded as budget_tokens
    rep: int; attempt: int = 1; effort: str | None = None; limits: Limits; footage: str; pack: str | None = None
    def run_id(self) -> str        # suite-task-model-variant-profile-rep-attempt, "-noguide" before rep when guide is off; safe characters
def build_matrix(tasks: Sequence[str], models: Sequence[str], *, variants: Sequence[Variant] = ("guided",),
                 profiles: Sequence[Profile] = (DEFAULT_PROFILE,), guides: Sequence[bool] = (True,),
                 reps: int = 1, suite: str, seed: int = 0) -> list[RunSpec]
def run_budget(spec: RunSpec, estimate: Estimate) -> int | None   # the profile's rule applied; Refused(code="budget_required") for max without one
def run_one(spec: RunSpec, *, config: Config, work_root: Path, ledger: Path) -> RunRecord
def run_matrix(specs: Sequence[RunSpec], *, config: Config, work_root: Path, ledger: Path,
               parallel: int = 2, per_cli: int = 2) -> list[RunRecord]
def summarize_call_log(path: Path) -> CallLogSummary    # .handed (Handed) .render_calls .fix_rounds .invalid_input_errors
def count_readbacks(adapter: AgentAdapter, transcript: Path, *, run_dir: Path, config: Config) -> tuple[int, int]

# bench/harbor.py
def export_harbor(task: Task, out_dir: Path, *, config: Config) -> Path   # bench export --harbor
```

- Matrix order: every cell runs once before any cell runs a second rep, and the order of cells is shuffled with `seed`, so no model always starts first and a stop leaves whole replicates. At most `parallel` runs at once and `per_cli` per CLI.
- Arms. The experiment's `shell` arm is the `raw` variant, `cli` is `tooled` and `mcp` is `mcp` (TOKEN_EFFICIENCY.md section 4.2). The guide setting is a separate axis: with `guide` on, the handoff carries `guide_for(variant, profile)` (the profile's guide for `tooled` and `mcp`, `SHELL_GUIDE` for `raw`, which states `quality`'s numbers and is 376 tokens) and the record stores its sha256 as `guide_sha256`; with it off, `guide_sha256` is `None`. `bench run --guide on|off` (default on) and `bench run --profile lean|quality|max` (repeatable) fill the matrix. The record stores the canonical profile (`token_min`, `quality_max`, `token_max`), and the mcp variant's server gets the same `--profile`.
- `run_one`: make and check the run folder (`make_run_dir`, `assert_isolated`), copy the task files and lock the footage read-only, `write_handoff`, start the adapter's command with the process in its own group, stream the transcript to `transcript.jsonl` and stderr to `stderr.txt`, stop the group at the wall-clock limit (60 minutes; 75 for a recap task), at a turn limit counted the same way for both CLIs, or at the token budget, and record `capped_by`. After the agent exits, the harness renders the agent's `edl.json` with M5's `render` when the variant has cutscene's renderer (`rendered_by="cutscene"`), or takes the agent's files (`"agent"`), then runs M8's `run_checks` itself. Nothing the agent wrote about its own checks counts. A batch task (`Task.outputs` N above 1) asks for N outputs in `out/1/` to `out/N/`; the harness renders and checks each and records `outputs_planned`, `outputs_finished` and `outputs_passing`.
- The token budget (TOKEN_EFFICIENCY.md section 2.12, rule 21). `bench run --budget-tokens N`, or `budget_tokens` in the config. Before each run the runner prints M9's estimate for the spec (tokens by type as a labeled range with its run count, then dollars, then minutes) against N. When the top of the range is over N it asks on a terminal, and otherwise raises `Refused(code="over_budget")` naming the top of the range, unless `--yes` was given. During the run it passes every transcript line to the adapter's `usage_so_far` and stops the process group the first time the total passes N, so it stops within one usage event. The record says `outcome: token_limit`, `capped_by: tokens`, `budget_tokens: N`, keeps the tokens spent and never counts as a pass. Profile defaults through `run_budget`: `lean` with no budget gets twice the top of the estimate's range (a budget at the top would stop 1 ordinary run in n + 1); `max` with no budget is refused with `budget_required`, and its brief states the budget and the stop at 90%; `quality` has none unless one is set. A capped run is reported as capped, never as a pass and never as the model's failure.
- The dollar reserve (DESIGN.md section 10.3). `bench run --cap-usd X` makes `run_matrix` call M9's `estimate(..., cap_usd=X)` for each spec before starting it; when the estimate's `over_cap` is true it asks on a terminal and otherwise raises `Refused(code="over_cap")` naming the estimate's high end, unless `--yes` was given. With no `--cap-usd` there is no cap, which is how comparison suites run (their dollars are logged, not limited). The `estimate_cost` tool takes no cap and never sets `over_cap`.
- The estimate. Call `estimate(model, harness=..., features=features_for(...), history=relevant_history(records, family=task.family, harness=...), cap_usd=...)` and store `record.extra["features"] = features.model_dump()` on every record, the same object it estimated with (M9 notes 1 and 2). Ignore `*.lock` files beside ledgers.
- What the agent sees. The run folder gets the handoff (`instruction.md` with its fields filled), `task.toml`, the tools for tooled variants and the footage, read-only. It never gets `solution/`, `broken/`, `checks.toml`, a quality map or anything else from the harness folder, and `assert_isolated` runs after the copy as well as before it.
- The handoff is cache-friendly (rule 17). It holds no date, time, run id, random id, absolute path or temporary path; paths in it are relative to the run folder. The same task, pack, profile, guide setting, budget and footage give the same bytes, so `brief_sha256` is equal across the repetitions of one cell. The pack's part is `render_brief(pack, task=task, profile=profile, budget_tokens=...)` with 2,000 tokens for a talking-head task, which keeps the corrections section (the example brief is 1,414 of 1,500), and the M10 default otherwise.
- Clip choice and framing (aesthetic family; DESIGN.md section 11.4, DECIDED.md Nov 24). B1 also owns `bench/quality.py`:

  ```python
  class QualitySpan(Model):     # one graded span of one footage file
      file: str                 # path relative to the set root, as in SetManifest.files
      start_s: float; end_s: float
      grade: Literal["good", "usable", "reject"]
      reason: str               # one sentence; a reject names what makes it one
      subject: tuple[int, int, int, int] | None = None   # [x, y, w, h] in display pixels that a frame of this span must keep
  class QualityMap(Model):      # quality/1
      set: str                  # SetManifest.name
      set_sha256: str           # SetManifest.sha256(); a map is valid only for the set it was made on
      spans: list[QualitySpan]
      agreement: str | None = None   # how often the map agrees with the footage owner's own picks, e.g. "41 of 48"
  def load_quality_map(path: Path) -> QualityMap
  def score_clips(edl: Edl, qmap: QualityMap, *, media: Mapping[str, MediaInfo]) -> list[CheckOutcome]
  ```

  A map is written for a footage set, not a task, and is stored beside the set's manifest under the harness folder (`<sets root>/<set name>.quality.json`), never inside the folder handed to the agent. `score_clips` returns two outcomes, `clip_quality` (the share of the edit's used source seconds, storyline and cutaways, that fall in `reject` spans; it fails on any reject second) and `framing` (every segment whose source span has a `subject` keeps that box inside `edl.effective_crop` at the segment's start, middle and end, per rendition), both with layer `brief` and `hard: false` until `agreement` is filled in and the methodology reports it. Both stay soft until a later contract flips them after the methodology reports the agreement; no field of `QualityMap` records that review. The brief of every aesthetic task says that clip quality and framing are scored and what makes a clip a reject, and the map stays hidden (DESIGN.md section 5.12). `run_one` appends the two outcomes to `RunRecord.checks` when the set has a map, and B2 prints them as their own column in the aesthetic family's table. The generated set ships no map; `tests/bench/test_quality.py` builds one for it in the test (a reject span on `wide`, a subject box on `talk`) and checks both outcomes on an edit that uses the reject span and one that crops the subject out.
- The revision round (DESIGN.md section 11.7). B1 also owns `bench/revision.py`; the `revision` task gives every model the same base cut (its `edl.json` and render) and the same `notes/1` file:

  ```python
  def revision_checks(base: Edl, revised: Edl, notes: Notes, *, base_receipt: Receipt | None = None,
                      revised_receipt: Receipt | None = None) -> list[CheckOutcome]
  ```

  It returns four outcomes, layer `brief`, all hard: `revision_answered` (every note has a `NoteAnswer` whose status is `done` or `partly`, and `notes.edl_sha256`, when set, equals `edl_sha256(base)`), `revision_direction` (each answered note changed the thing its `segment` or time range names in the direction `FIX_TYPES` gives for its `fix`, measured on the two edits; `other` is skipped and counted), `revision_untouched` (every segment, overlay, cue and bus no note names has the same canonical JSON in both edits), and `revision_voice_unchanged` (when every note's `fix` is `music`, the voice stem's sha256 in the two receipts is equal; skipped otherwise). The full spec still passing is M8's `run_checks` on the revised render, and the check set not shrinking is M8's `check_set_for`, which raises `check_set_loosened`. `run_one` appends the four outcomes to `RunRecord.checks` for the `revision` task. Tests in `tests/bench/test_revision.py`: a revision of `examples/edl/talking_head.json` that answers `examples/notes/revision.json` passes the first three and skips `revision_voice_unchanged` (its notes touch more than music); a revision that only lowers `audio.music.gain_db`, answering one `music` note, passes `revision_voice_unchanged` on two draft renders; one that also moves an unnamed segment fails `revision_untouched`; one that trims the wrong way fails `revision_direction`.
- Outages (`Usage.outage` set) are saved as `aborted_outage` with `scored=false`, and the run is retried after `resets_at` or 30 minutes, at most 4 attempts and 8 hours in all. Every attempt goes to the ledger.
- The record (TOKEN_EFFICIENCY.md sections 3.1 and 3.5, rules 19 and 30). Identity from the `RunSpec` (with the canonical `profile`), `brief_sha256`, `guide_sha256` and `footage_manifest_sha256`; times; outcome and `capped_by`; `cost.ledger.apply_usage` with `cost.prices.load_snapshot()`; and, from 8.0 item 7:
  - `requests` is `len(usage.request_input_tokens)` and `first_request_input_tokens` its first entry, when the transcript gives per-request sizes; otherwise both are `None`. Claude usage rows are deduplicated by message id and request id (M9 does this); Codex totals come from per-response records.
  - `subagents` from `Usage.agents`, one entry per agent, each in the run's total.
  - `codex_credits` from M9's `credits_for` for a Codex model on the rate card, labeled computed from published rates.
  - `plan_share_pct` with `plan_window`, `plan_resolution_pct` (1.0 on Codex, 0.1 on Claude Code's status line) and `plan_overlap`; when another run on the same CLI overlapped, `plan_share_pct` is `None` and `plan_overlap` true.
  - `handed`, `render_calls`, `fix_rounds` (render or check calls that follow a call whose `ok` was false) and `invalid_input_errors` from `summarize_call_log` on the run's call log (`CUTSCENE_CALL_LOG` in the run folder), skipping X1's header line and taking `Handed.tool_list_tokens` from it.
  - `readbacks` and `readback_tokens` from `count_readbacks`: agent tool calls (shell or file reads) whose arguments name a file under the run's cache or output folder that a cutscene result printed, or a detail file name of section 5, with their result sizes.
  - `pool_clips` and `pool_minutes` from the footage manifest; the outputs counts for a batch task; `budget_tokens` and `limits.tokens`.
  - `load` (concurrent runs, 1-minute load average at start and every 5 minutes, disk), `capabilities` from `probe_capabilities`, `check_set` and `checks` from M8's `to_outcomes`, `outputs` with hashes, and the estimate made before the run as `EstimateRef`.
  - Written with S1's `write_result`.
- Isolation: Claude Code starts with `--safe-mode` (or `--bare` with an API key), a settings file that denies the harness folder, other runs and the original footage, and `--output-format stream-json`; Codex with `exec --json --ignore-user-config` and a `CODEX_HOME` inside the run folder. Codex does not run with `--ephemeral`, because its rollout file under `CODEX_HOME/sessions/` is what carries the rate-limit window and per-request sizes (M9 note 3); the adapter passes that file to `parse_codex`, and it stays inside the run folder. The adapters port the earlier harness's command builders and flags. The mcp variant starts `cutscene mcp --root <run dir> --root <footage> --out <run dir>/out --no-user-config --profile <profile>` with the run folder as its working directory.
- `oracle` copies the task's solution, `broken` the task's negative control, `mock` writes a fixed edit with no model and no network and emits a scripted stream of usage events, and `auto-editor` runs the auto-editor CLI on cleanup tasks when it is installed (`available()` says why not otherwise). The four need no API key, so the whole loop runs offline with them.
- `ping` runs, for each installed CLI: the capability probes (a real image-tool call, a 1-second HDR route encode, a plate render); the MCP read fence (the agent is asked to probe the canary file in the harness folder; the envelope must say `refused` and the canary string must not appear in the transcript); the first-turn token overhead of `cutscene mcp`, measured with and without the server; whether Claude Code runs a tool search before its first cutscene call; and, in each result mode, whether the model receives a result exactly once: the agent repeats a value that appears only in `result.rows` of a probe result of 1,000 tokens or more, and the next request's input must grow by less than 1.5 times what a control turn adds when the agent prints the same text from a file in the same session. It prints one line per probe and returns 0 when every probe passed. It spends tokens, so no test calls it with a real CLI.

Settled at integration (B1's notes):

- `AgentAdapter` has optional hooks the runner calls when present: `prepare(run, run_dir)`, `cleanup(run_dir)`, `usage_files(run_dir)` (Codex rollout files, tailed so the token stop works within one usage event), `renders_itself` and `image_tool`. `run_one` and `run_matrix` take keyword-only `yes`, `cap_usd`, `ask`, `say` and `sets_root`, and `run_matrix` also `sleep` for tests.
- The read fence denies the siblings of each allowed path, never a whole parent, and opens cutscene's shipped `packs/`, `prices/` and `schema/`; the sets folder, the original set and the ledger's folder are denied too. With `parallel` above 1 every first run folder is made before any run starts, so each run's fence lists the others; a retry folder made later is outside the fences of runs already going.
- The brief tells tooled and mcp agents to pass `task.toml` as `spec`, because the task folder is never in reach. Before an agent starts, each run's cache is seeded with its clips' transcripts, re-keyed to the clone's fingerprint, because mlx-whisper cannot reach Metal inside macOS's sandbox (M2 now reports that as `unavailable`, feature `asr`).
- `fix_rounds` counts a render or run_checks call whose previous call returned `ok: false`; an error envelope without `ok` does not count. Readbacks count reads of files cutscene wrote under the run's `out/` (cache included), any 16-hex cache file name and any detail file of section 5, never the agent's own `edl.json`, `post.json`, `notes.json` or `report.md`.

Tests: every task in `tasks/` loads, carries the canary, and its solution passes and its broken control fails its `must_fail` checks on the generated set with the `oracle` and `broken` adapters (marked `slow`); `build_matrix` puts every cell's first rep before any second rep; `assert_isolated` refuses a folder under a parent that holds `CLAUDE.md`; a mock run produces a `RunRecord` that validates, with `tokens.total` 0 and `outcome` finished; a transcript fixture with a usage-limit line produces `aborted_outage`, `scored: false` and a retry; a run killed at its time limit records `capped_by: time`; `verify_set` finds a changed byte. In `tests/bench/test_budget.py`: a mock run whose usage events pass N stops within one event and records `outcome: token_limit` and `capped_by: tokens`; `run_budget` gives `lean` twice the estimate's top and refuses `max` without a budget; an over-budget estimate without a terminal or `--yes` is refused with `over_budget`. Also: a run started with `--profile lean` records `token_min` and its mcp command carries `--profile lean`; the handoffs of reps 1 and 2 of one cell have equal bytes and match no date, time or absolute-path pattern; `guide_sha256` is `profiles.guide_sha256(profile)` with the guide on and `None` with it off; a Claude transcript fixture gives `requests` and `first_request_input_tokens`; a call-log fixture gives `handed`, `render_calls`, `fix_rounds` and `invalid_input_errors`, skipping the header; a transcript fixture gives the expected `readbacks`; the Codex command has no `--ephemeral` and its `CODEX_HOME` is inside the run folder.

### B2 bench review and reports

Files: `bench/review.py`, `bench/report.py`, `bench/grid.py`, `bench/regrade.py`, `bench/templates/review.html`, `tests/bench/test_review.py`, `test_report.py`, `test_regrade.py`. Commands: `bench review`, `bench report`, `bench grid`, `bench regrade`, `bench verify`, `bench leaderboard`.

```python
# bench/review.py
def build_review(records: Sequence[RunRecord], out_dir: Path, *, seed: int = 0,
                 duplicate: bool = True, per_run: int | None = None) -> ReviewPage   # .html .codes (code -> run_id and output, kept out of the page) .n
def serve_review(out_dir: Path, *, port: int = 0) -> None  # 127.0.0.1 only
def import_scores(scores: Path, ledger: Path, *, judge: str) -> list[RunRecord]   # writes reviews and the export's sha256
def reveal(out_dir: Path) -> Path                          # reveal.md; refuses until scores are imported

# bench/report.py
def write_report(records: Sequence[RunRecord], out_dir: Path, *, title: str = "cutscene results",
                 prefix_tokens: int | None = None) -> ReportFiles
class ReportFiles(Model): scoreboard_md: str; scoreboard_csv: str; runs_csv: str; failures_md: str
                          cost_md: str; readme_table_md: str; profiles_md: str; pools_md: str
                          dial_svg: str | None; batch_svg: str | None
class TokenRatio(Model):
    ratio: float; low: float; high: float; df: int; s: float; n_a: int; n_b: int; detectable: bool
    requests_a: float | None; requests_b: float | None          # median requests per run
    first_request_a: float | None; first_request_b: float | None
    def text(self, *, a: str, b: str) -> str                 # "0.36 (0.30 to 0.43), 6 runs against 6, ..." or "no detectable difference at this n"
def token_ratio(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], *, alpha: float = 0.05) -> TokenRatio
def permutation_p(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], *, seed: int = 0) -> float | None
def tokens_at_prefix(record: RunRecord, prefix_tokens: int) -> int | None   # total + (P - first request input) x requests

# bench/grid.py
def build_grid(records: Sequence[RunRecord], out: Path, *, times: Sequence[float] = (0.0, 0.25, 0.5, 0.75),
               config: Config) -> Path                    # one PNG: a row per output, frames at fractions of its length

# bench/regrade.py
def regrade(records: Sequence[RunRecord], *, config: Config, style: str | None = None) -> list[RunRecord]
def verify_submission(folder: Path, *, config: Config) -> VerifyReport           # .ok .problems
def leaderboard(records: Sequence[RunRecord], out: Path) -> Path
```

- The review page is static HTML. It shows each output under a 4-character code, never a model name, a profile, `reason`, `quote` or any agent prose; the profile is hidden the same way as the model. `would_post` is scored on the video with the post copy hidden; the copy is scored second; each rejection asks whether its reason is stated in the brief; each item asks "which CLI made this?"; one output appears twice under two codes when `duplicate` is true. A batch run puts each output on the page as its own item; with `per_run` set, a seeded random `per_run` of a larger batch's outputs (TOKEN_EFFICIENCY.md section 4.8: all 4 of a 4-output batch, 4 of a 12-output batch). Scores export as JSON; `import_scores` stores them as `Review` entries, rewrites each changed record in the ledger it came from (`write_ledger`, S1 note 8) and records the export's sha256 before `reveal` may run.
- Definitions (TOKEN_EFFICIENCY.md section 3.1). A finished edit is an attempt that ended on its own with its deliverables present; a passing edit is a finished edit whose hard checks pass in the harness's rerun. Tokens per finished edit is the finished attempts' total tokens divided by their number, printed with the median, the range and n. Tokens per passing edit is the total tokens of every attempt in the cell that was not an outage, failed and capped ones included, divided by the number of passing edits, or "n/a (0 of k)". Tokens per would-post edit is the same total divided by the edits a blind judge would post, or "n/a (0 of k)". Uncached tokens are total minus cache read, and the cached share is cache read over total.
- The scoreboard (`scoreboard_md`, `scoreboard_csv`). One row per model, task, arm and profile, printed per family (talking-head, aesthetic) and then overall. Columns: passed (hard checks), would post (blind), total tokens per finished edit with the cached share, uncached tokens, tokens per passing edit, tokens per would-post edit, list dollars per finished and per passing edit, plan share, images seen (tokens), fix rounds, requests, turns, minutes per passing edit, and for the aesthetic family the `clip_quality` and `framing` outcomes (counts, labeled soft until the quality map's agreement is reported). `cost_md` gives tokens by type for the same rows in `TOKEN_TYPES` order, with cache writes split by lifetime.
- Rules for every table:
  - Cells under 10 runs print counts through `stats.rate_text`, never percentages.
  - Rows are grouped by vendor and sorted by list dollars per passing edit inside a task. No column ranks tokens across vendors, and Claude and Codex token counts never share a ranking.
  - An empty plan-share cell reads "not measurable", never 0; a computed Codex credit figure is labeled as computed from published rates.
  - Every table names its check set as `name@version` with the first 8 characters of its hash, and the raw arm's label where `variant` is `raw`.
  - Footnotes carry the price snapshot date, the tokenizer note (Claude 4.7 and later count about 30% more tokens for the same text), the meaning of the input fields (Claude's input excludes cache reads and writes; Codex's includes cached input), the cache multipliers, the plan-share resolution, any concurrency flag (`plan_overlap`, `load`), and each row's median first-request input tokens with the projection rule.
  - Profiles print as `profiles.label` ("lean (token_min)"); variants as "variant lean".
- Per profile (`profiles_md`, section 3.6). Rows in the order `quality`, `lean`, `max`. No profile's token figure is printed without its pass count and would-post count on the same row, and a `lean` or `max` row is printed only beside the `quality` row of the same model and task; without one it is left out and the table says how many rows were left out and why. The headline sentence has one form: "lean (token_min) used X times quality's tokens (interval), passed k of n against m of n, and a blind judge would post j of n against i of n", and the same for `max`. "max bought quality" is printed only when its would-post count beats `quality`'s with Fisher's exact p below 0.05 (`stats.fisher_exact`); otherwise "no detectable gain at this n".
- Per pool size and per batch (`pools_md`, section 3.7). Every row carries its pool's clips and minutes. A batch row prints tokens per finished, passing and would-post output and "k of N finished, j passed, i would post". `dial_svg` draws total tokens against pool clips, one series per arm and model, with n and the would-post count at each point; `batch_svg` draws tokens per passing output against outputs per run. Both are written as plain SVG with no plotting dependency, print points only, and draw no line through a series with fewer than three pool sizes or batch sizes. Each is `None` when the records hold no such series.
- Comparisons of tokens (TOKEN_EFFICIENCY.md section 4.7). `token_ratio` takes the run totals of each side's cells, works on log totals with a cell-means model, pools the within-cell standard deviation s over all the cells of both sides, and returns the ratio of geometric means with a two-sided t interval on the pooled degrees of freedom. When the interval includes 1 the text says "no detectable difference at this n" and nothing is ranked. Every ratio prints the median requests and the median first-request input tokens behind each side. `permutation_p` shuffles arm labels inside each stratum as the repeat check, and returns `None` for 3 runs against 3 alone (20 arrangements, smallest two-sided p 0.10). Tokens are compared inside one model only. Pass counts use `stats.compare(..., a=, b=)` with the model names and `paired_bootstrap` under the rules of DESIGN.md section 11.5.
- `prefix_tokens`, when given, adds a column of tokens at that prefix (`tokens_at_prefix`), labeled expected, because it holds turns and caching fixed.
- `readme_table_md` leads with tokens per passing edit, with tokens per finished edit beside it, total tokens with the cached share, list dollars, and the weekly window where it was measured. It labels total tokens as volume that is mostly discounted cache reads, states the median first-request input tokens the figures were measured at, and labels every figure that was not measured as expected.
- `regrade` reruns M8's `run_checks` on saved outputs with `load_check_set(record.check_set.name@version)` and the record's spec, never the current defaults. For the house set it rebuilds the resolved set with `house_check_set(record spec)` plus `check_set_for`'s pack entries and compares `check_set_sha256`, because `load_check_set("house@1")` returns the raw file, whose params override a spec (M8 note 5). It returns records with new `checks`. With `style` (a `style.json` path, a reference id or a pack name) it also scores each output with R1's `match` and fills `style_within`, `style_applicable`, `style_closeness`, `style_worst_group` and `style_weights`; reports print closeness with the label "unvalidated" and the within count first. `verify_submission` reruns the checks on a results folder and rejects any output whose hash differs from its record.
- New record fields are read through one helper that takes the field and falls back to `record.extra` (section 8.0).

Settled at integration (B2's notes): `build_review`, `build_grid` and `regrade` take a keyword `roots: Sequence[Path] = ()` where run folders are searched, after `record.extra["out_dir"]`; `import_scores` takes `review_dir` for an export saved elsewhere. `regrade` reads the spec from `record.extra["spec"]`, then `extra["task_dir"]`, then the installed task, and keeps the harness's own outcomes (`clip_quality`, `framing`, the revision checks) after M8's. Groups are formed by footage pool before latest attempts are taken. The six commands print one compact envelope; they are commands, not tools, so `RESULT_BUDGETS` has no row for them. The profiles headline prints the token ratio in its one form; the scoreboard's arm ratios print the median requests and first-request input tokens.

Tests: the review page of three mock records holds no model name, no profile and no `reason` text; one record appears under two codes; a 12-output batch with `per_run=4` puts 4 of its outputs on the page, the same 4 for the same seed; `reveal` before `import_scores` is refused; the scoreboard of a fixture ledger prints "2 of 3" for a three-rep cell and has one section per family and per profile; three passing runs of 1.0M, 1.2M and 3.0M tokens give 1.73M per finished edit and per passing edit with a median of 1.2M, and a cell with no pass prints "n/a (0 of 3)"; a `lean` row without a `quality` row is left out and counted; 6 of 6 against 1 of 6 prints "max bought quality" (p = 0.015) and 6 of 6 against 2 of 6 prints "no detectable gain at this n" (p = 0.061); a Claude row and a Codex row of one task fall in separate vendor groups; an empty plan share prints "not measurable"; `token_ratio` on totals of 0.5M, 1M and 2M against 1M, 2M and 4M gives 0.500 with an interval of 0.104 to 2.407 and "no detectable difference at this n", and on cells (1.0M, 1.2M, 1.1M) and (0.9M, 1.0M, 1.3M) against (3.0M, 2.6M, 3.4M) and (2.8M, 3.3M, 2.9M) gives 0.360 with 0.302 to 0.429; `dial_svg` draws no line for a series of two pool sizes; `regrade` of a record reproduces its `checks` exactly; `regrade` with a style fills the five style fields on a generated render; a changed output byte fails `verify_submission`.

### P1 photo

Files: `photo/__init__.py`, `photo/decode.py`, `photo/render.py`, `photo/checks.py`, `tests/photo/test_photo.py`. Commands: `photo validate`, `photo render`, `photo check`. No tool: the twelve slots are full, and the edit loop for a carousel uses `contact_sheet`, `load_context` and these commands.

```python
# photo/decode.py
def open_image(path: Path) -> "PIL.Image.Image"           # EXIF orientation applied; HEIC through pillow-heif, raw through rawpy
# photo/render.py
def load_post(ref: str | Mapping[str, Any] | Post, config: Config | None = None) -> Post   # InvalidInput with issues
def validate_post(post: Post, *, config: Config, spec: PhotoSpec | None = None,
                  pack: PackBundle | None = None) -> ValidationReport
def render_post(post: Post, out_dir: Path, *, config: Config, pack: PackBundle | None = None,
                overwrite: bool = False) -> PostResult    # .slides (paths) .cube .post_json .receipt
def export_cube(look: Look, path: Path, *, config: Config, pack: PackBundle | None, size: int = 33) -> Path
# photo/checks.py
def check_post(out_dir: Path, *, config: Config, spec: PhotoSpec, check_set: CheckSet | None = None) -> CheckReport
```

- Slides are cropped in display orientation (`edl.snap_crop`), resized to the post's size, then graded through M6's `apply_look` (the order the video renderer uses: grain and sharpening survive, measured fine-detail deviation 11.47 against 9.34 when graded before the resize, and it runs 5.3 times faster; color results are the same either way) and written as sRGB JPEG with an ICC profile, quality 92, `NN_<slide id>.jpg`. `post.json` and a `receipt.json` (source fingerprints, crops, look, output hashes) go beside them. Existing files need `overwrite`.
- Validation rules use the `Issue` shape and the same pointers: crop inside the photo, crop at the post's shape within 1 px, even crop values, look exists and passes M6's `check_look` (look values written as numeric strings are checked as numbers), slide count within the spec, caption length, hashtag count, alt text on every slide, cover names a slide.
- `check_post` runs the earlier harness's 12 carousel checks (slide count, sizes, sources and crops, cover, caption, alt text, grade recipe, storyboard, hidden brand-voice terms only where the brief states them, report, originals untouched), the ΔE spread across slides (M6's `lab_patch` and `delta_e2000`), and a person-box check that needs `cv2` and is skipped with the install command when it is missing. Check names are `photo_<name>`.
- HEIC without pillow-heif and raw without rawpy raise `Unavailable` with the install command.
- Token rules (section 2; TOKEN_EFFICIENCY.md section 6). Each command prints the registry's compact envelope (`Envelope.to_compact_dict()`, failures through `envelope_for_exception`), one JSON line when stdout is not a terminal, and exits with `Envelope.exit_code()`. `photo validate` returns `ok`, `errors`, `warnings?`, at most `ISSUE_LIMIT` issues and a `validation/1` detail file when issues were cut: at most 60 tokens valid plus 90 per issue. `photo render` returns the slide count, at most `LINE_LIMIT` slide paths with the count left out, the cube, `post.json` and the receipt path, within 300 tokens, and puts its readback in `verified`. `photo check` returns `ok`, `passed`, `failed?`, `total`, the check set, at most `LINE_LIMIT` problems and `checks.json`: 120 tokens when all pass plus 80 per problem, and under `max` (`checks_detail`) every check with its measured and wanted value at 40 more tokens each. The budgets are T1's `RESULT_BUDGETS` rows for these three commands.

Settled at integration (P1's notes): OpenCV 5 ships no person detector, so `photo_person_box` uses HOG and the Haar face cascade under OpenCV 4, YuNet under OpenCV 5 when `face_detection_yunet_2023mar.onnx` is in `<user cache>/models/opencv/`, and otherwise skips with a reason naming both routes (it is soft). No command downloads that model yet. Raw files need `rawpy`, now in the `photo` extra. `photo render` prints slide names relative to `out_dir`; `post.json` in the output folder writes every crop out, defaults included; without a spec `photo check` holds the slides to the post's own size and `PhotoSpec`'s other defaults, and with `--task` the task's photo spec and check set apply. The render readback compares the file's sha256 and 8x8 block means (limit 2.0 levels), so an allowed grain look is not read as a failed write.

Tests: `examples/post/carousel.json` validates and renders on the generated photos at 1080x1350 with the EXIF-rotated photo upright; the frame id read from each slide matches its source photo; a crop past the edge fails with a fix that passes; the ΔE spread of one look on three photos is under the limit and of three different looks is over it; each command's envelope on the generated photos is within T1's `budget_for` row, and a refused path is within 500 tokens.

### R1 reference edits

Files: `reference/__init__.py` (registers the two tools and the `refs` commands), `reference/models.py`, `reference/fetch.py`, `reference/shots.py`, `reference/measure.py`, `reference/match.py`, `reference/rules.py`, `reference/brief.py`, the private package `reference/_detect/` (media, text, zoom, color, audio, overlay, evidence, profile, targets), `reference/ocr/vision_ocr.swift` (package data), `tests/reference/test_*.py`. Tools: `reference_analyze`, `style_match`. Commands: `refs add`, `refs list`, `refs show`, `refs rm`, `refs merge`.

REFERENCE_EDITS.md revision 2 is the specification for the target table (section 3.3), the analyzer (sections 3.7 and 3.8), confidence, tolerance and merging (3.6), the evidence files (3.5), the brief section (4.2), the validator rules (4.3), the score (6.1) and the policy (2.5). Where it and this file differ on a name, a signature or a file, this file wins, and every target name comes from `STYLE_TARGETS` (8.0 item 8).

```python
# reference/models.py
class UrlClass(Model): host: str; allowed: bool; reason: Literal["ok", "use_file", "not_one_video"]
class FetchedReference(Model): path: str; url: str; platform: str; ytdlp_version: str; sha256: str
class Boundary(Model): frame: int; time_s: float; kind: str; confidence: float; scores: dict[str, float]
class TargetMatch(Model): name: str; unit: str; target: float; tolerance: float; measured: float | None
                          within: bool | None; distance: float | None; confidence: float
class ReferenceProfile(Model)   # reference/1: source, twelve groups of measures, traits, unmeasured (REFERENCE_EDITS.md 3.4)
class MatchDoc(Model)           # match/1: section 5's fields plus closeness, worst_group, coverage, weights, groups, applicable, unmeasured
class Analysis(Model): style: StyleTargets; path: str; summary: str; shots: int; ref: str; profile: str
                       unmeasured: list[str]; pack: str | None
class Match(Model): score: float; measured: int; total: int; misses: list[TargetMatch]; path: str
                    closeness: float | None; worst_group: str | None; coverage: float; unmeasured: list[str]

# reference/fetch.py
FETCH_HOSTS: tuple[str, ...]    # pinterest.com, its country domains and pin.it; every other host is refused
def classify_url(url: str) -> UrlClass
def find_ytdlp(config: Config) -> tuple[str, str] | None     # (executable, version) of the person's own yt-dlp
def fetch(url: str, *, config: Config, approved: bool = False) -> FetchedReference
# reference/shots.py
def detect_shots(path: Path, *, threshold: float = 3.0) -> list[float]   # cut times from pts_time; threshold in scdet units
def detect_boundaries(path: Path, *, config: Config) -> list[Boundary]
# reference/measure.py
def measure_style(video: Path, *, config: Config, cuts: Sequence[float] | None = None,
                  words: Sequence[Word] | None = None) -> dict[str, float]   # unmeasured targets are absent, never 0
def analyze(video: str, *, config: Config, out_dir: Path | None = None, pack: str | None = None,
            own: bool = False, show_agent: bool = False, platform: str | None = None,
            span: tuple[float, float] | None = None, words: Sequence[Word] | None = None,
            asr: bool = True, fetched: FetchedReference | None = None) -> Analysis
# reference/match.py
WEIGHTS = "prior-1"
GROUP_WEIGHTS: Mapping[str, int]   # pacing 4; captions look 3; color 3; captions cadence, punch-in, rhythm, loudness, music, open and close 2; graphics, transitions, framing 1
def compare(target: StyleTarget, measured: float | None) -> TargetMatch   # the one definition of "within": abs(measured - value) <= tolerance
def merge(styles: Sequence[StyleTargets]) -> StyleTargets
def match(video: Path, style: StyleTargets, *, config: Config, edl: Edl | None = None) -> Match
# reference/rules.py
def style_issues(edl: Edl, layout: Layout, style: StyleTargets, *, pack: PackBundle | None = None,
                 beats: BeatGrid | None = None, words: Sequence[Word] | None = None,
                 reference_hashes: frozenset[str] = frozenset()) -> list[Issue]
def reference_hashes(config: Config) -> frozenset[str]    # sha256 of every cached reference not measured with own
# reference/brief.py
def render_style_section(style: StyleTargets, *, budget_tokens: int = 600) -> str
def pack_toml_values(style: StyleTargets) -> dict[str, Any]   # the "# measured" keys of a session pack
```

Getting a reference in, in this order:

1. A saved file: the person's own export, or a video saved with a platform's own download button. This is the only path an agent can use, over the CLI or MCP.
2. A screen recording the person made of normal playback is a saved file. cutscene starts no recording. Frame times come from timestamps (`pts_time`), so a variable frame rate is measured correctly. A file whose sampled frames are all below luma 16 is refused with `protected`, since protected playback records as black.
3. A URL, off by default. `fetch` refuses every URL with `use_file` unless `approved` is true, and only `cutscene refs add URL --fetch` passes it, after stdin is found to be a terminal, a four-line notice is shown (the URL, the platform, that the platform's terms prohibit automated copying without permission, that the file is deleted after measurement) and the person types the platform's name. The tool `reference_analyze` never passes it, so no agent can start a fetch, and over MCP every URL is refused. With approval:
   - The URL must be https on a host in `FETCH_HOSTS` (the host equals `d` or ends with `.d`). YouTube, TikTok, Instagram and every other host are refused with `use_file` (REFERENCE_EDITS.md section 2.4: YouTube's player cipher is the access control the 1201 cases concern; TikTok and Instagram work only through browser impersonation). A playlist, board, profile or search URL is refused with `not_one_video`.
   - Metadata first: `yt-dlp --ignore-config --no-playlist -J --skip-download -- URL`; the fetch continues only when the extractor is Pinterest's own and the result is one video, else `unsupported_host`. Then the download command of REFERENCE_EDITS.md section 2.3 (at most 720 px, 300 MB and the first 60 s, one request per second, into `<cache>/reference/tmp/<id>`), as an argument list.
   - The downloader is the person's: the `yt-dlp` executable on `PATH` or at `[reference] ytdlp`. cutscene ships no downloader extra and never names a command that installs one. Without it: `Unavailable(feature="fetch", code="fetch_missing")`, message "No yt-dlp is installed. Pass a file.", fix "Pass a file." This deliberately departs from section 4.1's rule that a fix names an install command. A yt-dlp older than 30 days draws a warning with its age.
   - No cookies, no login, no impersonation, no proxy, never `--allow-unplayable-formats`; `--ignore-config` keeps a user's yt-dlp configuration from adding any. A fetch is refused while yt-dlp reports a loaded plugin. A DRM-only, login-walled or private result is refused with `protected`.
   - At most one fetch every 5 s and 10 a day, counted in a timestamp file under the cache.
   - Retention: the fetched file is hashed, measured and deleted, also when the measurement fails, with no option to keep it; its transcript, text-recognition output and frames go with it. No evidence sheet is written unless the person also passed `--show-agent`, and `captions.json` keeps times, boxes and counts but no text. A failed delete returns `contradiction` with code `media_not_deleted` and the path. `profile.json` keeps the URL, platform, fetch time, yt-dlp version and the file's sha256.
   - Open: DECIDED.md lists the fetch stance as needing Bryce, and REFERENCE_EDITS.md recommends decision 1 B, no fetch code in the public repository until a lawyer has read its section 2. `FETCH_HOSTS` is the one switch: if Bryce chooses B, the integrator empties it and removes the download path, and every URL then refuses with `use_file`, which the tests already hold. TikTok and Instagram stay refused until Bryce decides on impersonation.
   - Messages an agent can see name no fetch switch and no command that installs a downloader or an impersonation library. During development no agent runs yt-dlp against a platform, metadata included; tests use a stub executable that writes a generated clip.

The analyzer and its files:

- The pipeline is REFERENCE_EDITS.md section 3.7, steps 1 to 8: frame times from timestamps; the active picture from `cropdetect`, with letterboxing a trait; the color group unmeasured for an HLG or PQ reference; a streaming 270 px proxy read in chunks of about 240 frames with `scdet` scores on the side; hard cuts as a local `scdet` peak of at least 3.0 and at least 8 times a peak-excluded 25th-percentile baseline over 25 frames, confirmed by 35% of a 6 by 8 cell grid or a histogram distance of 0.25, with candidates at frames 0 and 1 dropped and a 2-frame minimum shot; transition windows and their classifier; English speech through M2's `transcribe_file` (skipped when `words` is given or `asr` is false); text and face rectangles at 4 frames per second through the Apple Vision helper, built once into the cache with `swiftc` and pinned to `VNRecognizeTextRequestRevision3`; punch-in fits with OpenCV ORB and RANSAC (`cv2` imported inside the function, from the `reference` extra), a fit rotated more than 2 degrees counted as unknown; persistent overlays, color per shot, audio (M3's `measure_loudness`, `beat_grid`, `speech_regions`), opening and ending. `[reference] max_seconds` is 60 until the memory test below passes. Speech and text recognition run one after the other.
- Targets: the 52 of REFERENCE_EDITS.md section 3.3 with their units, tolerances and base confidences, adjusted at run time as section 3.6 says. A target at confidence 0.3 or more is used (brief, validator, checks, count and, where its row says so, closeness); 0.2 is recorded and not used. A target the analyzer could not measure is absent and listed in `unmeasured` with the reason, never written as 0. `style.json` holds no text: no caption text, card text, first words or label read from a logo. `n` is the observation count, or the member count once styles merge.
- Without the text-recognition helper (Linux, or no compiler) the 22 caption, graphics, framing, first-frame and end-card targets are unmeasured with the reason and a warning; without a speech engine every caption target, `first_word_s`, `pause_max_s`, the music masks and `last_word_to_end_card_s` are. Neither is an error. Word-dependent targets from an engine other than mlx-whisper large-v3-turbo are capped at confidence 0.3 and their `method` names the engine.
- Stated limits, in the module docstring and in a warning where they apply: cuts less than 6 frames apart are not detected until gate (b)'s ladder measures the fixed detector; a caption plate that fades is timed where its text becomes legible, about the fade short; caption targets need English speech and macOS.
- Files under `<cache>/reference/<ref>/`, where `ref` is 16 characters of the cache key (the file's sha256, the analyzer version, the OS build, the Vision revision, the speech engine and model, the OpenCV version): `style.json` (`style/1`), `profile.json` (`reference/1`), `evidence/shots.json`, `evidence/captions.json` (text only for `--own`), `evidence/sheet.jpg` (one 180 px tile per shot, 4 columns, at most 16 tiles, each labeled with its time span) and `timings.json` (wall seconds and peak memory per stage). With `out_dir`, `style.json` and `profile.json` are also written there. Working files (the 16 kHz audio, the transcript, text-recognition lines, sampled frames) are deleted when the analysis ends, unless `--keep-work` was given for a saved file. The same file analyzed twice gives identical `style.json` apart from `timings.json`.
- Session packs (REFERENCE_EDITS.md section 4.1). With `pack`, the call creates or merges into `<output root>/packs/<pack>/`: `pack.toml` with every generated key marked `# measured` (a key whose marker the user removed is kept as written; colors are comments), `style.json` merged with `merge`, and no assets. A pack of that name in a configured pack folder makes the call `refused` with `pack_read_only`. Members are keyed by `ref`, so the same file twice counts once.
- The evidence sheet never appears in a tool result. M10 lists its path in `load_context`'s `reference_frames` only for a reference measured with `--own` or `--show-agent`.
- Person-only options. `--own` (the file is the person's own work: caption text kept, sheet allowed, exempt from `style.source_is_reference`), `--show-agent` (the sheet may reach the agent) and `--fetch` are flags of `cutscene refs add FILE_OR_URL [--pack NAME] [--out DIR] [--own] [--show-agent] [--fetch] [--platform NAME] [--span START:END] [--no-asr] [--keep-work]`, never tool inputs. Each works only when stdin is a terminal and is otherwise refused with `needs_person`. `--platform NAME` marks a file saved from a platform and sets its graphics and ending targets to confidence 0.2. `cutscene refs list | show REF | rm REF | merge REF REF ... --pack NAME` list, print (the brief section, the unmeasured list and the evidence paths; nothing is opened), delete and merge references.

The tools:

- `reference_analyze` takes `video` (a file in the read roots; a URL is refused with `use_file`), `out_dir` and `pack`. It calls `analyze` and returns `ReferenceAnalyzeOutput`: `style`, `source`, `duration_s`, `shots`, `targets` (a count; the list is in `style.json`), `summary` (at most ten lines naming the most confident targets, cut with `truncate_to_tokens` so the whole result stays at or under 400 tokens, and saying so in its last line when cut), `ref`, `unmeasured` (one line per reason with a count and the groups it covers, at most `UNMEASURED_LIMIT`) and `pack`. It reports progress at least every 5 s and checks for cancellation between stages; a cached analysis answers at once with `cached`. Its table annotations stand: `openWorldHint` stays true because the `refs add --fetch` path exists.
- `style_match` takes `video` (a rendered file) and `style` (a `style.json` path, a `ref` or a pack name). It returns `score` (targets within tolerance over applicable targets, REFERENCE_EDITS.md section 6.1, the number the `style_<target>` checks agree with), `measured` (applicable targets with confidence 0.3 or more), `total`, `misses` (at most `MISS_LIMIT`, confidence 0.3 or more, ordered by confidence x z / (z + 2); dropped from the end until the result fits 400 tokens, with a warning counting the rest), `detail` (the `match/1` file with every target), `closeness` (0 to 100, labeled "unvalidated" in `match/1` and in every report until the blind study of section 6.4 passes), `worst_group` and `unmeasured`. A coverage under 0.5 is a warning ("the score rests on 5 of 12 groups"). It behaves the same under every profile; the full table is the detail file.
- Errors: `refused` `use_file`, `not_one_video`, `unsupported_host`, `protected`, `needs_person`, `pack_read_only`, `path_outside_roots`; `unavailable` `reference_extra_missing` (feature `cv2`, fix `pip install 'cutscene[reference]'`) and `fetch_missing` (feature `fetch`); `error` `not_found`, `not_a_video` (no video stream, or under 2 s), `nothing_measured` (no target could be measured, as on a video with no picture change, sound or text; an audio-only file is `not_a_video`), `invalid_input` (a `style.json` that fails its schema, with a pointer), `fetch_failed` (yt-dlp's version and age, a reason of `rate_limited`, `not_found` or `extractor_error`, and the last line of its output; fix "Pass a file."), `cancelled`; `contradiction` `media_not_deleted`. Missing text or speech recognition is a warning, not an error.
- What R1 hands other modules after it lands (8.0 item 9): `style_issues` and `reference_hashes` for M4 (the `style.*` rules of REFERENCE_EDITS.md section 4.3 as warnings unless the pack marks a target hard, and `style.source_is_reference` as an error; a target under 0.3 makes no rule; when a style target and the task spec disagree the spec wins and the validator says so once); `measure_style` and `compare` for M8's `style_<target>` checks, cached so `run_checks` and a later `style_match` measure a file once; `render_style_section` (at most 600 tokens, targets as value plus or minus tolerance, only confidence 0.3 or more, a "Not measured" line), `merge` and `analyze` for M10.

Settled at integration (R1's notes): `style_issues` reads a relative source path against the working directory, so M4 hands it sources resolved through the roots. `cuts_per_minute` has two definitions: M10's `measure_edl_style` counts every boundary over the whole timeline, cards included, while R1 counts body cuts over body minutes without the end card, as a render is measured; reference targets are measured by R1 on both sides (8.0 item 9), so a check and `style_match` agree. R1 counts a card in the middle of an edit as a shot. The reference id key also holds the span, the given words, `asr`, `--platform`, `--own`, `--show-agent` and whether the file was fetched. `music_present` is measured without speech. Each analysis works in a folder of its own, so two analyses of one file at once (three profiles of one session) do not delete each other's files. A heartbeat reports progress at least every second while a blocking stage runs on the calling thread.

Tests (REFERENCE_EDITS.md section 7.1; each file under 60 s, fixtures rendered by cutscene from the generated set or built with ffmpeg lavfi and `xfade`):

- (a) Round trip: a known talking-head edit rendered on the generated set, analyzed with `fixtures/talk.words.json` through `words`, returns its cut frames exactly with no cut at frame 0 or 1 (a clip that opens with motion and no fade included), caption starts and ends within 1 frame and caption center within 0.01 of the frame (skipped with the reason where the Vision helper cannot build), punch-in scale within 0.02 and integrated loudness within 0.2 LU.
- (b) The seven-transition `xfade` fixture classifies 7 of 7 with windows and `transition_length_median_s` within 1 frame; a cut ladder finds every cut at the exact frame at 12 and 6 frames apart, and the counts at 4, 3 and 2 frames are written to the measurement file, not asserted.
- (d) Determinism of `style.json`; the cut-interval, picture-shift, brightness and gain ladders each raise their group's distance at every step; no unmeasured target yields a NaN or a 0; removing the captions, the logo or the music from a matching edit never raises `score`; `misses` holds no target under 0.3; a render matched against its own measured style scores 1.0, and against a style with half its shot length scores below 1.0 with the pacing miss first.
- (e) `reference_analyze` with `pack` creates a session pack; `render_style_section` of it is at most 600 tokens (tiktoken); `style_issues` draws the named `style.*` warnings on a broken edit and none on its solution, `style.source_is_reference` on an edit that uses the reference file, no graphic or end-card issue for a `--platform tiktok` reference, and no `style.first_word` issue for a reference measured without speech recognition.
- (f) Both results are at most 400 tokens, also with text and speech recognition both off and both unmeasured reasons listed; error envelopes are at most 500; a 12 s fixture is measured in under 60 s; a generated 180 s, 60 fps fixture stays under 2 GB peak resident memory (marked `slow`).
- (g) Every URL through the tool returns `refused` with `use_file`, over a CLI payload and over an MCP payload; a string test over the error table finds no fetch switch, downloader install or impersonation library in any agent-facing message; `--own`, `--show-agent` and `--fetch` are refused without a terminal; with neither `--show-agent` nor `--own`, no sheet path appears in any result; with a stub `yt-dlp` and a simulated terminal, YouTube, TikTok and Instagram URLs and their subdomains are refused, a pin that resolves to another extractor is refused, a second fetch within 5 s is refused, and after a fetch no media, sheet or caption text remains; with no `yt-dlp`, `unavailable` with `fetch_missing`.

Real-footage measurement: the finished reels of the rollout folder as references and the selects as edits, numbers only, with the 1-minute load average beside every timing.

### D1 demo

Files: `demo.py`, `examples/demo/` (the edit lists and the post the demo renders on the sample set), `tests/test_demo.py`. Command: `demo`.

```python
def run_demo(out_dir: Path, *, config: Config, media_root: Path | None = None,
             edits_dir: Path | None = None, progress: Callable[[float, float | None, str], None] | None = None) -> DemoReport
class DemoStep(Model):
    name: str; status: Status; elapsed_ms: int; summary: str      # summary: one line
    tokens: int                                                   # json_tokens of the step's compact envelope
    image_tokens: int = 0                                         # image_tokens["anthropic"] of a sheet
class DemoReport(Model):
    steps: list[DemoStep]; outputs: list[str]; elapsed_s: float; ok: bool
    profile: Profile; handed_tokens: int; image_tokens: int; call_log: str
```

- `cutscene demo [--out DIR]` runs the whole loop with no API key and no network, in under 60 s on GitHub's runners, in the guide's order: `probe`, `transcribe` (the fixture engine; the sample set ships its transcript fixtures), `beat_grid` and `load_context` on `example-studio`; one `contact_sheet` overview of the sample set; for each edit in `examples/demo/`, `render` with the task when `RenderInput` has `task` (8.0 item 5), and otherwise `validate_edl`, `render` and `run_checks`, at final quality and small sizes; `export` to SRT and to FCP 7 XML (and OTIO when installed); and `estimate_cost` for one model. Every step goes through `call_tool` with a `ToolContext` whose `call_log` is `<out>/calls.jsonl`, so the demo shows the same envelopes, and the same counts, an agent would get.
- It prints one line per step (name, status, seconds, tokens handed), then the totals: tokens handed, image tokens, "model tokens: 0 (no model runs in the demo)", the profile as `profiles.label`, and the paths of what it made. It runs under the configured profile.
- Every step's result is within its T1 budget; a step over budget is reported as a failed step.
- The sample set is `examples/media/` with `manifest.json` in `sample/1` (`SampleManifest`). Until a later job commits it, `cutscene demo` returns `unavailable` with code `sample_set_missing` and says so. The demo never falls back to the generated set: generated footage is for automated tests only and never appears in the README or the docs.
- CI. Once `examples/media/` is committed, `cutscene demo` runs on every push on both runners and must finish in under 60 s (DESIGN.md section 2). D1 reports the step; the foundation owner adds it to `.github/workflows/ci.yml` (8.0 item 10).
- `media_root` and `edits_dir` exist for the tests: `tests/test_demo.py` runs `run_demo` on the generated set with `examples/edl/`, and checks every step's status, the 60 s limit, that every step's tokens are within its budget, that the call log holds one line per step, and that `handed_tokens` is the sum of the steps' tokens. The README's visuals come from a run on the sample set only. The end-to-end test (`tests/test_end_to_end.py`) is the model for the loop, and a real talking-head edit took three passes against the checks, which is the loop the demo shows.

Settled at integration (D1's notes): `DemoReport.skipped: list[str]` names each step left out because the set has nothing for it (no transcript fixture, no captioned edit). The demo copies the set's files into its project folder (cutscene refuses to read a file with more than one link) and maps each edit's file name to an inline spec (`SPEC_BY_PREFIX`); with item 5 it renders through the compound render. The post in `examples/demo/` is not rendered: the step list has no photo step and P1 has no tool.

## 9. Seams

Every call that crosses a module boundary, in one place. The callee's signature is in its own section above.

| Caller | Callee | Call |
|---|---|---|
| every tool | registry | `@tool(name=...)`, `ToolResult(...)`, `ctx.report`, `ctx.check_cancelled` |
| M1 `probe` (loudness) | M3 | `measure_loudness(path)` |
| M1 `media_for_edl` | foundation | `resolve_asset(source.path, config, pack)` |
| M2 | M3 | `decode_mono(path)`, `short_term_rms(samples, sr)`, `speech_regions(samples, sr)` |
| M3 cache keys | M1 | `file_fingerprint(path, config)` (imported inside the call) |
| M2 `timeline_words` | foundation | `edl.source_to_output(seg, start_s, t)`, `layout(edl)` |
| M4 | M10 | `pack_for(edl, config)` |
| M4 | M1 | `media_for_edl(edl, config, pack)` |
| M4 | M3 | `beat_grid(music_path, config=config)` |
| M4 | M5 | `RENDERED_FEATURES` |
| M4 | M6 | `check_look(look)`, `wrap_lines(text, max_chars, max_lines)`, `resolve_style(ref, pack)` |
| M5 `render` | M4 | `validate(edl, config=config, pack=pack, media=media)` |
| M5 | M6 | `look_filters(look, config=config, pack=pack)`, `render_card(seg, timeline=..., pack=..., config=..., out=...)`, `build_layers(edl, plan, rendition, config=..., pack=..., media=..., work_dir=...)` |
| M5 | M7 | `render_audio(edl, plan, config=..., pack=..., media=..., work_dir=..., out_dir=..., cutaways=..., draft=...)` |
| M5 verify, M7 | M3 | `measure_loudness(path)` |
| M6 captions | M6 text | `render_text(...)` |
| M6, C2 | foundation | `doctor.find_chrome(config)` |
| M7 | M3 | `measure_loudness(mix)`, `speech_regions(samples, sr)`, `short_term_rms(samples, sr)`, `flat_top_runs(path, min_run=3)`; a missing one is skipped with a warning |
| M8 | M5 | `load_receipt(path)`, `reference_frame(receipt, rendition, out_frame, config=..., source_frame=k, look=True)`, `read_provenance(path, rendition=r)` |
| M8 | M2 | `cached_transcript(path, config)`, `transcribe_file(path, config=config)`, `timeline_words(edl, transcripts, lay)` |
| M8 | M3 | `measure_loudness`, `detect_clipping`, `speech_regions`, `short_term_rms`, `high_band_energy` |
| M8 | M6 | `lab_patch`, `delta_e2000`, `wrap_lines` |
| M8 | M10 | `measure_edl_style(edl, beats=..., words=...)` |
| M8 | M1 | `probe_file(path)`, `file_fingerprint(path, config)`, `cutscene.core.sheets.frame_at(path, t)` (also reachable as `cutscene.core.probe.frame_at`) |
| M8 | M3 | `SPEECH_REGIONS_ERROR_S` (read with `getattr`, 0.02 s when absent) |
| M9 `estimate_cost` | S1 | `find_ledgers(ctx.config)`, `load_results(paths)` |
| M10 importer | C1, C3 | `read_otio(path, config=...)`, `read_fcpxml(path, config=...)`, `parse_srt(text)`, `read_draft(folder, config=...)` |
| M10 importer | M3 | `measure_loudness(path)` |
| C1 dispatcher | M4, M1 | `validate(edl, config=..., pack=...)`, `media_for_edl(edl, config, pack)` |
| C1 dispatcher | C1, C2, C3 | `<module>.planned_files(request)`, `<module>.export(request)` |
| C3 handoff | M5, C1 | `render_segment_files(edl, out_dir, config=..., pack=...)`, `cues_to_srt(cues)` |
| C2, C3 | C1 | `cutscene.connectors._plan`: `build_plan`, `FidelityBuilder`, `overlay_label`, `snapped_cues`, `exported_file`, `write_text` |
| C2 | M6 | `apply_look`, `resolve_style`, `resolve_color`, `canvas_factor`, `wrap_lines`, `apply_case`, `DEFAULT_CANVAS_WIDTH` |
| C2 | M5, M3, M10 | `render.video.extended_frames`, `spin_params`, `cover_zoom`, `render.plan.timeline_beat_times`; `beat_grid` (beat anchors only); `pack_for(edl, config)` |
| C2 `verify_project` | foundation | `doctor.find_chrome(None)` (it takes no config) |
| X1 | registry | `mcp_tools(list_tools(), core_only=...)`, `call_tool(name, args, ctx)`, `images_of(envelope)` |
| X1 | T1 | `current(config)`, `server_instructions(profile)`, `guide(profile)` |
| X1 resources | M10, foundation | `render_brief(pack, profile=current(config))`; `catalog.build("edl")`, `catalog.build("style")` (the catalog names, not the format names) |
| M1, M2, M5, M8, M10 (8.0 item 4) | T1 | `settings(ctx.config)`, `current(ctx.config)` |
| foundation `Config` (8.0 item 1) | foundation | `schemas.cost.PROFILE_NAMES` (it does not import T1) |
| B1 | M5, M8 | `render(edl, out_dir, config=..., draft=False)`, `run_checks(out_dir, config=..., task=task)`, `to_outcomes(report)` |
| B1 | M9 | `parse_transcript(...)` through the adapter, `apply_usage(record, usage, snapshot)`, `load_snapshot()`, `estimate(..., history=relevant_history(records, family=task.family))`; it stores `record.extra["features"] = features_for(...).model_dump()` on every record |
| B1 | S1 | `write_result(record, ledger)` |
| B1 | T1 | `canonical(name)`, `settings(profile)`, `guide(profile)`, `guide_sha256(profile)` |
| B1 | M9 (8.0 item 7) | `credits_for(usage, snapshot)`; `Usage.agents`, `Usage.request_input_tokens` |
| B1 | X1 | starts `cutscene mcp ... --profile <profile>`; reads the call log's header line for `Handed.tool_list_tokens` |
| B1 `quality` | foundation, M1 | `edl.effective_crop(...)`, `edl.layout(edl)`, `media_for_edl(edl, config, pack)` |
| B2 | B1 | `clip_quality` and `framing` outcomes read from `RunRecord.checks` |
| B1 | M10 | `load_pack(name, config)`, `render_brief(pack, task=task, profile=profile)` |
| B1 `bench prep` | M1, M2, M3, M5 | `probe_paths`, `transcribe_file`, `beat_grid`, `ensure_proxy` |
| B2 | S1 | `load_results`, `cells`, `rate_text`, `compare(..., a=, b=)`, `compare_text`, `fisher_exact`, `paired_bootstrap`, `agreement`; foundation `schemas.results.write_ledger` to rewrite a changed record in its own ledger |
| B2 | M9 | `cost_rows(records, by=...)` (keys of `extra` allowed, for fields 8.0 item 7 has not added yet) |
| B2 | T1 | `label(profile)` |
| B2 `regrade` | M8 | `load_check_set(label)`, `house_check_set(spec)`, `check_set_for(...)`, `check_set_sha256(...)`, `run_checks(out_dir, config=..., spec=..., check_set=...)` |
| B2 `regrade --style` | R1 | `match(video, style, config=...)`; a style named by path, `ref` or pack |
| P1 | M6, foundation | `apply_look`, `check_look`, `lab_patch`, `delta_e2000`, `edl.snap_crop`, `resolve_asset`; `Envelope`, `envelope_for_exception` for its command output |
| P1 | T1 | `budget_for("photo check", ...)` in its tests; `settings(config).checks_detail` |
| R1 | M1 | `probe_file(path)`, `file_fingerprint(path, config)` |
| R1 | M2, M3 | `transcribe_file(path, config=...)`, `cached_transcript(path, config)`; `measure_loudness`, `beat_grid`, `decode_mono`, `speech_regions` |
| R1 | M10 | `measure_edl_style(edl, beats=..., words=...)` (in `match` with an edit), `load_pack(name, config)` (a style named by pack) |
| M4 (8.0 item 9) | R1 | `style_issues(edl, layout, style, pack=..., beats=..., words=..., reference_hashes=reference_hashes(config))` |
| M8 (8.0 item 9) | R1 | `measure_style(video, config=...)`, `compare(target, measured)` |
| M10 (8.0 item 9) | R1 | `render_style_section(style, budget_tokens=...)`, `merge(styles)`, `analyze(...)` for `pack import --reference` |
| D1 | registry | `call_tool(name, payload, ctx)` for every step, with `ToolContext.call_log` set |
| M5 compound render (8.0 item 5) | M4, M8, M1, T1 | `validate(edl, config=..., spec=...)`, `run_checks(folder, config=..., spec=..., task=...)`, `problems_of(report)`, `report_path(folder, config)`, `contact_sheet([file], config=..., times=...)`, `settings(config).review_sheet` |
| B2 grid | M1 | `frame_at(path, t)`, `probe_file(path)` |
| P1 | M10, M6, foundation | `pack_for(post, config)`, `look_filters(look, config=...)`, `schemas.issues.model_issues`, `issues_from_error`, `schemas.task.load_spec`, `find_task`, `load_task`, `check_set_sha256` |
| B1 transcript warming | M2 | the private cache helpers `_fingerprint`, `_cache_meta`, `_entry_key`, `_pointer_path`, then `cached_transcript(path, config)` to check; B1 transcribes the clone itself when they are missing. A public `seed_cache` in M2 would replace them. |
| D1 | T1 | `current(config)`, `label(profile)`, `budget_for(...)` |
| doctor | M2, B1 | `engine_status`, `fetch_models`, `ping` |

Import rule: a module imports another module's code inside the function that calls it when the callee is in a later wave or needs an optional extra, so every package imports on its own and a missing module turns into a skipped rule or an `unavailable` envelope, never an `ImportError` at start.

## 10. Names

Envelope statuses and exit codes: `ok` 0 (1 when `result.ok` is false), `error` 1, command-line misuse 2, `refused` 3, `unavailable` 4, `contradiction` 5.

Error codes in use (a module adds its own with a short snake_case name and lists them in its module docstring): `invalid_input`, `not_found`, `failed`, `internal`, `cancelled`, `path_outside_roots`, `no_roots`, `no_output_root`, `exists`, `readback_mismatch`, `not_media`, `pack_missing`, `look_not_allowed`, `loudnorm_not_linear`, `check_set_loosened`, `not_isolated`, `sample_set_missing`, `capcut_experimental`, `capcut_busy`, `capcut_version_unverified`, `over_cap`. Added by the Wave 1 modules: `no_picture`, `no_frame` (M1); `no_audio` (M2, M3), `asr_failed` (M2); `no_beats`, `click_failed` (M3); `source_too_short` (M5); `template_failed`, `look_failed` (M6); `master_unreachable` (M7); `pack_invalid`, `pack_assets`, `pack_read_only`, `reader_missing`, `nothing_measured` (M10); `no_cues`, `fcp_rate` (C1, plus `fidelity_incomplete`, `fidelity_unknown_part` and `fidelity_duplicate_part` for a connector bug); `capcut_template_empty`, `capcut_draft_unreadable` (C3). From the foundation's own modules: `error` and `refused` (the base classes' defaults), `unavailable`, `io_error`, `ffmpeg_not_found`, `ffmpeg_failed`, `ffmpeg_timeout`, `ffmpeg_feature_missing`, `synth_failed`. Added by Wave 2 (section 8): `over_budget`, `budget_required` (B1); `use_file`, `not_one_video`, `unsupported_host`, `protected`, `needs_person`, `fetch_missing`, `fetch_failed`, `media_not_deleted`, `not_a_video`, `reference_extra_missing`, `rate_limited` (R1, which also uses `pack_read_only` and `nothing_measured`); `check_set_mismatch`, `scores_not_imported` (B2).

`Unavailable.feature` values: `ffmpeg`, `hdr`, `filter:<name>`, `encoder:<name>`, `asr`, `asr-model`, `chrome`, `node`, `otio`, `fetch` (no yt-dlp executable for `refs add --fetch`), `cv2`, `heif`, `raw`, `mcp`, `bench.isolation`, `bench.adapter` (a CLI that is missing or logged out), `reference` (B2's `regrade --style` and M10's `pack import --reference` without R1), `loudness` (M1 without M3), `freetype` (a Pillow built without FreeType), `packs` (C1 without M10), an export target's name (`capcut`, `remotion`) when its module is missing, and a sibling module's last name (`probe`, `audio`, ...) when M5 cannot import it. M2 reports a missing M3 as `asr`.

Validator rule ids: section 6, M4 (rules stage and spec stage), plus `schema.*`, `crop_even_for_420`, `feature_not_rendered`, `rule_skipped`, and R1's `style.*` and `style.source_is_reference` (8.0 item 9). P1 reuses M4's ids for a post and adds `cover_exists`, `alt_text`, the warning `upscale`, and the spec rules `spec_size`, `spec_slide_count`, `spec_caption`, `spec_hashtags`, `spec_storyboard`. Pack check rules (M10 `check_pack`): `asset_missing`, `asset_sha256`, `asset_license`, `asset_outside_pack`, `asset_duplicate`, `asset_unlisted`, `pack_name_folder`.

Check names: `cutscene.schemas.checks.CHECK_NAMES`, plus `style_<target>` for pack targets and `photo_<name>` for carousel checks: `photo_post_json`, `photo_slide_count`, `photo_sizes`, `photo_sources_and_crops`, `photo_cover`, `photo_caption`, `photo_alt_text`, `photo_grade_recipe`, `photo_storyboard`, `photo_brand_voice` (only when `params.terms` is given; its result never repeats the terms), `photo_report` (soft), `photo_originals_untouched`, `photo_delta_e_spread`, `photo_person_box` (soft). The default carousel set is `photo@1`, built in code by `photo_check_set`.

Formats (`schema` key of each file): `edl/1`, `post/1`, `notes/1`, `pack/1`, `style/1`, `assets/1`, `results/1`, `task/1`, `prices/1`, `sample/1`, `set/1`, `media/1`, `transcript/1`, `transcripts/1`, `beats/1`, `validation/1`, `plan/1`, `receipt/1`, `checks/1`, `export/1`, `context/1`, `match/1`, `quality/1`, `reference/1` (R1's `profile.json`). The first seven and `reference/1` have JSON Schema files under `schema/` (`make schema`); `tools.schema.json` holds every tool's input schema.

Profiles: `quality_max` (default), `token_min`, `token_max` (`cutscene.schemas.cost.PROFILES`), stored in records and estimates. People type `quality`, `lean` and `max` (`ProfileName`, section 8.0 item 1), and reports print both, as `profiles.label` does: "lean (token_min)". Variants: `lean`, `guided`, `tooled`, `mcp`, `raw`; a report prints a variant as "variant lean" so it is never read as the profile. Benchmark arms: `shell` is the `raw` variant, `cli` is `tooled`, `mcp` is `mcp`. Families: `talking_head`, `aesthetic`. Outcomes: `finished`, `timeout`, `turn_limit`, `token_limit` (`capped_by: tokens`, section 8.0 item 7), `crashed`, `aborted_outage`. Result modes of the MCP server: `text` (default), `structured`.

Environment variables: `CUTSCENE_CONFIG`, `CUTSCENE_CACHE_DIR`, `CUTSCENE_CHROME`, `CUTSCENE_ASR_ENGINE`, `CUTSCENE_CALL_LOG`, `CUTSCENE_LEDGER`, `CUTSCENE_FFMPEG`, `CUTSCENE_FFPROBE`, `CUTSCENE_SCAN_TERMS`, `WHISPER_CPP_MODELS`, `CUTSCENE_REMOTION_NODE_MODULES`, and `CUTSCENE_PROFILE` (section 8.0 item 1; read by the foundation's config and by T1's `current`, in either spelling). `CUTSCENE_ASR_ENGINE` and `WHISPER_CPP_MODELS` (folder of ggml models, default `<user cache>/models/whisper.cpp`) are read by M2, `CUTSCENE_LEDGER` by S1 (split on `os.pathsep`), and `CUTSCENE_REMOTION_NODE_MODULES` by C2's tests. Test switches: `CUTSCENE_TEST_REAL_SEAMS=1` (M5's tests use the real sibling modules) and `CUTSCENE_TEST_CHECK_STANDINS=1` (M8's tests use stand-ins only).

Internal file formats, not cutscene formats: `cutscene.probe-entry/1`, `cutscene.hash-entry/1` (M1 cache entries), `cutscene.remotion-edit/1` (`edit.json` inside a generated Remotion project) and `cutscene.photo-receipt/1` (`receipt.json` of a photo render; the video `receipt/1` does not fit a carousel). P1 owns the cache namespace `photo` (a `validation/1` detail file past `ISSUE_LIMIT` issues, and `checks.json` when neither the folder nor an output root is writable).

## 11. Tests

- Layout: `tests/<package>/test_<module>.py` for each module, as each module section lists. Every test is offline, needs no API key, and builds its media with `cutscene.core.synth.build_set` (the session fixture `synth_set`) or ffmpeg lavfi. No media file is committed for tests, and no test reads `examples/media/`.
- Fixtures in `tests/conftest.py` (foundation): `repo_root`, `subprocess_env`, `synth_set`, `tool_config` (footage root: the generated set; output root: a fresh temporary folder; packs: the repository's `packs/`), `tool_ctx`, `run_cli`.
- Markers: `slow` (over 10 s), `needs_ffmpeg`, `needs_chrome`, `needs_node`. Each test file finishes in under 60 s on this machine; `make test-fast` skips `slow`.
- Every tool ships a result-size test against its budget in section 2 (`cutscene.tokens.json_tokens(envelope.to_compact_dict())`) and a test through `call_tool` for each status it can return. On top of those, T1's `tests/test_token_conformance.py` measures every registered tool's default result under each profile, its error envelopes and its worst case against `cutscene.profiles.RESULT_BUDGETS`, and fails for a loaded tool that has no budget row; T1's `tests/test_profiles.py` holds the profile table, the guides and the byte-stability of `tools/list` across profiles. Both are T1's files, not the foundation's.
- A test that needs a section 8.0 item not yet in the tree is marked `pytest.mark.xfail(strict=True, reason="CONTRACTS.md 8.0 item N")`, so it fails the day the item lands and the mark comes off. No other test is marked xfail.
- Disk: tests render at 360x640 or smaller, write only under `tmp_path`, and delete intermediates.
- The foundation's tests: `test_registry.py` (envelope mapping, compact rules for every output model, annotations, CLI exit codes), `test_tool_budget.py` (tool count and `tools/list` tokens), `test_cli.py`, `test_config.py` (lookup order, roots, symlink and `..` refusals), `test_schemas.py`, `test_schema_files.py` (`schema/` matches the models), `test_examples.py` (every example validates against its schema), `test_freeze.py` (section 4.9), `test_tokens.py`, `test_scan.py`, `test_doctor.py`, and `tests/core/test_edl_models.py`, `test_edl_time.py`, `test_ffmpeg.py`, `test_synth.py`.
- `tests/test_freeze.py` fails if `cutscene.core.render` stops exporting `RENDERED_FEATURES`, or if any edl/1 feature lacks renderer support or an example. That failure is the signal to implement the feature or ask for the field to be removed. M5 exports all 28.
- `tests/test_end_to_end.py` runs every example edit through the registry on a private copy of the generated set: `validate_edl`, `render` as draft and final, `run_checks` (house set, provenance included) on both, and `export` to srt, vtt, otio, fcpxml, remotion and the capcut handoff, each `ok`, every check passing, every result within its section 2 budget. The four examples run on four threads.

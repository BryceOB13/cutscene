"""Every registered tool against the result budgets of ``cutscene.profiles`` (docs/internals/contracts.md section 8, T1).

The test builds its list of tools from ``list_tools()`` and calls each one
through the registry on a private copy of the session's generated set, with
the output root inside the copy as the default ``./out`` is, so result paths
print relative and the budgets are the ones an agent sees. It measures
``json_tokens(envelope.to_compact_dict())``, the tiktoken ``o200k_base``
count of what an MCP client receives:

- each tool's default result under each of the three profiles;
- for each tool, a path outside the roots and a payload of the wrong type,
  and an ffmpeg failure carrying 500 lines of stderr;
- a worst case per tool, which must stay under 14,000 tokens and 48,000
  characters and say what it left out;
- default contact sheets of a 16:9 and a 9:16 clip against the profile's
  image budget, by ceil(width / 28) x ceil(height / 28).

A loaded tool with no payload in :data:`DEFAULT_CALLS` or no row in
``RESULT_BUDGETS`` fails the test. Assertions that need a change docs/internals/contracts.md
section 8.0 lists carry a strict ``xfail`` naming the item, so they fail the
day it lands and the mark has to come off. Without tiktoken the file skips;
with ``CI`` set it fails instead.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import BaseModel, TypeAdapter, ValidationError

from cutscene import profiles
from cutscene.config import Config, explicit_config
from cutscene.schemas.cost import Profile
from cutscene.tokens import json_tokens
from cutscene.tools.registry import (
    MAX_ERROR_ISSUES,
    Envelope,
    ToolContext,
    call_tool,
    envelope_for_exception,
    images_of,
    list_tools,
    load_tools,
)
from cutscene.tools.table import TOOL_TABLE

try:
    import tiktoken  # noqa: F401
except ImportError:
    if os.environ.get("CI"):
        pytest.fail(
            "tiktoken is required in CI: the budgets are counted in o200k_base", pytrace=False
        )
    pytest.skip(
        "tiktoken is not installed; the budgets are counted in o200k_base",
        allow_module_level=True,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = [
    pytest.mark.needs_ffmpeg,
    pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH"),
]

ALL_PROFILES: tuple[Profile, ...] = ("token_min", "quality_max", "token_max")
EDIT = "talking_head.json"
OUT = "out/conformance_{profile}"

DEFAULT_CALLS: dict[str, dict[str, Any]] = {
    "probe": {"paths": ["clips", "audio", "photos"]},
    "transcribe": {"paths": ["clips/talk.mp4"], "engine": "fixture"},
    "contact_sheet": {"paths": ["clips/talk.mp4"]},
    "beat_grid": {"track": "audio/music.wav"},
    "load_context": {"pack": "example-studio"},
    "validate_edl": {"edl": EDIT},
    "estimate_cost": {"model": "claude-opus-5-5", "edl": EDIT},
    "render": {"edl": EDIT, "out_dir": OUT},
    "run_checks": {"out_dir": f"{OUT}/draft", "spec": {"format": "talking_head"}},
    "export": {"edl": EDIT, "target": "srt", "out_dir": f"{OUT}_export"},
    # A clip the render edit does not cut in: a source measured as a reference
    # (without --own) is refused by the validator's style.source_is_reference.
    "reference_analyze": {"video": "clips/square.mp4", "out_dir": "out/reference_{profile}"},
    "style_match": {"video": "clips/square.mp4", "style": "out/reference_{profile}/style.json"},
}
"""One payload per tool at default arguments on the generated set (paths relative to the copy's folder)."""

DEPENDS_ON: dict[str, str] = {"run_checks": "render", "style_match": "reference_analyze"}
"""A call that reads what another call wrote under the same profile."""

CONFIG_HAS_PROFILE = "profile" in Config.model_fields
"""True once the configuration carries the profile, so calls under different profiles can run at once."""

SLOW_TOOLS = frozenset({"render", "run_checks", "reference_analyze", "style_match"})


def _fill(value: Any, short: str) -> Any:
    if isinstance(value, str):
        return value.replace("{profile}", short)
    if isinstance(value, list):
        return [_fill(v, short) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, short) for k, v in value.items()}
    return value


def payload_for(tool: str, profile: Profile) -> dict[str, Any]:
    """A tool's default payload with ``{profile}`` in its paths replaced by the profile's short name."""
    filled = _fill(DEFAULT_CALLS[tool], profiles.short_name(profile))
    assert isinstance(filled, dict)
    return filled


def refused_calls(outside: Path) -> dict[str, dict[str, Any]]:
    """One payload per tool whose path lies outside every root."""
    media = str(outside / "clip.mp4")
    edit = str(outside / "edit.json")
    folder = str(outside)
    return {
        "probe": {"paths": [media]},
        "transcribe": {"paths": [media], "engine": "fixture"},
        "contact_sheet": {"paths": [media]},
        "beat_grid": {"track": str(outside / "music.wav")},
        "load_context": {"pack": folder},
        "validate_edl": {"edl": edit},
        "estimate_cost": {"model": "claude-opus-5-5", "edl": edit},
        "render": {"edl": edit, "out_dir": "out/refused"},
        "run_checks": {"out_dir": folder},
        "export": {"edl": EDIT, "target": "srt", "out_dir": str(outside / "export")},
        "reference_analyze": {"video": media},
        "style_match": {"video": media, "style": str(outside / "style.json")},
    }


# ---------------------------------------------------------------- the project


@contextmanager
def under(profile: Profile) -> Iterator[None]:
    """Run code under ``profile``.

    Once the configuration carries the profile (docs/internals/contracts.md 8.0 item 1) it
    wins over the environment and nothing is set; until then
    ``CUTSCENE_PROFILE`` names it for the length of the block.
    """
    if CONFIG_HAS_PROFILE:
        yield
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CUTSCENE_PROFILE", profiles.short_name(profile))
        yield


@dataclass
class Called:
    envelope: Envelope
    compact: dict[str, Any]
    images: list[str]

    @property
    def tokens(self) -> int:
        return json_tokens(self.compact)

    @property
    def chars(self) -> int:
        return len(json.dumps(self.compact, separators=(",", ":"), ensure_ascii=False))

    @property
    def result(self) -> dict[str, Any]:
        value = self.compact.get("result")
        return value if isinstance(value, dict) else {}


@dataclass
class Project:
    root: Path
    base: Config
    loaded: frozenset[str]
    calls: dict[tuple[str, str], Called] = field(default_factory=dict)

    def config(self, profile: Profile) -> Config:
        """The project's configuration under ``profile`` (docs/internals/contracts.md 8.0 item 1 adds the field)."""
        if "profile" in Config.model_fields:
            return self.base.model_copy(update={"profile": profile})
        return self.base

    def call(self, tool: str, payload: Mapping[str, Any], profile: Profile) -> Called:
        with under(profile):
            ctx = ToolContext.create(self.config(profile), surface="test")
            envelope = call_tool(tool, dict(payload), ctx)
            images = images_of(envelope)
        return Called(envelope, envelope.to_compact_dict(), images)

    def default(self, tool: str, profile: Profile) -> Called:
        key = (tool, profile)
        if key not in self.calls:
            before = DEPENDS_ON.get(tool)
            if before is not None and before in self.loaded:
                self.default(before, profile)
            self.calls[key] = self.call(tool, payload_for(tool, profile), profile)
        return self.calls[key]


@pytest.fixture(scope="module")
def project(synth_set: Any, tmp_path_factory: pytest.TempPathFactory) -> Project:
    root = tmp_path_factory.mktemp("conformance") / "project"
    shutil.copytree(synth_set.root, root)
    shutil.copyfile(REPO_ROOT / "examples" / "edl" / EDIT, root / EDIT)
    load_tools()
    base = explicit_config(
        [root], root / "out", base_dir=root, pack_dirs=[REPO_ROOT / "packs"], env={}
    ).model_copy(update={"asr_engine": "fixture"})
    return Project(root=root, base=base, loaded=frozenset(s.name for s in list_tools()))


@pytest.fixture(scope="module")
def outside(tmp_path_factory: pytest.TempPathFactory, synth_set: Any) -> Path:
    folder = tmp_path_factory.mktemp("outside_the_roots")
    shutil.copyfile(synth_set.path("talk"), folder / "clip.mp4")
    shutil.copyfile(synth_set.path("music"), folder / "music.wav")
    shutil.copyfile(REPO_ROOT / "examples" / "edl" / EDIT, folder / "edit.json")
    (folder / "style.json").write_text("{}", encoding="utf-8")
    return folder


# ---------------------------------------------------------------- budgets of one result


def _default_budget_tokens(tool: str, payload: Mapping[str, Any], profile: Profile) -> int:
    """The ``budget_tokens`` a call used: its own, the input model's default, else the profile's value."""
    if isinstance(payload.get("budget_tokens"), int):
        return int(payload["budget_tokens"])
    row = next(r for r in TOOL_TABLE if r.name == tool)
    default = row.input.model_fields["budget_tokens"].default
    if isinstance(default, int):
        return default
    return profiles.settings(profile).transcript_budget_tokens


def _listed_checks(result: Mapping[str, Any]) -> tuple[int, int]:
    """(problems, passing checks listed) in a run_checks or render result."""
    listed = list(result.get("problems") or [])
    extra = result.get("checks")
    if isinstance(extra, list):
        listed += extra
    not_passing = sum(
        1 for p in listed if not isinstance(p, dict) or p.get("ok") is not True or p.get("skipped")
    )
    return not_passing, len(listed) - not_passing


def budget_of(
    tool: str,
    called: Called,
    payload: Mapping[str, Any],
    profile: Profile,
    *,
    generated_set: bool = True,
) -> int:
    result = called.result
    if tool in ("transcribe", "load_context"):
        return profiles.budget_for(
            tool, budget_tokens=_default_budget_tokens(tool, payload, profile)
        )
    if tool == "validate_edl":
        return profiles.budget_for(tool, issues=len(result.get("issues") or []))
    if tool in ("render", "run_checks"):
        problems, passing = _listed_checks(result)
        return profiles.budget_for(tool, issues=problems, checks_listed=passing)
    if tool == "probe":
        return profiles.budget_for(
            tool, generated_set=generated_set, rows=len(result.get("rows") or [])
        )
    if tool == "contact_sheet":
        return profiles.budget_for(
            tool, generated_set=generated_set, files=len(result.get("files") or [])
        )
    return profiles.budget_for(tool)


def _params() -> list[Any]:
    out = []
    for row in TOOL_TABLE:
        for profile in ALL_PROFILES:
            marks = [pytest.mark.slow] if row.name in SLOW_TOOLS else []
            out.append(pytest.param(row.name, profile, id=f"{row.name}-{profile}", marks=marks))
    return out


# ---------------------------------------------------------------- coverage


def test_every_loaded_tool_has_a_payload_and_a_budget(outside: Path) -> None:
    loaded = [spec.name for spec in list_tools()]
    assert loaded, "no tool loaded"
    refused = refused_calls(outside)
    assert [n for n in loaded if n not in DEFAULT_CALLS] == []
    assert [n for n in loaded if n not in profiles.RESULT_BUDGETS] == []
    assert [n for n in loaded if n not in refused] == []


# ---------------------------------------------------------------- default results


def _warm_slow_defaults(project: Project, tool: str) -> None:
    """Run a slow tool's default call under all three profiles together, when the configuration carries the profile."""
    if not CONFIG_HAS_PROFILE or tool not in SLOW_TOOLS:
        return
    missing = [p for p in ALL_PROFILES if (tool, p) not in project.calls]
    if len(missing) < 2:
        return
    with ThreadPoolExecutor(max_workers=len(missing)) as pool:
        list(pool.map(lambda p: project.default(tool, p), missing))


@pytest.mark.parametrize(("tool", "profile"), _params())
def test_default_result_fits_its_budget(project: Project, tool: str, profile: Profile) -> None:
    if tool not in project.loaded:
        pytest.skip(f"{tool} did not load in this build")
    _warm_slow_defaults(project, tool)
    called = project.default(tool, profile)
    if called.envelope.status == "unavailable":
        assert called.tokens <= profiles.ERROR_BUDGET
        pytest.skip(f"{tool} is unavailable on this machine: {called.compact.get('error')}")
    assert called.envelope.status == "ok", json.dumps(called.compact)[:1200]
    budget = budget_of(tool, called, payload_for(tool, profile), profile)
    assert called.tokens <= budget, (tool, profile, called.tokens, budget)
    assert called.chars <= profiles.RESULT_CEILING_CHARS
    text = json.dumps(called.compact)
    assert "ffmpeg version" not in text and "frame=" not in text, (
        "an ok result carries ffmpeg output"
    )
    for key in DETAIL_KEYS:
        value = called.result.get(key)
        if isinstance(value, str) and value:
            path = Path(value) if Path(value).is_absolute() else project.root / value
            assert path.exists(), (tool, key, value)


DETAIL_KEYS = ("detail", "report", "packed", "plan", "beats", "png", "style", "click")
"""Result keys that name a file the call wrote; each must exist after the call."""


# ---------------------------------------------------------------- error envelopes


@pytest.mark.parametrize("tool", [row.name for row in TOOL_TABLE])
def test_a_path_outside_the_roots_is_refused_within_the_error_budget(
    project: Project, outside: Path, tool: str
) -> None:
    if tool not in project.loaded:
        pytest.skip(f"{tool} did not load in this build")
    called = project.call(tool, refused_calls(outside)[tool], "quality_max")
    assert called.envelope.status == "refused", json.dumps(called.compact)[:800]
    assert called.compact["error"]["code"] in ("path_outside_roots", "no_roots")
    assert called.compact["error"].get("fix")
    assert called.tokens <= profiles.ERROR_BUDGET, (tool, called.tokens)


def _accepts(annotation: Any, value: Any) -> bool:
    try:
        TypeAdapter(annotation).validate_python(value)
    except ValidationError:
        return False
    return True


def _wrong_types(model: type[BaseModel]) -> tuple[dict[str, Any], set[str]]:
    """A payload with a nested list in every field and one unknown key, and the keys that must be reported."""
    wrong: Any = [[1]]
    payload: dict[str, Any] = {}
    expected: set[str] = set()
    for name, info in model.model_fields.items():
        key = info.alias or name
        payload[key] = wrong
        if not _accepts(info.annotation, wrong):
            expected.add(key)
    payload["unknown_field"] = 1
    expected.add("unknown_field")
    return payload, expected


@pytest.mark.parametrize("tool", [row.name for row in TOOL_TABLE])
def test_a_wrong_payload_reports_every_problem_within_the_error_budget(
    project: Project, tool: str
) -> None:
    if tool not in project.loaded:
        pytest.skip(f"{tool} did not load in this build")
    row = next(r for r in TOOL_TABLE if r.name == tool)
    payload, expected = _wrong_types(row.input)
    called = project.call(tool, payload, "quality_max")
    assert called.envelope.status == "error"
    error = called.compact["error"]
    assert error["code"] == "invalid_input"
    issues = error["details"]["issues"]
    reported = {issue["path"].split("/")[1] for issue in issues if issue.get("path")}
    if len(expected) <= MAX_ERROR_ISSUES:
        assert expected <= reported, (tool, expected - reported)
    assert called.tokens <= profiles.error_budget(len(issues)), (tool, called.tokens, len(issues))


_STDERR_LINES = (
    "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x{addr:x}] stream {i}, offset 0x{off:x}: partial file",
    "[h264 @ 0x{addr:x}] error while decoding MB {a} {b}, bytestream -{c}",
    "[h264 @ 0x{addr:x}] concealing {d} DC, {d} AC, {d} MV errors in P frame",
    "[aac @ 0x{addr:x}] Too many bits {d} > 6144 per frame requested, clamping to max",
    "[vost#0:0/libx264 @ 0x{addr:x}] Error while opening encoder for output stream #0:{a}",
    "[Parsed_scale_{a} @ 0x{addr:x}] w:1920 h:1080 fmt:yuv420p10le -> w:1080 h:1920 fmt:yuv420p",
    "Error initializing output stream 0:{a} -- Error while opening encoder",
    "[out#0/mp4 @ 0x{addr:x}] Nothing was written into output file, because at least one of its streams received no packets.",
)


def _stderr(lines: int) -> str:
    """ffmpeg-like stderr: decoder, muxer and filter lines in turn, with varied numbers."""
    out = []
    for i in range(lines):
        template = _STDERR_LINES[i % len(_STDERR_LINES)]
        out.append(
            template.format(
                addr=0x600001A2C000 + (i % 5) * 4096,
                off=i * 4096,
                i=i % 4,
                a=i % 9,
                b=i % 31,
                c=i % 7 + 1,
                d=i * 37 % 9000,
            )
        )
    return "\n".join(out)


def _filter_graph(lines: int, width: int) -> str:
    """Filter graph lines of ``width`` characters, the kind that broke the budget at 160 characters."""
    out = []
    for i in range(lines):
        text = (
            f"[Parsed_scale_{i % 9} @ 0x{0x600001A2C000 + (i % 5) * 4096:x}] "
            f"w:1920 h:1080 fmt:yuv420p10le csp:bt2020nc range:tv sar:1/1 -> "
            f"w:1080 h:1920 fmt:yuv420p csp:bt709 range:tv sar:1/1 flags:0x00000004 "
        )
        while len(text) < width:
            text += "in_color_matrix:bt2020 out_color_matrix:bt709 in_range:tv out_range:tv "
        out.append(text[:width])
    return "\n".join(out)


def test_an_ffmpeg_failure_with_500_lines_of_stderr_fits_the_error_budget() -> None:
    from cutscene.core.ffmpeg import FFmpegError

    exc = FFmpegError("ffmpeg", ["ffmpeg", "-i", "in.mov", "out.mp4"], 1, _stderr(500), 2.5)
    compact = envelope_for_exception(exc).to_compact_dict()
    assert compact["status"] == "error" and compact["error"]["code"] == "ffmpeg_failed"
    tokens = json_tokens(compact)
    assert tokens <= profiles.ERROR_BUDGET, tokens
    tail = compact["error"]["details"]["stderr_tail"]
    assert len(tail.splitlines()) <= 8


def test_long_ffmpeg_stderr_lines_are_cut_to_fit_the_error_budget() -> None:
    from cutscene.core.ffmpeg import FFmpegError

    exc = FFmpegError(
        "ffmpeg", ["ffmpeg", "-i", "in.mov", "out.mp4"], 1, _filter_graph(500, 300), 2.5
    )
    compact = envelope_for_exception(exc).to_compact_dict()
    assert json_tokens(compact) <= profiles.ERROR_BUDGET, json_tokens(compact)
    for line in compact["error"]["details"]["stderr_tail"].splitlines():
        assert len(line) <= 125, len(line)


# ---------------------------------------------------------------- worst cases


def _upper_bound(model: type[BaseModel], name: str) -> int:
    for item in model.model_fields[name].metadata:
        le = getattr(item, "le", None)
        if isinstance(le, int):
            return le
    raise AssertionError(f"{model.__name__}.{name} has no upper bound")


def _within_ceiling(called: Called) -> None:
    assert called.envelope.status == "ok", json.dumps(called.compact)[:800]
    assert called.tokens <= profiles.RESULT_CEILING_TOKENS, called.tokens
    assert called.chars <= profiles.RESULT_CEILING_CHARS, called.chars


@pytest.fixture(scope="module")
def many_files(project: Project) -> str:
    """300 copies of the generated clips, so probe sees 300 distinct files.

    Copies, not hard links: cutscene refuses a file with more than one link.
    """
    folder = project.root / "many"
    folder.mkdir(exist_ok=True)
    clips = sorted((project.root / "clips").iterdir())
    for i in range(300):
        source = clips[i % len(clips)]
        target = folder / f"clip_{i:03d}{source.suffix}"
        if not target.exists():
            shutil.copyfile(source, target)
    return "many"


def test_probe_of_300_files_at_the_largest_limit(project: Project, many_files: str) -> None:
    from cutscene.schemas.tools import ProbeInput

    limit = _upper_bound(ProbeInput, "limit")
    called = project.call("probe", {"paths": [many_files], "limit": limit}, "quality_max")
    _within_ceiling(called)
    result = called.result
    rows = result["rows"]
    assert result["count"] == 300
    assert result.get("truncated", 0) == 300 - len(rows)
    assert result["detail"]
    budget = profiles.budget_for("probe", generated_set=False, rows=len(rows))
    assert called.tokens <= budget, (called.tokens, budget)


def test_probe_of_300_files_at_limit_180_states_what_it_left_out(
    project: Project, many_files: str
) -> None:
    called = project.call("probe", {"paths": [many_files], "limit": 180}, "quality_max")
    _within_ceiling(called)
    assert called.result["truncated"] == 120
    assert called.result["detail"]
    assert called.tokens <= profiles.budget_for("probe", generated_set=False, rows=180)


@pytest.fixture(scope="module")
def long_transcript(project: Project) -> str:
    """A fixture-engine transcript of 20,000 words in phrases of 12, naming a copy of the speech file."""
    folder = project.root / "long"
    (folder / "fixtures").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(project.root / "audio" / "speech.wav", folder / "long.wav")
    segments = []
    t = 0.0
    n = 0
    while n < 20_000:
        words = []
        for _ in range(12):
            words.append(
                {
                    "word": f" word{n % 97}",
                    "start": round(t, 3),
                    "end": round(t + 0.3, 3),
                    "probability": 0.9,
                }
            )
            t += 0.4
            n += 1
        text = "".join(w["word"] for w in words)
        segments.append(
            {"start": words[0]["start"], "end": words[-1]["end"], "text": text, "words": words}
        )
        t += 0.5
    doc = {"source": "long.wav", "language": "en", "segments": segments}
    (folder / "fixtures" / "long.words.json").write_text(json.dumps(doc), encoding="utf-8")
    return "long/long.wav"


def _check_transcript(project: Project, path: str, budget: int) -> None:
    payload = {"paths": [path], "engine": "fixture", "budget_tokens": budget}
    called = project.call("transcribe", payload, "quality_max")
    _within_ceiling(called)
    result = called.result
    assert result["words"] > 19_000
    assert result.get("truncated") is True and result["packed"]
    assert called.tokens <= profiles.budget_for("transcribe", budget_tokens=budget)


def test_transcribe_of_20000_words_at_11900_tokens(project: Project, long_transcript: str) -> None:
    _check_transcript(project, long_transcript, 11_900)


def test_transcribe_of_20000_words_at_the_largest_budget(
    project: Project, long_transcript: str
) -> None:
    from cutscene.schemas.tools import TranscribeInput

    _check_transcript(project, long_transcript, _upper_bound(TranscribeInput, "budget_tokens"))


def _sheet_size(project: Project, called: Called) -> tuple[int, int]:
    png = project.root / called.result["png"]
    with Image.open(png) as image:
        return image.size


def test_contact_sheet_of_64_tiles_at_the_widest_tiles(project: Project) -> None:
    from cutscene.schemas.tools import ContactSheetInput

    widest = _upper_bound(ContactSheetInput, "tile_width")
    for clip, cols in (("clips/talk.mp4", 4), ("clips/wide.mp4", 12)):
        payload = {"paths": [clip], "count": 64, "tile_width": widest, "cols": cols}
        called = project.call("contact_sheet", payload, "token_max")
        _within_ceiling(called)
        assert len(called.result["times"]) == 64
        width, height = _sheet_size(project, called)
        assert max(width, height) <= profiles.SHEET_MAX_EDGE_PX, (clip, width, height)
        assert profiles.sheet_tokens(width, height) <= profiles.SHEET_MAX_TOKENS


def test_contact_sheet_of_every_clip_fits_the_any_input_bound(project: Project) -> None:
    called = project.call("contact_sheet", {"paths": ["clips"]}, "quality_max")
    _within_ceiling(called)
    files = called.result.get("files") or []
    assert len(files) >= 2
    budget = profiles.budget_for("contact_sheet", generated_set=False, files=len(files))
    assert called.tokens <= budget, (called.tokens, budget)


def test_validate_edl_with_200_errors(project: Project) -> None:
    from cutscene.schemas.tools import ISSUE_LIMIT

    edit = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 360, "height": 640},
        "sources": {"wide": {"path": "clips/wide.mp4"}},
        "video": [
            {"id": f"s{k}", "kind": "clip", "source": "wide", "in": 0.5, "out": 4.5 + k * 0.01}
            for k in range(200)
        ],
    }
    called = project.call("validate_edl", {"edl": edit}, "quality_max")
    _within_ceiling(called)
    result = called.result
    assert result["ok"] is False and result["errors"] >= 200
    issues = result.get("issues") or []
    assert 0 < len(issues) <= ISSUE_LIMIT
    assert result["detail"], "a capped issue list names the file that holds the rest"
    assert called.tokens <= profiles.budget_for("validate_edl", issues=len(issues))


def test_run_checks_with_every_check_failing(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.core import checks
    from cutscene.schemas.checks import CheckResult
    from cutscene.schemas.tools import LINE_LIMIT

    def fail(ctx: Any, entry: Any, state: Any) -> list[CheckResult]:
        renditions = list(ctx.files) or [None]
        return [
            CheckResult(
                name=entry.name,
                version=entry.version,
                layer="delivery",
                ok=False,
                hard=entry.hard,
                rendition=r,
                measured=-0.4,
                wanted="<= -1.0 dBTP",
                detail=f"{entry.name} measured -0.4 against a limit of -1.0; lower the master by 0.6 dB",
            )
            for r in renditions
        ]

    monkeypatch.setattr(checks, "_run_one", fail)
    payload = {"files": ["clips/talk.mp4"], "spec": {"format": "talking_head"}}
    called = project.call("run_checks", payload, "quality_max")
    _within_ceiling(called)
    result = called.result
    assert result["ok"] is False
    assert result["failed"] == result["total"] > LINE_LIMIT
    problems = result["problems"]
    assert len(problems) == LINE_LIMIT
    left_out = " ".join(called.compact.get("warnings") or [])
    assert str(result["total"] - LINE_LIMIT) in left_out and result["report"] in left_out
    assert called.tokens <= profiles.budget_for("run_checks", issues=len(problems))


def test_export_of_an_edit_with_300_cues(project: Project) -> None:
    edit = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 360, "height": 640},
        "video": [{"id": "card", "kind": "card", "duration": 310, "text": "Cues"}],
        "captions": {
            "cues": [
                {"from": k * 1.0, "to": k * 1.0 + 0.9, "text": f"cue number {k} of a long list"}
                for k in range(300)
            ]
        },
    }
    for target in ("srt", "otio"):
        payload = {"edl": edit, "target": target, "out_dir": f"out/cues_{target}"}
        called = project.call("export", payload, "quality_max")
        if called.envelope.status == "unavailable":
            continue
        _within_ceiling(called)
        assert called.tokens <= profiles.budget_for("export"), (target, called.tokens)
        assert called.result.get("round_trip") is True


def test_style_match_with_every_target_missed(project: Project) -> None:
    if "style_match" not in project.loaded:
        pytest.skip("style_match did not load in this build (module R1)")
    from cutscene.schemas.pack import STYLE_TARGETS, StyleTarget, StyleTargets

    style = StyleTargets(
        targets=[
            StyleTarget(name=name, value=9999.0, tolerance=0.001, unit=unit)
            for name, unit in sorted(STYLE_TARGETS.items())
        ]
    )
    path = project.root / "out" / "missed_style.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(style.to_json(), encoding="utf-8")
    payload = {"video": "clips/talk.mp4", "style": "out/missed_style.json"}
    called = project.call("style_match", payload, "quality_max")
    _within_ceiling(called)
    assert called.tokens <= profiles.budget_for("style_match"), called.tokens
    assert called.result["detail"]


# ---------------------------------------------------------------- images


def _default_sheet(project: Project, clip: str, profile: Profile) -> tuple[int, int, Called]:
    called = project.call("contact_sheet", {"paths": [clip]}, profile)
    assert called.envelope.status == "ok", json.dumps(called.compact)[:800]
    width, height = _sheet_size(project, called)
    return width, height, called


def test_no_sheet_passes_the_image_limits(project: Project) -> None:
    for profile in ALL_PROFILES:
        for clip in ("clips/wide.mp4", "clips/talk.mp4"):
            width, height, called = _default_sheet(project, clip, profile)
            assert max(width, height) <= profiles.SHEET_MAX_EDGE_PX
            assert profiles.sheet_tokens(width, height) <= profiles.SHEET_MAX_TOKENS
            assert (called.result["width"], called.result["height"]) == (width, height)
            assert len(called.images) == 1


def test_default_sheets_fit_the_profile_image_budget(project: Project) -> None:
    measured = {}
    for profile in ALL_PROFILES:
        row = profiles.settings(profile)
        for clip in ("clips/wide.mp4", "clips/talk.mp4"):
            width, height, _ = _default_sheet(project, clip, profile)
            measured[(profile, clip)] = profiles.sheet_tokens(width, height)
            assert max(width, height) <= row.sheet_max_edge_px
    over = {
        key: tokens
        for key, tokens in measured.items()
        if tokens > profiles.settings(key[0]).sheet_image_budget
    }
    assert not over, over


# ---------------------------------------------------------------- profile behavior


@pytest.mark.slow
def test_max_run_checks_lists_every_check(project: Project) -> None:
    called = project.default("run_checks", "token_max")
    assert called.envelope.status == "ok"
    result = called.result
    problems, passing = _listed_checks(result)
    assert problems + passing == result["total"], (problems, passing, result["total"])


@pytest.mark.slow
def test_lean_render_with_a_passing_task_returns_no_image(project: Project) -> None:
    payload = {"edl": EDIT, "out_dir": "out/lean_task", "spec": {"format": "talking_head"}}
    called = project.call("render", payload, "token_min")
    assert called.envelope.status == "ok", json.dumps(called.compact)[:800]
    assert called.result.get("ok") is True
    assert called.images == []
    assert called.tokens <= profiles.budget_for("render")

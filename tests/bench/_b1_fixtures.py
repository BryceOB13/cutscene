"""Shared helpers for the bench runner's tests (module B1). Not a test file.

``bench_env`` builds, once per test module, a work area outside any
repository: a sets folder holding the generated set as a footage set
(``sets/synthetic``), a configuration whose footage root is that area, whose
speech engine is the fixture engine and whose packs include the repository's
``packs/``, and paths for a work root and a ledger. ``profiles_module`` is T1's
``cutscene.profiles`` when it is importable and a small stand-in with the
contract's names otherwise.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config, explicit_config

REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass
class BenchEnv:
    root: Path
    sets: Path
    config: Config
    work: Path
    ledger: Path

    @property
    def synthetic(self) -> Path:
        return self.sets / "synthetic"


def make_env(root: Path) -> BenchEnv:
    from cutscene.bench.sets import synthetic_set

    sets = root / "sets"
    synthetic_set(sets)
    config = explicit_config(
        [root],
        root / "out",
        base_dir=root,
        cache_dir=root / "cache",
        pack_dirs=[REPO_ROOT / "packs"],
        env={},
    ).model_copy(update={"asr_engine": "fixture"})
    return BenchEnv(
        root=root, sets=sets, config=config, work=root / "work", ledger=root / "ledger.jsonl"
    )


def _fake_profiles() -> types.ModuleType:
    """The contract's names (docs/internals/contracts.md T1) with the table's values for the fields B1 reads."""
    mod = types.ModuleType("cutscene.profiles")
    names = {"lean": "token_min", "quality": "quality_max", "max": "token_max"}
    short = {v: k for k, v in names.items()}
    rows: dict[str, dict[str, Any]] = {
        "token_min": {
            "run_budget": "twice_estimate_high",
            "budget_lines_from": None,
            "wind_down_at": None,
        },
        "quality_max": {"run_budget": "optional", "budget_lines_from": None, "wind_down_at": None},
        "token_max": {"run_budget": "required", "budget_lines_from": 0.8, "wind_down_at": 0.9},
    }

    def canonical(name: str) -> str:
        key = name.strip().lower()
        if key in names:
            return names[key]
        if key in short:
            return key
        from cutscene.errors import InvalidInput

        raise InvalidInput(
            f"unknown profile {name!r}",
            fix="use lean, quality, max, token_min, quality_max or token_max",
        )

    def guide(profile: str) -> str:
        return f"# Editing with cutscene: profile {short[profile]}\n\nCall `probe` first.\n"

    def guide_sha256(profile: str) -> str:
        return hashlib.sha256(guide(profile).encode("utf-8")).hexdigest()

    mod.canonical = canonical  # type: ignore[attr-defined]
    mod.short_name = lambda p: short[p]  # type: ignore[attr-defined]
    mod.label = lambda p: f"{short[p]} ({p})"  # type: ignore[attr-defined]
    mod.settings = lambda p: types.SimpleNamespace(profile=p, **rows[p])  # type: ignore[attr-defined]
    mod.guide = guide  # type: ignore[attr-defined]
    mod.guide_sha256 = guide_sha256  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def profiles_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """T1's profiles module, or a stand-in installed for this test when T1 is not in the tree."""
    try:
        import cutscene.profiles as real

        return real
    except ImportError:
        fake = _fake_profiles()
        monkeypatch.setitem(sys.modules, "cutscene.profiles", fake)
        return fake


needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
"""Skip a test when ffmpeg or ffprobe is missing."""


CLAUDE_TRANSCRIPT = """{"type":"system","subtype":"init","model":"claude-opus-5-5","tools":["Bash","Read"]}
{"type":"assistant","message":{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"tool_use","id":"tu_1","name":"Read","input":{"file_path":"instruction.md"}}],"usage":{"input_tokens":12,"cache_read_input_tokens":0,"cache_creation_input_tokens":9000,"output_tokens":40}}}
{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"tu_1","content":"# Task: brief text"}]}}
{"type":"assistant","message":{"id":"msg_2","model":"claude-opus-5-5","content":[{"type":"tool_use","id":"tu_2","name":"Read","input":{"file_path":"out/draft/checks.json"}}],"usage":{"input_tokens":3,"cache_read_input_tokens":9000,"cache_creation_input_tokens":400,"output_tokens":30}}}
{"type":"assistant","message":{"id":"msg_2","model":"claude-opus-5-5","content":[{"type":"text","text":"Reading the report."}],"usage":{"input_tokens":3,"cache_read_input_tokens":9000,"cache_creation_input_tokens":400,"output_tokens":30}}}
{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"tu_2","content":"{\\"schema\\":\\"checks/1\\",\\"checks\\":[1,2,3,4,5,6,7,8,9,10]}"}]}}
{"type":"assistant","message":{"id":"msg_3","model":"claude-opus-5-5","content":[{"type":"tool_use","id":"tu_3","name":"Bash","input":{"command":"cat out/.cache/probe/0123456789abcdef.json | head -5"}}],"usage":{"input_tokens":3,"cache_read_input_tokens":9400,"cache_creation_input_tokens":200,"output_tokens":25}}}
{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"tu_3","content":"{\\"schema\\":\\"media/1\\"}"}]}}
{"type":"assistant","message":{"id":"msg_4","model":"claude-opus-5-5","content":[{"type":"tool_use","id":"tu_4","name":"Bash","input":{"command":"cutscene probe footage"}}],"usage":{"input_tokens":3,"cache_read_input_tokens":9600,"cache_creation_input_tokens":100,"output_tokens":20}}}
{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"tu_4","content":"{\\"status\\":\\"ok\\"}"}]}}
{"type":"result","subtype":"success","is_error":false,"num_turns":4,"result":"DONE","total_cost_usd":0.1,"duration_ms":9000,"usage":{"input_tokens":21,"cache_read_input_tokens":28000,"cache_creation_input_tokens":9700,"output_tokens":115},"permission_denials":[]}
"""
"""Four requests (msg_2 written twice), one read-back of a detail file, one of a cache file, one cutscene call."""

CALL_LOG = """{"tool":"tools/list","surface":"mcp","profile":"quality_max","result_mode":"text","tools":9,"list_tokens":2464}
{"tool":"probe","surface":"mcp","status":"ok","elapsed_ms":120,"result_tokens":310}
{"tool":"transcribe","surface":"mcp","status":"ok","elapsed_ms":900,"result_tokens":1400,"text_tokens":1150}
{"tool":"contact_sheet","surface":"mcp","status":"ok","elapsed_ms":300,"result_tokens":180,"images":["out/.cache/sheets/a.png"],"image_tokens":{"anthropic":1645,"openai":1105}}
{"tool":"validate_edl","surface":"mcp","status":"error","code":"invalid_input","elapsed_ms":40,"result_tokens":220}
{"tool":"render","surface":"mcp","status":"ok","ok":false,"elapsed_ms":9000,"result_tokens":380}
{"tool":"render","surface":"mcp","status":"ok","ok":false,"elapsed_ms":9000,"result_tokens":300}
{"tool":"run_checks","surface":"mcp","status":"ok","ok":true,"elapsed_ms":4000,"result_tokens":110}
{"tool":"render","surface":"mcp","status":"ok","ok":true,"elapsed_ms":9000,"result_tokens":260}
"""
"""A call log in the 8.0 item 6 format: the header, 8 calls, one invalid input, two fix rounds."""


def _run_task(env: BenchEnv, task_id: str, harness: str) -> Any:
    from cutscene.bench.runner import RunSpec, run_one
    from cutscene.schemas.task import Limits

    spec = RunSpec(
        suite="tasks",
        task=task_id,
        model=harness,
        harness=harness,
        variant="tooled",
        rep=1,
        limits=Limits(minutes=10),
        footage=str(env.synthetic),
    )
    return run_one(
        spec,
        config=env.config,
        work_root=env.work,
        ledger=env.ledger,
        yes=True,
        sets_root=env.sets,
        say=lambda _: None,
    )


def assert_task_controls(root: Path, task_id: str, profiles: types.ModuleType | Any) -> None:
    """Run one task's oracle and broken control end to end through ``run_one`` and check both.

    The solution must finish with every hard check passing; the negative
    control must finish with a hard failure that covers every check named in
    the task's ``must_fail``. The two runs go on two threads. Each task has its
    own test file, so every file stays under the 60 s limit of docs/internals/contracts.md
    section 11.
    """
    import json
    from concurrent.futures import ThreadPoolExecutor

    from cutscene.bench.tasks import load_task_by_id

    env = make_env(root)
    sys.modules.setdefault("cutscene.profiles", profiles)
    with ThreadPoolExecutor(max_workers=2) as pool:
        good, bad = pool.map(lambda h: _run_task(env, task_id, h), ("oracle", "broken"))
    task = load_task_by_id(task_id)
    failing = [(c.name, c.rendition) for c in good.checks if c.hard and c.ok is False]
    assert good.outcome == "finished" and good.hard_ok is True, (task_id, failing, good.error)
    assert good.passed
    assert bad.outcome == "finished" and bad.hard_ok is False, task_id
    failed = {c.name for c in bad.checks if c.ok is False}
    assert set(task.must_fail) <= failed, (task_id, task.must_fail, failed)
    lines = [json.loads(line) for line in env.ledger.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2


CODEX_TRANSCRIPT = """{"type":"thread.started","thread_id":"t1"}
{"type":"item.completed","item":{"id":"i1","type":"command_execution","command":"/bin/zsh -lc './bin/cutscene export out/final/receipt.json --target srt --compact'","aggregated_output":"{\\"status\\":\\"ok\\"}","exit_code":0,"status":"completed"}}
{"type":"item.completed","item":{"id":"i2","type":"command_execution","command":"/bin/zsh -lc \\"./bin/cutscene schema checks | python3 -c 'import json; print(open(\\\\\\"out/draft/draft/checks.json\\\\\\").read())'\\"","aggregated_output":"{\\"schema\\":\\"checks/1\\",\\"checks\\":[1,2,3,4,5,6,7,8,9,10,11,12]}","exit_code":0,"status":"completed"}}
{"type":"item.completed","item":{"id":"i3","type":"command_execution","command":"/bin/zsh -lc 'cutscene check out/draft --spec task.toml && cutscene render edl.json --out-dir out/final --no-draft'","aggregated_output":"{\\"status\\":\\"ok\\"}","exit_code":0,"status":"completed"}}
{"type":"item.completed","item":{"id":"i4","type":"command_execution","command":"/bin/zsh -lc 'cat out/.cache/transcribe/0123456789abcdef.json'","aggregated_output":"{\\"schema\\":\\"transcript/1\\"}","exit_code":0,"status":"completed"}}
{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":0,"output_tokens":20}}
"""
"""Codex wraps every command as ``/bin/zsh -lc '...'``: one pure cutscene call naming receipt.json, one
mixed pipeline that reads checks.json, one chain of two cutscene calls, and one cache read. Two read-backs."""

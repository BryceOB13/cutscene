"""The whole loop on the generated test set, through the tool registry.

For every example edit under ``examples/edl/``: validate it, render a draft
and a final, run the house check set on the final (provenance included) and
on the draft, and export it to SRT, VTT (when it has
captions), OpenTimelineIO, Final Cut Pro 7 XML, Remotion and the CapCut
handoff. Every call must return ``ok``, every check must pass, and every
result must fit its budget from docs/internals/contracts.md section 2.

The test builds its own copy of the generated set with the output root inside
it, the layout the default configuration uses (``./out`` under the project
folder), so result paths print relative and the budgets are the ones an agent
sees. The four examples run on four threads. On Nov 24, 2026 the test took
91 s of wall time and 270 s of CPU on an Apple M4 that other jobs held at load
average 175.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config, explicit_config
from cutscene.tokens import json_tokens
from cutscene.tools.registry import Envelope, ToolContext, call_tool, load_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = [
    pytest.mark.slow,
    pytest.mark.needs_ffmpeg,
    pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH"),
]

EXAMPLES = ("talking_head", "talking_head_pack", "lineup", "ramp")
SPECS: dict[str, dict[str, Any]] = {
    "talking_head": {"format": "talking_head"},
    "talking_head_pack": {"format": "talking_head"},
    "lineup": {"format": "lineup"},
    "ramp": {"format": "ramp"},
}
TARGETS = ("srt", "vtt", "otio", "fcpxml", "remotion", "capcut")

VALIDATE_BUDGET = 60
RENDER_BUDGET = 300
CHECKS_BUDGET = 120
EXPORT_BUDGET = 350


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Config:
    from cutscene.core import synth

    built = synth.build_set(tmp_path_factory.mktemp("project"), seed=0, profile="small")
    load_tools()
    return explicit_config(
        [built.root],
        built.root / "out",
        base_dir=built.root,
        pack_dirs=[REPO_ROOT / "packs"],
        env={},
    ).model_copy(update={"asr_engine": "fixture"})


def _call(ctx: ToolContext, name: str, payload: dict[str, Any], budget: int) -> dict[str, Any]:
    envelope: Envelope = call_tool(name, payload, ctx)
    compact = envelope.to_compact_dict()
    assert envelope.status == "ok", (name, json.dumps(compact)[:800])
    tokens = json_tokens(compact)
    assert tokens <= budget, (name, tokens, budget, json.dumps(compact)[:800])
    result = compact["result"]
    assert isinstance(result, dict)
    return result


def _checks(ctx: ToolContext, payload: dict[str, Any]) -> dict[str, Any]:
    envelope = call_tool("run_checks", payload, ctx)
    compact = envelope.to_compact_dict()
    assert envelope.status == "ok", json.dumps(compact)[:800]
    result = compact["result"]
    problems = result.get("problems", [])
    assert json_tokens(compact) <= CHECKS_BUDGET + 80 * len(problems)
    assert result["ok"] is True and not result.get("failed"), json.dumps(problems)[:1200]
    return result


def _one_example(config: Config, name: str) -> dict[str, Any]:
    ctx = ToolContext.create(config, surface="test")
    doc = json.loads((REPO_ROOT / "examples" / "edl" / f"{name}.json").read_text(encoding="utf-8"))
    spec = SPECS[name]
    pack = doc.get("pack")
    out = f"out/{name}"
    summary: dict[str, Any] = {}

    valid = _call(ctx, "validate_edl", {"edl": doc, "spec": spec}, VALIDATE_BUDGET)
    assert valid["ok"] is True and valid["errors"] == 0, valid
    frames = valid["frames"]

    for draft in (True, False):
        rendered = _call(ctx, "render", {"edl": doc, "out_dir": out, "draft": draft}, RENDER_BUDGET)
        assert rendered["frames"] == frames
        assert len(rendered["files"]) == len(doc.get("renditions") or [None])
        folder = str(Path(rendered["files"][0]["path"]).parent)
        payload: dict[str, Any] = {"out_dir": folder, "spec": spec}
        if pack:
            payload["pack"] = pack
        summary["draft_checks" if draft else "final_checks"] = _checks(ctx, payload)
        summary["draft" if draft else "final"] = rendered

    for target in TARGETS:
        if target in ("srt", "vtt") and not doc.get("captions"):
            continue
        exported = _call(
            ctx,
            "export",
            {"edl": doc, "target": target, "out_dir": f"out/{name}_export/{target}"},
            EXPORT_BUDGET,
        )
        assert exported["round_trip"] is True, (target, exported)
        summary[target] = exported
    return summary


def test_every_example_validates_renders_checks_and_exports(project: Config) -> None:
    with ThreadPoolExecutor(max_workers=len(EXAMPLES)) as pool:
        futures = {name: pool.submit(_one_example, project, name) for name in EXAMPLES}
        results = {name: future.result() for name, future in futures.items()}
    for name, summary in results.items():
        final = summary["final_checks"]
        assert final["total"] >= 10, (name, final)
        assert final["check_set"].startswith("house@"), (name, final)
        for kind in ("draft", "final"):
            report = Path(project.base_dir) / summary[kind]["files"][0]["path"]
            assert report.is_file() and report.stat().st_size > 0
            assert (report.parent / "provenance.csv").is_file()
            assert (report.parent / "receipt.json").is_file()

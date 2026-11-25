"""Regression tests for the first code review of the core modules (render, checks, probe, sheets, validate, packs).

Each test rebuilds one finding of the review on generated media and checks the
fixed behavior: nothing outside the roots is read or deleted, a time-varying
grade is refused instead of rendered, correct renders pass provenance, the
check tool finds a draft, and every result stays within its token budget.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from cutscene import safefs
from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.schemas.task import CheckSet, CheckSetEntry
from cutscene.tokens import estimate_tokens, json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]
SECRET = "SECRET-CANARY-7731"


@pytest.fixture
def tree(tmp_path: Path, synth_set: Any) -> Path:
    """``foot/`` (read root, with the generated clips), ``out/`` (write root) and ``outside/`` (neither)."""
    foot = tmp_path / "foot"
    foot.mkdir()
    for name in ("talk.mp4", "wide.mp4"):
        shutil.copy(synth_set.path(name.split(".")[0]), foot / name)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.md").write_text(f"# {SECRET}\n", encoding="utf-8")
    shutil.copy(foot / "talk.mp4", tmp_path / "outside" / "SECRETCLIP.mp4")
    return tmp_path


def _config(tree: Path, **extra: Any) -> Config:
    return explicit_config([tree / "foot"], tree / "out", base_dir=tree, env={}, **extra)


def _ctx(config: Config) -> ToolContext:
    return ToolContext.create(config, surface="test")


def _clip_edl(source: str = "foot/talk.mp4", **extra: Any) -> dict[str, Any]:
    edl: dict[str, Any] = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"talk": {"path": source}},
        "video": [{"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.3}],
    }
    edl.update(extra)
    return edl


# ---------------------------------------------------------------- hard links


def test_probe_does_not_measure_a_hard_link_to_an_outside_file(tree: Path) -> None:
    os.link(tree / "outside" / "SECRETCLIP.mp4", tree / "foot" / "hard.mp4")
    env = call_tool("probe", {"paths": ["foot/hard.mp4"]}, _ctx(_config(tree)))
    if env.status == "ok":
        assert env.result is not None and env.result["count"] == 0
    else:
        assert env.error is not None and env.error.code == "link_in_the_way"


def test_load_context_does_not_return_a_hard_linked_outside_file(tree: Path) -> None:
    packs = tree / "packs"
    shutil.copytree(REPO / "packs" / "example-studio", packs / "example-studio")
    (packs / "example-studio" / "rules.md").unlink()
    os.link(tree / "outside" / "secret.md", packs / "example-studio" / "rules.md")
    config = _config(tree, pack_dirs=[packs])
    env = call_tool("load_context", {"pack": "example-studio"}, _ctx(config))
    assert SECRET not in json.dumps(env.to_compact_dict())


# ---------------------------------------------------------------- render and checks


def test_a_draft_render_keeps_a_file_a_forged_manifest_lists(tree: Path) -> None:
    config = _config(tree)
    draft = tree / "out" / "r" / "draft"
    draft.mkdir(parents=True)
    notes = draft / "my_notes.txt"
    notes.write_text("mine", encoding="utf-8")
    st = notes.stat()
    forged = {
        "schema": safefs.MANIFEST_SCHEMA,
        "files": [
            {
                "path": "my_notes.txt",
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ino": st.st_ino,
            }
        ],
    }
    (draft / safefs.MANIFEST_NAME).write_text(json.dumps(forged), encoding="utf-8")
    env = call_tool("render", {"edl": _clip_edl(), "out_dir": "out/r"}, _ctx(config))
    assert env.status == "ok", env.error
    assert notes.read_text(encoding="utf-8") == "mine"


def test_a_time_varying_grade_is_refused(tree: Path) -> None:
    looks = {
        "t": {
            "intent": "Brighter each frame.",
            "filters": [{"name": "eq", "args": {"brightness": "n/60", "eval": "frame"}}],
        }
    }
    edl = _clip_edl(looks=looks)
    edl["video"][0]["look"] = "t"
    env = call_tool("render", {"edl": edl, "out_dir": "out/t"}, _ctx(_config(tree)))
    assert env.status == "refused", env.to_compact_dict()
    assert env.error is not None and env.error.code == "look_not_allowed"
    assert not (tree / "out" / "t" / "draft" / "edit_master.mp4").exists()


def test_run_checks_finds_the_draft_of_the_out_dir_render_was_given(tree: Path) -> None:
    ctx = _ctx(_config(tree))
    env = call_tool("render", {"edl": _clip_edl(), "out_dir": "out/d"}, ctx)
    assert env.status == "ok", env.error
    checked = call_tool("run_checks", {"out_dir": "out/d"}, ctx)
    assert checked.status == "ok", checked.error
    assert (tree / "out" / "d" / "draft" / "checks.json").is_file()


@pytest.mark.parametrize(
    ("source", "draft"),
    [("mandelbrot=s=320x240:r=30", True), ("testsrc=s=320x240:r=30", False)],
)
def test_correct_renders_pass_provenance(tree: Path, source: str, draft: bool) -> None:
    """Review finding: correct low-motion renders failed the 1 dB neighbor lead (testsrc final, mandelbrot draft)."""
    from cutscene.core.checks import run_checks

    clip = tree / "foot" / "lavfi.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            source,
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-y",
            str(clip),
        ]
    )
    config = _config(tree)
    edl = _clip_edl("foot/lavfi.mp4")
    edl["timeline"] = {"fps": "30/1", "width": 320, "height": 240}
    edl["video"][0].update({"in": 0.2, "out": 1.8})
    env = call_tool("render", {"edl": edl, "out_dir": "out/p", "draft": draft}, _ctx(config))
    assert env.status == "ok", env.error
    folder = tree / "out" / "p" / ("draft" if draft else "")
    report = run_checks(
        folder,
        config=config,
        check_set=CheckSet(name="provenance_only", checks=[CheckSetEntry(name="provenance")]),
        write=False,
    )
    result = next(c for c in report.checks if c.name == "provenance")
    assert result.ok is True, result.detail


# ---------------------------------------------------------------- result budgets


def test_validate_quotes_a_huge_union_tag_within_the_issue_budget(tree: Path) -> None:
    edl = _clip_edl()
    edl["video"] = [{**edl["video"][0], "id": f"s{i}", "kind": "x" * 20_000} for i in range(50)]
    env = call_tool("validate_edl", {"edl": edl}, _ctx(_config(tree)))
    assert env.status == "ok", env.error
    assert json_tokens(env.to_compact_dict()) <= 60 + 90 * 50


def test_validate_quotes_a_cjk_id_within_the_issue_budget(tree: Path) -> None:
    edl = _clip_edl()
    edl["video"][0]["id"] = "鳥" * 300
    env = call_tool("validate_edl", {"edl": edl}, _ctx(_config(tree)))
    assert env.status == "ok", env.error
    assert env.result is not None and env.result["errors"] >= 1
    issues = env.result["issues"]
    assert json_tokens(env.to_compact_dict()) <= 60 + 90 * len(issues)


def test_contact_sheet_over_many_files_lists_twenty_and_names_the_rest(tree: Path) -> None:
    many = tree / "foot" / "many"
    many.mkdir()
    for i in range(25):
        shutil.copy(tree / "foot" / "wide.mp4", many / f"{i:02d}_{'鳥' * 30}.mp4")
    env = call_tool("contact_sheet", {"paths": ["foot/many"], "count": 25}, _ctx(_config(tree)))
    assert env.status == "ok", env.error
    assert env.result is not None
    files = env.result["files"]
    assert len(files) == 20
    assert files[-1].startswith("6 more files, all listed in ")
    detail = tree / files[-1].rsplit(" ", 1)[-1]
    listed = json.loads(detail.read_text(encoding="utf-8"))
    assert len(listed["files"]) == 25
    assert max(env.result["file_of"]) <= 19
    assert json_tokens(env.to_compact_dict()) <= 250 + 35 * 20


def test_probe_cuts_long_path_cells_by_tokens(tree: Path) -> None:
    long = tree / "foot" / "long"
    long.mkdir()
    for i in range(30):
        shutil.copy(tree / "foot" / "wide.mp4", long / f"{i:02d}_{'n' * 200}.mp4")
    env = call_tool("probe", {"paths": ["foot/long"]}, _ctx(_config(tree)))
    assert env.status == "ok", env.error
    assert env.result is not None
    for row in env.result["rows"]:
        assert estimate_tokens(row[0]) <= 24
    assert json_tokens(env.to_compact_dict()) <= 150 + 75 * 30


def test_the_registry_cuts_an_ok_result_over_the_ceiling(tree: Path) -> None:
    from cutscene.tools import registry

    config = _config(tree)
    huge = {"count": 9000, "rows": [[f"/{'x' * 40}/{i}.mp4", i] for i in range(9000)]}
    cut, note = registry._within_ceiling("probe", huge, config)
    assert note is not None and "results/" in note
    assert json_tokens(cut) <= registry.RESULT_CEILING_TOKENS
    assert len(json.dumps(cut)) <= registry.RESULT_CEILING_CHARS
    assert cut["count"] == 9000
    kept, none = registry._within_ceiling("probe", {"count": 1}, config)
    assert kept == {"count": 1} and none is None

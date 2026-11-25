"""End to end on the generated set for the Wave 2 surfaces that are not MCP or the benchmark.

- A photo carousel through the command line: ``photo validate``, ``photo
  render`` and ``photo check`` on ``examples/post/carousel.json``, each
  printing one JSON line.
- A reference analysis and a style match through the registry: a rendered
  edit is analyzed as a reference, and the same render matched against it
  scores 1.0, while a style with half its shot length scores lower.

The MCP session is ``tests/mcp/test_end_to_end.py``, the benchmark
``tests/bench/test_end_to_end.py`` and the demo ``tests/test_demo.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from cutscene import cli
from cutscene.config import explicit_config
from cutscene.schemas.pack import StyleTargets
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool, load_tools

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = [pytest.mark.slow, pytest.mark.needs_ffmpeg]


def _project(synth_set: Any, tmp_path: Path) -> Path:
    root = tmp_path / "project"
    shutil.copytree(synth_set.root, root)
    (root / "cutscene.toml").write_text(
        '[roots]\nfootage = ["."]\noutput = "out"\n\n[asr]\nengine = "fixture"\n',
        encoding="utf-8",
    )
    return root


def _cli(capsys: pytest.CaptureFixture[str], root: Path, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["--config", str(root / "cutscene.toml"), *argv])
    out = capsys.readouterr().out.strip()
    assert "\n" not in out, out[:400]
    body = json.loads(out)
    assert isinstance(body, dict)
    return code, body


def test_a_photo_carousel_through_the_command_line(
    synth_set: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cutscene import profiles

    root = _project(synth_set, tmp_path)
    shutil.copyfile(REPO_ROOT / "examples" / "post" / "carousel.json", root / "carousel.json")
    monkeypatch.chdir(root)
    code, valid = _cli(capsys, root, "photo", "validate", "carousel.json")
    assert code == 0 and valid["result"]["ok"] is True
    code, made = _cli(capsys, root, "photo", "render", "carousel.json", "--out", "out/post")
    assert code == 0 and made["status"] == "ok", made
    assert json_tokens(made) <= profiles.budget_for("photo render")
    slides = sorted((root / "out" / "post").glob("*.jpg"))
    assert len(slides) == len(json.loads((root / "carousel.json").read_text())["slides"])
    # The carousel task's spec: 432x540, three to ten slides (tasks/carousel).
    code, checked = _cli(capsys, root, "photo", "check", "out/post", "--task", "carousel")
    result = checked["result"]
    # Every hard check passes; photo_report (soft) asks for the editor's REPORT.md.
    assert checked["status"] == "ok" and result["ok"] is True, result.get("problems")
    assert code == 0
    assert json_tokens(checked) <= profiles.budget_for(
        "photo check", issues=len(result.get("problems", []))
    )


def test_a_reference_analysis_and_a_style_match(synth_set: Any, tmp_path: Path) -> None:
    pytest.importorskip("cv2", reason="reference analysis needs the reference extra")
    from cutscene import profiles

    root = _project(synth_set, tmp_path)
    shutil.copyfile(REPO_ROOT / "examples" / "edl" / "lineup.json", root / "lineup.json")
    load_tools()
    config = explicit_config([root], root / "out", base_dir=root, env={}).model_copy(
        update={"asr_engine": "fixture"}
    )
    ctx = ToolContext.create(config, surface="test")
    rendered = call_tool(
        "render", {"edl": "lineup.json", "out_dir": "out/lineup", "draft": False}, ctx
    )
    assert rendered.status == "ok", rendered.to_compact_dict()
    video = (rendered.result or {})["files"][0]["path"]

    analyzed = call_tool("reference_analyze", {"video": video, "out_dir": "out/ref"}, ctx)
    assert analyzed.status == "ok", analyzed.to_compact_dict()
    assert json_tokens(analyzed.to_compact_dict()) <= profiles.budget_for("reference_analyze")
    result = analyzed.result or {}
    assert result["shots"] >= 2 and result["targets"] > 0 and result["ref"]

    same = call_tool("style_match", {"video": video, "style": result["style"]}, ctx)
    assert same.status == "ok" and (same.result or {})["score"] == 1.0, same.to_compact_dict()
    assert json_tokens(same.to_compact_dict()) <= profiles.budget_for("style_match")

    style = StyleTargets.from_json((root / result["style"]).read_text(encoding="utf-8"))
    halved = style.model_copy(
        update={
            "targets": [
                t.model_copy(update={"value": t.value / 2})
                if t.name == "shot_length_median_s"
                else t
                for t in style.targets
            ]
        }
    )
    (root / "out" / "halved.json").write_text(halved.to_json(), encoding="utf-8")
    other = call_tool("style_match", {"video": video, "style": "out/halved.json"}, ctx)
    body = other.result or {}
    assert other.status == "ok" and body["score"] < 1.0
    assert body["misses"] and body["misses"][0]["name"] == "shot_length_median_s"

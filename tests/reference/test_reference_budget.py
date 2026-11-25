"""Gate (g) on the tool surface: reference_analyze and style_match results fit 400 tokens with both recognizers off.

Split from test_measure.py so each file stays under 60 s on a loaded machine.
"""

from __future__ import annotations

import json
from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.reference.measure import reference_dir
from cutscene.schemas.pack import StyleTargets
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg


def _bed_clip(r1_media: Path) -> Path:
    return fx.bed_clip(r1_media)


def test_tool_results_fit_400_tokens_with_both_recognizers_off(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    clip = _bed_clip(r1_media)
    ctx = ToolContext.create(r1_config, surface="test")
    env = call_tool("reference_analyze", {"video": clip.name}, ctx)
    assert env.status == "ok", env.to_compact_dict()
    compact = env.to_compact_dict()
    assert json_tokens(compact) <= 400
    assert "sheet" not in json.dumps(compact)
    # Until docs/internals/contracts.md 8.0 item 8 adds `ref`, it is the folder of the style path
    # (<cache>/reference/<ref>/style.json). The newest profile in the shared
    # cache is not it when another test wrote one later.
    ref = compact["result"].get("ref") or Path(compact["result"]["style"]).parent.name
    assert (reference_dir(r1_config, ref) / "style.json").is_file()
    copied = call_tool(
        "reference_analyze",
        {"video": clip.name, "out_dir": str(Path(r1_config.output_root or ".") / "refout")},
        ctx,
    )
    assert copied.status == "ok" and copied.verified == {
        "readback": "ok",
        "targets": len(
            StyleTargets.model_validate_json(
                (Path(r1_config.output_root or ".") / "refout" / "style.json").read_text(
                    encoding="utf-8"
                )
            ).targets
        ),
    }
    assert (Path(r1_config.output_root or ".") / "refout" / "profile.json").is_file()
    assert json_tokens(copied.to_compact_dict()) <= 400
    match = call_tool("style_match", {"video": clip.name, "style": ref}, ctx)
    assert match.status == "ok"
    assert match.result is not None and match.result["score"] == 1.0
    assert json_tokens(match.to_compact_dict()) <= 400

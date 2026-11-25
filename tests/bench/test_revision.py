"""Tests for the revision round (module B1: bench/revision.py)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from _b1_fixtures import HAS_FFMPEG, REPO_ROOT

from cutscene.bench.revision import REVISION_CHECKS, revision_checks, revision_detail
from cutscene.core import edl as e
from cutscene.schemas.notes import Notes

BASE: dict[str, Any] = json.loads(
    (REPO_ROOT / "examples" / "edl" / "talking_head.json").read_text(encoding="utf-8")
)
NOTES: dict[str, Any] = json.loads(
    (REPO_ROOT / "examples" / "notes" / "revision.json").read_text(encoding="utf-8")
)

ANSWERS = [
    {"note": "n1", "status": "done", "text": "v1 ends two frames sooner.", "changed": ["v1"]},
    {"note": "n2", "status": "done", "text": "The last cue reads as written.", "changed": []},
    {"note": "n3", "status": "done", "text": "Music from -6 to -9 dB.", "changed": []},
    {"note": "n4", "status": "partly", "text": "Zoom 1.1 to 1.05.", "changed": ["v2"]},
]


def _revised(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    seg = {s["id"]: s for s in doc["video"]}
    seg["v1"]["out"] = changes.get("v1_out", 1.267)
    seg["v2"]["zoom"] = 1.05
    doc["captions"]["cues"][3]["text"] = "voice, so captions"
    doc["audio"]["music"]["gain_db"] = -9
    if "v3_in" in changes:
        seg["v3"]["in"] = changes["v3_in"]
    return doc


def _outcomes(
    base: dict[str, Any], revised: dict[str, Any], notes: dict[str, Any], **kw: Any
) -> dict[str, bool | None]:
    found = revision_checks(
        e.load_edl(base), e.load_edl(revised), Notes.model_validate(notes), **kw
    )
    assert [o.name for o in found] == list(REVISION_CHECKS)
    assert all(o.layer == "brief" and o.hard for o in found)
    return {o.name: o.ok for o in found}


def test_a_full_answer_passes_and_skips_the_voice_check() -> None:
    notes = {**NOTES, "answers": ANSWERS, "edl_sha256": e.edl_sha256(e.load_edl(BASE))}
    assert _outcomes(BASE, _revised(), notes) == {
        "revision_answered": True,
        "revision_direction": True,
        "revision_untouched": True,
        "revision_voice_unchanged": None,
    }


def test_an_unanswered_note_or_a_wrong_hash_fails_answered() -> None:
    declined = [*ANSWERS[:3], {"note": "n4", "status": "declined", "text": "Kept the punch-in."}]
    assert _outcomes(BASE, _revised(), {**NOTES, "answers": declined})["revision_answered"] is False
    wrong = {**NOTES, "answers": ANSWERS, "edl_sha256": "f" * 64}
    assert _outcomes(BASE, _revised(), wrong)["revision_answered"] is False


def test_moving_an_unnamed_segment_fails_untouched() -> None:
    notes = {**NOTES, "answers": ANSWERS}
    found = _outcomes(BASE, _revised(v3_in=3.4), notes)
    assert found["revision_untouched"] is False
    detail = revision_detail(
        e.load_edl(BASE), e.load_edl(_revised(v3_in=3.4)), Notes.model_validate(notes)
    )
    assert detail["unnamed_changes"] == ["segment v3"]


def test_trimming_the_wrong_way_fails_direction() -> None:
    notes = {**NOTES, "answers": ANSWERS}
    found = _outcomes(BASE, _revised(v1_out=1.4), notes)
    assert found["revision_direction"] is False
    detail = revision_detail(
        e.load_edl(BASE), e.load_edl(_revised(v1_out=1.4)), Notes.model_validate(notes)
    )
    assert detail["wrong_direction"] == ["n1"]


def test_cues_shifted_by_a_trim_are_not_counted_as_changes() -> None:
    revised = _revised()
    for cue in revised["captions"]["cues"][1:]:
        cue["from"] = round(cue["from"] - 0.033, 3)
        cue["to"] = round(cue["to"] - 0.033, 3)
    assert _outcomes(BASE, revised, {**NOTES, "answers": ANSWERS})["revision_untouched"] is True


@pytest.mark.slow
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_a_music_only_revision_keeps_the_voice_stem(tool_config, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from cutscene.core.render import render
    from cutscene.core.render.receipt import load_receipt

    revised = copy.deepcopy(BASE)
    revised["audio"]["music"]["gain_db"] = -9
    notes = {
        "schema": "notes/1",
        "notes": [NOTES["notes"][2]],
        "answers": [{"note": "n3", "status": "done", "text": "Music from -6 to -9 dB."}],
    }
    out = Path(tool_config.output_root)
    render(BASE, out / "base", config=tool_config, draft=True)
    render(revised, out / "revised", config=tool_config, draft=True)
    base_receipt = load_receipt(out / "base" / "draft" / "receipt.json")
    revised_receipt = load_receipt(out / "revised" / "draft" / "receipt.json")
    found = _outcomes(
        BASE, revised, notes, base_receipt=base_receipt, revised_receipt=revised_receipt
    )
    assert found == {
        "revision_answered": True,
        "revision_direction": True,
        "revision_untouched": True,
        "revision_voice_unchanged": True,
    }
    louder = copy.deepcopy(revised)
    louder["audio"]["voice"]["highpass_hz"] = 200
    render(louder, out / "louder", config=tool_config, draft=True)
    changed = load_receipt(out / "louder" / "draft" / "receipt.json")
    found = _outcomes(BASE, louder, notes, base_receipt=base_receipt, revised_receipt=changed)
    assert found["revision_voice_unchanged"] is False and found["revision_untouched"] is False


def test_the_runner_scores_the_harness_notes_with_the_agent_answers(tmp_path: Path) -> None:
    """An agent that rewrites every note as ``other`` and changes nothing still fails direction."""
    from cutscene.bench.runner import _revision_outcomes

    run_dir, logs = tmp_path / "run", tmp_path / "logs"
    (run_dir / "base").mkdir(parents=True)
    logs.mkdir()
    (logs / "base_edl.json").write_text(json.dumps(BASE), encoding="utf-8")
    (logs / "base_notes.json").write_text(json.dumps(NOTES), encoding="utf-8")
    rewritten = copy.deepcopy(NOTES)
    for note in rewritten["notes"]:
        note["fix"] = "other"
    rewritten["answers"] = ANSWERS
    (run_dir / "notes.json").write_text(json.dumps(rewritten), encoding="utf-8")
    (run_dir / "base" / "edl.json").write_text(json.dumps(_revised()), encoding="utf-8")
    found = {
        o.name: o.ok
        for o in _revision_outcomes(e.load_edl(BASE), run_dir, logs, tmp_path / "render")
    }
    assert found["revision_answered"] is True
    assert found["revision_direction"] is False
    revised = {
        o.name: o.ok
        for o in _revision_outcomes(e.load_edl(_revised()), run_dir, logs, tmp_path / "render")
    }
    assert revised["revision_direction"] is True and revised["revision_untouched"] is True

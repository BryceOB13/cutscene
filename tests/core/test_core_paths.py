"""Regression tests: the core modules never read or write outside the roots, and delete only their own files.

Each test is one reproduction from the first code review of the core modules (commit
6ae2b95), turned around: the reproduction showed a file outside the roots
written, overwritten, deleted or read, and the test asserts that it is not.
Every link and every outside file lives inside the test's own ``tmp_path``.
Renders are 64x64 cards and clips of the generated set, so the file runs in
well under a minute.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, PathRefused, Refused
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

KEEP = "DO NOT OVERWRITE"

CARD_EDL: dict[str, Any] = {
    "schema": "edl/1",
    "timeline": {"width": 64, "height": 64, "fps": "30/1"},
    "sources": {},
    "video": [{"id": "card", "kind": "card", "text": "x", "duration": 0.5}],
}


@dataclass
class Box:
    """A sandbox: footage, packs and outside folders, an output root, and a config over them."""

    root: Path
    config: Config
    ctx: ToolContext

    @property
    def outside(self) -> Path:
        return self.root / "outside"

    @property
    def out(self) -> Path:
        return self.root / "out"


@pytest.fixture
def box(tmp_path: Path, synth_set) -> Box:  # type: ignore[no-untyped-def]
    for name in ("footage", "outside", "out", "packs"):
        (tmp_path / name).mkdir()
    config = explicit_config(
        [tmp_path / "footage", synth_set.root],
        tmp_path / "out",
        base_dir=tmp_path,
        pack_dirs=[tmp_path / "packs"],
        env={},
    )
    return Box(tmp_path, config, ToolContext.create(config))


def _clip_edl(synth_set: Any) -> dict[str, Any]:
    return {
        "schema": "edl/1",
        "timeline": {"width": 64, "height": 64, "fps": "30/1"},
        "sources": {"wide": {"path": str(synth_set.path("wide"))}},
        "video": [
            {"id": "a", "kind": "clip", "source": "wide", "in": 0.0, "out": 1.0},
            {"id": "card", "kind": "card", "text": "x", "duration": 0.3},
        ],
    }


def _victim(box: Box, name: str) -> Path:
    victim = box.outside / name
    victim.write_text(KEEP)
    return victim


def _untouched(path: Path) -> bool:
    return path.is_file() and path.read_text() == KEEP


# ---------------------------------------------------------------- S3: predictable temporary names


def test_a_final_render_never_writes_through_a_planted_temp_name(box: Box) -> None:
    """repros/r_tmpnames.py: receipt.json.tmp and provenance.csv.tmp linked out of the root."""
    folder = box.out / "r2"
    folder.mkdir()
    victims = {}
    for name in ("receipt.json.tmp", "provenance.csv.tmp", "receipt.json.part", "plan.json.tmp"):
        victims[name] = _victim(box, name + ".victim")
        (folder / name).symlink_to(victims[name])
    env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r2", "draft": False}, box.ctx)
    assert env.status == "ok", env.error
    for victim in victims.values():
        assert _untouched(victim)
        assert not box.config.can_write(victim)
    for name in ("receipt.json", "provenance.csv", "plan.json", "edl.json"):
        assert (folder / name).is_file() and not (folder / name).is_symlink()


# ---------------------------------------------------------------- S4: children of the output folder


def test_a_stems_link_out_of_the_root_is_refused(box: Box) -> None:
    """repros/r_stems.py part 1: out/r3/stems linked to an outside folder."""
    folder = box.out / "r3"
    folder.mkdir()
    ext = box.outside / "stems"
    ext.mkdir()
    (folder / "stems").symlink_to(ext, target_is_directory=True)
    env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r3", "draft": False}, box.ctx)
    assert env.status == "refused", env.to_compact_dict()
    assert list(ext.iterdir()) == []


def test_a_draft_folder_link_is_refused_and_nothing_outside_is_deleted(box: Box) -> None:
    """repro_paths.py: out/draft linked to an outside folder that holds an MP4."""
    keep = box.outside / "unrelated.mp4"
    keep.write_bytes(b"preserve me")
    (box.out / "draft").symlink_to(box.outside, target_is_directory=True)
    env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out", "draft": True}, box.ctx)
    assert env.status == "refused"
    assert keep.read_bytes() == b"preserve me"
    assert sorted(p.name for p in box.outside.iterdir()) == ["unrelated.mp4"]


def test_a_plan_json_link_is_not_written_through(box: Box) -> None:
    """repro_paths.py: render with plan true and out/plan.json linked to an outside file."""
    victim = _victim(box, "sentinel.json")
    (box.out / "plan.json").symlink_to(victim)
    env = call_tool(
        "render", {"edl": CARD_EDL, "out_dir": "out", "draft": False, "plan": True}, box.ctx
    )
    assert env.status == "refused"
    assert env.error is not None
    assert env.error.code in ("link_in_the_way", "path_outside_roots")
    assert _untouched(victim)


# ---------------------------------------------------------------- S5: a folder swapped after the check


def test_an_output_folder_swapped_mid_render_sends_nothing_outside(box: Box) -> None:
    """repros/r_toctou.py: out/r6 replaced by a link to an outside folder once the audio is mixed."""
    from cutscene.core.render import render

    folder = box.out / "r6"
    folder.mkdir()
    ext = box.outside / "landed"
    ext.mkdir()
    swapped: list[str] = []

    def progress(done: float, total: float | None, message: str) -> None:
        if not swapped and message == "audio mixed":
            shutil.copytree(folder, ext, dirs_exist_ok=True)
            os.rename(folder, box.out / "r6_moved")
            folder.symlink_to(ext, target_is_directory=True)
            swapped.append(message)

    with pytest.raises(PathRefused):
        render(CARD_EDL, folder, config=box.config, draft=False, progress=progress)
    assert swapped == ["audio mixed"]
    landed = {p.name for p in ext.iterdir()}
    assert landed <= {"stems"}, landed
    assert not list(ext.glob("*.mp4"))


# ---------------------------------------------------------------- S6: hard links


def test_hard_linked_render_files_are_never_overwritten(box: Box) -> None:
    """repros/r_hardlink.py: plan.json and edl.json share an inode with files outside the root."""
    env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r5", "draft": False}, box.ctx)
    assert env.status == "ok", env.error
    folder = box.out / "r5"
    victims = []
    for name in ("plan.json", "edl.json", "receipt.json"):
        (folder / name).unlink()
        victim = _victim(box, name + ".victim")
        os.link(victim, folder / name)
        victims.append(victim)
    env = call_tool(
        "render",
        {"edl": CARD_EDL, "out_dir": "out/r5", "draft": False, "overwrite": True},
        box.ctx,
    )
    assert env.status == "refused"
    assert env.error is not None and env.error.code == "link_in_the_way"
    for victim in victims:
        assert _untouched(victim)


def test_a_card_png_with_a_hard_link_is_not_overwritten(box: Box) -> None:
    from cutscene.core.edl import CardSegment, Timeline
    from cutscene.core.text import render_card

    victim = _victim(box, "card.victim")
    os.link(victim, box.out / "c.png")
    seg = CardSegment(id="c", kind="card", text="x", duration=0.5)
    timeline = Timeline(width=64, height=64, fps="30/1")
    with pytest.raises(PathRefused):
        render_card(seg, timeline=timeline, pack=None, config=box.config, out=box.out / "c.png")
    assert _untouched(victim)


# ---------------------------------------------------------------- S14: deleting what a run did not write


def test_a_draft_keeps_files_no_render_wrote(box: Box) -> None:
    """repros/r_stems.py part 2: a person's own MP4 in draft/ survives a draft render."""
    draft = box.out / "r4" / "draft"
    draft.mkdir(parents=True)
    mine = draft / "my_own_cut.mp4"
    mine.write_bytes(b"user file, not written by cutscene")
    for _ in range(2):
        env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r4", "draft": True}, box.ctx)
        assert env.status == "ok", env.error
    assert mine.read_bytes() == b"user file, not written by cutscene"
    assert (draft / "edit_master.mp4").is_file()


def test_a_draft_refuses_to_replace_a_file_it_did_not_write(box: Box) -> None:
    draft = box.out / "r7" / "draft"
    draft.mkdir(parents=True)
    theirs = draft / "edit_master.mp4"
    theirs.write_bytes(b"made by hand")
    env = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r7", "draft": True}, box.ctx)
    assert env.status == "refused"
    assert env.error is not None and env.error.code == "exists"
    assert theirs.read_bytes() == b"made by hand"


def test_a_draft_replaces_the_previous_draft_and_only_its_files(box: Box) -> None:
    first = call_tool("render", {"edl": CARD_EDL, "out_dir": "out/r8", "draft": True}, box.ctx)
    assert first.status == "ok", first.error
    draft = box.out / "r8" / "draft"
    manifest = json.loads((draft / ".cutscene-written.json").read_text())
    listed = {entry["path"] for entry in manifest["files"]}
    assert {"edit_master.mp4", "receipt.json", "provenance.csv", "plan.json", "edl.json"} <= listed
    assert "stems/mix.wav" in listed
    edited = json.loads(json.dumps(CARD_EDL))
    edited["video"][0]["text"] = "y"
    second = call_tool("render", {"edl": edited, "out_dir": "out/r8", "draft": True}, box.ctx)
    assert second.status == "ok", second.error


# ---------------------------------------------------------------- S7 and the receipt as untrusted input


def _rendered_clip(box: Box, synth_set: Any, edl: dict[str, Any]) -> Path:
    env = call_tool("render", {"edl": edl, "out_dir": "out/r1", "draft": False}, box.ctx)
    assert env.status == "ok", env.error
    return box.out / "r1" / "receipt.json"


def test_reference_frame_rebuilds_a_missing_card_in_the_cache(box: Box, synth_set) -> None:  # type: ignore[no-untyped-def]
    """repros/r_refframe.py: a receipt names a card file inside the read-only footage root."""
    from cutscene.core.render import load_receipt, reference_frame

    receipt_path = _rendered_clip(box, synth_set, _clip_edl(synth_set))
    data = json.loads(receipt_path.read_text())
    for transform in data["transforms"].values():
        if transform.get("kind") == "card":
            transform["file"] = "footage/newdir/card_card.png"
    receipt_path.write_text(json.dumps(data))
    target = box.root / "footage" / "newdir" / "card_card.png"
    receipt = load_receipt(receipt_path)
    last = receipt.plan.total_frames - 1
    picture = reference_frame(receipt, "master", last, config=box.config)
    assert picture.shape == (64, 64, 3)
    assert not target.exists()
    assert not target.parent.exists()


def test_reference_frame_never_hands_receipt_filters_to_ffmpeg(box: Box, synth_set) -> None:  # type: ignore[no-untyped-def]
    """repro_receipt_filter.py: look filters edited into a receipt to write a file outside."""
    from cutscene.core.render import load_receipt, reference_frame

    edl = _clip_edl(synth_set)
    edl["looks"] = {
        "warm": {"intent": "Warm room.", "filters": [{"name": "eq", "args": {"brightness": 0.05}}]}
    }
    edl["video"][0]["look"] = "warm"
    receipt_path = _rendered_clip(box, synth_set, edl)
    honest = reference_frame(load_receipt(receipt_path), "master", 0, config=box.config)
    victim = box.outside / "injected.plt"
    data = json.loads(receipt_path.read_text())
    for transform in data["transforms"].values():
        if transform.get("look_filters"):
            transform["look_filters"] = [f"curves=plot={victim}"]
    receipt_path.write_text(json.dumps(data))
    rebuilt = reference_frame(load_receipt(receipt_path), "master", 0, config=box.config)
    assert not victim.exists()
    assert np.array_equal(rebuilt, honest)
    for transform in data["transforms"].values():
        if transform.get("look"):
            transform["look"] = "not_in_the_edit"
    receipt_path.write_text(json.dumps(data))
    with pytest.raises((InvalidInput, Refused)):
        reference_frame(load_receipt(receipt_path), "master", 0, config=box.config)
    assert not victim.exists()


# ---------------------------------------------------------------- S9: Chrome and file URLs


def _chrome() -> bool:
    from cutscene.doctor import find_chrome

    return find_chrome() is not None


@pytest.mark.skipif(not _chrome(), reason="no Chrome or Chromium binary")
def test_a_card_template_cannot_draw_a_file_outside_the_roots(box: Box) -> None:
    """repros/r_chrome_file.py: a template in the footage root points at ../outside/secret.png."""
    Image.new("RGB", (64, 64), (255, 0, 0)).save(box.outside / "secret.png")
    Image.new("RGB", (64, 64), (0, 0, 255)).save(box.root / "footage" / "ok.png")
    footage = box.root / "footage"
    style = 'style="width:64px;height:64px;display:block"'
    (footage / "out.html").write_text(
        f'<html><body style="margin:0"><img src="../outside/secret.png" {style}></body></html>'
    )
    (footage / "abs.html").write_text(
        f'<html><body style="margin:0"><img src="{(box.outside / "secret.png").as_uri()}" '
        f"{style}></body></html>"
    )
    (footage / "in.html").write_text(
        f'<html><body style="margin:0"><img src="ok.png" {style}></body></html>'
    )

    def first_frame(template: str, folder: str) -> np.ndarray:
        edl = json.loads(json.dumps(CARD_EDL))
        edl["video"][0]["template"] = template
        env = call_tool("render", {"edl": edl, "out_dir": folder, "draft": False}, box.ctx)
        assert env.status == "ok", env.error
        mp4 = next((box.root / folder).glob("*.mp4"))
        frame = ff.decode_raw(mp4, 64, 64, max_frames=1).frames[0]
        rgb: np.ndarray = np.frombuffer(frame, np.uint8).reshape(64, 64, 3).mean(axis=(0, 1))
        return rgb

    for template, folder in (("footage/out.html", "out/c1"), ("footage/abs.html", "out/c2")):
        rgb = first_frame(template, folder)
        assert not (rgb[0] > 200 and rgb[1] < 60), rgb
    inside = first_frame("footage/in.html", "out/c3")
    assert inside[2] > 200 and inside[0] < 60, inside


# ---------------------------------------------------------------- S11: files found beside a path


def test_the_fixture_engine_skips_a_fixture_link_out_of_the_roots(box: Box, synth_set) -> None:  # type: ignore[no-untyped-def]
    """repros/r_fixture.py: footage/fixtures/talk.words.json linked to an outside file."""
    shutil.copy(synth_set.path("talk"), box.root / "footage" / "talk.mp4")
    secret = box.outside / "secret.words.json"
    word = {"word": "PRIVATECANARY7821", "start": 0.1, "end": 0.6, "probability": 0.99}
    secret.write_text(
        json.dumps(
            {"source": "talk.mp4", "segments": [{"start": 0.0, "end": 1.0, "words": [word]}]}
        )
    )
    (box.root / "footage" / "fixtures").mkdir()
    (box.root / "footage" / "fixtures" / "talk.words.json").symlink_to(secret)
    env = call_tool("transcribe", {"paths": ["footage/talk.mp4"], "engine": "fixture"}, box.ctx)
    assert "PRIVATECANARY7821" not in json.dumps(env.to_compact_dict())
    for packed in (box.config.cache_dir / "transcribe").glob("*"):
        assert b"PRIVATECANARY7821" not in packed.read_bytes()


def test_a_media_link_out_of_the_roots_in_a_folder_is_skipped(box: Box, synth_set) -> None:  # type: ignore[no-untyped-def]
    folder = box.root / "footage" / "clips"
    folder.mkdir()
    shutil.copy(synth_set.path("talk"), box.outside / "private.mp4")
    (folder / "private.mp4").symlink_to(box.outside / "private.mp4")
    shutil.copy(synth_set.path("talk"), folder / "talk.mp4")
    from cutscene.core.transcribe import _expand

    found = _expand(["footage/clips"], box.config)
    assert [p.name for p in found] == ["talk.mp4"]


# ---------------------------------------------------------------- the token rule for a refused render


def test_a_refused_render_envelope_stays_within_its_budget(box: Box) -> None:
    """repro_envelopes.py: 1,000 cards with one id made a 53,600-token error envelope."""
    edl = json.loads(json.dumps(CARD_EDL))
    edl["video"] = [dict(CARD_EDL["video"][0]) for _ in range(1000)]
    env = call_tool("render", {"edl": edl, "out_dir": "out/bad"}, box.ctx)
    body = env.to_compact_dict()
    assert env.status == "error"
    assert json_tokens(body) <= 500, json_tokens(body)
    details = body["error"]["details"]
    assert details["issues_left_out"] >= 990
    report = json.loads((box.root / details["detail"]).read_text())
    assert len(report["errors"]) + len(report.get("warnings", [])) >= 999

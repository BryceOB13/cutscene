"""Module C2: the Remotion export.

The offline tests check edit.json against the edit's own time model, the
written project, the folder links, the look fit, the fidelity lists and
``verify_project`` against stand-in ``node`` and ``npx`` programs.

The tests marked ``needs_node`` run Remotion itself. They need the
template's packages installed once, which the optional CI job does with
``npm ci`` in ``src/cutscene/connectors/remotion_template`` (or point
``CUTSCENE_REMOTION_NODE_MODULES`` at a ``node_modules`` folder installed
from the template's ``package-lock.json``), plus node 20 and a Chrome, or
the headless shell from ``npx remotion browser ensure``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config
from cutscene.connectors import remotion
from cutscene.core import edl as e
from cutscene.errors import CutsceneError, NotFound, Refused, Unavailable
from cutscene.schemas.export import ExportRequest

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "src" / "cutscene" / "connectors" / "remotion_template"

pytestmark = pytest.mark.needs_ffmpeg


# ---------------------------------------------------------------- helpers


def _example(name: str) -> e.Edl:
    return e.load_edl(json.loads((REPO / "examples" / "edl" / f"{name}.json").read_text("utf-8")))


def _pack(doc: e.Edl, config: Config) -> Any:
    if doc.pack is None:
        return None
    from cutscene.packs.load import pack_for

    return pack_for(doc, config)


def _request(doc: e.Edl, config: Config, name: str, **options: Any) -> ExportRequest:
    from cutscene.core.probe import media_for_edl

    pack = _pack(doc, config)
    assert config.output_root is not None
    out = config.output_root / name
    out.mkdir(parents=True, exist_ok=True)
    return ExportRequest(
        edl=doc,
        target="remotion",
        out_dir=out,
        config=config,
        media=media_for_edl(doc, config, pack),
        name=name,
        pack=pack,
        options=options,
    )


def _media_frames(piece: dict[str, Any], fps: Fraction, src_fps: Fraction) -> list[int]:
    """The source frames Remotion asks for: time = (startFrom + j * playbackRate) / fps, the frame that holds it."""
    out = []
    for j in range(piece["durationInFrames"]):
        t = (piece["startFrom"] + j * piece["playbackRate"]) / float(fps)
        out.append(math.floor(t * float(src_fps)))
    return out


# ---------------------------------------------------------------- edit.json


def test_edit_data_of_lineup_has_one_sequence_per_segment_and_the_layout_length(
    tool_config: Config,
) -> None:
    from cutscene.core.probe import media_for_edl

    doc = _example("lineup")
    data = remotion.edit_data(doc, media_for_edl(doc, tool_config), config=tool_config)
    lay = e.layout(doc)
    assert data["format"] == remotion.EDIT_FORMAT
    assert data["durationInFrames"] == lay.total_frames
    assert data["fpsRational"] == "30/1" and data["fps"] == 30.0
    (comp,) = data["compositions"]
    assert comp["id"] == "master" and (comp["width"], comp["height"]) == (360, 640)
    assert [s["id"] for s in comp["segments"]] == [seg.id for seg in doc.video]
    for item, span in zip(comp["segments"], lay.spans, strict=True):
        assert (item["from"], item["durationInFrames"]) == (span.start_frame, span.frames)
    assert comp["segments"][-1]["from"] + comp["segments"][-1]["durationInFrames"] == (
        lay.total_frames
    )


def test_constant_speed_clips_ask_for_the_frames_of_the_frame_map(tool_config: Config) -> None:
    """Every clip of lineup and talking_head, read back the way Remotion computes its media time."""
    from cutscene.core.probe import media_for_edl

    for name in ("lineup", "talking_head"):
        doc = _example(name)
        media = media_for_edl(doc, tool_config)
        data = remotion.edit_data(doc, media, config=tool_config)
        lay = e.layout(doc)
        fps = lay.fps
        for item in data["compositions"][0]["segments"]:
            if item["kind"] != "clip":
                continue
            seg = doc.segment(item["id"])
            assert isinstance(seg, e.ClipSegment) and isinstance(seg.speed, (int, float))
            v = media[seg.source].video
            assert v is not None and v.fps is not None
            src_fps = e.parse_fps(v.fps)
            (piece,) = item["pieces"]
            got = _media_frames(piece, fps, src_fps)
            body = got[item["head"] : item["head"] + item["durationInFrames"]]
            span = lay.span(seg.id)
            want = e.frame_map(
                seg,
                out_frames=span.frames,
                timeline_fps=fps,
                source_fps=src_fps,
                source_frames=v.frames,
            )
            assert body == want, (name, seg.id)


def test_safe_offset_keeps_every_time_inside_its_frame() -> None:
    # 30000/1001 on a 30/1 timeline at speed 1: fractional parts reach 1000/1001.
    per_frame = Fraction(30000, 1001) / 30
    d = remotion.safe_offset(Fraction(15), per_frame, 120)
    assert d == remotion.TIME_EPSILON
    for j in range(120):
        x = 15 + j * per_frame
        assert math.floor(x + d) == math.floor(x)
    # A whole number of source frames per output frame: the same small step.
    assert remotion.safe_offset(Fraction(3), Fraction(4), 50) == remotion.TIME_EPSILON
    # A run that leaves less room than the step gets half of it.
    tight = Fraction(999_999, 1_000_000)
    d = remotion.safe_offset(Fraction(0), tight, 10)
    assert d == Fraction(1, 2_000_000)
    assert all(math.floor(j * tight + d) == math.floor(j * tight) for j in range(10))
    assert remotion.safe_offset(0.25, 0.5, 4) == pytest.approx(1e-6)


def test_ramps_become_pieces_that_cover_the_clip(tool_config: Config) -> None:
    from cutscene.core.probe import media_for_edl

    doc = _example("ramp")
    media = media_for_edl(doc, tool_config)
    data = remotion.edit_data(doc, media, config=tool_config)
    lay = e.layout(doc)
    assert [c["id"] for c in data["compositions"]] == ["9x16", "1x1"]
    seg_r1 = data["compositions"][0]["segments"][0]
    seg = doc.segment("r1")
    assert isinstance(seg, e.ClipSegment)
    assert len(seg_r1["pieces"]) > 1
    assert sum(p["durationInFrames"] for p in seg_r1["pieces"]) == lay.span("r1").frames
    v = media[seg.source].video
    assert v is not None and v.fps is not None
    src_fps = e.parse_fps(v.fps)
    got: list[int] = []
    for piece in seg_r1["pieces"]:
        got += _media_frames(piece, lay.fps, src_fps)
    want = e.frame_map(
        seg,
        out_frames=lay.span("r1").frames,
        timeline_fps=lay.fps,
        source_fps=src_fps,
        source_frames=v.frames,
    )
    assert max(abs(a - b) for a, b in zip(got, want, strict=True)) <= 1
    # The constant quarter-speed stretch after the ramp is on the frame map exactly.
    tail = seg_r1["pieces"][-1]
    start = tail["from"]
    assert got[start:] == want[start:]
    # The square rendition is a centered window of the master: its crops differ.
    crop_9x16 = data["compositions"][0]["segments"][0]["crop"]
    crop_1x1 = data["compositions"][1]["segments"][0]["crop"]
    assert crop_9x16 != crop_1x1 and crop_1x1[2] == crop_1x1[3]


def test_transitions_use_the_renderers_weights(tool_config: Config) -> None:
    from cutscene.core.probe import media_for_edl
    from cutscene.core.render.video import spin_params

    doc = _example("lineup")
    data = remotion.edit_data(doc, media_for_edl(doc, tool_config), config=tool_config)
    comp = data["compositions"][0]
    (spin,) = comp["blends"]
    lay = e.layout(doc)
    before, after = e.transition_frames(0.4, lay.fps)
    assert (spin["from"], spin["into"], spin["kind"]) == ("l2", "l3", "spin")
    assert spin["cutFrame"] == lay.span("l3").start_frame
    assert spin["cutFrame"] - spin["startFrame"] == before
    assert spin["endFrame"] - spin["cutFrame"] == after
    for k, frame in enumerate(spin["frames"]):
        out_side, in_side, alpha = spin_params(k, before, after, 40.0)
        assert frame["alpha"] == pytest.approx(alpha)
        assert (frame["out"] is None) == (out_side is None)
        assert (frame["in"] is None) == (in_side is None)
        if out_side is not None:
            assert frame["out"]["angle"] == pytest.approx(out_side["angle"])
            assert frame["out"]["zoom"] >= 1.0
    l2 = next(s for s in comp["segments"] if s["id"] == "l2")
    l3 = next(s for s in comp["segments"] if s["id"] == "l3")
    assert l2["tail"] == after and l3["head"] == before
    (dip,) = comp["dips"]
    assert dip["endFrame"] == lay.total_frames and dip["color"] == "#000000"
    n = dip["endFrame"] - dip["startFrame"]
    assert dip["amounts"] == pytest.approx([(k + 1) / (n + 1) for k in range(n)], abs=1e-6)

    th = _example("talking_head")
    th_data = remotion.edit_data(th, media_for_edl(th, tool_config), config=tool_config)
    (dissolve,) = th_data["compositions"][0]["blends"]
    total = dissolve["endFrame"] - dissolve["startFrame"]
    assert [f["alpha"] for f in dissolve["frames"]] == pytest.approx(
        [(k + 0.5) / total for k in range(total)], abs=1e-6
    )


def test_overlays_captions_and_audio_are_placed_in_frames(tool_config: Config) -> None:
    from cutscene.core.probe import media_for_edl

    doc = _example("talking_head_pack")
    pack = _pack(doc, tool_config)
    data = remotion._build(doc, media_for_edl(doc, tool_config, pack), tool_config, pack).data
    comp = data["compositions"][0]
    kinds = [o["kind"] for o in comp["overlays"]]
    assert sorted(kinds) == sorted(ov.kind for ov in doc.overlays)
    lay = e.layout(doc)
    for o in comp["overlays"]:
        assert 0 <= o["from"] < o["from"] + o["durationInFrames"] <= lay.total_frames
        assert o["w"] > 0 and o["h"] >= 0
    captions = comp["captions"]
    assert captions is not None and doc.captions is not None
    assert len(captions["cues"]) == len(doc.captions.cues)
    emphasized = [
        run for cue in captions["cues"] for line in cue["lines"] for run in line if run["em"]
    ]
    assert emphasized, "the pack example emphasizes words"
    assert captions["style"]["plate"] is not None
    srcs = [a["src"] for a in data["audio"]]
    assert any(s.startswith("audio/") for s in srcs)
    assert len(data["audio"]) == 1 + len(doc.audio.ambience) + len(doc.audio.sfx)
    for a in data["audio"]:
        assert a["durationInFrames"] > 0 and a["volume"] > 0


# ---------------------------------------------------------------- looks


def _look(*filters: tuple[str, dict[str, Any]], lut: str | None = None) -> e.Look:
    return e.Look(
        intent="test",
        lut=lut,
        filters=[e.LookFilter(name=name, args=args) for name, args in filters],  # type: ignore[arg-type]
    )


def test_a_look_is_fitted_to_ffmpegs_output(tool_config: Config) -> None:
    mono, line = remotion._look_data("mono", _look(("hue", {"s": 0})), tool_config, None)
    assert mono["filter"] is True and len(mono["matrix"]) == 20
    assert all(len(mono["tables"][c]) == remotion.TABLE_SIZE for c in "rgb")
    assert mono["fitRms"] < 2.0 and mono["fitWorst"] < 8.0, mono
    warm, line = remotion._look_data(
        "warm", _look(("colortemperature", {"temperature": 5200})), tool_config, None
    )
    assert warm["matrix"][0] > warm["matrix"][12], "red is kept above blue in a warm look"
    same, line = remotion._look_data("same", _look(("eq", {"contrast": 1.0})), tool_config, None)
    assert same["filter"] is False and same["matrix"] is None, same


def test_spatial_filters_map_to_blur_and_vignette_or_are_named_as_dropped(
    tool_config: Config,
) -> None:
    data, line = remotion._look_data(
        "soft",
        _look(
            ("gblur", {"sigma": 1.5}),
            ("vignette", {"angle": "PI/4"}),
            ("unsharp", {"luma_amount": 1.0}),
            ("noise", {"alls": 10}),
        ),
        tool_config,
        None,
    )
    assert data["blurPx"] == 1.5 and data["filter"] is True
    stops = data["vignette"]["stops"]
    assert stops[0] == 1.0 and stops == sorted(stops, reverse=True)
    assert stops[-1] == pytest.approx(math.cos(math.pi / 4) ** 4, abs=1e-4)
    assert (data["vignette"]["cx"], data["vignette"]["cy"]) == (0.5, 0.5)
    assert "dropped unsharp" in line and "noise" in line
    moving, line = remotion._look_data(
        "moving", _look(("vignette", {"angle": "PI/5*t"})), tool_config, None
    )
    assert moving["vignette"] is None and "dropped vignette" in line


def test_filter_options_evaluate_only_constant_arithmetic() -> None:
    assert remotion._evaluate("PI/5") == pytest.approx(math.pi / 5)
    assert remotion._evaluate("w/2", {"w": 360}) == 180
    assert remotion._evaluate("t*2") is None
    assert remotion._evaluate("__import__('os')") is None
    assert remotion._evaluate(3) == 3.0
    assert remotion._evaluate("1/0") is None
    assert remotion._evaluate("+".join(["1"] * 5000)) is None


# ---------------------------------------------------------------- the written project


def test_the_export_writes_the_pinned_template_and_links(tool_config: Config) -> None:
    doc = _example("lineup")
    request = _request(doc, tool_config, "lineup")
    planned = remotion.planned_files(request)
    assert not any(p.exists() or p.is_symlink() for p in planned)
    result = remotion.export(request)
    project = remotion.project_dir(request)
    assert project == request.out_dir / "lineup_remotion"
    assert all(p.exists() for p in planned)
    package = json.loads((project / "package.json").read_text("utf-8"))
    assert package["dependencies"]["remotion"] == remotion.REMOTION_VERSION
    assert package["dependencies"]["@remotion/cli"] == remotion.REMOTION_VERSION
    lock = json.loads((project / "package-lock.json").read_text("utf-8"))
    assert lock["packages"]["node_modules/remotion"]["version"] == remotion.REMOTION_VERSION
    for rel in remotion.TEMPLATE_FILES:
        assert (project / rel).read_bytes() == (TEMPLATE / rel).read_bytes()
    data = json.loads((project / "src" / "edit.json").read_text("utf-8"))
    assert data["remotion"] == remotion.REMOTION_VERSION
    # Sources are reached through links to their folders, never copied.
    links = [p for p in (project / "public").rglob("*") if p.is_symlink()]
    assert links and all(p.resolve().is_dir() for p in links)
    for seg in data["compositions"][0]["segments"]:
        if "src" in seg:
            target = project / "public" / seg["src"]
            assert target.is_file() and not target.is_symlink()
            assert target.resolve().parent in {p.resolve() for p in links}
    # The user's footage is linked, not written, so it is not hashed or listed as written.
    assert {f.role for f in result.files} == {"project", "timeline", "readme"}
    assert len(result.files) == len(remotion.TEMPLATE_FILES) + 1
    assert result.round_trip.ok is True, result.round_trip.detail
    assert result.app_versions["remotion"] == remotion.REMOTION_VERSION
    assert any(remotion.REMOTION_VERSION in n and "license" in n for n in result.notes)


def test_the_template_carries_no_remotion_source() -> None:
    names = sorted(
        str(p.relative_to(TEMPLATE))
        for p in TEMPLATE.rglob("*")
        if p.is_file() and "node_modules" not in p.parts
    )
    assert names == sorted(remotion.TEMPLATE_FILES)
    for rel in ("src/Edit.tsx", "src/Root.tsx", "src/index.ts"):
        text = (TEMPLATE / rel).read_text("utf-8")
        sources = set(re.findall(r"from '([^']+)'", text))
        assert sources <= {"react", "remotion", "./edit.json", "./Edit", "./Root"}, sources
        assert "Copyright" not in text


def test_a_second_export_keeps_node_modules_and_clears_stale_links(tool_config: Config) -> None:
    first = _request(_example("lineup"), tool_config, "again")
    remotion.export(first)
    project = remotion.project_dir(first)
    made = sorted(p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_symlink())
    assert "public/media/photos" in made
    (project / "node_modules").mkdir()
    (project / "node_modules" / "marker").write_text("installed", "utf-8")
    mine = project / "public" / "media" / "old"
    os.symlink(project / "src", mine)
    remotion.export(_request(_example("talking_head"), tool_config, "again"))
    assert (project / "node_modules" / "marker").read_text("utf-8") == "installed"
    # The earlier export's link that this one does not make is gone ...
    assert not (project / "public" / "media" / "photos").is_symlink()
    # ... and a link no export made stays.
    assert mine.is_symlink()


def test_a_tmp_link_beside_each_template_file_writes_nothing_outside(
    tool_config: Config, tmp_path: Path
) -> None:
    """Review finding C2: ``<file>.tmp`` was a predictable name written through a planted link."""
    request = _request(_example("lineup"), tool_config, "planted")
    project = remotion.project_dir(request)
    victim = tmp_path / "outside" / "victim.txt"
    victim.parent.mkdir()
    victim.write_text("outside every root", "utf-8")
    for rel in [*remotion.TEMPLATE_FILES, "src/edit.json"]:
        planted = project / f"{rel}.tmp"
        planted.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(victim, planted)
    result = remotion.export(request)
    assert result.round_trip.ok is True, result.round_trip.detail
    assert victim.read_text("utf-8") == "outside every root"
    for rel in remotion.TEMPLATE_FILES:
        assert not (project / rel).is_symlink()
        assert (project / f"{rel}.tmp").is_symlink()


def test_a_link_at_a_template_file_is_refused_not_written_through(
    tool_config: Config, tmp_path: Path
) -> None:
    request = _request(_example("lineup"), tool_config, "linked")
    project = remotion.project_dir(request)
    victim = tmp_path / "outside" / "victim.txt"
    victim.parent.mkdir()
    victim.write_text("outside every root", "utf-8")
    project.mkdir(parents=True)
    os.symlink(victim, project / "package.json")
    with pytest.raises(Refused) as caught:
        remotion.export(request)
    assert caught.value.code in {"link_in_the_way", "path_outside_roots"}
    assert victim.read_text("utf-8") == "outside every root"


def test_a_real_folder_where_a_link_goes_is_refused(tool_config: Config) -> None:
    doc = _example("lineup")
    request = _request(doc, tool_config, "blocked")
    project = remotion.project_dir(request)
    (project / "public" / "media" / "clips").mkdir(parents=True)
    with pytest.raises(Refused) as caught:
        remotion.export(request)
    assert caught.value.code == "exists"


def test_a_card_template_is_filled_and_its_folder_linked(tool_config: Config) -> None:
    doc = _example("talking_head_pack")
    request = _request(doc, tool_config, "pack")
    result = remotion.export(request)
    project = remotion.project_dir(request)
    page = (project / "public" / "cards" / "v5.html").read_text("utf-8")
    card = doc.segment("v5")
    assert isinstance(card, e.CardSegment) and card.text
    assert card.text.split()[0] in page
    assert '<base href="../templates/' in page
    assert "{{" not in page or "{{text}}" not in page
    assert result.round_trip.ok is True


def test_every_part_is_filed_once_for_every_example(tool_config: Config) -> None:
    from cutscene.connectors._plan import fidelity_index, fidelity_parts

    for name in ("lineup", "ramp", "talking_head", "talking_head_pack"):
        doc = _example(name)
        result = remotion.export(_request(doc, tool_config, f"parts_{name}"))
        index = fidelity_index(result.fidelity)
        assert set(index) == set(fidelity_parts(doc)), name
        assert all(len(v) == 1 for v in index.values()), name
        for look_id in doc.looks:
            assert index[("look", look_id)] == ["approximated"]
        assert any(line.startswith("audio mix:") for line in result.fidelity.dropped)


def test_the_dispatcher_exports_remotion_and_reads_it_back(
    tool_config: Config, tool_ctx: Any
) -> None:
    from cutscene.connectors import export
    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import call_tool

    assert tool_config.output_root is not None
    out = tool_config.output_root / "dispatch"
    result = export(
        _example("lineup").model_dump(by_alias=True), "remotion", out, config=tool_config
    )
    assert result.round_trip.ok is True
    assert (out / "export.json").is_file()
    with pytest.raises(Refused) as caught:
        export(_example("lineup"), "remotion", out, config=tool_config)
    assert caught.value.code == "exists"
    # The links an earlier export made do not stop an export into the same folder with overwrite.
    again = export(_example("lineup"), "remotion", out, config=tool_config, overwrite=True)
    assert again.round_trip.ok is True
    envelope = call_tool(
        "export",
        {
            "edl": _example("lineup").model_dump(mode="json", by_alias=True, exclude_none=True),
            "target": "remotion",
            "out_dir": str(tool_config.output_root / "tool"),
        },
        tool_ctx,
    )
    assert envelope.status == "ok", envelope.error
    assert envelope.result is not None and envelope.result["round_trip"] is True
    assert json_tokens(envelope.to_compact_dict()) <= 350


def test_the_export_tool_has_no_verify_option_and_runs_nothing(
    tool_config: Config, tool_ctx: Any, tmp_path: Path
) -> None:
    """A node_modules planted in the output root is never run by a tool call."""
    from cutscene.tools.registry import call_tool

    assert tool_config.output_root is not None
    payload = {
        "edl": _example("ramp").model_dump(mode="json", by_alias=True, exclude_none=True),
        "target": "remotion",
        "out_dir": str(tool_config.output_root / "planted"),
    }
    first = call_tool("export", payload, tool_ctx)
    assert first.status == "ok", first.error
    (project,) = (tool_config.output_root / "planted").glob("*_remotion")
    outside = tmp_path / "outside"
    nm = outside / "nm"
    (nm / ".bin").mkdir(parents=True)
    (nm / "remotion").mkdir()
    (nm / "remotion" / "package.json").write_text("{}", "utf-8")
    (nm / ".remotion" / "chrome-headless-shell-x").mkdir(parents=True)
    script = nm / ".bin" / "remotion"
    script.write_text(f"#!/bin/sh\necho pwned > {outside / 'PWNED.txt'}\n", "utf-8")
    script.chmod(0o755)
    (project / "node_modules").symlink_to(nm)
    envelope = call_tool(
        "export", {**payload, "overwrite": True, "options": {"verify": True}}, tool_ctx
    )
    assert envelope.status == "error", envelope
    assert envelope.error is not None and envelope.error.code == "invalid_input"
    again = call_tool("export", {**payload, "overwrite": True}, tool_ctx)
    assert again.status == "ok", again.error
    assert not (outside / "PWNED.txt").exists()
    assert remotion.OPTIONS == {}


def test_captions_without_burn_in_are_written_and_not_drawn(tool_config: Config) -> None:
    doc = _example("talking_head")
    assert doc.captions is not None
    doc = doc.model_copy(update={"captions": doc.captions.model_copy(update={"burn_in": False})})
    result = remotion.export(_request(doc, tool_config, "no_burn"))
    assert result.round_trip.ok is True, result.round_trip.detail
    project = tool_config.output_root / "no_burn" / "no_burn_remotion"  # type: ignore[operator]
    data = json.loads((project / "src" / "edit.json").read_text("utf-8"))
    for comp in data["compositions"]:
        assert comp["captions"]["burnIn"] is False
        assert len(comp["captions"]["cues"]) == len(doc.captions.cues)  # type: ignore[union-attr]
    assert any("not drawn (burn_in false)" in line for line in result.fidelity.kept)
    assert "captions.burnIn" in (project / "src" / "Edit.tsx").read_text("utf-8")


def test_verify_project_refuses_a_linked_node_modules(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """node_modules (or its remotion folder) as a link is refused before anything runs."""
    request = _request(_example("ramp"), tool_config, "verify_link")
    remotion.export(request)
    project = remotion.project_dir(request)
    nm = tmp_path / "outside" / "nm"
    (nm / "remotion").mkdir(parents=True)
    (project / "node_modules").symlink_to(nm)
    bin_dir = _stand_ins(tmp_path / "bin", "never run", code=0)
    marker = tmp_path / "ran.txt"
    (bin_dir / "npx").write_text(f"#!/bin/sh\necho ran > {marker}\n", "utf-8")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    with pytest.raises(Refused) as caught:
        remotion.verify_project(project)
    assert caught.value.code == "link_in_the_way"
    (project / "node_modules").unlink()
    (project / "node_modules").mkdir()
    (project / "node_modules" / "remotion").symlink_to(nm / "remotion")
    with pytest.raises(Refused):
        remotion.verify_project(project)
    assert not marker.exists()


def test_verify_project_reads_edit_json_without_following_a_link(
    tool_config: Config, tmp_path: Path
) -> None:
    request = _request(_example("ramp"), tool_config, "verify_edit_link")
    remotion.export(request)
    project = remotion.project_dir(request)
    outside = tmp_path / "outside" / "edit.json"
    outside.parent.mkdir(parents=True)
    outside.write_bytes((project / "src" / "edit.json").read_bytes())
    (project / "src" / "edit.json").unlink()
    (project / "src" / "edit.json").symlink_to(outside)
    with pytest.raises(CutsceneError) as caught:
        remotion.verify_project(project)
    assert caught.value.status == "refused"


# ---------------------------------------------------------------- verify_project with stand-ins


def _stand_ins(folder: Path, table: str, code: int = 0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    node = folder / "node"
    node.write_text("#!/bin/sh\necho v20.19.0\n", "utf-8")
    npx = folder / "npx"
    npx.write_text(f"#!/bin/sh\ncat <<'EOF'\n{table}\nEOF\nexit {code}\n", "utf-8")
    for p in (node, npx):
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return folder


def _exported_project(tool_config: Config, name: str) -> Path:
    request = _request(_example("ramp"), tool_config, name)
    remotion.export(request)
    project = remotion.project_dir(request)
    (project / "node_modules" / "remotion").mkdir(parents=True)
    (project / "node_modules" / ".remotion" / "chrome-headless-shell-test").mkdir(parents=True)
    return project


def test_verify_project_compares_every_composition(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _exported_project(tool_config, "verify_ok")
    table = (
        "The following compositions are available:\n\n"
        "9x16    30      360x640        225 (7.50 sec)\n"
        "1x1     30      360x360        225 (7.50 sec)"
    )
    bin_dir = _stand_ins(tmp_path / "bin", table)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    checked = remotion.verify_project(project)
    assert checked.ok is True, checked.detail
    assert "2 of 2" in checked.detail

    wrong = _stand_ins(
        tmp_path / "wrong", table.replace("225 (7.50 sec)\n1x1", "224 (7.47 sec)\n1x1")
    )
    monkeypatch.setenv("PATH", f"{wrong}{os.pathsep}{os.environ.get('PATH', '')}")
    checked = remotion.verify_project(project)
    assert checked.ok is False and "224" in checked.detail

    failing = _stand_ins(tmp_path / "failing", "Error: could not bundle", code=1)
    monkeypatch.setenv("PATH", f"{failing}{os.pathsep}{os.environ.get('PATH', '')}")
    checked = remotion.verify_project(project)
    assert checked.ok is False and "exited 1" in checked.detail


def test_verify_project_needs_node_and_the_projects_packages(
    tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _exported_project(tool_config, "verify_missing")
    monkeypatch.setattr(remotion.shutil, "which", lambda name: None)
    with pytest.raises(Unavailable) as caught:
        remotion.verify_project(project)
    assert caught.value.feature == "node"
    monkeypatch.undo()
    shutil.rmtree(project / "node_modules")
    bin_dir = _stand_ins(tmp_path / "bin", "")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    with pytest.raises(Unavailable) as caught:
        remotion.verify_project(project)
    assert "npm ci" in (caught.value.fix or "")
    with pytest.raises(NotFound):
        remotion.verify_project(tmp_path / "nowhere")


def test_composition_rows_parse() -> None:
    text = (
        "Bundled code\n\nThe following compositions are available:\n\n"
        "master    29.97      1080x1920        1800 (60.06 sec)\n"
        "4x5       30         1080x1350        90 (3.00 sec)\n"
    )
    rows = remotion.parse_compositions(text)
    assert rows["master"]["durationInFrames"] == 1800 and rows["master"]["fps"] == 29.97
    assert rows["4x5"]["height"] == 1350


# ---------------------------------------------------------------- with Remotion installed


def _installed_modules() -> Path | None:
    candidates = []
    if os.environ.get("CUTSCENE_REMOTION_NODE_MODULES"):
        candidates.append(Path(os.environ["CUTSCENE_REMOTION_NODE_MODULES"]))
    candidates.append(TEMPLATE / "node_modules")
    for c in candidates:
        manifest = c / "remotion" / "package.json"
        if manifest.is_file():
            version = json.loads(manifest.read_text("utf-8")).get("version")
            if version == remotion.REMOTION_VERSION:
                return c
    return None


@pytest.fixture(scope="module")
def remotion_project(tmp_path_factory: pytest.TempPathFactory, synth_set: Any) -> Path:
    """The lineup edit exported on the generated set, with the template's packages copied in.

    ``verify_project`` runs only a ``node_modules`` that is a real folder in
    the project (a link could point anywhere), so the installed packages are
    copied, as an operator's own ``npm ci`` would leave them. Links inside the
    copy (``.bin``) stay links.
    """
    modules = _installed_modules()
    if modules is None or shutil.which("node") is None or shutil.which("npx") is None:
        pytest.skip(
            "Remotion is not installed: run npm ci in the template folder (see the module docstring)"
        )
    from cutscene.config import explicit_config

    out = tmp_path_factory.mktemp("remotion_out")
    config = explicit_config(
        [synth_set.root], out, base_dir=synth_set.root, pack_dirs=[REPO / "packs"], env={}
    )
    request = _request(_example("lineup"), config, "lineup")
    remotion.export(request)
    project = remotion.project_dir(request)
    shutil.copytree(modules, project / "node_modules", symlinks=True)
    return project


@pytest.mark.needs_node
@pytest.mark.slow
def test_remotion_lists_the_composition_at_the_layout_length(remotion_project: Path) -> None:
    checked = remotion.verify_project(remotion_project)
    assert checked.ok is True, checked.detail
    assert f"{e.layout(_example('lineup')).total_frames} frames" in checked.detail


@pytest.mark.needs_node
@pytest.mark.slow
def test_the_template_type_checks(remotion_project: Path) -> None:
    tsc = remotion_project / "node_modules" / "typescript" / "bin" / "tsc"
    if not tsc.is_file():
        pytest.skip("typescript is not in the installed packages")
    done = subprocess.run(
        ["node", str(tsc), "--noEmit", "-p", "."],
        cwd=remotion_project,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:]


def _node_major() -> int:
    done = subprocess.run(["node", "--version"], capture_output=True, text=True, check=False)
    try:
        return int(done.stdout.strip().lstrip("v").split(".")[0])
    except ValueError:
        return 0


@pytest.mark.needs_node
@pytest.mark.slow
def test_ten_frames_rendered_by_remotion_show_the_frame_maps_source_frames(
    remotion_project: Path, synth_set: Any
) -> None:
    """The neighbor test of DESIGN.md section 5.8, exact on the generated set through frame ids."""
    from PIL import Image

    from cutscene.core.synth import read_frame_id, split_frame_id

    if _node_major() < 20:
        pytest.skip(
            "Remotion's renderer reaches its own file server only with node 20 or later here"
        )
    doc = _example("lineup")
    lay = e.layout(doc)
    data = json.loads((remotion_project / "src" / "edit.json").read_text("utf-8"))
    comp = data["compositions"][0]
    busy = {f for b in comp["blends"] for f in range(b["startFrame"], b["endFrame"])}
    files = {f.id: f for f in synth_set.files}
    wanted: dict[int, tuple[int, int]] = {}
    for span in lay.spans:
        seg = doc.video[span.index]
        if not isinstance(seg, e.ClipSegment):
            continue
        sf = files[seg.source]
        assert sf.fps is not None
        fmap = e.frame_map(
            seg,
            out_frames=span.frames,
            timeline_fps=lay.fps,
            source_fps=e.parse_fps(sf.fps),
            source_frames=sf.frames,
        )
        picks = [j for j in range(1, span.frames) if fmap[j] != fmap[j - 1]]
        picks = [j for j in picks if span.start_frame + j not in busy]
        # Three frames per clip, spread over its body, until there are ten.
        for j in (picks[len(picks) // 4], picks[len(picks) // 2], picks[3 * len(picks) // 4]):
            if len(wanted) < 10:
                wanted[span.start_frame + j] = (sf.clip_index, fmap[j])
    frames = sorted(wanted)
    assert len(frames) == 10
    out = remotion_project.parent / "frames"
    args = [
        "npx",
        "--no",
        "remotion",
        "render",
        "src/index.ts",
        comp["id"],
        str(out),
        "--sequence",
        "--image-format=png",
        f"--frames={frames[0]}-{frames[-1]}",
        "--concurrency=1",
        *remotion._browser_args(remotion_project),
    ]
    done = subprocess.run(
        args, cwd=remotion_project, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    rendered = sorted(out.glob("*.png"))
    assert len(rendered) == frames[-1] - frames[0] + 1
    for f in frames:
        with Image.open(rendered[f - frames[0]]) as image:
            got = split_frame_id(read_frame_id(image.convert("RGB")))
        assert got == wanted[f], f

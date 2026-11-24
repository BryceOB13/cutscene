"""OpenTimelineIO export and import: layout, ramps, fidelity, LUT files and the readback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from c1_support import example

from cutscene.config import Config
from cutscene.connectors import export
from cutscene.connectors._plan import bake_cube, fidelity_index
from cutscene.core.edl import Look, layout, load_edl
from cutscene.errors import InvalidInput, PathRefused

otio = pytest.importorskip("opentimelineio")


def _written(config: Config, name: str, folder: str) -> tuple[Any, Any]:
    assert config.output_root is not None
    result = export(example(name), "otio", config.output_root / folder, config=config)
    path = next((config.output_root / folder).glob("*.otio"))
    return result, otio.adapters.read_from_file(str(path))


def test_ramp_reads_back_within_one_frame_with_the_ramp_approximated_and_crops_dropped(
    tool_config: Config,
) -> None:
    result, timeline = _written(tool_config, "ramp", "ramp")
    doc = load_edl(example("ramp"))
    total = layout(doc).total_frames
    v1 = timeline.tracks[0]
    frames = v1.duration().rescaled_to(30).value
    assert abs(frames - total) <= 1
    assert result.round_trip.ok is True, result.round_trip.detail
    index = fidelity_index(result.fidelity)
    assert index[("speed", "r1")] == ["approximated"] and index[("speed", "r2")] == ["approximated"]
    assert index[("speed", "r3")] == ["kept"]
    for seg in ("r1", "r2", "r3", "r4"):
        assert index[("crop", seg)] == ["dropped"]
    assert any(
        "constant-speed pieces cut at its keyframes" in line
        for line in result.fidelity.approximated
    )
    clips = [c for c in v1 if isinstance(c, otio.schema.Clip)]
    pieces = [c for c in clips if c.metadata["cutscene"]["segment"] == "r1"]
    assert len(pieces) == 8
    speeds = [c.effects[0].time_scalar if c.effects else 1.0 for c in pieces]
    # The duration fit scales the whole curve by one factor, so the ends keep their 4 to 1 ratio.
    assert speeds[0] / speeds[-1] == pytest.approx(4.0)
    assert sum(c.source_range.duration.value for c in pieces) == layout(doc).span("r1").frames


def test_talking_head_layout_tracks_markers_and_sidecars(tool_config: Config) -> None:
    result, timeline = _written(tool_config, "talking_head", "th")
    names = [t.name for t in timeline.tracks]
    assert names == ["V1", "V2", "A1 voice", "A2 ambience", "A3 music", "A4 sfx"]
    v1 = timeline.tracks[0]
    kinds = [type(item).__name__ for item in v1]
    assert kinds == ["Clip", "Clip", "Clip", "Clip", "Transition", "Clip"]
    dissolve = v1[4]
    assert dissolve.transition_type == otio.schema.TransitionTypes.SMPTE_Dissolve
    assert dissolve.in_offset.value + dissolve.out_offset.value == 9
    first = v1[0]
    assert first.source_range.start_time.value == 8 and first.source_range.start_time.rate == 30
    assert first.media_reference.target_url.endswith("clips/talk.mp4")
    assert Path(first.media_reference.target_url).is_absolute()
    md = first.metadata["cutscene"]
    assert md["crops"]["4x5"] != md["crops"]["9x16"]
    assert any(m.name == "cutscene framing" for m in first.markers)
    reasons = [m for m in timeline.tracks.markers if m.name == "v1"]
    assert reasons and "first word" in reasons[0].comment
    card = v1[5]
    assert card.media_reference.generator_kind == "SolidColor"
    assert card.media_reference.parameters["color"] == "#101418"
    assert [c.name for c in timeline.tracks[2] if isinstance(c, otio.schema.Clip)] == [
        "v1",
        "v2",
        "v3",
        "v4",
    ]
    roles = sorted(f.role for f in result.files)
    assert roles == ["captions", "lut", "timeline"]
    index = fidelity_index(result.fidelity)
    assert index[("look", "talk_warm")] == ["dropped"]
    assert index[("overlay", "name")] == ["dropped"] and index[("overlay", "broll")] == [
        "approximated"
    ]
    assert index[("transition", "v5")] == ["kept"]
    assert result.app_versions["opentimelineio"] == otio.__version__


def test_file_urls_on_request_and_bad_options_refused(tool_config: Config) -> None:
    assert tool_config.output_root is not None
    out = tool_config.output_root / "urls"
    export(example("lineup"), "otio", out, config=tool_config, options={"url_style": "file_url"})
    timeline = otio.adapters.read_from_file(str(next(out.glob("*.otio"))))
    url = timeline.tracks[0][0].media_reference.target_url
    assert url.startswith("file:///")
    with pytest.raises(InvalidInput, match="url_style"):
        export(
            example("lineup"),
            "otio",
            tool_config.output_root / "u2",
            config=tool_config,
            options={"url_style": "smb"},
        )


def test_a_baked_lut_matches_the_look_within_two_levels(tool_config: Config) -> None:
    import numpy as np

    identity = Look.model_validate(
        {"intent": "No change.", "filters": [{"name": "eq", "args": {"contrast": 1.0}}]}
    )
    text = bake_cube(identity, config=tool_config, pack=None, size=9)
    rows = [line for line in text.splitlines() if line[:1].isdigit()]
    assert "LUT_3D_SIZE 9" in text and len(rows) == 9**3
    values = np.array([[float(v) for v in row.split()] for row in rows])
    idx = np.arange(9**3)
    grid = np.stack([idx % 9, (idx // 9) % 9, idx // 81], axis=1) / 8.0
    assert np.abs(values - grid).max() <= 3 / 255
    mono = Look.model_validate(
        {"intent": "Black and white.", "filters": [{"name": "hue", "args": {"s": 0}}]}
    )
    gray = np.array(
        [
            [float(v) for v in line.split()]
            for line in bake_cube(mono, config=tool_config, pack=None, size=5).splitlines()
            if line[:1].isdigit()
        ]
    )
    assert (
        np.abs(gray[:, 0] - gray[:, 1]).max() <= 2 / 255
        and np.abs(gray[:, 1] - gray[:, 2]).max() <= 2 / 255
    )


def test_read_otio_puts_ramps_back_together_and_restores_crops(tool_config: Config) -> None:
    from cutscene.connectors.otio import read_otio
    from cutscene.core.validate import validate

    assert tool_config.output_root is not None
    for name in ("ramp", "lineup", "talking_head"):
        export(example(name), "otio", tool_config.output_root / f"r_{name}", config=tool_config)
        path = next((tool_config.output_root / f"r_{name}").glob("*.otio"))
        doc = read_otio(path, config=tool_config)
        original = load_edl(example(name))
        assert [s.id for s in doc.video] == [s.id for s in original.video]
        assert layout(doc).total_frames == layout(original).total_frames
        for got, want in zip(doc.video, original.video, strict=True):
            assert got.kind == want.kind
            if got.kind != "card":
                assert getattr(got, "crop", None) == getattr(want, "crop", None)
            if got.kind == "clip":
                assert got.speed == want.speed and got.in_ == want.in_ and got.out == want.out
        assert doc.renditions == original.renditions
        assert validate(doc, config=tool_config).ok, name
    th = read_otio(
        next((tool_config.output_root / "r_talking_head").glob("*.otio")), config=tool_config
    )
    assert th.captions is not None and len(th.captions.cues) == 4
    assert [(t.kind, t.into) for t in th.transitions] == [("dissolve", "v5")]
    assert th.audio.music is not None and th.audio.music.in_ == pytest.approx(0.1)


def test_read_otio_refuses_media_outside_the_roots(tool_config: Config, tmp_path: Path) -> None:
    from cutscene.connectors.otio import read_otio

    assert tool_config.output_root is not None
    export(example("lineup"), "otio", tool_config.output_root / "outside", config=tool_config)
    path = next((tool_config.output_root / "outside").glob("*.otio"))
    data = json.loads(path.read_text("utf-8"))
    elsewhere = tmp_path / "elsewhere" / "clip.mp4"

    def swap(node: Any) -> None:
        if isinstance(node, dict):
            if "target_url" in node and str(node["target_url"]).endswith("wide.mp4"):
                node["target_url"] = str(elsewhere)
            for value in node.values():
                swap(value)
        elif isinstance(node, list):
            for value in node:
                swap(value)

    swap(data)
    moved = tool_config.output_root / "outside" / "moved.otio"
    moved.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PathRefused):
        read_otio(moved, config=tool_config)


def test_to_otio_returns_a_timeline(tool_config: Config) -> None:
    from cutscene.connectors.otio import to_otio
    from cutscene.core.probe import media_for_edl

    doc = load_edl(example("lineup"))
    timeline = to_otio(doc, media_for_edl(doc, tool_config, None), config=tool_config, pack=None)
    assert isinstance(timeline, otio.schema.Timeline)
    assert timeline.tracks[0].duration().value == layout(doc).total_frames

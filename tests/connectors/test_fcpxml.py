"""Final Cut Pro 7 XML: export with crop and scale, the import of a hand-written file, and refusals."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from c1_support import example

from cutscene.config import Config
from cutscene.connectors import export
from cutscene.connectors._plan import fidelity_index
from cutscene.connectors.fcpxml import fcp_rate, read_fcpxml, to_fcp7_xml
from cutscene.core.edl import ClipSegment, StillSegment, effective_crop, layout, load_edl
from cutscene.errors import InvalidInput, PathRefused

FIXTURE = Path(__file__).parent / "fixtures" / "handmade_fcp7.xml"


def _export(config: Config, name: str, folder: str, **options: Any) -> tuple[Any, Path]:
    assert config.output_root is not None
    result = export(
        example(name), "fcpxml", config.output_root / folder, config=config, options=options or None
    )
    return result, next((config.output_root / folder).glob("*.xml"))


def test_talking_head_reads_back_with_the_4x5_crop_override_within_one_pixel(
    tool_config: Config,
) -> None:
    result, path = _export(tool_config, "talking_head", "th")
    assert result.round_trip.ok is True, result.round_trip.detail
    doc = read_fcpxml(path, config=tool_config)
    assert [r.id for r in doc.renditions] == ["9x16", "4x5"]
    four_by_five = doc.rendition("4x5")
    assert (four_by_five.width, four_by_five.height) == (360, 450)
    override = four_by_five.crops["v3"]
    assert all(abs(a - b) <= 1 for a, b in zip(override, (2, 50, 176, 220), strict=True)), override
    v2 = doc.segment("v2")
    assert isinstance(v2, ClipSegment)
    original = load_edl(example("talking_head"))
    want = effective_crop(
        original, original.segment("v2"), original.rendition("9x16"), 0.0, 180, 320
    )  # type: ignore[arg-type]
    got = effective_crop(doc, v2, doc.rendition("9x16"), 0.0, 180, 320)
    assert all(abs(a - b) <= 1 for a, b in zip(got, want, strict=True)), (got, want)
    assert [(t.kind, t.into) for t in doc.transitions] == [("dissolve", "v5")]
    index = fidelity_index(result.fidelity)
    assert index[("crop", "v3")] == ["kept"] and index[("zoom", "v2")] == ["kept"]
    assert index[("rendition", "4x5")] == ["kept"] and index[("look", "talk_warm")] == ["dropped"]


def test_the_written_xml_holds_rates_filters_and_transitions(tool_config: Config) -> None:
    _, path = _export(tool_config, "talking_head", "xml")
    text = path.read_text("utf-8")
    assert text.startswith(
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="5">'
    )
    root = ET.fromstring(text.encode("utf-8"))
    sequences = root.findall("project/children/sequence")
    assert [s.findtext("name") for s in sequences] == [
        "talking_head_on_the_generated_test_set 9x16",
        "talking_head_on_the_generated_test_set 4x5",
    ]
    track = sequences[0].find("media/video/track")
    assert track is not None
    items = [c for c in track if c.tag in ("clipitem", "transitionitem", "generatoritem")]
    assert [c.tag for c in items] == ["clipitem"] * 4 + ["transitionitem", "generatoritem"]
    first = items[0]
    assert (
        first.findtext("start"),
        first.findtext("end"),
        first.findtext("in"),
        first.findtext("out"),
    ) == ("0", "31", "8", "39")
    scale = first.find("filter/effect[effectid='basic']/parameter[parameterid='scale']/value")
    assert scale is not None and float(scale.text or 0) == pytest.approx(200.0)
    left = first.find("filter/effect[effectid='crop']/parameter[parameterid='left']/value")
    assert left is not None and float(left.text or 1) == 0.0
    assert items[3].findtext("end") == "-1" and items[5].findtext("start") == "-1"
    assert items[4].findtext("alignment") == "center"
    wide = root.find(".//file[name='wide.mp4']")
    assert (
        wide is not None
        and wide.findtext("rate/timebase") == "30"
        and wide.findtext("rate/ntsc") == "TRUE"
    )
    assert (wide.findtext("pathurl") or "").startswith("file://localhost/")
    audio = sequences[0].findall("media/audio/track")
    assert [t.get("cutscene.bus") for t in audio] == ["voice", "ambience", "music", "sfx"]


def test_ramps_are_pieces_with_time_remap_and_stills_pan_with_keyframes(
    tool_config: Config,
) -> None:
    result, path = _export(tool_config, "ramp", "ramp")
    assert result.round_trip.ok is True, result.round_trip.detail
    doc = read_fcpxml(path, config=tool_config)
    assert len(doc.video) == 18
    assert layout(doc).total_frames == layout(load_edl(example("ramp"))).total_frames
    root = ET.parse(path).getroot()
    speeds = root.findall(
        ".//sequence[1]/media/video/track[1]/clipitem/filter/effect[effectid='timeremap']/parameter[parameterid='speed']/value"
    )
    assert len(speeds) >= 16 and float(speeds[-1].text or 0) == pytest.approx(25.0)
    pan = doc.segment("r4")
    assert isinstance(pan, StillSegment)
    assert isinstance(pan.crop, list) and len(pan.crop) >= 2
    index = fidelity_index(result.fidelity)
    assert index[("speed", "r1")] == ["approximated"] and index[("crop", "r4")] == ["kept"]


def test_a_dip_at_the_end_reads_back_as_a_dip(tool_config: Config) -> None:
    result, path = _export(tool_config, "lineup", "lineup")
    assert result.round_trip.ok is True, result.round_trip.detail
    doc = read_fcpxml(path, config=tool_config)
    assert [(t.kind, t.into) for t in doc.transitions] == [("dip", "end")]
    index = fidelity_index(result.fidelity)
    assert index[("transition", "end")] == ["kept"]
    assert index[("transition", "l3")] == ["dropped"]


def test_the_hand_written_fixture_imports_to_an_edl_that_validates(
    tool_config: Config, synth_set: Any
) -> None:
    from cutscene.core.validate import validate

    assert tool_config.output_root is not None
    text = FIXTURE.read_text("utf-8").replace(
        "file://localhost/SYNTH_ROOT", "file://localhost" + quote(str(synth_set.root.resolve()))
    )
    tool_config.output_root.mkdir(parents=True, exist_ok=True)
    path = tool_config.output_root / "handmade.xml"
    path.write_text(text, encoding="utf-8")
    doc = read_fcpxml(path, config=tool_config)
    report = validate(doc, config=tool_config)
    assert report.ok, report.errors
    assert doc.timeline.fps == "30/1" and (doc.timeline.width, doc.timeline.height) == (360, 640)
    assert [s.id for s in doc.video] == ["talk_open", "wide_mid", "slow", "photo", "end_card"]
    assert [s.kind for s in doc.video] == ["clip", "clip", "clip", "still", "card"]
    lay = layout(doc)
    assert lay.cut_frames == (0, 45, 90, 120, 135, 150)
    talk, wide, slow, photo, card = doc.video
    assert (
        isinstance(talk, ClipSegment)
        and talk.in_ == pytest.approx(8 / 30, abs=1e-6)
        and tuple(talk.crop or ()) == (0, 0, 180, 320)
    )
    assert isinstance(wide, ClipSegment) and wide.in_ == pytest.approx(1.001, abs=1e-6)
    assert tuple(wide.crop or ()) == (108, 0, 102, 180)
    assert isinstance(slow, ClipSegment) and slow.speed == 0.5
    assert slow.in_ == pytest.approx(40 / 120, abs=1e-6) and slow.out == pytest.approx(
        40 / 120 + 0.5, abs=1e-6
    )
    assert tuple(slow.crop or ()) == (108, 0, 102, 180)
    assert isinstance(photo, StillSegment) and tuple(photo.crop or ()) == (76, 0, 360, 640)
    assert card.kind == "card" and card.ground == "#101418"
    assert [(t.kind, t.into, t.duration) for t in doc.transitions] == [
        ("dissolve", "wide_mid", 0.4)
    ]
    assert len(doc.overlays) == 1
    badge = doc.overlays[0]
    assert badge.kind == "image" and badge.opacity == pytest.approx(0.8)
    assert (badge.x, badge.y, badge.w) == (
        pytest.approx(28.0),
        pytest.approx(74.75),
        pytest.approx(160.0),
    )
    assert doc.audio.music is not None and doc.audio.music.in_ == pytest.approx(0.1)
    assert doc.audio.music.end == "end"


def test_an_imported_clip_outside_the_roots_is_refused(tool_config: Config, tmp_path: Path) -> None:
    assert tool_config.output_root is not None
    elsewhere = tmp_path / "elsewhere"
    text = FIXTURE.read_text("utf-8").replace(
        "file://localhost/SYNTH_ROOT", "file://localhost" + quote(str(elsewhere))
    )
    tool_config.output_root.mkdir(parents=True, exist_ok=True)
    path = tool_config.output_root / "outside.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PathRefused):
        read_fcpxml(path, config=tool_config)


def test_files_that_are_not_fcp7_xml_are_invalid(tool_config: Config) -> None:
    assert tool_config.output_root is not None
    tool_config.output_root.mkdir(parents=True, exist_ok=True)
    cases = {
        "entity.xml": '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><xmeml version="5"/>',
        "fcpx.xml": '<?xml version="1.0"?><fcpxml version="1.10"/>',
        "broken.xml": "<xmeml><sequence>",
        "empty.xml": '<xmeml version="5"><project/></xmeml>',
    }
    for name, body in cases.items():
        path = tool_config.output_root / name
        path.write_text(body, encoding="utf-8")
        with pytest.raises(InvalidInput):
            read_fcpxml(path, config=tool_config)


def test_rates_the_format_holds() -> None:
    assert fcp_rate(Fraction(30)) == (30, False)
    assert fcp_rate(Fraction(30000, 1001)) == (30, True)
    assert fcp_rate(Fraction(24000, 1001)) == (24, True)
    assert fcp_rate(Fraction(25, 2)) is None


def test_a_timeline_rate_the_format_cannot_hold_is_refused(tool_config: Config) -> None:
    doc = example("talking_head")
    doc["timeline"]["fps"] = "25/2"
    assert tool_config.output_root is not None
    with pytest.raises(InvalidInput) as caught:
        export(doc, "fcpxml", tool_config.output_root / "rate", config=tool_config)
    assert caught.value.code == "fcp_rate"


def test_renditions_can_be_chosen(tool_config: Config) -> None:
    result, path = _export(tool_config, "talking_head", "one", renditions=["4x5"])
    root = ET.parse(path).getroot()
    assert len(root.findall("project/children/sequence")) == 1
    index = fidelity_index(result.fidelity)
    assert index[("rendition", "4x5")] == ["kept"] and index[("rendition", "9x16")] == ["dropped"]
    with pytest.raises(InvalidInput, match="does not have"):
        _export(tool_config, "talking_head", "two", renditions=["16x9"])


def test_to_fcp7_xml_returns_the_document(tool_config: Config) -> None:
    from cutscene.core.probe import media_for_edl

    doc = load_edl(example("lineup"))
    data = to_fcp7_xml(doc, media_for_edl(doc, tool_config, None), config=tool_config, pack=None)
    assert data.startswith(b'<?xml version="1.0" encoding="UTF-8"?>')
    assert ET.fromstring(data).tag == "xmeml"


def test_looks_without_a_color_part_say_why_no_lut_was_written(tool_config: Config) -> None:
    data = example("talking_head")
    data["looks"] = {
        "vig": {"intent": "A soft vignette.", "filters": [{"name": "vignette", "args": {}}]},
        "none": {"intent": "Leaves the picture as it is."},
    }
    for i, seg in enumerate(s for s in data["video"] if s["kind"] == "clip"):
        seg["look"] = "vig" if i % 2 == 0 else "none"
    data["overlays"][0]["look"] = "vig"
    assert tool_config.output_root is not None
    result = export(data, "fcpxml", tool_config.output_root / "nolut", config=tool_config)
    assert result.round_trip.ok is True, result.round_trip.detail
    assert not list((tool_config.output_root / "nolut").glob("*.cube"))
    dropped = " | ".join(result.fidelity.dropped)
    assert "looks vig: not written: vignette changes pixels by position" in dropped
    assert "looks none: not written: the look has no LUT and no color filter" in dropped


def test_the_caption_sidecar_compares_on_the_timeline_grid(tool_config: Config) -> None:
    # Frame 15 at 30000/1001 is 0.5005 s; written to the millisecond it reads back as 0.500 s,
    # which is still frame 15 on the timeline even though it rounds to a different whole second.
    data = example("talking_head")
    data["timeline"]["fps"] = "30000/1001"
    data["captions"]["cues"] = [
        {"from": 15 * 1001 / 30000, "to": 45 * 1001 / 30000, "text": "half a second in"}
    ]
    assert tool_config.output_root is not None
    result = export(data, "fcpxml", tool_config.output_root / "ntsc_cue", config=tool_config)
    assert result.round_trip.ok is True, result.round_trip.detail
    assert "caption sidecar" in result.round_trip.checked

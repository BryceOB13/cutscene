"""SRT and VTT: writing cues on the frame grid, parsing files other tools wrote, and the export round trip."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
from c1_support import example

from cutscene.config import Config
from cutscene.connectors import export
from cutscene.connectors._plan import snapped_cues
from cutscene.connectors.srt import compare_cues, cues_to_srt, cues_to_vtt, parse_srt, parse_vtt
from cutscene.core.edl import Cue, layout, load_edl, seconds_to_frame
from cutscene.errors import InvalidInput


def _cue(start: float, end: float, text: str, emphasis: list[str] | None = None) -> Cue:
    return Cue.model_validate({"from": start, "to": end, "text": text, "emphasis": emphasis or []})


@pytest.mark.parametrize("target", ["srt", "vtt"])
def test_talking_head_captions_parse_back_to_the_same_cues(
    tool_config: Config, target: str
) -> None:
    doc = load_edl(example("talking_head"))
    assert doc.captions is not None and tool_config.output_root is not None
    result = export(doc, target, tool_config.output_root / target, config=tool_config)
    assert result.round_trip.ok is True, result.round_trip.detail
    path = tool_config.output_root / target / f"talking_head_on_the_generated_test_set.{target}"
    text = path.read_text("utf-8")
    cues = parse_vtt(text) if target == "vtt" else parse_srt(text)
    fps = layout(doc).fps
    assert [c.text for c in cues] == [c.text for c in doc.captions.cues]
    for read, written in zip(cues, doc.captions.cues, strict=True):
        assert seconds_to_frame(read.from_, fps) == seconds_to_frame(written.from_, fps)
        assert seconds_to_frame(read.to, fps) == seconds_to_frame(written.to, fps)
    # 1.05 s is frame 31.5 at 30 fps, which rounds half to even: frame 32, written as 1.067 s.
    assert cues[1].from_ == pytest.approx(32 / 30, abs=0.0005)
    assert result.files[0].role == "captions"


def test_srt_text_is_numbered_blocks_with_comma_milliseconds() -> None:
    text = cues_to_srt([_cue(0.0, 1.5, "first line\nsecond line"), _cue(61.25, 3725.0, "later")])
    assert text == (
        "1\n00:00:00,000 --> 00:00:01,500\nfirst line\nsecond line\n\n"
        "2\n00:01:01,250 --> 01:02:05,000\nlater\n"
    )


def test_vtt_escapes_markup_and_drops_blank_lines_inside_a_cue() -> None:
    cue = _cue(0.0, 1.0, "R&D <b>now</b>\n\n--> next")
    text = cues_to_vtt([cue])
    assert text.startswith("WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n")
    assert "R&amp;D &lt;b&gt;now&lt;/b&gt;\n--&gt; next" in text
    back = parse_vtt(text)
    assert back[0].text == "R&D <b>now</b>\n--> next"


def test_ntsc_grid_times_are_written_within_half_a_millisecond() -> None:
    fps = Fraction(30000, 1001)
    start = 17 * 1001 / 30000
    end = 50 * 1001 / 30000
    cues = parse_srt(cues_to_srt([_cue(start, end, "x")]))
    assert abs(cues[0].from_ - start) <= 0.0005 and abs(cues[0].to - end) <= 0.0005
    assert seconds_to_frame(cues[0].from_, fps) == 17 and seconds_to_frame(cues[0].to, fps) == 50


def test_srt_from_other_tools_parses() -> None:
    text = (
        "﻿1\r\n00:00:01,000 --> 00:00:02,500\r\n<i>Hello</i> {\\an8}there\r\n\r\n"
        "00:00:03,000 --> 00:00:04,000 X1:10 X2:20\r\nno number\r\n\r\n"
        '3\r\n0:00:05,5 --> 0:00:06,25\r\n<font color="#fff">short</font>\r\n'
    )
    cues = parse_srt(text)
    assert [(c.from_, c.to, c.text) for c in cues] == [
        (1.0, 2.5, "Hello there"),
        (3.0, 4.0, "no number"),
        (5.5, 6.25, "short"),
    ]


def test_vtt_from_other_tools_parses() -> None:
    text = (
        "WEBVTT - a title\n\nNOTE a comment\nspanning lines\n\nSTYLE\n::cue { color: red }\n\n"
        "intro\n00:01.000 --> 00:02.000 align:start line:0\n<v Speaker>Hi &amp; bye</v>\n\n"
        "00:00:03.000 --> 00:00:04.500\n<c.yellow>two</c>\nlines\n"
    )
    cues = parse_vtt(text)
    assert [(c.from_, c.to, c.text) for c in cues] == [
        (1.0, 2.0, "Hi & bye"),
        (3.0, 4.5, "two\nlines"),
    ]
    assert parse_vtt("WEBVTT\n") == []


def test_angle_brackets_that_are_not_srt_markup_stay_in_the_text() -> None:
    cues = [_cue(0.0, 1.0, "a < b & c > d"), _cue(1.0, 2.0, "I <3 this, x>y")]
    back = parse_srt(cues_to_srt(cues))
    assert [c.text for c in back] == ["a < b & c > d", "I <3 this, x>y"]
    ok, detail = compare_cues(cues, back, "30/1")
    assert ok, detail
    # SRT cannot escape its own markup, so <b> in a cue's text is shown as bold.
    tagged = [_cue(0.0, 1.0, "<b>bold</b> line")]
    back = parse_srt(cues_to_srt(tagged))
    assert back[0].text == "bold line"
    assert compare_cues(tagged, back, "30/1")[0]
    vtt_back = parse_vtt(cues_to_vtt(tagged))
    assert vtt_back[0].text == "<b>bold</b> line"
    assert compare_cues(tagged, vtt_back, "30/1", vtt=True)[0]


@pytest.mark.parametrize("target", ["srt", "vtt", "fcpxml"])
def test_captions_with_angle_brackets_export_and_read_back(
    tool_config: Config, target: str
) -> None:
    data = example("talking_head")
    data["captions"]["cues"][0]["text"] = "a < b & c > d"
    data["captions"]["cues"][2]["text"] = "<i>the music</i> sits under the"
    assert tool_config.output_root is not None
    result = export(
        data, target, tool_config.output_root / f"brackets_{target}", config=tool_config
    )
    assert result.round_trip.ok is True, result.round_trip.detail


def test_bad_caption_files_are_invalid() -> None:
    with pytest.raises(InvalidInput, match="not WebVTT"):
        parse_vtt("1\n00:00:01.000 --> 00:00:02.000\nx\n")
    with pytest.raises(InvalidInput, match="not after its start"):
        parse_srt("1\n00:00:02,000 --> 00:00:01,000\nx\n")
    with pytest.raises(InvalidInput, match="at most 300"):
        parse_srt("1\n00:00:01,000 --> 00:00:02,000\n" + "y" * 301 + "\n")
    with pytest.raises(InvalidInput, match="no SRT cue"):
        parse_srt("this is a letter, not a caption file\n")
    assert parse_srt("") == []


def test_compare_cues_finds_text_and_time_differences() -> None:
    written = [_cue(0.0, 1.0, "a"), _cue(1.0, 2.0, "b")]
    ok, _ = compare_cues(written, [_cue(0.0, 1.0, "a"), _cue(1.0, 2.0, "b")], "30/1")
    assert ok
    ok, detail = compare_cues(written, [_cue(0.0, 1.0, "a"), _cue(1.01, 2.0, "b")], "30/1")
    assert not ok and "cue 1 start" in detail
    ok, detail = compare_cues(written, [_cue(0.0, 1.0, "a")], "30/1")
    assert not ok and "1 cue(s) read back" in detail


def test_cues_outside_the_timeline_are_left_out_and_noted() -> None:
    doc = load_edl(example("talking_head"))
    data = doc.model_dump(mode="json", by_alias=True, exclude_none=True)
    data["captions"]["cues"].append({"from": 40.0, "to": 41.0, "text": "after the end"})
    late = load_edl(data)
    cues, notes = snapped_cues(late, layout(late))
    assert len(cues) == 4 and notes == ["caption cue 4 covers no output frame and is left out"]


def test_an_export_keeps_the_cues_and_drops_everything_else(tool_config: Config) -> None:
    from cutscene.connectors._plan import fidelity_index

    assert tool_config.output_root is not None
    result = export(
        example("talking_head"), "srt", tool_config.output_root / "fid", config=tool_config
    )
    index = fidelity_index(result.fidelity)
    assert index[("caption", "cues")] == ["kept"]
    assert index[("caption", "emphasis")] == ["approximated"]
    assert index[("caption", "style")] == ["dropped"]
    assert index[("segment", "v1")] == ["dropped"]
    assert "an SRT file holds caption cues only" in " ".join(result.fidelity.dropped)
    assert Path(result.files[0].path).suffix == ".srt"

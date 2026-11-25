"""Gate (e): session packs, the brief section, and the validator rules for a style."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config
from cutscene.core.edl import layout, load_edl
from cutscene.errors import Refused
from cutscene.reference._detect.targets import TABLE, tolerance
from cutscene.reference.brief import pack_toml_values, render_style_section, write_session_pack
from cutscene.reference.measure import analyze
from cutscene.reference.models import make_target
from cutscene.reference.rules import edl_values, reference_hashes, style_issues
from cutscene.schemas.pack import StyleTargets
from cutscene.tokens import count_tokens
from cutscene.tools.registry import ToolContext, call_tool, get_command

pytestmark = pytest.mark.needs_ffmpeg


def _edit(interval: float, *, card: bool, cues: bool = True) -> dict[str, Any]:
    segs: list[dict[str, Any]] = []
    t = 0.0
    k = 0
    while t + interval <= 6.0 + 1e-9:
        segs.append(
            {
                "id": f"v{k}",
                "kind": "clip",
                "source": "wide",
                "in": round(t % 3.0, 3),
                "out": round(t % 3.0 + interval, 3),
            }
        )
        t += interval
        k += 1
    if card:
        segs.append({"id": "card", "kind": "card", "duration": 1.5, "text": "End"})
    edit: dict[str, Any] = {
        "schema": "edl/1",
        "timeline": {"fps": "30000/1001", "width": 320, "height": 180},
        "sources": {"wide": {"path": "clips/wide.mp4"}},
        "video": segs,
        "audio": {"master": {"lufs": -14, "true_peak_db": -1.0}},
    }
    if cues:
        edit["captions"] = {
            "cues": [
                {"from": 0.0, "to": 1.2, "text": "one two three"},
                {"from": 1.3, "to": 2.5, "text": "four five six"},
            ]
        }
    return edit


def _style_from(values: dict[str, float], names: tuple[str, ...]) -> StyleTargets:
    return StyleTargets(
        targets=[
            make_target(n, values[n], tolerance(n, values[n]), TABLE[n].unit, confidence=0.9)
            for n in names
            if n in values
        ]
    )


NAMES = (
    "shot_length_median_s",
    "cuts_per_minute",
    "time_to_first_cut_s",
    "captions_present",
    "caption_cue_length_median_s",
    "end_card_present",
    "end_card_length_s",
    "integrated_lufs",
)


def test_style_issues_flag_the_broken_edit_and_not_the_solution(tool_config: Config) -> None:
    solution = load_edl(_edit(0.5, card=True), tool_config)
    broken = load_edl(_edit(2.0, card=False, cues=False), tool_config)
    style = _style_from(edl_values(solution, layout(solution)), NAMES)
    assert style_issues(solution, layout(solution), style) == []
    issues = style_issues(broken, layout(broken), style)
    rules = {i.rule for i in issues}
    assert {
        "style.shot_length_median",
        "style.cuts_per_minute",
        "style.end_card",
        "style.captions_present",
    } <= rules
    assert all(i.severity == "warning" for i in issues)
    assert all(i.fix and i.path.startswith("/") for i in issues)
    hard = StyleTargets(targets=[t.model_copy(update={"hard": True}) for t in style.targets])
    assert any(i.severity == "error" for i in style_issues(broken, layout(broken), hard))


def test_a_target_under_0_3_makes_no_rule(tool_config: Config) -> None:
    broken = load_edl(_edit(2.0, card=False), tool_config)
    style = StyleTargets(
        targets=[make_target("shot_length_median_s", 0.5, 0.1, "seconds", confidence=0.2)]
    )
    assert style_issues(broken, layout(broken), style) == []


def test_source_is_reference_is_an_error(
    tool_config: Config, synth_set, no_text_recognition: None
) -> None:  # type: ignore[no-untyped-def]
    a = analyze("clips/wide.mp4", config=tool_config, asr=False)
    hashes = reference_hashes(tool_config)
    assert len(hashes) == 1
    edit = _edit(0.5, card=False)
    edit["sources"]["wide"]["path"] = str(synth_set.path("wide"))
    edl = load_edl(edit, tool_config)
    issues = style_issues(edl, layout(edl), a.style, reference_hashes=hashes)
    errors = [i for i in issues if i.rule == "style.source_is_reference"]
    assert (
        len(errors) == 1
        and errors[0].severity == "error"
        and errors[0].path == "/sources/wide/path"
    )
    own = analyze("clips/wide.mp4", config=tool_config, asr=False, own=True)
    assert own.ref != a.ref
    assert reference_hashes(tool_config) == hashes


def test_platform_reference_draws_no_graphic_or_end_card_line_or_issue(
    tool_config: Config, transitions: tuple[Path, list[dict[str, object]]]
) -> None:
    from cutscene.reference._detect import text

    clip, _truth = transitions
    cfg = tool_config.with_roots([*tool_config.footage_roots, clip.parent], tool_config.output_root)
    helper, reason = text.find_vision_helper(cfg)
    if helper is None:
        pytest.skip(f"needs text recognition: {reason}")
    a = analyze(str(clip), config=cfg, asr=False, platform="tiktok")
    section = render_style_section(a.style)
    assert "Graphic:" not in section and "end card" not in section
    edl = load_edl(_edit(0.5, card=False), tool_config)
    rules = {i.rule for i in style_issues(edl, layout(edl), a.style)}
    assert "style.graphic" not in rules and "style.end_card" not in rules


def test_reference_without_speech_draws_no_first_word_issue(
    tool_config: Config, no_text_recognition: None
) -> None:
    a = analyze("clips/talk.mp4", config=tool_config, asr=False)
    assert "first_word_s" not in {t.name for t in a.style.targets}
    edl = load_edl(_edit(0.5, card=False), tool_config)
    assert "style.first_word" not in {i.rule for i in style_issues(edl, layout(edl), a.style)}


def test_session_pack_is_created_merged_and_loadable(
    tool_config: Config, no_text_recognition: None
) -> None:
    from cutscene.packs.load import load_pack

    a = analyze("clips/talk.mp4", config=tool_config, asr=False, pack="like-that-reel")
    b = analyze("clips/wide.mp4", config=tool_config, asr=False, pack="like-that-reel")
    again = analyze("clips/wide.mp4", config=tool_config, asr=False, pack="like-that-reel")
    assert a.pack == b.pack == again.pack == "like-that-reel"
    root = Path(tool_config.output_root or ".") / "packs" / "like-that-reel"
    style = StyleTargets.model_validate_json((root / "style.json").read_text(encoding="utf-8"))
    assert len(style.sources) == 2
    text = (root / "pack.toml").read_text(encoding="utf-8")
    assert "# measured" in text and not (root / "assets.json").exists()
    cfg = tool_config.model_copy(update={"pack_dirs": (*tool_config.pack_dirs, root.parent)})
    bundle = load_pack("like-that-reel", cfg)
    assert bundle.pack.name == "like-that-reel"
    section = render_style_section(style)
    assert count_tokens(section) <= 600
    # A key whose marker the user removed survives the next merge.
    edited = text.replace('version = "1"  # measured', 'version = "7"')
    (root / "pack.toml").write_text(edited, encoding="utf-8")
    write_session_pack("like-that-reel", a.ref, a.style, None, config=tool_config)
    assert 'version = "7"' in (root / "pack.toml").read_text(encoding="utf-8")


def test_a_configured_pack_name_is_read_only(tool_config: Config) -> None:
    with pytest.raises(Refused) as info:
        analyze("clips/talk.mp4", config=tool_config, asr=False, pack="example-studio")
    assert info.value.code == "pack_read_only"


def test_reference_analyze_tool_takes_a_pack(
    tool_config: Config, no_text_recognition: None
) -> None:
    env = call_tool(
        "reference_analyze",
        {"video": "clips/talk.mp4", "pack": "tool-pack"},
        ToolContext.create(tool_config),
    )
    assert env.status == "ok" and env.result is not None and env.result["pack"] == "tool-pack"


def test_pack_toml_values_put_captions_on_the_canvas() -> None:
    style = StyleTargets(
        targets=[
            make_target("captions_present", 1.0, 0.5, "boolean", confidence=0.95),
            make_target("caption_center_y_share", 0.709, 0.03, "fraction", confidence=0.9),
            make_target("caption_line_height_share", 0.0323, 0.004, "fraction", confidence=0.75),
            make_target("punch_in_median", 1.1, 0.02, "ratio", confidence=0.9),
        ]
    )
    values = pack_toml_values(style)
    assert values["captions"]["center_y"] == 1361
    assert values["captions"]["size_px"] == 56
    assert values["edit"]["jump_cut_punch_in"] == [1.08, 1.12]


def test_refs_commands_list_show_merge_and_rm(
    tool_config: Config,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    no_text_recognition: None,
) -> None:
    import cutscene.reference  # noqa: F401 - registers the commands

    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    ctx = ToolContext.create(tool_config)
    add = get_command("refs add")
    assert add is not None
    assert add.fn(["clips/talk.mp4", "--no-asr"], ctx) == 0
    ref = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["result"]["ref"]
    assert add.fn(["clips/wide.mp4", "--no-asr"], ctx) == 0
    ref2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["result"]["ref"]
    lst = get_command("refs list")
    assert lst is not None and lst.fn([], ctx) == 0
    out = capsys.readouterr().out
    assert ref in out and ref2 in out and "2 references" in out
    show = get_command("refs show")
    assert show is not None and show.fn([ref], ctx) == 0
    shown = capsys.readouterr().out
    assert "## Reference style" in shown and "sheet.jpg" in shown
    merge_cmd = get_command("refs merge")
    assert merge_cmd is not None and merge_cmd.fn([ref, ref2, "--pack", "house"], ctx) == 0
    assert "2 references" in capsys.readouterr().out
    rm = get_command("refs rm")
    assert rm is not None and rm.fn([ref2], ctx) == 0
    capsys.readouterr()
    assert lst.fn([], ctx) == 0 and "1 references" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["refs show", "refs rm"])
def test_refs_show_and_rm_print_usage_for_help_and_refuse_a_bad_id(
    name: str, tool_config: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    import cutscene.reference  # noqa: F401 - registers the commands

    ctx = ToolContext.create(tool_config)
    cmd = get_command(name)
    assert cmd is not None
    for flag in ("--help", "-h"):
        assert cmd.fn([flag], ctx) == 0
        assert capsys.readouterr().out == f"usage: cutscene {name} REF\n"
    assert cmd.fn(["../not-an-id"], ctx) != 0
    assert '"not_found"' in capsys.readouterr().out

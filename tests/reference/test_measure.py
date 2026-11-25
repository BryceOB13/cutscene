"""Gates (a), (d) and (f) on the analyzer: a round trip on a rendered edit, determinism, unmeasured targets and refusals."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import _r1_fixtures as fx
import pytest

from cutscene.config import Config
from cutscene.core.edl import layout, load_edl
from cutscene.errors import Refused, ToolError
from cutscene.reference._detect import text as text_mod
from cutscene.reference._detect.targets import TABLE
from cutscene.reference.measure import analyze, measure_style, reference_dir
from cutscene.schemas.pack import StyleTargets
from cutscene.schemas.transcript import Word
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

CUES = [
    {"from": 0.0, "to": 1.0, "text": "every frame has"},
    {"from": 1.05, "to": 2.1, "text": "a receipt and"},
    {"from": 2.1, "to": 4.0, "text": "the music sits under the"},
    {"from": 4.0, "to": 5.1, "text": "voice so captions"},
]


def _round_trip_edit() -> dict[str, Any]:
    crop = [0, 0, 180, 320]
    return {
        "schema": "edl/1",
        "title": "Round trip",
        "timeline": {"fps": "30/1", "width": 360, "height": 640, "background": "#101418"},
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [
            {"id": "v1", "kind": "clip", "source": "talk", "in": 0.267, "out": 1.3, "crop": crop},
            {
                "id": "v2",
                "kind": "clip",
                "source": "talk",
                "in": 1.8,
                "out": 2.867,
                "crop": crop,
                "zoom": 1.1,
            },
            {"id": "v3", "kind": "clip", "source": "talk", "in": 3.333, "out": 5.233, "crop": crop},
            {
                "id": "v4",
                "kind": "clip",
                "source": "talk",
                "in": 5.733,
                "out": 6.833,
                "crop": crop,
                "zoom": 1.1,
            },
        ],
        "captions": {"style": "plate", "cues": CUES},
        "audio": {
            "voice": {"highpass_hz": 80, "denoise_db": 0, "crossfade_ms": 20},
            "master": {"lufs": -14, "true_peak_db": -1.0},
        },
    }


def _caption_truth(plan: Any) -> list[dict[str, int]]:
    found: list[dict[str, int]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("role") == "caption" and "start_frame" in node:
                found.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(plan)
    seen: dict[int, dict[str, int]] = {}
    for g in found:
        seen.setdefault(int(g["start_frame"]), g)
    return [seen[k] for k in sorted(seen)]


@pytest.mark.slow
def test_round_trip_on_a_rendered_talking_head(
    tool_config: Config, synth_set, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    from cutscene.core.loudness import measure_loudness
    from cutscene.core.render import render
    from cutscene.core.transcribe import timeline_words, transcribe_file

    edl = load_edl(_round_trip_edit(), tool_config)
    out = Path(tool_config.output_root or tmp_path) / "rt"
    render(edl, out, config=tool_config, draft=False)
    video = sorted(out.glob("*.mp4"))[0]
    lay = layout(edl)
    cfg = tool_config.model_copy(update={"asr_engine": "fixture"})
    transcript = transcribe_file(synth_set.path("talk"), config=cfg)
    words = [
        Word(word=w.word, start=w.start, end=w.end)
        for w in timeline_words(edl, {"talk": transcript}, lay)
    ]
    a = analyze(str(video), config=tool_config, words=words)
    folder = reference_dir(tool_config, a.ref)
    shots = json.loads((folder / "evidence" / "shots.json").read_text(encoding="utf-8"))
    cuts = [b["frame"] for b in shots["boundaries"] if b["kind"] == "hard_cut"]
    assert cuts == list(lay.cut_frames[1:-1])
    assert all(c not in (0, 1) for c in cuts)
    style = {t.name: t for t in a.style.targets}
    assert abs(style["punch_in_median"].value - 1.1) <= 0.02
    lufs = measure_loudness(video).integrated_lufs
    assert lufs is not None and abs(style["integrated_lufs"].value - lufs) <= 0.2
    helper, reason = text_mod.find_vision_helper(tool_config)
    if helper is None:
        pytest.skip(f"caption parts need the Vision helper: {reason}")
    receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
    truth = _caption_truth(receipt)
    cues = json.loads((folder / "evidence" / "captions.json").read_text(encoding="utf-8"))["cues"]
    assert len(cues) == len(truth) == len(CUES)
    for cue, t in zip(cues, truth, strict=True):
        assert abs(cue["start_frame"] - t["start_frame"]) <= 1, (cue, t)
        assert abs(cue["end_frame"] - t["end_frame"]) <= 1, (cue, t)
        center = (t["y"] + t["h"] / 2) / 640
        assert abs(cue["cy"] - center) <= 0.01, (cue, t)
        assert "text" not in cue


def _bed_clip(r1_media: Path, interval: float = 2.0, seconds: float = 12.0) -> Path:
    return fx.bed_clip(r1_media, interval, seconds)


def test_twelve_second_reference_is_measured_quickly_and_deterministically(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    clip = _bed_clip(r1_media)
    started = time.monotonic()
    a = analyze(str(clip), config=r1_config, asr=False)
    elapsed = time.monotonic() - started
    folder = reference_dir(r1_config, a.ref)
    first = (folder / "style.json").read_bytes()
    for name in (
        "style.json",
        "profile.json",
        "timings.json",
        "evidence/shots.json",
        "evidence/captions.json",
    ):
        assert (folder / name).is_file(), name
    # From scratch again: identical style.json apart from timings.
    import shutil

    shutil.rmtree(folder)
    b = analyze(str(clip), config=r1_config, asr=False)
    assert b.ref == a.ref and not b.cached
    assert (folder / "style.json").read_bytes() == first
    c = analyze(str(clip), config=r1_config, asr=False)
    assert c.cached
    # A cached answer repeats the first answer's warnings, here the missing text recognition.
    assert b.warnings and c.warnings == b.warnings
    load = os.getloadavg()[0]
    if load < 2 * (os.cpu_count() or 8):
        assert elapsed < 60.0, f"{elapsed:.1f} s at load {load:.0f}"
    style = {t.name: t for t in a.style.targets}
    assert abs(style["shot_length_median_s"].value - 2.0) <= 0.05
    assert style["music_present"].value == 1.0
    assert abs(style["tempo_bpm"].value - 120.0) <= 4.0
    assert style["cuts_on_beat_share"].value >= 0.8


def test_unmeasured_targets_are_absent_never_zero_or_nan(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    clip = _bed_clip(r1_media)
    a = analyze(str(clip), config=r1_config, asr=False)
    prof = json.loads(
        (reference_dir(r1_config, a.ref) / "profile.json").read_text(encoding="utf-8")
    )
    unmeasured = {n for u in prof["unmeasured"] for n in u["targets"] if n in TABLE}
    names = {t.name for t in a.style.targets}
    assert not (unmeasured & names)
    assert unmeasured | set(prof["targets"]) == set(TABLE)
    for t in a.style.targets:
        assert math.isfinite(t.value) and math.isfinite(t.tolerance)
    reasons = " ".join(a.unmeasured)
    assert "text recognition needs macOS: 22 targets" in reasons
    assert "speech recognition turned off" in reasons
    raw = (reference_dir(r1_config, a.ref) / "style.json").read_text(encoding="utf-8")
    assert "every frame" not in raw and str(Path.home()) not in raw


def test_the_400_token_budget_holds_with_every_new_field(
    r1_media: Path, r1_config: Config, no_text_recognition: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The result as it will be once docs/internals/contracts.md 8.0 item 8 adds ref, unmeasured and pack."""
    from pydantic import Field

    import cutscene.reference as ref_pkg
    from cutscene.schemas.tools import ReferenceAnalyzeOutput

    class Full(ReferenceAnalyzeOutput):
        ref: str = ""
        unmeasured: list[str] = Field(default_factory=list)
        pack: str | None = None
        cached: bool = False

    monkeypatch.setattr(ref_pkg, "ReferenceAnalyzeOutput", Full)
    a = analyze(str(_bed_clip(r1_media)), config=r1_config, pack="budget-pack")
    out = ref_pkg.analysis_output(a)
    body = {
        "status": "ok",
        "result": out.model_dump(mode="json", exclude_defaults=True),
        "warnings": a.warnings,
        "elapsed_ms": 99999,
    }
    assert json_tokens(body) <= 400
    assert any(line.startswith("text recognition needs macOS") for line in out.unmeasured)
    assert any("speech found" in line for line in out.unmeasured)
    worst = a.model_copy(update={"warnings": ["x" * 290] * 8})
    out = ref_pkg.analysis_output(worst)
    body = {
        "status": "ok",
        "result": out.model_dump(mode="json", exclude_defaults=True),
        "warnings": worst.warnings,
        "elapsed_ms": 99999,
    }
    assert json_tokens(body) <= 400 or len(out.summary.splitlines()) <= 2


def test_reference_analyze_lists_unmeasured_reasons(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    env = call_tool(
        "reference_analyze", {"video": _bed_clip(r1_media).name}, ToolContext.create(r1_config)
    )
    assert env.result is not None and env.result["unmeasured"]


def test_measure_style_is_cached_and_matches_the_analysis(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    clip = _bed_clip(r1_media)
    first = measure_style(clip, config=r1_config)
    started = time.monotonic()
    again = measure_style(clip, config=r1_config)
    assert again == first and time.monotonic() - started < 1.0
    assert "shot_length_median_s" in first and "captions_present" not in first


def test_refusals_and_errors(r1_media: Path, r1_config: Config, synth_set, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ctx = ToolContext.create(r1_config, surface="test")
    cases: dict[str, tuple[str, str]] = {}
    black = r1_media / "black.mp4"
    if not black.exists():
        fx._encode(["-f", "lavfi", "-i", "color=c=black:s=270x480:r=30:d=3"], black)
    wav = r1_media / "bed_120.wav"
    if not wav.exists():
        fx.tone_bed(r1_media, 4.0)
    short = r1_media / "short.mp4"
    if not short.exists():
        fx._encode(["-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=1"], short)
    for video, status, code in (
        ("black.mp4", "refused", "protected"),
        ("bed_120.wav", "error", "not_a_video"),
        ("short.mp4", "error", "not_a_video"),
        ("missing.mp4", "error", "not_found"),
        (str(tmp_path.parent / "elsewhere.mp4"), "refused", "path_outside_roots"),
    ):
        env = call_tool("reference_analyze", {"video": video}, ctx)
        compact = env.to_compact_dict()
        assert env.status == status, compact
        assert env.error is not None and env.error.code == code, compact
        assert json_tokens(compact) <= 500
        cases[video] = (status, code)
    bad = Path(r1_config.output_root or tmp_path) / "bad_style.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(json.dumps({"schema": "style/1", "targets": [{"name": "x"}]}), encoding="utf-8")
    env = call_tool("style_match", {"video": "black.mp4", "style": str(bad)}, ctx)
    assert env.status == "error" and env.error is not None and env.error.code == "invalid_input"
    assert "/targets/0" in json.dumps(env.to_compact_dict())


def test_analyze_refuses_a_url_without_reading_anything(r1_config: Config) -> None:
    with pytest.raises(Refused) as info:
        analyze("https://www.youtube.com/watch?v=x", config=r1_config)
    assert info.value.code == "use_file"


def test_nothing_measured_when_no_target_applies(
    r1_media: Path, r1_config: Config, no_text_recognition: None
) -> None:
    from cutscene.reference.match import match
    from cutscene.reference.models import make_target

    clip = _bed_clip(r1_media)
    style = StyleTargets(
        targets=[make_target("caption_center_y_share", 0.7, 0.03, "fraction", confidence=0.9)]
    )
    with pytest.raises(ToolError) as info:
        match(clip, style, config=r1_config)
    assert info.value.code == "nothing_measured"

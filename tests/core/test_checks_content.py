"""Content, brief and style checks on generated renders whose faults the test controls."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import checks_fakes as cf
import numpy as np
import pytest
from PIL import Image, ImageDraw

from cutscene.config import Config, explicit_config
from cutscene.core import ffmpeg as ff
from cutscene.core.checks import base, run_checks
from cutscene.core.checks.content import first_speech_onset, logo_match
from cutscene.schemas.pack import Pack, PackBundle, StyleTarget, StyleTargets
from cutscene.schemas.render import Receipt
from cutscene.schemas.task import CheckSet, CheckSetEntry, Spec

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

pytestmark = pytest.mark.needs_ffmpeg

CUES = [(0.0, 1.0, "every frame has"), (1.05, 2.1, "a receipt and")]


def only(*names: str, **params: Any) -> CheckSet:
    return CheckSet(name="test", checks=[CheckSetEntry(name=n, params=params) for n in names])


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("checks_content")


@pytest.fixture(scope="module")
def good(synth_set: Any, work: Path) -> Path:
    return cf.make_render(work / "good", synth_set.root, cf.talk_edl(captions=CUES))


@pytest.fixture
def cfg(synth_set: Any, work: Path) -> Config:
    return explicit_config([synth_set.root], work, base_dir=synth_set.root, env={}).model_copy(
        update={"asr_engine": "fixture"}
    )


@pytest.fixture
def seams(monkeypatch: pytest.MonkeyPatch, synth_set: Any) -> list[str]:
    patched = cf.install(monkeypatch)
    monkeypatch.setattr(base, "reference_frame", cf.source_reference_frame(synth_set.root))
    return patched


def copy_render(src: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def check(report: Any, name: str) -> Any:
    found = [c for c in report.checks if c.name == name]
    assert len(found) == 1, [c.name for c in report.checks]
    return found[0]


# ---------------------------------------------------------------- provenance


def _rewrite_provenance(folder: Path, change: Any) -> None:
    path = folder / "provenance.csv"
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    body = change(body)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(body)


def test_true_provenance_passes(seams: list[str], cfg: Config, good: Path) -> None:
    result = check(run_checks(good, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is True, result.detail
    assert result.measured["neighbor"] == "10/10"


def test_two_swapped_rows_fail_provenance(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    folder = copy_render(good, work / "swapped")

    def swap(body: list[list[str]]) -> list[list[str]]:
        body[20], body[21] = body[21], body[20]
        return body

    _rewrite_provenance(folder, swap)
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is False
    assert "out of sequence" in result.detail


def test_swapped_source_frames_fail_provenance(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    folder = copy_render(good, work / "swapped_frames")

    def swap(body: list[list[str]]) -> list[list[str]]:
        body[5][4], body[6][4] = body[6][4], body[5][4]
        return body

    _rewrite_provenance(folder, swap)
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is False
    assert "backwards" in result.detail


def test_a_map_one_frame_off_fails_the_neighbor_test(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    folder = copy_render(good, work / "off_by_one")

    def shift(body: list[list[str]]) -> list[list[str]]:
        for row in body:
            row[4] = str(int(row[4]) + 1)
        return body

    _rewrite_provenance(folder, shift)
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is False
    passed, sampled = (int(x) for x in result.measured["neighbor"].split("/"))
    assert sampled == 10 and passed < sampled


def test_edl_matches_render_and_a_changed_edit(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    result = check(
        run_checks(good, config=cfg, check_set=only("edl_matches_render")), "edl_matches_render"
    )
    assert result.ok is True, result.detail
    folder = copy_render(good, work / "changed_edit")
    doc = json.loads((folder / "edl.json").read_text())
    doc["video"][1]["out"] = 2.5
    (folder / "edl.json").write_text(json.dumps(doc))
    result = check(
        run_checks(folder, config=cfg, check_set=only("edl_matches_render")), "edl_matches_render"
    )
    assert result.ok is False
    assert "sha256" in result.detail


def test_originals_untouched_finds_a_changed_source(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    result = check(
        run_checks(good, config=cfg, check_set=only("originals_untouched")), "originals_untouched"
    )
    assert result.ok is True, result.detail
    folder = copy_render(good, work / "changed_source")
    receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
    receipt.sources[0].sha256 = "1" * 64
    (folder / "receipt.json").write_text(receipt.to_json())
    result = check(
        run_checks(folder, config=cfg, check_set=only("originals_untouched")), "originals_untouched"
    )
    assert result.ok is False and result.measured == "0/1"


# ---------------------------------------------------------------- speech and words


def test_opening_on_the_first_word_passes_speech_at_start(
    seams: list[str], cfg: Config, good: Path
) -> None:
    result = check(
        run_checks(
            good, config=cfg, spec=Spec(format="talking_head"), check_set=only("speech_at_start")
        ),
        "speech_at_start",
    )
    assert result.ok is True, result.detail
    assert result.measured == pytest.approx(0.033, abs=0.04)
    assert result.instrument == base.ENERGY_GATE
    assert result.instrument_error_s is not None and result.instrument_error_s > 0


def test_opening_before_the_first_word_fails_speech_at_start(
    seams: list[str], cfg: Config, synth_set: Any, work: Path
) -> None:
    folder = cf.make_render(
        work / "early", synth_set.root, cf.talk_edl([(0.0, 1.3), (1.8, 2.867)], captions=CUES)
    )
    result = check(
        run_checks(folder, config=cfg, check_set=only("speech_at_start")), "speech_at_start"
    )
    assert result.ok is False
    assert result.measured == pytest.approx(0.3, abs=0.05)
    assert "open on the first word" in result.detail


def test_speech_at_start_on_files_measures_the_mix_as_soft(
    seams: list[str], cfg: Config, work: Path
) -> None:
    path = work / "late_word.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=180x320:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:amplitude=0.002:sample_rate=48000:duration=1.7",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=700:sample_rate=48000:duration=2.3",
            "-filter_complex",
            "[2:a]volume=0.5,tremolo=f=4:d=0.9[s];[1:a][s]concat=n=2:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            *cf.encode_args(),
            str(path),
        ]
    )
    result = check(
        run_checks([path], config=cfg, check_set=only("speech_at_start")), "speech_at_start"
    )
    assert result.ok is False and result.hard is False
    assert result.measured == pytest.approx(1.7, abs=0.1)
    assert "delivered mix" in (result.instrument or "")


def test_first_speech_onset_passes_over_noise_before_the_first_word() -> None:
    regions = [(0.0, 0.1), (1.70, 2.4), (2.6, 3.0)]
    assert first_speech_onset(regions, None) == 0.0
    assert first_speech_onset(regions, 1.72) == 1.70
    assert first_speech_onset([], 1.0) is None


def test_a_cut_inside_a_word_fails_cuts_between_words(
    seams: list[str], cfg: Config, synth_set: Any, work: Path
) -> None:
    folder = cf.make_render(
        work / "midword", synth_set.root, cf.talk_edl([(0.267, 0.8), (1.8, 2.867)])
    )
    result = check(
        run_checks(folder, config=cfg, check_set=only("cuts_between_words")), "cuts_between_words"
    )
    assert result.ok is False
    assert result.measured == {"cuts_in_words": 1, "cuts": 1}
    assert "frame" in result.detail
    clean = check(
        run_checks(folder.parent / "good", config=cfg, check_set=only("cuts_between_words")),
        "cuts_between_words",
    )
    assert clean.ok is True, clean.detail


def test_caption_coverage_sync_and_layout(
    seams: list[str], cfg: Config, synth_set: Any, good: Path, work: Path
) -> None:
    names = ("caption_coverage", "caption_sync", "caption_layout")
    report = run_checks(good, config=cfg, check_set=only(*names))
    for name in names:
        assert check(report, name).ok is True, check(report, name).detail
    shifted = [(0.3, 1.0, "every frame has"), (1.05, 2.1, "a receipt and")]
    folder = cf.make_render(work / "late_cue", synth_set.root, cf.talk_edl(captions=shifted))
    report = run_checks(folder, config=cfg, check_set=only(*names))
    sync = check(report, "caption_sync")
    assert sync.ok is False and sync.measured == pytest.approx(0.27, abs=0.06)
    coverage = check(report, "caption_coverage")
    assert coverage.ok is False and coverage.measured == pytest.approx(5 / 6, abs=0.01)
    long_text = "every frame has a receipt and the music sits under the voice so captions"
    folder = cf.make_render(
        work / "long_cue", synth_set.root, cf.talk_edl(captions=[(0.0, 2.1, long_text)])
    )
    layout = check(
        run_checks(folder, config=cfg, check_set=only("caption_layout")), "caption_layout"
    )
    assert layout.ok is False


def test_transcripts_that_cannot_be_made_skip_the_word_checks_as_hard(
    seams: list[str], cfg: Config, good: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.errors import Unavailable

    def no_engine(path: Path, config: Config) -> Any:
        raise Unavailable(
            "no speech engine is installed", feature="asr", fix="pip install 'cutscene[asr]'"
        )

    monkeypatch.setattr(base, "cached_transcript", lambda path, config: None)
    monkeypatch.setattr(base, "transcribe_file", no_engine)
    report = run_checks(good, config=cfg, check_set=only("caption_coverage", "loudness"))
    coverage = check(report, "caption_coverage")
    assert coverage.ok is None and coverage.hard is True
    assert "no speech engine" in (coverage.skipped or "")
    assert check(report, "loudness").ok is True
    assert report.ok is False


# ---------------------------------------------------------------- mix


def test_music_under_voice_fails_when_the_music_is_loud(
    seams: list[str], cfg: Config, synth_set: Any, good: Path, work: Path
) -> None:
    spec = Spec(format="talking_head")
    ok = check(
        run_checks(good, config=cfg, spec=spec, check_set=only("music_under_voice")),
        "music_under_voice",
    )
    assert ok.ok is True, ok.detail
    folder = cf.make_render(work / "loud_music", synth_set.root, cf.talk_edl(), music_db=0.0)
    loud = check(
        run_checks(folder, config=cfg, spec=spec, check_set=only("music_under_voice")),
        "music_under_voice",
    )
    assert loud.ok is False
    assert loud.measured < 10.0


def test_a_click_at_a_cut_fails_joins_clean(
    seams: list[str], cfg: Config, synth_set: Any, good: Path, work: Path
) -> None:
    ok = check(run_checks(good, config=cfg, check_set=only("joins_clean")), "joins_clean")
    assert ok.ok is True, ok.detail
    folder = cf.make_render(work / "click", synth_set.root, cf.talk_edl(), click_at_cut=True)
    result = check(run_checks(folder, config=cfg, check_set=only("joins_clean")), "joins_clean")
    assert result.ok is False and result.measured > 12.0


# ---------------------------------------------------------------- beats and looks


def test_cuts_on_beat_reads_the_plan_beats(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    folder = copy_render(good, work / "beats")
    receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
    cut = receipt.plan.cut_frames[1] / 30.0
    receipt.plan.beats_s = [0.0, cut + 0.03, cut + 1.0]
    (folder / "receipt.json").write_text(receipt.to_json())
    spec = Spec(format="lineup")
    on = check(
        run_checks(folder, config=cfg, spec=spec, check_set=only("cuts_on_beat")), "cuts_on_beat"
    )
    assert on.ok is True and on.measured == 1.0
    receipt.plan.beats_s = [0.0, cut + 0.3]
    (folder / "receipt.json").write_text(receipt.to_json())
    off = check(
        run_checks(folder, config=cfg, spec=spec, check_set=only("cuts_on_beat")), "cuts_on_beat"
    )
    assert off.ok is False and off.measured == 0.0


def test_a_regraded_segment_fails_looks_consistent(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    same = check(
        run_checks(good, config=cfg, check_set=only("looks_consistent")), "looks_consistent"
    )
    assert same.ok is True, same.detail
    folder = copy_render(good, work / "regraded")
    mp4 = folder / "checks_test_9x16.mp4"
    graded = folder / "graded.mp4"
    receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
    cut = receipt.plan.cut_frames[1]
    ff.run_ffmpeg(
        [
            "-i",
            str(mp4),
            "-vf",
            f"eq=brightness=0.25:saturation=2.0:enable='gte(n,{cut})'",
            "-c:a",
            "copy",
            *cf.encode_args()[:16],
            str(graded),
        ]
    )
    graded.replace(mp4)
    result = check(
        run_checks(folder, config=cfg, check_set=only("looks_consistent")), "looks_consistent"
    )
    assert result.ok is False and result.measured > 4.0


# ---------------------------------------------------------------- logo and style


def _pack(root: Path, *, style: list[StyleTarget] | None = None) -> PackBundle:
    root.mkdir(parents=True, exist_ok=True)
    (root / "logos").mkdir(exist_ok=True)
    logo = Image.new("RGBA", (180, 90), (0, 0, 0, 0))
    draw = ImageDraw.Draw(logo)
    draw.rectangle((4, 4, 175, 85), outline=(255, 255, 255, 255), width=8)
    draw.ellipse((40, 20, 90, 70), fill=(250, 200, 60, 255))
    draw.rectangle((110, 25, 150, 65), fill=(255, 255, 255, 255))
    logo.save(root / "logos" / "bug.png")
    toml = """
schema = "pack/1"
name = "test-studio"
version = "1"
[brand]
logo = { file = "logos/bug.png", x = 60, y = 350, w = 180, on_screen = "always" }
"""
    pack = Pack.model_validate(tomllib.loads(toml))
    return PackBundle(root=root.resolve(), pack=pack, style=StyleTargets(targets=style or []))


def _with_logo(src: Path, logo: Path, out: Path, *, x: int, y: int, w: int) -> Path:
    ff.run_ffmpeg(
        [
            "-i",
            str(src),
            "-i",
            str(logo),
            "-filter_complex",
            f"[1:v]scale={w}:-1[l];[0:v][l]overlay={x}:{y}",
            "-c:a",
            "copy",
            *cf.encode_args()[:16],
            str(out),
        ]
    )
    return out


def test_logo_persistent_finds_the_logo_where_the_pack_puts_it(
    seams: list[str], cfg: Config, work: Path
) -> None:
    pack = _pack(work / "pack")
    plain = work / "plain_360.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=360x640:rate=30:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            *cf.encode_args(),
            str(plain),
        ]
    )
    logo = pack.root / "logos" / "bug.png"
    placed = _with_logo(plain, logo, work / "logo_ok.mp4", x=20, y=117, w=60)
    moved = _with_logo(plain, logo, work / "logo_moved.mp4", x=60, y=200, w=60)
    sets = only("logo_persistent", logo_min_share=0.99)
    found = check(run_checks([placed], config=cfg, pack=pack, check_set=sets), "logo_persistent")
    assert found.ok is True, found.detail
    assert found.measured == 1.0
    absent = check(run_checks([plain], config=cfg, pack=pack, check_set=sets), "logo_persistent")
    assert absent.ok is False and absent.measured < 0.2
    off = check(run_checks([moved], config=cfg, pack=pack, check_set=sets), "logo_persistent")
    assert off.ok is False


def test_logo_match_scores_its_own_template_highest() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (120, 160)).astype(np.uint8)
    template = np.zeros((20, 30), dtype=np.uint8)
    template[4:16, 6:24] = 255
    frame[50:70, 40:70] = template
    score, dx, dy = logo_match(frame, template, 38, 47, 6)
    assert score > 0.8 and (dx, dy) == (2, 3)


def test_style_targets_from_a_pack(seams: list[str], cfg: Config, good: Path, work: Path) -> None:
    from cutscene.core.checks import check_set_for

    pack = _pack(
        work / "style_pack",
        style=[
            StyleTarget(name="integrated_lufs", value=-14.0, tolerance=1.0, unit="LUFS", hard=True),
            StyleTarget(name="true_peak_db", value=-1.0, tolerance=0.5, unit="dBTP"),
        ],
    )
    chosen = check_set_for(None, Spec(), pack)
    style_only = chosen.model_copy(
        update={"checks": [e for e in chosen.checks if e.name.startswith("style_")]}
    )
    report = run_checks(good, config=cfg, pack=pack, check_set=style_only)
    lufs = check(report, "style_integrated_lufs")
    assert lufs.ok is True and lufs.layer == "style" and lufs.hard is True
    peak = check(report, "style_true_peak_db")
    assert peak.ok is False and peak.hard is False
    assert report.ok is True


# ---------------------------------------------------------------- brief


def test_brief_checks(seams: list[str], cfg: Config, synth_set: Any, work: Path) -> None:
    doc = cf.talk_edl(captions=[(0.0, 1.0, "Every frame has"), (1.05, 2.1, "a Reciept and")])
    folder = cf.make_render(work / "brief", synth_set.root, doc)
    spec = Spec(
        must_say=["every frame has a receipt", "the music sits under"],
        names_spelled=["Receipt"],
        end_card=True,
        require_report=True,
    )
    names = ("must_say", "names_spelled", "end_card", "report", "renditions_present")
    report = run_checks(folder, config=cfg, spec=spec, check_set=only(*names))
    assert check(report, "must_say").ok is False
    assert check(report, "must_say").measured == "1/2"
    spelled = check(report, "names_spelled")
    assert spelled.ok is False and "Reciept" in spelled.detail
    assert check(report, "end_card").ok is False
    assert check(report, "report").ok is False
    assert check(report, "renditions_present").ok is True
    (folder / "REPORT.md").write_text("Cut on the first word.\n")
    assert check(run_checks(folder, config=cfg, spec=spec, check_set=only("report")), "report").ok


def test_music_under_voice_reads_each_window_at_its_center(tmp_path: Path) -> None:
    """A level value k belongs to the window centered on k * 0.1 s, not 0.2 s later."""
    import wave

    from cutscene.core.checks.content import music_under_voice_db

    rate = 48000
    t = np.arange(int(4.0 * rate)) / rate
    voice = np.where((t >= 2.0) & (t < 2.4), 0.25 * np.sin(2 * np.pi * 300 * t), 0.0)
    music_level = np.where((t >= 1.8) & (t < 2.6), 0.003, 0.5)
    music = music_level * np.sin(2 * np.pi * 110 * t)

    def write(path: Path, x: np.ndarray) -> Path:
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        return path

    diff, hops = music_under_voice_db(
        write(tmp_path / "voice.wav", voice), write(tmp_path / "music.wav", music)
    )
    assert hops >= 3
    assert diff is not None and diff <= -20.0


def test_onset_refinement_keeps_words_inside_continuous_speech(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A region start that belongs to the word before or after is never taken as an onset."""
    from cutscene.core.checks import content

    monkeypatch.setattr(base, "stem_path", lambda ctx, name: tmp_path / "voice.wav")
    monkeypatch.setattr(base, "decode_mono", lambda path: np.zeros(10))
    regions = [(11.867, 11.95), (12.009, 12.2), (12.23, 12.6), (16.26, 16.7)]
    monkeypatch.setattr(base, "speech_regions", lambda samples, rate: regions)
    times = [12.087, 16.024, 12.087]
    floors = [12.087, 16.024, 11.90]  # no pause, no pause, a 0.19 s pause
    ceilings = [12.504, 16.024, 12.504]
    onsets, refined = content._refine_onsets(None, times, floors, ceilings)  # type: ignore[arg-type]
    assert refined
    assert onsets[0] == 12.087  # inside a phrase: the transcript time stands
    assert onsets[1] == 16.024  # the region after belongs to the next word
    assert onsets[2] == 12.009  # after a pause: the region start on the stem


# ---------------------------------------------------------------- the file, the receipt and the folder
#
# Regression tests for the first code review of the core modules (F4, F8, C1 to C5 and the receipt
# filter): each one failed on commit 6ae2b95.


def _clip_like(folder: Path, color: str, *, source: str = "color") -> Path:
    """Replace the folder's mp4 with a clip of the same size and frame count: a solid color or testsrc2."""
    receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
    out = receipt.outputs[0]
    target = folder / out.path
    made = folder / ".replacement.mp4"
    lavfi = (
        f"color={color}:s={out.width}x{out.height}:r=30"
        if source == "color"
        else f"testsrc2=s={out.width}x{out.height}:r=30"
    )
    ff.run_ffmpeg(
        ["-f", "lavfi", "-i", lavfi, "-frames:v", str(out.frames), *cf.encode_args(), str(made)]
    )
    made.replace(target)
    return target


def _receipt_names(folder: Path, target: Path) -> None:
    """Edit the receipt so it records the file now at ``target`` (an attacker who edits both)."""
    import hashlib

    receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
    receipt.outputs[0].sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    receipt.outputs[0].size_bytes = target.stat().st_size
    (folder / "receipt.json").write_text(receipt.to_json())


def _gray_reference(**_: Any) -> Any:
    def ref(receipt: Receipt, rendition: str, out_frame: int, **kw: Any) -> np.ndarray:
        out = next(o for o in receipt.outputs if o.rendition == rendition)
        return np.full((out.height, out.width, 3), 128, dtype=np.uint8)

    return ref


def test_a_replaced_file_fails_provenance_and_edl_matches_render(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    """C3, F8: same frame count, different pictures. edl_matches_render passed it before."""
    folder = copy_render(good, work / "replaced_file")
    _clip_like(folder, "red")
    report = run_checks(folder, config=cfg, check_set=only("provenance", "edl_matches_render"))
    for name in ("provenance", "edl_matches_render"):
        result = check(report, name)
        assert result.ok is False and result.hard is True, (name, result.detail)
        assert "not the one the receipt rendered" in result.detail
    assert report.ok is False


def test_a_static_render_replaced_by_red_fails_on_the_floor(
    seams: list[str], cfg: Config, good: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1: every neighbor of a static picture is the same picture, so only the floor can fail it."""
    monkeypatch.setattr(base, "reference_frame", _gray_reference())
    folder = copy_render(good, work / "static_red")
    _receipt_names(folder, _clip_like(folder, "0x808080"))
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is True, result.detail
    assert result.measured["low_db"] > 30
    base.clear_memos()
    _receipt_names(folder, _clip_like(folder, "red"))
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is False, result.detail
    assert result.measured["low_db"] < 10 and "floor" in result.detail


def test_a_render_with_no_clip_frames_is_compared_segment_by_segment(
    seams: list[str], cfg: Config, good: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2: with no frame the neighbor test can sample, provenance passed on 0 of 0."""
    monkeypatch.setattr(base, "reference_frame", _gray_reference())
    folder = copy_render(good, work / "stills_only")

    def as_stills(body: list[list[str]]) -> list[list[str]]:
        for row in body:
            row[2] = "still"
        return body

    _rewrite_provenance(folder, as_stills)
    _receipt_names(folder, _clip_like(folder, "0x808080"))
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is True, result.detail
    passed, sampled = (int(x) for x in result.measured["neighbor"].split("/"))
    assert sampled >= 3 and passed == sampled
    base.clear_memos()
    _receipt_names(folder, _clip_like(folder, "unused", source="testsrc2"))
    result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
    assert result.ok is False, result.detail
    assert result.measured["neighbor"] != "0/0"


def test_a_receipt_that_names_a_file_elsewhere_finds_nothing(
    seams: list[str], cfg: Config, good: Path, work: Path, tmp_path: Path
) -> None:
    """C4, F4: a copy without its mp4 was graded against another folder's file, or one outside the roots."""
    from cutscene.errors import NotFound

    outside = tmp_path / "outside.mp4"
    ff.run_ffmpeg(
        ["-f", "lavfi", "-i", "color=blue:s=32x48:r=30:d=1", *cf.encode_args(), str(outside)]
    )
    assert not cfg.can_read(outside)
    other = good / "checks_test_9x16.mp4"
    for name, recorded in (
        ("elsewhere_inside", str(other)),
        ("elsewhere_outside", str(outside)),
        ("elsewhere_climb", "../good/checks_test_9x16.mp4"),
    ):
        folder = copy_render(good, work / name)
        (folder / "checks_test_9x16.mp4").unlink()
        receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
        receipt.outputs[0].path = recorded
        (folder / "receipt.json").write_text(receipt.to_json())
        with pytest.raises(NotFound):
            run_checks(folder, config=cfg, check_set=only("size", "edl_matches_render"))


def test_a_linked_video_in_a_checked_folder_is_not_read(
    seams: list[str], cfg: Config, good: Path, work: Path, tmp_path: Path
) -> None:
    """F4: a folder without a receipt listed a link to a file outside the roots and measured it."""
    secret = tmp_path / "private.mp4"
    ff.run_ffmpeg(
        ["-f", "lavfi", "-i", "color=red:s=32x48:r=30:d=0.5", *cf.encode_args(), str(secret)]
    )
    folder = work / "linked_folder"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    shutil.copy(good / "checks_test_9x16.mp4", folder / "mine.mp4")
    (folder / "linked.mp4").symlink_to(secret)
    report = run_checks(folder, config=cfg, check_set=only("size"))
    measured = [(c.rendition, c.measured) for c in report.checks]
    assert measured == [("file1", "180x320")], measured
    (folder / "mine.mp4").unlink()
    from cutscene.errors import NotFound

    with pytest.raises(NotFound) as caught:
        run_checks(folder, config=cfg, check_set=only("size"))
    assert caught.value.details["left_out"] == 1


def test_a_linked_receipt_or_edit_list_is_not_followed(
    seams: list[str], cfg: Config, good: Path, work: Path, tmp_path: Path
) -> None:
    """F4: receipt.json and edl.json were read through links out of the folder."""
    from cutscene.errors import PathRefused

    folder = copy_render(good, work / "linked_receipt")
    moved = tmp_path / "receipt.json"
    shutil.move(folder / "receipt.json", moved)
    (folder / "receipt.json").symlink_to(moved)
    with pytest.raises(PathRefused):
        run_checks(folder, config=cfg, check_set=only("size"))
    folder = copy_render(good, work / "linked_edl")
    moved = tmp_path / "edl.json"
    shutil.move(folder / "edl.json", moved)
    (folder / "edl.json").symlink_to(moved)
    result = check(
        run_checks(folder, config=cfg, check_set=only("edl_matches_render")), "edl_matches_render"
    )
    assert result.ok is None and "not a file inside" in result.detail


def test_an_edit_list_that_was_not_rendered_is_not_graded(
    seams: list[str], cfg: Config, good: Path, work: Path
) -> None:
    """C5: a replaced edl.json made every check that needs the edit list grade an edit never rendered."""
    folder = copy_render(good, work / "other_edit")
    doc = json.loads((folder / "edl.json").read_text())
    doc["captions"]["cues"] = doc["captions"]["cues"][:1]
    (folder / "edl.json").write_text(json.dumps(doc))
    report = run_checks(
        folder, config=cfg, check_set=only("caption_coverage", "edl_matches_render")
    )
    coverage = check(report, "caption_coverage")
    assert coverage.ok is None and "sha256 differs" in coverage.detail
    matches = check(report, "edl_matches_render")
    assert matches.ok is False and matches.hard is True and "sha256 differs" in matches.detail
    assert report.ok is False


def test_an_edited_receipt_grade_is_never_run(
    seams: list[str],
    cfg: Config,
    good: Path,
    work: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receipt filter: look_filters edited to curves=plot=<file> wrote a file outside the output root."""
    calls: list[int] = []
    real = base.reference_frame

    def spy(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(base, "reference_frame", spy)
    victim = tmp_path / "injected.plt"
    for name, transform in (
        ("plot_filter", {"look": None, "look_filters": [f"curves=plot={victim}"]}),
        ("plot_matrix", {"matrix": f"bt709:plot={victim}"}),
    ):
        folder = copy_render(good, work / name)
        receipt = Receipt.from_json((folder / "receipt.json").read_bytes())
        leaf = {
            "kind": "clip",
            "file": "clips/talk.mp4",
            "size": [180, 320],
            "crop": [0, 0, 180, 320],
            "fps": "30/1",
            "matrix": "bt709",
            "range": "tv",
        }
        leaf.update(transform)
        receipt.transforms = {"t0000000": leaf}
        (folder / "receipt.json").write_text(receipt.to_json())
        result = check(run_checks(folder, config=cfg, check_set=only("provenance")), "provenance")
        assert result.ok is False and result.hard is True, result.detail
        assert "cannot be trusted" in result.detail
    assert not calls and not victim.exists()


def test_a_report_written_through_a_link_is_refused(
    seams: list[str], cfg: Config, good: Path, work: Path, tmp_path: Path
) -> None:
    """checks.json is never written through a link planted at its name; it goes under the output root."""
    from cutscene.core.checks import report_path

    folder = copy_render(good, work / "linked_report")
    victim = tmp_path / "victim.json"
    victim.write_text("keep")
    (folder / "checks.json").unlink(missing_ok=True)
    (folder / "checks.json").symlink_to(victim)
    run_checks(folder, config=cfg, check_set=only("size"))
    assert victim.read_text() == "keep"
    assert (folder / "checks.json").is_symlink()
    written = report_path(folder, cfg)
    assert written.parent.parent.name == "checks" and written.is_file()


def test_a_linked_report_md_is_not_read(
    seams: list[str], cfg: Config, good: Path, work: Path, tmp_path: Path
) -> None:
    """REPORT.md is read only when it is a file inside the render's folder."""
    folder = copy_render(good, work / "linked_report_md")
    secret = tmp_path / "REPORT.md"
    secret.write_text("words from outside the roots\n")
    (folder / "REPORT.md").unlink(missing_ok=True)
    (folder / "REPORT.md").symlink_to(secret)
    spec = Spec(require_report=True)
    result = check(run_checks(folder, config=cfg, spec=spec, check_set=only("report")), "report")
    assert result.ok is False and result.measured is None


def test_each_problem_in_the_tool_result_fits_its_budget() -> None:
    """Section 2: each problem adds at most 80 tokens, however long the check's detail or value."""
    from cutscene.core.checks import problems_of
    from cutscene.schemas.checks import CheckReport, CheckResult
    from cutscene.tokens import json_tokens

    long = CheckResult(
        name="provenance",
        version=1,
        layer="content",
        ok=False,
        hard=True,
        rendition="master",
        measured={"rows": list(range(400))},
        wanted="x" * 2000,
        detail="Provenance disagrees with the file: " + "a very long reason; " * 200,
    )
    skipped = long.model_copy(update={"ok": None, "skipped": "s" * 3000, "detail": "s" * 3000})
    reason = "the stems could not be read because " * 80
    names = [
        "cuts_between_words",
        "caption_coverage",
        "caption_sync",
        "caption_layout",
        "cuts_on_beat",
        "end_card",
        "music_under_voice",
        "joins_clean",
    ]
    folded = [
        long.model_copy(
            update={"name": n, "ok": None, "hard": False, "skipped": reason, "detail": reason}
        )
        for n in names
    ]
    report = CheckReport(
        check_set="test@1",
        check_set_sha256="0" * 64,
        out_dir=".",
        ok=False,
        passed=0,
        failed=1,
        skipped=1 + len(folded),
        total=2 + len(folded),
        checks=[long, skipped, *folded],
    )
    problems = problems_of(report)
    assert len(problems) == 3
    for problem in problems:
        assert json_tokens(problem.model_dump(mode="json", exclude_defaults=True)) <= 80
    assert "whole in checks.json" in problems[0].detail
    assert "more listed in checks.json" in problems[2].detail

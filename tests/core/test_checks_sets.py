"""Check sets, the registry of checks, and how run_checks reports checks that crash or cannot run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cutscene.config import explicit_config
from cutscene.core import checks
from cutscene.core.checks import (
    CHECKS,
    check_set_for,
    house_check_set,
    inherit_check_set,
    load_check_set,
    style_entries,
    to_outcomes,
)
from cutscene.core.checks import base as checks_base
from cutscene.core.checks import sets as sets_mod
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.checks import CHECK_NAMES, CheckReport, CheckResult
from cutscene.schemas.pack import STYLE_TARGETS, Pack, PackBundle, StyleTarget, StyleTargets
from cutscene.schemas.task import CheckSet, CheckSetEntry, Spec, Task, check_set_sha256

SPEECH = {
    "speech_at_start",
    "cuts_between_words",
    "caption_coverage",
    "caption_sync",
    "caption_layout",
}
BEAT = {"cuts_on_beat"}


def names(check_set: CheckSet) -> set[str]:
    return {e.name for e in check_set.checks}


def talking_head_task(**extra: Any) -> Task:
    return Task(
        id="intro_talking_head",
        title="A talking head",
        spec=Spec(format="talking_head"),
        canary="canary",
        **extra,
    )


def test_checks_has_an_entry_for_every_check_name() -> None:
    assert set(CHECK_NAMES) <= set(CHECKS)
    for name, layer in CHECK_NAMES.items():
        assert CHECKS[name].layer == layer
        assert CHECKS[name].version >= 1
    for target in STYLE_TARGETS:
        assert CHECKS[f"style_{target}"].layer == "style"


def test_house_set_follows_the_format() -> None:
    talk = names(house_check_set(Spec(format="talking_head")))
    lineup = names(house_check_set(Spec(format="lineup")))
    assert SPEECH <= talk and "music_under_voice" in talk
    assert not (BEAT & talk)
    assert BEAT <= lineup
    assert not (SPEECH & lineup)
    for always in (
        "container",
        "loudness",
        "true_peak",
        "no_clipping",
        "provenance",
        "renditions_present",
    ):
        assert always in talk and always in lineup


def test_a_check_whose_spec_field_is_none_is_left_out() -> None:
    free = names(house_check_set(Spec()))
    for name in (
        "speech_at_start",
        "cuts_on_beat",
        "logo_persistent",
        "duration",
        "must_say",
        "end_card",
        "report",
    ):
        assert name not in free
    spec = Spec(
        speech_at_start_max_s=0.3,
        duration_min_s=20.0,
        must_say=["hello"],
        end_card=True,
        require_report=True,
        logo_min_share=0.9,
    )
    on = names(house_check_set(spec))
    assert {
        "speech_at_start",
        "duration",
        "must_say",
        "end_card",
        "report",
        "logo_persistent",
    } <= on


def test_a_spec_value_wins_over_the_house_default() -> None:
    default = house_check_set(Spec(format="talking_head")).entry("speech_at_start")
    assert default is not None and default.params == {"speech_at_start_max_s": 0.15}
    given = house_check_set(Spec(format="talking_head", speech_at_start_max_s=0.3)).entry(
        "speech_at_start"
    )
    assert given is not None and given.params == {}


def test_set_files_load_and_unknown_labels_are_not_found() -> None:
    house = load_check_set("house@1")
    assert house.label == "house@1"
    assert [e.name for e in house.checks] == [n for n in CHECK_NAMES]
    social = load_check_set("social@1")
    assert social.origin == "fork"
    assert social.entry("caption_layout").params == {"max_chars_per_line": 45}  # type: ignore[union-attr]
    assert social.entry("no_freeze").params == {"max_freeze_s": 3.0}  # type: ignore[union-attr]
    assert social.entry("no_black").params == {"max_black_s": 0.8}  # type: ignore[union-attr]
    assert social.entry("cuts_between_words").params == {"word_edge_clearance_s": 0.05}  # type: ignore[union-attr]
    assert social.entry("loudness").params["lufs"] == -14.0  # type: ignore[union-attr]
    assert social.entry("true_peak").params == {"true_peak_max_db": -1.0}  # type: ignore[union-attr]
    with pytest.raises(NotFound) as info:
        load_check_set("house@9")
    assert "house@1" in (info.value.fix or "")


def test_the_set_hash_moves_with_its_thresholds() -> None:
    spec = Spec(format="talking_head")
    a = check_set_sha256(house_check_set(spec), spec)
    b = check_set_sha256(house_check_set(spec), spec.model_copy(update={"lufs": -16.0}))
    assert a != b
    assert a == check_set_sha256(house_check_set(spec), spec)


# ---------------------------------------------------------------- revisions


def test_a_revision_that_drops_loudness_is_refused() -> None:
    spec = Spec(format="talking_head")
    base_set = house_check_set(spec)
    dropped = base_set.model_copy(
        update={"checks": [e for e in base_set.checks if e.name != "loudness"]}
    )
    with pytest.raises(InvalidInput) as info:
        inherit_check_set(base_set, spec, dropped, spec)
    assert info.value.code == "check_set_loosened"
    assert "drops loudness" in info.value.message


def test_a_revision_may_add_checks_but_not_loosen_them() -> None:
    spec = Spec(format="talking_head")
    base_set = house_check_set(spec)
    added = base_set.model_copy(
        update={"checks": [*base_set.checks, CheckSetEntry(name="end_card")]}
    )
    assert inherit_check_set(base_set, spec, added, spec) is added
    assert inherit_check_set(base_set, spec, None, spec) is base_set
    with pytest.raises(InvalidInput):
        inherit_check_set(base_set, spec, None, spec.model_copy(update={"lufs_tolerance": 2.0}))
    soft = base_set.model_copy(
        update={
            "checks": [
                e.model_copy(update={"hard": False}) if e.name == "true_peak" else e
                for e in base_set.checks
            ]
        }
    )
    with pytest.raises(InvalidInput):
        inherit_check_set(base_set, spec, soft, spec)
    tighter = spec.model_copy(update={"max_black_s": 0.2})
    assert inherit_check_set(base_set, spec, None, tighter) is base_set


def test_check_set_for_a_revision_task_reads_its_base_task(monkeypatch: pytest.MonkeyPatch) -> None:
    base_task = talking_head_task()
    monkeypatch.setattr(sets_mod.task_schema, "find_task", lambda task_id: Path(task_id))
    monkeypatch.setattr(sets_mod.task_schema, "load_task", lambda folder: base_task)
    spec = Spec(format="talking_head")
    full = house_check_set(spec)
    revision = Task(
        id="revision",
        title="Revise the talking head",
        spec=spec,
        base="intro_talking_head",
        canary="canary",
        check_set=full.model_copy(
            update={"checks": [e for e in full.checks if e.name != "loudness"]}
        ),
    )
    with pytest.raises(InvalidInput) as info:
        check_set_for(revision, spec)
    assert info.value.code == "check_set_loosened"
    inherited = check_set_for(revision.model_copy(update={"check_set": None}), spec)
    assert names(inherited) == names(full)


# ---------------------------------------------------------------- packs


def _bundle(tmp_path: Path, targets: list[StyleTarget]) -> PackBundle:
    pack = Pack.model_validate(
        {
            "schema": "pack/1",
            "name": "test-studio",
            "version": "1",
            "brand": {"logo": {"file": "logos/bug.png", "x": 60, "y": 350, "w": 180}},
        }
    )
    return PackBundle(root=tmp_path, pack=pack, style=StyleTargets(targets=targets))


def test_style_entries_pin_each_target(tmp_path: Path) -> None:
    bundle = _bundle(
        tmp_path,
        [
            StyleTarget(name="shot_length_median_s", value=2.4, tolerance=0.8, unit="seconds", n=3),
            StyleTarget(
                name="cuts_per_minute", value=20, tolerance=5, unit="cuts per minute", hard=True
            ),
            StyleTarget(name="house_specific_thing", value=1, tolerance=1, unit="count"),
        ],
    )
    entries = style_entries(bundle)
    assert [e.name for e in entries] == ["style_shot_length_median_s", "style_cuts_per_minute"]
    assert entries[0].params == {"target": 2.4, "tolerance": 0.8, "unit": "seconds", "n": 3}
    assert entries[0].hard is False and entries[1].hard is True
    chosen = check_set_for(None, Spec(format="talking_head"), bundle)
    assert {"style_shot_length_median_s", "style_cuts_per_minute", "logo_persistent"} <= names(
        chosen
    )
    assert chosen.label == "house@1"
    logo = chosen.entry("logo_persistent")
    assert logo is not None and logo.params == {"logo_min_share": 0.99}


# ---------------------------------------------------------------- the runner


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    from cutscene.core import ffmpeg as ff

    path = tmp_path / "feet" / "clip.mp4"
    path.parent.mkdir()
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x160:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ]
    )
    return path


@pytest.mark.needs_ffmpeg
def test_a_crashing_check_fails_and_the_others_still_run(
    clip: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = explicit_config([clip.parent], tmp_path / "out", base_dir=tmp_path, env={})

    def boom(ctx: Any, entry: Any) -> list[CheckResult]:
        raise ZeroDivisionError("broken")

    info = CHECKS["fps"]
    monkeypatch.setitem(CHECKS, "fps", info.__class__(**{**info.__dict__, "fn": boom}))
    chosen = CheckSet(
        name="test",
        checks=[
            CheckSetEntry(name="fps"),
            CheckSetEntry(name="container"),
            CheckSetEntry(name="nonsense_check"),
        ],
    )
    report = checks.run_checks([clip], config=config, check_set=chosen)
    got = {c.name: c for c in report.checks}
    assert got["fps"].ok is False and got["fps"].detail == "check crashed: ZeroDivisionError"
    assert got["container"].ok is True
    assert got["nonsense_check"].ok is None and got["nonsense_check"].hard is True
    assert report.ok is False
    assert report.total == 3 and report.passed == 1 and report.failed == 1 and report.skipped == 1


@pytest.mark.needs_ffmpeg
def test_a_pinned_version_this_build_lacks_is_skipped(clip: Path, tmp_path: Path) -> None:
    config = explicit_config([clip.parent], tmp_path / "out", base_dir=tmp_path, env={})
    chosen = CheckSet(name="test", checks=[CheckSetEntry(name="fps", version=2)])
    report = checks.run_checks([clip], config=config, check_set=chosen, write=False)
    assert report.checks[0].ok is None and "version 2" in (report.checks[0].skipped or "")
    assert not (tmp_path / "out").exists()


@pytest.mark.needs_ffmpeg
def test_a_cancelled_run_stops(clip: Path, tmp_path: Path) -> None:
    from cutscene.errors import Cancelled

    config = explicit_config([clip.parent], tmp_path / "out", base_dir=tmp_path, env={})
    with pytest.raises(Cancelled):
        checks.run_checks([clip], config=config, cancelled=lambda: True)


def test_to_outcomes_keeps_what_a_run_record_needs() -> None:
    report = CheckReport(
        check_set="house@1",
        out_dir="out",
        ok=False,
        passed=1,
        failed=1,
        skipped=0,
        total=2,
        checks=[
            CheckResult(name="loudness", layer="delivery", ok=True, rendition="9x16"),
            CheckResult(name="style_cuts_per_minute", layer="style", ok=False, hard=False),
        ],
    )
    outcomes = to_outcomes(report)
    assert [(o.name, o.ok, o.hard, o.rendition) for o in outcomes] == [
        ("loudness", True, True, "9x16"),
        ("style_cuts_per_minute", False, False, None),
    ]


def test_threshold_prefers_entry_params() -> None:
    ctx = checks_base.CheckContext(
        config=explicit_config([], None, env={}),
        out_dir=None,
        files={},
        spec=Spec(max_black_s=0.5),
        receipt=None,
        edl=None,
        pack=None,
        media={},
        transcripts={},
        task=None,
    )
    assert checks_base.threshold(ctx, CheckSetEntry(name="no_black"), "max_black_s") == 0.5
    assert (
        checks_base.threshold(
            ctx, CheckSetEntry(name="no_black", params={"max_black_s": 0.8}), "max_black_s"
        )
        == 0.8
    )


def test_soft_skips_with_one_reason_fold_into_one_problem() -> None:
    from cutscene.core.checks import problems_of

    reason = checks_base.NO_RECEIPT
    report = CheckReport(
        check_set="house@1",
        out_dir="out",
        ok=False,
        passed=0,
        failed=1,
        skipped=4,
        total=5,
        checks=[
            CheckResult(name="provenance", layer="content", ok=None, hard=False, skipped=reason),
            CheckResult(name="joins_clean", layer="content", ok=None, hard=False, skipped=reason),
            CheckResult(name="loudness", layer="delivery", ok=False, detail="too quiet"),
            CheckResult(
                name="caption_sync", layer="content", ok=None, hard=True, skipped="no engine"
            ),
            CheckResult(name="report", layer="brief", ok=None, hard=False, skipped="other reason"),
        ],
    )
    problems = problems_of(report)
    assert [p.name for p in problems] == ["loudness", "caption_sync", "provenance", "report"]
    folded = problems[2]
    assert (
        folded.skipped
        and folded.soft
        and "2 checks skipped: provenance, joins_clean" in folded.detail
    )


def test_a_long_fold_lists_a_few_names_and_stays_within_80_tokens() -> None:
    from cutscene.core.checks import FOLD_NAMES, problems_of
    from cutscene.schemas.pack import STYLE_TARGETS
    from cutscene.tokens import json_tokens

    reason = checks_base.NO_RECEIPT
    names = ["provenance", "joins_clean", "edl_matches_render"] + [
        f"style_{t}" for t in sorted(STYLE_TARGETS)
    ]
    checks = [
        CheckResult(name=n, layer="content", ok=None, hard=False, skipped=reason) for n in names
    ]
    report = CheckReport(
        check_set="house@1",
        out_dir="out",
        ok=True,
        passed=0,
        failed=0,
        skipped=len(checks),
        total=len(checks),
        checks=checks,
    )
    (folded,) = problems_of(report)
    assert f"{len(names)} checks skipped" in folded.detail
    listed = folded.detail.split("checks skipped: ", 1)[1].split(" and ")[0].split(", ")
    assert 3 <= len(listed) <= FOLD_NAMES and listed == names[: len(listed)]
    assert f"and {len(names) - len(listed)} more listed in checks.json" in folded.detail
    assert checks_base.NO_RECEIPT in folded.detail
    assert json_tokens(folded.to_json_dict()) <= 80

"""Companion models: results/1 and token counts, cost, pack/1, post/1, notes/1 and check sets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cutscene.config import explicit_config
from cutscene.errors import InvalidInput, NotFound, PathRefused
from cutscene.schemas import cost, notes, pack, post, results, task, transcript
from cutscene.schemas.base import Model, pointer
from cutscene.schemas.media import MediaInfo, MediaReport

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

SHA = "5be1c2d39a7f4e6b8c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"

# ---------------------------------------------------------------- tokens


def test_token_total_is_filled_from_the_parts() -> None:
    # The worked example of DESIGN.md section 10.2.
    t = cost.TokenCounts(
        input=256,
        cache_read=34_520_454,
        cache_write=435_237,
        cache_write_short=435_237,
        cache_write_long=0,
        output=176_597,
    )
    assert t.total == 35_132_544
    assert t.total_input == 34_955_947
    assert t.uncached == 612_090
    assert t.cache_read_share == pytest.approx(0.98754, abs=1e-5)
    assert json.loads(t.to_json())["total"] == 35_132_544


def test_token_total_must_agree_with_the_parts() -> None:
    assert cost.TokenCounts(total=30, input=10, output=20).total == 30
    with pytest.raises(ValidationError):
        cost.TokenCounts(total=31, input=10, output=20)
    with pytest.raises(ValidationError):
        cost.TokenCounts(cache_write=10, cache_write_short=4, cache_write_long=4)


def test_reasoning_counts_once() -> None:
    inside = cost.TokenCounts(input=10, output=100, reasoning=40, reasoning_in_output=True)
    outside = cost.TokenCounts(input=10, output=100, reasoning=40, reasoning_in_output=False)
    unknown = cost.TokenCounts(input=10, output=100, reasoning=40)
    assert (inside.total, outside.total, unknown.total) == (110, 150, 110)


def test_token_sums() -> None:
    a = cost.TokenCounts(input=1, cache_read=10, cache_write=4, cache_write_short=4, output=2)
    b = cost.TokenCounts(input=2, cache_read=20, output=3, image=5)
    both = a.plus(b)
    assert (both.input, both.cache_read, both.cache_write, both.output) == (3, 30, 4, 5)
    assert (both.cache_write_short, both.cache_write_long, both.image) == (4, None, 5)
    assert both.total == a.total + b.total
    assert cost.TokenCounts.sum([a, b, b]).total == a.total + 2 * b.total
    assert cost.TokenCounts.sum([]).total == 0
    x = cost.TokenCounts(output=5, reasoning=2, reasoning_in_output=True)
    y = cost.TokenCounts(output=5, reasoning=2, reasoning_in_output=False)
    with pytest.raises(ValueError):
        x.plus(y)


def test_price_snapshot_lookup() -> None:
    snap = cost.PriceSnapshot(
        id="2026-11-23",
        models=[
            cost.ModelPrice(
                id="model-a",
                name="Model A",
                provider="example",
                aliases=["a-latest"],
                input=2.0,
                cache_read=0.1,
                cache_write_short=2.5,
                cache_write_long=4.0,
                cache_lifetimes=("5m", "1h"),
                output=10.0,
                long_context=cost.LongContextTier(threshold_tokens=272000, input=4.0, output=15.0),
                source_url="https://example.com/pricing",
                read_on="2026-11-24",
            )
        ],
    )
    assert snap.find("MODEL-A") is snap.find("a-latest")
    assert snap.find("model-b") is None
    again = cost.PriceSnapshot.from_json(snap.to_json())
    assert again.models[0].long_context.threshold_tokens == 272000  # type: ignore[union-attr]
    with pytest.raises(ValidationError):
        cost.PriceSnapshot(id="Nov 23", models=[])


def test_estimate_shapes() -> None:
    est = cost.Estimate(
        basis="reference_range",
        label="range from 3 reference jobs (min, max), not a forecast",
        runs=3,
        total_tokens=cost.Range(low=35.2e6, high=235.4e6),
        minutes=cost.Range(low=20, high=90),
        price_snapshot="2026-11-23",
    )
    assert est.p90 is None and est.list_usd is None
    with pytest.raises(ValidationError):
        cost.P90(total_tokens=1, minutes=1, coverage=0.9, n=19)
    assert "model" not in cost.Estimate.model_fields, "an estimate does not repeat its input"


# ---------------------------------------------------------------- results/1


def _record(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": "results/1",
        "run_id": "intro-model_a-guided-r1-a1",
        "suite": "launch",
        "task": "talking_head",
        "task_version": 1,
        "model": "model-a",
        "harness": "claude-code",
        "variant": "guided",
        "rep": 1,
        "started_utc": "2026-11-24T04:00:00Z",
        "ended_utc": "2026-11-24T04:48:12Z",
        "wall_minutes": 48.2,
        "outcome": "finished",
        "tokens": {"input": 256, "cache_read": 34520454, "cache_write": 435237, "output": 176597},
    }
    base.update(kw)
    return base


def test_run_record_carries_tokens_beside_dollars() -> None:
    rec = results.RunRecord.model_validate(
        _record(list_usd=12.61, cli_usd=12.58, price_snapshot="2026-11-23", billing="plan")
    )
    assert rec.tokens.total == 35_132_544
    data = json.loads(rec.to_json())
    assert data["tokens"]["total"] == 35_132_544
    assert data["list_usd"] == 12.61
    assert "plan_share_pct" not in data  # empty unless a CLI reports the window
    assert results.RunRecord.from_json(rec.to_json()) == rec


def test_run_record_profile_defaults_to_quality_max() -> None:
    from cutscene.schemas import cost

    rec = results.RunRecord.model_validate(_record())
    assert rec.profile == cost.DEFAULT_PROFILE == "quality_max"
    assert set(cost.PROFILES) == {"quality_max", "token_min", "token_max"}
    assert results.RunRecord.model_validate(_record(profile="token_min")).profile == "token_min"
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(profile="cheap"))
    features = cost.EstimateFeatures(profile="token_max")
    assert features.profile == "token_max"


def test_run_record_one_line_per_record() -> None:
    rec = results.RunRecord.model_validate(_record())
    line = rec.to_json(indent=None)
    assert "\n" not in line and json.loads(line)["schema"] == "results/1"


def test_outcome_and_cap_must_agree() -> None:
    assert results.RunRecord.model_validate(_record(outcome="timeout", capped_by="time"))
    assert results.RunRecord.model_validate(_record(outcome="turn_limit", capped_by="turns"))
    for outcome, capped in (("timeout", "none"), ("finished", "time"), ("turn_limit", "time")):
        with pytest.raises(ValidationError):
            results.RunRecord.model_validate(_record(outcome=outcome, capped_by=capped))


def test_outage_attempts_are_never_scored() -> None:
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(outcome="aborted_outage"))
    rec = results.RunRecord.model_validate(
        _record(outcome="aborted_outage", scored=False, outage_kind="usage_limit")
    )
    assert rec.passed is False


def test_passed_needs_a_finished_scored_run_with_hard_checks_ok() -> None:
    assert results.RunRecord.model_validate(_record(hard_ok=True)).passed is True
    assert results.RunRecord.model_validate(_record(hard_ok=False)).passed is False
    assert results.RunRecord.model_validate(_record()).passed is False
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(checks_passed=3, checks_total=2))


def test_run_record_rejects_unknown_keys_and_variants() -> None:
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(cost_usd=1.0))
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(variant="freestyle"))
    assert results.RunRecord.model_validate(_record(variant="raw", rendered_by="agent"))


def test_check_set_ref_and_review_fields() -> None:
    rec = results.RunRecord.model_validate(
        _record(
            check_set={"name": "social", "version": 2, "sha256": SHA, "origin": "fork"},
            reviews=[
                {
                    "judge": "judge_a",
                    "blind_code": "K7QD",
                    "would_post": False,
                    "reason_in_brief": True,
                    "cli_guess": "codex",
                    "export_sha256": SHA,
                }
            ],
            handed={"tool_calls": 31, "result_tokens": 18400, "image_tokens": 7374, "sheets": 6},
            load={"concurrent_runs": 2, "load_avg_1m_start": 3.1, "load_avg_1m": [3.1, 6.4]},
            limits={"minutes": 60.0},
        )
    )
    assert rec.check_set is not None and rec.check_set.label == "social@2"
    assert rec.reviews[0].reason_in_brief is True
    assert rec.handed is not None and rec.handed.result_tokens == 18400
    assert rec.limits.usd is None and rec.limits.turns is None


# ---------------------------------------------------------------- check sets and tasks


def test_check_set_hash_is_stable_and_sensitive() -> None:
    spec = task.Spec(format="talking_head", speech_at_start_max_s=0.15)
    house = task.CheckSet(
        name="house",
        checks=[task.CheckSetEntry(name="loudness"), task.CheckSetEntry(name="true_peak")],
    )
    first = task.check_set_sha256(house, spec)
    assert first == task.check_set_sha256(house.model_copy(deep=True), spec.model_copy())
    assert len(first) == 64
    looser = spec.model_copy(update={"lufs_tolerance": 2.0})
    assert task.check_set_sha256(house, looser) != first
    fewer = house.model_copy(update={"checks": house.checks[:1]})
    assert task.check_set_sha256(fewer, spec) != first
    assert house.label == "house@1"
    assert house.entry("true_peak") is not None and house.entry("nope") is None


def test_house_defaults_match_the_design() -> None:
    spec = task.Spec()
    assert (spec.lufs, spec.lufs_tolerance, spec.true_peak_max_db) == (-14.0, 1.0, -1.0)
    assert (spec.max_black_s, spec.max_freeze_s) == (0.5, 1.5)
    assert (spec.beat_tolerance_s, spec.word_edge_clearance_s, spec.caption_sync_max_s) == (
        0.07,
        0.03,
        0.1,
    )
    assert spec.min_real_fps == 23.976
    limits = task.Limits()
    assert (limits.minutes, limits.turns, limits.usd) == (60.0, None, None)
    assert task.FAMILIES["talking_head"] == "talking_head"
    assert task.FAMILIES["lineup"] == "aesthetic"


# ---------------------------------------------------------------- pack/1

DESIGN_PACK_TOML = """
schema = "pack/1"
name = "example-studio"
version = "2026.11.23"

[brand]
colors = { accent = "#F2C14E", ink = "#FFFFFF", ground = "#000000" }
fonts = { caption = "fonts/Inter-SemiBold.ttf" }
logo = { file = "logos/bug.png", x = 60, y = 350, w = 180, on_screen = "always" }
safe_area = { top = 220, bottom = 1500 }

[captions]
size_px = 46
center_y = 1350
max_chars_per_line = 30
max_lines = 2
case = "sentence"
emphasis = { color = "accent", max_per_cue = 1 }

[audio]
lufs = -14.0
true_peak_db = -1.0
music_under_voice_db = 12
voice_highpass_hz = 80

[edit]
open_on_first_word = true
jump_cut_punch_in = [1.08, 1.12]
"""


def test_the_design_documents_pack_toml_loads() -> None:
    p = pack.Pack.model_validate(tomllib.loads(DESIGN_PACK_TOML))
    assert p.label == "example-studio@2026.11.23"
    assert p.brand.logo is not None and (p.brand.logo.x, p.brand.logo.w) == (60, 180)
    assert p.captions.max_chars_per_line == 30
    assert p.edit.jump_cut_punch_in == (1.08, 1.12)
    assert p.canvas.width == 1080
    with pytest.raises(ValidationError):
        pack.Pack.model_validate({**tomllib.loads(DESIGN_PACK_TOML), "colour": "x"})


def _bundle(root: Path) -> pack.PackBundle:
    (root / "logos").mkdir(parents=True)
    (root / "logos" / "bug.png").write_bytes(b"png")
    return pack.PackBundle(
        root=root,
        pack=pack.Pack.model_validate(tomllib.loads(DESIGN_PACK_TOML)),
        assets=[
            pack.AssetEntry(
                path="logos/bug.png", sha256=SHA, role="logo", license="CC0-1.0", source="drawn"
            )
        ],
    )


def test_pack_bundle_resolves_inside_the_pack_only(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "packs" / "example-studio")
    assert bundle.resolve("pack:logos/bug.png") == (bundle.root / "logos" / "bug.png").resolve()
    assert bundle.asset("./logos/bug.png") is not None
    assert bundle.asset("logos/other.png") is None
    assert bundle.color("accent") == "#F2C14E" and bundle.color("#112233") == "#112233"
    assert bundle.scale_for(360) == pytest.approx(1 / 3)
    with pytest.raises(NotFound):
        bundle.resolve("pack:logos/missing.png")
    for bad in ("pack:../../secret.txt", "pack:/etc/passwd", "pack:"):
        with pytest.raises(PathRefused):
            bundle.resolve(bad)
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    (bundle.root / "link.txt").symlink_to(outside)
    with pytest.raises(PathRefused):
        bundle.resolve("pack:link.txt")


def test_resolve_asset_is_the_one_door_for_files(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "packs" / "example-studio")
    footage = tmp_path / "footage"
    footage.mkdir()
    (footage / "a.mov").write_bytes(b"x")
    config = explicit_config([footage], tmp_path / "out", base_dir=tmp_path, env={})
    assert pack.resolve_asset("footage/a.mov", config, bundle) == (footage / "a.mov").resolve()
    assert pack.resolve_asset("pack:logos/bug.png", config, bundle).name == "bug.png"
    with pytest.raises(InvalidInput) as err:
        pack.resolve_asset("pack:logos/bug.png", config, None)
    assert err.value.code == "pack_missing"
    with pytest.raises(PathRefused):
        pack.resolve_asset(str(tmp_path / "packs" / "example-studio" / "logos" / "bug.png"), config)
    with pytest.raises(NotFound):
        pack.resolve_asset("footage/missing.mov", config, bundle)


def test_style_targets_and_known_names() -> None:
    style = pack.StyleTargets(
        targets=[
            pack.StyleTarget(
                name="shot_length_median_s", value=2.4, tolerance=0.8, unit="seconds", n=3
            )
        ]
    )
    assert style.get("shot_length_median_s") is not None and style.get("nope") is None
    assert pack.STYLE_TARGETS["integrated_lufs"] == "LUFS"
    assert json.loads(style.to_json())["schema"] == "style/1"


# ---------------------------------------------------------------- post/1 and notes/1


def test_post_example(repo_root: Path) -> None:
    data = json.loads((repo_root / "examples" / "post" / "carousel.json").read_text())
    p = post.Post.model_validate(data)
    assert p.cover_slide().id == "s1"
    assert [s.id for s in p.slides] == ["s1", "s2", "s3"]
    assert all(s.alt for s in p.slides)
    assert all(v % 2 == 0 for s in p.slides for v in (s.crop or ()))
    with pytest.raises(KeyError):
        p.slide("s9")
    data["slides"][0]["crop"] = [1, 0, 511, 640]
    with pytest.raises(ValidationError):
        post.Post.model_validate(data)


def test_notes_example_and_rules(repo_root: Path) -> None:
    data = json.loads((repo_root / "examples" / "notes" / "revision.json").read_text())
    n = notes.Notes.model_validate(data)
    assert [x.fix for x in n.notes] == ["trim_end", "caption_text", "music", "reframe"]
    assert n.answer_for("n1") is None
    assert set(notes.FIX_TYPES) >= {x.fix for x in n.notes}
    for bad in (
        {"id": "n1", "fix": "remove", "text": "no target"},
        {"id": "n1", "from": 1.0, "fix": "remove", "text": "half a range"},
        {"id": "n1", "from": 2.0, "to": 1.0, "fix": "remove", "text": "backwards"},
        {"id": "n1", "segment": "v1", "fix": "delete", "text": "unknown fix type"},
    ):
        with pytest.raises(ValidationError):
            notes.Note.model_validate(bad)
    answered = notes.Notes.model_validate(
        {
            **data,
            "answers": [{"note": "n1", "status": "done", "text": "Trimmed.", "changed": ["v1"]}],
        }
    )
    assert answered.answer_for("n1").status == "done"  # type: ignore[union-attr]


# ---------------------------------------------------------------- small shared pieces


def test_pointer_escapes() -> None:
    assert pointer("video", 2, "crop") == "/video/2/crop"
    assert pointer("a/b", "c~d") == "/a~1b/c~0d"
    assert pointer() == ""


def test_models_reject_nan_and_write_aliases() -> None:
    class Sample(Model):
        from_: float = 0.0

    with pytest.raises(ValidationError):
        Sample(from_=float("inf"))


def test_media_report_and_optional_hash() -> None:
    info = MediaInfo(path="a.mov", kind="video", size_bytes=10, container="mov")
    assert info.sha256 is None
    report = MediaReport(files=[info])
    assert json.loads(report.to_json())["schema"] == "media/1"


def test_transcript_index_and_timing() -> None:
    t = transcript.Transcript(source="a.mov", engine="fixture", duration_s=1.0)
    assert t.timing == "asr"
    index = transcript.TranscriptIndex(
        engine="fixture",
        packed="out/.cache/transcribe/x.txt",
        files=[
            transcript.TranscriptEntry(path="a.mov", transcript="t.json", words=3, duration_s=1.0)
        ],
    )
    assert json.loads(index.to_json())["schema"] == "transcripts/1"


# ---------------------------------------------------------------- task folders, spec references, ledgers

TASK_TOML = """
schema = "task/1"
version = 2
title = "Talking head: one answer, captions, a music bed"
family = "talking_head"
set = "synthetic"
pack = "example-studio"
canary = "CANARY-LINE"
expert_time_estimate_min = 45

[limits]
minutes = 75

[spec]
format = "talking_head"
duration_min_s = 5.0
duration_max_s = 8.0
speech_at_start_max_s = 0.15

[[spec.renditions]]
id = "9x16"
width = 360
height = 640

[[rubric]]
id = "hook"
label = "The first 2 seconds earn the stop"
"""

CHECKS_TOML = """
must_fail = ["speech_at_start", "caption_coverage"]

[spec]
duration_max_s = 7.0
must_say = ["every frame has a receipt"]
end_card = true

[check_set]
name = "house"
version = 3

[[check_set.checks]]
name = "loudness"

[[check_set.checks]]
name = "speech_at_start"
params = { max_s = 0.15 }
"""


def _task_folder(tmp_path: Path, checks: str | None = CHECKS_TOML) -> Path:
    folder = tmp_path / "tasks" / "talking_head"
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text(TASK_TOML, encoding="utf-8")
    if checks is not None:
        (folder / "checks.toml").write_text(checks, encoding="utf-8")
    return folder


def test_load_task_merges_checks_toml(tmp_path: Path) -> None:
    loaded = task.load_task(_task_folder(tmp_path))
    assert (loaded.id, loaded.version, loaded.family) == ("talking_head", 2, "talking_head")
    assert loaded.spec.duration_min_s == 5.0
    assert loaded.spec.duration_max_s == 7.0  # checks.toml overrides task.toml
    assert loaded.spec.end_card is True and loaded.spec.must_say == ["every frame has a receipt"]
    assert loaded.check_set is not None and loaded.check_set.label == "house@3"
    assert loaded.check_set.entry("speech_at_start").params == {"max_s": 0.15}  # type: ignore[union-attr]
    assert loaded.must_fail == ["speech_at_start", "caption_coverage"]
    assert loaded.limits.minutes == 75 and loaded.limits.usd is None
    assert loaded.spec.renditions[0].id == "9x16"


def test_load_task_without_checks_toml_leaves_the_set_open(tmp_path: Path) -> None:
    loaded = task.load_task(_task_folder(tmp_path, checks=None))
    assert loaded.check_set is None and loaded.must_fail == []
    assert loaded.spec.duration_max_s == 8.0


def test_load_task_errors(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        task.load_task(tmp_path / "nope")
    folder = _task_folder(tmp_path, checks="[limits]\nminutes = 5\n")
    with pytest.raises(InvalidInput) as err:
        task.load_task(folder)
    assert "limits" in err.value.message
    (folder / "checks.toml").write_text("[spec]\nlufz = -14\n", encoding="utf-8")
    with pytest.raises(InvalidInput) as err:
        task.load_task(folder)
    assert err.value.details["problems"]
    (folder / "checks.toml").write_text("[spec\n", encoding="utf-8")
    with pytest.raises(InvalidInput):
        task.load_task(folder)


def test_find_task_names_what_exists(tmp_path: Path) -> None:
    folder = _task_folder(tmp_path)
    assert task.find_task("talking_head", folder.parent) == folder
    with pytest.raises(NotFound) as err:
        task.find_task("recap", folder.parent)
    assert err.value.details["known"] == ["talking_head"]
    with pytest.raises(NotFound):
        task.find_task("../talking_head", folder.parent)


def test_load_spec_takes_an_object_a_file_or_a_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert task.load_spec({"format": "ramp", "cuts_on_beat_min": 0.8}).cuts_on_beat_min == 0.8
    as_json = tmp_path / "spec.json"
    as_json.write_text(json.dumps({"format": "lineup", "no_repeat_look": True}), encoding="utf-8")
    assert task.load_spec(str(as_json)).no_repeat_look is True
    as_toml = tmp_path / "spec.toml"
    as_toml.write_text('[spec]\nformat = "talking_head"\nend_card = true\n', encoding="utf-8")
    assert task.load_spec(str(as_toml)).end_card is True
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    assert task.load_spec("spec.json", config).format == "lineup"
    with pytest.raises(PathRefused):
        task.load_spec("../outside.json", config)
    with pytest.raises(InvalidInput):
        task.load_spec({"format": "opera"})
    folder = _task_folder(tmp_path)
    monkeypatch.setattr(task, "data_dir", lambda name: folder.parent)
    assert task.load_spec("talking_head").duration_max_s == 7.0
    with pytest.raises(NotFound):
        task.load_spec("no_such_task")


def test_ledger_round_trip(tmp_path: Path) -> None:
    ledger = tmp_path / "bench" / "ledger.jsonl"
    assert results.read_ledger(ledger) == []
    first = results.RunRecord.model_validate(_record())
    second = results.RunRecord.model_validate(
        _record(run_id="second", outcome="aborted_outage", scored=False)
    )
    results.append_ledger(ledger, first)
    results.append_ledger(ledger, second)
    text = ledger.read_text(encoding="utf-8")
    assert text.count("\n") == 2 and '"tokens":{"total":35132544' in text
    assert results.read_ledger(ledger) == [first, second]
    results.write_ledger(ledger, [second])
    assert results.read_ledger(ledger) == [second]
    assert not ledger.with_name("ledger.jsonl.tmp").exists()
    ledger.write_text(text + "{broken\n", encoding="utf-8")
    with pytest.raises(InvalidInput) as err:
        results.read_ledger(ledger)
    assert err.value.details["line"] == 3


def test_sample_manifest() -> None:
    from cutscene.schemas.media import SampleFile, SampleManifest

    manifest = SampleManifest(
        license="LICENSE.md",
        rights_holder="Bryce Bailey",
        files=[
            SampleFile(path="clips/a.mp4", sha256=SHA, size_bytes=10, kind="video", role="lineup")
        ],
        edits=["../demo/lineup_reel.json"],
    )
    assert json.loads(manifest.to_json())["schema"] == "sample/1"


def test_a_record_with_a_skipped_check_reads_back_from_the_ledger(tmp_path: Path) -> None:
    # B1 and B2 contract notes: a skipped check's ok is null, the compact line
    # leaves it out, and the line must still read back.
    ledger = tmp_path / "ledger.jsonl"
    record = results.RunRecord.model_validate(
        _record(
            checks=[
                {"name": "true_peak", "layer": "delivery", "ok": True},
                {"name": "provenance", "layer": "delivery", "ok": None, "hard": False},
            ],
            checks_passed=1,
            checks_total=2,
        )
    )
    results.append_ledger(ledger, record)
    assert '"ok":null' not in ledger.read_text(encoding="utf-8")
    (back,) = results.read_ledger(ledger)
    assert back == record and back.checks[1].ok is None


def test_new_run_record_fields_round_trip(tmp_path: Path) -> None:
    # docs/internals/contracts.md 8.0 item 7: token_limit, RunLimits.tokens and the new fields.
    record = results.RunRecord.model_validate(
        _record(
            outcome="token_limit",
            capped_by="tokens",
            limits={"tokens": 2_000_000},
            requests=34,
            first_request_input_tokens=20934,
            subagents=[{"role": "main", "model": "model-a", "tokens": 100, "turns": 3}],
            pool_clips=8,
            style_weights="prior-1",
        )
    )
    ledger = tmp_path / "ledger.jsonl"
    results.append_ledger(ledger, record)
    assert results.read_ledger(ledger) == [record]
    with pytest.raises(ValidationError):
        results.RunRecord.model_validate(_record(outcome="token_limit", capped_by="time"))

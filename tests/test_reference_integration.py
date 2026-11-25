"""docs/internals/contracts.md 8.0 item 9: what M4, M8 and M10 do with a pack's reference-measured style.

A reference joins a pack as targets with a ``method`` and a ``confidence``.
The validator draws R1's ``style.*`` issues from them, the check set pins each
target at confidence 0.3 or more with its method, the brief renders them with
R1's style section, ``pack import --reference`` merges a cached reference, and
``load_context`` lists an evidence sheet only for a reference the person
allowed the agent to see.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config, explicit_config
from cutscene.core.checks.sets import style_entries
from cutscene.core.validate import validate
from cutscene.packs.brief import render_brief
from cutscene.packs.importer import import_reference
from cutscene.packs.load import evidence_sheets, load_pack
from cutscene.schemas.pack import StyleSource, StyleTarget, StyleTargets

pytest.importorskip("cutscene.reference.rules")

REPO_ROOT = Path(__file__).resolve().parents[1]
REF = "0123456789abcdef"


def _target(name: str, value: float, tolerance: float, unit: str, confidence: float) -> StyleTarget:
    return StyleTarget(
        name=name,
        value=value,
        tolerance=tolerance,
        unit=unit,
        n=1,
        method="hard_cuts/scdet",
        confidence=confidence,
    )


def _style() -> StyleTargets:
    return StyleTargets(
        targets=[
            _target("shot_length_median_s", 0.4, 0.1, "seconds", 0.9),
            _target("cuts_per_minute", 400.0, 1.0, "cuts per minute", 0.2),
        ],
        sources=[StyleSource(file=f"reference:{REF}", kind="render")],
    )


@pytest.fixture
def project(tmp_path: Path, synth_set: Any) -> tuple[Path, Config]:
    root = tmp_path / "project"
    shutil.copytree(synth_set.root, root)
    shutil.copyfile(REPO_ROOT / "examples" / "edl" / "talking_head.json", root / "edit.json")
    pack = root / "out" / "packs" / "refstyle"
    pack.mkdir(parents=True)
    (pack / "pack.toml").write_text(
        'schema = "pack/1"\nname = "refstyle"\nversion = "1"\n', encoding="utf-8"
    )
    (pack / "style.json").write_text(_style().to_json(), encoding="utf-8")
    config = explicit_config([root], root / "out", base_dir=root, env={}).model_copy(
        update={"asr_engine": "fixture"}
    )
    return root, config


def test_the_validator_draws_style_issues_from_firm_targets_only(
    project: tuple[Path, Config],
) -> None:
    root, config = project
    bundle = load_pack("refstyle", config)
    report = validate("edit.json", config=config, pack=bundle)
    rules = [i.rule for i in report.warnings]
    assert "style.shot_length_median" in rules
    # cuts_per_minute is at confidence 0.2: recorded, never a rule.
    assert "style.cuts_per_minute" not in rules
    assert report.ok, [(i.rule, i.message) for i in report.errors]


def test_a_source_that_is_a_reference_is_an_error(
    project: tuple[Path, Config], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutscene.core.probe import file_fingerprint
    from cutscene.reference import rules

    root, config = project
    edit = json.loads((root / "edit.json").read_text(encoding="utf-8"))
    first = next(iter(edit["sources"].values()))["path"]
    sha, _ = file_fingerprint(root / first)
    monkeypatch.setattr(rules, "reference_hashes", lambda config: frozenset({sha}))
    report = validate("edit.json", config=config, pack=load_pack("refstyle", config))
    assert "style.source_is_reference" in [i.rule for i in report.errors]


def test_check_entries_pin_the_method_and_leave_out_low_confidence(
    project: tuple[Path, Config],
) -> None:
    _, config = project
    entries = style_entries(load_pack("refstyle", config))
    assert [e.name for e in entries] == ["style_shot_length_median_s"]
    assert entries[0].params["method"] == "hard_cuts/scdet"


def test_the_brief_renders_reference_targets_with_r1s_section(
    project: tuple[Path, Config],
) -> None:
    from cutscene.reference.brief import render_style_section

    _, config = project
    bundle = load_pack("refstyle", config)
    text = render_brief(bundle).text
    section = render_style_section(
        StyleTargets(targets=[t for t in bundle.style.targets], sources=bundle.style.sources)
    )
    assert section.strip().splitlines()[0] in text
    assert "### Style targets" not in text


def _cached_reference(config: Config, *, own: bool, sheet: bool) -> Path:
    from cutscene.reference.measure import reference_dir

    folder = reference_dir(config, REF)
    (folder / "evidence").mkdir(parents=True, exist_ok=True)
    profile = {
        "schema": "reference/1",
        "ref": REF,
        "source": {
            "name": "reel.mp4",
            "own": own,
            "sha256": "0" * 64,
            "duration_s": 12.0,
            "width": 360,
            "height": 640,
            "active_box": [0, 0, 360, 640],
            "fps": "30/1",
            "analyzed_span_s": [0.0, 12.0],
            "analyzer": "test",
        },
    }
    (folder / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    (folder / "style.json").write_text(
        StyleTargets(
            targets=[_target("shot_length_median_s", 0.6, 0.1, "seconds", 0.9)],
            sources=[StyleSource(file=f"reference:{REF}", kind="render")],
        ).to_json(),
        encoding="utf-8",
    )
    if sheet:
        (folder / "evidence" / "sheet.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    return folder


def test_an_evidence_sheet_is_listed_only_when_the_person_allowed_it(
    project: tuple[Path, Config],
) -> None:
    _, config = project
    bundle = load_pack("refstyle", config)
    _cached_reference(config, own=False, sheet=True)
    assert evidence_sheets(bundle, config) == []
    folder = _cached_reference(config, own=True, sheet=True)
    assert evidence_sheets(bundle, config) == [folder / "evidence" / "sheet.jpg"]


def test_pack_import_merges_a_cached_reference(project: tuple[Path, Config]) -> None:
    _, config = project
    _cached_reference(config, own=False, sheet=False)
    merged = import_reference("refstyle", REF, config=config)
    by_name = {t.name: t for t in merged.targets}
    # Two references with medians 0.4 and 0.6: the merge takes their median.
    assert by_name["shot_length_median_s"].value == pytest.approx(0.5)
    written = StyleTargets.from_json(
        (config.output_root / "packs" / "refstyle" / "style.json").read_text(encoding="utf-8")  # type: ignore[operator]
    )
    assert any(t.name == "shot_length_median_s" for t in written.targets)

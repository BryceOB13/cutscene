"""M10: the pack's section of the brief and the context/1 file."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cutscene.config import Config, explicit_config
from cutscene.errors import InvalidInput
from cutscene.packs.brief import (
    MAX_CORRECTIONS,
    PROFILE_LINES,
    Brief,
    ContextFile,
    render_brief,
    write_context,
)
from cutscene.packs.load import load_pack
from cutscene.schemas.cost import PROFILES
from cutscene.schemas.pack import PackBundle
from cutscene.schemas.task import Task
from cutscene.tokens import estimate_tokens

REPO = Path(__file__).resolve().parents[2]
PACKS = REPO / "packs"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return explicit_config(
        [tmp_path], tmp_path / "out", base_dir=tmp_path, pack_dirs=[PACKS], env={}
    )


@pytest.fixture
def bundle(config: Config) -> PackBundle:
    return load_pack("example-studio", config)


def talking_head_task() -> Task:
    """A talking-head task as the benchmark's task.toml describes one."""
    return Task.model_validate(
        {
            "id": "talking_head",
            "title": "Talking head: one answer, captions, a music bed",
            "family": "talking_head",
            "pack": "example-studio",
            "canary": "canary line",
            "spec": {
                "format": "talking_head",
                "renditions": [
                    {"id": "9x16", "width": 1080, "height": 1920},
                    {"id": "4x5", "width": 1080, "height": 1350},
                ],
                "duration_min_s": 20,
                "duration_max_s": 40,
                "end_card": True,
                "speech_at_start_max_s": 0.5,
                "caption_coverage_min": 0.95,
                "logo_min_share": 0.95,
                "music_under_voice_min_db": 10,
                "names_spelled": ["cutscene"],
                "banned_words": ["synergy"],
            },
        }
    )


def test_talking_head_brief_fits_1500_tokens_and_is_stable(bundle: PackBundle) -> None:
    task = talking_head_task()
    first = render_brief(bundle, task=task)
    second = render_brief(bundle, task=task)
    assert first.text.encode("utf-8") == second.text.encode("utf-8")
    assert first == second
    assert first.tokens == estimate_tokens(first.text) <= 1500
    assert not first.truncated
    assert first.pack == "example-studio@2026.11.23"
    assert "### Task: talking_head" in first.text
    assert "- Length 20 to 40 s." in first.text
    assert "- Captions cover at least 95 % of spoken words." in first.text


def test_brief_holds_the_line_for_each_profile(bundle: PackBundle) -> None:
    texts = {}
    for profile in PROFILES:
        brief = render_brief(bundle, task=talking_head_task(), profile=profile)  # type: ignore[arg-type]
        assert f"Profile {profile}: {PROFILE_LINES[profile]}." in brief.text
        others = [line for name, line in PROFILE_LINES.items() if name != profile]
        assert not any(line in brief.text for line in others)
        texts[profile] = brief.text
    assert len(set(texts.values())) == 3
    assert PROFILE_LINES["quality_max"] == "Make the best cut; spend what that takes"
    assert PROFILE_LINES["token_min"] == "Use the fewest calls and looks that still pass the checks"
    assert (
        PROFILE_LINES["token_max"] == "Use the whole budget: more looks, more passes, more review"
    )


def test_default_profile_is_quality_max(bundle: PackBundle) -> None:
    assert "Profile quality_max:" in render_brief(bundle).text


def test_a_300_token_budget_cuts_at_a_line_break_and_says_so(bundle: PackBundle) -> None:
    whole = render_brief(bundle, task=talking_head_task(), budget_tokens=100_000)
    cut = render_brief(bundle, task=talking_head_task(), budget_tokens=300)
    assert cut.truncated and not whole.truncated
    assert cut.tokens <= 300
    lines = cut.text.rstrip("\n").splitlines()
    assert lines[-1].startswith("(Brief cut to fit 300 tokens.")
    whole_lines = whole.text.splitlines()
    kept = lines[:-1]
    assert kept == whole_lines[: len(kept)], "the cut keeps whole lines, in order"
    assert not kept[-1].startswith("#") and kept[-1].strip()
    assert cut.text.endswith("\n")


def test_sections_come_in_the_contract_order(bundle: PackBundle) -> None:
    text = render_brief(bundle, task=talking_head_task(), budget_tokens=100_000).text
    order = [
        "## Context pack:",
        "Profile quality_max:",
        "### Task: talking_head",
        "### Rules",
        "### Style targets",
        "### Assets",
        "### Reference frames",
        "### Corrections from past notes",
    ]
    positions = [text.index(heading) for heading in order]
    assert positions == sorted(positions)


def test_rules_targets_and_assets_carry_units_and_roles(bundle: PackBundle) -> None:
    brief = render_brief(bundle)
    text = brief.text
    assert (
        "- Logo pack:logos/bug.png at x 60, y 350, 180 px wide, on screen for the whole edit."
        in text
    )
    assert "at most 30 characters a line and 2 lines" in text
    assert "A talking cut opens on the speaker's first word" in text
    assert "zoom 1.08 to 1.12" in text
    assert "master at -14 LUFS" in text
    assert "**Picture**" in text and "# House rules" not in text
    target = bundle.style.get("punch_in_median")
    assert target is not None
    assert f"- punch_in_median: {target.value:g} +/- {target.tolerance:g} (n={target.n})" in text
    assert "- shot_length_median_s:" in text and " s (n=" in text
    assert "- pack:captions/plate: caption style" in text
    assert "- pack:sfx/whoosh.wav: sfx, hit at 0.4 s, start at -7 dB" in text
    assert "pack:notes/" not in text
    assert [t.name for t in brief.targets] == [t.name for t in bundle.style.targets]
    assert all(a.role != "note" for a in brief.assets)


def test_reference_frames_are_two_or_three_real_files(bundle: PackBundle) -> None:
    brief = render_brief(bundle)
    assert 2 <= len(brief.reference_frames) <= 3
    for path in brief.reference_frames:
        assert Path(path).is_file() and Path(path).is_absolute()
    for path in brief.reference_frames:
        assert f"- pack:references/{Path(path).name}" in brief.text


def test_task_format_moves_less_relevant_targets_last(bundle: PackBundle) -> None:
    lineup = talking_head_task().model_copy(
        update={"spec": talking_head_task().spec.model_copy(update={"format": "lineup"})}
    )
    names = [t.name for t in render_brief(bundle, task=lineup).targets]
    caption_names = [n for n in names if n.startswith("caption_")]
    assert caption_names and names[-len(caption_names) :] == caption_names


def _pack_with_notes(tmp_path: Path) -> tuple[PackBundle, Config]:
    root = tmp_path / "packs" / "noted"
    root.mkdir(parents=True)
    (root / "pack.toml").write_text(
        'schema = "pack/1"\nname = "noted"\nversion = "1"\n', encoding="utf-8"
    )
    (root / "notes").mkdir()

    def notes(texts: list[str]) -> str:
        return json.dumps(
            {
                "schema": "notes/1",
                "notes": [
                    {"id": f"n{i}", "segment": "v1", "fix": "other", "text": t}
                    for i, t in enumerate(texts, start=1)
                ],
            }
        )

    (root / "notes" / "2026-10-01_first.json").write_text(
        notes([f"Old note {i}." for i in range(1, 7)] + ["Shared note."]), encoding="utf-8"
    )
    (root / "notes" / "2026-11-01_second.json").write_text(
        notes(["New note A.", "Shared note.", "New note B.", "shared   NOTE."]), encoding="utf-8"
    )
    cfg = explicit_config([tmp_path], tmp_path / "out", pack_dirs=[tmp_path / "packs"], env={})
    return load_pack("noted", cfg), cfg


def test_corrections_are_newest_first_at_most_eight_without_repeats(tmp_path: Path) -> None:
    bundle, _ = _pack_with_notes(tmp_path)
    corrections = render_brief(bundle).corrections
    assert len(corrections) == MAX_CORRECTIONS
    assert corrections[:3] == ["New note A. (other)", "Shared note. (other)", "New note B. (other)"]
    assert corrections[3:] == [f"Old note {i}. (other)" for i in range(1, 6)]


def test_a_pack_without_targets_or_assets_still_briefs(tmp_path: Path) -> None:
    bundle, _ = _pack_with_notes(tmp_path)
    brief = render_brief(bundle)
    assert "### Style targets" not in brief.text and "### Assets" not in brief.text
    assert "### Rules" in brief.text
    assert brief.reference_frames == []


def test_an_unknown_profile_is_invalid(bundle: PackBundle) -> None:
    with pytest.raises(InvalidInput):
        render_brief(bundle, profile="cheap")  # type: ignore[arg-type]


def test_write_context_writes_context_1_in_the_cache(bundle: PackBundle, config: Config) -> None:
    brief = render_brief(bundle)
    path = write_context(brief, config)
    assert path.parent == config.cache_dir / "context"
    assert len(path.stem) == 16 and path.suffix == ".json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "context/1"
    assert set(data) >= {"schema", "pack", "targets", "assets", "corrections"}
    doc = ContextFile.from_json(path.read_text(encoding="utf-8"))
    assert doc.targets == brief.targets and doc.assets == brief.assets
    assert doc.reference_frames == [f"references/{Path(p).name}" for p in brief.reference_frames]
    assert write_context(brief, config) == path


def test_the_brief_names_no_machine_path(bundle: PackBundle, tmp_path: Path) -> None:
    copy = tmp_path / "packs" / "example-studio"
    shutil.copytree(bundle.root, copy)
    cfg = explicit_config([tmp_path], tmp_path / "out", pack_dirs=[tmp_path / "packs"], env={})
    moved = load_pack("example-studio", cfg)
    assert render_brief(moved).text == render_brief(bundle).text


# ---------------------------------------------------------------- the context file never follows a link


def _context_path(brief: Brief, config: Config) -> Path:
    """Where write_context puts this brief's context/1 file (the same key it computes)."""
    import hashlib

    from cutscene.config import cache_key
    from cutscene.packs.brief import CONTEXT_CACHE_VERSION, _context_doc

    text = _context_doc(brief, None).to_json(indent=2) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key = cache_key(brief.pack, digest, CONTEXT_CACHE_VERSION)
    return config.cache_path("context", key, ".json")


def test_a_planted_scratch_name_is_never_written_through(
    bundle: PackBundle, config: Config, tmp_path: Path
) -> None:
    # The old writer staged the file at <name>.<pid>.tmp, a name anyone could plant a link at.
    import os

    outside = tmp_path / "outside.txt"
    outside.write_text("keep me", encoding="utf-8")
    brief = render_brief(bundle)
    path = _context_path(brief, config)
    planted = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    planted.symlink_to(outside)
    assert write_context(brief, config) == path
    assert outside.read_text(encoding="utf-8") == "keep me"
    assert planted.is_symlink(), "a file the run did not create is left alone"
    assert ContextFile.from_json(path.read_text(encoding="utf-8")).pack == brief.pack


def test_a_link_at_the_context_file_is_refused(
    bundle: PackBundle, config: Config, tmp_path: Path
) -> None:
    from cutscene.errors import PathRefused

    outside = tmp_path / "outside.txt"
    outside.write_text("keep me", encoding="utf-8")
    brief = render_brief(bundle)
    path = _context_path(brief, config)
    path.symlink_to(outside)
    with pytest.raises(PathRefused):
        write_context(brief, config)
    assert outside.read_text(encoding="utf-8") == "keep me"
    assert path.is_symlink()

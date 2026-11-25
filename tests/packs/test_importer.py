"""M10: deriving a pack's style targets from past timelines.

The connector readers (C1, C3) are written by other modules; these tests stand
in small fakes with the contract's signatures. The render path runs the real
loudness meter (M3) on a tone made with ffmpeg's lavfi source.
"""

from __future__ import annotations

import importlib.abc
import json
import shutil
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from cutscene.config import Config, explicit_config
from cutscene.core.edl import Cue, Edl, load_edl
from cutscene.errors import InvalidInput, Refused, ToolError, Unavailable, install_hint
from cutscene.packs.derive import measure_edl_style
from cutscene.packs.importer import import_timeline
from cutscene.packs.load import load_pack
from cutscene.schemas.pack import StyleTargets

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "packs" / "example-studio"
EXAMPLES = REPO / "examples" / "edl"
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def example(name: str) -> Edl:
    return load_edl(json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8")))


@pytest.fixture
def studio(tmp_path: Path) -> tuple[Path, Config]:
    """A user's own pack (a copy of the example) and a past timeline beside it.

    The pack folder is also the output root, because an import writes only
    inside the output root and the cache.
    """
    root = tmp_path / "packs" / "studio"
    shutil.copytree(EXAMPLE, root)
    toml = (root / "pack.toml").read_text(encoding="utf-8")
    (root / "pack.toml").write_text(
        toml.replace('name = "example-studio"', 'name = "studio"'), encoding="utf-8"
    )
    (root / "style.json").unlink()
    (tmp_path / "timelines").mkdir()
    cfg = explicit_config(
        [tmp_path / "timelines"],
        tmp_path / "packs",
        base_dir=tmp_path,
        pack_dirs=[tmp_path / "packs", REPO / "packs"],
        env={},
    )
    return root, cfg


def fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> list[tuple[Any, ...]]:
    """Install a fake reader module and return the list its functions record calls into."""
    calls: list[tuple[Any, ...]] = []
    module = types.ModuleType(name)
    for attr, value in attrs.items():

        def recorder(*args: Any, _value: Any = value, **kwargs: Any) -> Any:
            calls.append((args, kwargs))
            return _value(*args, **kwargs) if callable(_value) else _value

        setattr(module, attr, recorder)
    monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_otio_import_measures_the_timeline(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    root, cfg = studio
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")
    calls = fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=example("lineup"))
    found = import_timeline("studio", timeline, "otio", config=cfg, write=False)
    assert calls[0][0][0] == timeline.resolve() and calls[0][1] == {"config": cfg}
    measured = measure_edl_style(example("lineup"))
    assert {t.name for t in found.targets} == set(measured)
    assert all(t.n == 1 for t in found.targets)
    assert found.sources[0].file == "episode.otio"
    assert found.sources[0].kind == "otio" and found.sources[0].sha256 is not None
    assert not (root / "style.json").exists(), "write=False changes nothing"


def test_write_merges_into_style_json_and_counts_a_file_once(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    root, cfg = studio
    first = cfg.base_dir / "timelines" / "one.xml"
    second = cfg.base_dir / "timelines" / "two.xml"
    first.write_text("<xmeml version='5'/>", encoding="utf-8")
    second.write_text("<xmeml version='5'><!-- two --></xmeml>", encoding="utf-8")
    edits = {first.name: example("lineup"), second.name: example("ramp")}
    fake_module(
        monkeypatch,
        "cutscene.connectors.fcpxml",
        read_fcpxml=lambda path, *, config: edits[Path(path).name],
    )
    import_timeline("studio", first, "fcpxml", config=cfg)
    after_one = StyleTargets.from_json((root / "style.json").read_text(encoding="utf-8"))
    assert all(t.n == 1 for t in after_one.targets)
    import_timeline("studio", first, "fcpxml", config=cfg)
    assert StyleTargets.from_json((root / "style.json").read_text(encoding="utf-8")) == after_one
    import_timeline("studio", second, "fcpxml", config=cfg)
    merged = load_pack("studio", cfg).style
    shots = merged.get("shot_length_median_s")
    assert shots is not None and shots.n == 2
    assert merged.get("punch_in_median") is not None and merged.get("punch_in_median").n == 1  # type: ignore[union-attr]
    assert [s.file for s in merged.sources] == ["one.xml", "two.xml"]
    assert "/" not in "".join(s.file for s in merged.sources)


def test_capcut_imports_a_draft_folder(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    draft = cfg.base_dir / "timelines" / "draft_0001"
    draft.mkdir()
    (draft / "draft_content.json").write_text('{"tracks": []}', encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.capcut", read_draft=example("talking_head"))
    found = import_timeline("studio", draft, "capcut", config=cfg, write=False)
    assert found.get("dissolve_share") is not None
    assert found.sources[0].sha256 is not None and found.sources[0].kind == "capcut"


def test_srt_gives_caption_targets_only(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    srt = cfg.base_dir / "timelines" / "episode.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,500\nhello there\n", encoding="utf-8")

    def parse_srt(text: str) -> Sequence[Cue]:
        assert "hello there" in text
        return [
            Cue.model_validate({"from": 0.0, "to": 1.5, "text": "hello there"}),
            Cue.model_validate({"from": 1.5, "to": 2.5, "text": "two\nlines here"}),
        ]

    fake_module(monkeypatch, "cutscene.connectors.srt", parse_srt=parse_srt)
    found = import_timeline("studio", srt, "srt", config=cfg, write=False)
    assert [t.name for t in found.targets] == [
        "caption_chars_per_line_median",
        "caption_cue_length_median_s",
    ]
    assert found.targets[1].value == pytest.approx(1.25)


def test_an_srt_with_no_cues_measures_nothing(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    srt = cfg.base_dir / "timelines" / "empty.srt"
    srt.write_text("", encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.srt", parse_srt=[])
    with pytest.raises(ToolError) as info:
        import_timeline("studio", srt, "srt", config=cfg, write=False)
    assert info.value.code == "nothing_measured"


@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_render_gives_loudness_targets(studio: tuple[Path, Config]) -> None:
    from cutscene.core import ffmpeg

    root, cfg = studio
    render = cfg.base_dir / "timelines" / "past_render.wav"
    ffmpeg.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-af",
            "volume=-12dB",
            "-ac",
            "2",
            str(render),
        ]
    )
    found = import_timeline("studio", render, "render", config=cfg)
    names = {t.name for t in found.targets}
    assert names == {"integrated_lufs", "loudness_range_lu", "true_peak_db"}
    lufs = found.get("integrated_lufs")
    # lavfi's sine peaks at 1/8 of full scale (about -21 LUFS for 440 Hz); 12 dB less is about -33.8.
    assert lufs is not None and -35.5 < lufs.value < -32.0
    assert load_pack("studio", cfg).style.get("integrated_lufs") is not None


def test_a_reader_whose_extra_is_missing_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname == "cutscene.connectors.otio":
                raise ImportError("No module named 'opentimelineio'", name="opentimelineio")
            return None

    monkeypatch.delitem(sys.modules, "cutscene.connectors.otio", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    with pytest.raises(Unavailable) as info:
        import_timeline("studio", timeline, "otio", config=cfg, write=False)
    assert info.value.feature == "otio"
    assert info.value.fix == install_hint("otio")


def test_a_reader_that_raises_unavailable_passes_it_on(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")

    def read_otio(path: Path, *, config: Config) -> Edl:
        raise Unavailable(
            "opentimelineio is not installed", feature="otio", fix="pip install 'cutscene[otio]'"
        )

    fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=read_otio)
    with pytest.raises(Unavailable):
        import_timeline("studio", timeline, "otio", config=cfg, write=False)


def test_a_missing_reader_module_is_a_tool_error(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    timeline = cfg.base_dir / "timelines" / "cut.xml"
    timeline.write_text("<xmeml/>", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "cutscene.connectors.fcpxml", None)
    with pytest.raises(ToolError) as info:
        import_timeline("studio", timeline, "fcpxml", config=cfg, write=False)
    assert info.value.code == "reader_missing"


def test_the_shipped_example_pack_is_not_written(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config]
) -> None:
    _, cfg = studio
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=example("lineup"))
    before = (EXAMPLE / "style.json").read_bytes()
    with pytest.raises(Refused) as info:
        import_timeline("example-studio", timeline, "otio", config=cfg)
    assert info.value.code == "pack_read_only"
    assert (EXAMPLE / "style.json").read_bytes() == before
    dry = import_timeline("example-studio", timeline, "otio", config=cfg, write=False)
    assert dry.targets


def test_paths_and_kinds_are_checked(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config], tmp_path: Path
) -> None:
    from cutscene.errors import NotFound, PathRefused

    _, cfg = studio
    with pytest.raises(InvalidInput):
        import_timeline("studio", cfg.base_dir / "timelines" / "x.edl", "edl", config=cfg)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        import_timeline("studio", cfg.base_dir / "timelines" / "missing.otio", "otio", config=cfg)
    outside = tmp_path / "elsewhere.otio"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(PathRefused):
        import_timeline("studio", outside, "otio", config=cfg)


@pytest.mark.needs_ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")
def test_pack_import_command(run_cli, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from cutscene.core import ffmpeg

    (tmp_path / "cutscene.toml").write_text(
        '[roots]\nfootage = ["."]\noutput = "packs"\npacks = ["packs"]\n', encoding="utf-8"
    )
    root = tmp_path / "packs" / "studio"
    shutil.copytree(EXAMPLE, root)
    toml = (root / "pack.toml").read_text(encoding="utf-8")
    (root / "pack.toml").write_text(
        toml.replace('name = "example-studio"', 'name = "studio"'), encoding="utf-8"
    )
    ffmpeg.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=48000:duration=3",
            str(tmp_path / "tone.wav"),
        ]
    )
    before = (root / "style.json").read_text(encoding="utf-8")
    done = run_cli(["pack", "import", "studio", "--render", "tone.wav", "--dry-run"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "integrated_lufs" in done.stdout and "dry run" in done.stdout
    assert (root / "style.json").read_text(encoding="utf-8") == before
    done = run_cli(["pack", "import", "studio", "--render", "tone.wav", "--json"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["schema"] == "style/1"
    style = json.loads((root / "style.json").read_text(encoding="utf-8"))
    assert any(t["name"] == "integrated_lufs" for t in style["targets"])
    assert style["sources"][-1] == {
        "file": "tone.wav",
        "kind": "render",
        "sha256": style["sources"][-1]["sha256"],
    }


# ---------------------------------------------------------------- writes stay in the output root, never through a link


def test_an_import_into_a_pack_outside_the_output_root_is_refused(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config], tmp_path: Path
) -> None:
    from cutscene.errors import PathRefused

    root, studio_cfg = studio
    cfg = studio_cfg.with_roots([tmp_path / "timelines"], tmp_path / "out")
    timeline = tmp_path / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=example("lineup"))
    with pytest.raises(PathRefused) as info:
        import_timeline("studio", timeline, "otio", config=cfg)
    assert info.value.code == "path_outside_roots" and "--dry-run" in (info.value.fix or "")
    assert not (root / "style.json").exists()
    assert import_timeline("studio", timeline, "otio", config=cfg, write=False).targets


def test_a_style_json_linked_out_of_the_pack_is_neither_read_nor_replaced(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config], tmp_path: Path
) -> None:
    root, cfg = studio
    outside = tmp_path / "outside.json"
    outside.write_text(StyleTargets().to_json(), encoding="utf-8")
    before = outside.read_bytes()
    (root / "style.json").symlink_to(outside)
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=example("lineup"))
    with pytest.raises(InvalidInput) as info:
        import_timeline("studio", timeline, "otio", config=cfg)
    assert info.value.details["issues"][0]["rule"] == "pack_file_outside"
    assert outside.read_bytes() == before
    assert (root / "style.json").is_symlink(), "a link the run did not make is left in place"


def test_a_planted_scratch_name_beside_style_json_is_never_written_through(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config], tmp_path: Path
) -> None:
    # The old writer staged style.json at .style.json.<pid>.tmp, a name anyone could plant a link at.
    import os

    root, cfg = studio
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me", encoding="utf-8")
    planted = root / f".style.json.{os.getpid()}.tmp"
    planted.symlink_to(outside)
    timeline = cfg.base_dir / "timelines" / "episode.otio"
    timeline.write_text("{}", encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.otio", read_otio=example("lineup"))
    import_timeline("studio", timeline, "otio", config=cfg)
    assert outside.read_text(encoding="utf-8") == "keep me"
    assert planted.is_symlink()
    assert StyleTargets.from_json((root / "style.json").read_text(encoding="utf-8")).targets


def test_a_capcut_draft_file_linked_out_of_the_roots_is_not_read(
    monkeypatch: pytest.MonkeyPatch, studio: tuple[Path, Config], tmp_path: Path
) -> None:
    import hashlib

    _, cfg = studio
    secret = tmp_path / "secret.json"
    secret.write_text('{"PRIVATE_CANARY_7821": true}', encoding="utf-8")
    draft = cfg.base_dir / "timelines" / "draft_0002"
    draft.mkdir()
    (draft / "draft_content.json").symlink_to(secret)
    (draft / "draft_info.json").write_text('{"tracks": []}', encoding="utf-8")
    fake_module(monkeypatch, "cutscene.connectors.capcut", read_draft=example("talking_head"))
    found = import_timeline("studio", draft, "capcut", config=cfg, write=False)
    info = hashlib.sha256((draft / "draft_info.json").read_bytes()).hexdigest()
    assert found.sources[0].sha256 == info
    assert found.sources[0].sha256 != hashlib.sha256(secret.read_bytes()).hexdigest()

"""Tests for footage sets (module B1: bench/sets.py)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from _b1_fixtures import HAS_FFMPEG

from cutscene.bench.sets import (
    MANIFEST_NAME,
    SetManifest,
    load_manifest,
    prep_set,
    sample_set,
    synthetic_set,
    verify_set,
)
from cutscene.config import explicit_config
from cutscene.errors import InvalidInput, Refused, Unavailable

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")


def test_synthetic_set_manifest(tmp_path: Path) -> None:
    manifest = synthetic_set(tmp_path)
    assert manifest.name == "synthetic"
    assert (tmp_path / "synthetic" / MANIFEST_NAME).is_file()
    again = load_manifest(tmp_path / "synthetic")
    assert again.sha256() == manifest.sha256()
    moved = manifest.model_copy(update={"root": "/elsewhere"})
    assert moved.sha256() == manifest.sha256()
    paths = {f.path: f for f in manifest.files}
    assert paths["clips/talk.mp4"].fps == "30/1" and paths["clips/talk.mp4"].codec == "h264"
    assert paths["audio/music.wav"].fps is None
    assert manifest.clips() == 6
    assert manifest.minutes() == pytest.approx(
        (4.004 + 7.3 + 2.0 + 3.0 + 3.003 + 2.0) / 60, abs=0.002
    )
    assert manifest.transcripts and manifest.beats
    assert not os.access(tmp_path / "synthetic" / "clips" / "talk.mp4", os.W_OK)
    data = json.loads((tmp_path / "synthetic" / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert data["schema"] == "set/1"


def test_verify_set_finds_a_changed_byte(tmp_path: Path) -> None:
    manifest = synthetic_set(tmp_path)
    assert verify_set(manifest) == []
    target = Path(manifest.root) / "clips" / "square.mp4"
    os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    assert verify_set(manifest) == ["clips/square.mp4"]
    (Path(manifest.root) / "photos" / "photo_exif.jpg").chmod(0o644)
    (Path(manifest.root) / "photos" / "photo_exif.jpg").unlink()
    assert verify_set(manifest) == ["clips/square.mp4", "photos/photo_exif.jpg"]


def test_prep_set_clones_probes_and_derives(synth_set, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    out = tmp_path / "out"
    config = explicit_config(
        [synth_set.root], out, base_dir=synth_set.root, cache_dir=tmp_path / "cache", env={}
    )
    config = config.model_copy(update={"asr_engine": "fixture"})
    sources = [
        synth_set.root / "clips",
        synth_set.root / "audio" / "music.wav",
        synth_set.root / "fixtures",
    ]
    manifest = prep_set("selects", sources, out / "sets", config=config)
    roles = {f.path: f.role for f in manifest.files}
    assert roles["clips/talk.mp4"] == "clip" and roles["clips/wide.mp4"] == "clip"
    assert roles["music.wav"] == "music"
    assert roles["fixtures/talk.words.json"] == "data"
    assert roles["transcripts/clips/talk.json"] == "transcript"
    assert not any(p.startswith("transcripts/clips/wide") for p in roles)
    assert roles["beats/music.json"] == "beats"
    assert manifest.clips() == 6
    root = Path(manifest.root)
    assert not os.access(root / "clips" / "talk.mp4", os.W_OK)
    assert (root / "clips" / "talk.mp4").read_bytes() == (
        synth_set.root / "clips" / "talk.mp4"
    ).read_bytes()
    beats = json.loads((root / "beats" / "music.json").read_text(encoding="utf-8"))
    assert beats["schema"] == "beats/1" and beats["source"] == "music.wav"
    assert verify_set(manifest) == []
    assert (
        SetManifest.model_validate_json((root / MANIFEST_NAME).read_text(encoding="utf-8")).sha256()
        == manifest.sha256()
    )
    with pytest.raises(Refused) as caught:
        prep_set("selects", sources, out / "sets", config=config)
    assert caught.value.code == "exists"
    for bad in ("Bad Name", "a", "x" * 41):
        with pytest.raises(InvalidInput):
            prep_set(bad, sources, out / "sets", config=config)
        assert not (out / "sets" / bad).exists()


def test_sample_set_is_unavailable_until_committed(tmp_path: Path) -> None:
    from cutscene.config import data_dir

    if (data_dir("examples") / "media" / MANIFEST_NAME).is_file():
        pytest.skip("the sample set is committed in this checkout")
    with pytest.raises(Unavailable) as caught:
        sample_set(explicit_config([tmp_path], None, base_dir=tmp_path, env={}))
    assert caught.value.code == "sample_set_missing"

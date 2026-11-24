"""The example documents against the generated test set: every source exists and every number fits it."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from cutscene.core import edl as e
from cutscene.schemas.post import Post

pytestmark = pytest.mark.needs_ffmpeg


@pytest.fixture(scope="module")
def edits(repo_root: Path) -> dict[str, e.Edl]:
    folder = repo_root / "examples" / "edl"
    return {
        p.stem: e.Edl.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(folder.glob("*.json"))
    }


def _by_path(synth_set: Any) -> dict[str, Any]:
    return {f.path: f for f in synth_set.files}


def test_sources_are_files_of_the_generated_set(edits: dict[str, e.Edl], synth_set: Any) -> None:
    files = _by_path(synth_set)
    for name, edl in edits.items():
        for source_id, source in edl.sources.items():
            assert source.path in files, f"{name}: source {source_id} names {source.path}"
            assert synth_set.file(source_id).path == source.path, (
                f"{name}: source id {source_id} should be the set's file of the same id"
            )
        music = edl.audio.music
        assert music is not None and music.file == "audio/music.wav"


def test_spans_and_crops_fit_their_sources(edits: dict[str, e.Edl], synth_set: Any) -> None:
    files = _by_path(synth_set)
    for name, edl in edits.items():
        for seg in edl.video:
            if isinstance(seg, e.CardSegment):
                continue
            info = files[edl.sources[seg.source].path]
            if isinstance(seg, e.ClipSegment):
                assert info.kind == "video", f"{name}/{seg.id}"
                assert 0 <= seg.in_ < seg.out <= info.duration_s + 1e-6, f"{name}/{seg.id}"
                real_fps = float(Fraction(info.fps)) * e.slowest_speed(seg)
                assert real_fps >= 23.976, (
                    f"{name}/{seg.id} shows {real_fps:.3f} real frames per second"
                )
            else:
                assert info.kind == "image", f"{name}/{seg.id}"
            for rendition in edl.output_renditions():
                for position in (0.0, 0.5, 1.0):
                    x, y, w, h = e.effective_crop(
                        edl, seg, rendition, position, info.width, info.height
                    )
                    assert x >= 0 and y >= 0 and x + w <= info.width and y + h <= info.height
                    wanted = rendition.width / rendition.height
                    assert abs(w - h * wanted) <= 2.0 or abs(h - w / wanted) <= 2.0, (
                        f"{name}/{seg.id}/{rendition.id}: crop {w}x{h} is not the rendition's shape"
                    )
                if seg.crop is not None and isinstance(seg.crop[0], int):
                    cx, cy, cw, ch = seg.crop  # type: ignore[misc]
                    assert cx + cw <= info.width and cy + ch <= info.height, f"{name}/{seg.id}"


def test_overlay_times_resolve(edits: dict[str, e.Edl], synth_set: Any) -> None:
    beats_doc = json.loads(synth_set.path("beats").read_text(encoding="utf-8"))
    for name, edl in edits.items():
        lay = e.layout(edl)
        music = edl.audio.music
        assert music is not None
        beats = e.timeline_beats(
            beats_doc["beats"], music_in=music.in_, music_start=0.0, duration_s=lay.duration_s
        )
        cues = [c.from_ for c in edl.captions.cues] if edl.captions else []
        for overlay in edl.overlays:
            start = e.resolve_time(overlay.from_, lay, beats=beats, cue_starts=cues)
            end = e.resolve_time(overlay.to, lay, beats=beats, cue_starts=cues)
            assert 0 <= start < end <= lay.duration_s + 1e-9, f"{name}: overlay {overlay.id}"
        for sfx in edl.audio.sfx:
            at = e.resolve_time(sfx.at, lay, beats=beats, cue_starts=cues)
            assert 0 <= at <= lay.duration_s


def test_lineup_cuts_sit_on_beats(edits: dict[str, e.Edl], synth_set: Any) -> None:
    beats_doc = json.loads(synth_set.path("beats").read_text(encoding="utf-8"))
    edl = edits["lineup"]
    lay = e.layout(edl)
    assert edl.audio.music is not None
    beats = e.timeline_beats(
        beats_doc["beats"], music_in=edl.audio.music.in_, music_start=0.0, duration_s=lay.duration_s
    )
    for cut in lay.cut_times[:-1]:
        assert min(abs(cut - b) for b in beats) <= 0.001, f"cut at {cut} s is off the beat"


def test_talking_head_cuts_clear_the_words_and_captions_cover_them(
    edits: dict[str, e.Edl], synth_set: Any
) -> None:
    transcript = json.loads(synth_set.path("transcript").read_text(encoding="utf-8"))
    words = [w for seg in transcript["segments"] for w in seg["words"]]
    edl = edits["talking_head"]
    lay = e.layout(edl)
    assert edl.captions is not None
    heard = 0
    for seg, span in zip(edl.video, lay.spans, strict=True):
        if not isinstance(seg, e.ClipSegment):
            continue
        for w in words:
            inside = seg.in_ <= w["start"] and w["end"] <= seg.out
            straddles = (w["start"] < seg.in_ < w["end"]) or (w["start"] < seg.out < w["end"])
            assert not straddles, f"{seg.id} cuts inside the word {w['word']!r}"
            if not inside:
                continue
            heard += 1
            assert min(w["start"] - seg.in_, seg.out - w["end"]) >= 0.03
            start = e.source_to_output(seg, span.start_s, w["start"])
            end = e.source_to_output(seg, span.start_s, w["end"] - 1e-6)
            assert start is not None and end is not None
            cue = next((c for c in edl.captions.cues if c.from_ <= start and end <= c.to), None)
            assert cue is not None and w["word"] in cue.text, f"no cue covers {w['word']!r}"
    assert heard == len(words) == 14
    first = next(s for s in edl.video if isinstance(s, e.ClipSegment))
    assert words[0]["start"] - first.in_ <= 0.15, "the cut does not open on the first word"


def test_carousel_crops_fit_the_photos(repo_root: Path, synth_set: Any) -> None:
    data = json.loads((repo_root / "examples" / "post" / "carousel.json").read_text())
    post = Post.model_validate(data)
    files = _by_path(synth_set)
    for slide in post.slides:
        info = files[post.sources[slide.source].path]
        assert info.kind == "image"
        assert slide.crop is not None
        x, y, w, h = slide.crop
        assert x + w <= info.width and y + h <= info.height
        assert abs(w / h - post.width / post.height) < 0.01

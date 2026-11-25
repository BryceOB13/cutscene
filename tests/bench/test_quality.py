"""Tests for clip choice and framing (module B1: bench/quality.py).

The generated set ships no quality map, so the test builds one: a reject span
on ``wide`` and a subject box on ``talk``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _b1_fixtures import HAS_FFMPEG

from cutscene.bench.quality import (
    QualityMap,
    QualitySpan,
    clip_quality_share,
    load_quality_map,
    map_path,
    score_clips,
)
from cutscene.core import edl as e
from cutscene.errors import InvalidInput

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are not on PATH")


def _edl(*segments: dict[str, Any], overlays: list[dict[str, Any]] | None = None) -> e.Edl:
    return e.load_edl(
        {
            "schema": "edl/1",
            "timeline": {"fps": "30/1", "width": 360, "height": 640},
            "renditions": [
                {"id": "9x16", "width": 360, "height": 640},
                {"id": "1x1", "width": 360, "height": 360},
            ],
            "sources": {
                "wide": {"path": "footage/clips/wide.mp4"},
                "talk": {"path": "clips/talk.mp4"},
            },
            "video": list(segments),
            "overlays": overlays or [],
        }
    )


QMAP = QualityMap(
    set="synthetic",
    set_sha256="0" * 64,
    spans=[
        QualitySpan(
            file="clips/wide.mp4",
            start_s=1.0,
            end_s=2.0,
            grade="reject",
            reason="The frame is shaken.",
        ),
        QualitySpan(
            file="clips/wide.mp4", start_s=2.0, end_s=4.0, grade="good", reason="Steady and sharp."
        ),
        QualitySpan(
            file="clips/talk.mp4",
            start_s=0.0,
            end_s=7.3,
            grade="good",
            reason="The speaker in focus.",
            subject=(60, 100, 60, 100),
        ),
    ],
)


def _media(tool_config, doc: e.Edl) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    from cutscene.core.probe import media_for_edl

    plain = e.load_edl(
        {
            **doc.model_dump(mode="json", by_alias=True, exclude_none=True),
            "sources": {"wide": {"path": "clips/wide.mp4"}, "talk": {"path": "clips/talk.mp4"}},
        }
    )
    return media_for_edl(plain, tool_config, None)


def test_reject_seconds_fail_clip_quality(tool_config) -> None:  # type: ignore[no-untyped-def]
    bad = _edl(
        {
            "id": "a",
            "kind": "clip",
            "source": "wide",
            "in": 1.2,
            "out": 1.8,
            "crop": [108, 0, 102, 180],
        }
    )
    good = _edl(
        {
            "id": "a",
            "kind": "clip",
            "source": "wide",
            "in": 2.5,
            "out": 3.1,
            "crop": [108, 0, 102, 180],
        }
    )
    assert clip_quality_share(bad, QMAP) == (0.6, 0.6)
    assert clip_quality_share(good, QMAP) == (0.0, 0.6)
    out_bad = {o.name: o for o in score_clips(bad, QMAP, media=_media(tool_config, bad))}
    out_good = {o.name: o for o in score_clips(good, QMAP, media=_media(tool_config, good))}
    assert out_bad["clip_quality"].ok is False and out_good["clip_quality"].ok is True
    assert all(o.layer == "brief" and o.hard is False for o in out_bad.values())
    assert out_good["framing"].ok is None
    # A filled-in agreement alone does not make them hard: the methodology report is a second gate.
    agreed = QMAP.model_copy(update={"agreement": "41 of 48"})
    assert all(o.hard is False for o in score_clips(bad, agreed, media=_media(tool_config, bad)))


def test_a_cutaway_into_a_reject_span_counts(tool_config) -> None:  # type: ignore[no-untyped-def]
    doc = _edl(
        {"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 2.3},
        overlays=[
            {
                "id": "b",
                "kind": "clip",
                "source": "wide",
                "in": 1.5,
                "from": 0.5,
                "to": 1.0,
                "x": 0,
                "y": 0,
                "w": 180,
                "h": 320,
            }
        ],
    )
    bad, used = clip_quality_share(doc, QMAP)
    assert bad == pytest.approx(0.5) and used == pytest.approx(2.5)


def test_cropping_the_subject_out_fails_framing(tool_config) -> None:  # type: ignore[no-untyped-def]
    keeps = _edl(
        {
            "id": "a",
            "kind": "clip",
            "source": "talk",
            "in": 0.3,
            "out": 2.0,
            "crop": [0, 0, 180, 320],
        }
    )
    loses = _edl(
        {
            "id": "a",
            "kind": "clip",
            "source": "talk",
            "in": 0.3,
            "out": 2.0,
            "crop": [0, 0, 90, 160],
        }
    )
    keep = {o.name: o.ok for o in score_clips(keeps, QMAP, media=_media(tool_config, keeps))}
    lose = {o.name: o.ok for o in score_clips(loses, QMAP, media=_media(tool_config, loses))}
    assert keep == {"clip_quality": True, "framing": True}
    assert lose == {"clip_quality": True, "framing": False}


def test_map_file_round_trip(tmp_path: Path) -> None:
    path = map_path(tmp_path, "synthetic")
    assert path.name == "synthetic.quality.json"
    path.write_text(QMAP.to_json(), encoding="utf-8")
    assert load_quality_map(path) == QMAP
    path.write_text('{"schema": "quality/1", "set": "x"}', encoding="utf-8")
    with pytest.raises(InvalidInput) as caught:
        load_quality_map(path)
    assert "set_sha256" in caught.value.message and "spans" in caught.value.message


def test_a_span_must_end_after_it_starts() -> None:
    from pydantic import ValidationError

    from cutscene.bench.quality import QualitySpan

    with pytest.raises(ValidationError):
        QualitySpan(file="clips/wide.mp4", start_s=2.0, end_s=1.0, grade="reject", reason="Shaken.")
    with pytest.raises(ValidationError):
        QualitySpan(
            file="clips/talk.mp4",
            start_s=0.0,
            end_s=1.0,
            grade="good",
            reason="Sharp.",
            subject=(10, 10, 0, 40),
        )

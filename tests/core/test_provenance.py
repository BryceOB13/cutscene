"""Tests for provenance.csv: writing, reading, counting and refusing malformed files."""

from __future__ import annotations

from pathlib import Path

import pytest

from cutscene.core.provenance import count_rows, read_provenance, write_provenance
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.render import PROVENANCE_COLUMNS, FrameRef, ProvenanceRow


def _rows() -> list[ProvenanceRow]:
    rows = [
        ProvenanceRow(
            out_frame=i,
            rendition="9x16",
            kind="clip",
            sources=[FrameRef(source_id="talk", frame=8 + i)],
            transform_id="t3f9a1c0",
        )
        for i in range(3)
    ]
    rows.append(
        ProvenanceRow(
            out_frame=3,
            rendition="9x16",
            kind="blend",
            sources=[FrameRef(source_id="talk", frame=11), FrameRef(source_id="v5", frame=0)],
            transform_id="t81c2d4e",
        )
    )
    rows.append(
        ProvenanceRow(
            out_frame=4,
            rendition="9x16",
            kind="card",
            sources=[FrameRef(source_id="v5", frame=0)],
            transform_id="t0a1b2c3",
        )
    )
    rows += [
        ProvenanceRow(
            out_frame=i,
            rendition="4x5",
            kind="still",
            sources=[FrameRef(source_id="photo_portrait", frame=0)],
            transform_id="t1111111",
        )
        for i in range(2)
    ]
    return rows


def test_round_trip_keeps_every_row(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    rows = _rows()
    assert write_provenance(rows, path) == len(rows)
    assert list(read_provenance(path)) == rows
    assert not (tmp_path / "provenance.csv.tmp").exists()


def test_file_layout_matches_the_contract(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    write_provenance(_rows(), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(PROVENANCE_COLUMNS)
    assert lines[1] == "0,9x16,clip,talk,8,t3f9a1c0"
    assert lines[4] == "3,9x16,blend,talk+v5,11+0,t81c2d4e"


def test_rendition_filter_and_counts(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    write_provenance(_rows(), path)
    still = list(read_provenance(path, rendition="4x5"))
    assert [r.out_frame for r in still] == [0, 1]
    assert all(r.kind == "still" for r in still)
    assert count_rows(path) == {"9x16": 5, "4x5": 2}


def test_blend_rows_list_the_outgoing_source_first(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    write_provenance(_rows(), path)
    blend = next(r for r in read_provenance(path) if r.kind == "blend")
    assert [s.source_id for s in blend.sources] == ["talk", "v5"]
    assert blend.source_id == "talk+v5" and blend.source_frame == "11+0"


def test_missing_file_is_not_found(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        list(read_provenance(tmp_path / "nothing.csv"))
    with pytest.raises(NotFound):
        count_rows(tmp_path / "nothing.csv")


@pytest.mark.parametrize(
    "text",
    [
        "frame,rendition\n0,9x16\n",
        ",".join(PROVENANCE_COLUMNS) + "\n0,9x16,clip,talk,8\n",
        ",".join(PROVENANCE_COLUMNS) + "\n0,9x16,blend,talk+v5,8,t0000000\n",
        ",".join(PROVENANCE_COLUMNS) + "\nzero,9x16,clip,talk,8,t0000000\n",
        ",".join(PROVENANCE_COLUMNS) + "\n0,9x16,photo,talk,8,t0000000\n",
    ],
)
def test_malformed_files_are_invalid(tmp_path: Path, text: str) -> None:
    path = tmp_path / "provenance.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidInput):
        list(read_provenance(path))


def test_bytes_that_are_not_utf8_are_invalid(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    path.write_bytes(b"\xff\xfe" + ",".join(PROVENANCE_COLUMNS).encode() + b"\n")
    with pytest.raises(InvalidInput):
        list(read_provenance(path))
    with pytest.raises(InvalidInput):
        count_rows(path)


def test_counts_need_the_header(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    path.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(InvalidInput):
        count_rows(path)


def test_empty_file_writes_only_the_header(tmp_path: Path) -> None:
    path = tmp_path / "provenance.csv"
    assert write_provenance([], path) == 0
    assert list(read_provenance(path)) == []
    assert count_rows(path) == {}

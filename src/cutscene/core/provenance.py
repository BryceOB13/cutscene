"""``provenance.csv``: one row per output frame per rendition, saying where the frame came from.

The file has the header :data:`cutscene.schemas.render.PROVENANCE_COLUMNS`::

    out_frame,rendition,kind,source_id,source_frame,transform_id
    0,9x16,clip,talk,8,t3f9a1c0
    271,9x16,blend,talk+v5,204+0,t81c2d4e

``kind`` is ``clip``, ``still``, ``card``, ``graphic`` or ``blend``. A blend row
joins its source ids and its source frames with ``+`` in matching order, the
outgoing source first. ``transform_id`` is a key into the receipt's
``transforms`` table, which holds the crop, scale, look and route behind the
frame. Module M5 writes the file; the provenance check (M8) and the benchmark
read it.

Error codes: none of its own. A file that does not parse raises
:class:`cutscene.errors.InvalidInput`; a missing file raises
:class:`cutscene.errors.NotFound`.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path

from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.render import PROVENANCE_COLUMNS, FrameRef, ProvenanceRow

__all__ = ["count_rows", "read_provenance", "write_provenance"]


def write_provenance(rows: Iterable[ProvenanceRow], path: Path) -> int:
    """Write rows to ``path`` as CSV with the standard header and return how many were written.

    Rows are written in the order given. The file is written to a temporary
    name beside ``path`` and renamed into place, so a reader never sees half a
    file.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PROVENANCE_COLUMNS)
        for row in rows:
            writer.writerow(
                (
                    row.out_frame,
                    row.rendition,
                    row.kind,
                    row.source_id,
                    row.source_frame,
                    row.transform_id,
                )
            )
            count += 1
    tmp.replace(path)
    return count


def _parse(line_no: int, record: list[str], path: Path) -> ProvenanceRow:
    if len(record) != len(PROVENANCE_COLUMNS):
        raise InvalidInput(
            f"{path.name} line {line_no} has {len(record)} cells, expected {len(PROVENANCE_COLUMNS)}",
            fix="regenerate the file with a render",
        )
    out_frame, rendition, kind, source_ids, source_frames, transform_id = record
    ids = source_ids.split("+")
    frames = source_frames.split("+")
    if len(ids) != len(frames):
        raise InvalidInput(
            f"{path.name} line {line_no} lists {len(ids)} source id(s) and {len(frames)} frame(s)",
            fix="regenerate the file with a render",
        )
    try:
        return ProvenanceRow(
            out_frame=int(out_frame),
            rendition=rendition,
            kind=kind,
            sources=[FrameRef(source_id=i, frame=int(f)) for i, f in zip(ids, frames, strict=True)],
            transform_id=transform_id,
        )
    except ValueError as exc:
        raise InvalidInput(
            f"{path.name} line {line_no} does not parse: {exc}",
            fix="regenerate the file with a render",
        ) from None


def read_provenance(path: Path, *, rendition: str | None = None) -> Iterator[ProvenanceRow]:
    """Yield the rows of a ``provenance.csv`` in file order, optionally for one rendition only.

    Raises :class:`NotFound` when the file is missing and
    :class:`InvalidInput` when the header or a row does not parse.
    """
    for line_no, record in _records(path):
        if not record:
            continue
        if rendition is not None and len(record) > 1 and record[1] != rendition:
            continue
        yield _parse(line_no, record, path)


def count_rows(path: Path) -> dict[str, int]:
    """Rows per rendition, in the order renditions first appear in the file."""
    counts: dict[str, int] = {}
    for _line_no, record in _records(path):
        if len(record) < 2:
            continue
        counts[record[1]] = counts.get(record[1], 0) + 1
    return counts


def _records(path: Path) -> Iterator[tuple[int, list[str]]]:
    """The CSV records after the header, with their line numbers.

    Raises :class:`NotFound` for a missing file and :class:`InvalidInput`
    for a wrong header, bytes that are not UTF-8, or a malformed CSV line.
    """
    path = Path(path)
    if not path.is_file():
        raise NotFound(f"provenance file {path.name} does not exist", details={"path": str(path)})
    line_no = 1
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(header) != PROVENANCE_COLUMNS:
                raise InvalidInput(
                    f"{path.name} does not start with the header {','.join(PROVENANCE_COLUMNS)}",
                    fix="regenerate the file with a render",
                )
            for line_no, record in enumerate(reader, start=2):
                yield line_no, record
    except (UnicodeDecodeError, csv.Error) as exc:
        raise InvalidInput(
            f"{path.name} does not parse after line {line_no}: {exc}",
            fix="regenerate the file with a render",
        ) from None

"""SubRip (.srt) and WebVTT (.vtt): caption cues in and out.

Export writes one file from ``edl.captions.cues``. Each cue's times are first
snapped to the timeline's frame grid (``edl.seconds_to_frame``), the grid the
burn-in uses, and then written to the millisecond, so a player shows each
cue on the same frames the render does. Emphasis becomes plain text and
styling is dropped. The round trip parses the written file back and compares
every cue's text, and its times within 1 ms. The file is written by
temporary file and rename and read back through the configuration's read
roots, so a link at its name is refused and never followed.

Parsing reads files other tools wrote: a byte-order mark, CRLF line ends,
missing cue numbers, VTT cue settings, ``NOTE``, ``STYLE`` and ``REGION``
blocks, and markup (``<i>``, ``<c.x>``, ``{\\an8}``) are accepted, and markup
is removed from the text. The context pack importer (M10) reads past caption
files with :func:`parse_srt`.

Error codes: ``no_cues`` (export of an edit with no caption cue on the
timeline), ``invalid_input`` (a file that is not SRT or VTT, or a cue that
edl/1 cannot hold).
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from pathlib import Path

from cutscene.connectors._plan import (
    FidelityBuilder,
    exported_file,
    read_text,
    snapped_cues,
    write_text,
)
from cutscene.core.edl import Cue, format_fps, layout, seconds_to_frame, to_fraction
from cutscene.errors import InvalidInput
from cutscene.schemas.export import ExportRequest, ExportResult, RoundTrip

__all__ = [
    "OPTIONS",
    "compare_cues",
    "cues_to_srt",
    "cues_to_vtt",
    "export",
    "parse_srt",
    "parse_vtt",
    "planned_files",
]

OPTIONS: dict[str, str] = {}
"""Options the srt and vtt targets take: none."""

_STAMP = r"(?:(\d+):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
_TIMING = re.compile(rf"^\s*{_STAMP}\s*-->\s*{_STAMP}")
_TAG = re.compile(r"<[^>\n]*>")
_SRT_TAG = re.compile(
    r"</?(?:b|i|u|s|font|c|v|lang|ruby|rt)(?:[.\s][^<>\n]*)?>|<\d{1,2}:\d{2}[:.,\d]*>",
    re.IGNORECASE,
)
"""Markup SubRip files carry: ``b``, ``i``, ``u``, ``s``, ``font``, the WebVTT
tags some tools leave in SRT, and karaoke time stamps. SRT has no escape for
``<``, so any other text in angle brackets, such as ``a < b > c``, is caption
text and stays."""
_ASS = re.compile(r"\{\\[^}\n]*\}")
_MAX_TEXT = 300


def _ms(seconds: float) -> int:
    return max(0, round(to_fraction(seconds) * 1000))


def _stamp(ms: int, sep: str) -> str:
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def _lines(text: str) -> list[str]:
    """A cue's text as the lines a caption file holds: no blank lines, no surrounding spaces."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [line.strip() for line in raw if line.strip()]
    return lines or [text.strip()]


def _vtt_escape(line: str) -> str:
    return line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cues_to_srt(cues: Sequence[Cue]) -> str:
    """Cues as SubRip text: numbered blocks, ``HH:MM:SS,mmm`` times, a blank line between blocks."""
    blocks = []
    for n, cue in enumerate(cues, start=1):
        start, end = _stamp(_ms(cue.from_), ","), _stamp(_ms(cue.to), ",")
        blocks.append(f"{n}\n{start} --> {end}\n" + "\n".join(_lines(cue.text)) + "\n")
    return "\n".join(blocks)


def cues_to_vtt(cues: Sequence[Cue]) -> str:
    """Cues as WebVTT text: the ``WEBVTT`` header, then numbered cues with ``HH:MM:SS.mmm`` times and escaped text."""
    blocks = ["WEBVTT\n"]
    for n, cue in enumerate(cues, start=1):
        start, end = _stamp(_ms(cue.from_), "."), _stamp(_ms(cue.to), ".")
        text = "\n".join(_vtt_escape(line) for line in _lines(cue.text))
        blocks.append(f"{n}\n{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def _seconds(groups: Sequence[str | None]) -> float:
    hours = int(groups[0]) if groups[0] else 0
    millis = (groups[3] or "0").ljust(3, "0")[:3]
    return round(
        hours * 3600 + int(groups[1] or 0) * 60 + int(groups[2] or 0) + int(millis) / 1000, 3
    )


def _clean(line: str, *, vtt: bool) -> str:
    if vtt:
        text = html.unescape(_ASS.sub("", _TAG.sub("", line))).replace("\u00a0", " ")
    else:
        text = _ASS.sub("", _SRT_TAG.sub("", line))
    return text.strip()


def _shown(text: str, *, vtt: bool) -> str:
    """A cue's text as a reader of the written file shows it: its lines, and for SRT without the markup SRT cannot escape."""
    lines = _lines(text)
    if not vtt:
        lines = [cleaned for line in lines if (cleaned := _clean(line, vtt=False))]
    return "\n".join(lines)


def _parse(text: str, *, vtt: bool) -> list[Cue]:
    body = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    lines = body.split("\n")
    kind = "VTT" if vtt else "SRT"
    if vtt and not (lines and lines[0].strip().startswith("WEBVTT")):
        raise InvalidInput(
            "the text is not WebVTT: its first line is not WEBVTT",
            fix="start the file with the line WEBVTT, or parse it as SRT",
        )
    cues: list[Cue] = []
    i = 0
    while i < len(lines):
        match = _TIMING.match(lines[i])
        if match is None:
            i += 1
            continue
        groups = match.groups()
        start, end = _seconds(groups[:4]), _seconds(groups[4:])
        i += 1
        text_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            if _TIMING.match(lines[i]):
                break
            cleaned = _clean(lines[i], vtt=vtt)
            if cleaned:
                text_lines.append(cleaned)
            i += 1
        number = len(cues) + 1
        if not text_lines:
            continue
        joined = "\n".join(text_lines)
        if end <= start:
            raise InvalidInput(
                f"{kind} cue {number} ends at {end:.3f} s, not after its start at {start:.3f} s",
                fix=f"make cue {number} end after it starts",
            )
        if len(joined) > _MAX_TEXT:
            raise InvalidInput(
                f"{kind} cue {number} holds {len(joined)} characters; an edl/1 cue holds at most {_MAX_TEXT}",
                fix=f"split cue {number} into cues of at most {_MAX_TEXT} characters",
            )
        cues.append(Cue.model_validate({"from": start, "to": end, "text": joined}))
    if not cues and not vtt and body.strip():
        raise InvalidInput(
            f"no {kind} cue was found: no line holds a time range such as 00:00:01,000 --> 00:00:02,000",
            fix=f"pass the text of a {kind} file",
        )
    return cues


def parse_srt(text: str) -> list[Cue]:
    """Cues from SubRip text, in file order. Raises ``InvalidInput`` for a cue edl/1 cannot hold."""
    return _parse(text, vtt=False)


def parse_vtt(text: str) -> list[Cue]:
    """Cues from WebVTT text, in file order. Raises ``InvalidInput`` when the header is missing."""
    return _parse(text, vtt=True)


def compare_cues(
    written: Sequence[Cue], read: Sequence[Cue], fps_text: str, *, vtt: bool = False
) -> tuple[bool, str]:
    """Compare cues read back from a file with the cues written: count, text, and times within 1 ms.

    The text compared is what the file shows: for SRT (``vtt`` false), SRT
    markup such as ``<i>`` in a cue's text is read as markup, because SRT has
    no way to escape it.
    """
    from cutscene.core.edl import parse_fps

    fps = parse_fps(fps_text)
    if len(written) != len(read):
        return False, f"{len(read)} cue(s) read back where {len(written)} were written"
    bad: list[str] = []
    for n, (w, r) in enumerate(zip(written, read, strict=True)):
        if _shown(w.text, vtt=vtt) != r.text:
            bad.append(f"cue {n} text")
        for label, a, b in (("start", w.from_, r.from_), ("end", w.to, r.to)):
            if abs(a - b) > 0.001 + 1e-9 or seconds_to_frame(a, fps) != seconds_to_frame(b, fps):
                bad.append(f"cue {n} {label} {b:.3f} s, written {a:.3f} s")
    if bad:
        return False, f"{len(bad)} difference(s), first: {bad[0]}"
    return True, f"{len(written)} of {len(written)} cues match in text, and in time within 1 ms"


def _article(kind: str) -> str:
    return "an" if kind == "SRT" else "a"


def _path(request: ExportRequest) -> Path:
    ext = ".vtt" if request.target == "vtt" else ".srt"
    return request.out_dir / f"{request.name}{ext}"


def planned_files(request: ExportRequest) -> list[Path]:
    """The one caption file an export writes: ``<name>.srt`` or ``<name>.vtt``."""
    return [_path(request)]


def export(request: ExportRequest) -> ExportResult:
    """Write the captions of the request's edit as SRT or VTT, parse the file back and compare."""
    edl = request.edl
    vtt = request.target == "vtt"
    kind = "VTT" if vtt else "SRT"
    if edl.captions is None or not edl.captions.cues:
        raise InvalidInput(
            f"the edit has no caption cues, so there is nothing to write as {kind}",
            code="no_cues",
            fix='add captions.cues, such as [{"from": 0.0, "to": 1.5, "text": "..."}], or export to otio or fcpxml',
        )
    lay = layout(edl)
    cues, notes = snapped_cues(edl, lay)
    if not cues:
        raise InvalidInput(
            f"none of the {len(edl.captions.cues)} caption cues covers a frame of the {lay.duration_s:.3f} s timeline",
            code="no_cues",
            fix=f"give the cues times from 0 to {lay.duration_s:.3f} s",
        )
    path = _path(request)
    config = request.config
    text = cues_to_vtt(cues) if vtt else cues_to_srt(cues)
    write_text(path, text, config, overwrite=request.overwrite)
    fps = format_fps(lay.fps)
    read = (parse_vtt if vtt else parse_srt)(read_text(path, config))
    ok, found = compare_cues(cues, read, fps, vtt=vtt)
    round_trip = RoundTrip(
        ok=ok,
        detail=f"Parsed back: {found}.",
        checked=["cue count", "cue text", "cue times"],
    )
    fidelity = FidelityBuilder(edl)
    fidelity.put(
        "caption",
        ["cues"],
        "kept",
        f"cue text and times on the {fps} frame grid, to the millisecond",
    )
    if any(cue.emphasis for cue in edl.captions.cues):
        fidelity.put("caption", ["emphasis"], "approximated", "written as plain text")
    fidelity.put(
        "caption", ["style"], "dropped", f"styling is not part of {_article(kind)} {kind} file"
    )
    fidelity.put_rest("dropped", f"{_article(kind)} {kind} file holds caption cues only")
    return ExportResult(
        target="vtt" if vtt else "srt",
        files=[exported_file(path, "captions", config)],
        fidelity=fidelity.build(),
        round_trip=round_trip,
        notes=notes,
    )

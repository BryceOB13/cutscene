"""The revision round: did a revised cut answer its notes, in the right direction, and touch nothing else?

Module B1 (docs/internals/contracts.md section 8; DESIGN.md section 11.7). Every model gets
the same base cut and the same ``notes/1`` file. :func:`revision_checks`
compares the base and revised edit lists and returns four hard outcomes,
layer ``brief``:

- ``revision_answered``: every note has an answer whose status is ``done`` or
  ``partly``, and ``notes.edl_sha256``, when set, is the base edit's hash.
- ``revision_direction``: each answered note changed what its ``segment`` or
  time range names, the way ``FIX_TYPES`` says for its ``fix``, measured on
  the two edits. A note of fix type ``other`` is skipped and counted.
- ``revision_untouched``: every segment, overlay, caption cue and audio bus no
  note names is unchanged. Segments, overlays and buses compare by canonical
  JSON; an overlay or cue whose numeric times moved only because a named
  segment changed length compares by its length and content. A cue is matched
  by its index.
- ``revision_voice_unchanged``: when every note's ``fix`` is ``music``, the
  voice stem's sha256 is equal in the two receipts; skipped otherwise.

What a time-range note names depends on its fix type: segment fixes name the
segments that overlap the range; caption fixes name the cues that overlap it;
``music`` names the music bus; ``audio_level`` names every bus and the
segments in the range; ``sfx`` the sound effects in it; ``overlay`` the
overlays in it; ``add`` lets new items appear in it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cutscene.core import edl as e
from cutscene.schemas.notes import Note, Notes
from cutscene.schemas.render import Receipt
from cutscene.schemas.results import CheckOutcome

__all__ = [
    "REVISION_CHECKS",
    "all_music",
    "revision_checks",
    "revision_checks_from_files",
    "revision_detail",
    "scored_notes",
]

REVISION_CHECKS = (
    "revision_answered",
    "revision_direction",
    "revision_untouched",
    "revision_voice_unchanged",
)

SEGMENT_FIXES = frozenset(
    {
        "trim_start",
        "trim_end",
        "extend_start",
        "extend_end",
        "remove",
        "replace",
        "reorder",
        "reframe",
        "regrade",
        "retime",
    }
)
CAPTION_FIXES = frozenset({"caption_text", "caption_timing"})
_EPS = 1e-6


def _canon(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", by_alias=True, exclude_none=True)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _seg_spans(edl: e.Edl) -> dict[str, tuple[float, float]]:
    lay = e.layout(edl)
    return {
        s.id: (e.frame_to_seconds(s.start_frame, lay.fps), e.frame_to_seconds(s.end_frame, lay.fps))
        for s in lay.spans
    }


def _overlaps(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) - max(a0, b0) > _EPS


def _ov_span(edl: e.Edl, ov: Any) -> tuple[float, float] | None:
    lay = e.layout(edl)
    cues = [c.from_ for c in edl.captions.cues] if edl.captions else None
    try:
        return e.resolve_time(ov.from_, lay, cue_starts=cues), e.resolve_time(
            ov.to, lay, cue_starts=cues
        )
    except Exception:
        return None


def _named_segments(note: Note, edl: e.Edl) -> set[str]:
    if note.segment is not None:
        return {note.segment}
    assert note.from_ is not None and note.to is not None
    return {sid for sid, (a, b) in _seg_spans(edl).items() if _overlaps(a, b, note.from_, note.to)}


def _named_cues(note: Note, edl: e.Edl) -> set[int]:
    if edl.captions is None:
        return set()
    if note.from_ is None or note.to is None:
        span = _seg_spans(edl).get(note.segment or "")
        if span is None:
            return set()
        lo, hi = span
    else:
        lo, hi = note.from_, note.to
    return {i for i, c in enumerate(edl.captions.cues) if _overlaps(c.from_, c.to, lo, hi)}


def _named_overlays(note: Note, edl: e.Edl) -> set[str]:
    lo, hi = _range(note, edl)
    out = set()
    for i, ov in enumerate(edl.overlays):
        span = _ov_span(edl, ov)
        if span is not None and _overlaps(span[0], span[1], lo, hi):
            out.add(ov.id or f"#{i}")
    return out


def _range(note: Note, edl: e.Edl) -> tuple[float, float]:
    if note.from_ is not None and note.to is not None:
        return note.from_, note.to
    return _seg_spans(edl).get(note.segment or "", (0.0, 0.0))


class _Names:
    def __init__(self) -> None:
        self.segments: set[str] = set()
        self.cues: set[int] = set()
        self.overlays: set[str] = set()
        self.buses: set[str] = set()
        self.add_ranges: list[tuple[float, float]] = []


def _names(notes: Iterable[Note], base: e.Edl) -> _Names:
    out = _Names()
    for note in notes:
        fix = note.fix
        if fix in SEGMENT_FIXES or fix == "other":
            out.segments |= (
                _named_segments(note, base) if (note.segment or note.from_ is not None) else set()
            )
        if fix in CAPTION_FIXES:
            out.cues |= _named_cues(note, base)
        if fix == "music":
            out.buses.add("music")
        if fix == "audio_level":
            out.buses |= {"voice", "ambience", "music", "sfx", "master"}
            out.segments |= _named_segments(note, base)
        if fix == "sfx":
            out.buses.add("sfx")
        if fix == "overlay":
            out.overlays |= _named_overlays(note, base)
        if fix == "add":
            out.add_ranges.append(_range(note, base))
    return out


# ---------------------------------------------------------------- direction


def _segment(edl: e.Edl, sid: str) -> Any:
    for seg in edl.video:
        if seg.id == sid:
            return seg
    return None


def _duration(seg: Any) -> float:
    return float(e.segment_duration(seg))


def _direction(note: Note, base: e.Edl, revised: e.Edl) -> bool:
    fix = note.fix
    if fix in SEGMENT_FIXES:
        ids = _named_segments(note, base)
        if not ids:
            return False
        return any(
            _segment_moved(fix, _segment(base, sid), _segment(revised, sid), base, revised, sid)
            for sid in ids
        )
    if fix in CAPTION_FIXES:
        idx = _named_cues(note, base)
        bc = base.captions.cues if base.captions else []
        rc = revised.captions.cues if revised.captions else []
        if not idx:
            return False
        for i in idx:
            if i >= len(rc):
                return True
            if fix == "caption_text" and (
                rc[i].text != bc[i].text or rc[i].emphasis != bc[i].emphasis
            ):
                return True
            if fix == "caption_timing" and (
                abs(rc[i].from_ - bc[i].from_) > _EPS or abs(rc[i].to - bc[i].to) > _EPS
            ):
                return True
        return False
    if fix == "music":
        return _canon(base.audio.music) != _canon(revised.audio.music)
    if fix == "audio_level":
        if _canon(base.audio) != _canon(revised.audio):
            return True
        return any(
            getattr(_segment(base, sid), "gain_db", None)
            != getattr(_segment(revised, sid), "gain_db", None)
            for sid in _named_segments(note, base)
        )
    if fix == "sfx":
        lo, hi = _range(note, base)
        return _in_range_items(base.audio.sfx, base, lo, hi) != _in_range_items(
            revised.audio.sfx, revised, lo, hi
        )
    if fix == "overlay":
        lo, hi = _range(note, base)
        return _overlays_in(base, lo, hi) != _overlays_in(revised, lo, hi)
    if fix == "add":
        lo, hi = _range(note, base)
        old_ids = {s.id for s in base.video} | {o.id for o in base.overlays if o.id}
        new_segments = [s for s in revised.video if s.id not in old_ids]
        spans = _seg_spans(revised)
        if any(_overlaps(*spans[s.id], lo, hi) for s in new_segments if s.id in spans):
            return True
        if len(_overlays_in(revised, lo, hi)) > len(_overlays_in(base, lo, hi)):
            return True
        n_base = len(
            [
                c
                for c in (base.captions.cues if base.captions else [])
                if _overlaps(c.from_, c.to, lo, hi)
            ]
        )
        n_rev = len(
            [
                c
                for c in (revised.captions.cues if revised.captions else [])
                if _overlaps(c.from_, c.to, lo, hi)
            ]
        )
        return n_rev > n_base or len(revised.audio.sfx) > len(base.audio.sfx)
    return False


def _segment_moved(fix: str, b: Any, r: Any, base: e.Edl, revised: e.Edl, sid: str) -> bool:
    if fix == "remove":
        return b is not None and r is None
    if b is None or r is None:
        return False
    clip_b = isinstance(b, e.ClipSegment)
    clip_r = isinstance(r, e.ClipSegment)
    if fix == "trim_start":
        return (clip_b and clip_r and r.in_ > b.in_ + _EPS) or _duration(r) < _duration(b) - _EPS
    if fix == "trim_end":
        return (clip_b and clip_r and r.out < b.out - _EPS) or _duration(r) < _duration(b) - _EPS
    if fix == "extend_start":
        return clip_b and clip_r and r.in_ < b.in_ - _EPS
    if fix == "extend_end":
        return clip_b and clip_r and r.out > b.out + _EPS
    if fix == "replace":
        if getattr(b, "source", None) != getattr(r, "source", None):
            return True
        return clip_b and clip_r and (abs(r.in_ - b.in_) > _EPS or abs(r.out - b.out) > _EPS)
    if fix == "reorder":
        return base.segment_index(sid) != revised.segment_index(sid)
    if fix == "reframe":
        return _canon(getattr(b, "crop", None)) != _canon(getattr(r, "crop", None)) or getattr(
            b, "zoom", 1.0
        ) != getattr(r, "zoom", 1.0)
    if fix == "regrade":
        look_b, look_r = getattr(b, "look", None), getattr(r, "look", None)
        if look_b != look_r:
            return True
        return look_b is not None and _canon(base.looks.get(str(look_b))) != _canon(
            revised.looks.get(str(look_r))
        )
    if fix == "retime":
        return (
            _canon(getattr(b, "speed", None)) != _canon(getattr(r, "speed", None))
            or abs(_duration(r) - _duration(b)) > _EPS
        )
    return False


def _in_range_items(items: Iterable[Any], edl: e.Edl, lo: float, hi: float) -> list[str]:
    lay = e.layout(edl)
    out = []
    for item in items:
        try:
            t = e.resolve_time(item.at, lay)
        except Exception:
            continue
        if lo - _EPS <= t <= hi + _EPS:
            out.append(_canon(item))
    return sorted(out)


def _overlays_in(edl: e.Edl, lo: float, hi: float) -> list[str]:
    out = []
    for ov in edl.overlays:
        span = _ov_span(edl, ov)
        if span is not None and _overlaps(span[0], span[1], lo, hi):
            out.append(_canon(ov))
    return sorted(out)


# ---------------------------------------------------------------- untouched


def _moved_only(
    b: Any, r: Any, b_span: tuple[float, float] | None, r_span: tuple[float, float] | None
) -> bool:
    """True when two items differ only in numeric times that kept their length."""
    if b_span is None or r_span is None:
        return False
    if abs((b_span[1] - b_span[0]) - (r_span[1] - r_span[0])) > 1e-3:
        return False
    db = b.model_dump(mode="json", by_alias=True, exclude_none=True)
    dr = r.model_dump(mode="json", by_alias=True, exclude_none=True)
    for key in ("from", "to"):
        if isinstance(db.get(key), (int, float)) and isinstance(dr.get(key), (int, float)):
            db.pop(key)
            dr.pop(key)
    return _canon(db) == _canon(dr)


def _untouched(base: e.Edl, revised: e.Edl, names: _Names) -> list[str]:
    """What changed that no note names, as short labels. Empty when the revision kept to its notes."""
    changed: list[str] = []
    for seg in base.video:
        if seg.id in names.segments:
            continue
        other = _segment(revised, seg.id)
        if other is None or _canon(seg) != _canon(other):
            changed.append(f"segment {seg.id}")
    base_ids = {s.id for s in base.video}
    spans = _seg_spans(revised)
    for seg in revised.video:
        if seg.id in base_ids:
            continue
        if not any(
            _overlaps(*spans.get(seg.id, (0.0, 0.0)), lo, hi) for lo, hi in names.add_ranges
        ):
            changed.append(f"new segment {seg.id}")
    rev_overlays = {(o.id or f"#{i}"): o for i, o in enumerate(revised.overlays)}
    for i, ov in enumerate(base.overlays):
        key = ov.id or f"#{i}"
        if key in names.overlays:
            continue
        other = rev_overlays.get(key)
        if other is None:
            changed.append(f"overlay {key}")
        elif _canon(ov) != _canon(other) and not _moved_only(
            ov, other, _ov_span(base, ov), _ov_span(revised, other)
        ):
            changed.append(f"overlay {key}")
    bc = base.captions.cues if base.captions else []
    rc = revised.captions.cues if revised.captions else []
    for i, cue in enumerate(bc):
        if i in names.cues:
            continue
        if i >= len(rc):
            changed.append(f"cue {i}")
            continue
        other = rc[i]
        same_body = cue.text == other.text and cue.emphasis == other.emphasis
        same_len = abs((cue.to - cue.from_) - (other.to - other.from_)) <= 1e-3
        if not (same_body and same_len):
            changed.append(f"cue {i}")
    if (base.captions is None) != (revised.captions is None):
        changed.append("captions")
    elif base.captions is not None and revised.captions is not None:
        bd = base.captions.model_dump(mode="json", by_alias=True, exclude_none=True)
        rd = revised.captions.model_dump(mode="json", by_alias=True, exclude_none=True)
        bd.pop("cues", None)
        rd.pop("cues", None)
        if _canon(bd) != _canon(rd):
            changed.append("captions")
    buses = {
        "voice": (base.audio.voice, revised.audio.voice),
        "ambience": (base.audio.ambience, revised.audio.ambience),
        "music": (base.audio.music, revised.audio.music),
        "sfx": (base.audio.sfx, revised.audio.sfx),
        "master": (base.audio.master, revised.audio.master),
    }
    for bus, (b, r) in buses.items():
        if bus in names.buses:
            continue
        if _canon(b) != _canon(r):
            changed.append(f"bus {bus}")
    return changed


def _voice_sha(receipt: Receipt | None) -> str | None:
    if receipt is None:
        return None
    for stem in receipt.stems:
        if stem.bus == "voice":
            return stem.sha256
    return None


def revision_detail(base: e.Edl, revised: e.Edl, notes: Notes) -> dict[str, Any]:
    """What the four checks found: unanswered notes, notes that moved the wrong way, and what changed unnamed."""
    unanswered = [
        n.id
        for n in notes.notes
        if (a := notes.answer_for(n.id)) is None or a.status not in ("done", "partly")
    ]
    wrong = []
    skipped = 0
    for note in notes.notes:
        answer = notes.answer_for(note.id)
        if answer is None or answer.status not in ("done", "partly"):
            continue
        if note.fix == "other":
            skipped += 1
            continue
        if not _direction(note, base, revised):
            wrong.append(note.id)
    return {
        "unanswered": unanswered,
        "wrong_direction": wrong,
        "other_skipped": skipped,
        "unnamed_changes": _untouched(base, revised, _names(notes.notes, base)),
        "edl_sha256_matches": notes.edl_sha256 is None or notes.edl_sha256 == e.edl_sha256(base),
    }


def revision_checks(
    base: e.Edl,
    revised: e.Edl,
    notes: Notes,
    *,
    base_receipt: Receipt | None = None,
    revised_receipt: Receipt | None = None,
) -> list[CheckOutcome]:
    """The four revision outcomes, layer ``brief``, all hard, in ``REVISION_CHECKS`` order."""
    found = revision_detail(base, revised, notes)
    answered = not found["unanswered"] and found["edl_sha256_matches"]
    measured = [n for n in notes.notes if n.fix != "other"]
    direction: bool | None = not found["wrong_direction"] if measured else None
    untouched = not found["unnamed_changes"]
    voice: bool | None = None
    if notes.notes and all(n.fix == "music" for n in notes.notes):
        a, b = _voice_sha(base_receipt), _voice_sha(revised_receipt)
        voice = a is not None and b is not None and a == b
    return [
        CheckOutcome(name="revision_answered", layer="brief", hard=True, ok=answered),
        CheckOutcome(name="revision_direction", layer="brief", hard=True, ok=direction),
        CheckOutcome(name="revision_untouched", layer="brief", hard=True, ok=untouched),
        CheckOutcome(name="revision_voice_unchanged", layer="brief", hard=True, ok=voice),
    ]


def scored_notes(given: Path, answered: Path | None) -> Notes:
    """The harness's own notes with only the ``answers`` of the agent's ``notes.json``.

    ``given`` is the harness's copy of the notes. The agent's file supplies
    answers and nothing else, so an agent cannot pass by rewriting or
    dropping notes. A missing or unreadable agent file gives no answers.
    """
    notes = Notes.model_validate_json(Path(given).read_text(encoding="utf-8"))
    if answered is None or not Path(answered).is_file():
        return notes
    try:
        theirs = Notes.model_validate_json(Path(answered).read_text(encoding="utf-8"))
    except ValueError:
        return notes
    return notes.model_copy(update={"answers": theirs.answers})


def all_music(notes: Notes) -> bool:
    """True when every note's fix is ``music``: the case where ``revision_voice_unchanged`` is measured."""
    return bool(notes.notes) and all(n.fix == "music" for n in notes.notes)


def revision_checks_from_files(
    base_edl: Path,
    base_notes: Path,
    revised: e.Edl,
    answered_notes: Path | None,
    *,
    base_receipt: Path | None = None,
    revised_receipt: Path | None = None,
) -> list[CheckOutcome]:
    """:func:`revision_checks` from the harness's base files, the revised edit and the agent's answers.

    ``base_edl`` and ``base_notes`` are the harness's copies, never the
    agent's. A receipt path that does not exist counts as no receipt.
    """
    from cutscene.core.render.receipt import load_receipt

    base = e.load_edl(json.loads(Path(base_edl).read_text(encoding="utf-8")))
    notes = scored_notes(base_notes, answered_notes)

    def receipt(path: Path | None) -> Receipt | None:
        return load_receipt(path) if path is not None and Path(path).is_file() else None

    return revision_checks(
        base,
        revised,
        notes,
        base_receipt=receipt(base_receipt),
        revised_receipt=receipt(revised_receipt),
    )

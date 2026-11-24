"""Brief checks: what the task asked for in words.

``must_say`` and ``names_spelled`` compare text without case and punctuation
(``names_spelled`` keeps case, since the spelling is the point).
``end_card``, ``renditions_present`` and ``report`` read the edit list and
the output folder.
"""

from __future__ import annotations

import re
from pathlib import Path

from cutscene.core.checks import base
from cutscene.core.checks.base import CheckContext, Skip, outcome, register, threshold
from cutscene.core.checks.content import words_for
from cutscene.schemas.checks import CheckResult
from cutscene.schemas.task import CheckSetEntry

__all__ = ["edit_distance", "shown_texts"]


def shown_texts(ctx: CheckContext) -> list[tuple[str, float | None, float | None]]:
    """Every text the edit shows, as ``(text, from, to)``: cues, text overlays and cards.

    Cue times are output seconds; overlay and card times are ``None`` because
    only cue times matter to the checks that read them.
    """
    out: list[tuple[str, float | None, float | None]] = []
    edl = ctx.edl
    if edl is None:
        return out
    if edl.captions is not None:
        for cue in edl.captions.cues:
            out.append((cue.text, float(cue.from_), float(cue.to)))
    for ov in edl.overlays:
        if ov.kind == "text":
            out.append((ov.text, None, None))
    for seg in edl.video:
        if seg.kind == "card":
            for text in (seg.text, seg.sub):
                if text:
                    out.append((text, None, None))
    return out


@register("must_say", needs=("transcript",))
def check_must_say(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Each required sentence is spoken in the output or shown on screen, word for word."""
    phrases = list(threshold(ctx, entry, "must_say") or [])
    spoken = [tok for w in words_for(ctx) for tok in base.words_of(w.word)]
    shown = [base.words_of(text) for text, _, _ in shown_texts(ctx)]
    missing = []
    for phrase in phrases:
        want = base.words_of(str(phrase))
        if base.contains_sequence(spoken, want) or any(
            base.contains_sequence(s, want) for s in shown
        ):
            continue
        missing.append(str(phrase))
    ok = not missing
    detail = (
        f"All {len(phrases)} required sentences are spoken or shown."
        if ok
        else f"{len(missing)} of {len(phrases)} required sentences are neither spoken nor shown, first: '{missing[0][:60]}'."
    )
    return [
        outcome(
            entry,
            ok,
            measured=f"{len(phrases) - len(missing)}/{len(phrases)}",
            wanted=f"{len(phrases)}/{len(phrases)}",
            detail=detail,
        )
    ]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_TOKEN = re.compile(r"[0-9A-Za-zÀ-ɏ'’]+")


def _near(token: str, want: str) -> bool:
    """True when ``token`` reads as a misspelling of ``want``: the same word with other case, or a small edit."""
    a, b = token.lower(), want.lower()
    if a == b:
        return token != want
    limit = 1 if len(b) <= 5 else 2
    return a[:1] == b[:1] and edit_distance(a, b) <= limit


def _misspellings(text: str, name: str) -> tuple[int, list[str]]:
    """Exact occurrences of ``name`` in ``text`` and the near misses found."""
    tokens = _TOKEN.findall(text)
    parts = _TOKEN.findall(name)
    n = len(parts)
    exact, wrong = 0, []
    if n == 0:
        return 0, []
    for i in range(len(tokens) - n + 1):
        window = tokens[i : i + n]
        if window == parts:
            exact += 1
        elif all(t == p or _near(t, p) for t, p in zip(window, parts, strict=False)):
            wrong.append(" ".join(window))
    return exact, wrong


@register("names_spelled", needs=("transcript",))
def check_names_spelled(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """Every listed name appears with exactly its spelling wherever it is shown.

    A shown text with a near miss (another case, or one or two letters off)
    fails. When the name is spoken and a cue is on screen at that moment, the
    cue must show the name exactly.
    """
    names = [str(n) for n in (threshold(ctx, entry, "names_spelled") or [])]
    texts = shown_texts(ctx)
    words = words_for(ctx)
    problems: list[str] = []
    for name in names:
        for text, _, _ in texts:
            _, wrong = _misspellings(text, name)
            problems.extend(f"'{w}' for '{name}'" for w in wrong)
        want = base.words_of(name)
        heard = [(tok, w.start) for w in words for tok in base.words_of(w.shown)]
        n = len(want)
        for i in range(len(heard) - n + 1):
            if [tok for tok, _ in heard[i : i + n]] != want:
                continue
            t = heard[i][1]
            cues = [txt for txt, a, b in texts if a is not None and b is not None and a <= t <= b]
            if cues and not any(_misspellings(txt, name)[0] for txt in cues):
                problems.append(f"'{name}' spoken at {t:.2f} s is not shown with that spelling")
    ok = not problems
    detail = (
        f"All {len(names)} names are spelled as listed wherever they are shown."
        if ok
        else f"{len(problems)} misspellings: {problems[0]}."
    )
    return [
        outcome(
            entry,
            ok,
            measured={"names": len(names), "misspelled": len(problems)},
            wanted={"misspelled": 0},
            detail=detail,
        )
    ]


@register("end_card", needs=("edl",))
def check_end_card(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """The last storyline segment is a card."""
    edl = ctx.edl
    assert edl is not None
    last = edl.video[-1].kind if edl.video else None
    ok = last == "card"
    detail = (
        "The edit ends on a card."
        if ok
        else f"The edit ends on a {last or 'nothing'}; end on a card."
    )
    return [outcome(entry, ok, measured=last, wanted="card", detail=detail)]


@register("renditions_present")
def check_renditions_present(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """One delivered file per rendition the spec asks for."""
    wanted = ctx.spec.renditions
    if not wanted:
        return [
            outcome(
                entry,
                bool(ctx.files),
                measured=len(ctx.files),
                wanted=">= 1 file",
                detail=f"{len(ctx.files)} files delivered; the spec names no renditions.",
            )
        ]
    missing = []
    if ctx.receipt is not None:
        missing = [r.id for r in wanted if r.id not in ctx.files]
    else:
        sizes = set()
        for path in ctx.files.values():
            video = base.probe_file(path).video
            if video is not None:
                sizes.add((video.width, video.height))
        missing = [
            r.id for r in wanted if (r.width, r.height) not in sizes and r.id not in ctx.files
        ]
    ok = not missing
    detail = (
        f"All {len(wanted)} renditions are delivered."
        if ok
        else f"Missing {len(missing)} of {len(wanted)} renditions: {', '.join(missing)}."
    )
    return [
        outcome(
            entry,
            ok,
            measured=f"{len(wanted) - len(missing)}/{len(wanted)}",
            wanted=f"{len(wanted)}/{len(wanted)}",
            detail=detail,
        )
    ]


def _report_folder(ctx: CheckContext) -> Path | None:
    if ctx.out_dir is not None:
        return ctx.out_dir
    parents = {p.parent for p in ctx.files.values()}
    return parents.pop() if len(parents) == 1 else None


@register("report")
def check_report(ctx: CheckContext, entry: CheckSetEntry) -> list[CheckResult]:
    """When the spec requires a report, the output folder holds a non-empty REPORT.md."""
    if not bool(threshold(ctx, entry, "require_report")):
        return [outcome(entry, True, detail="The spec does not ask for a report.")]
    folder = _report_folder(ctx)
    if folder is None:
        raise Skip("the files are in more than one folder, so there is no one folder to look in")
    path = base.find_inside(ctx.config, folder, "REPORT.md")
    there = path is not None
    text = (
        ctx.config.read_bytes(path).decode("utf-8", errors="replace").strip()
        if path is not None
        else ""
    )
    ok = bool(text)
    detail = (
        f"REPORT.md holds {len(text.split())} words."
        if ok
        else ("REPORT.md is empty." if there else "The folder has no REPORT.md file of its own.")
    )
    return [
        outcome(
            entry,
            ok,
            measured=len(text.split()) if there else None,
            wanted="non-empty REPORT.md",
            detail=detail,
        )
    ]

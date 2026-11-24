"""Rule on wording: no banned word in text the viewer reads.

Rule ``banned_words``. The list is the pack's ``[copy] banned_words`` plus
the spec's ``banned_words``. Card text and sub lines, text overlays and
caption cues are searched for each entry as a whole word or phrase, without
regard to case.
"""

from __future__ import annotations

import re

from cutscene.core.edl import CardSegment, TextOverlay
from cutscene.core.rules.base import RuleContext, short
from cutscene.schemas.base import pointer

__all__ = ["run"]


def _pattern(word: str) -> re.Pattern[str]:
    words = [re.escape(part) for part in word.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def run(ctx: RuleContext) -> None:
    """Search every visible text for banned words."""
    banned: list[str] = []
    if ctx.pack is not None:
        banned.extend(ctx.pack.pack.copy_.banned_words)
    if ctx.spec is not None:
        banned.extend(ctx.spec.banned_words)
    banned = sorted({w.strip() for w in banned if w.strip()}, key=str.lower)
    if not banned:
        return
    patterns = [(word, _pattern(word)) for word in banned]
    texts: list[tuple[str, str, str]] = []
    for i, seg in enumerate(ctx.edl.video):
        if isinstance(seg, CardSegment):
            if seg.text:
                texts.append((pointer("video", i, "text"), "card text", seg.text))
            if seg.sub:
                texts.append((pointer("video", i, "sub"), "card sub line", seg.sub))
    for i, ov in enumerate(ctx.edl.overlays):
        if isinstance(ov, TextOverlay):
            texts.append((pointer("overlays", i, "text"), "text overlay", ov.text))
    if ctx.edl.captions is not None:
        for k, cue in enumerate(ctx.edl.captions.cues):
            texts.append((pointer("captions", "cues", k, "text"), f"cue {k}", cue.text))
    for path, what, text in texts:
        found = [word for word, pat in patterns if pat.search(text)]
        if not found:
            continue
        cleaned = text
        for _, pat in patterns:
            cleaned = pat.sub("", cleaned)
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", " ".join(cleaned.split()))
        quoted = ", ".join(f'"{w}"' for w in found)
        fix = (
            f"reword it without {quoted}, for example {short(cleaned, 60)}"
            if cleaned.strip(" .,!?;:")
            else f"reword it without {quoted}"
        )
        ctx.error(path, "banned_words", f"{what} {short(text)} holds banned {quoted}", fix)

"""Token counts for text cutscene hands to an agent.

Tool results are re-read by the model on every later turn of a session, so
their size is part of what an edit costs. Tools bound the text they return
with :func:`estimate_tokens`, the registry logs each result's size with it,
and tests measure the real size with :func:`count_tokens`.

:func:`estimate_tokens` needs no tokenizer and gives the same number on every
machine, so a tool's output does not change with what is installed.
:func:`count_tokens` uses tiktoken's ``o200k_base`` encoding when tiktoken is
installed (it is in the ``dev`` extra). That encoding is the comparison point
DESIGN.md section 6 names for the tool list; it is not what any one provider
bills.
"""

from __future__ import annotations

import functools
import json
import math
import re
from typing import Any

__all__ = [
    "count_tokens",
    "estimate_tokens",
    "fit_tokens",
    "json_tokens",
    "truncate_to_tokens",
]

_RUN = re.compile(r"[A-Za-z]+|[0-9]+|\s+|[^\sA-Za-z0-9]+")

# Blocks where o200k_base stays near one token per character even on random
# text drawn from the whole block (measured Nov 24, 2026, 100-character random
# strings, worst of 20): Latin-1 1.03, Latin Extended-A 1.50, Greek, Cyrillic,
# Hebrew and Arabic 1.60, Armenian 1.28, the Indic scripts 1.54, Thai 1.32,
# hiragana 1.26, katakana 1.21. Everywhere else a random character can cost
# as many tokens as it has UTF-8 bytes (Yi, Braille, CJK extension A and
# Cherokee 3.00, Egyptian hieroglyphs 4.00, emoji 2.31), so those count their
# byte length, which byte-level BPE never exceeds.
_DENSE: tuple[tuple[int, int], ...] = (
    (0x00A0, 0x017F),  # Latin-1 Supplement, Latin Extended-A
    (0x0370, 0x058F),  # Greek, Cyrillic, Armenian
    (0x0590, 0x06FF),  # Hebrew, Arabic
    (0x0900, 0x0DFF),  # Devanagari to Sinhala
    (0x0E00, 0x0E7F),  # Thai
    (0x3040, 0x30FF),  # hiragana, katakana
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7A3),  # Hangul syllables
)


def _wide_weight(char: str) -> int:
    code = ord(char)
    for low, high in _DENSE:
        if low <= code <= high:
            return 1
    return len(char.encode("utf-8", "surrogatepass"))


def estimate_tokens(text: str) -> int:
    """A token estimate that needs no tokenizer and is the same on every machine.

    The text is split into runs of letters, digits, whitespace and everything
    else. A run of letters counts 1, plus a quarter for each letter past the
    seventh. A run of digits counts one per three digits. A run of punctuation
    counts one per three characters, at least 1, and each character outside
    ASCII in it counts 1 when its block runs near one token per character
    (Latin-1, Greek, Cyrillic, Hebrew, Arabic, the Indic scripts, Thai, kana,
    the main CJK block, Hangul syllables) and its UTF-8 length otherwise, so
    an emoji counts 4 and a character outside those blocks is never
    undercounted by more than o200k's own worst case. Whitespace counts 1
    when it holds a line break and nothing otherwise; a space character
    outside ASCII counts as any other character outside ASCII.

    Against tiktoken's ``o200k_base`` this lands between 0.95 and 1.09 of the
    exact count on eleven samples (prose, packed transcripts, probe tables,
    edit lists, JSON schemas, Markdown, Python and hex-heavy JSON), where a
    flat bytes-per-token rule ranged from 0.44 to 1.54.
    ``tests/test_tokens.py`` holds the comparison. Random text drawn from the
    main CJK block or from Hangul syllables measures up to 2.4 o200k tokens a
    character, so a quoted value cut by this estimate can run that much over
    in those two blocks; ordinary CJK and Korean text runs near 1.
    """
    if not text:
        return 0
    total = 0.0
    for match in _RUN.finditer(text):
        run = match.group(0)
        first = run[0]
        if first.isascii() and first.isalpha():
            total += 1.0 + max(0.0, (len(run) - 7) / 4.0)
        elif first.isascii() and first.isdigit():
            total += math.ceil(len(run) / 3)
        elif first.isspace():
            total += 1.0 if "\n" in run else 0.0
            total += sum(_wide_weight(char) for char in run if not char.isascii())
        else:
            ascii_count = sum(1 for char in run if char.isascii())
            wide = sum(_wide_weight(char) for char in run if not char.isascii())
            total += max(1.0, wide + ascii_count / 3.0)
    return max(math.ceil(total), 1)


@functools.lru_cache(maxsize=4)
def _encoder(encoding: str) -> Any:
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.get_encoding(encoding)
    except Exception:  # noqa: BLE001 - a missing or unreadable vocabulary file falls back to the estimate
        return None


def count_tokens(text: str, encoding: str = "o200k_base") -> int:
    """Tokens in ``text`` under a tiktoken encoding, or :func:`estimate_tokens` when tiktoken is not usable."""
    if not text:
        return 0
    enc = _encoder(encoding)
    if enc is None:
        return estimate_tokens(text)
    return len(enc.encode(text))


def json_tokens(value: Any, encoding: str = "o200k_base") -> int:
    """Tokens in ``value`` written as compact JSON, the form an MCP client receives."""
    return count_tokens(json.dumps(value, separators=(",", ":"), ensure_ascii=False), encoding)


def truncate_to_tokens(text: str, budget: int) -> tuple[str, bool]:
    """Cut ``text`` at a line break so its estimate fits ``budget`` tokens.

    Returns the text and whether anything was cut. Whole lines are kept; when
    even the first line is over the budget it is cut at a character boundary.
    The estimate is :func:`estimate_tokens`, so the result is the same on
    every machine.
    """
    if budget <= 0:
        return "", bool(text)
    if estimate_tokens(text) <= budget:
        return text, False
    kept: list[str] = []
    used = 0
    for line in text.splitlines(keepends=True):
        size = estimate_tokens(line)
        if used + size > budget:
            break
        kept.append(line)
        used += size
    if kept:
        return "".join(kept).rstrip("\n") + "\n", True
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low], True


def fit_tokens(text: str, budget: int) -> str:
    """``text`` with its middle replaced by ``...`` so its estimate fits ``budget`` tokens.

    For a value quoted back in a message (an id, a key, a tag a caller sent):
    both ends stay readable and the length is held by tokens, not
    characters, so a value in a script that runs one token per character is
    cut as short as a Latin one. Text that already fits is returned as it is.
    """
    if estimate_tokens(text) <= budget:
        return text
    if budget <= 1:
        return "..."
    low, high = 0, len(text)
    while low < high:
        keep = (low + high + 1) // 2
        head = (keep + 1) // 2
        shown = text[:head] + "..." + text[len(text) - (keep - head) :]
        if estimate_tokens(shown) <= budget:
            low = keep
        else:
            high = keep - 1
    head = (low + 1) // 2
    return text[:head] + "..." + text[len(text) - (low - head) :]

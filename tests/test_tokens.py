"""Token estimates: the tokenizer-free estimate against tiktoken, and truncation at a budget."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutscene import tokens

PROSE = (
    "[0.30-1.23] every frame has a receipt and the music sits under the voice\n"
    "[1.86-2.82] so captions land on time and nobody waits for the first word\n"
) * 20
DENSE = json.dumps(
    {
        "count": 41,
        "columns": ["path", "kind", "duration_s", "fps", "width", "height", "rotation", "hdr"],
        "rows": [
            [f"footage/clip_{i:03d}.mov", "video", 12.4 + i, "30000/1001", 2160, 3840, 270, "hlg"]
            for i in range(41)
        ],
    },
    separators=(",", ":"),
)


def test_estimate_is_deterministic_and_monotonic() -> None:
    assert tokens.estimate_tokens("") == 0
    assert tokens.estimate_tokens("word") == 1
    assert tokens.estimate_tokens("two words") == 2
    assert tokens.estimate_tokens("1234567") == 3
    assert tokens.estimate_tokens("a\nb") == 3
    assert tokens.estimate_tokens("deterministic") == 3  # 1 + (13 - 7) / 4, rounded up
    assert tokens.estimate_tokens(PROSE) < tokens.estimate_tokens(PROSE + " more words here")
    assert tokens.estimate_tokens(PROSE) == tokens.estimate_tokens(PROSE)


def test_estimate_against_tiktoken(repo_root: Path) -> None:
    """The estimate stays within 15% of the o200k_base count on the kinds of text tools return."""
    pytest.importorskip("tiktoken")
    hex_heavy = json.dumps(
        {"files": [{"path": f"out/.cache/probe/{i:016x}.json", "n": i * 7919} for i in range(40)]},
        separators=(",", ":"),
    )
    edit_list = (repo_root / "examples" / "edl" / "talking_head.json").read_text(encoding="utf-8")
    samples = {
        "packed transcript": PROSE,
        "probe table": DENSE,
        "edit list, indented": edit_list,
        "edit list, compact": json.dumps(json.loads(edit_list), separators=(",", ":")),
        "schema": (repo_root / "schema" / "notes-1.schema.json").read_text(encoding="utf-8"),
        "hex-heavy JSON": hex_heavy,
        "plain prose": "The renderer turns an edit list into files and writes one row per frame. "
        * 12,
    }
    for label, text in samples.items():
        ratio = tokens.estimate_tokens(text) / tokens.count_tokens(text)
        assert 0.85 <= ratio <= 1.15, (
            f"{label}: the estimate is {ratio:.2f} of the o200k_base count"
        )


def test_count_falls_back_without_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens, "_encoder", lambda encoding: None)
    assert tokens.count_tokens("abcd" * 10) == tokens.estimate_tokens("abcd" * 10)
    assert tokens.count_tokens("") == 0


def test_json_tokens_counts_compact_json() -> None:
    value = {"a": [1, 2, 3], "b": "text"}
    assert tokens.json_tokens(value) == tokens.count_tokens('{"a":[1,2,3],"b":"text"}')


def test_truncate_keeps_whole_lines() -> None:
    text, cut = tokens.truncate_to_tokens(PROSE, 100)
    assert cut is True
    assert 0 < tokens.estimate_tokens(text) <= 100
    assert text.endswith("\n")
    assert all(line in PROSE.splitlines() for line in text.splitlines())
    same, cut = tokens.truncate_to_tokens("short\n", 100)
    assert (same, cut) == ("short\n", False)
    assert tokens.truncate_to_tokens("anything", 0) == ("", True)
    one_line, cut = tokens.truncate_to_tokens("word " * 400, 10)
    assert cut is True
    assert tokens.estimate_tokens(one_line) <= 10 < tokens.estimate_tokens(one_line + "word word")


def test_characters_outside_the_dense_blocks_are_not_undercounted() -> None:
    """An emoji, a hieroglyph or a rare symbol counts its UTF-8 length, so a cut value stays near its budget."""
    hieroglyphs = "".join(chr(0x13000 + i) for i in range(40))
    emoji = "".join(chr(0x1F300 + i) for i in range(40))
    yi = "".join(chr(0xA000 + i) for i in range(40))
    wide_spaces = "　" * 40
    assert tokens.estimate_tokens(hieroglyphs) == 160
    assert tokens.estimate_tokens(emoji) == 160
    assert tokens.estimate_tokens(yi) == 120
    assert tokens.estimate_tokens(wide_spaces) == 120
    assert tokens.estimate_tokens("字" * 40) == 40  # the main CJK block stays at one a character
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("o200k_base")
    for text in (hieroglyphs, emoji, yi, wide_spaces, "é" * 40):
        assert len(enc.encode(text)) <= tokens.estimate_tokens(text), text[:4]
        cut = tokens.fit_tokens(text * 10, 12)
        assert len(enc.encode(cut)) <= 14, (text[:4], cut)

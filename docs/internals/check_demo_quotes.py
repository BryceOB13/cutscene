"""Check that the demo figures quoted in the README and the docs match the demo.

Usage, from the repository root:

    uv run python docs/internals/check_demo_quotes.py                   # against the edit lists
    uv run python docs/internals/check_demo_quotes.py --demo-output F   # and against a real run

Two pages paste the output of ``cutscene demo``: ``README.md`` and
``docs/quickstart.md``. A pasted line looks like::

    render lineup_reel  ok  13.85 s  213 tokens  1 file(s), 245 frames, 8.17 s, ...

Without ``--demo-output`` the frame count, the length and the number of cuts in
every such line are compared with what the edit list in ``examples/demo/``
lays out, which needs no media and no render. The README's gallery captions
and the two reel sections of ``examples/demo/README.md`` are held to the same
numbers. ``make check`` runs this form.

With ``--demo-output FILE`` (the text ``cutscene demo`` printed) the hard-check
and style-target counts are compared too, and the pages must agree with the
run on the cuts that landed on the beat. The CI job runs this form after its
demo step. Wall times, token counts and loudness are left out: they differ by
machine, by install and by where the checkout sits.

Exits 1 and lists every difference when a page is stale.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PAGES = ("README.md", "docs/quickstart.md")
SECTIONS_PAGE = "examples/demo/README.md"
SECTIONS = {"Lineup reel": "lineup_reel", "Ramp reel": "ramp_reel"}
EDITS = ("lineup_reel", "ramp_reel")

LINE = re.compile(r"^render (?P<name>\w+)\s+ok\b(?P<rest>.*)$", re.MULTILINE)
FIELDS = {
    "frames": re.compile(r"(\d+) frames"),
    "seconds": re.compile(r"frames, (\d+\.\d+) s"),
    "cuts_on_beat": re.compile(r"(\d+) of \d+ cuts on the beat"),
    "cuts": re.compile(r"\d+ of (\d+) cuts on the beat"),
    "hard_passed": re.compile(r"hard checks (\d+) of \d+"),
    "hard_total": re.compile(r"hard checks \d+ of (\d+)"),
    "style_met": re.compile(r"style targets (\d+) of \d+"),
    "style_total": re.compile(r"style targets \d+ of (\d+)"),
}
LAYOUT_FIELDS = ("frames", "seconds", "cuts")
CAPTION = re.compile(r"<td[^>]*>(?P<cell>.*?)</td>", re.DOTALL)


def quoted(text: str) -> dict[str, dict[str, str]]:
    """The fields of every pasted render line in ``text``, by edit name."""
    out: dict[str, dict[str, str]] = {}
    for match in LINE.finditer(text):
        row = {}
        for field, pattern in FIELDS.items():
            found = pattern.search(match.group("rest"))
            if found:
                row[field] = found.group(1)
        out[match.group("name")] = row
    return out


def laid_out(name: str) -> dict[str, str]:
    """Frames, seconds and cuts of one demo edit list, as the demo prints them."""
    from cutscene.core.edl import layout, load_edl

    edl = load_edl(str(ROOT / "examples" / "demo" / f"{name}.json"))
    grid = layout(edl)
    return {
        "frames": str(grid.total_frames),
        "seconds": f"{grid.duration_s:.2f}",
        "cuts": str(max(len(grid.spans) - 1, 0)),
    }


def captions(text: str) -> dict[str, dict[str, str]]:
    """Cut and check counts in a README table cell that links one demo edit list."""
    out: dict[str, dict[str, str]] = {}
    for match in CAPTION.finditer(text):
        cell = match.group("cell")
        for name in EDITS:
            if f"examples/demo/{name}.json" not in cell:
                continue
            row = {}
            cuts = re.search(r"(\d+) of (\d+) cuts on the beat", cell)
            if cuts:
                row["cuts_on_beat"], row["cuts"] = cuts.group(1), cuts.group(2)
            hard = re.search(r"(\d+) of (\d+) hard checks", cell)
            if hard:
                row["hard_passed"], row["hard_total"] = hard.group(1), hard.group(2)
            style = re.search(r"(\d+) of (\d+) style targets", cell)
            if style:
                row["style_met"], row["style_total"] = style.group(1), style.group(2)
            out[name] = row
    return out


def sections(text: str) -> dict[str, list[tuple[str, str]]]:
    """Every figure stated under a reel's heading in the demo page, as (field, value) pairs."""
    out: dict[str, list[tuple[str, str]]] = {}
    for part in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        title, _, body = part.partition("\n")
        name = SECTIONS.get(title.strip())
        if name is None:
            continue
        found = [("frames", m.group(1)) for m in re.finditer(r"(\d+) frames\b", body)]
        for m in re.finditer(r"(\d+) of (\d+) cuts on the beat", body):
            found += [("cuts_on_beat", m.group(1)), ("cuts", m.group(2))]
        for m in re.finditer(r"(\d+) of (\d+) hard checks", body):
            found += [("hard_passed", m.group(1)), ("hard_total", m.group(2))]
        for m in re.finditer(r"(\d+) of (\d+) soft style targets", body):
            found += [("style_met", m.group(1)), ("style_total", m.group(2))]
        out[name] = found
    return out


def differences(demo_output: str | None) -> list[str]:
    """Every figure on a page that differs from the edit lists or from the run."""
    want = {name: laid_out(name) for name in EDITS}
    ran = quoted(demo_output) if demo_output is not None else {}
    problems: list[str] = []
    for name in EDITS:
        if demo_output is not None and name not in ran:
            problems.append(f"the demo output has no 'render {name}' line that ended ok")
        for field in LAYOUT_FIELDS:
            got = ran.get(name, {}).get(field)
            if got is not None and got != want[name][field]:
                problems.append(
                    f"the demo printed {field} {got} for {name}; its edit list lays out {want[name][field]}"
                )
    for page in PAGES:
        text = (ROOT / page).read_text(encoding="utf-8")
        rows = quoted(text)
        for name in EDITS:
            if name not in rows:
                problems.append(f"{page}: no pasted 'render {name}' line")
                continue
            for field, value in rows[name].items():
                if field in LAYOUT_FIELDS:
                    expected = want[name][field]
                elif name in ran and field in ran[name]:
                    expected = ran[name][field]
                else:
                    continue
                if value != expected:
                    problems.append(f"{page}: render {name} says {field} {value}; it is {expected}")
        if page != "README.md":
            continue
        for name, row in captions(text).items():
            for field, value in row.items():
                expected = want[name].get(field) or ran.get(name, {}).get(field)
                if expected is not None and value != expected:
                    problems.append(
                        f"{page}: the gallery caption of {name} says {field} {value}; it is {expected}"
                    )
    stated = sections((ROOT / SECTIONS_PAGE).read_text(encoding="utf-8"))
    for name in EDITS:
        if not stated.get(name):
            problems.append(f"{SECTIONS_PAGE}: no figures under the heading of {name}")
        for field, value in stated.get(name, []):
            expected = want[name].get(field) or ran.get(name, {}).get(field)
            if expected is not None and value != expected:
                problems.append(f"{SECTIONS_PAGE}: {name} says {field} {value}; it is {expected}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--demo-output", metavar="FILE", help="text that cutscene demo printed, to compare with"
    )
    args = parser.parse_args(argv)
    output = (
        Path(args.demo_output).read_text(encoding="utf-8") if args.demo_output is not None else None
    )
    problems = differences(output)
    for line in problems:
        print(f"stale: {line}")
    if not problems:
        print("demo figures on the pages are current")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

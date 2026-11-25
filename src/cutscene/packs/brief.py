"""The pack's section of an agent's brief, the ``context/1`` file and the ``pack brief`` and ``pack check`` commands.

:func:`render_brief` turns a loaded pack into Markdown, in this order: a
header with the profile line, the task's limits when a task is given, the
rules in plain words (from ``pack.toml`` and ``rules.md``), the style targets
with units and tolerances, the assets with their roles and ``pack:`` paths,
two or three reference frames, and the corrections from past notes. The text
is cut to ``budget_tokens`` (``cutscene.tokens.estimate_tokens``) at a line
break, and a cut brief says so in its last line. The same pack, task, budget
and profile give the same bytes.

:func:`write_context` writes the ``context/1`` detail file into the cache
namespace ``context``: every target with its tolerance, every asset with its
role, license and sha256, and the corrections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from cutscene.config import Config, cache_key
from cutscene.errors import Contradiction
from cutscene.schemas.base import Model
from cutscene.schemas.cost import DEFAULT_PROFILE, PROFILES, Profile
from cutscene.schemas.pack import STYLE_TARGETS, AssetEntry, PackBundle, StyleTarget, StyleTargets
from cutscene.tokens import estimate_tokens, truncate_to_tokens
from cutscene.tools.registry import ToolContext, command

if TYPE_CHECKING:
    from cutscene.schemas.task import Spec, Task

__all__ = [
    "CONTEXT_CACHE_VERSION",
    "IMAGE_SUFFIXES",
    "MAX_CORRECTIONS",
    "PROFILE_LINES",
    "Brief",
    "ContextFile",
    "render_brief",
    "write_context",
    "write_context_file",
]

PROFILE_LINES: dict[str, str] = {
    "quality_max": "Make the best cut; spend what that takes",
    "token_min": "Use the fewest calls and looks that still pass the checks",
    "token_max": "Use the whole budget: more looks, more passes, more review",
}
"""The one line each profile adds to the brief (docs/internals/contracts.md, M10)."""

MAX_CORRECTIONS = 8
"""Most corrections from past notes a brief carries."""

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
"""Reference files with these suffixes are reference frames."""

CONTEXT_CACHE_VERSION = 1
"""Raised when the context/1 file's content changes for the same brief."""

_MAX_REFERENCE_FRAMES = 3
_UNIT_WORDS = {
    "seconds": "s",
    "cuts per minute": "cuts/min",
    "characters": "chars",
    "beats per minute": "BPM",
    "fraction": "",
    "ratio": "",
}
_MAX_CORRECTION_CHARS = 240

# Targets that matter less for a format go to the end of the list, so a cut brief drops them first.
_LATE_TARGETS: dict[str, frozenset[str]] = {
    "talking_head": frozenset({"cuts_on_beat_share", "tempo_bpm", "slow_motion_share"}),
    "lineup": frozenset(
        {
            "first_word_s",
            "caption_chars_per_line_median",
            "caption_cue_length_median_s",
            "caption_coverage_share",
            "music_under_voice_db",
        }
    ),
    "ramp": frozenset(
        {
            "first_word_s",
            "caption_chars_per_line_median",
            "caption_cue_length_median_s",
            "caption_coverage_share",
            "music_under_voice_db",
        }
    ),
    "grade": frozenset(
        {
            "first_word_s",
            "caption_chars_per_line_median",
            "caption_cue_length_median_s",
            "caption_coverage_share",
            "cuts_on_beat_share",
            "tempo_bpm",
        }
    ),
}


class Brief(Model):
    """A pack's section of the brief, and what it was made from."""

    pack: str = Field(description="The pack, as name@version.")
    text: str = Field(description="The Markdown section.")
    tokens: int = Field(ge=0, description="estimate_tokens(text).")
    truncated: bool = Field(description="True when the text was cut to fit the budget.")
    targets: list[StyleTarget] = Field(description="Every style target, in the order shown.")
    assets: list[AssetEntry] = Field(
        description="Every asset but past notes, with roles; licenses and sha256 are in the detail file."
    )
    reference_frames: list[str] = Field(
        description="Real paths of two or three frames from past work."
    )
    corrections: list[str] = Field(description="From past notes/1, newest first, at most 8.")


class ContextFile(Model):
    """``context/1``: the detail file behind ``load_context``."""

    schema_: Literal["context/1"] = Field(
        default="context/1", alias="schema", description="Format name and major version."
    )
    pack: str = Field(description="The pack, as name@version.")
    targets: list[StyleTarget] = Field(description="Every target with its tolerance.")
    assets: list[AssetEntry] = Field(description="Every asset with its role, license and sha256.")
    corrections: list[str] = Field(description="Corrections from past notes, newest first.")
    reference_frames: list[str] = Field(
        default_factory=list,
        description="The reference frames as paths inside the pack folder.",
    )
    brief: str | None = Field(
        default=None, description="The whole brief, uncut, when the returned brief was cut."
    )


# ---------------------------------------------------------------- formatting


def _num(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _sig(value: float) -> str:
    """Three significant digits, at most three decimals: 38.095 is 38.1, 0.242 stays 0.242."""
    if value == 0:
        return "0"
    digits = max(0, min(3, 2 - math.floor(math.log10(abs(value)))))
    return _num(round(value, digits))


def _pct(share: float) -> str:
    return f"{_num(share * 100)} %"


def _color(bundle: PackBundle, name: str) -> str:
    if name.startswith("#"):
        return name
    hexed = bundle.pack.brand.colors.get(name)
    return f"{name} ({hexed})" if hexed else name


def _pack_ref(entry: AssetEntry) -> str:
    path = entry.path
    if entry.role == "caption_style" and path.startswith("captions/") and path.endswith(".json"):
        path = path[: -len(".json")]
    return f"pack:{path}"


def _one_line(text: str, limit: int = _MAX_CORRECTION_CHARS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[: limit - 3].rsplit(" ", 1)[0]
    return cut + "..."


# ---------------------------------------------------------------- sections


def _header(bundle: PackBundle, profile: Profile) -> list[str]:
    pack = bundle.pack
    lines = [f"## Context pack: {pack.label}"]
    if pack.description:
        lines.append(_one_line(pack.description, 400))
    lines.append(f"Profile {profile}: {PROFILE_LINES[profile]}.")
    lines.append(
        "Files written pack:<path> resolve inside the pack. Use only the files listed under Assets."
    )
    return lines


def _task_lines(task: Task) -> list[str]:
    spec: Spec = task.spec
    lines = ["", f"### Task: {task.id}", _one_line(task.title, 200)]
    from cutscene.schemas.task import FAMILIES

    family = task.family or FAMILIES.get(spec.format)
    lines.append(
        f"- Format {spec.format}"
        + (f", family {family}" if family and family != spec.format else "")
        + ". Where the task and the pack differ, the task wins."
    )
    if spec.renditions:
        lines.append(
            "- Renditions: "
            + ", ".join(f"{r.id} {r.width}x{r.height}" for r in spec.renditions)
            + "."
        )
    if spec.kind == "video":
        length = ""
        if spec.duration_min_s is not None and spec.duration_max_s is not None:
            length = f"Length {_num(spec.duration_min_s)} to {_num(spec.duration_max_s)} s. "
        elif spec.duration_min_s is not None:
            length = f"Length at least {_num(spec.duration_min_s)} s. "
        elif spec.duration_max_s is not None:
            length = f"Length at most {_num(spec.duration_max_s)} s. "
        lines.append(f"- {length}Frame rate {' or '.join(spec.fps_allowed)}.")
        lines.append(
            f"- Loudness {_num(spec.lufs)} LUFS +/- {_num(spec.lufs_tolerance)}, "
            f"true peak at most {_num(spec.true_peak_max_db)} dBTP."
        )
    if spec.end_card:
        lines.append("- The last segment is a card.")
    if spec.speech_at_start_max_s is not None:
        lines.append(f"- Speech starts within {_num(spec.speech_at_start_max_s)} s of the start.")
    if spec.caption_coverage_min is not None:
        lines.append(
            f"- Captions cover at least {_pct(spec.caption_coverage_min)} of spoken words."
        )
    if spec.logo_min_share is not None:
        lines.append(f"- The logo is on screen at least {_pct(spec.logo_min_share)} of the time.")
    if spec.cuts_on_beat_min is not None:
        lines.append(
            f"- At least {_pct(spec.cuts_on_beat_min)} of cuts land within "
            f"{_num(spec.beat_tolerance_s)} s of a beat."
        )
    if spec.ramp_share_min is not None:
        lines.append(f"- At least {_pct(spec.ramp_share_min)} of clips ramp their speed.")
    if spec.min_distinct_sources is not None:
        lines.append(f"- Use at least {spec.min_distinct_sources} different sources.")
    if spec.no_repeat_look:
        lines.append("- Two segments in a row never share a look.")
    if spec.music_under_voice_min_db is not None:
        lines.append(
            f"- Music sits at least {_num(spec.music_under_voice_min_db)} dB under the voice."
        )
    if spec.must_say:
        lines.append("- Must be said or shown word for word: " + "; ".join(spec.must_say) + ".")
    if spec.names_spelled:
        lines.append("- Spell these names as written: " + ", ".join(spec.names_spelled) + ".")
    if spec.banned_words:
        lines.append("- Never use: " + ", ".join(spec.banned_words) + ".")
    if spec.require_report:
        lines.append("- Leave a REPORT.md in the output folder.")
    if spec.photo is not None:
        photo = spec.photo
        lines.append(
            f"- Carousel: {photo.slides_min} to {photo.slides_max} slides at "
            f"{photo.width}x{photo.height}, caption at most {photo.caption_max_chars} characters, "
            f"at most {photo.hashtags_max} hashtags."
        )
    return lines


def _rules_lines(bundle: PackBundle) -> list[str]:
    pack = bundle.pack
    brand, cap, audio, edit = pack.brand, pack.captions, pack.audio, pack.edit
    width, height = pack.canvas.width, pack.canvas.height
    lines = ["", "### Rules"]
    lines.append(
        f"- Pixel values are on a {width}x{height} canvas; on another master multiply them "
        f"by its width / {width}."
    )
    if brand.colors:
        lines.append(
            "- Colors: " + ", ".join(f"{k} {v}" for k, v in sorted(brand.colors.items())) + "."
        )
    if brand.logo is not None:
        logo = brand.logo
        where = f"at x {_num(logo.x)}, y {_num(logo.y)}, {_num(logo.w)} px wide"
        always = (
            ", on screen for the whole edit"
            if logo.on_screen == "always"
            else ", only where an edit asks for it"
        )
        lines.append(f"- Logo pack:{logo.file} {where}{always}.")
    safe = brand.safe_area
    right = safe.right if safe.right is not None else float(width)
    bottom = safe.bottom if safe.bottom is not None else float(height)
    if (safe.left, safe.top, right, bottom) != (0.0, 0.0, float(width), float(height)):
        lines.append(
            f"- Text stays inside x {_num(safe.left)} to {_num(right)}, "
            f"y {_num(safe.top)} to {_num(bottom)}."
        )
    caption = (
        f"- Captions: {_num(cap.size_px)} px, block centered at y {_num(cap.center_y)}, "
        f"at most {cap.max_chars_per_line} characters a line and {cap.max_lines} "
        f"line{'s' if cap.max_lines != 1 else ''}, {cap.case.replace('_', ' ')} case, "
        f"text {_color(bundle, cap.ink)}"
    )
    if cap.outline_px > 0:
        caption += f", {_num(cap.outline_px)} px outline"
    if cap.plate is not None:
        caption += (
            f", on a {_color(bundle, cap.plate.color)} plate at {_pct(cap.plate.opacity)} opacity"
        )
    if cap.emphasis.max_per_cue > 0:
        caption += (
            f"; emphasis in {_color(bundle, cap.emphasis.color)}, at most "
            f"{cap.emphasis.max_per_cue} per cue"
        )
    lines.append(caption + ".")
    if brand.fonts:
        lines.append(
            "- Fonts: " + ", ".join(f"{k} pack:{v}" for k, v in sorted(brand.fonts.items())) + "."
        )
    else:
        lines.append("- No font files: text uses the built-in face.")
    lines.append(
        f"- Audio: master at {_num(audio.lufs)} LUFS, true peak at most "
        f"{_num(audio.true_peak_db)} dBTP, music {_num(audio.music_under_voice_db)} dB under "
        f"the voice while it speaks, voice high-pass at {_num(audio.voice_highpass_hz)} Hz."
    )
    if edit.open_on_first_word:
        lines.append(
            "- A talking cut opens on the speaker's first word, with no silent look before it."
        )
    if edit.jump_cut_punch_in is not None:
        low, high = edit.jump_cut_punch_in
        lines.append(
            f"- A jump cut on one source punches in: zoom {_num(low)} to {_num(high)} "
            "on the second shot."
        )
    if pack.copy_.banned_words:
        lines.append(
            "- Never write these in cards, overlays or captions: "
            + ", ".join(pack.copy_.banned_words)
            + "."
        )
    if pack.copy_.spelling:
        lines.append("- Spell these as written: " + ", ".join(pack.copy_.spelling) + ".")
    lines.extend(_rules_md(bundle.rules_md))
    return lines


def _rules_md(text: str) -> list[str]:
    """rules.md without its title line, its blank runs collapsed and its headings made bold."""
    out: list[str] = []
    for index, raw in enumerate(text.strip().splitlines()):
        line = raw.rstrip()
        if index == 0 and line.startswith("# "):
            continue
        if line.startswith("#"):
            line = "**" + line.lstrip("#").strip() + "**"
        if not line and (not out or not out[-1]):
            continue
        out.append(line)
    while out and not out[-1]:
        out.pop()
    if out and out[0]:
        out.insert(0, "")
    return out


def _ordered_targets(bundle: PackBundle, task: Task | None) -> list[StyleTarget]:
    names = list(STYLE_TARGETS)
    late = _LATE_TARGETS.get(task.spec.format, frozenset()) if task is not None else frozenset()

    def rank(t: StyleTarget) -> tuple[int, int, str]:
        index = names.index(t.name) if t.name in names else len(names)
        return (1 if t.name in late else 0, index, t.name)

    return sorted(bundle.style.targets, key=rank)


def _short_unit(unit: str) -> str:
    return _UNIT_WORDS.get(unit, unit)


def _targets_lines(targets: Sequence[StyleTarget]) -> list[str]:
    if not targets:
        return []
    lines = [
        "",
        "### Style targets",
        "Measured on past edits; n is how many. A new edit passes within the tolerance.",
    ]
    for t in targets:
        unit = _short_unit(t.unit)
        tags = [f"n={t.n}"]
        if t.hard:
            tags.append("hard check")
        if t.name not in STYLE_TARGETS:
            tags.append("reported only")
        lines.append(
            f"- {t.name}: {_sig(t.value)} +/- {_sig(t.tolerance)}"
            + (f" {unit}" if unit else "")
            + f" ({', '.join(tags)})"
        )
    return lines


REFERENCE_SECTION_BUDGET = 600
"""Most tokens of the style section a pack's reference targets add (R1's render_style_section)."""


def _reference_style_lines(pack: PackBundle, targets: Sequence[StyleTarget]) -> list[str]:
    """The style section of targets measured from reference videos, rendered by R1 (docs/internals/contracts.md 8.0 item 9)."""
    if not targets:
        return []
    try:
        from cutscene.reference.brief import render_style_section
    except ImportError:
        return _targets_lines(targets)
    refs = [src for src in pack.style.sources if src.file.startswith("reference:")]
    section = render_style_section(
        StyleTargets(targets=list(targets), sources=refs), budget_tokens=REFERENCE_SECTION_BUDGET
    )
    body = section.strip("\n").splitlines()
    return ["", *body] if body else []


def _asset_line(entry: AssetEntry) -> str:
    parts = [entry.role.replace("_", " ")]
    if entry.hit_s is not None:
        parts.append(f"hit at {_num(entry.hit_s)} s")
    if entry.start_gain_db is not None:
        parts.append(f"start at {_num(entry.start_gain_db)} dB")
    if entry.bpm is not None:
        parts.append(f"{_num(entry.bpm)} BPM")
    line = f"- {_pack_ref(entry)}: {', '.join(parts)}"
    if entry.notes:
        line += f". {_one_line(entry.notes, 200)}"
    return line


def _assets_lines(assets: Sequence[AssetEntry]) -> list[str]:
    usable = [a for a in assets if a.role not in ("note", "reference")]
    if not usable:
        return []
    return ["", "### Assets", *(_asset_line(a) for a in usable)]


def _reference_entries(bundle: PackBundle) -> list[AssetEntry]:
    frames = [
        a
        for a in bundle.assets
        if a.role == "reference" and a.path.lower().endswith(IMAGE_SUFFIXES)
    ]
    return sorted(frames, key=lambda a: a.path)[:_MAX_REFERENCE_FRAMES]


def _corrections(bundle: PackBundle) -> list[str]:
    """Past notes as one-line corrections: newest notes file first, at most MAX_CORRECTIONS, no repeats.

    Notes files are read in file-name order, so name them by date
    (``2026-11-20_intro.json``); the last file is the newest.
    """
    seen: set[str] = set()
    out: list[str] = []
    for notes in reversed(bundle.notes):
        for note in notes.notes:
            text = _one_line(note.text)
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(f"{text} ({note.fix.replace('_', ' ')})")
            if len(out) >= MAX_CORRECTIONS:
                return out
    return out


def render_brief(
    pack: PackBundle,
    *,
    task: Task | None = None,
    budget_tokens: int = 1500,
    profile: Profile = DEFAULT_PROFILE,
) -> Brief:
    """The pack's section of the brief, cut to ``budget_tokens``. See the module docstring."""
    if profile not in PROFILES:
        from cutscene.errors import InvalidInput

        raise InvalidInput(
            f"profile {profile!r} is not one of {', '.join(PROFILES)}",
            fix=f'use one of {", ".join(PROFILES)}; the default is "{DEFAULT_PROFILE}"',
        )
    targets = _ordered_targets(pack, task)
    assets = [a for a in pack.assets if a.role != "note"]
    frames = _reference_entries(pack)
    corrections = _corrections(pack)

    lines = _header(pack, profile)
    if task is not None:
        lines += _task_lines(task)
    lines += _rules_lines(pack)
    lines += _targets_lines([t for t in targets if t.method is None])
    lines += _reference_style_lines(pack, [t for t in targets if t.method is not None])
    lines += _assets_lines(assets)
    if frames:
        lines += ["", "### Reference frames", *(f"- pack:{f.path}" for f in frames)]
    if corrections:
        lines += ["", "### Corrections from past notes", *(f"- {c}" for c in corrections)]
    text = "\n".join(lines).rstrip() + "\n"

    truncated = False
    if estimate_tokens(text) > budget_tokens:
        notice = (
            f"(Brief cut to fit {budget_tokens} tokens. Call load_context with a larger "
            f"budget_tokens, or run cutscene pack brief {pack.pack.name} --budget 8000, "
            "for all of it.)\n"
        )
        room = max(budget_tokens - estimate_tokens(notice), 0)
        kept_text, _ = truncate_to_tokens(text, room)
        kept_lines = kept_text.rstrip().splitlines()
        while kept_lines and (not kept_lines[-1].strip() or kept_lines[-1].startswith("#")):
            kept_lines.pop()
        kept = "\n".join(kept_lines)
        text = (kept + "\n" if kept else "") + notice
        truncated = True
    return Brief(
        pack=pack.label,
        text=text,
        tokens=estimate_tokens(text),
        truncated=truncated,
        targets=targets,
        assets=assets,
        reference_frames=[str(pack.resolve(f.path, must_exist=False)) for f in frames],
        corrections=corrections,
    )


# ---------------------------------------------------------------- the context/1 file


def _context_doc(brief: Brief, full_text: str | None) -> ContextFile:
    # The frames as the manifest names them (paths inside the pack), matched by the end
    # of each real path, so no folder of the machine reaches the file.
    inside = [a.path for a in brief.assets if a.role == "reference"]
    frames: list[str] = []
    for path in brief.reference_frames:
        posix = Path(path).as_posix()
        match = [rel for rel in inside if posix.endswith("/" + rel)]
        frames.append(max(match, key=len) if match else Path(path).name)
    return ContextFile(
        pack=brief.pack,
        targets=brief.targets,
        assets=brief.assets,
        corrections=brief.corrections,
        reference_frames=frames,
        brief=full_text if brief.truncated else None,
    )


def write_context_file(brief: Brief, config: Config, *, full_text: str | None = None) -> Path:
    """Write ``context/1`` for a brief, with the uncut text when the brief was cut, and read it back.

    The file sits at ``Config.cache_path("context", key, ".json")``, keyed by
    the content, so the same brief always names the same file. It is written
    through ``Config.write_text`` on every call (a temporary file renamed onto
    the name, never through a link at it) and read back through
    ``Config.read_text``. Raises :class:`Contradiction` when the file reads
    back different.
    """
    doc = _context_doc(brief, full_text)
    text = doc.to_json(indent=2) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path = config.cache_path(
        "context", cache_key(brief.pack, digest, CONTEXT_CACHE_VERSION), ".json"
    )
    path = config.write_text(path, text)
    back = ContextFile.from_json(config.read_text(path))
    if back != doc:
        raise Contradiction(
            f"the context file {config.display_path(path)} reads back different from what was written",
            verified={"path": config.display_path(path)},
            fix="check that nothing else writes into the cache folder, then call again",
        )
    return path


def write_context(brief: Brief, config: Config) -> Path:
    """Write the ``context/1`` file for a brief into the cache namespace ``context`` and return its path."""
    return write_context_file(brief, config)


# ---------------------------------------------------------------- commands


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace | int:
    try:
        return parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


@command("pack brief", summary="Print a context pack's brief section in Markdown.")
def pack_brief_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene pack brief PACK [--task ID] [--budget N] [--profile P] [--json]``."""
    from cutscene.packs.load import load_pack
    from cutscene.schemas.task import find_task, load_task

    parser = argparse.ArgumentParser(prog="cutscene pack brief")
    parser.add_argument("pack", help="Pack name, or the path of a pack folder.")
    parser.add_argument("--task", help="Task id, to tailor the brief.")
    parser.add_argument("--budget", type=int, default=1500, help="Most tokens. Default: 1500.")
    parser.add_argument(
        "--profile",
        default=None,
        help="Run profile: lean, quality or max (or a canonical name). Default: the configured profile.",
    )
    parser.add_argument("--json", action="store_true", help="Print the brief as JSON.")
    ns = _parse(parser, argv)
    if isinstance(ns, int):
        return ns
    bundle = load_pack(ns.pack, ctx.config)
    task = load_task(find_task(ns.task)) if ns.task else None
    from cutscene.profiles import canonical, current

    profile = canonical(ns.profile) if ns.profile else current(ctx.config)
    brief = render_brief(bundle, task=task, budget_tokens=ns.budget, profile=profile)
    if ns.json:
        sys.stdout.write(json.dumps(brief.to_json_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(brief.text)
    sys.stderr.write(
        f"{brief.pack}: {brief.tokens} tokens"
        + (" (cut)" if brief.truncated else "")
        + f", {len(brief.targets)} targets, {len(brief.assets)} assets\n"
    )
    return 0


@command(
    "pack check",
    summary="Check that every file in a pack's assets.json exists, matches its sha256 and has a license.",
)
def pack_check_command(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene pack check PACK [--json]``. Exit 0 with no errors, 1 with errors."""
    from cutscene.packs.load import check_pack, load_pack

    parser = argparse.ArgumentParser(prog="cutscene pack check")
    parser.add_argument("pack", help="Pack name, or the path of a pack folder.")
    parser.add_argument("--json", action="store_true", help="Print the issues as JSON.")
    ns = _parse(parser, argv)
    if isinstance(ns, int):
        return ns
    bundle = load_pack(ns.pack, ctx.config)
    issues = check_pack(bundle, config=ctx.config)
    errors = sum(1 for i in issues if i.severity == "error")
    if ns.json:
        payload = {
            "pack": bundle.label,
            "ok": errors == 0,
            "errors": errors,
            "warnings": len(issues) - errors,
            "issues": [i.to_json_dict() for i in issues],
        }
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        for issue in issues:
            sys.stdout.write(f"{issue.severity}: {issue.path} {issue.rule}: {issue.message}\n")
            sys.stdout.write(f"  fix: {issue.fix}\n")
        sys.stdout.write(
            f"{bundle.label}: {len(bundle.assets)} assets, {errors} errors, "
            f"{len(issues) - errors} warnings\n"
        )
    return 0 if errors == 0 else 1

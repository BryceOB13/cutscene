"""The brief section an agent reads, the tool summary, and the measured keys of a session pack's ``pack.toml``.

Owned by module R1. :func:`render_style_section` states each target with
confidence 0.3 or more as value plus or minus tolerance, groups them into plain
lines, names what was not measured, and fits ``budget_tokens`` (600 by
default) by whole lines. A target under 0.3 is named only by its group in one
line, so the agent does not chase a number the references disagree on. No
text from a reference appears: no caption text, no card text, no first words.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from cutscene.config import Config, data_dir
from cutscene.errors import InvalidInput, Refused
from cutscene.reference._detect.targets import GROUP_LABELS, TABLE
from cutscene.reference.models import USED_CONFIDENCE, confidence_of
from cutscene.schemas.pack import StyleTargets
from cutscene.tokens import estimate_tokens, truncate_to_tokens

__all__ = [
    "NOT_MEASURED_LINE",
    "check_pack_name",
    "pack_toml_values",
    "render_style_section",
    "render_summary",
    "write_session_pack",
]

NOT_MEASURED_LINE = (
    "- Not measured: font, caption animation, speed ramps and freeze frames, sound effects, "
    "titles that are not captions, zooms within a shot, music identity, shot content, stickers and masks."
)
CANVAS_W, CANVAS_H = 1080, 1920
FONT_OF_LINE = 0.90
"""Font size over the recognized line box height, measured on a 56 px caption font (0.86 to 0.95)."""


def _g(v: float, d: int = 2) -> str:
    s = f"{v:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


class _Firm:
    """The targets of a style with confidence at least 0.3, by name."""

    def __init__(self, style: StyleTargets) -> None:
        self.t = {t.name: t for t in style.targets if confidence_of(t) >= USED_CONFIDENCE}
        self.loose = sorted(
            t.name
            for t in style.targets
            if confidence_of(t) < USED_CONFIDENCE and t.name in TABLE and TABLE[t.name].closeness
        )

    def has(self, *names: str) -> bool:
        return all(n in self.t for n in names)

    def v(self, name: str) -> float:
        return float(self.t[name].value)

    def pm(self, name: str, d: int = 2) -> str:
        t = self.t[name]
        return f"{_g(t.value, d)} ± {_g(t.tolerance, d)}"


def _lines(f: _Firm, title: str, references: int) -> list[str]:
    plural = "reference" if references == 1 else "references"
    lines = [
        f"## Reference style: {title} ({references} {plural})",
        "Measured from the reference. Edit toward these; each is target ± tolerance. Sizes and positions are fractions of the frame.",
    ]
    p = []
    if f.has("shot_length_median_s"):
        p.append(f"median shot {f.pm('shot_length_median_s')} s")
    if f.has("cuts_per_minute"):
        p.append(f"{f.pm('cuts_per_minute', 1)} cuts per minute")
    if f.has("shot_length_min_s", "shot_length_max_s"):
        p.append(f"shots from {_g(f.v('shot_length_min_s'))} to {_g(f.v('shot_length_max_s'))} s")
    if f.has("pause_max_s"):
        p.append(f"longest pause left in {f.pm('pause_max_s')} s")
    if p:
        lines.append("- Pacing: " + "; ".join(p) + ".")
    r = []
    if f.has("cuts_on_beat_share"):
        r.append(f"{f.pm('cuts_on_beat_share')} of cuts on a beat")
    if f.has("tempo_bpm"):
        r.append(f"music at {_g(f.v('tempo_bpm'), 1)} BPM")
    if r:
        lines.append("- Rhythm: " + "; ".join(r) + ".")
    if f.has("punch_in_share") and f.v("punch_in_share") > 0:
        z = f" at {f.pm('punch_in_median', 3)}x" if f.has("punch_in_median") else ""
        share = f.v("punch_in_share")
        on = "every jump cut" if share >= 0.95 else f"{_g(share)} of jump cuts"
        lines.append(f"- Jump cuts: punch in{z} on {on}.")
    elif f.has("punch_in_share"):
        lines.append("- Jump cuts: no punch-ins.")
    tr = []
    for name, label in (
        ("dissolve_share", "dissolves"),
        ("dip_share", "dips to a color"),
        ("other_transition_share", "wipes, whips and other changes"),
    ):
        if f.has(name) and f.v(name) > 0:
            tr.append(f"{_g(f.v(name))} {label}")
    if tr:
        length = (
            f", {f.pm('transition_length_median_s')} s long"
            if f.has("transition_length_median_s")
            else ""
        )
        lines.append(
            "- Transitions: " + ", ".join(tr) + f" (share of cuts){length}; the rest are hard cuts."
        )
    elif f.has("hard_cut_share"):
        lines.append("- Transitions: hard cuts only.")
    if f.has("captions_present"):
        if f.v("captions_present") >= 0.5:
            c = ["burned-in captions"]
            if f.has("caption_coverage_share"):
                c.append(f"on {_g(f.v('caption_coverage_share'))} of spoken words")
            if f.has("caption_words_per_cue_median"):
                c.append(f"{f.pm('caption_words_per_cue_median', 1)} words per cue")
            if f.has("caption_lines_per_cue_median"):
                c.append(f"{_g(f.v('caption_lines_per_cue_median'), 1)} lines")
            if f.has("caption_chars_per_line_median"):
                c.append(f"{f.pm('caption_chars_per_line_median', 1)} characters per line")
            if f.has("caption_cue_length_median_s"):
                c.append(f"{f.pm('caption_cue_length_median_s')} s on screen")
            if f.has("caption_gap_median_s"):
                c.append(f"{f.pm('caption_gap_median_s')} s between cues")
            lines.append("- Captions: " + ", ".join(c) + ".")
            c = []
            if f.has("caption_center_x_share", "caption_center_y_share"):
                c.append(
                    f"block center at x {f.pm('caption_center_x_share')}, y {f.pm('caption_center_y_share')} of the frame"
                )
            if f.has("caption_line_height_share"):
                c.append(f"line height {f.pm('caption_line_height_share', 3)} of frame height")
            if f.has("caption_emphasis_share"):
                c.append(f"one accent-color phrase on {f.pm('caption_emphasis_share')} of cues")
            if c:
                lines.append("- Caption look: " + "; ".join(c) + ".")
        else:
            lines.append("- Captions: none.")
    if f.has("graphic_present"):
        if f.v("graphic_present") >= 0.5 and f.has(
            "graphic_x_share", "graphic_y_share", "graphic_w_share"
        ):
            lines.append(
                f"- Graphic: a logo or label on screen throughout, left edge x {_g(f.v('graphic_x_share'))}, "
                f"top y {_g(f.v('graphic_y_share'))}, width {_g(f.v('graphic_w_share'))} of the frame "
                f"(± {_g(f.t['graphic_x_share'].tolerance)}). Use your own mark."
            )
        elif f.v("graphic_present") < 0.5:
            lines.append("- Graphic: no persistent logo or label.")
    if f.has("face_center_y_share", "face_height_share"):
        lines.append(
            f"- Framing: face center y {f.pm('face_center_y_share')}, face height {f.pm('face_height_share')} of the frame."
        )
    if f.has("luma_p5", "luma_p95"):
        mid = f", middle {f.pm('luma_p50')}" if f.has("luma_p50") else ""
        ch = f"; chroma {f.pm('chroma_mean', 1)} C*" if f.has("chroma_mean") else ""
        lines.append(
            f"- Look: luma shadows {f.pm('luma_p5')}{mid}, highlights {f.pm('luma_p95')} (0 to 1){ch}."
        )
    s = []
    if f.has("integrated_lufs"):
        s.append(f"{f.pm('integrated_lufs', 1)} LUFS")
    if f.has("loudness_range_lu"):
        s.append(f"range {f.pm('loudness_range_lu', 1)} LU")
    if f.has("music_present"):
        if f.v("music_present") >= 0.5:
            under = (
                f" {f.pm('music_under_voice_db', 1)} dB under the voice"
                if f.has("music_under_voice_db")
                else ""
            )
            s.append("music bed" + under)
        else:
            s.append("no music")
    if s:
        lines.append("- Sound: " + "; ".join(s) + ".")
    o = []
    if f.has("first_word_s"):
        o.append(f"first word at {f.pm('first_word_s')} s")
    if f.has("caption_on_first_frame") and f.v("caption_on_first_frame") >= 0.5:
        o.append("caption on frame 0")
    if f.has("graphic_on_first_frame") and f.v("graphic_on_first_frame") >= 0.5:
        o.append("graphic on frame 0")
    if f.has("time_to_first_cut_s"):
        o.append(f"first cut at {f.pm('time_to_first_cut_s')} s")
    if f.has("end_card_present"):
        if f.v("end_card_present") >= 0.5:
            e = "end card"
            if f.has("end_card_length_s"):
                e += f" {f.pm('end_card_length_s')} s"
            if f.has("last_word_to_end_card_s"):
                e += f", {f.pm('last_word_to_end_card_s')} s after the last word"
            o.append(e)
        else:
            o.append("no end card")
    if o:
        lines.append("- Open and close: " + "; ".join(o) + ".")
    if f.loose:
        groups: list[str] = []
        for name in f.loose:
            g = GROUP_LABELS.get(TABLE[name].group, TABLE[name].group)
            if g not in groups:
                groups.append(g)
        lines.append(
            "- Not a target here (low confidence or the references disagree): parts of "
            + ", ".join(groups)
            + "."
        )
    lines.append(NOT_MEASURED_LINE)
    return lines


def _title(style: StyleTargets) -> tuple[str, int]:
    refs = [s.file.split(":", 1)[1] for s in style.sources if s.file.startswith("reference:")]
    count = max(1, len(refs) or len(style.sources))
    if len(refs) == 1:
        return f"reference {refs[0]}", 1
    return ("house" if count > 1 else "reference"), count


def render_style_section(style: StyleTargets, *, budget_tokens: int = 600) -> str:
    """The brief section of a measured style, at most ``budget_tokens`` by ``estimate_tokens``."""
    title, count = _title(style)
    lines = _lines(_Firm(style), title, count)
    text = "\n".join(lines) + "\n"
    if estimate_tokens(text) <= budget_tokens:
        return text
    cut, _ = truncate_to_tokens(text, max(budget_tokens - 12, 1))
    return cut.rstrip("\n") + "\n- Cut to fit; every target is in style.json.\n"


def render_summary(style: StyleTargets) -> str:
    """The tool result's summary: at most ten lines, values only, the most confident targets first."""
    f = _Firm(style)
    title, _count = _title(style)
    lines = [f"Style of {title}, from measurement:"]
    body = [ln[2:] if ln.startswith("- ") else ln for ln in _lines(f, title, 1)[2:]]
    body = [ln for ln in body if not ln.startswith(("Not measured", "Not a target"))]
    ranked: list[tuple[float, int, str]] = []
    order = {
        "Pacing": ("shot_length_median_s", "cuts_per_minute"),
        "Rhythm": ("cuts_on_beat_share", "tempo_bpm"),
        "Jump cuts": ("punch_in_share",),
        "Transitions": ("hard_cut_share",),
        "Captions": ("captions_present",),
        "Caption look": ("caption_center_y_share",),
        "Graphic": ("graphic_present",),
        "Framing": ("face_center_y_share",),
        "Look": ("luma_p50",),
        "Sound": ("integrated_lufs", "music_present"),
        "Open and close": ("first_word_s", "end_card_present", "time_to_first_cut_s"),
    }
    for k, line in enumerate(body):
        head = line.split(":", 1)[0]
        names = order.get(head, ())
        confs = [confidence_of(f.t[n]) for n in names if n in f.t]
        ranked.append((-(max(confs) if confs else 0.0), k, line))
    ranked.sort()
    chosen = sorted(ranked[:9], key=lambda r: r[1])
    lines += [r[2] for r in chosen]
    return "\n".join(lines[:10])


def pack_toml_values(style: StyleTargets) -> dict[str, Any]:
    """The ``# measured`` keys of a session pack, from targets with confidence 0.3 or more.

    Positions and sizes go onto the 1080 by 1920 canvas. Colors, fonts, logos
    and sounds never come from a reference.
    """
    f = _Firm(style)
    captions: dict[str, Any] = {}
    if f.has("captions_present") and f.v("captions_present") >= 0.5:
        if f.has("caption_line_height_share"):
            captions["size_px"] = int(
                round(f.v("caption_line_height_share") * CANVAS_H * FONT_OF_LINE)
            )
        if f.has("caption_center_y_share"):
            captions["center_y"] = int(round(f.v("caption_center_y_share") * CANVAS_H))
        if f.has("caption_chars_per_line_median"):
            t = f.t["caption_chars_per_line_median"]
            captions["max_chars_per_line"] = max(4, int(math.ceil(t.value + t.tolerance)))
        if f.has("caption_lines_per_cue_median"):
            captions["max_lines"] = min(
                4, max(1, int(math.ceil(f.v("caption_lines_per_cue_median"))))
            )
    audio: dict[str, Any] = {}
    if f.has("integrated_lufs"):
        audio["lufs"] = round(f.v("integrated_lufs"), 1)
    if f.has("music_under_voice_db") and f.v("music_under_voice_db") > 0:
        audio["music_under_voice_db"] = round(f.v("music_under_voice_db"), 1)
    edit: dict[str, Any] = {}
    if f.has("first_word_s"):
        edit["open_on_first_word"] = f.v("first_word_s") <= f.t["first_word_s"].tolerance
    if f.has("punch_in_median"):
        t = f.t["punch_in_median"]
        lo = max(1.0, round(t.value - t.tolerance, 3))
        edit["jump_cut_punch_in"] = [lo, max(lo, round(t.value + t.tolerance, 3))]
    out: dict[str, Any] = {}
    if captions:
        out["captions"] = captions
    if audio:
        out["audio"] = audio
    if edit:
        out["edit"] = edit
    return out


# ---------------------------------------------------------------- session packs

_PACK_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_KEY_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def check_pack_name(name: str, config: Config) -> None:
    """Refuse a session pack name that is malformed or that a configured or shipped pack already uses."""
    if not _PACK_NAME.match(name):
        raise InvalidInput(
            f"pack name {name!r} is not lowercase letters, digits, dots, dashes and underscores",
            fix="use a name like like-that-reel",
        )
    for folder in (*config.pack_dirs, data_dir("packs")):
        if (Path(folder) / name / "pack.toml").is_file():
            raise Refused(
                f"a pack named {name} already exists in a configured pack folder, which tools do not change",
                code="pack_read_only",
                fix=f"pick another pack name, or ask the person to run: cutscene pack import {name} --reference <ref>",
            )


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, float):
        return _g(value, 4)
    if isinstance(value, int):
        return str(value)
    return json.dumps(str(value))


def _user_lines(text: str) -> dict[str, dict[str, str]]:
    """Lines of an existing pack.toml whose ``# measured`` marker the user removed, by table and key."""
    kept: dict[str, dict[str, str]] = {}
    table = ""
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            table = line.strip("[]").strip()
            continue
        if not line or line.startswith("#"):
            continue
        m = _KEY_LINE.match(raw)
        if m and "# measured" not in raw:
            kept.setdefault(table, {})[m.group(1)] = raw.rstrip()
    return kept


def _merged_style(
    name_refs: list[str],
    new_ref: str,
    new_style: StyleTargets,
    existing: StyleTargets,
    config: Config,
) -> StyleTargets:
    from cutscene.reference.match import merge
    from cutscene.reference.measure import reference_dir

    members: list[StyleTargets] = []
    missing = False
    for ref in name_refs:
        if ref == new_ref:
            continue
        path = reference_dir(config, ref) / "style.json"
        try:
            members.append(StyleTargets.model_validate_json(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            missing = True
    if missing and existing.targets:
        members = [existing]
    return merge([*members, new_style]) if members else new_style


def write_session_pack(
    name: str, ref: str, style: StyleTargets, profile: Any, *, config: Config
) -> Path:
    """Create or merge into ``<output root>/packs/<name>/``: ``pack.toml`` (measured keys marked) and ``style.json``.

    Members are keyed by reference id, so the same file twice counts once. A
    key whose ``# measured`` marker the user removed is kept as written. No
    asset, color, font, logo or sound comes from a reference.
    """
    check_pack_name(name, config)
    if config.output_root is None:
        config.resolve_write(Path("packs") / name)
    root = config.resolve_write(Path(config.output_root or ".") / "packs" / name)
    root.mkdir(parents=True, exist_ok=True)
    existing = StyleTargets()
    style_path = root / "style.json"
    if style_path.is_file():
        try:
            existing = StyleTargets.model_validate_json(style_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise InvalidInput(
                f"the session pack's style.json does not parse: {exc}",
                fix=f"delete {config.display_path(style_path)} and analyze the references again",
            ) from None
    refs = [s.file.split(":", 1)[1] for s in existing.sources if s.file.startswith("reference:")]
    merged = _merged_style(refs, ref, style, existing, config) if refs and refs != [ref] else style
    sources = {s.file: s for s in existing.sources}
    for s in style.sources:
        sources[s.file] = s
    merged = StyleTargets(targets=merged.targets, sources=[sources[k] for k in sorted(sources)])
    style_path.write_text(
        json.dumps(merged.to_json_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_pack_toml(root, name, merged, profile)
    return root


def _write_pack_toml(root: Path, name: str, style: StyleTargets, profile: Any) -> None:
    path = root / "pack.toml"
    old = path.read_text(encoding="utf-8") if path.is_file() else ""
    kept = _user_lines(old)
    values = pack_toml_values(style)
    members = len([s for s in style.sources if s.file.startswith("reference:")])
    head = {
        "schema": '"pack/1"',
        "name": json.dumps(name),
        "version": '"1"',
        "description": json.dumps(
            f"Measured from {members} reference video{'s' if members != 1 else ''}."
        ),
    }
    out: list[str] = []
    for key, val in head.items():
        out.append(
            kept.get("", {}).get(key)
            or f"{key} = {val}" + ("" if key in ("schema", "name") else "  # measured")
        )
    for key, line in kept.get("", {}).items():
        if key not in head:
            out.append(line)
    notes = {
        ("captions", "size_px"): "line height x 1920 x 0.90",
        ("captions", "center_y"): "caption center x 1920",
        ("captions", "max_chars_per_line"): "characters per line, value plus tolerance",
        ("captions", "max_lines"): "lines per cue",
        ("audio", "lufs"): "integrated loudness",
        ("audio", "music_under_voice_db"): "bed under the voice",
        ("edit", "open_on_first_word"): "first word within tolerance of 0",
        ("edit", "jump_cut_punch_in"): "punch-in median plus or minus tolerance",
    }
    traits = getattr(profile, "traits", {}) or {}
    tables = ("captions", "audio", "edit")
    for table in tables:
        generated = values.get(table, {})
        user = kept.get(table, {})
        lines = []
        for key, val in generated.items():
            lines.append(
                user.get(key)
                or f"{key} = {_toml_value(val)}  # measured: {notes.get((table, key), 'from style.json')}"
            )
        for key, line in user.items():
            if key not in generated:
                lines.append(line)
        if table == "captions":
            if traits.get("caption_text_color"):
                lines.append(
                    f"# ink = \"{traits['caption_text_color']}\"   the reference's color; your brand kit's colors apply"
                )
            if traits.get("caption_emphasis_color"):
                lines.append(
                    f'# emphasis = {{ color = "{traits["caption_emphasis_color"]}" }}   the reference\'s accent'
                )
        if lines:
            out.append("")
            out.append(f"[{table}]")
            out.extend(lines)
    for table, user in kept.items():
        if table in ("", *tables):
            continue
        out.append("")
        out.append(f"[{table}]")
        out.extend(user.values())
    text = "\n".join(out) + "\n"
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # Python 3.10
        import tomli as tomllib

    from cutscene.schemas.pack import Pack

    Pack.model_validate(tomllib.loads(text))
    path.write_text(text, encoding="utf-8")

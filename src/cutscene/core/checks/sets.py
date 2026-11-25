"""Check sets: the house set, named set files, revision inheritance and a pack's style entries.

A set file is a :class:`cutscene.schemas.task.CheckSet` written as TOML under
``sets/<name>-<version>.toml`` beside this module. A released set never
changes; a change is a new version file.

The house set for a spec. ``house-1.toml`` lists every launch check. Which of
them a spec gets depends on its format and its optional fields: the speech
and caption checks belong to talking-head work, the beat check to beat
formats (lineup, ramp), the drift check to grading, and a check whose spec
field is set is always in. A check whose spec field is ``None`` and that the
format does not turn on is left out. A house default in the file (such as
0.15 s for ``speech_at_start``) is kept only when the spec leaves the field
unset, so a value the spec gives always wins.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas import task as task_schema
from cutscene.schemas.pack import STYLE_TARGETS, PackBundle
from cutscene.schemas.task import CheckSet, CheckSetEntry, Spec, Task

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

__all__ = [
    "BEAT_FORMATS",
    "SETS_DIR",
    "SPEECH_FORMATS",
    "THRESHOLDS",
    "check_set_for",
    "house_check_set",
    "inherit_check_set",
    "known_sets",
    "load_check_set",
    "style_entries",
]

SETS_DIR = Path(__file__).resolve().parent / "sets"
"""Where the set files live."""

SPEECH_FORMATS = frozenset({"talking_head"})
"""Formats that turn on the speech and caption checks."""

BEAT_FORMATS = frozenset({"lineup", "ramp"})
"""Formats that turn on the beat check."""

GRADE_FORMATS = frozenset({"grade"})
"""Formats that turn on the look drift check."""

THRESHOLDS: dict[str, dict[str, str]] = {
    "container": {"video_codec": "equal", "pix_fmt": "equal"},
    "fps": {"fps_allowed": "subset"},
    "color_tags": {"color": "equal"},
    "faststart": {"faststart": "flag"},
    "audio_format": {"audio_codec": "equal", "audio_sample_rate": "equal"},
    "duration": {"duration_min_s": "min", "duration_max_s": "max"},
    "loudness": {"lufs": "equal", "lufs_tolerance": "max"},
    "true_peak": {"true_peak_max_db": "max"},
    "no_black": {"max_black_s": "max"},
    "no_freeze": {"max_freeze_s": "max"},
    "speech_at_start": {"speech_at_start_max_s": "max"},
    "cuts_between_words": {"word_edge_clearance_s": "min"},
    "caption_coverage": {"caption_coverage_min": "min"},
    "caption_sync": {"caption_sync_max_s": "max"},
    "caption_layout": {"max_chars_per_line": "max", "max_lines": "max"},
    "logo_persistent": {"logo_min_share": "min", "logo_tolerance_px": "max"},
    "music_under_voice": {"music_under_voice_min_db": "min"},
    "joins_clean": {"max_spike_db": "max"},
    "cuts_on_beat": {"cuts_on_beat_min": "min", "beat_tolerance_s": "max"},
    "looks_consistent": {"max_delta_e": "max"},
    "must_say": {"must_say": "superset"},
    "names_spelled": {"names_spelled": "superset"},
    "end_card": {"end_card": "flag"},
    "report": {"require_report": "flag"},
}
"""The thresholds each check reads and which way is looser.

``max``: a higher value is looser. ``min``: a lower value is looser.
``equal``: any change counts as loosening. ``flag``: true turning false is
looser. ``superset``: dropping an item is looser. ``subset``: adding an item
is looser.
"""

_LABEL = re.compile(r"^([a-z][a-z0-9_]{1,39})@([1-9][0-9]{0,5})$")


def known_sets() -> list[str]:
    """Labels of every set file, sorted."""
    out = []
    for path in sorted(SETS_DIR.glob("*.toml")):
        name, _, version = path.stem.rpartition("-")
        if name and version.isdigit():
            out.append(f"{name}@{version}")
    return out


def load_check_set(label: str) -> CheckSet:
    """Read a set file by its label, such as ``house@1`` or ``social@1``. Raises :class:`NotFound`."""
    m = _LABEL.match(label.strip())
    path = SETS_DIR / f"{m.group(1)}-{m.group(2)}.toml" if m else None
    if path is None or not path.is_file():
        known = known_sets()
        raise NotFound(
            f"there is no check set {label!r}",
            code="check_set_unknown",
            fix="use one of: " + ", ".join(known),
            details={"set": label, "known": known},
        )
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return CheckSet.model_validate(data)


def _format_on(name: str, spec: Spec) -> bool:
    """Whether a check belongs in the house set for this spec."""
    speech = spec.format in SPEECH_FORMATS
    captions = speech or spec.caption_coverage_min is not None
    if name == "speech_at_start":
        return speech or spec.speech_at_start_max_s is not None
    if name == "cuts_between_words":
        return speech or spec.speech_at_start_max_s is not None or captions
    if name in ("caption_coverage", "caption_sync", "caption_layout"):
        return captions
    if name == "music_under_voice":
        return speech or spec.music_under_voice_min_db is not None
    if name == "cuts_on_beat":
        return spec.format in BEAT_FORMATS or spec.cuts_on_beat_min is not None
    if name == "looks_consistent":
        return spec.format in GRADE_FORMATS or "max_delta_e" in spec.params
    if name == "logo_persistent":
        return spec.logo_min_share is not None
    if name == "duration":
        return spec.duration_min_s is not None or spec.duration_max_s is not None
    if name == "must_say":
        return bool(spec.must_say)
    if name == "names_spelled":
        return bool(spec.names_spelled)
    if name == "end_card":
        return spec.end_card
    if name == "report":
        return spec.require_report
    return True


def house_check_set(spec: Spec) -> CheckSet:
    """The house set (``house@1``) for one spec: the checks its format and fields turn on."""
    raw = load_check_set("house@1")
    entries: list[CheckSetEntry] = []
    for entry in raw.checks:
        if not _format_on(entry.name, spec):
            continue
        params = {
            key: value
            for key, value in entry.params.items()
            if getattr(spec, key, None) is None and key not in spec.params
        }
        if entry.name == "looks_consistent" and "max_delta_e" in spec.params:
            params["max_delta_e"] = spec.params["max_delta_e"]
        entries.append(entry.model_copy(update={"params": params}))
    return CheckSet(name=raw.name, version=raw.version, origin=raw.origin, checks=entries)


def style_entries(pack: PackBundle) -> list[CheckSetEntry]:
    """One ``style_<target>`` entry per target of the pack's ``style.json`` that cutscene measures.

    Each entry pins the target's value, tolerance, unit and count in
    ``params``, so the set's hash changes when the pack's targets do. A target
    name cutscene does not measure is left out.
    """
    out = []
    for target in pack.style.targets:
        if target.name not in STYLE_TARGETS:
            continue
        if target.confidence is not None and target.confidence < USED_CONFIDENCE:
            # A reference target under 0.3 is recorded, never checked (R1).
            continue
        params: dict[str, Any] = {
            "target": target.value,
            "tolerance": target.tolerance,
            "unit": target.unit,
            "n": target.n,
        }
        if target.method is not None:
            params["method"] = target.method
        out.append(CheckSetEntry(name=f"style_{target.name}", hard=target.hard, params=params))
    return out


USED_CONFIDENCE = 0.3
"""Least confidence of a reference-measured target that a check uses (docs/internals/contracts.md R1)."""


def _effective(entry: CheckSetEntry, spec: Spec, field: str) -> Any:
    if field in entry.params:
        return entry.params[field]
    return getattr(spec, field, None)


def _looser(direction: str, base: Any, new: Any) -> bool:
    if base is None:
        return False
    if new is None:
        return direction in ("max", "min", "equal", "flag", "superset")
    if direction == "max":
        return float(new) > float(base) + 1e-12
    if direction == "min":
        return float(new) < float(base) - 1e-12
    if direction == "flag":
        return bool(base) and not bool(new)
    if direction == "superset":
        return not set(map(str, base)) <= set(map(str, new))
    if direction == "subset":
        return not set(map(str, new)) <= set(map(str, base))
    return bool(new != base)


def inherit_check_set(
    base_set: CheckSet, base_spec: Spec, revision_set: CheckSet | None, revision_spec: Spec
) -> CheckSet:
    """The set a revision task runs: its base task's set in full, plus any checks the revision adds.

    Raises :class:`InvalidInput` with code ``check_set_loosened`` when the
    revision's set leaves out a check of the base set, makes a hard check
    soft, lowers its version, or loosens one of its thresholds (taking the
    spec of each task into account).
    """
    chosen = revision_set if revision_set is not None else base_set
    problems: list[str] = []
    for base_entry in base_set.checks:
        new = chosen.entry(base_entry.name)
        if new is None:
            problems.append(f"drops {base_entry.name}")
            continue
        if base_entry.hard and not new.hard:
            problems.append(f"makes {base_entry.name} soft")
        if new.version < base_entry.version:
            problems.append(f"lowers {base_entry.name} to version {new.version}")
        fields = dict(THRESHOLDS.get(base_entry.name, {}))
        if base_entry.name.startswith("style_"):
            fields = {"target": "equal", "tolerance": "max"}
        for field in sorted(set(fields) | set(base_entry.params)):
            direction = fields.get(field, "equal")
            before = _effective(base_entry, base_spec, field)
            after = _effective(new, revision_spec, field)
            if _looser(direction, before, after):
                problems.append(f"loosens {base_entry.name}.{field} from {before!r} to {after!r}")
    if problems:
        raise InvalidInput(
            f"the revision's check set {chosen.label} "
            + "; ".join(problems[:6])
            + (f"; and {len(problems) - 6} more" if len(problems) > 6 else ""),
            code="check_set_loosened",
            fix=f"keep every check of {base_set.label} at its version and thresholds; a revision may only add checks",
            details={"base": base_set.label, "problems": problems},
        )
    return chosen


def check_set_for(task: Task | None, spec: Spec, pack: PackBundle | None = None) -> CheckSet:
    """The set to run: the task's own, else the house set for ``spec``, plus the pack's entries.

    A revision task (``task.base`` set) inherits its base task's set in full
    (:func:`inherit_check_set`). With a pack, its style targets join as
    ``style_<target>`` entries, and a logo marked ``always`` adds
    ``logo_persistent`` when the set lacks it.
    """
    if task is not None and task.base:
        base_task = task_schema.load_task(task_schema.find_task(task.base))
        base_set = check_set_for(base_task, base_task.spec)
        chosen = inherit_check_set(base_set, base_task.spec, task.check_set, spec)
    elif task is not None and task.check_set is not None:
        chosen = task.check_set
    else:
        chosen = house_check_set(spec)
    if pack is None:
        return chosen
    entries = list(chosen.checks)
    names = {e.name for e in entries}
    logo = pack.pack.brand.logo
    if logo is not None and logo.on_screen == "always" and "logo_persistent" not in names:
        params: dict[str, Any] = {}
        if spec.logo_min_share is None:
            params["logo_min_share"] = 0.99
        entries.append(CheckSetEntry(name="logo_persistent", params=params))
    for extra in style_entries(pack):
        if extra.name not in names:
            entries.append(extra)
    return chosen.model_copy(update={"checks": entries})

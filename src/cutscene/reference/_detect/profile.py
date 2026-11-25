"""Building ``reference/1``: every target and profile-only leaf, grouped, with traits and the unmeasured list.

Owned by module R1. The profile keeps numbers, traits and provenance; it holds
no caption text, no card text, no first words and no absolute path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cutscene.reference._detect.targets import TABLE, TargetRow
from cutscene.reference.models import Measure, ProfileSource, ReferenceProfile, UnmeasuredReason

__all__ = ["ALWAYS_UNMEASURED", "PROFILE_GROUPS", "build_profile"]

PROFILE_GROUPS: tuple[str, ...] = (
    "format",
    "pacing",
    "transitions",
    "punch_ins",
    "framing",
    "captions",
    "graphics",
    "titles",
    "hook",
    "color",
    "audio",
    "ending",
)

_GROUP_OF: dict[str, str] = {
    "duration_s": "format",
    "time_to_first_cut_s": "hook",
    "first_word_s": "hook",
    "caption_on_first_frame": "hook",
    "graphic_on_first_frame": "hook",
    "opening_luma": "hook",
    "end_card_present": "ending",
    "end_card_length_s": "ending",
    "last_word_to_end_card_s": "ending",
    "cuts_on_beat_share": "pacing",
    "tempo_bpm": "audio",
    "music_present": "audio",
    "music_under_voice_db": "audio",
}

_FROM_TABLE: dict[str, str] = {
    "pacing": "pacing",
    "rhythm": "pacing",
    "punch_in": "punch_ins",
    "transitions": "transitions",
    "captions_cadence": "captions",
    "captions_look": "captions",
    "graphics": "graphics",
    "framing": "framing",
    "color": "color",
    "loudness": "audio",
    "music": "audio",
    "open_close": "hook",
    "format": "format",
}

ALWAYS_UNMEASURED = UnmeasuredReason(
    reason="not measured in v0.1.0",
    count=9,
    groups=[],
    targets=[
        "font family and weight",
        "caption entrance animation",
        "speed ramps and freeze frames",
        "sound effects",
        "on-screen titles that are not captions",
        "zooms within a shot",
        "music identity",
        "shot content",
        "stickers and masks",
    ],
)


def build_profile(
    *,
    ref: str,
    source: ProfileSource,
    rows: Sequence[TargetRow],
    confidences: dict[str, float],
    unmeasured: Sequence[UnmeasuredReason],
    extra: dict[str, Measure],
    traits: dict[str, Any],
) -> ReferenceProfile:
    """The ``reference/1`` document for one reference."""
    groups: dict[str, dict[str, Measure]] = {g: {} for g in PROFILE_GROUPS}
    for row in rows:
        group = _GROUP_OF.get(row.name) or _FROM_TABLE.get(TABLE[row.name].group, "format")
        groups[group][row.name] = Measure(
            value=row.value,
            unit=row.unit,
            method=row.method,
            confidence=row.confidence,
            tolerance=row.tolerance,
            n=row.n,
        )
    for key, measure in extra.items():
        group, _, leaf = key.partition(".")
        groups.setdefault(group, {})[leaf] = measure
    clean_traits: dict[str, str | float | bool | None] = {}
    for k, v in sorted(traits.items()):
        if isinstance(v, (str, float, bool)) or v is None:
            clean_traits[k] = v
        elif isinstance(v, int):
            clean_traits[k] = float(v)
        else:
            clean_traits[k] = str(v)
    return ReferenceProfile(
        ref=ref,
        source=source,
        groups=groups,
        traits=clean_traits,
        unmeasured=[*unmeasured, ALWAYS_UNMEASURED],
        targets=dict(sorted(confidences.items())),
    )

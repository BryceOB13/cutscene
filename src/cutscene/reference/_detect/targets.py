"""The 52 style targets of REFERENCE_EDITS.md section 3.3 and how readings become targets.

Owned by module R1. :data:`TABLE` holds each target's group, unit, tolerance
rule, base confidence and whether it enters closeness. :func:`compile_targets`
turns one reference's readings into targets with the run-time confidence
adjustments of section 3.6, and lists every target it could not write with the
reason, so an unmeasured target is never written as 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cutscene.reference.models import USED_CONFIDENCE, UnmeasuredReason

__all__ = [
    "CAPTION_TARGETS",
    "CLOSENESS_GROUPS",
    "ENDING_TARGETS",
    "GRAPHIC_TARGETS",
    "GROUP_LABELS",
    "PRESENCE",
    "TABLE",
    "TEXT_TARGETS",
    "WORD_TARGETS",
    "Readings",
    "Spec",
    "TargetRow",
    "compile_targets",
    "tolerance",
]

DEMOTED = 0.2
"""Measured and recorded, not used: a platform file's graphics and ending, a first word from the signal alone."""


@dataclass(frozen=True)
class Spec:
    """One row of section 3.3."""

    group: str
    unit: str
    floor: float
    share: float
    base: float
    closeness: bool


TABLE: dict[str, Spec] = {
    "duration_s": Spec("format", "seconds", 3.0, 0.15, 1.0, False),
    "shot_length_median_s": Spec("pacing", "seconds", 0.10, 0.25, 0.9, True),
    "shot_length_iqr_s": Spec("pacing", "seconds", 0.25, 0.50, 0.9, True),
    "shot_length_min_s": Spec("pacing", "seconds", 0.10, 0.50, 0.9, False),
    "shot_length_max_s": Spec("pacing", "seconds", 0.10, 0.50, 0.9, False),
    "cuts_per_minute": Spec("pacing", "cuts per minute", 1.0, 0.25, 0.9, True),
    "pause_max_s": Spec("pacing", "seconds", 0.25, 0.30, 0.3, False),
    "cuts_on_beat_share": Spec("rhythm", "fraction", 0.20, 0.0, 0.4, True),
    "tempo_bpm": Spec("rhythm", "beats per minute", 4.0, 0.08, 0.85, False),
    "punch_in_share": Spec("punch_in", "fraction", 0.25, 0.0, 0.9, True),
    "punch_in_median": Spec("punch_in", "ratio", 0.02, 0.0, 0.9, True),
    "hard_cut_share": Spec("transitions", "fraction", 0.15, 0.0, 0.8, True),
    "dissolve_share": Spec("transitions", "fraction", 0.15, 0.0, 0.8, True),
    "dip_share": Spec("transitions", "fraction", 0.15, 0.0, 0.8, True),
    "other_transition_share": Spec("transitions", "fraction", 0.15, 0.0, 0.8, True),
    "transition_length_median_s": Spec("transitions", "seconds", 0.10, 0.30, 0.8, False),
    "captions_present": Spec("captions_cadence", "boolean", 0.5, 0.0, 0.95, True),
    "caption_coverage_share": Spec("captions_cadence", "fraction", 0.08, 0.0, 0.8, True),
    "caption_words_per_cue_median": Spec("captions_cadence", "words", 1.5, 0.25, 0.85, True),
    "caption_cue_length_median_s": Spec("captions_cadence", "seconds", 0.3, 0.25, 0.9, True),
    "caption_gap_median_s": Spec("captions_cadence", "seconds", 0.25, 0.0, 0.85, True),
    "caption_center_y_share": Spec("captions_look", "fraction", 0.03, 0.0, 0.9, True),
    "caption_center_x_share": Spec("captions_look", "fraction", 0.03, 0.0, 0.9, True),
    "caption_line_height_share": Spec("captions_look", "fraction", 0.004, 0.12, 0.75, True),
    "caption_lines_per_cue_median": Spec("captions_look", "lines", 0.5, 0.0, 0.85, True),
    "caption_chars_per_line_median": Spec("captions_look", "characters", 4.0, 0.20, 0.85, True),
    "caption_emphasis_share": Spec("captions_look", "fraction", 0.15, 0.0, 0.7, True),
    "graphic_present": Spec("graphics", "boolean", 0.5, 0.0, 0.8, True),
    "graphic_x_share": Spec("graphics", "fraction", 0.03, 0.0, 0.8, True),
    "graphic_y_share": Spec("graphics", "fraction", 0.03, 0.0, 0.8, True),
    "graphic_w_share": Spec("graphics", "fraction", 0.03, 0.0, 0.8, True),
    "face_center_y_share": Spec("framing", "fraction", 0.05, 0.0, 0.8, True),
    "face_height_share": Spec("framing", "fraction", 0.04, 0.0, 0.8, True),
    "luma_p5": Spec("color", "fraction", 0.031, 0.0, 0.85, True),
    "luma_p50": Spec("color", "fraction", 0.039, 0.0, 0.85, True),
    "luma_p95": Spec("color", "fraction", 0.031, 0.0, 0.85, True),
    "chroma_mean": Spec("color", "C*ab", 3.0, 0.0, 0.3, False),
    "neutral_a": Spec("color", "a*", 2.0, 0.0, 0.3, False),
    "neutral_b": Spec("color", "b*", 3.0, 0.0, 0.3, False),
    "opening_luma": Spec("color", "fraction", 0.039, 0.0, 0.85, False),
    "integrated_lufs": Spec("loudness", "LUFS", 1.0, 0.0, 0.95, True),
    "loudness_range_lu": Spec("loudness", "LU", 2.0, 0.0, 0.9, True),
    "true_peak_db": Spec("loudness", "dBTP", 1.5, 0.0, 0.9, False),
    "music_present": Spec("music", "boolean", 0.5, 0.0, 0.75, True),
    "music_under_voice_db": Spec("music", "dB", 3.0, 0.0, 0.3, True),
    "first_word_s": Spec("open_close", "seconds", 0.15, 0.0, 0.6, True),
    "time_to_first_cut_s": Spec("open_close", "seconds", 1.0, 0.30, 0.9, True),
    "caption_on_first_frame": Spec("open_close", "boolean", 0.5, 0.0, 0.9, True),
    "graphic_on_first_frame": Spec("open_close", "boolean", 0.5, 0.0, 0.8, True),
    "end_card_present": Spec("open_close", "boolean", 0.5, 0.0, 0.9, True),
    "end_card_length_s": Spec("open_close", "seconds", 0.5, 0.20, 0.9, True),
    "last_word_to_end_card_s": Spec("open_close", "seconds", 0.3, 0.0, 0.3, False),
}

CLOSENESS_GROUPS: tuple[str, ...] = (
    "pacing",
    "captions_look",
    "color",
    "captions_cadence",
    "punch_in",
    "rhythm",
    "loudness",
    "music",
    "open_close",
    "graphics",
    "transitions",
    "framing",
)

GROUP_LABELS: dict[str, str] = {
    "format": "format",
    "pacing": "pacing",
    "rhythm": "rhythm",
    "punch_in": "punch-in",
    "transitions": "transitions",
    "captions_cadence": "captions cadence",
    "captions_look": "captions look",
    "graphics": "graphics",
    "framing": "framing",
    "color": "color",
    "loudness": "loudness",
    "music": "music",
    "open_close": "open and close",
}

PRESENCE: dict[str, tuple[str, ...]] = {
    "captions_present": tuple(
        n
        for n, s in TABLE.items()
        if s.group in ("captions_cadence", "captions_look") and n != "captions_present"
    ),
    "graphic_present": ("graphic_x_share", "graphic_y_share", "graphic_w_share"),
    "music_present": ("music_under_voice_db",),
    "end_card_present": ("end_card_length_s", "last_word_to_end_card_s"),
}
"""Presence targets and the targets that exist only when the feature does."""

CAPTION_TARGETS: tuple[str, ...] = ("captions_present", *PRESENCE["captions_present"])
GRAPHIC_TARGETS: tuple[str, ...] = ("graphic_present", *PRESENCE["graphic_present"])
FRAMING_TARGETS: tuple[str, ...] = ("face_center_y_share", "face_height_share")
ENDING_TARGETS: tuple[str, ...] = (
    "end_card_present",
    "end_card_length_s",
    "last_word_to_end_card_s",
)
TEXT_TARGETS: tuple[str, ...] = (
    *CAPTION_TARGETS,
    *GRAPHIC_TARGETS,
    *FRAMING_TARGETS,
    "caption_on_first_frame",
    "graphic_on_first_frame",
    *ENDING_TARGETS,
)
"""The 22 targets that need text recognition."""

WORD_TARGETS: tuple[str, ...] = (
    *CAPTION_TARGETS,
    "first_word_s",
    "pause_max_s",
    "music_under_voice_db",
    "last_word_to_end_card_s",
)
"""Targets that need the spoken words."""

PLATFORM_DEMOTED: tuple[str, ...] = (*GRAPHIC_TARGETS, "graphic_on_first_frame", *ENDING_TARGETS)
COLOR_TARGETS: tuple[str, ...] = tuple(n for n, s in TABLE.items() if s.group == "color")


def tolerance(name: str, value: float) -> float:
    """The window of section 3.3 for a target of this value."""
    spec = TABLE[name]
    return float(max(spec.floor, spec.share * abs(value)))


@dataclass
class Readings:
    """Everything the analyzer read from one reference, in the units targets use."""

    duration_s: float
    fps: float
    body_end_s: float
    shots: list[float] = field(default_factory=list)
    cut_times: list[float] = field(default_factory=list)
    cut_confidences: list[float] = field(default_factory=list)
    boundary_kinds: list[str] = field(default_factory=list)
    transition_lengths: list[float] = field(default_factory=list)
    zoom_fits: list[tuple[str, float, float]] = field(default_factory=list)
    end_card: dict[str, float] | None = None
    end_card_known: bool = False
    text_reason: str = ""
    speech_reason: str = ""
    words_method: str = ""
    words_validated: bool = True
    words: list[dict[str, Any]] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)
    caption_coverage: float | None = None
    caption_noisy: bool = False
    caption_frame0: bool | None = None
    graphic: dict[str, Any] | None = None
    graphic_frame0: bool | None = None
    faces: dict[str, float] | None = None
    hdr: bool = False
    shot_colors: list[dict[str, Any]] = field(default_factory=list)
    loudness: dict[str, float | None] | None = None
    audio: dict[str, Any] = field(default_factory=dict)
    tempo_bpm: float | None = None
    has_audio: bool = True
    platform: str = "local"
    signal_first_word: float | None = None


@dataclass(frozen=True)
class TargetRow:
    """One compiled target."""

    name: str
    value: float
    tolerance: float
    unit: str
    n: int
    method: str
    confidence: float

    @property
    def group(self) -> str:
        return TABLE[self.name].group

    @property
    def used(self) -> bool:
        return self.confidence >= USED_CONFIDENCE


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def _clean_shots(shots: Sequence[float], fps: float) -> list[float]:
    """Shots under 3 frames (a black first frame, a flash) leave the statistics."""
    floor = 3.0 / max(fps, 1.0)
    kept = [s for s in shots if s >= floor]
    return kept or list(shots)


def compile_targets(
    r: Readings,
) -> tuple[list[TargetRow], list[UnmeasuredReason], dict[str, float]]:
    """Targets, the unmeasured list and the confidence of every target written, demoted ones included."""
    rows: dict[str, TargetRow] = {}
    missing: dict[str, str] = {}

    def put(
        name: str,
        value: float | None,
        conf: float,
        *,
        n: int = 1,
        method: str,
        tol: float | None = None,
    ) -> None:
        if value is None or not math.isfinite(float(value)):
            return
        v = float(value)
        t = tolerance(name, v) if tol is None else float(tol)
        rows[name] = TargetRow(
            name=name,
            value=round(v, 4),
            tolerance=round(t, 4),
            unit=TABLE[name].unit,
            n=max(1, int(n)),
            method=method,
            confidence=round(max(0.0, min(1.0, conf)), 2),
        )

    def why(names: Sequence[str], reason: str) -> None:
        for name in names:
            if name not in rows and name not in missing:
                missing[name] = reason

    put("duration_s", r.duration_s, 1.0, method="ffprobe")

    # Pacing: body shots between cuts, the end card left out.
    shots = _clean_shots(r.shots, r.fps)
    cut_conf = float(np.mean(r.cut_confidences)) if r.cut_confidences else 0.9
    shot_factor = min(1.0, math.sqrt(len(shots) / 10.0)) if shots else 0.0
    pacing_conf = min(0.9, 0.9 * shot_factor * cut_conf)
    method = "hard_cuts/2, body shots between boundaries, shots under 3 frames left out"
    if shots:
        q25, q75 = float(np.percentile(shots, 25)), float(np.percentile(shots, 75))
        put("shot_length_median_s", _median(shots), pacing_conf, n=len(shots), method=method)
        put("shot_length_iqr_s", q75 - q25, pacing_conf, n=len(shots), method=method)
        put("shot_length_min_s", min(shots), pacing_conf, n=len(shots), method=method)
        put("shot_length_max_s", max(shots), pacing_conf, n=len(shots), method=method)
        body_cuts = len(r.cut_times)
        if r.body_end_s > 0:
            put(
                "cuts_per_minute",
                60.0 * body_cuts / r.body_end_s,
                pacing_conf,
                n=max(body_cuts, 1),
                method="hard_cuts/2, body cuts over body minutes",
            )
        if body_cuts >= 1:
            put(
                "time_to_first_cut_s",
                r.shots[0],
                pacing_conf,
                method="hard_cuts/2, length of the first shot",
            )
    if not r.cut_times:
        why(["time_to_first_cut_s"], "no cut in the reference")

    # Transitions.
    kinds = r.boundary_kinds
    if kinds:
        total = len(kinds)
        hard = sum(1 for k in kinds if k == "hard_cut")
        dis = sum(1 for k in kinds if k == "dissolve")
        dip = sum(1 for k in kinds if k in ("fade_through_black", "fade_through_white", "flash"))
        tconf = min(0.8, 0.8 * cut_conf / 0.9) if r.cut_confidences else 0.8
        tm = "boundary classifier/2: histogram windows, then luma dip, flash, wipe, blur and blend tests"
        put("hard_cut_share", hard / total, tconf, n=total, method=tm)
        put("dissolve_share", dis / total, tconf, n=total, method=tm)
        put("dip_share", dip / total, tconf, n=total, method=tm)
        put("other_transition_share", (total - hard - dis - dip) / total, tconf, n=total, method=tm)
        if r.transition_lengths:
            put(
                "transition_length_median_s",
                _median(r.transition_lengths),
                tconf,
                n=len(r.transition_lengths),
                method="median length of the gradual windows",
            )
        else:
            why(["transition_length_median_s"], "no gradual transition in the reference")
    else:
        why(
            [
                "hard_cut_share",
                "dissolve_share",
                "dip_share",
                "other_transition_share",
                "transition_length_median_s",
                "punch_in_share",
                "punch_in_median",
                "cuts_on_beat_share",
            ],
            "no cut in the reference",
        )

    # Punch-ins across hard cuts.
    same = [f for f in r.zoom_fits if f[0] in ("punch_in", "punch_out", "same_size")]
    zoomed = [f for f in same if f[0] in ("punch_in", "punch_out")]
    hard_count = sum(1 for k in kinds if k == "hard_cut")
    if hard_count and r.zoom_fits:
        fit_conf = float(np.mean([f[2] for f in same])) if same else 0.5
        zm = "zoom_fit/1, ORB and RANSAC similarity across each cut, overlays masked"
        known = [f for f in r.zoom_fits if f[0] != "unknown"]
        if known:
            put("punch_in_share", len(zoomed) / len(known), 0.9 * fit_conf, n=len(known), method=zm)
        if zoomed:
            ratios = [max(f[1], 1.0 / f[1]) for f in zoomed]
            put(
                "punch_in_median",
                _median(ratios),
                0.9 * float(np.mean([f[2] for f in zoomed])),
                n=len(zoomed),
                method=zm + ", median max(s, 1/s) over same-shot cuts",
            )
        else:
            why(["punch_in_median"], "no punch-in in the reference")
    elif hard_count:
        why(["punch_in_share", "punch_in_median"], "no punch-in fit could be made")

    # Captions, graphics, framing and the first frame need text recognition.
    if r.text_reason:
        why(TEXT_TARGETS, r.text_reason)
    else:
        _captions(r, put, why)
        _graphics(r, put, why)
        if r.faces and r.faces.get("share", 0.0) >= 0.5:
            fm = "Apple Vision face rectangles, largest face, median over samples"
            nf = int(r.faces.get("n", 1))
            put("face_center_y_share", r.faces["cy"], 0.8, n=nf, method=fm)
            put("face_height_share", r.faces["h"], 0.8, n=nf, method=fm)
        else:
            why(FRAMING_TARGETS, "no face in half the samples")
        _ending(r, put, why)

    # Color.
    if r.hdr:
        why(COLOR_TARGETS, "HDR reference")
    elif r.shot_colors:
        cm = "BT.709 luma percentile per shot inside the active picture, overlays masked, median over shots"
        ns = len(r.shot_colors)
        for leaf in ("luma_p5", "luma_p50", "luma_p95"):
            vals = [float(s[leaf]) for s in r.shot_colors if s.get(leaf) is not None]
            if vals:
                put(leaf, _median(vals) / 255.0, 0.85, n=ns, method=cm)
        chroma = [
            float(s["chroma_mean"]) for s in r.shot_colors if s.get("chroma_mean") is not None
        ]
        if chroma:
            put(
                "chroma_mean",
                _median(chroma),
                0.3,
                n=ns,
                method="mean CIE Lab chroma, not validated",
            )
        for leaf in ("neutral_a", "neutral_b"):
            vals = [float(s[leaf]) for s in r.shot_colors if s.get(leaf) is not None]
            if vals:
                put(
                    leaf,
                    _median(vals),
                    0.3,
                    n=len(vals),
                    method="mean of pixels with chroma under 12, not validated",
                )
            else:
                why([leaf], "too few neutral pixels")
        first = r.shot_colors[0].get("luma_p50")
        if first is not None:
            put("opening_luma", float(first) / 255.0, 0.85, method="luma p50 of the first shot")

    # Loudness and music.
    if not r.has_audio:
        why(
            ["integrated_lufs", "loudness_range_lu", "true_peak_db", "music_present", "tempo_bpm"]
            + list(WORD_TARGETS),
            "no audio stream",
        )
    else:
        ld = r.loudness or {}
        put("integrated_lufs", ld.get("integrated_lufs"), 0.95, method="ffmpeg ebur128")
        put("loudness_range_lu", ld.get("loudness_range_lu"), 0.9, method="ffmpeg ebur128")
        put("true_peak_db", ld.get("true_peak_db"), 0.9, method="ffmpeg ebur128 with peak=true")
        why(
            ["integrated_lufs", "loudness_range_lu", "true_peak_db"],
            "the audio is too quiet to measure",
        )
        a = r.audio
        music = a.get("music_present")
        if music is not None:
            put(
                "music_present",
                1.0 if music else 0.0,
                0.75,
                method="beat grid contrast >= 4.0 and autocorrelation peak >= 0.12",
            )
        if music:
            if r.tempo_bpm:
                put(
                    "tempo_bpm",
                    r.tempo_bpm,
                    0.85,
                    method="spectral flux, speech band muted under words, comb fit",
                )
            cob = a.get("cuts_on_beat")
            if cob and cob["n"] >= 4 and cob["share"] >= cob["chance"] + 0.25:
                put(
                    "cuts_on_beat_share",
                    cob["share"],
                    0.6 if cob["n"] >= 8 else 0.4,
                    n=cob["n"],
                    method="cuts within 70 ms of a beat on the fitted grid",
                )
            elif cob and cob["n"] >= 4:
                why(["cuts_on_beat_share"], "the reference is not cut to its music")
            else:
                why(["cuts_on_beat_share"], "fewer than 4 cuts")
            if r.words:
                if a.get("music_under_voice_db") is not None:
                    put(
                        "music_under_voice_db",
                        a["music_under_voice_db"],
                        0.3 if a.get("gap_s", 0.0) > 0.2 else DEMOTED,
                        method="music_level/1, level in 10 ms gaps inside speech (in-sample)",
                    )
                else:
                    why(["music_under_voice_db"], "no gap inside speech to read the bed in")
        else:
            why(["tempo_bpm", "cuts_on_beat_share"], "no music bed")
        if r.speech_reason:
            why(WORD_TARGETS, r.speech_reason)
            if r.signal_first_word is not None:
                put(
                    "first_word_s",
                    r.signal_first_word,
                    DEMOTED,
                    method="speech_onset/2 from the signal alone, no speech engine",
                )
        elif r.words:
            wm = r.words_method
            cap = 1.0 if r.words_validated else USED_CONFIDENCE
            if a.get("first_word_s") is not None:
                put(
                    "first_word_s", a["first_word_s"], min(0.6, cap), method=f"speech_onset/2; {wm}"
                )
            if a.get("pause_max_s") is not None:
                put(
                    "pause_max_s",
                    a["pause_max_s"],
                    min(0.3, cap),
                    n=max(1, int(a.get("pauses", 1))),
                    method=f"longest run of 150 ms or more with the speech band 12 dB under its median; {wm}",
                )
        why(["music_under_voice_db"], "no music bed")

    # Every name without a value gets a reason.
    for name in TABLE:
        if name not in rows and name not in missing:
            missing[name] = "not measurable on this reference"

    demoted: dict[str, float] = {}
    if r.platform not in ("", "local"):
        for name in PLATFORM_DEMOTED:
            if name in rows:
                rows[name] = TargetRow(**{**rows[name].__dict__, "confidence": DEMOTED})
    for name, row in rows.items():
        demoted[name] = row.confidence
    ordered = [rows[n] for n in TABLE if n in rows]
    return ordered, _reasons(missing), demoted


def _captions(r: Readings, put: Any, why: Any) -> None:
    if r.speech_reason:
        why(CAPTION_TARGETS, r.speech_reason)
        return
    ev = r.captions
    if not ev:
        put(
            "captions_present",
            0.0,
            0.95,
            method="captions/1, text lines matched to the spoken words; none found",
        )
        why(PRESENCE["captions_present"], "no captions in the reference")
        return
    scale = 0.5 if r.caption_noisy else 1.0
    if not r.words_validated:
        scale = min(scale, USED_CONFIDENCE)
    wm = f"captions/1, vision rev 3; {r.words_method}"
    n = len(ev)

    def c(base: float) -> float:
        return (
            base * scale
            if r.words_validated
            else min(base * (0.5 if r.caption_noisy else 1.0), USED_CONFIDENCE)
        )

    put("captions_present", 1.0, c(0.95), n=n, method=wm)
    if r.caption_coverage is not None:
        put("caption_coverage_share", r.caption_coverage, c(0.8), n=max(1, len(r.words)), method=wm)
    put("caption_words_per_cue_median", _median([e["words"] for e in ev]), c(0.85), n=n, method=wm)
    put(
        "caption_cue_length_median_s",
        _median([e["end"] - e["start"] for e in ev]),
        c(0.9),
        n=n,
        method=wm,
    )
    gaps = [ev[i + 1]["start"] - ev[i]["end"] for i in range(n - 1)]
    if gaps:
        put("caption_gap_median_s", _median(gaps), c(0.85), n=len(gaps), method=wm)
    else:
        why(["caption_gap_median_s"], "only one caption cue")
    put("caption_center_y_share", _median([e["cy"] for e in ev]), c(0.9), n=n, method=wm)
    put("caption_center_x_share", _median([e["cx"] for e in ev]), c(0.9), n=n, method=wm)
    heights = [h for e in ev for h in e["line_heights"]]
    if heights:
        put("caption_line_height_share", _median(heights), c(0.75), n=len(heights), method=wm)
    put("caption_lines_per_cue_median", _median([e["lines"] for e in ev]), c(0.85), n=n, method=wm)
    chars = [k for e in ev for k in e["chars"]]
    if chars:
        put("caption_chars_per_line_median", _median(chars), c(0.85), n=len(chars), method=wm)
    put(
        "caption_emphasis_share",
        sum(1 for e in ev if e.get("emphasis")) / n,
        c(0.7),
        n=n,
        method="captions/1, cues with words in a second, chromatic color",
    )


def _graphics(r: Readings, put: Any, why: Any) -> None:
    gm = "overlay/1, a text or logo box that holds its place across samples"
    if r.graphic:
        put("graphic_present", 1.0, 0.8, method=gm)
        x, y, w, _h = r.graphic["box"]
        put("graphic_x_share", x, 0.8, method=gm)
        put("graphic_y_share", y, 0.8, method=gm)
        put("graphic_w_share", w, 0.8, method=gm)
    else:
        put("graphic_present", 0.0, 0.8, method=gm)
        why(PRESENCE["graphic_present"], "no persistent graphic in the reference")
    if r.graphic_frame0 is not None:
        put(
            "graphic_on_first_frame",
            1.0 if r.graphic_frame0 else 0.0,
            0.8,
            method="text recognition on frame 0",
        )
    if r.caption_frame0 is not None and not r.speech_reason:
        put(
            "caption_on_first_frame",
            1.0 if r.caption_frame0 else 0.0,
            0.9,
            method="text recognition on frame 0",
        )
    elif r.speech_reason:
        why(["caption_on_first_frame"], r.speech_reason)


def _ending(r: Readings, put: Any, why: Any) -> None:
    em = "end card: the last shot is static (mean frame difference under 1 level) and carries text"
    if not r.end_card_known:
        why(ENDING_TARGETS, "the reference has no cut before its last shot")
        return
    if r.end_card:
        put("end_card_present", 1.0, 0.9, method=em)
        put("end_card_length_s", r.end_card["duration_s"], 0.9, method="last boundary to the end")
        if r.words and not r.speech_reason:
            gap = r.end_card["start_s"] - float(r.words[-1]["end"])
            put(
                "last_word_to_end_card_s",
                gap,
                min(0.3, 1.0),
                method=f"card start minus the end of the last word; {r.words_method}",
            )
        else:
            why(["last_word_to_end_card_s"], r.speech_reason or "no spoken words")
    else:
        put("end_card_present", 0.0, 0.9, method=em)
        why(["end_card_length_s", "last_word_to_end_card_s"], "no end card in the reference")


def _reasons(missing: dict[str, str]) -> list[UnmeasuredReason]:
    by: dict[str, list[str]] = {}
    for name in TABLE:
        if name in missing:
            by.setdefault(missing[name], []).append(name)
    out = []
    for reason, names in by.items():
        groups: list[str] = []
        for n in names:
            g = GROUP_LABELS.get(TABLE[n].group, TABLE[n].group)
            if g not in groups:
                groups.append(g)
        out.append(UnmeasuredReason(reason=reason, count=len(names), groups=groups, targets=names))
    out.sort(key=lambda u: (-u.count, u.reason))
    return out

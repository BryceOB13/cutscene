"""Semantic validation rules for edl/1. Owned by module M4 (see docs/internals/contracts.md).

One module per rule group: ``refs`` (ids and references), ``assets`` (files
and the pack), ``sources`` (segments against their sources), ``crops``,
``looks``, ``transitions``, ``timing`` (anchors and time order), ``overlays``,
``captions``, ``copy`` (banned words), ``features`` (the freeze rule) and
``spec`` (the spec stage). :data:`RULES` lists every rule the validator can
report; ``cutscene.core.validate`` runs them in order.
"""

from __future__ import annotations

from cutscene.core.rules.base import RuleContext, RuleInfo

__all__ = ["RULES", "RuleContext", "RuleInfo"]

RULES: dict[str, RuleInfo] = {
    # schema stage
    "schema.*": RuleInfo(
        "error",
        "schema",
        "The document does not match edl/1; the rule names the kind of mismatch, such as schema.missing.",
    ),
    "crop_even_for_420": RuleInfo(
        "error", "schema", "A crop value is odd, fractional or negative; 4:2:0 needs even pixels."
    ),
    # rules stage
    "unique_ids": RuleInfo(
        "error", "rules", "Two segments, two renditions or two overlays share an id."
    ),
    "source_exists": RuleInfo(
        "error", "rules", "A segment or cutaway names a source id that is not in sources."
    ),
    "asset_inside_roots": RuleInfo(
        "error", "rules", "A file reference resolves outside the allowed roots."
    ),
    "asset_exists": RuleInfo(
        "error", "rules", "A file reference or text style names something that is not there."
    ),
    "pack_declared": RuleInfo(
        "error",
        "rules",
        "A pack: path is used and the edit names no pack, or the named pack is not found.",
    ),
    "pack_asset_licensed": RuleInfo(
        "error", "rules", "A pack: file is not listed with a license in the pack's assets.json."
    ),
    "source_kind": RuleInfo(
        "error",
        "rules",
        "A clip or cutaway names an image or audio file, or a still names a video.",
    ),
    "sha256_matches": RuleInfo(
        "error", "rules", "A source's sha256 differs from the file's fingerprint."
    ),
    "in_before_out": RuleInfo("error", "rules", "A clip's in is not before its out."),
    "span_inside_source": RuleInfo(
        "error", "rules", "A clip's in or out, or a cutaway's span, lies outside the source."
    ),
    "crop_inside_source": RuleInfo("error", "rules", "A crop runs past the display frame."),
    "crop_aspect": RuleInfo(
        "error", "rules", "A crop is not at the master's or the rendition's shape within 1 px."
    ),
    "keyframes_ordered": RuleInfo(
        "error", "rules", "Speed or crop keyframe positions go backwards."
    ),
    "segment_zero_frames": RuleInfo("error", "rules", "A segment snaps to zero frames."),
    "voice_needs_unit_speed": RuleInfo(
        "error", "rules", "A clip asks for the voice bus at a speed other than 1."
    ),
    "real_fps_low": RuleInfo(
        "warning",
        "rules",
        "Source frame rate times slowest speed is under the spec's min_real_fps (23.976).",
    ),
    "look_exists": RuleInfo(
        "error", "rules", "A segment or cutaway names a look that is not in looks."
    ),
    "look_options": RuleInfo(
        "error",
        "rules",
        "A look's filter has an option the filter does not take, or its LUT is not a .cube file.",
    ),
    "transition_target": RuleInfo(
        "error",
        "rules",
        "into names no segment, end is used by anything but a dip, a dissolve or spin leads into the first segment, or two transitions lead into one segment.",
    ),
    "transition_needs_source": RuleInfo(
        "error", "rules", "A dissolve or spin lacks duration/2 of source beyond an in or out point."
    ),
    "transition_too_long": RuleInfo(
        "error", "rules", "A transition is longer than a segment it touches."
    ),
    "anchor_resolves": RuleInfo(
        "error",
        "rules",
        "An anchor or a rendition crop names a cut, segment, beat or caption that does not exist.",
    ),
    "time_order": RuleInfo(
        "error",
        "rules",
        "An overlay's from is not before its to, a bed's start is not before its end, or a start falls outside the timeline.",
    ),
    "overlay_on_canvas": RuleInfo(
        "warning",
        "rules",
        "An overlay is cut off by the master canvas or by a rendition's window.",
    ),
    "caption_order": RuleInfo(
        "error",
        "rules",
        "Cues are out of order, overlap, end before they start, or run past the end of the timeline.",
    ),
    "caption_lines": RuleInfo("error", "rules", "A cue needs more lines than the style allows."),
    "caption_chars": RuleInfo(
        "error", "rules", "A line is longer than the style's characters per line."
    ),
    "caption_safe_area": RuleInfo(
        "error", "rules", "The caption block leaves the pack's safe area in some rendition."
    ),
    "caption_emphasis": RuleInfo(
        "error",
        "rules",
        "An emphasis phrase does not occur in its cue's text, or a cue has more than the style allows.",
    ),
    "music_start_anchor": RuleInfo("error", "rules", "audio.music.start is a beat anchor."),
    "banned_words": RuleInfo(
        "error",
        "rules",
        "Card, overlay or caption text holds a word from the pack's or the spec's banned list.",
    ),
    "feature_not_rendered": RuleInfo(
        "error", "rules", "The edit uses a feature outside the renderer's RENDERED_FEATURES."
    ),
    "rule_skipped": RuleInfo(
        "warning",
        "rules",
        "A rule could not run because the module it needs is not installed or failed.",
    ),
    # spec stage
    "spec_fps": RuleInfo("error", "spec", "The timeline's frame rate is not one the spec allows."),
    "spec_renditions": RuleInfo(
        "error", "spec", "A rendition the spec asks for is missing or has another size."
    ),
    "spec_duration": RuleInfo("error", "spec", "The edit's length is outside the spec's window."),
    "spec_cuts_on_beat": RuleInfo(
        "error", "spec", "Too few cuts lie within the spec's tolerance of a beat."
    ),
    "spec_no_repeat_look": RuleInfo("error", "spec", "Two segments in a row use the same look."),
    "spec_min_sources": RuleInfo(
        "error", "spec", "The storyline uses fewer different sources than the spec asks for."
    ),
    "spec_ramp_share": RuleInfo("error", "spec", "Too few clips carry a speed ramp."),
    "spec_end_card": RuleInfo("error", "spec", "The last segment is not a card."),
    "spec_loudness": RuleInfo(
        "warning", "spec", "audio.master differs from the spec's loudness target or peak ceiling."
    ),
    # rules stage, from R1 when the pack holds style targets (docs/internals/contracts.md 8.0 item 9)
    "style.source_is_reference": RuleInfo(
        "error", "rules", "A source file is a reference video, which is measured and never cut in."
    ),
    "style.*": RuleInfo(
        "warning",
        "rules",
        "The edit is outside a measured style target of its pack; an error when the pack marks the target hard.",
    ),
}
"""Every rule the validator reports, with its severity, stage and a one-line description."""

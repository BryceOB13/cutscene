# Checks

This page lists what `cutscene check` (the tool `run_checks`) measures on rendered files, which check set runs which check, where the thresholds come from, and what the checks cannot see. The tables are generated from the check registry and the check-set files by `docs/internals/generate.py`.

A check is code that measures a file. It does not take the agent's word for anything: a render that reports `-14.0 LUFS` is measured again from the delivered file, and a frame the receipt lists is rebuilt from its source and compared.

## Running checks

On a render folder (it holds `receipt.json`, so every check can run):

```
cutscene check out/first --task lineup_reel
```

With your own spec, inline or from a file:

```
cutscene check out/first --spec '{"format": "lineup", "duration_max_s": 7.0, "cuts_on_beat_min": 1.0, "end_card": true}'
```

```json
{
  "status": "ok",
  "result": {
    "ok": false,
    "passed": 18,
    "failed": 1,
    "total": 19,
    "check_set": "house@1",
    "problems": [
      {
        "name": "duration",
        "rendition": "9x16",
        "measured": 7.667,
        "wanted": "0 to 7.0 s",
        "detail": "Length 7.67 s is outside 0 to 7.0 s."
      }
    ],
    "report": "out/first/checks.json"
  },
  "elapsed_ms": 4211
}
```

On files cutscene did not render (files mode):

```
cutscene check --files delivered.mp4 --spec '{"format": "free"}'
```

Without a receipt, the checks that need one (`provenance`, `joins_clean`, `originals_untouched`) are skipped and the result says so. Checks that need the edit list, the stems or a transcript are skipped the same way when those are missing.

The result lists failures only (under the `max` profile it also lists what passed). `checks.json` beside the render holds every check's measured value, wanted value, method and detail. `render --task` runs the task's check set as part of the render.

## Layers

- **delivery**: the container, codecs, size, frame rate, color tags, faststart, duration, loudness, true peak, clipping, black and frozen stretches.
- **content**: whether the file is what the edit says: provenance, cut points, speech at the start, cuts clear of words, caption coverage, sync and layout, logo, music under voice, clean joins, cuts on the beat, consistent looks, untouched originals.
- **brief**: what the task asked for: required sentences, spelled names, an end card, every rendition, a report.
- **style**: a context pack's measured style targets, each with a tolerance (below).

## The checks

<!-- BEGIN GENERATED: checks -->
30 named checks. Columns on the right say which check set runs each one.

| Check | Layer | Per rendition | Needs | What it measures | house@1 | social@1 |
|---|---|---|---|---|---|---|
| `container` | delivery | yes | the files | The file is an MP4 holding the spec's video codec in the spec's pixel format. | yes | yes |
| `size` | delivery | yes | the files | The display size equals the spec rendition of the same id, with no rotation metadata. | yes | yes |
| `fps` | delivery | yes | the files | The frame rate is one the spec allows, compared as exact rationals. | yes | yes |
| `color_tags` | delivery | yes | the files | Primaries, transfer and matrix are all tagged with the spec's color (bt709). | yes |  |
| `faststart` | delivery | yes | the files | The moov box comes before the first mdat box, so playback starts before the download ends. | yes |  |
| `audio_format` | delivery | yes | the files | The first audio stream uses the spec's codec at the spec's sample rate. | yes |  |
| `duration` | delivery | yes | the files | The container duration lies between the spec's shortest and longest length. | yes | yes |
| `loudness` | delivery | yes | the files | Integrated loudness (EBU R 128) of the delivered file is within tolerance of the target. | yes | yes; `lufs = -14.0`, `lufs_tolerance = 1.0` |
| `true_peak` | delivery | yes | the files | True peak (4x oversampled) of the delivered file is at or under the ceiling. | yes | yes; `true_peak_max_db = -1.0` |
| `no_clipping` | delivery | yes | the files | No sample at full scale and no flat-topped run, even one a peak meter passes. | yes |  |
| `no_black` | delivery | yes | the files | The longest black stretch outside declared cards and dips is at most ``max_black_s``. | yes | yes; `max_black_s = 0.8` |
| `no_freeze` | delivery | yes | the files | The longest frozen stretch outside declared cards and stills is at most ``max_freeze_s``. | yes | yes; `max_freeze_s = 3.0` |
| `provenance` | content | yes | receipt | Rows equal decoded frames, run without gaps, name real source frames, and pass the neighbor test. | yes |  |
| `edl_matches_render` | content | yes | edl | Duration and cut points of each file against ``edl.layout``. | yes | yes |
| `speech_at_start` | content | no | stems, transcript | The first speech onset, from the signal, falls within ``speech_at_start_max_s`` of frame 0. | yes; `speech_at_start_max_s = 0.15` | yes; `speech_at_start_max_s = 0.15` |
| `cuts_between_words` | content | no | edl, transcript | Every cut sits at least ``word_edge_clearance_s`` from every word edge of the timeline words. | yes | yes; `word_edge_clearance_s = 0.05` |
| `caption_coverage` | content | no | edl, transcript | Share of spoken words that fall inside a cue whose text contains them. | yes; `caption_coverage_min = 1.0` |  |
| `caption_sync` | content | no | edl, transcript | Every cue starts within ``caption_sync_max_s`` of the onset of its first word. | yes |  |
| `caption_layout` | content | yes | edl | Lines per cue and characters per line within the style's limits, and the block inside the safe area. | yes | yes; `max_chars_per_line = 45` |
| `logo_persistent` | content | yes | pack | Share of frames sampled at 2 fps where the pack's logo is found within ``logo_tolerance_px`` of its place. | yes; `logo_min_share = 0.99` | yes; `logo_min_share = 0.99` |
| `music_under_voice` | content | no | stems | During speech the music stem sits at least ``music_under_voice_min_db`` under the voice stem. | yes; `music_under_voice_min_db = 10.0` | yes; `music_under_voice_min_db = 10.0` |
| `joins_clean` | content | no | receipt, stems | High-band energy on mix.wav 5 ms either side of every cut is at most 12 dB above its level 50 ms away. | yes; `max_spike_db = 12.0` |  |
| `cuts_on_beat` | content | no | beats, edl | Share of cuts within ``beat_tolerance_s`` of a beat of the music on the timeline. | yes; `cuts_on_beat_min = 0.8` |  |
| `looks_consistent` | content | yes | receipt | Each segment's center patch in Lab is within ``max_delta_e`` (CIEDE2000) of its look's median. | yes; `max_delta_e = 4.0` |  |
| `originals_untouched` | content | no | receipt | Every source's fingerprint after the run equals the one the receipt recorded. | yes |  |
| `must_say` | brief | no | transcript | Each required sentence is spoken in the output or shown on screen, word for word. | yes |  |
| `names_spelled` | brief | no | transcript | Every listed name appears with exactly its spelling wherever it is shown. | yes |  |
| `end_card` | brief | no | edl | The last storyline segment is a card. | yes | yes |
| `renditions_present` | brief | no | the files | One delivered file per rendition the spec asks for. | yes | yes |
| `report` | brief | no | the files | When the spec requires a report, the output folder holds a non-empty REPORT.md. | yes | yes |
<!-- END GENERATED: checks -->

`house@1` is the default set. `social@1` is a shorter comparison set with looser limits: 45 characters a caption line, a 3.0 s freeze, 0.8 s of black and 50 ms of clearance at word edges. A released set never changes; a change is a new version file under `src/cutscene/core/checks/sets/`, and a run record stores the set's label and hash.

## Thresholds

Thresholds come from the spec, which comes from the task (`tasks/<id>/task.toml`, table `[spec]`), from a spec file, or inline. A check set's `params` fill in a threshold only where the spec leaves it unset. The spec fields and their defaults:

| Field | Default | Used by |
|---|---|---|
| `format` | `free` | `lineup` and `ramp` turn on the beat rules; `talking_head` turns on the speech and caption rules |
| `fps_allowed` | any | `fps` |
| `renditions` | any size | `size`, `renditions_present` |
| `duration_min_s`, `duration_max_s` | unset | `duration` |
| `video_codec`, `pix_fmt`, `color` | `h264`, `yuv420p`, `bt709` | `container`, `color_tags` |
| `faststart` | true | `faststart` |
| `audio_codec`, `audio_sample_rate` | `aac`, 48000 | `audio_format` |
| `lufs`, `lufs_tolerance` | -14.0, 1.0 | `loudness` |
| `true_peak_max_db` | -1.0 | `true_peak` |
| `max_black_s` | 0.5 | `no_black` |
| `max_freeze_s` | 1.5 | `no_freeze` |
| `beat_tolerance_s` | 0.07 | `cuts_on_beat` |
| `cuts_on_beat_min` | unset | `cuts_on_beat` |
| `end_card` | false | `end_card` |
| `speech_at_start_max_s` | unset (0.15 in `house@1`) | `speech_at_start` |
| `word_edge_clearance_s` | 0.03 | `cuts_between_words` |
| `caption_coverage_min` | unset (1.0 in `house@1`) | `caption_coverage` |
| `caption_sync_max_s` | 0.1 | `caption_sync` |
| `logo_min_share`, `logo_tolerance_px` | unset (0.99 in `house@1`), 8.0 | `logo_persistent` |
| `music_under_voice_min_db` | unset (10.0 in `house@1`) | `music_under_voice` |
| `must_say`, `names_spelled` | empty | `must_say`, `names_spelled` |
| `require_report` | false | `report` |

The spec model is `cutscene.schemas.task.Spec`; its JSON Schema is in `schema/tools.schema.json` under the `run_checks` input.

## Hard and soft

Each entry of a check set is hard or soft; entries are hard unless the set says otherwise. A run passes when every hard check passes, and a soft check is reported without failing it. Style targets are soft unless the pack marks one hard. A skipped check is reported with its reason and does not count as a pass.

## Style targets

A context pack's `style.json` holds numeric targets measured from finished edits or from reference videos, each with a tolerance and a count of the edits it came from. `cutscene check --pack <name>` adds them to the run.

<!-- BEGIN GENERATED: style-checks -->
54 style targets can be checked: `duration_s`, `shot_length_median_s`, `shot_length_iqr_s`, `shot_length_min_s`, `shot_length_max_s`, `cuts_per_minute`, `cuts_on_beat_share`, `speed_change_share`, `slow_motion_share`, `dissolve_share`, `transition_length_median_s`, `end_card_length_s`, `punch_in_median`, `integrated_lufs`, `loudness_range_lu`, `true_peak_db`, `music_under_voice_db`, `tempo_bpm`, `opening_luma`, `first_word_s`, `caption_chars_per_line_median`, `caption_cue_length_median_s`, `caption_coverage_share`, `pause_max_s`, `punch_in_share`, `hard_cut_share`, `dip_share`, `other_transition_share`, `captions_present`, `caption_words_per_cue_median`, `caption_gap_median_s`, `caption_center_y_share`, `caption_center_x_share`, `caption_line_height_share`, `caption_lines_per_cue_median`, `caption_emphasis_share`, `graphic_present`, `graphic_x_share`, `graphic_y_share`, `graphic_w_share`, `face_center_y_share`, `face_height_share`, `luma_p5`, `luma_p50`, `luma_p95`, `chroma_mean`, `neutral_a`, `neutral_b`, `music_present`, `time_to_first_cut_s`, `caption_on_first_frame`, `graphic_on_first_frame`, `end_card_present`, `last_word_to_end_card_s`.
<!-- END GENERATED: style-checks -->

How targets are made is in [packs.md](packs.md) and [reference-edits.md](reference-edits.md).

## Photo carousels

`cutscene photo check` runs the carousel checks on a `post/1` render:

<!-- BEGIN GENERATED: photo-checks -->
| Check | Layer |
|---|---|
| `photo_post_json` | delivery |
| `photo_slide_count` | brief |
| `photo_sizes` | delivery |
| `photo_sources_and_crops` | content |
| `photo_cover` | brief |
| `photo_caption` | brief |
| `photo_alt_text` | brief |
| `photo_grade_recipe` | brief |
| `photo_storyboard` | brief |
| `photo_brand_voice` | brief |
| `photo_report` | brief |
| `photo_originals_untouched` | content |
| `photo_delta_e_spread` | content |
| `photo_person_box` | content |
<!-- END GENERATED: photo-checks -->

`photo_person_box` needs OpenCV's YuNet face model and skips when it is not available.

## What the checks found on real footage

The checks were built against generated test media, then run on real footage. On that footage they found five bugs in themselves that the generated media never showed, and each now has a regression test:

- `music_under_voice` read each 0.4 s window 200 ms late, and scored a correctly ducked mix at +2.19 dB when it measured -11.36 dB.
- `joins_clean` compared a stem's absolute level with the mix's level. Stems are written before the master gain, so every beat-cut reel failed. It now compares the stem's own rise.
- `logo_persistent` compared edges that included the logo's outline, which changes with the picture behind it, and found a 30 px logo in 10 of 13 frames. It now compares only pixels inside the logo.
- `provenance` compared graded output frames with ungraded references and failed 7 and 8 of 10 frames on a graded reel. It now grades the references and samples motion inside shots.
- `caption_sync` snapped mid-phrase cue onsets to another word's start and read errors of 0.143 to 0.236 s that were not there. It now refines only after a pause and inside the word's own span.

Run on a delivered talking-head cut that a reviewer had rejected, with no edit list beside it, the checks found 1.72 s of room sound before the first word (1.735 s by hand) and the logo missing from all 59 sampled frames. They did not catch the other two complaints, caption quality and room noise.

## What the checks cannot see

- Taste. The checks catch a broken file, not a dull cut.
- Room noise. No check measures it.
- Burned-in captions in a file that has no edit list. They are not read from the pixels.
- An intended still frame in a file with no edit list reads as a freeze, because nothing declares it.
- Clip quality and framing in the benchmark are scored against a footage quality map and stay soft until the map's agreement with the footage owner's picks is reported.

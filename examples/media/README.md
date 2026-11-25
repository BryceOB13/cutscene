# Sample media

Real footage, photos and music for running the examples without bringing your own files: seven short clips, eight photos and one instrumental, about 11 MB in all. `cutscene demo` renders the edits in [`../demo/`](../demo/) from these files.

The media is licensed CC BY-NC-ND 4.0, not under the code's MIT license. You may run the examples and edit the files on your own machine; you may not use them commercially or share edited versions. See [`LICENSE-MEDIA.md`](LICENSE-MEDIA.md).

`manifest.json` lists every file with its sha256, size, kind and size in pixels, in the `sample/1` format (the `SampleManifest` model in `src/cutscene/schemas/media.py`). `cutscene demo` checks every file against it before it runs and refuses a set that does not match.

## Video clips (`clips/`)

Seven clips, 3 to 4 seconds each, 1080x608 (16:9), H.264, no audio. Six are graded to Rec.709. One is left in camera log so you can grade it yourself.

| File | What is in it | What it is for |
|---|---|---|
| `hold_front.mp4` | One person standing square to the camera, hands behind the back, still. | Reframing 16:9 to 9:16 or 4:5 around a centered subject; placing a caption away from the face. |
| `hand_on_hip.mp4` | One person, hand on hip, looking at the camera. Locked-off camera. | A second single-person shot for cut and reframe tests. |
| `pair_hold.mp4` | Two people side by side, one arm over the other's shoulder, both facing the camera. | A vertical crop that has to keep two faces inside a 342 px window. |
| `back_print.mp4` | Full-length back view, standing still, print on the back of the shirt. | Head-to-toe framing and checking that print on clothing stays readable. |
| `garment_back.mp4` | Close back view, hands pulling the hem of the shirt tight to show the print. | Detail crops and punch-ins on clothing. |
| `leaves_5994.mp4` | One person standing still while leaves fall around him. Kept at 59.94 fps. | Slow motion and speed ramps from real frames. On a 29.97 or 30 fps timeline, half speed shows every camera frame once, with no invented in-between frames. |
| `slog3_ungraded.mp4` | One person walking toward the camera and stopping. Ungraded camera log (S-Log3, full range). | Grading before and after. It looks flat and grey on purpose. |

The graded clips play at 29.97 fps in real time (every other frame of the 59.94 fps camera file). The log clip was re-encoded with no color change, so it matches the camera file apart from size and compression.

## Photos (`photos/`)

Eight camera JPEGs, 1200x1800 (portrait), resized from the full camera frame and stripped of metadata, with no grade applied. One frame from each burst, so no two are near-duplicates.

| File | What is in it |
|---|---|
| `look_01.jpg` | One person, front view from the knees up, standing square, neutral face. |
| `look_02.jpg` | One person, back view, print on the back readable. |
| `look_03.jpg` | One person, waist up, front view, calm. |
| `look_04.jpg` | One person, front view from the knees up, hands at the hips. |
| `look_05.jpg` | One person, hands in pockets, leaves falling. |
| `look_06.jpg` | One person, back view, hands behind the head. |
| `look_07.jpg` | Two people turned toward each other, faces in profile, one arm over the other's shoulder. |
| `look_08.jpg` | One person seated on a stool, back to the camera, looking over the shoulder. |

## Music (`audio/`)

`beat_125bpm.m4a` is a 30.7 second instrumental, 125 BPM, AAC 192 kb/s, 48 kHz stereo. It is exactly 16 bars and starts on a downbeat, so a beat falls every 0.48 s and a bar every 1.92 s, and the file loops cleanly. Run from this folder, `uv run cutscene beats audio/beat_125bpm.m4a` reads 125.0 BPM, 64 beats, the first at 0.004 s.

## Crop windows

Every crop in an edit list is in source pixels, `[x, y, width, height]`. The windows the examples use:

| Source | 9:16 window | 4:5 window |
|---|---|---|
| A 1080x608 clip | 342x608, x from 0 to 738 | 486x608, x from 0 to 594 |
| A 1200x1800 photo | 1012x1800, x from 0 to 188 | 1200x1500, y from 0 to 300 |

A 342x608 window is shown at 360x640 in the demo reels, which is close to its own size. A 1080x1920 render of these clips would enlarge them 3.2 times and look soft, so the examples stay small.

## Running the edits by hand

The edit lists in `../demo/` name their files relative to this folder (`clips/hold_front.mp4`), so run cutscene from here. `cutscene.toml` in this folder makes this folder and `../demo` the read roots and `out/` at the repository root the output folder:

```sh
cd examples/media
uv run cutscene validate ../demo/lineup_reel.json
uv run cutscene render ../demo/lineup_reel.json --out-dir ../../out/lineup_reel --no-draft
```

[`../demo/README.md`](../demo/README.md) has every command with its output.

## How the set was made

Each clip is one continuous span of one camera file (1920x1080, 59.94 fps, S-Log3, H.264), scaled to 1080x608. The graded clips went through one S-Log3 to Rec.709 LUT at the exposure step listed; no other look was applied.

| File | Camera file | Span | Frames | Exposure step |
|---|---|---|---|---|
| `clips/hold_front.mp4` | C0002 | 85.50 to 88.70 s | 96 | +1.00 EV |
| `clips/hand_on_hip.mp4` | C0008 | 1.55 to 4.55 s | 90 | +1.00 EV |
| `clips/pair_hold.mp4` | C0034 | 9.70 to 13.10 s | 102 | +1.00 EV |
| `clips/back_print.mp4` | C0009 | 227.50 to 231.50 s | 120 | +1.00 EV |
| `clips/garment_back.mp4` | C0028 | 21.30 to 24.30 s | 90 | +1.33 EV |
| `clips/leaves_5994.mp4` | C0027 | 2.00 to 5.50 s | 210 at 59.94 fps | -0.33 EV |
| `clips/slog3_ungraded.mp4` | C0001 | 40.62 to 43.72 s | 93 | none, left in log |

The photos are the camera's own JPEG renders (5472x3648, rotated upright), resized to 1200x1800. The music is a 16-bar section (30.72 to 61.44 s) of an instrumental master owned by the rights holder, lowered 3 dB so it does not clip after AAC encoding.

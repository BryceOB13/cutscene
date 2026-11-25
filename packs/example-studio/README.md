# example-studio

The house style of a fictional studio, written as a context pack. A pack is a folder that holds a brand's colors, logo, caption styles, grade, sound effects, end cards, house rules and style targets. cutscene turns it into two things: a brief that an agent reads before it edits (`uv run cutscene context example-studio`), and rules and checks that hold the edit to the style.

An edit list opts in with `"pack": "example-studio"` and then names pack files as `pack:<path>`. The demo reels in [`../../examples/demo/`](../../examples/demo/) use this pack for their look, logo, caption style and sound effect.

## Files

| File | What it is | How an edit list uses it | What holds the edit to it |
|---|---|---|---|
| [`pack.toml`](pack.toml) | Name, canvas, brand colors, logo placement, safe area, default caption style, audio targets, edit habits, banned words. Every key has a comment. | `"pack": "example-studio"` | validator rules `caption_safe_area`, `caption_chars`, `caption_lines`, `caption_emphasis`, `banned_words`; checks `logo_persistent`, `loudness`, `true_peak`, `music_under_voice`, `speech_at_start`, `names_spelled` |
| [`rules.md`](rules.md) | House rules in plain sentences, by section. The brief carries them as written. | read by the agent in the brief | see "Which rules are checked" below |
| [`captions/`](captions/) | Caption and text styles: `plate` (on a plate), `bold` (upper case, outlined) and `lower-third` (one left-aligned line for names). | `"style": "pack:captions/plate"` on captions or a text overlay | the `caption_*` validator rules |
| [`logos/bug.png`](logos/bug.png) | The logo bug, 360x120 with transparent corners, drawn at twice the size it is placed at. | `"image": "pack:logos/bug.png"` on an image overlay | `logo_persistent` |
| [`looks/warm.cube`](looks/warm.cube) | A 17-point 3D LUT: reds up 3 percent, blues down 7 percent, a light S-curve. | `"lut": "pack:looks/warm.cube"` in a look | |
| [`sfx/`](sfx/) | Four sounds: `whoosh.wav` (0.6 s, peaks at 0.4 s), `pop.wav` (90 ms), `tick.wav` (50 ms), `room_tone.wav` (2 s, loops without a seam). `assets.json` gives each one's hit time and starting gain. | `"file": "pack:sfx/whoosh.wav"` in `audio.sfx`, anchored with `"at": "cut:2"` or `"at": "caption:1"`; room tone in `audio.ambience` | |
| [`templates/card.html`](templates/card.html), [`templates/card-9x16.html`](templates/card-9x16.html) | End cards as HTML, filled with the card's `text` and `sub` and the pack's colors. They need Chrome; a card with no template is drawn without it. | `"template": "pack:templates/card-9x16.html"` on a card segment | |
| [`references/`](references/) | Three frames that show where the logo, the caption plate and the end card sit. The brief lists them, and an agent can look at them before it edits. | | |
| [`notes/2026-11-20_intro_v1.json`](notes/2026-11-20_intro_v1.json) | A `notes/1` review of a past cut. Its notes come back in the brief under "Corrections from past notes", so the next edit starts from them. | | |
| [`style.json`](style.json) | 13 style targets (shot lengths, cuts per minute, speed changes, transitions, end card, punch-in, caption measures), each a value with a tolerance and `n`, the number of edits it was measured on. | | soft `style_*` checks |
| [`assets.json`](assets.json) | Every pack file with its sha256, role, license and notes. | | rule `pack_asset_licensed`; `uv run cutscene pack check example-studio` |

`style.json` was measured from the two talking-head edits in [`../../examples/edl/`](../../examples/edl/), so `n` is 2. A beat-cut reel misses some of these targets on purpose (it has slow motion and longer shots), which is why the demo reels pass every hard check and fail a few soft style targets. To measure targets from your own finished edits, use `uv run cutscene pack import`.

## Which rules are checked

| Rule in `rules.md` | Checked by |
|---|---|
| Captions show the words as spoken, spelled right, one emphasized word at most. | `caption_emphasis` (one emphasized word), `names_spelled` (spelling of the names in `[copy] spelling`) |
| A talking cut opens on the first word (`[edit] open_on_first_word` in `pack.toml`). | `speech_at_start` |
| Music 12 dB under the voice (`[audio] music_under_voice_db`). | `music_under_voice` |
| Every other line in `rules.md` | Not checked. The agent reads it in the brief, and a person judges it. |

## Make it yours

1. Copy the folder: `mkdir -p local/packs && cp -R packs/example-studio local/packs/my-studio`. cutscene looks for packs in `local/packs/` and then `packs/`, and git ignores `local/`.
2. In `pack.toml`, change `name` to `my-studio`, then the colors, the logo placement and the caption defaults.
3. Replace the logo, the LUT and the sounds with your own files, and list each one with its license in `assets.json`. `uv run cutscene pack check my-studio` reports a file that is missing, changed or unlicensed.
4. Rewrite `rules.md` in your own words.
5. Run `uv run cutscene context my-studio` and read the brief an agent will get. It is cut to fit the profile's token budget and says so when it is cut.

The files in this folder are under the repository's MIT license. The logo, the LUT, the sounds and the reference frames were made by code in `src/cutscene/packs/example.py`, and `uv run python -m cutscene.packs.example` rebuilds them; `tests/packs/test_load.py` checks the committed files against that code.

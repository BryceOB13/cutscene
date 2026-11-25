# Measured on real footage

This page lists what cutscene's own tools measured on real footage, each number with its method. No model ran in any of these: they test the tools, not an agent. Agent runs are in [benchmark.md](benchmark.md) and [cost.md](cost.md).

Machine: an Apple M4 Mac with 24 GB, Nov 23 and 24, 2026. Wall times in this repository's records were taken while the machine ran other jobs, so they are upper bounds.

| What | Result | How it was measured |
|---|---|---|
| A beat-cut fashion reel | 28 of 30 checks pass, and the two failures are true | A 14.7 s reel in two sizes. The instrumental is clipped at its source (18,009 full-scale samples), and 163 flattened crests survive mastering. |
| Cuts on the beat | 8 of 8 within 11 ms | Cut times in the render against the measured beat grid. |
| A talking-head cut from one phone clip | Three passes; the third passes all 38 hard checks | The first pass failed four hard checks, all from the edit: two cuts too close to words, a cut into a word that clicked at 18.4 dB, and captions off by 0.185 s. |
| Word timing | Median error 13.5 ms, against 252.5 ms for the recognizer's own times | An independent onset scan, 10 phrase starts. cutscene moves each word edge onto the audio. |
| Beat grids | 90.0 and 108.0 BPM, every beat within 2.26 ms | Two instrumentals against a hand reading. On 60 tracks whose names state their tempo, with the name ignored, the tempo step read 53 exactly, 3 at half and 4 at two thirds. |
| Clipping below full scale | 131 flattened crests on a clip a peak meter called clean at -4.9 dBFS | None found on three clean finished videos or on 12 limiter-mastered test files. |
| The audio master | -14 LUFS, true peak under -1 dBTP after AAC encoding, music a median 16.2 dB under the voice | A 26 s voice-and-music mix with 12 dB ducking, 89 speech regions (minimum 7.1 dB). On a music-only reel the default AAC coder overshot the ceiling by more than 4 dB; the renderer now measures the encoded audio and switches coder when it does. |
| Frame provenance | The named source frame was the closest match in 10 of 10 samples, by at least 1 dB | PSNR against the neighbouring source frames, on 4K HLG phone video and on a beat-cut reel. |
| A delivered cut with no edit list | Two of four reviewer complaints found, two missed | Found: 1.72 s of room sound before the first word (1.735 s by hand) and the logo missing from all 59 sampled frames. Missed: caption quality and room noise. |
| Reading footage | 43 camera files (65 minutes) in 2,599 tokens | Default `ffprobe` output for the same files is 40,682 tokens. A shell agent that scripts `ffprobe -show_entries -of csv` reads about as little; cutscene makes the compact form the default. |


What these rows do not show: an agent's judgment, taste, or how the tools behave on footage unlike this (long interviews, multi-camera shoots, HDR deliveries). Samples are small; read the counts.

More on each: the checks and what they found on real footage are in [checks.md](checks.md), the recorded agent runs and the benchmark's rules are in [benchmark.md](benchmark.md), and the failures that led to several of these measurements are in [failures.md](failures.md).

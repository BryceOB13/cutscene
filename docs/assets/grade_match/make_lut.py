"""Write slog3_to_rec709.cube: Sony S-Log3 / S-Gamut3.Cine to Rec.709 with no exposure step.

The sample set's graded clips used the same conversion one stop brighter (EV = 1.0). At
that step the white wall of clips/slog3_ungraded.mp4 clips, so this example leaves it at 0.
Every step is a published formula; no camera maker's LUT file is copied.

1. S-Log3 code value to scene linear (Sony, "Technical Summary for S-Gamut3.Cine/S-Log3
   and S-Gamut3/S-Log3"), input taken as full-range code value / 1023.
2. S-Gamut3.Cine to ITU-R BT.709 primaries, the 3x3 matrix from the same summary.
3. The exposure step: linear times 2 ** EV, which is 1 here.
4. The ITU-R BT.709 OETF, clipped to 0..1.

Run: python3 make_lut.py [size] > slog3_to_rec709.cube   (size defaults to 33)
"""

from __future__ import annotations

import math
import sys

EV = 0.0
SG3C_TO_709 = (
    (1.6269474, -0.5401385, -0.0868089),
    (-0.1785155, 1.4179409, -0.2394254),
    (-0.0444361, -0.1959199, 1.2403560),
)


def slog3_to_linear(x: float) -> float:
    code = x * 1023.0
    if code >= 171.2102946929:
        return (10.0 ** ((code - 420.0) / 261.5)) * (0.18 + 0.01) - 0.01
    return (code - 95.0) * 0.01125000 / (171.2102946929 - 95.0)


def oetf_709(lin: float) -> float:
    lin = min(max(lin, 0.0), 1.0)
    if lin < 0.018:
        return 4.5 * lin
    return 1.099 * lin**0.45 - 0.099


def main() -> None:
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 33
    gain = 2.0**EV
    out = [
        f'TITLE "S-Log3 S-Gamut3.Cine to Rec.709, {EV:+.2f} EV"',
        "# Computed from Sony's published S-Log3 curve and S-Gamut3.Cine to BT.709 matrix,",
        f"# times 2 ** {EV} in linear, then the BT.709 OETF clipped to 0..1. See make_lut.py.",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0 0 0",
        "DOMAIN_MAX 1 1 1",
    ]
    n = size - 1
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lin = [slog3_to_linear(v / n) for v in (r, g, b)]
                rgb = [
                    sum(m * c for m, c in zip(row, lin, strict=True)) * gain for row in SG3C_TO_709
                ]
                vals = [oetf_709(c) for c in rgb]
                if any(math.isnan(v) for v in vals):
                    raise SystemExit("nan in LUT")
                out.append(" ".join(f"{v:.6f}" for v in vals))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()

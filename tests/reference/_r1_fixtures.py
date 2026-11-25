"""Generated fixtures for the reference tests: transitions, cut ladders, ladders of known changes.

Every clip is built here with ffmpeg lavfi sources and ``xfade``; nothing is
read from disk but the generated test set. Clips are small (at most 270 by
480) so each test file stays under 60 s on a loaded machine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from cutscene.core import ffmpeg as ff

W, H, FPS = 270, 480, 30

# Moving lavfi sources with distinct color statistics, one per segment.
SOURCES = (
    "testsrc2=s={w}x{h}:r={r}:d={d}",
    "smptehdbars=s={w}x{h}:r={r}:d={d}",
    "testsrc2=s={w}x{h}:r={r}:d={d},hue=h=120:s=1.5",
    "testsrc=s={w}x{h}:r={r}:d={d},hue=h=300:s=2",
    "testsrc2=s={w}x{h}:r={r}:d={d},hue=h=240,eq=brightness=-0.15",
    "testsrc=s={w}x{h}:r={r}:d={d}",
    "testsrc=s={w}x{h}:r={r}:d={d}",
    "yuvtestsrc=s={w}x{h}:r={r}:d={d}",
)

# Seven transitions into segments 1 to 7, as (xfade name or "cut", duration in seconds).
TRANSITIONS = (
    ("fade", 0.5),
    ("fadeblack", 0.6),
    ("hblur", 0.3),
    ("fadewhite", 0.2),
    ("cut", 0.0),
    ("cut", 0.0),
    ("wipeleft", 0.4),
)
EXPECT = {
    "fade": "dissolve",
    "fadeblack": "fade_through_black",
    "hblur": "whip",
    "fadewhite": "flash",
    "cut": "hard_cut",
    "wipeleft": "wipe",
}


def _source(index: int, seconds: float, size: tuple[int, int] = (W, H)) -> str:
    return SOURCES[index % len(SOURCES)].format(w=size[0], h=size[1], r=FPS, d=f"{seconds:g}")


def _encode(args: list[str], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    ff.run_ffmpeg(
        ["-y", *args, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
        + ["-threads", "2", str(out)],
        timeout_s=600.0,
    )
    return out


def transitions_clip(folder: Path, seg_s: float = 2.0) -> tuple[Path, list[dict[str, Any]]]:
    """Eight segments joined by the seven transitions of :data:`TRANSITIONS`, with the truth."""
    args: list[str] = []
    graph: list[str] = []
    for k in range(len(TRANSITIONS) + 1):
        args += ["-f", "lavfi", "-t", f"{seg_s:g}", "-i", _source(k, seg_s + 1)]
        scale = ""
        if k == 6:
            # Segment 6 continues segment 5's picture one punch-in tighter.
            args[-1] = _source(5, seg_s + 1, (int(W * 1.12) // 2 * 2, int(H * 1.12) // 2 * 2))
            scale = f",crop={W}:{H}"
        graph.append(f"[{k}:v]fps={FPS}{scale},setsar=1,settb=1/{FPS},setpts=N/({FPS}*TB)[s{k}]")
    cur, length = "s0", seg_s
    truth: list[dict[str, Any]] = []
    for k, (name, dur) in enumerate(TRANSITIONS):
        nxt, lab = f"s{k + 1}", f"x{k}"
        if name == "cut":
            graph.append(
                f"[{cur}][{nxt}]concat=n=2:v=1:a=0,settb=1/{FPS},setpts=N/({FPS}*TB)[{lab}]"
            )
            truth.append({"type": EXPECT[name], "start_s": length, "end_s": length})
            length += seg_s
        else:
            off = length - dur
            graph.append(
                f"[{cur}][{nxt}]xfade=transition={name}:duration={dur}:offset={off:.3f}[{lab}]"
            )
            truth.append(
                {"type": EXPECT[name], "start_s": round(off, 3), "end_s": round(length, 3)}
            )
            length = off + seg_s
        cur = lab
    out = folder / "transitions.mp4"
    _encode([*args, "-filter_complex", ";".join(graph), "-map", f"[{cur}]", "-an"], out)
    for t in truth:
        t["start_frame"] = round(t["start_s"] * FPS)
        t["end_frame"] = round(t["end_s"] * FPS)
    (folder / "transitions.truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return out, truth


def cut_ladder_clip(folder: Path, every: int, seconds: float = 4.0) -> tuple[Path, list[int]]:
    """Two sources alternating every ``every`` frames; returns the clip and the true cut frames."""
    total = int(round(seconds * FPS))
    a = f"testsrc2=s={W}x{H}:r={FPS}:d={seconds}"
    b = f"testsrc2=s={W}x{H}:r={FPS}:d={seconds},hue=h=180,negate"
    graph = (
        f"[0:v]fps={FPS},setsar=1[a];[1:v]fps={FPS},setsar=1[b];"
        f"[b][a]overlay=enable='lt(mod(n\\,{2 * every})\\,{every})',trim=end_frame={total}[v]"
    )
    out = folder / f"ladder_{every}.mp4"
    _encode(
        ["-f", "lavfi", "-i", a, "-f", "lavfi", "-i", b, "-filter_complex", graph, "-map", "[v]"],
        out,
    )
    cuts = [k for k in range(every, total, every)]
    return out, cuts


def interval_clip(
    folder: Path, interval_s: float, seconds: float = 12.0, size: tuple[int, int] = (W, H)
) -> Path:
    """A clip cut every ``interval_s`` seconds between alternating sources, with a 110 BPM click bed."""
    count = max(1, int(round(seconds / interval_s)))
    args: list[str] = []
    graph: list[str] = []
    for k in range(count):
        args += ["-f", "lavfi", "-t", f"{interval_s:g}", "-i", _source(k, interval_s + 1, size)]
        graph.append(f"[{k}:v]fps={FPS},setsar=1,settb=1/{FPS},setpts=N/({FPS}*TB)[s{k}]")
    graph.append("".join(f"[s{k}]" for k in range(count)) + f"concat=n={count}:v=1:a=0[v]")
    out = folder / f"interval_{interval_s:g}_{seconds:g}_{size[0]}.mp4"
    _encode([*args, "-filter_complex", ";".join(graph), "-map", "[v]", "-an"], out)
    return out


def shifted(src: Path, out: Path, *, brightness: float = 0.0, gain_db: float = 0.0) -> Path:
    """A copy of ``src`` with a brightness lift (0 to 1 of full scale) and an audio gain."""
    args = ["-i", str(src)]
    vf = f"lutyuv=y=clip(val+{brightness * 219:.3f}\\,16\\,235)" if brightness else "null"
    args += ["-vf", vf]
    if gain_db:
        args += ["-af", f"volume={gain_db}dB", "-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-c:a", "copy"]
    return _encode(args, out)


def tone_bed(folder: Path, seconds: float, bpm: float = 120.0) -> Path:
    """A click bed at ``bpm`` with a quiet pad under it, as WAV."""
    period = 60.0 / bpm
    expr = f"0.6*exp(-60*mod(t\\,{period:.6f}))*sin(2*PI*880*t)+0.05*sin(2*PI*110*t)"
    out = folder / f"bed_{bpm:g}.wav"
    ff.run_ffmpeg(
        ["-y", "-f", "lavfi", "-i", f"aevalsrc={expr}:s=48000:d={seconds:g}", "-ac", "2", str(out)],
        timeout_s=120.0,
    )
    return out


def mux(video: Path, audio: Path, out: Path) -> Path:
    """``video`` with ``audio`` as AAC, cut to the shorter of the two."""
    ff.run_ffmpeg(
        ["-y", "-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]
        + ["-c:a", "aac", "-b:a", "192k", "-shortest", str(out)],
        timeout_s=300.0,
    )
    return out


def frames_of(seconds: float) -> int:
    return int(math.ceil(seconds * FPS))


def logo_png(folder: Path) -> Path:
    """A white label on a dark box, drawn with Pillow, for the picture-shift ladder."""
    from PIL import Image, ImageDraw, ImageFont

    out = folder / "label.png"
    if out.exists():
        return out
    img = Image.new("RGBA", (150, 44), (20, 20, 20, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=30)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((10, 5), "STUDIO", fill=(255, 255, 255, 255), font=font)
    img.save(out)
    return out


def with_label(src: Path, out: Path, *, y_share: float, height: int = H) -> Path:
    """``src`` (``height`` pixels tall) with the label burned in at the left, ``y_share`` of the height down."""
    label = logo_png(src.parent)
    y = int(round(y_share * height))
    return _encode(
        [
            "-i",
            str(src),
            "-i",
            str(label),
            "-filter_complex",
            f"[0:v][1:v]overlay=x=16:y={y}[v]",
            "-map",
            "[v]",
            "-an",
        ],
        out,
    )


LADDER_SIZE = (180, 320)
LADDER_SECONDS = 4.0


def ladder_clip(folder: Path, interval_s: float) -> Path:
    """A 4 s 180x320 clip cut every ``interval_s`` seconds over a 120 BPM click bed, made once per session."""
    out = folder / f"ladder_{interval_s:g}_{LADDER_SIZE[0]}.mp4"
    if out.exists():
        return out
    video = interval_clip(folder, interval_s, seconds=LADDER_SECONDS, size=LADDER_SIZE)
    bed = folder / "bed_120.wav"
    if not bed.exists():
        tone_bed(folder, LADDER_SECONDS)
    return mux(video, bed, out)


def group_distance(match_path: str, base_dir: Path, group: str) -> float:
    """The distance of one group in a match document written by ``match``."""
    p = Path(match_path)
    doc = json.loads((p if p.is_absolute() else base_dir / p).read_text(encoding="utf-8"))
    return float(doc["groups"][group]["distance"])


def bed_clip(folder: Path, interval_s: float = 2.0, seconds: float = 12.0) -> Path:
    """A 270x480 clip cut every ``interval_s`` seconds over a 120 BPM click bed, made once per session."""
    out = folder / f"bed_{interval_s:g}_{seconds:g}.mp4"
    if not out.exists():
        video = interval_clip(folder, interval_s, seconds=seconds)
        mux(video, tone_bed(folder, seconds), out)
    return out

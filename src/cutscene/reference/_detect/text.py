"""On-screen text: the Apple Vision helper, persistent overlays, captions and their timing.

Owned by module R1. Text recognition runs through a small Swift helper built
once into the cache from ``reference/ocr/vision_ocr.swift`` with ``swiftc``,
pinned to ``VNRecognizeTextRequestRevision3`` and English (``en-US``). Off
macOS, or when the compiler is missing or the build fails, the helper is
absent and every text target is unmeasured with the reason.

A caption is a stack of text lines whose words match the speech transcript
within 4 s. Its start and end are refined to the frame by the change of the
pixels inside its box. A caption plate that fades is timed where its text
becomes legible, so a faded cue reads short by about the fade.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from cutscene.config import Config

__all__ = [
    "VISION_REVISION",
    "align_to_speech",
    "caption_events",
    "case_style",
    "classify_lines",
    "find_persistent",
    "find_vision_helper",
    "norm_tokens",
    "os_build",
    "read_quality",
    "refine_boundaries",
    "refine_titles",
    "run_vision",
    "text_style",
]

VISION_REVISION = 3
"""The ``VNRecognizeTextRequest`` revision the helper pins."""

_WORD = re.compile(r"[a-z0-9']+")
_HELPER_VERSION = "vision_ocr-1"

ASR_EXPAND: dict[str, tuple[str, ...]] = {
    "gonna": ("going", "to"),
    "wanna": ("want", "to"),
    "gotta": ("got", "to"),
    "kinda": ("kind", "of"),
    "lemme": ("let", "me"),
    "y'all": ("you", "all"),
    "'cause": ("because",),
    "cause": ("because",),
}


def norm_tokens(text: str) -> list[str]:
    """Lowercase word tokens of a line, with curly apostrophes and ampersands normalized."""
    s = text.lower().replace("’", "'").replace("&", " and ")
    return _WORD.findall(s)


def os_build() -> str:
    """The operating system and its build, for cache keys and methods."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sw_vers", "-buildVersion"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            build = out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            build = ""
        return f"macos-{platform.mac_ver()[0]}-{build}".rstrip("-")
    return f"{sys.platform}-{platform.release()}"


# Set by tests to simulate a machine without text recognition.
DISABLED_REASON: str | None = None


def find_vision_helper(config: Config) -> tuple[Path | None, str]:
    """The built helper and ``""``, or ``None`` and the reason it is missing."""
    if DISABLED_REASON is not None:
        return None, DISABLED_REASON
    if platform.system() != "Darwin":
        return None, "text recognition needs macOS"
    swiftc = shutil.which("swiftc")
    if swiftc is None:
        return None, "text recognition needs the Swift compiler"
    source = resources.files("cutscene.reference").joinpath("ocr/vision_ocr.swift")
    try:
        code = source.read_bytes()
    except OSError:
        return None, "the text-recognition helper source is missing"
    key = hashlib.sha256(code + os_build().encode() + _HELPER_VERSION.encode()).hexdigest()[:16]
    binary = config.cache_path("reference", f"vision{key}")
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary, ""
    # A folder of this call's own: two analyses that start together on a fresh cache each
    # build the helper, and neither may delete the other's sources or move its binary.
    work = Path(tempfile.mkdtemp(prefix=f"{binary.name}-", suffix=".build", dir=binary.parent))
    src_path = work / "vision_ocr.swift"
    src_path.write_bytes(code)
    tmp_bin = work / "vision_ocr"
    try:
        proc = subprocess.run(
            [swiftc, "-O", str(src_path), "-o", str(tmp_bin)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(work, ignore_errors=True)
        return None, f"the text-recognition helper did not build ({type(exc).__name__})"
    if proc.returncode != 0 or not tmp_bin.is_file():
        shutil.rmtree(work, ignore_errors=True)
        return None, f"the text-recognition helper did not build: {build_error(proc.stderr)}"
    os.replace(tmp_bin, binary)
    shutil.rmtree(work, ignore_errors=True)
    return binary, ""


def run_vision(
    helper: Path, files: Sequence[Path], work: Path, *, jobs: int = 4
) -> list[dict[str, Any]]:
    """One result per image, in the order of ``files``. Raises ``RuntimeError`` when the helper fails.

    Rows are matched to images by their ``file`` key, never by position, so a
    row the helper did not print shifts nothing. An image without a row gets
    ``{"file": ..., "missing": True}``.
    """
    if not files:
        return []
    listing = work / "frames.txt"
    listing.write_text("\n".join(str(p) for p in files) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [str(helper), "--list", str(listing), "--jobs", str(jobs), "--faces"],
        capture_output=True,
        timeout=max(600, 6 * len(files)),
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(
            without_paths(tail[-1])[:200] if tail else f"exit code {proc.returncode}"
        )
    by_file: dict[str, dict[str, Any]] = {}
    for line in proc.stdout.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict) and isinstance(row.get("file"), str):
            by_file.setdefault(row["file"], row)
    return [by_file.get(str(p)) or {"file": str(p), "missing": True} for p in files]


_ABS_PATH = re.compile(r"(?<![\w.])~?/(?:[^/\s:'\"]+/)+([^/\s:'\"]+)")


def without_paths(text: str) -> str:
    """``text`` with every absolute path cut to its last part, for a message an agent reads."""
    return _ABS_PATH.sub(r"\1", text).strip()


def build_error(stderr: str) -> str:
    """The first compiler error of a failed helper build, without paths, at most 120 characters.

    swiftc prints ``/abs/path/vision_ocr.swift:12:5: error: message``; the
    path costs tokens and shows a home folder, so only ``error: message`` and
    the line number stay.
    """
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    errors = [ln for ln in lines if "error:" in ln]
    line = (errors or lines or ["no output"])[0]
    if "error:" in line:
        head, _, rest = line.partition("error:")
        place = re.search(r":(\d+):\d+:\s*$", head)
        line = (f"line {place.group(1)}: " if place else "") + "error:" + rest
    return without_paths(line)[:120]


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)


def find_persistent(
    samples: list[dict[str, Any]], w: int, h: int, min_share: float = 0.5
) -> list[dict[str, Any]]:
    """Text lines that sit in the same place in most samples: logos, handles, watermarks. No text is kept."""
    clusters: list[dict[str, Any]] = []
    for k, smp in enumerate(samples):
        for ln in smp["text"]:
            cx, cy = _center(ln["box"])
            for c in clusters:
                if abs(c["cx"] - cx) < 0.025 * w and abs(c["cy"] - cy) < 0.015 * h:
                    c["hits"].add(k)
                    c["boxes"].append(ln["box"])
                    c["strings"].append(ln["s"])
                    break
            else:
                clusters.append(
                    {"cx": cx, "cy": cy, "hits": {k}, "boxes": [ln["box"]], "strings": [ln["s"]]}
                )
    out: list[dict[str, Any]] = []
    n = max(len(samples), 1)
    for c in clusters:
        share = len(c["hits"]) / n
        if share < min_share:
            continue
        _vals, counts = np.unique(c["strings"], return_counts=True)
        mode_share = float(np.max(counts)) / float(np.sum(counts))
        widths = np.array([b[2] for b in c["boxes"]], dtype=float)
        width_cv = float(widths.std() / max(float(widths.mean()), 1e-6))
        if not ((mode_share >= 0.5 and width_cv <= 0.08) or width_cv <= 0.03):
            continue
        b = np.median(np.array(c["boxes"], dtype=float), axis=0)
        out.append(
            {
                "box": [round(float(v), 1) for v in b],
                "share_of_samples": round(share, 3),
                "width_cv": round(width_cv, 3),
                "samples": sorted(c["hits"]),
            }
        )
    out.sort(key=lambda p: -p["share_of_samples"])
    return out


def _in_any(box: Sequence[float], boxes: Sequence[Sequence[float]], tol: float = 12) -> bool:
    cx, cy = _center(box)
    return any(
        b[0] - tol <= cx <= b[0] + b[2] + tol and b[1] - tol <= cy <= b[1] + b[3] + tol
        for b in boxes
    )


def _ocr_variants(tk: str) -> set[str]:
    out = {tk}
    if "l" in tk:
        out.add(tk.replace("l", "i"))
    if tk.endswith("s") and len(tk) > 3:
        out.add(tk[:-1])
    return out


def speech_match(
    tokens: Sequence[str], words: Sequence[dict[str, Any]], t: float, window: float = 4.0
) -> float:
    """Share of the line's tokens that appear among spoken words within ``window`` seconds of ``t``."""
    if not tokens:
        return 0.0
    near: set[str] = set()
    for w in words:
        if abs(w["start"] - t) <= window or abs(w["end"] - t) <= window:
            near.add(w["norm"])
            near.update(ASR_EXPAND.get(w["norm"], ()))
            if w["norm"].endswith("s") and len(w["norm"]) > 3:
                near.add(w["norm"][:-1])
    if not near:
        return 0.0
    return sum(1 for tk in tokens if _ocr_variants(tk) & near) / len(tokens)


def classify_lines(
    samples: list[dict[str, Any]],
    words: Sequence[dict[str, Any]],
    persistent: Sequence[dict[str, Any]],
    w: int,
    h: int,
    end_card_start: float | None = None,
) -> list[dict[str, Any]]:
    """Label each line ``persistent``, ``caption``, ``title`` (overlay text not spoken) or ``scene``."""
    pboxes = [p["box"] for p in persistent]
    for smp in samples:
        for ln in smp["text"]:
            tok = norm_tokens(ln["s"])
            ln["tokens"] = tok
            match = speech_match(tok, words, smp["t"])
            if _in_any(ln["box"], pboxes) and not (match >= 0.6 and len(tok) >= 2):
                ln["kind"] = "persistent"
                continue
            ln["speech_match"] = round(match, 2)
            in_card = end_card_start is not None and smp["t"] >= end_card_start
            if match >= 0.6 and tok and not in_card:
                ln["kind"] = "caption"
            elif ln.get("c", 0.0) >= 0.75 and len(ln["s"]) >= 3:
                ln["kind"] = "title"
            else:
                ln["kind"] = "scene"
    for smp in samples:
        if end_card_start is not None and smp["t"] >= end_card_start:
            continue
        for _ in range(3):
            caps = [ln for ln in smp["text"] if ln.get("kind") == "caption"]
            changed = False
            for ln in smp["text"]:
                if ln.get("kind") not in ("title", "scene"):
                    continue
                cx, cy = _center(ln["box"])
                for c in caps:
                    ccx, ccy = _center(c["box"])
                    hh = max(ln["box"][3], c["box"][3])
                    if (
                        abs(cx - ccx) < 0.04 * w
                        and 0.5 * hh < abs(cy - ccy) < 1.8 * hh
                        and 0.6 < ln["box"][3] / max(c["box"][3], 1e-6) < 1.6
                    ):
                        ln["kind"] = "caption"
                        changed = True
                        break
            if not changed:
                break
    return samples


def refine_titles(samples: list[dict[str, Any]], w: int, h: int) -> list[dict[str, Any]]:
    """Titles hold still and read the same for at least 3 samples; others become scene text."""
    by_k: dict[int, list[dict[str, Any]]] = {}
    for k, s in enumerate(samples):
        for ln in s["text"]:
            if ln.get("kind") == "title":
                by_k.setdefault(k, []).append(ln)
    for k, lns in by_k.items():
        for ln in lns:
            moves: list[float] = []
            same: list[float] = []
            for kk in (k - 1, k + 1):
                for o in by_k.get(kk, []):
                    r = difflib.SequenceMatcher(None, ln["s"].lower(), o["s"].lower()).ratio()
                    if r >= 0.6:
                        c1, c2 = _center(ln["box"]), _center(o["box"])
                        moves.append(max(abs(c1[0] - c2[0]) / w, abs(c1[1] - c2[1]) / h))
                        same.append(r)
            if not moves or max(moves) > 0.006 or min(same) < 0.95:
                ln["kind"] = "scene"
    for k, lns in by_k.items():
        for ln in lns:
            if ln.get("kind") != "title":
                continue
            run = 1
            for step in (-1, 1):
                kk = k + step
                while any(
                    o.get("kind") == "title"
                    and difflib.SequenceMatcher(None, ln["s"].lower(), o["s"].lower()).ratio()
                    >= 0.8
                    for o in by_k.get(kk, [])
                ):
                    run += 1
                    kk += step
            if run < 3:
                ln["kind"] = "scene"
    return samples


def _contained(a: list[str], b: list[str]) -> float:
    if not a:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(blk.size for blk in sm.get_matching_blocks()) / len(a)


def caption_events(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consecutive samples showing the same caption text, merged into events."""
    events: list[dict[str, Any]] = []
    for smp in samples:
        lines = sorted(
            [ln for ln in smp["text"] if ln.get("kind") == "caption"], key=lambda ln: ln["box"][1]
        )
        text = " ".join(ln["s"] for ln in lines).strip()
        key = " ".join(norm_tokens(text))
        if (
            events
            and key
            and difflib.SequenceMatcher(None, events[-1]["key"], key).ratio() >= 0.88
            and events[-1]["last_frame"] == smp["prev_frame"]
        ):
            e = events[-1]
            e["last_frame"] = smp["frame"]
            e["samples"].append(smp)
            continue
        if key:
            events.append(
                {
                    "key": key,
                    "text": text,
                    "first_frame": smp["frame"],
                    "last_frame": smp["frame"],
                    "prev_sample_frame": smp["prev_frame"],
                    "samples": [smp],
                }
            )
    out: list[dict[str, Any]] = []
    for e in events:
        if out:
            p = out[-1]
            adjacent = e["prev_sample_frame"] == p["last_frame"]
            a, b = p["key"].split(), e["key"].split()
            short, long_ = (a, b) if len(a) <= len(b) else (b, a)
            if adjacent and _contained(short, long_) >= 0.9:
                p["last_frame"] = e["last_frame"]
                p["samples"].extend(e["samples"])
                if len(b) > len(a):
                    p["key"], p["text"] = e["key"], e["text"]
                p["merged"] = p.get("merged", 1) + 1
                continue
        out.append(e)
    return out


def refine_boundaries(
    events: list[dict[str, Any]],
    sample_frames: Sequence[int],
    store: np.ndarray,
    scale_xy: tuple[float, float],
    times: np.ndarray,
) -> list[dict[str, Any]]:
    """Move each event's start and end to the frame where the pixels inside its box change."""
    sx, sy = scale_xy
    n = len(store)
    pos = {f: k for k, f in enumerate(sample_frames)}

    def region(box: Sequence[float]) -> tuple[slice, slice]:
        x0, y0 = max(0, int(box[0] * sx) - 1), max(0, int(box[1] * sy) - 1)
        x1 = min(store.shape[2], int((box[0] + box[2]) * sx) + 2)
        y1 = min(store.shape[1], int((box[1] + box[3]) * sy) + 2)
        return (slice(y0, max(y1, y0 + 1)), slice(x0, max(x1, x0 + 1)))

    def dist(f: int, g: int, reg: tuple[slice, slice]) -> float:
        a = store[min(f, n - 1)][reg].astype(np.float32)
        b = store[min(g, n - 1)][reg].astype(np.float32)
        return float(np.abs(a - b).mean())

    for e in events:
        boxes = [ln["box"] for s in e["samples"] for ln in s["text"] if ln.get("kind") == "caption"]
        b = np.array(boxes, dtype=float)
        union = [
            float(b[:, 0].min()),
            float(b[:, 1].min()),
            float((b[:, 0] + b[:, 2]).max() - b[:, 0].min()),
            float((b[:, 1] + b[:, 3]).max() - b[:, 1].min()),
        ]
        e["union_box"] = [round(v, 1) for v in union]
        reg = region(union)
        k0 = pos[e["first_frame"]]
        if k0 == 0:
            e["start_frame"] = 0
        else:
            p, f1 = sample_frames[k0 - 1], e["first_frame"]
            full = dist(p, f1, reg)
            e["start_frame"] = f1
            if full > 0.5:
                for f in range(p + 1, f1 + 1):
                    if dist(f, f1, reg) < 0.35 * full:
                        e["start_frame"] = f
                        break
        k1 = pos[e["last_frame"]]
        if k1 + 1 >= len(sample_frames):
            e["end_frame"] = n
        else:
            f0, q = e["last_frame"], sample_frames[k1 + 1]
            full = dist(f0, q, reg)
            e["end_frame"] = q
            if full > 0.5:
                for f in range(f0 + 1, q + 1):
                    if dist(f, f0, reg) > 0.35 * full:
                        e["end_frame"] = f
                        break
        e["start"] = round(float(times[min(e["start_frame"], n - 1)]), 4)
        end_t = (
            float(times[e["end_frame"]]) if e["end_frame"] < n else float(times[-1]) + _step(times)
        )
        e["end"] = round(end_t, 4)
    return events


def _step(times: np.ndarray) -> float:
    if len(times) < 2:
        return 1.0 / 30.0
    return float(np.median(np.diff(times)))


def align_to_speech(
    events: list[dict[str, Any]], words: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    """Token alignment between caption events and spoken words; coverage is the share of words captioned."""
    cap_tok: list[str] = []
    cap_ev: list[int] = []
    for k, e in enumerate(events):
        for t in norm_tokens(e["text"]):
            cap_tok.append(t)
            cap_ev.append(k)
    asr_tok = [w["norm"] for w in words]
    sm = difflib.SequenceMatcher(None, cap_tok, asr_tok, autojunk=False)
    matched: set[int] = set()
    per: dict[int, list[int]] = {k: [] for k in range(len(events))}
    for blk in sm.get_matching_blocks():
        for j in range(blk.size):
            per[cap_ev[blk.a + j]].append(blk.b + j)
            matched.add(blk.b + j)
    for k, e in enumerate(events):
        idx = per[k]
        e["n_tokens"] = sum(1 for c in cap_ev if c == k)
        e["unmatched_tokens"] = e["n_tokens"] - len(idx)
        if idx:
            w0, w1 = words[min(idx)], words[max(idx)]
            e["lead_s"] = round(w0["start"] - e["start"], 3)
            e["hold_s"] = round(e["end"] - w1["end"], 3)
    return events, round(len(matched) / max(len(words), 1), 3)


def read_quality(events: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """Share of events under 0.5 s, and share of caption tokens not found in the transcript."""
    if not events:
        return 0.0, 0.0
    short = sum(1 for e in events if e["end"] - e["start"] < 0.5) / len(events)
    tokens = sum(int(e.get("n_tokens", 0)) for e in events)
    missing = sum(int(e.get("unmatched_tokens", 0)) for e in events)
    return short, (missing / tokens if tokens else 0.0)


def _lab(rgb: np.ndarray) -> np.ndarray:
    from cutscene.reference._detect.media import cv

    cv2 = cv()
    f = rgb.astype(np.float32) / 255.0
    lab: np.ndarray = cv2.cvtColor(f.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(rgb.shape)
    return lab


def _hex(rgb: Sequence[float]) -> str:
    r, g, b = (int(round(float(v))) for v in rgb[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def text_style(imgs: Sequence[np.ndarray], lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Text color, emphasis (a second, chromatic color on some words), shadow and plate of one caption event."""
    img = imgs[len(imgs) // 2]
    hh, ww = img.shape[:2]
    res: dict[str, Any] = {}
    text_px: list[np.ndarray] = []
    accent_px: list[np.ndarray] = []
    accent_words = 0
    shadows: list[float] = []
    plates: list[float] = []
    for ln in lines:
        x, y, w, h = (int(round(v)) for v in ln["box"])
        x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(ww, x + w + 10), min(hh, y + h + 10)
        crops = [im[y0:y1, x0:x1] for im in imgs]
        if crops[0].size == 0:
            continue
        labs = np.stack([_lab(c) for c in crops])
        lmed = np.median(labs[..., 0], axis=0)
        chroma = np.hypot(np.median(labs[..., 1], axis=0), np.median(labs[..., 2], axis=0))
        crop = np.median(np.stack(crops), axis=0)
        if len(crops) >= 3:
            static = labs[..., 0].std(axis=0) < 5.0
            if float((~static).mean()) < 0.15:
                static = np.ones_like(static)
        else:
            static = np.ones(lmed.shape, bool)
        white = static & (lmed > 85) & (chroma < 18)
        colour = static & (chroma > 40) & (lmed > 60)
        txt = white | colour
        if txt.sum() < 20:
            continue
        text_px.append(crop[white])
        if colour.sum() > 0.04 * txt.sum():
            accent_px.append(crop[colour])
        for wd in ln.get("words", []):
            wx, wy, wdw, wdh = (int(round(v)) for v in wd["box"])
            sx0, sy0 = max(0, wx - x0), max(0, wy - y0)
            sx1, sy1 = min(crop.shape[1], wx + wdw - x0), min(crop.shape[0], wy + wdh - y0)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            t = txt[sy0:sy1, sx0:sx1]
            ch = colour[sy0:sy1, sx0:sx1]
            if t.sum() > 10 and ch.sum() / t.sum() > 0.5:
                accent_words += 1
        ring = lmed[~txt]
        if ring.size:
            dark = static & (lmed < float(np.median(ring)) - 8) & ~txt
            tm = txt.astype(np.uint8)
            best = 0.0
            for dy in range(0, 9):
                for dx in range(0, 9):
                    if dx == 0 and dy == 0:
                        continue
                    sh = np.zeros_like(tm)
                    sh[dy:, dx:] = tm[: tm.shape[0] - dy, : tm.shape[1] - dx]
                    cand = (sh > 0) & ~txt
                    if cand.sum() < 10:
                        continue
                    best = max(best, float((dark & cand).sum() / cand.sum()))
            shadows.append(best)
            plates.append(float(np.std(ring)))
    if text_px:
        allp = np.concatenate(text_px)
        if len(allp):
            res["text_color"] = _hex(np.median(allp, axis=0))
    if accent_px:
        res["accent_color"] = _hex(np.median(np.concatenate(accent_px), axis=0))
    res["accent_words"] = accent_words
    if shadows:
        res["shadow"] = float(np.median(shadows)) >= 0.35
    if plates:
        res["plate"] = float(np.median(plates)) < 6
    return res


def case_style(text: str) -> str:
    """upper, lower, title or sentence, from the letters of a caption."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "none"
    up = sum(c.isupper() for c in letters) / len(letters)
    if up > 0.9:
        return "upper"
    if up < 0.02:
        return "lower"
    words = re.findall(r"[A-Za-z][A-Za-z']*", text)
    caps = sum(w[0].isupper() for w in words) / max(len(words), 1)
    return "title" if caps > 0.7 and len(words) > 2 else "sentence"

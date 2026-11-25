"""The check context, the check registry and the measurement helpers every check shares.

A check is a function ``(ctx, entry) -> list[CheckResult]`` registered with
:func:`register`. ``ctx`` is a :class:`CheckContext`: what was delivered, the
spec, and what cutscene knows about how it was made (the receipt, the edit
list, the pack, the source facts and the transcripts). ``entry`` is the check
set's entry, whose ``params`` override the spec's thresholds of the same name
(:func:`threshold`).

Calls into other modules (probe, loudness, transcribe, render, looks, text,
packs) go through the seam functions at the bottom of this file. Each imports
its module when it is first called, so this package imports on its own, and a
module that is missing from the build turns into a skipped check that names
it (:class:`SeamMissing`), never an ``ImportError`` at start.

Error codes this package adds: ``check_set_loosened`` (a revision task's set
drops or loosens a check of its base set) and ``check_set_unknown`` (a label
that names no set file).
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from cutscene import safefs
from cutscene.config import Config
from cutscene.errors import InvalidInput, NotFound, PathRefused, Unavailable, reinstall_hint
from cutscene.schemas.checks import CHECK_NAMES, CheckResult
from cutscene.schemas.task import CheckSetEntry, Spec

if TYPE_CHECKING:
    from cutscene.core.edl import Edl, Layout
    from cutscene.schemas.audio import BeatGrid, ClippingReport, LoudnessReport
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle, PackCaptions
    from cutscene.schemas.render import ProvenanceRow, Receipt
    from cutscene.schemas.task import Task
    from cutscene.schemas.transcript import TimelineWord, Transcript

__all__ = [
    "ENERGY_GATE",
    "ENERGY_GATE_ERROR_S",
    "NO_RECEIPT",
    "CheckContext",
    "CheckFn",
    "CheckInfo",
    "SeamMissing",
    "Skip",
    "check_layer",
    "fail",
    "layer_of",
    "outcome",
    "register",
    "registered",
    "threshold",
]

Layer = Literal["delivery", "content", "brief", "style"]
Need = Literal["receipt", "edl", "transcript", "stems", "beats", "pack"]

NO_RECEIPT = "no receipt: these files were not rendered by cutscene"
"""The detail of every check skipped because the files came without a receipt."""

ENERGY_GATE = "energy gate on 20 ms frames"
"""The instrument the timing checks name when they measure on the voice stem."""

ENERGY_GATE_ERROR_S = 0.02
"""The energy gate's error on word starts, in seconds, when the loudness module states none.

``cutscene.core.loudness.speech_regions`` is held to finding every word start
of the generated speech within 20 ms. When that module exports
``SPEECH_REGIONS_ERROR_S`` the checks use its value instead.
"""


@dataclass(frozen=True)
class CheckContext:
    """Everything a check reads. Built once per ``run_checks`` call."""

    config: Config
    out_dir: Path | None
    """The folder that holds receipt.json, when cutscene rendered."""
    files: dict[str, Path]
    """Rendition id -> delivered file ("file1", "file2" ... when given as files)."""
    spec: Spec
    receipt: Receipt | None
    edl: Edl | None
    """out_dir/edl.json, else None."""
    pack: PackBundle | None
    media: Mapping[str, MediaInfo]
    """media_for_edl(edl), empty without an edl."""
    transcripts: Mapping[str, Transcript]
    """Source id -> transcript, for voice sources that have one."""
    task: Task | None


CheckFn = Callable[[CheckContext, CheckSetEntry], list[CheckResult]]


@dataclass(frozen=True)
class CheckInfo:
    """One check: its name, layer, version, what it needs and the function that runs it."""

    name: str
    layer: Literal["delivery", "content", "brief", "style"]
    version: int
    needs: frozenset[str]
    """Any of "receipt", "edl", "transcript", "stems", "beats", "pack"."""
    per_rendition: bool
    fn: CheckFn


_REGISTRY: dict[str, CheckInfo] = {}


def register(
    name: str,
    *,
    needs: Sequence[Need] = (),
    per_rendition: bool = False,
    version: int = 1,
    layer: Layer | None = None,
) -> Callable[[CheckFn], CheckFn]:
    """Register a check function under ``name``. The layer comes from ``CHECK_NAMES`` unless given."""

    def wrap(fn: CheckFn) -> CheckFn:
        resolved = layer or layer_of(name)
        _REGISTRY[name] = CheckInfo(
            name=name,
            layer=resolved,
            version=version,
            needs=frozenset(needs),
            per_rendition=per_rendition,
            fn=fn,
        )
        return fn

    return wrap


def registered() -> dict[str, CheckInfo]:
    """Every registered check, by name."""
    return dict(_REGISTRY)


def layer_of(name: str) -> Layer:
    """The layer of a check name: from ``CHECK_NAMES``, ``style`` for ``style_<target>``."""
    if name.startswith("style_"):
        return "style"
    found = CHECK_NAMES.get(name)
    if found in ("delivery", "content", "brief"):
        return cast(Layer, found)
    return "content"


def check_layer(name: str) -> Layer:
    """The layer a result for ``name`` carries: the registered check's, else :func:`layer_of`."""
    info = _REGISTRY.get(name)
    return info.layer if info is not None else layer_of(name)


class Skip(Exception):
    """Raised inside a check to report it as skipped. ``hard=None`` keeps the entry's hardness."""

    def __init__(self, reason: str, *, hard: bool | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.hard = hard


class SeamMissing(Unavailable):
    """A module this check calls is not part of this build. The check is skipped and names it."""

    def __init__(self, module: str, detail: str = "") -> None:
        tail = f" ({detail})" if detail else ""
        super().__init__(
            f"{module} is not available in this build{tail}",
            fix=f"install the complete cutscene package ({reinstall_hint()})",
        )
        self.module = module


# ---------------------------------------------------------------- results


def threshold(ctx: CheckContext, entry: CheckSetEntry, field: str) -> Any:
    """A threshold: the entry's ``params[field]`` when present, else the spec's field."""
    if field in entry.params:
        return entry.params[field]
    return getattr(ctx.spec, field, None)


def outcome(
    entry: CheckSetEntry,
    ok: bool,
    *,
    measured: Any = None,
    wanted: Any = None,
    detail: str = "",
    rendition: str | None = None,
    instrument: str | None = None,
    instrument_error_s: float | None = None,
    hard: bool | None = None,
) -> CheckResult:
    """One passed or failed result for ``entry``."""
    return CheckResult(
        name=entry.name,
        version=entry.version,
        layer=check_layer(entry.name),
        ok=ok,
        hard=entry.hard if hard is None else hard,
        rendition=rendition,
        measured=_clean(measured),
        wanted=_clean(wanted),
        detail=detail,
        instrument=instrument,
        instrument_error_s=instrument_error_s,
    )


def fail(entry: CheckSetEntry, detail: str, **kw: Any) -> CheckResult:
    """A failed result with a detail sentence."""
    return outcome(entry, False, detail=detail, **kw)


def skipped_result(
    entry: CheckSetEntry, reason: str, *, rendition: str | None = None, hard: bool | None = None
) -> CheckResult:
    """A result for a check that did not run."""
    return CheckResult(
        name=entry.name,
        version=entry.version,
        layer=check_layer(entry.name),
        ok=None,
        hard=entry.hard if hard is None else hard,
        rendition=rendition,
        detail=reason,
        skipped=reason,
    )


def _clean(value: Any) -> Any:
    """Round floats to 3 decimals and turn NaN or infinity into None, inside small objects too."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 3)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def fmt(value: float | None, digits: int = 2) -> str:
    """A number for a detail sentence: fixed decimals, or "none"."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "none"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------- text


_WORD = re.compile(r"[0-9A-Za-zÀ-ɏ']+")


def words_of(text: str) -> list[str]:
    """Lowercase words of a text, without punctuation. Apostrophes stay inside a word."""
    return [w.strip("'") for w in _WORD.findall(text.lower().replace("’", "'")) if w.strip("'")]


def norm_word(text: str) -> str:
    """One word lowercased, without punctuation."""
    found = words_of(text)
    return "".join(found)


def contains_sequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """True when ``needle`` occurs as consecutive items of ``haystack``."""
    n = len(needle)
    if n == 0:
        return True
    return any(list(haystack[i : i + n]) == list(needle) for i in range(len(haystack) - n + 1))


# ---------------------------------------------------------------- spans


def merge_spans(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted, merged ``(start, end)`` spans."""
    out: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def subtract_spans(
    span: tuple[float, float], allowed: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """The parts of ``span`` that no span in ``allowed`` covers."""
    pieces = [span]
    for a0, a1 in merge_spans(allowed):
        nxt: list[tuple[float, float]] = []
        for s0, s1 in pieces:
            if a1 <= s0 or a0 >= s1:
                nxt.append((s0, s1))
                continue
            if a0 > s0:
                nxt.append((s0, a0))
            if a1 < s1:
                nxt.append((a1, s1))
        pieces = nxt
    return [(s0, s1) for s0, s1 in pieces if s1 - s0 > 1e-6]


# ---------------------------------------------------------------- seams


def _module(name: str) -> Any:
    """Import a cutscene module by name. Raises :class:`SeamMissing` when it is not in this build."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing and (name == missing or name.startswith(missing + ".")):
            raise SeamMissing(name) from None
        raise


def _attr(module: str, attr: str) -> Any:
    mod = _module(module)
    fn = getattr(mod, attr, None)
    if fn is None:
        raise SeamMissing(module, f"it has no {attr}")
    return fn


def _file_key(path: Path) -> tuple[str, int, int]:
    st = os.stat(path)
    return (os.path.realpath(path), st.st_size, st.st_mtime_ns)


def probe_file(path: Path) -> MediaInfo:
    """M1's ``probe_file``, memoized by real path, size and modification time."""
    return _probe_memo(_file_key(path))


@functools.lru_cache(maxsize=64)
def _probe_memo(key: tuple[str, int, int]) -> MediaInfo:
    return cast("MediaInfo", _attr("cutscene.core.probe", "probe_file")(Path(key[0])))


def file_fingerprint(path: Path, config: Config) -> tuple[str, str]:
    """M1's ``file_fingerprint``: ``(sha256, hash_kind)``."""
    result = _attr("cutscene.core.probe", "file_fingerprint")(path, config)
    return (str(result[0]), str(result[1]))


def frame_at(path: Path, time_s: float, *, width: int | None = None) -> Any:
    """M1's ``frame_at``: one decoded frame as a Pillow image."""
    return _attr("cutscene.core.probe", "frame_at")(path, time_s, width=width)


def media_for_edl(edl: Edl, config: Config, pack: PackBundle | None) -> dict[str, MediaInfo]:
    """M1's ``media_for_edl``."""
    return cast(
        "dict[str, MediaInfo]", _attr("cutscene.core.probe", "media_for_edl")(edl, config, pack)
    )


def measure_loudness(path: Path) -> LoudnessReport:
    """M3's ``measure_loudness``, memoized by file."""
    return _loudness_memo(_file_key(path))


@functools.lru_cache(maxsize=32)
def _loudness_memo(key: tuple[str, int, int]) -> LoudnessReport:
    return cast("LoudnessReport", _attr("cutscene.core.loudness", "measure_loudness")(Path(key[0])))


def detect_clipping(path: Path) -> ClippingReport:
    """M3's ``detect_clipping``, memoized by file."""
    return _clipping_memo(_file_key(path))


@functools.lru_cache(maxsize=32)
def _clipping_memo(key: tuple[str, int, int]) -> ClippingReport:
    return cast("ClippingReport", _attr("cutscene.core.loudness", "detect_clipping")(Path(key[0])))


def decode_mono(path: Path, *, sample_rate: int = 48000) -> np.ndarray:
    """M3's ``decode_mono``, memoized by file and rate."""
    return _mono_memo(_file_key(path), sample_rate)


@functools.lru_cache(maxsize=8)
def _mono_memo(key: tuple[str, int, int], sample_rate: int) -> np.ndarray:
    samples = _attr("cutscene.core.loudness", "decode_mono")(Path(key[0]), sample_rate=sample_rate)
    return np.asarray(samples, dtype=np.float32)


def speech_regions(
    samples: np.ndarray, sample_rate: int, *, floor_db: float | None = None
) -> list[tuple[float, float]]:
    """M3's ``speech_regions``: the one energy gate. ``floor_db`` None lets M3 set the floor."""
    fn = _attr("cutscene.core.loudness", "speech_regions")
    found = (
        fn(samples, sample_rate)
        if floor_db is None
        else fn(samples, sample_rate, floor_db=floor_db)
    )
    return [(float(a), float(b)) for a, b in found]


def short_term_rms(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """M3's ``short_term_rms``: dBFS per 0.1 s hop over 0.4 s windows."""
    return np.asarray(
        _attr("cutscene.core.loudness", "short_term_rms")(samples, sample_rate), dtype=np.float64
    )


def high_band_energy(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """M3's ``high_band_energy``: dB per 5 ms frame above 6 kHz."""
    return np.asarray(
        _attr("cutscene.core.loudness", "high_band_energy")(samples, sample_rate), dtype=np.float64
    )


def gate_error_s() -> float:
    """The energy gate's stated error on word starts (see :data:`ENERGY_GATE_ERROR_S`)."""
    try:
        mod = _module("cutscene.core.loudness")
    except SeamMissing:
        return ENERGY_GATE_ERROR_S
    value = getattr(mod, "SPEECH_REGIONS_ERROR_S", None)
    return float(value) if isinstance(value, (int, float)) else ENERGY_GATE_ERROR_S


def beat_grid(track: Path, config: Config) -> BeatGrid:
    """M3's ``beat_grid`` (cached by M3)."""
    return cast("BeatGrid", _attr("cutscene.core.beats", "beat_grid")(track, config=config))


def load_receipt(path: Path, config: Config) -> Receipt:
    """Parse ``receipt.json`` read through the configured read roots, never through a link out of them.

    The shared model parses it, as M5's ``load_receipt`` does, so the read goes
    through :meth:`Config.read_bytes`. Raises :class:`InvalidInput` when the
    file is not a ``receipt/1`` document.
    """
    from pydantic import ValidationError

    from cutscene.schemas.render import Receipt

    data = config.read_bytes(path)
    try:
        return Receipt.from_json(data)
    except ValidationError as exc:
        raise InvalidInput(
            f"{path.name} is not a receipt/1 document: {exc.error_count()} problem(s)",
            fix="render the edit again to write a fresh receipt",
        ) from None


def read_provenance(path: Path, *, rendition: str | None = None) -> list[ProvenanceRow]:
    """M5's ``read_provenance`` for one rendition, as a list."""
    return list(_attr("cutscene.core.provenance", "read_provenance")(path, rendition=rendition))


def reference_frame(
    receipt: Receipt, rendition: str, out_frame: int, *, config: Config, source_frame: int | None
) -> np.ndarray:
    """M5's ``reference_frame`` with the edit's grade applied, as an RGB ``uint8`` array.

    The delivered frame carries the grade, so the references carry it too and
    the grade cancels out of the comparison. Comparing a graded frame with
    ungraded references put every listed frame near 25 dB on a real lineup
    with a warm look, where adjacent source frames differ by about 1 dB.
    ``source_frame`` None keeps the provenance row's own frames (cards, stills).
    """
    arr = _attr("cutscene.core.render", "reference_frame")(
        receipt, rendition, out_frame, config=config, source_frame=source_frame, look=True
    )
    return np.asarray(arr, dtype=np.uint8)


def cached_transcript(path: Path, config: Config) -> Transcript | None:
    """M2's ``cached_transcript``."""
    return cast(
        "Transcript | None", _attr("cutscene.core.transcribe", "cached_transcript")(path, config)
    )


def transcribe_file(path: Path, config: Config) -> Transcript:
    """M2's ``transcribe_file`` with the configured engine."""
    return cast(
        "Transcript", _attr("cutscene.core.transcribe", "transcribe_file")(path, config=config)
    )


def timeline_words(
    edl: Edl, transcripts: Mapping[str, Transcript], lay: Layout
) -> list[TimelineWord]:
    """M2's ``timeline_words``."""
    return list(_attr("cutscene.core.transcribe", "timeline_words")(edl, transcripts, lay))


def wrap_lines(text: str, max_chars: int, max_lines: int) -> list[str]:
    """M6's ``wrap_lines``."""
    return [str(x) for x in _attr("cutscene.core.text", "wrap_lines")(text, max_chars, max_lines)]


def resolve_style(ref: str | None, pack: PackBundle | None) -> PackCaptions:
    """M6's ``resolve_style``."""
    return cast("PackCaptions", _attr("cutscene.core.text", "resolve_style")(ref, pack))


def look_filters(look: Any, config: Config, pack: PackBundle | None) -> list[str]:
    """M6's ``look_filters``: the ffmpeg filter strings a look renders with."""
    found = _attr("cutscene.core.looks", "look_filters")(look, config=config, pack=pack)
    return [str(x) for x in found]


def lab_patch(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float]:
    """M6's ``lab_patch``."""
    lab = _attr("cutscene.core.looks", "lab_patch")(image, box)
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def delta_e2000(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """M6's ``delta_e2000`` (CIEDE2000)."""
    return float(_attr("cutscene.core.looks", "delta_e2000")(a, b))


def pack_for(edl: Edl, config: Config) -> PackBundle | None:
    """M10's ``pack_for``."""
    return cast("PackBundle | None", _attr("cutscene.packs.load", "pack_for")(edl, config))


def load_pack(name: str, config: Config) -> PackBundle:
    """M10's ``load_pack``."""
    return cast("PackBundle", _attr("cutscene.packs.load", "load_pack")(name, config))


def measure_edl_style(
    edl: Edl, *, beats: Sequence[float] | None, words: Sequence[TimelineWord] | None
) -> dict[str, float]:
    """M10's ``measure_edl_style``."""
    found = _attr("cutscene.packs.derive", "measure_edl_style")(edl, beats=beats, words=words)
    return {str(k): float(v) for k, v in dict(found).items()}


# ---------------------------------------------------------------- video measurements (foundation ffmpeg)


def count_frames(path: Path) -> int:
    """Frames in the first video stream, counted by a full decode. Memoized by file."""
    return _frames_memo(_file_key(path))


@functools.lru_cache(maxsize=32)
def _frames_memo(key: tuple[str, int, int]) -> int:
    from cutscene.core import ffmpeg as ff

    return ff.count_frames(key[0])


@dataclass(frozen=True)
class VideoEvents:
    """Black and frozen stretches ffmpeg found in one decode, in seconds of the file."""

    black: tuple[tuple[float, float], ...]
    frozen: tuple[tuple[float, float], ...]
    duration_s: float


BLACK_FILTER = "blackdetect=d=0.04:pic_th=0.98:pix_th=0.10"
"""A frame is black when 98% of its pixels sit under 10% luma; stretches from 0.04 s are listed."""

FREEZE_FILTER = "freezedetect=n=-60dB:d=0.1"
"""A frame is frozen when its mean difference from the last one stays under -60 dB; stretches from 0.1 s are listed."""


def video_events(path: Path, duration_s: float) -> VideoEvents:
    """Black and frozen stretches of a file, from one pass of ffmpeg's blackdetect and freezedetect."""
    return _events_memo(_file_key(path), round(duration_s, 3))


_NUM = r"(-?[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)"


@functools.lru_cache(maxsize=16)
def _events_memo(key: tuple[str, int, int], duration_s: float) -> VideoEvents:
    from cutscene.core import ffmpeg as ff

    with ff.opened(key[0]) as arg:
        res = ff.run_ffmpeg(
            [
                "-i",
                arg,
                "-map",
                "0:v:0",
                "-vf",
                f"scale=360:-2,{BLACK_FILTER},{FREEZE_FILTER}",
                "-an",
                "-f",
                "null",
                "-",
            ],
            quiet=False,
            timeout_s=1800.0,
        )
    text = res.stderr
    black = [
        (float(a), float(b))
        for a, b in re.findall(rf"black_start:\s*{_NUM}\s+black_end:\s*{_NUM}", text)
    ]
    starts = [float(x) for x in re.findall(rf"freeze_start:\s*{_NUM}", text)]
    ends = [float(x) for x in re.findall(rf"freeze_end:\s*{_NUM}", text)]
    frozen: list[tuple[float, float]] = []
    for i, start in enumerate(starts):
        end = ends[i] if i < len(ends) else duration_s
        frozen.append((start, max(end, start)))
    return VideoEvents(black=tuple(black), frozen=tuple(frozen), duration_s=duration_s)


def decode_frames(
    path: Path, indices: Sequence[int], width: int, height: int
) -> dict[int, np.ndarray]:
    """Decode the listed frames of a file's first video stream as RGB arrays of ``width`` x ``height``.

    One ffmpeg pass with a ``select`` filter, so the cost is one decode of the
    file however many frames are asked for.
    """
    from cutscene.core import ffmpeg as ff

    wanted = sorted({int(i) for i in indices if i >= 0})
    if not wanted:
        return {}
    out: dict[int, np.ndarray] = {}
    for start in range(0, len(wanted), 40):
        chunk = wanted[start : start + 40]
        expr = "+".join(f"eq(n\\,{i})" for i in chunk)
        frames = ff.decode_raw(path, width, height, vf=f"select={expr}", timeout_s=1800.0)
        for i, buf in zip(chunk, frames.frames, strict=False):
            out[i] = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    return out


def find_inside(config: Config, folder: Path, relative: str | os.PathLike[str]) -> Path | None:
    """The real path of the regular file ``folder/relative``, or None.

    None when nothing is there, when ``relative`` is absolute, and when the
    file (after its links are resolved) is outside ``folder`` or outside the
    read roots. ``folder`` is a path :meth:`Config.resolve_read` returned. A
    receipt, an edit list or a stem is only ever taken from the render's own
    folder, so a link or a ``..`` that leads elsewhere finds nothing.
    """
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts:
        return None
    try:
        real = config.resolve_read(folder / rel, kind="file")
    except (PathRefused, NotFound, InvalidInput, OSError):
        return None
    return real if safefs.inside(real, folder) else None


def out_path(ctx: CheckContext, recorded: str) -> Path | None:
    """Find a file the receipt names (an output, a stem, provenance.csv) inside the render's folder.

    Receipts print paths relative to the project folder, such as
    ``out/edit/stems/voice.wav``. The file is looked for beside the receipt
    under each shorter tail of that path (``edit/stems/voice.wav``,
    ``stems/voice.wav``, ``voice.wav``), never at an absolute path and never
    outside the folder, so a receipt cannot point a check at another render's
    file or at a file outside the read roots. Returns None when no tail is
    there.
    """
    if ctx.out_dir is None:
        return None
    return find_output(ctx.config, ctx.out_dir, recorded)


def find_output(config: Config, folder: Path, recorded: str) -> Path | None:
    """:func:`out_path` for a folder: the first tail of ``recorded`` that is a file inside ``folder``."""
    p = Path(recorded)
    parts = [part for part in p.parts if part != p.anchor]
    for i in range(len(parts)):
        found = find_inside(config, folder, Path(*parts[i:]))
        if found is not None:
            return found
    return None


def stem_path(ctx: CheckContext, bus: str) -> Path | None:
    """The receipt's stem for a bus (voice, ambience, music, sfx, mix) inside the render's folder, or None."""
    if ctx.receipt is None:
        return None
    for stem in ctx.receipt.stems:
        if stem.bus == bus:
            return out_path(ctx, stem.path)
    if ctx.out_dir is not None:
        return find_inside(ctx.config, ctx.out_dir, Path("stems") / f"{bus}.wav")
    return None


def file_sha256(path: Path, config: Config) -> tuple[str, int]:
    """``(sha256, size_bytes)`` of a file read through the read roots, memoized by real path, size and time."""
    key = _file_key(path)
    hit = _SHA_MEMO.get(key)
    if hit is not None:
        return hit
    digest = hashlib.sha256()
    size = 0
    with config.open_read(path) as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    found = (digest.hexdigest(), size)
    if len(_SHA_MEMO) >= 32:
        _SHA_MEMO.pop(next(iter(_SHA_MEMO)))
    _SHA_MEMO[key] = found
    return found


_SHA_MEMO: dict[tuple[str, int, int], tuple[str, int]] = {}


def clear_memos() -> None:
    """Forget memoized measurements (tests call this between generated files)."""
    for memo in (
        _probe_memo,
        _loudness_memo,
        _clipping_memo,
        _mono_memo,
        _frames_memo,
        _events_memo,
    ):
        memo.cache_clear()
    _SHA_MEMO.clear()

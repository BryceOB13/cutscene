"""The audio graph: voice, ambience, music and sound-effect buses, mixed and mastered as one program.

:func:`render_audio` turns the ``audio`` part of an edit list (and the sound of
the storyline's clips) into five 48 kHz stereo WAV files in
``<out_dir>/stems/``: ``voice.wav``, ``ambience.wav``, ``music.wav`` (after
ducking), ``sfx.wav`` and ``mix.wav``, the mastered program the renderer muxes
into every rendition. Every file is exactly ``round(total_frames * 48000 / fps)``
samples long. Encoded AAC is never concatenated: every source is decoded to
32-bit float, placed on the timeline sample by sample, and processed as one
continuous signal per bus.

How each bus is built:

- Voice. The sound of every clip whose :func:`cutscene.core.edl.clip_audio_bus`
  is ``voice``, placed at its segment's start, or ``audio.voice.file`` from
  ``in`` at ``start`` in place of the clips. Each clip is decoded with up to
  0.5 s of extra source on each side so filters settle outside the span that
  is heard. Per clip, in order: ``adeclip`` at the source's own sample rate
  (before any gain change, so overloads are found where they happened),
  then every crest M3's clipping detector still finds is rebuilt with a cubic
  through its flanks (``adeclip`` misses crests pinned below full scale and
  rippled by a lossy codec, the common iPhone case), ``highpass`` at
  ``highpass_hz``, ``afftdn`` at ``denoise_db`` with a noise
  floor estimated from the clip's quietest tenth of 20 ms frames, then a gain
  that brings the clip's speech to ``master.lufs`` (``match_levels``) plus the clip's
  own ``gain_db``. The voice is summed to mono and sent to both channels.
  The clips are joined with crossfades of ``crossfade_ms`` at every cut,
  using source beyond the in and out points where it exists, and then the
  whole bus runs through ``acompressor`` (3:1, 5 ms attack, 120 ms release,
  threshold 2 dB under the bus's integrated loudness) and the bus
  ``gain_db``. Level matching runs before the compressor so the compressor
  sees one level from every speaker, as ``VoiceBus.match_levels`` describes.
- Ambience. Clips routed to ``ambience``, cutaways whose sound goes to
  ``ambience``, and every ``AmbienceBed`` (looped when asked, with fades).
  A clip or cutaway at a speed other than 1 is time-stretched with ``atempo``,
  which keeps its pitch; a speed ramp goes through
  :func:`cutscene.core.edl.speed_pieces`.
- Music. ``audio.music`` from ``in``, placed at ``start``, until ``end``, at
  ``gain_db``, with its fades. With ``duck``, ``sidechaincompress`` lowers it
  under the voice: the side chain is a key signal built from the voice bus's
  speech, found with M3's ``speech_regions`` (the gate the
  ``music_under_voice`` check uses) and joined into phrases across gaps
  under 300 ms. Per phrase the key level is chosen so the music's 90th
  percentile 400 ms window sits ``depth_db`` under the voice's median
  window. The key starts ``attack_ms`` plus 200 ms before the first word, so
  the bed is down before the voice comes in, and the compressor's
  ``release_ms`` brings it back. Each phrase is measured again and corrected
  up to twice.
- SFX. Each ``SfxEvent`` is placed so its hit point (``hit_s``, else the pack
  manifest's, else 0) lands on ``at``, at ``gain_db`` (else the pack
  manifest's ``start_gain_db``, else -6).
- Master. The four buses are summed and normalized with two-pass ``loudnorm``
  in linear mode to ``master.lufs``. The second pass's range target is the
  larger of the measured range and 7 LU, and its ``normalization_type`` is
  read back: anything but ``linear`` raises ``ToolError(code="loudnorm_not_linear")``.
  The true-peak ceiling the mix is held to is ``master.true_peak_db`` minus
  0.5 dB (:data:`TRUE_PEAK_MARGIN_DB`), headroom for the AAC encode, whose
  reconstruction filter can raise true peak by a few tenths of a dB. When the
  gain would push true peak past that, the gain is applied first and
  ``alimiter`` runs on 4x oversampled audio (192 kHz) before the second pass,
  and ``AudioResult.limiter`` is true. ``aresample=48000`` follows loudnorm.

Error codes this module raises, besides the shared ones:
``loudnorm_not_linear`` (the second loudness pass fell back to dynamic mode),
``master_unreachable`` (the true-peak ceiling leaves no room for the loudness
target: limiting loses more level than it gains) and ``audio_short`` (ffmpeg
returned fewer samples than the timeline needs).
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from cutscene import errors, safefs
from cutscene.config import Config
from cutscene.core import _files
from cutscene.core import edl as E
from cutscene.core import ffmpeg as ff
from cutscene.safefs import WriteLog
from cutscene.schemas.base import pointer
from cutscene.schemas.media import MediaInfo
from cutscene.schemas.pack import PackBundle, resolve_asset
from cutscene.schemas.render import (
    AudioResult,
    PlacedCutaway,
    PlannedSegment,
    RenderPlan,
    StemOutput,
)

__all__ = [
    "DUCK_RATIO",
    "DUCK_THRESHOLD_DB",
    "LRA_FLOOR_LU",
    "SAMPLE_RATE",
    "TRUE_PEAK_MARGIN_DB",
    "render_audio",
    "timeline_samples",
]

FloatArray = npt.NDArray[np.float32]

SAMPLE_RATE = 48000
"""Sample rate of every stem and of the mix."""


MATCH_GAIN_LIMIT_DB = 24.0
"""Largest gain level matching applies to one clip, up or down."""

TRUE_PEAK_MARGIN_DB = 0.5
"""Headroom kept under ``master.true_peak_db`` in the WAV mix, for the AAC encode."""

LIMIT_MARGIN_DB = 0.3
"""How far under the held ceiling the limiter sets its limit, so the second pass's small gain still fits."""

MIN_PEAK_TO_LOUDNESS_DB = 6.5
"""Room between the loudness target and the held ceiling that the fix of a ``master_unreachable``
error asks for. On the generated talking_head mix (7.0 dB before mastering) the limiter reached
6.5 dB and failed at 3.5 dB."""

LRA_FLOOR_LU = 7.0
"""Smallest loudness range target given to the second loudness pass."""

DUCK_THRESHOLD_DB = -50.0
"""Threshold of the ducking compressor. The key's level above it sets the gain reduction."""

DUCK_RATIO = 20.0
"""Ratio of the ducking compressor, the largest sidechaincompress takes."""

PRE_ROLL_S = 0.5
"""Extra source decoded on each side of a clip so filters settle outside the heard span."""

LOOP_SEAM_S = 0.005
"""Fade out and back in at each seam of a looped bed."""

SFX_EDGE_S = 0.002
"""Fade on an effect cut short by the start or the end of the timeline."""

_VAD_FRAME_S = 0.02
_VAD_HOLD_S = 0.3
_VAD_MIN_S = 0.06
_ST_WINDOW_S = 0.4
_ST_HOP_S = 0.1
_SILENCE_DB = -120.0
_DUCK_PASSES = 3
_MASTER_PASSES = 6
_CREST_PASSES = 3
_LOUDNORM_TP_RANGE = (-9.0, 0.0)
_LOUDNORM_LRA_MAX = 50.0
_MEASURE_FLOOR_LUFS = -70.0

_Bus = Literal["voice", "ambience", "music", "sfx"]
_Curve = Literal["power", "linear", "cosine"]


# ---------------------------------------------------------------- public


def timeline_samples(total_frames: int, fps: Fraction) -> int:
    """Samples at 48 kHz in a timeline of ``total_frames`` frames: ``round(total_frames * 48000 / fps)``."""
    return round(Fraction(total_frames) * SAMPLE_RATE / fps)


def render_audio(
    edl: E.Edl,
    plan: RenderPlan,
    *,
    config: Config,
    pack: PackBundle | None,
    media: Mapping[str, MediaInfo],
    work_dir: Path,
    out_dir: Path,
    cutaways: Sequence[PlacedCutaway] = (),
    draft: bool = False,
    log: WriteLog | None = None,
) -> AudioResult:
    """Mix and master the edit's sound and write the stems and the mix into ``out_dir/stems/``.

    ``plan`` gives the frame grid (its segments' frames, ``fps``,
    ``total_frames`` and ``beats_s`` for beat anchors). ``media`` holds the
    sources' probe results by source id; a source missing from it is probed
    here. ``cutaways`` are the placed video overlays of any one rendition (their
    frames are the same in every rendition); when it is empty, cutaways are
    resolved from ``edl.overlays``. ``draft`` does not change the sound: the
    graph takes seconds next to the picture, and a draft whose audio differed
    from the final's would make the draft's checks say nothing about the final.

    Work files go to a fresh folder named ``audio-<16 hex>`` inside
    ``work_dir`` and are deleted when the mix is done, whether it succeeds or
    not. Every file is written by temporary file and rename, never through a
    link, and ``stems`` is refused when it is a link out of the output root.
    The stems are recorded in ``log`` (a fresh one when none is given), so the
    renderer's manifest lists them.
    Raises :class:`cutscene.errors.InvalidInput` for an anchor that does not
    resolve, ``ToolError(code="loudnorm_not_linear")`` when the second loudness
    pass is not linear, ``ToolError(code="master_unreachable")`` when
    ``master.true_peak_db`` leaves no room for ``master.lufs``, and ffmpeg's
    errors as they come.
    """
    del draft  # the sound is the same in a draft; see the docstring
    fps = E.parse_fps(plan.fps)
    n = timeline_samples(plan.total_frames, fps)
    if n <= 0:
        raise errors.InvalidInput(
            "the timeline has no frames, so there is no sound to mix",
            fix="give the storyline at least one segment that lasts one frame or more",
        )
    for name in ("aresample", "loudnorm", "alimiter"):
        ff.require(name)
    log = log if log is not None else WriteLog()
    out_real = config.resolve_write(out_dir)
    stems_dir = config.make_dirs(out_real / "stems", log=log)
    work = safefs.make_fresh_dir(config.make_dirs(work_dir, log=log), "audio", log)
    try:
        return _render_audio(edl, plan, config, pack, media, cutaways, fps, n, work, stems_dir, log)
    finally:
        config.remove_tree(work, log)


def _render_audio(
    edl: E.Edl,
    plan: RenderPlan,
    config: Config,
    pack: PackBundle | None,
    media: Mapping[str, MediaInfo],
    cutaways: Sequence[PlacedCutaway],
    fps: Fraction,
    n: int,
    work: Path,
    stems_dir: Path,
    log: WriteLog,
) -> AudioResult:
    job = _Job(
        edl=edl, plan=plan, config=config, pack=pack, media=media, fps=fps, n=n, work=work, log=log
    )
    job.check_anchors()
    voice = job.voice_bus()
    ambience = job.ambience_bus(cutaways)
    music = job.music_bus(voice)
    sfx = job.sfx_bus()

    mix_pre = voice + ambience + music + sfx
    mastered = job.master(mix_pre)

    stems: list[StemOutput] = []
    buses: list[tuple[_Bus, FloatArray]] = [
        ("voice", voice),
        ("ambience", ambience),
        ("music", music),
        ("sfx", sfx),
    ]
    for bus_name, samples in buses:
        path = stems_dir / f"{bus_name}.wav"
        config.write_bytes(path, _wav_f32(samples), log=log)
        stems.append(
            StemOutput(
                bus=bus_name,
                path=str(path),
                sha256=_files.sha256_of(path, config=config),
                duration_s=n / SAMPLE_RATE,
                silent=not bool(np.any(samples)),
            )
        )
    mix_path = stems_dir / "mix.wav"
    config.write_bytes(mix_path, _wav_s24(mastered.samples), log=log)
    stems.append(
        StemOutput(
            bus="mix",
            path=str(mix_path),
            sha256=_files.sha256_of(mix_path, config=config),
            duration_s=n / SAMPLE_RATE,
            silent=not bool(np.any(mastered.samples)),
        )
    )

    from cutscene.core.loudness import measure_loudness

    with config.open_arg(mix_path) as mix_arg:
        loudness = measure_loudness(mix_arg)
    warnings = job.warnings + mastered.warnings
    if job.crests_rebuilt:
        warnings.append(
            f"the voice had {job.crests_rebuilt} crests clipped below full scale; they were rebuilt"
        )
    target = edl.audio.master
    if loudness.integrated_lufs is not None and abs(loudness.integrated_lufs - target.lufs) > 0.5:
        warnings.append(
            f"the mix measures {loudness.integrated_lufs:.1f} LUFS against a target of {target.lufs:.1f}"
        )
    if loudness.true_peak_db is not None and loudness.true_peak_db > target.true_peak_db:
        warnings.append(
            f"the mix's true peak is {loudness.true_peak_db:.2f} dBTP, above the {target.true_peak_db:.1f} dBTP ceiling"
        )
    return AudioResult(
        mix=str(mix_path),
        sample_rate=SAMPLE_RATE,
        duration_s=n / SAMPLE_RATE,
        stems=stems,
        loudness=loudness,
        master_gain_db=round(mastered.gain_db, 2),
        normalization="linear",
        lra_target_lu=mastered.lra_target,
        limiter=mastered.limiter,
        crossfades=len(job.crossfade_cuts),
        has_voice=job.has_voice,
        warnings=warnings,
    )


# ---------------------------------------------------------------- the job


@dataclass
class _SourceAudio:
    """What the mixer needs to know about one source file's sound."""

    path: Path
    has_audio: bool
    duration_s: float
    """Length of the audio from the start of the file's timeline (format start)."""
    video_offset_s: float = 0.0
    """Start of the first video stream after the start of the file's timeline."""
    fps: Fraction | None = None


@dataclass
class _Piece:
    """Sound placed on a bus, with handles beyond its nominal span for the edge fades."""

    start: int
    end: int
    audio: FloatArray
    """Covers ``[start - pre, end + post)`` on the timeline."""
    pre: int
    post: int
    fade: int
    """Length of the fade at each edge, in samples."""
    key: tuple[str, int, int] | None = None
    """(source path, first source sample, sample after the last) for a span of one source, so a
    join that continues the same source exactly can use a linear crossfade."""


@dataclass
class _Mastered:
    samples: FloatArray
    gain_db: float
    lra_target: float | None
    limiter: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Loud:
    """One loudnorm measurement."""

    i: float
    tp: float
    lra: float
    thresh: float
    offset: float
    normalization: str = ""
    out_i: float | None = None
    out_tp: float | None = None


class _Job:
    """State for one call of :func:`render_audio`."""

    def __init__(
        self,
        *,
        edl: E.Edl,
        plan: RenderPlan,
        config: Config,
        pack: PackBundle | None,
        media: Mapping[str, MediaInfo],
        fps: Fraction,
        n: int,
        work: Path,
        log: WriteLog,
    ) -> None:
        self.edl = edl
        self.plan = plan
        self.config = config
        self.pack = pack
        self.media = media
        self.fps = fps
        self.n = n
        self.work = work
        self.log = log
        self.lay = E.layout(edl)
        self.warnings: list[str] = []
        self.has_voice = False
        self.crossfade_cuts: set[int] = set()
        self.crests_rebuilt = 0
        self._sources: dict[str, _SourceAudio] = {}
        self._files: dict[str, _SourceAudio] = {}
        self._counter = 0
        self._planned = {s.id: s for s in plan.segments}
        self.voice_spans: list[tuple[int, int]] = []
        cues = edl.captions.cues if edl.captions else []
        self._cue_starts = [c.from_ for c in cues] if cues else None
        self._beats = list(plan.beats_s) if plan.beats_s else None

    # ------------------------------------------------------------ small helpers

    def _tmp(self, stem: str) -> Path:
        self._counter += 1
        return self.work / f"{self._counter:04d}_{stem}.wav"

    def _write_tmp(self, stem: str, x: FloatArray) -> Path:
        """Write ``x`` as a float WAV in this run's work folder and return its path."""
        path = self._tmp(stem)
        return self.config.write_bytes(path, _wav_f32(x), overwrite=False, log=self.log)

    def _drop(self, path: Path) -> None:
        """Delete a work file this run wrote."""
        self.config.remove(path, self.log)

    def frame_sample(self, frame: int) -> int:
        return round(Fraction(frame) * SAMPLE_RATE / self.fps)

    def time_sample(self, seconds: float) -> int:
        return round(E.to_fraction(seconds) * SAMPLE_RATE)

    def resolve(self, ref: float | int | str, where: str) -> float:
        try:
            return E.resolve_time(ref, self.lay, beats=self._beats, cue_starts=self._cue_starts)
        except E.AnchorError as exc:
            raise errors.InvalidInput(
                f"{where}: {exc.message}", fix=exc.fix, details={"path": where}
            ) from None

    def check_anchors(self) -> None:
        """Resolve every time in the audio part and the cutaways first, so a bad anchor fails before any decoding."""
        au = self.edl.audio
        if au.voice.file:
            self.resolve(au.voice.start, pointer("audio", "voice", "start"))
        for index, bed in enumerate(au.ambience):
            self.resolve(bed.start, pointer("audio", "ambience", index, "start"))
            self.resolve(bed.end, pointer("audio", "ambience", index, "end"))
        if au.music is not None:
            self.resolve(au.music.start, pointer("audio", "music", "start"))
            self.resolve(au.music.end, pointer("audio", "music", "end"))
        for index, ev in enumerate(au.sfx):
            self.resolve(ev.at, pointer("audio", "sfx", index, "at"))
        for index, ov in enumerate(self.edl.overlays):
            if isinstance(ov, E.ClipOverlay) and ov.audio == "ambience":
                self.resolve(ov.from_, pointer("overlays", index, "from"))
                self.resolve(ov.to, pointer("overlays", index, "to"))

    def segment_frames(self, index: int, seg_id: str) -> tuple[int, int, PlannedSegment | None]:
        planned = self._planned.get(seg_id)
        if planned is not None:
            return planned.start_frame, planned.end_frame, planned
        span = self.lay.spans[index]
        return span.start_frame, span.end_frame, None

    def source(self, source_id: str) -> _SourceAudio:
        found = self._sources.get(source_id)
        if found is not None:
            return found
        src = self.edl.sources[source_id]
        path = resolve_asset(src.path, self.config, self.pack)
        info = self.media.get(source_id)
        if info is not None and info.audio is None:
            facts = _SourceAudio(path=path, has_audio=False, duration_s=0.0)
            if info.video is not None and info.video.fps:
                facts.fps = E.parse_fps(info.video.fps)
        else:
            facts = _probe_audio(path)
        self._sources[source_id] = facts
        return facts

    def file(self, ref: str) -> _SourceAudio:
        found = self._files.get(ref)
        if found is not None:
            return found
        facts = _probe_audio(resolve_asset(ref, self.config, self.pack))
        self._files[ref] = facts
        return facts

    # ------------------------------------------------------------ voice

    def voice_bus(self) -> FloatArray:
        vb = self.edl.audio.voice
        xf = max(2, self.time_sample(vb.crossfade_ms / 1000.0))
        pieces: list[_Piece] = []
        if vb.file:
            piece = self._voice_file_piece(vb, xf)
            if piece is not None:
                pieces.append(piece)
                self.has_voice = True
        else:
            for index, seg in enumerate(self.edl.video):
                if not isinstance(seg, E.ClipSegment) or E.clip_audio_bus(seg) != "voice":
                    continue
                f0, f1, planned = self.segment_frames(index, seg.id)
                start, end = self.frame_sample(f0), self.frame_sample(f1)
                if end <= start:
                    continue
                facts = self.source(seg.source)
                if not facts.has_audio:
                    continue
                self.has_voice = True
                where = pointer("video", index)
                if not _unit_speed(seg):
                    self.warnings.append(
                        f"{where} sends sound at a speed other than 1 to the voice bus; it was time-stretched"
                    )
                    pieces.append(self._stretched_piece(seg, facts, start, end, xf, mono=True))
                    continue
                piece = self._unit_piece(
                    facts, seg, planned, start, end, xf, voice=True, gain_db=seg.gain_db
                )
                pieces.append(piece)
        if self.has_voice and not pieces:
            return _zeros(self.n)
        bus = self._lay(pieces, xf, count_crossfades=True)
        self.voice_spans = [(p.start, p.end) for p in pieces]
        if not np.any(bus):
            return bus
        if vb.compress:
            bus = self._compress_voice(bus)
        if vb.gain_db:
            bus = bus * np.float32(_db_to_gain(vb.gain_db))
        return bus.astype(np.float32, copy=False)

    def _voice_file_piece(self, vb: E.VoiceBus, xf: int) -> _Piece | None:
        assert vb.file is not None
        facts = self.file(vb.file)
        if not facts.has_audio:
            self.warnings.append(f"{pointer('audio', 'voice', 'file')} has no audio stream")
            return None
        start_t = self.resolve(vb.start, pointer("audio", "voice", "start"))
        file_in = vb.in_
        if start_t < 0:
            file_in -= start_t
            start_t = 0.0
        start = self.time_sample(start_t)
        src0 = self.time_sample(file_in)
        avail = self.time_sample(facts.duration_s) - src0
        end = min(self.n, start + max(avail, 0))
        if end <= start:
            self.warnings.append(
                f"{pointer('audio', 'voice')} starts at or after the end of the file or the timeline"
            )
            return None
        half = xf // 2
        pre = min(half, src0, start)
        post = min(half, max(avail - (end - start), 0), self.n - end)
        audio = self._voice_chain(facts, src0 - pre, (end - start) + pre + post, pre, end - start)
        gain = self._match_gain(audio, pre, end - start, pointer("audio", "voice", "file"))
        if gain:
            audio *= np.float32(_db_to_gain(gain))
        return _Piece(start=start, end=end, audio=audio, pre=pre, post=post, fade=xf)

    def _unit_piece(
        self,
        facts: _SourceAudio,
        seg: E.ClipSegment,
        planned: PlannedSegment | None,
        start: int,
        end: int,
        xf: int,
        *,
        voice: bool,
        gain_db: float,
    ) -> _Piece:
        """A clip at speed 1: the source's sound from the clip's first shown frame, sample for sample."""
        length = end - start
        src_in = self._source_in_sample(facts, seg, planned)
        src_len = self.time_sample(facts.duration_s)
        half = xf // 2
        pre = min(half, src_in, start)
        post = min(half, max(src_len - (src_in + length), 0), self.n - end)
        total = pre + length + post
        if voice:
            audio = self._voice_chain(facts, src_in - pre, total, pre, length)
            vb = self.edl.audio.voice
            gain = gain_db
            if vb.match_levels:
                gain += self._match_gain(audio, pre, length, f"source {seg.source}")
        else:
            audio = _fit(self._decode(facts.path, src_in - pre, total, declip=False), total)
            gain = gain_db
        if gain:
            audio *= np.float32(_db_to_gain(gain))
        return _Piece(
            start=start,
            end=end,
            audio=audio,
            pre=pre,
            post=post,
            fade=xf,
            key=(str(facts.path), src_in, src_in + length),
        )

    def _source_in_sample(
        self, facts: _SourceAudio, seg: E.ClipSegment, planned: PlannedSegment | None
    ) -> int:
        """Sample of the source's audio that plays with the clip's first frame."""
        fps: Fraction | None = None
        if planned is not None and planned.source_fps:
            fps = E.parse_fps(planned.source_fps)
        if fps is None:
            info = self.media.get(seg.source)
            if info is not None and info.video is not None and info.video.fps:
                fps = E.parse_fps(info.video.fps)
        if fps is None:
            fps = facts.fps
        if fps is None:
            return self.time_sample(facts.video_offset_s + seg.in_)
        if planned is not None and planned.source_in_frame is not None:
            in_frame = planned.source_in_frame
        else:
            in_frame = E.snap_source_frame(seg.in_, fps)
        seconds = E.to_fraction(facts.video_offset_s) + Fraction(in_frame) / fps
        return round(seconds * SAMPLE_RATE)

    def _voice_chain(
        self, facts: _SourceAudio, src_start: int, total: int, pre: int, length: int
    ) -> FloatArray:
        """Decode ``total`` samples of voice from ``src_start`` with the per-clip chain, as mono sent to both channels."""
        vb = self.edl.audio.voice
        roll = min(self.time_sample(PRE_ROLL_S), max(src_start, 0))
        raw = self._decode(facts.path, src_start - roll, total + 2 * roll, declip=vb.declip)
        raw = _fit(raw, total + 2 * roll)
        mono = raw.mean(axis=1, dtype=np.float32)
        if vb.declip and np.any(mono):
            mono = self._rebuild_crests(mono)
        filters: list[str] = []
        if vb.highpass_hz > 0:
            ff.require("highpass")
            filters.append(f"highpass=f={vb.highpass_hz:g}:poles=2")
        if vb.denoise_db > 0 and np.any(mono):
            ff.require("afftdn")
            floor = _noise_floor_db(mono[roll + pre : roll + pre + length])
            filters.append(f"afftdn=nr={vb.denoise_db:g}:nf={floor:.1f}:tn=1")
        if filters and np.any(mono):
            stereo = np.repeat(mono[:, None], 2, axis=1)
            mono = self._filter(stereo, ",".join(filters), "voice")[:, 0].copy()
        mono = mono[roll : roll + total]
        return np.repeat(mono[:, None], 2, axis=1).astype(np.float32)

    def _rebuild_crests(self, mono: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Rebuild crests that were clipped below full scale and then passed through a lossy codec.

        ``adeclip`` finds a clip level from a spike at the top of a sample
        histogram, which a crest pinned at -8 dBFS and rippled by AAC does
        not make: on one event iPhone clip it repaired 6 of 86 such crests.
        This step asks M3's detector (:func:`cutscene.core.loudness.flat_top_runs`,
        the one ``no_clipping`` uses) where the flat tops are and replaces each
        run with the larger of its samples and a cubic through 3 samples on
        each flank, up to three passes.
        """
        try:
            from cutscene.core.loudness import flat_top_runs
        except ImportError:
            self.warnings.append(
                "clipped crests were not rebuilt: cutscene.core.loudness.flat_top_runs is not available"
            )
            return mono
        out = mono.astype(np.float64)
        for _ in range(_CREST_PASSES):
            path = self._write_tmp("crests", out[:, None].astype(np.float32))
            runs = flat_top_runs(path)
            self._drop(path)
            if not runs:
                break
            for run in runs:
                # at_s is rounded to 0.1 ms (4.8 samples), so the run is found again in the samples.
                start = _align_run(out, round(run.at_s * SAMPLE_RATE), run.samples)
                self.crests_rebuilt += _cubic_fill(out, start, start + run.samples)
        rebuilt: npt.NDArray[np.float32] = out.astype(np.float32)
        return rebuilt

    def _match_gain(self, audio: FloatArray, pre: int, length: int, what: str) -> float:
        """Gain that brings the speech in ``audio[pre:pre+length]`` to ``master.lufs``.

        Matching the voice to the delivery loudness keeps the mix before the
        master near its final level, so a pack's ``start_gain_db`` (set
        against a voice at the delivery loudness) means what it says, and the
        master's own gain stays small.
        """
        span = audio[pre : pre + length]
        if not np.any(span):
            return 0.0
        level = self._loudness(span)
        if level is None:
            return 0.0
        gain = self.edl.audio.master.lufs - level
        if abs(gain) > MATCH_GAIN_LIMIT_DB:
            self.warnings.append(
                f"{what} measures {level:.1f} LUFS; level matching stopped at {math.copysign(MATCH_GAIN_LIMIT_DB, gain):+.0f} dB"
            )
            gain = math.copysign(MATCH_GAIN_LIMIT_DB, gain)
        return gain

    def _loudness(self, samples: FloatArray) -> float | None:
        """Integrated loudness of a stretch of sound (ebur128), or its gated RMS level when it is too short to gate."""
        if len(samples) >= self.time_sample(0.4):
            level, _ = self._ebur128(samples, peak=False)
            if math.isfinite(level) and level > _MEASURE_FLOOR_LUFS:
                return level
        return _gated_rms_db(samples)

    def _compress_voice(self, bus: FloatArray) -> FloatArray:
        ff.require("acompressor")
        level = self._loudness(bus)
        threshold_db = min(
            max((level if level is not None else self.edl.audio.master.lufs) - 2.0, -60.0), -1.0
        )
        chain = (
            f"acompressor=threshold={_db_to_gain(threshold_db):.6f}:ratio=3:attack=5:release=120"
            ":knee=2.82843:detection=rms:link=average:makeup=1"
        )
        return self._filter(bus, chain, "voice_comp")

    # ------------------------------------------------------------ stretched sound

    def _stretched_piece(
        self, seg: E.ClipSegment, facts: _SourceAudio, start: int, end: int, xf: int, *, mono: bool
    ) -> _Piece:
        """A clip at a constant speed or a ramp, time-stretched with atempo so its pitch stays."""
        length = end - start
        parts: list[FloatArray] = []
        offset = facts.video_offset_s
        for piece in E.speed_pieces(seg):
            out_len = self.time_sample(piece.duration_s)
            if out_len <= 0:
                continue
            src0 = self.time_sample(offset + piece.source_start_s)
            src_n = max(self.time_sample(offset + piece.source_end_s) - src0, 1)
            parts.append(self._decode_stretched(facts.path, src0, src_n, piece.speed, out_len))
        audio = _join(parts, self.time_sample(LOOP_SEAM_S))
        audio = _fit(audio, length)
        if mono:
            m = audio.mean(axis=1, dtype=np.float32)
            audio = np.repeat(m[:, None], 2, axis=1)
        if seg.gain_db:
            audio *= np.float32(_db_to_gain(seg.gain_db))
        return _Piece(start=start, end=end, audio=audio, pre=0, post=0, fade=xf)

    def _decode_stretched(
        self, path: Path, src0: int, src_n: int, speed: float, out_len: int
    ) -> FloatArray:
        raw = self._decode(path, src0, src_n, declip=False, tempo=speed)
        return _fit(raw, out_len)

    # ------------------------------------------------------------ ambience

    def ambience_bus(self, cutaways: Sequence[PlacedCutaway]) -> FloatArray:
        xf = max(2, self.time_sample(self.edl.audio.voice.crossfade_ms / 1000.0))
        pieces: list[_Piece] = []
        for index, seg in enumerate(self.edl.video):
            if not isinstance(seg, E.ClipSegment) or E.clip_audio_bus(seg) != "ambience":
                continue
            f0, f1, planned = self.segment_frames(index, seg.id)
            start, end = self.frame_sample(f0), self.frame_sample(f1)
            if end <= start:
                continue
            facts = self.source(seg.source)
            if not facts.has_audio:
                continue
            if _unit_speed(seg):
                pieces.append(
                    self._unit_piece(
                        facts, seg, planned, start, end, xf, voice=False, gain_db=seg.gain_db
                    )
                )
            else:
                pieces.append(self._stretched_piece(seg, facts, start, end, xf, mono=False))
        for cut in self._cutaways(cutaways):
            piece = self._cutaway_piece(cut, xf)
            if piece is not None:
                pieces.append(piece)
        bus = self._lay(pieces, xf, count_crossfades=True)
        for index, bed in enumerate(self.edl.audio.ambience):
            self._add_bed(
                bus,
                ref=bed.file,
                file_in=bed.in_,
                start_ref=bed.start,
                end_ref=bed.end,
                gain_db=bed.gain_db,
                loop=bed.loop,
                fade_in=bed.fade_in,
                fade_out=bed.fade_out,
                where=pointer("audio", "ambience", index),
            )
        return bus

    def _cutaways(self, given: Sequence[PlacedCutaway]) -> list[PlacedCutaway]:
        if given:
            return [c for c in given if c.audio == "ambience"]
        out: list[PlacedCutaway] = []
        for index, ov in enumerate(self.edl.overlays):
            if not isinstance(ov, E.ClipOverlay) or ov.audio != "ambience":
                continue
            where = pointer("overlays", index)
            t0 = self.resolve(ov.from_, where + "/from")
            t1 = self.resolve(ov.to, where + "/to")
            f0, f1 = self.lay.frame_of(t0), self.lay.frame_of(t1)
            if f1 <= f0:
                continue
            out.append(
                PlacedCutaway(
                    ref=where,
                    source_id=ov.source,
                    in_s=ov.in_,
                    speed=ov.speed,
                    x=0,
                    y=0,
                    w=2,
                    h=2,
                    start_frame=f0,
                    end_frame=f1,
                    fade_in_frames=E.seconds_to_frame(ov.fade_in, self.fps),
                    fade_out_frames=E.seconds_to_frame(ov.fade_out, self.fps),
                    audio="ambience",
                    gain_db=ov.gain_db,
                )
            )
        return out

    def _cutaway_piece(self, cut: PlacedCutaway, xf: int) -> _Piece | None:
        facts = self.source(cut.source_id)
        if not facts.has_audio:
            return None
        start, end = self.frame_sample(cut.start_frame), self.frame_sample(cut.end_frame)
        length = end - start
        if length <= 0:
            return None
        fade = max(
            xf,
            self.frame_sample(cut.fade_in_frames),
            self.frame_sample(cut.fade_out_frames),
        )
        src0 = self.time_sample(facts.video_offset_s + cut.in_s)
        if abs(cut.speed - 1.0) < 1e-9:
            half = xf // 2
            src_len = self.time_sample(facts.duration_s)
            pre = min(half, src0, start)
            post = min(half, max(src_len - (src0 + length), 0), self.n - end)
            total = pre + length + post
            audio = _fit(self._decode(facts.path, src0 - pre, total, declip=False), total)
            key: tuple[str, int, int] | None = (str(facts.path), src0, src0 + length)
        else:
            src_n = max(round(length * cut.speed), 1)
            audio = self._decode_stretched(facts.path, src0, src_n, cut.speed, length)
            pre = post = 0
            key = None
        if cut.gain_db:
            audio *= np.float32(_db_to_gain(cut.gain_db))
        return _Piece(start=start, end=end, audio=audio, pre=pre, post=post, fade=fade, key=key)

    # ------------------------------------------------------------ beds

    def _add_bed(
        self,
        bus: FloatArray,
        *,
        ref: str,
        file_in: float,
        start_ref: float | int | str,
        end_ref: float | int | str,
        gain_db: float,
        loop: bool,
        fade_in: float,
        fade_out: float,
        where: str,
    ) -> None:
        """Add a bed (music or ambience) to ``bus``: from ``file_in`` in the file, over ``start`` to ``end``."""
        facts = self.file(ref)
        if not facts.has_audio:
            self.warnings.append(f"{where}/file has no audio stream")
            return
        t0 = self.resolve(start_ref, where + "/start")
        t1 = self.resolve(end_ref, where + "/end")
        start, end = self.time_sample(t0), min(self.time_sample(t1), self.n)
        src0 = self.time_sample(file_in)
        if start < 0:
            src0 -= start
            start = 0
        if end <= start:
            return
        span = end - start
        file_len = self.time_sample(facts.duration_s)
        if file_len <= 0:
            return
        if loop and file_len > 0:
            whole = self._decode(facts.path, 0, file_len, declip=False)
            audio = _loop(whole, src0, span, self.time_sample(LOOP_SEAM_S))
        else:
            take = min(span, max(file_len - src0, 0))
            if take <= 0:
                self.warnings.append(f"{where}/in is at or past the end of the file")
                return
            audio = self._decode(facts.path, src0, take, declip=False)
            audio = audio[:take]
        length = len(audio)
        if length == 0:
            return
        env = np.ones(length, dtype=np.float32)
        fin = min(self.time_sample(fade_in), length)
        fout = min(self.time_sample(fade_out), length)
        if fin > 0:
            env[:fin] *= _curve(fin, "cosine")
        if fout > 0:
            env[length - fout :] *= _curve(fout, "cosine")[::-1]
        audio = audio * env[:, None] * np.float32(_db_to_gain(gain_db))
        bus[start : start + length] += audio.astype(np.float32)

    # ------------------------------------------------------------ music

    def music_bus(self, voice: FloatArray) -> FloatArray:
        bus = _zeros(self.n)
        mb = self.edl.audio.music
        if mb is None:
            return bus
        self._add_bed(
            bus,
            ref=mb.file,
            file_in=mb.in_,
            start_ref=mb.start,
            end_ref=mb.end,
            gain_db=mb.gain_db,
            loop=mb.loop,
            fade_in=mb.fade_in,
            fade_out=mb.fade_out,
            where=pointer("audio", "music"),
        )
        if mb.duck is None or not np.any(bus) or not np.any(voice):
            return bus
        return self._duck(bus, voice, mb.duck)

    def _duck(self, music: FloatArray, voice: FloatArray, duck: E.Duck) -> FloatArray:
        """Lower the music under active speech with ``sidechaincompress``.

        Speech is found with M3's :func:`cutscene.core.loudness.speech_regions`,
        the one energy gate, so the regions that are ducked are the regions
        the ``music_under_voice`` check reads. Word regions closer than 300 ms
        are joined into phrases so the bed does not pump between words. Per
        phrase, over the 400 ms windows centered on its words
        (:func:`cutscene.core.loudness.short_term_rms`, 100 ms hop), the
        speech level is the median window and the music level is the 90th
        percentile window, so a kick drum on a short word still sits under
        it; the gain reduction puts the second ``depth_db`` under the first.
        It is turned into a key level above the compressor's threshold. The
        key starts ``attack_ms`` plus 200 ms (half a loudness window) before
        the first word, so the bed is already down in every window that holds
        speech; the dip leads the voice the way a mixer's lookahead does. After each pass the phrase is
        measured again and any shortfall is added, up to three passes. The
        median is used rather than the quietest window because a quiet
        breath inside a phrase would otherwise mute the bed.
        """
        ff.require("sidechaincompress")
        words, short_term = self._speech_tools(voice)
        if not words:
            return music
        phrases = _merge_regions(words, self.time_sample(_VAD_HOLD_S))
        hop = self.time_sample(_ST_HOP_S)
        voice_st = short_term(voice)
        hops_of = [_hops_in(words, a, b, hop, len(voice_st)) for a, b in phrases]

        def shortfall(music_now: FloatArray) -> list[float]:
            music_st = short_term(music_now)
            out: list[float] = []
            for hops in hops_of:
                pairs = [
                    (float(voice_st[h]), float(music_st[h]))
                    for h in hops
                    if math.isfinite(float(voice_st[h])) and math.isfinite(float(music_st[h]))
                ]
                if not pairs:
                    out.append(0.0)
                    continue
                speech = float(np.median([v for v, _ in pairs]))
                bed = float(np.percentile([m for _, m in pairs], 90))
                out.append(max(0.0, bed - speech + duck.depth_db))
            return out

        needed = shortfall(music)
        if not any(g > 0 for g in needed):
            return music
        lead = self.time_sample(duck.attack_ms / 1000.0 + _ST_WINDOW_S / 2.0)
        max_gr = -DUCK_THRESHOLD_DB * (1.0 - 1.0 / DUCK_RATIO)
        chain = (
            f"sidechaincompress=threshold={_db_to_gain(DUCK_THRESHOLD_DB):.8f}:ratio={DUCK_RATIO:g}"
            f":attack={duck.attack_ms:g}:release={duck.release_ms:g}:knee=1:detection=rms"
            ":link=average:makeup=1:level_sc=1:mix=1"
        )
        out = music
        left = needed
        for _ in range(_DUCK_PASSES):
            key = np.zeros(self.n, dtype=np.float32)
            for (a, b), gr in zip(phrases, needed, strict=True):
                if gr <= 0:
                    continue
                level_db = DUCK_THRESHOLD_DB + min(gr, max_gr) / (1.0 - 1.0 / DUCK_RATIO)
                amp = np.float32(_db_to_gain(min(level_db, 0.0)))
                lo = max(a - lead, 0)
                key[lo:b] = np.maximum(key[lo:b], amp)
            out = self._filter(music, chain, "duck", key=np.repeat(key[:, None], 2, axis=1))
            left = shortfall(out)
            if max(left) <= 0.25:
                break
            for idx, gap in enumerate(left):
                if gap > 0.25 and needed[idx] < max_gr:
                    needed[idx] += gap + 0.1
        worst = max(left, default=0.0)
        if worst > 0.5:
            self.warnings.append(
                f"the music sits only {duck.depth_db - worst:.1f} dB under the voice in its closest "
                f"phrase, short of depth_db {duck.depth_db:g}"
            )
        return out

    def _speech_tools(
        self, voice: FloatArray
    ) -> tuple[list[tuple[int, int]], Callable[[FloatArray], npt.NDArray[np.float64]]]:
        """Word regions in samples and a short-term RMS function: M3's, or this module's own when M3 is missing."""
        mono = voice.astype(np.float64).mean(axis=1)
        try:
            from cutscene.core.loudness import short_term_rms, speech_regions
        except ImportError:
            self.warnings.append(
                "speech was found with the mixer's own gate: cutscene.core.loudness is not available"
            )
            regions, _gate = _speech_regions(voice, self.voice_spans)

            def own(x: FloatArray) -> npt.NDArray[np.float64]:
                return _short_term_db(x.astype(np.float64).mean(axis=1))

            return regions, own

        words = [
            (self.time_sample(a), self.time_sample(b))
            for a, b in speech_regions(mono, SAMPLE_RATE)
            if b > a
        ]

        def m3(x: FloatArray) -> npt.NDArray[np.float64]:
            return np.asarray(
                short_term_rms(x.astype(np.float64).mean(axis=1), SAMPLE_RATE), dtype=np.float64
            )

        return words, m3

    # ------------------------------------------------------------ sfx

    def sfx_bus(self) -> FloatArray:
        bus = _zeros(self.n)
        edge = self.time_sample(SFX_EDGE_S)
        for index, ev in enumerate(self.edl.audio.sfx):
            where = pointer("audio", "sfx", index)
            facts = self.file(ev.file)
            if not facts.has_audio:
                self.warnings.append(f"{where}/file has no audio stream")
                continue
            entry = None
            if ev.file.startswith("pack:") and self.pack is not None:
                entry = self.pack.asset(ev.file[len("pack:") :])
            hit = (
                ev.hit_s
                if ev.hit_s is not None
                else (entry.hit_s if entry and entry.hit_s is not None else 0.0)
            )
            gain = (
                ev.gain_db
                if ev.gain_db is not None
                else (entry.start_gain_db if entry and entry.start_gain_db is not None else -6.0)
            )
            at = self.resolve(ev.at, where + "/at")
            length = self.time_sample(facts.duration_s)
            if length <= 0:
                continue
            audio = self._decode(facts.path, 0, length, declip=False)
            pos = self.time_sample(at) - self.time_sample(hit)
            head = max(0, -pos)
            tail_room = self.n - max(pos, 0)
            audio = audio[head : head + tail_room]
            if len(audio) == 0:
                self.warnings.append(f"{where} lands outside the timeline")
                continue
            audio = audio * np.float32(_db_to_gain(gain))
            if head > 0:
                k = min(edge, len(audio))
                audio[:k] *= _curve(k, "cosine")[:, None]
            if max(pos, 0) + len(audio) >= self.n and len(audio) < length - head:
                k = min(edge, len(audio))
                audio[len(audio) - k :] *= _curve(k, "cosine")[::-1][:, None]
            p = max(pos, 0)
            bus[p : p + len(audio)] += audio.astype(np.float32)
        return bus

    # ------------------------------------------------------------ master

    def master(self, mix: FloatArray) -> _Mastered:
        target = self.edl.audio.master
        if not np.any(mix):
            return _Mastered(
                samples=mix,
                gain_db=0.0,
                lra_target=None,
                limiter=False,
                warnings=["the mix is digital silence, so loudness was not normalized"],
            )
        held = target.true_peak_db - TRUE_PEAK_MARGIN_DB
        ln_tp = min(max(held, _LOUDNORM_TP_RANGE[0]), _LOUDNORM_TP_RANGE[1])
        x = mix
        first = self._measure(x, target=target.lufs, tp=ln_tp)
        if not math.isfinite(first.i) or first.i <= _MEASURE_FLOOR_LUFS:
            peak = float(np.abs(x).max())
            scale = min(1.0, _db_to_gain(held) / peak) if peak > 0 else 1.0
            return _Mastered(
                samples=(x * np.float32(scale)).astype(np.float32),
                gain_db=_gain_to_db(scale),
                lra_target=None,
                limiter=False,
                warnings=[
                    "the mix is too short or too quiet for an integrated loudness, so it was only kept under the true-peak ceiling"
                ],
            )
        limiter = False
        warnings: list[str] = []
        m = first
        margin = LIMIT_MARGIN_DB
        for _attempt in range(_MASTER_PASSES):
            if not math.isfinite(m.i) or m.i <= _MEASURE_FLOOR_LUFS:
                # Each limiter pass took more level than the gain put back.
                raise _unreachable(first, target.lufs, held)
            offset = target.lufs - m.i
            if m.tp + offset > held:
                limiter = True
                x = self._limit(x, offset, held - margin)
                m = self._measure(x, target=target.lufs, tp=ln_tp)
                continue
            lra_target = min(max(m.lra, LRA_FLOOR_LU), _LOUDNORM_LRA_MAX)
            out, second = self._second_pass(x, m, target.lufs, ln_tp, lra_target)
            if second.normalization != "linear":
                raise errors.ToolError(
                    f"loudnorm's second pass ran in {second.normalization or 'an unknown'} mode, not linear "
                    f"(measured {m.i:.2f} LUFS, {m.tp:.2f} dBTP, range {m.lra:.2f} LU)",
                    code="loudnorm_not_linear",
                    fix="lower audio.master.lufs or raise audio.master.true_peak_db, or lower the loudest bus",
                    details={
                        "measured_i": m.i,
                        "measured_tp": m.tp,
                        "measured_lra": m.lra,
                        "lra_target": lra_target,
                    },
                )
            # loudnorm's own meter can sit a few tenths of a LU from ebur128 on a
            # short program; the result is read back with ebur128 and trimmed.
            got_i, got_tp = self._ebur128(out)
            trim = target.lufs - got_i if math.isfinite(got_i) else 0.0
            if abs(trim) < 0.05:
                trim = 0.0
            if got_tp + trim > held + 0.05:
                limiter = True
                margin += 0.3
                x = self._limit(x, offset + trim, held - margin)
                m = self._measure(x, target=target.lufs, tp=ln_tp)
                continue
            if trim:
                out = (out * np.float32(_db_to_gain(trim))).astype(np.float32)
            if limiter:
                reduction = (first.tp + (target.lufs - first.i)) - held
                if reduction > 6.0:
                    warnings.append(
                        f"the true-peak limiter took about {reduction:.1f} dB off the loudest peak"
                    )
            return _Mastered(
                samples=out,
                gain_db=offset + trim,
                lra_target=round(lra_target, 2),
                limiter=limiter,
                warnings=warnings,
            )
        raise _unreachable(first, target.lufs, held)

    def _limit(self, x: FloatArray, gain_db: float, limit_db: float) -> FloatArray:
        """Limit true peak so that, after ``gain_db``, no peak passes ``limit_db``. The level is kept.

        The signal is raised by ``gain_db``, limited by ``alimiter`` on 4x
        oversampled audio (192 kHz) at ``limit_db``, and lowered again, so the
        second loudness pass still applies the gain.
        """
        limit = min(max(_db_to_gain(limit_db), 0.0625), 1.0)
        up = np.float32(_db_to_gain(gain_db))
        chain = (
            f"aresample={4 * SAMPLE_RATE},alimiter=limit={limit:.6f}:attack=5:release=50"
            f":level=0:latency=1:asc=0,aresample={SAMPLE_RATE}"
        )
        limited = self._filter((x * up).astype(np.float32), chain, "limit")
        level: FloatArray = (limited / up).astype(np.float32)
        return level

    def _ebur128(self, x: FloatArray, *, peak: bool = True) -> tuple[float, float]:
        """Integrated loudness and true peak from ffmpeg's ebur128 summary, to 0.1 dB.

        Without ``peak`` the true peak is not measured (it needs 4x
        oversampling) and the sample peak stands in for it.
        """
        src = self._write_tmp("ebur128", x)
        res = ff.run_ffmpeg(
            [
                "-filter_threads",
                "1",
                "-i",
                self.config.open_arg(src),
                "-af",
                "ebur128=peak=true" if peak else "ebur128",
                "-f",
                "null",
                "-",
            ],
            quiet=False,
            timeout_s=_timeout(len(x)),
        )
        self._drop(src)
        text = res.stderr[res.stderr.rfind("Summary:") :]
        i_match = re.search(r"\bI:\s+(-?[0-9.]+|-inf)\s+LUFS", text)
        tp_match = re.search(r"True peak:\s+Peak:\s+(-?[0-9.]+|-inf)", text)
        i = float(i_match.group(1)) if i_match else math.nan
        tp = float(tp_match.group(1)) if tp_match else math.nan
        if not math.isfinite(tp):
            tp = _gain_to_db(float(np.abs(x).max()) or 1e-12)
        return i, tp

    def _second_pass(
        self, x: FloatArray, m: _Loud, target_i: float, tp: float, lra_target: float
    ) -> tuple[FloatArray, _Loud]:
        src = self._write_tmp("master_in", x)
        chain = (
            f"loudnorm=I={target_i:g}:TP={tp:.2f}:LRA={lra_target:.2f}"
            f":measured_I={m.i:.2f}:measured_TP={m.tp:.2f}:measured_LRA={max(m.lra, 0.1):.2f}"
            f":measured_thresh={m.thresh:.2f}:offset={m.offset:.2f}:linear=true:print_format=json"
            f",aresample={SAMPLE_RATE}"
        )
        res = ff.run_ffmpeg(
            [
                "-filter_threads",
                "1",
                "-i",
                self.config.open_arg(src),
                "-af",
                chain,
                "-ac",
                "2",
                "-f",
                "f32le",
                "-c:a",
                "pcm_f32le",
                "pipe:1",
            ],
            quiet=False,
            timeout_s=_timeout(len(x)),
        )
        self._drop(src)
        out = _frombuf(res.stdout)
        if len(out) < len(x):
            raise errors.ToolError(
                f"loudnorm returned {len(out)} samples for a {len(x)}-sample mix",
                code="audio_short",
            )
        return out[: len(x)], _parse_loudnorm(res.stderr)

    # ------------------------------------------------------------ ffmpeg plumbing

    def _measure(self, x: FloatArray, *, target: float = -23.0, tp: float = -1.0) -> _Loud:
        src = self._write_tmp("measure", x)
        res = ff.run_ffmpeg(
            [
                "-filter_threads",
                "1",
                "-i",
                self.config.open_arg(src),
                "-af",
                f"loudnorm=I={target:g}:TP={tp:.2f}:LRA={LRA_FLOOR_LU:g}:print_format=json",
                "-f",
                "null",
                "-",
            ],
            quiet=False,
            timeout_s=_timeout(len(x)),
        )
        self._drop(src)
        return _parse_loudnorm(res.stderr)

    def _filter(
        self, x: FloatArray, chain: str, stem: str, *, key: FloatArray | None = None
    ) -> FloatArray:
        """Run ``x`` through an ffmpeg filter chain and return exactly ``len(x)`` samples.

        The input (and the side chain, when given) is padded with silence
        before the filter, because a two-input filter can stop a few
        thousand samples early at end of stream, and the output is cut back
        to the input's length.
        """
        src = self._write_tmp(stem, x)
        pad = SAMPLE_RATE
        args: list[ff.Arg] = ["-filter_threads", "1", "-i", self.config.open_arg(src)]
        side: Path | None = None
        if key is None:
            graph = f"[0:a]apad=pad_len={pad},{chain}[o]"
        else:
            side = self._write_tmp(stem + "_key", key)
            args += ["-i", self.config.open_arg(side)]
            graph = f"[0:a]apad=pad_len={pad}[m];[1:a]apad=pad_len={2 * pad}[k];[m][k]{chain}[o]"
        args += [
            "-filter_complex",
            graph,
            "-map",
            "[o]",
            "-ac",
            "2",
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "pipe:1",
        ]
        res = ff.run_ffmpeg(args, timeout_s=_timeout(len(x)))
        self._drop(src)
        if side is not None:
            self._drop(side)
        out = _frombuf(res.stdout)
        if len(out) < len(x):
            raise errors.ToolError(
                f"ffmpeg returned {len(out)} samples where {len(x)} were needed ({chain.split('=')[0]})",
                code="audio_short",
            )
        return out[: len(x)]

    def _decode(
        self,
        path: Path,
        src_start: int,
        count: int,
        *,
        declip: bool,
        tempo: float | None = None,
    ) -> FloatArray:
        """Decode ``count`` samples of a file's first audio stream from sample ``src_start`` at 48 kHz stereo.

        Samples before the file's start come back as silence. The seek is
        made at a whole millisecond (48 samples) and the rest is cut in
        memory, so the first sample is exact. With ``tempo`` the sound is
        time-stretched by that factor and about ``count / tempo`` samples
        come back.
        """
        if count <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        lead = max(-src_start, 0)
        start = max(src_start, 0)
        seek_ms = start * 1000 // SAMPLE_RATE
        skip = start - seek_ms * SAMPLE_RATE // 1000
        want = count - lead
        dur_s = (skip + want) / SAMPLE_RATE + 0.01
        af = []
        if declip:
            ff.require("adeclip")
            af.append("adeclip")
        af.append(f"aresample={SAMPLE_RATE}:first_pts=0")
        if tempo is not None and abs(tempo - 1.0) > 1e-9:
            ff.require("atempo")
            af.extend(f"atempo={t:.6f}" for t in _atempo_factors(tempo))
        args: list[ff.Arg] = [
            "-filter_threads",
            "1",
            "-ss",
            f"{seek_ms / 1000:.3f}",
            "-t",
            f"{dur_s:.6f}",
            "-i",
            self.config.open_arg(path),
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            ",".join(af),
            "-ac",
            "2",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "pipe:1",
        ]
        res = ff.run_ffmpeg(args, timeout_s=_timeout(count))
        data = _frombuf(res.stdout)
        if tempo is not None and abs(tempo - 1.0) > 1e-9:
            skip = round(skip / tempo)
            want = round(want / tempo)
            lead = round(lead / tempo)
        data = data[skip : skip + want]
        if lead:
            data = np.concatenate([np.zeros((lead, 2), dtype=np.float32), data])
        return data

    # ------------------------------------------------------------ layout of pieces

    def _lay(self, pieces: list[_Piece], xf: int, *, count_crossfades: bool) -> FloatArray:
        """Place pieces on a bus with a fade at every edge; edges that meet become crossfades.

        Each edge's fade is ``fade`` samples long and reaches up to half of it
        past the edge into the piece's handle, so two pieces that meet at a cut
        crossfade over a window centered on the cut when both have source to
        spare. Two different sources crossfade at equal power; a join that
        continues one source sample for sample crossfades linearly, which sums
        to the original.
        """
        bus = _zeros(self.n)
        order = sorted(pieces, key=lambda p: (p.start, p.end))
        for i, p in enumerate(order):
            prev = order[i - 1] if i > 0 else None
            nxt = order[i + 1] if i + 1 < len(order) else None
            meets_prev = prev is not None and prev.end == p.start
            meets_next = nxt is not None and nxt.start == p.end
            fade = min(p.fade, len(p.audio))
            half = fade // 2
            e_in = min(p.pre, half)
            e_out = min(p.post, half)
            a = max(p.start - e_in, 0)
            b = min(p.end + e_out, self.n)
            first = p.pre - (p.start - a)
            seg = p.audio[first : first + (b - a)].copy()
            length = len(seg)
            if length <= 0:
                continue
            fin = min(fade, length)
            fout = min(fade, length)
            in_shape = _join_shape(prev, p) if meets_prev else "cosine"
            out_shape = _join_shape(p, nxt) if meets_next else "cosine"
            seg[:fin] *= _curve(fin, in_shape)[:, None]
            seg[length - fout :] *= _curve(fout, out_shape)[::-1][:, None]
            if meets_next and count_crossfades:
                self.crossfade_cuts.add(p.end)
            bus[a : a + length] += seg
        return bus


# ---------------------------------------------------------------- probing


def _probe_audio(path: Path) -> _SourceAudio:
    """The audio facts of one file from one ffprobe call."""
    with safefs.open_arg(path) as arg:
        data = ff.run_ffprobe_json(
            [
                "-show_entries",
                "stream=index,codec_type,start_time,duration,avg_frame_rate,r_frame_rate:format=start_time,duration",
                arg,
            ]
        )
    fmt = data.get("format") or {}
    fmt_start = _num(fmt.get("start_time"), 0.0)
    fmt_dur = _num(fmt.get("duration"), 0.0)
    streams = data.get("streams") or []
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    video_offset = 0.0
    fps: Fraction | None = None
    if video is not None:
        video_offset = max(_num(video.get("start_time"), fmt_start) - fmt_start, 0.0)
        for keyname in ("avg_frame_rate", "r_frame_rate"):
            text = str(video.get(keyname) or "")
            try:
                rate = E.parse_fps(text)
            except ValueError:
                continue
            fps = rate
            break
    if audio is None:
        return _SourceAudio(
            path=path, has_audio=False, duration_s=0.0, video_offset_s=video_offset, fps=fps
        )
    a_start = _num(audio.get("start_time"), fmt_start)
    a_dur = _num(audio.get("duration"), 0.0)
    end = (a_start - fmt_start) + a_dur if a_dur > 0 else fmt_dur
    return _SourceAudio(
        path=path, has_audio=True, duration_s=max(end, 0.0), video_offset_s=video_offset, fps=fps
    )


def _unreachable(first: _Loud, lufs: float, held: float) -> errors.ToolError:
    """The error for a loudness target the true-peak ceiling leaves no room for.

    The suggested values keep :data:`MIN_PEAK_TO_LOUDNESS_DB` between the
    loudness target and the held ceiling.
    """
    ceiling = lufs + MIN_PEAK_TO_LOUDNESS_DB + TRUE_PEAK_MARGIN_DB
    quieter = held - MIN_PEAK_TO_LOUDNESS_DB
    options = [f"audio.master.lufs: {math.floor(quieter * 2) / 2:.1f}"]
    if ceiling <= 0.0:
        options.insert(0, f"audio.master.true_peak_db: {math.ceil(ceiling * 2) / 2:.1f}")
    return errors.ToolError(
        f"the mix cannot reach {lufs:.1f} LUFS under {held:.1f} dBTP "
        f"(the {held + TRUE_PEAK_MARGIN_DB:.1f} dBTP ceiling less {TRUE_PEAK_MARGIN_DB:g} dB for the encode): "
        f"before mastering it measured {first.i:.1f} LUFS with peaks at {first.tp:.1f} dBTP, and each of up to "
        f"{_MASTER_PASSES} limiter passes lost more level than it gained",
        code="master_unreachable",
        fix=" or ".join(options),
        details={
            "measured_i": first.i,
            "measured_tp": first.tp,
            "target_i": lufs,
            "held_tp": held,
        },
    )


def _num(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


# ---------------------------------------------------------------- numpy helpers


def _zeros(n: int) -> FloatArray:
    return np.zeros((n, 2), dtype=np.float32)


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _gain_to_db(gain: float) -> float:
    return 20.0 * math.log10(gain) if gain > 0 else _SILENCE_DB


def _frombuf(data: bytes) -> FloatArray:
    usable = len(data) - len(data) % 8
    arr = np.frombuffer(data[:usable], dtype="<f4").reshape(-1, 2)
    return arr.astype(np.float32)  # a writable copy


def _fit(x: FloatArray, length: int) -> FloatArray:
    """Cut or pad with silence to exactly ``length`` samples."""
    if len(x) == length:
        return x
    if len(x) > length:
        cut: FloatArray = x[:length].copy()
        return cut
    padded: FloatArray = np.concatenate([x, np.zeros((length - len(x), 2), dtype=np.float32)])
    return padded


def _curve(length: int, shape: _Curve) -> FloatArray:
    """A fade-in gain curve of ``length`` samples, from 0 toward 1 (reverse it for a fade-out)."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    x = (np.arange(length, dtype=np.float64) + 0.5) / length
    if shape == "power":
        y = np.sin(0.5 * np.pi * x)
    elif shape == "linear":
        y = x
    else:
        y = 0.5 - 0.5 * np.cos(np.pi * x)
    return y.astype(np.float32)


def _cubic_fill(v: npt.NDArray[np.float64], start: int, end: int) -> int:
    """Replace ``v[start:end]`` with a cubic through 3 samples on each flank where it reaches further. 1 when changed."""
    if start < 3 or end + 3 > len(v) or end <= start:
        return 0
    crest = v[start:end]
    sign = 1.0 if float(crest.mean()) >= 0 else -1.0
    t = np.r_[np.arange(start - 3, start), np.arange(end, end + 3)].astype(np.float64)
    center = (start + end - 1) / 2.0
    coeffs = np.polyfit(t - center, v[t.astype(np.int64)] * sign, 3)
    fill = np.polyval(coeffs, np.arange(start, end, dtype=np.float64) - center)
    v[start:end] = sign * np.maximum(fill, np.abs(crest))
    return 1


def _align_run(v: npt.NDArray[np.float64], start: int, length: int, reach: int = 3) -> int:
    """Start of the ``length`` samples within ``reach`` of ``start`` that sit highest in magnitude.

    A flat top is the highest stretch of its crest, so the window with the
    largest summed magnitude is the run itself. Ties go to the nearest start.
    """
    if length <= 0 or len(v) < length:
        return start
    best, best_sum = start, -1.0
    for d in sorted(range(-reach, reach + 1), key=abs):
        s = start + d
        if s < 0 or s + length > len(v):
            continue
        total = float(np.abs(v[s : s + length]).sum())
        if total > best_sum + 1e-12:
            best, best_sum = s, total
    return best


def _join_shape(left: _Piece | None, right: _Piece | None) -> _Curve:
    """Linear for a join that continues one source exactly, equal power otherwise."""
    if left is None or right is None or left.key is None or right.key is None:
        return "power"
    same = left.key[0] == right.key[0] and abs(left.key[2] - right.key[1]) <= 1
    return "linear" if same else "power"


def _join(parts: list[FloatArray], overlap: int) -> FloatArray:
    """Concatenate pieces with a short linear crossfade between each pair.

    Each join overlaps the pieces by ``overlap`` samples, so the result is
    that much shorter per join; the caller fits it to the segment's length.
    """
    if not parts:
        return np.zeros((0, 2), dtype=np.float32)
    out = parts[0]
    for nxt in parts[1:]:
        k = min(overlap, len(out), len(nxt))
        if k <= 0:
            out = np.concatenate([out, nxt])
            continue
        ramp = _curve(k, "linear")[:, None]
        mid = (out[-k:] * (1.0 - ramp) + nxt[:k] * ramp).astype(np.float32)
        out = np.concatenate([out[:-k], mid, nxt[k:]])
    return out.astype(np.float32)


def _loop(whole: FloatArray, start: int, length: int, seam: int) -> FloatArray:
    """``length`` samples of a file played from ``start`` and then repeated from its beginning.

    The period is the file's length, so the track's beats repeat at that
    period as :func:`cutscene.core.edl.timeline_beats` expects. Every seam
    gets a fade out and back in of ``seam`` samples so a file whose ends do
    not meet does not click.
    """
    period = len(whole)
    out = np.zeros((length, 2), dtype=np.float32)
    if period == 0 or length <= 0:
        return out
    k = min(seam, period // 4)
    tail = whole.copy()
    repeat = whole.copy()
    if k > 0:
        tail[period - k :] *= _curve(k, "cosine")[::-1][:, None]
        repeat[period - k :] *= _curve(k, "cosine")[::-1][:, None]
        repeat[:k] *= _curve(k, "cosine")[:, None]
    pos = 0
    block = tail[start % period :]
    while pos < length:
        take = min(len(block), length - pos)
        out[pos : pos + take] = block[:take]
        pos += take
        block = repeat
    return out


def _noise_floor_db(mono: FloatArray) -> float:
    """Level of the quietest tenth of 20 ms frames, clamped to afftdn's range of -80 to -20 dB."""
    frame = int(SAMPLE_RATE * _VAD_FRAME_S)
    count = len(mono) // frame
    if count == 0:
        return -50.0
    energy = (mono[: count * frame].astype(np.float64).reshape(count, frame) ** 2).mean(axis=1)
    nonzero = energy[energy > 0]
    if len(nonzero) == 0:
        return -80.0
    floor = 10.0 * math.log10(float(np.percentile(nonzero, 10)))
    return min(max(floor, -80.0), -20.0)


def _gated_rms_db(x: FloatArray) -> float | None:
    """RMS level of the 20 ms frames above -70 dBFS, or ``None`` when there are none."""
    mono = x.astype(np.float64).mean(axis=1) if x.ndim == 2 else x.astype(np.float64)
    frame = int(SAMPLE_RATE * _VAD_FRAME_S)
    count = len(mono) // frame
    if count == 0:
        energy = np.array([float(np.mean(mono**2))]) if len(mono) else np.zeros(0)
    else:
        energy = (mono[: count * frame].reshape(count, frame) ** 2).mean(axis=1)
    live = energy[energy > 1e-7]
    if len(live) == 0:
        return None
    return 10.0 * math.log10(float(live.mean()))


def _frame_db(x: FloatArray) -> npt.NDArray[np.float64]:
    return np.asarray(10.0 * np.log10(np.maximum(_frame_energy(x), 1e-12)), dtype=np.float64)


def _speech_regions(
    voice: FloatArray, spans: Sequence[tuple[int, int]]
) -> tuple[list[tuple[int, int]], float]:
    """Active speech on the voice bus as sample ranges, and the gate level in dBFS.

    A 20 ms frame is active when it is louder than the largest of: 12 dB
    over the quietest tenth of the frames inside the voice's spans, 45 dB
    under the loudest frame, and -65 dBFS. Gaps under 300 ms are bridged and
    regions under 60 ms are dropped.
    """
    frame = int(SAMPLE_RATE * _VAD_FRAME_S)
    db = _frame_db(voice)
    count = len(db)
    if count == 0:
        return [], 0.0
    inside = np.zeros(count, dtype=bool)
    for a, b in spans or [(0, len(voice))]:
        inside[a // frame : max(b // frame, a // frame + 1)] = True
    if not inside.any():
        return [], 0.0
    floor = float(np.percentile(db[inside], 10))
    loudest = float(np.max(db[inside]))
    gate = max(floor + 12.0, loudest - 45.0, -65.0)
    active = (db > gate) & inside
    regions: list[list[int]] = []
    hold = round(_VAD_HOLD_S / _VAD_FRAME_S)
    for i in np.flatnonzero(active):
        if regions and i - regions[-1][1] <= hold:
            regions[-1][1] = int(i) + 1
        else:
            regions.append([int(i), int(i) + 1])
    min_frames = round(_VAD_MIN_S / _VAD_FRAME_S)
    kept = [(a * frame, b * frame) for a, b in regions if b - a >= min_frames]
    return kept, gate


def _frame_energy(x: FloatArray) -> npt.NDArray[np.float64]:
    """Mean energy of every 20 ms frame, over both channels."""
    frame = int(SAMPLE_RATE * _VAD_FRAME_S)
    count = len(x) // frame
    energy = (
        (x[: count * frame].astype(np.float64) ** 2).reshape(count, frame, -1).mean(axis=(1, 2))
    )
    return np.asarray(energy, dtype=np.float64)


def _merge_regions(regions: Sequence[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Join regions whose gap is under ``gap`` samples."""
    merged: list[list[int]] = []
    for a, b in sorted(regions):
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _hops_in(words: Sequence[tuple[int, int]], a: int, b: int, hop: int, count: int) -> list[int]:
    """Indices of the short-term windows whose center falls inside a word region within ``[a, b)``."""
    hops: set[int] = set()
    for wa, wb in words:
        if wb <= a or wa >= b:
            continue
        first = -(-wa // hop)
        last = (wb - 1) // hop
        hops.update(h for h in range(first, last + 1) if 0 <= h < count)
    return sorted(hops)


def _short_term_db(mono: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """RMS in dBFS of the 400 ms window centered on every 100 ms, cut at the ends of the signal."""
    n = len(mono)
    if n == 0:
        return np.zeros(0)
    hop = _ST_HOP_S * SAMPLE_RATE
    half = _ST_WINDOW_S * SAMPLE_RATE / 2.0
    count = int(math.floor((n - 1) / hop)) + 1
    centers = np.arange(count) * hop
    lo = np.clip(np.round(centers - half).astype(np.int64), 0, n)
    hi = np.minimum(np.maximum(np.clip(np.round(centers + half).astype(np.int64), 0, n), lo + 1), n)
    sq = np.concatenate(([0.0], np.cumsum(mono**2)))
    power = (sq[hi] - sq[lo]) / np.maximum(hi - lo, 1)
    with np.errstate(divide="ignore"):
        return np.asarray(
            np.where(power > 1e-20, 10.0 * np.log10(np.maximum(power, 1e-30)), -np.inf)
        )


def _unit_speed(seg: E.ClipSegment) -> bool:
    if not isinstance(seg.speed, (int, float)) or seg.speed != 1.0:
        return False
    return seg.duration is None or abs(seg.duration - (seg.out - seg.in_)) < 1e-9


def _atempo_factors(speed: float) -> list[float]:
    """Factors from 0.5 to 2 whose product is ``speed``, the range where atempo sounds best."""
    factors: list[float] = []
    rest = speed
    while rest > 2.0:
        factors.append(2.0)
        rest /= 2.0
    while rest < 0.5:
        factors.append(0.5)
        rest /= 0.5
    factors.append(rest)
    return factors


def _timeout(samples: int) -> float:
    return 120.0 + 20.0 * samples / SAMPLE_RATE


def _parse_loudnorm(stderr: str) -> _Loud:
    """The JSON block loudnorm prints at the end of a run."""
    end = stderr.rfind("}")
    start = stderr.rfind("{", 0, end)
    if start < 0 or end < 0:
        raise errors.ToolError(
            "loudnorm printed no measurement", code="ffmpeg_failed", details={"filter": "loudnorm"}
        )
    data = json.loads(stderr[start : end + 1])

    def num(name: str) -> float:
        text = str(data.get(name, "nan")).strip()
        try:
            return float(text)
        except ValueError:
            return math.nan

    out_tp = num("output_tp")
    out_i = num("output_i")
    return _Loud(
        i=num("input_i"),
        tp=num("input_tp"),
        lra=num("input_lra"),
        thresh=num("input_thresh"),
        offset=num("target_offset") if math.isfinite(num("target_offset")) else 0.0,
        normalization=str(data.get("normalization_type", "")),
        out_i=out_i if math.isfinite(out_i) else None,
        out_tp=out_tp if math.isfinite(out_tp) else None,
    )


# ---------------------------------------------------------------- WAV files


def _wav_f32(x: FloatArray) -> bytes:
    """A 32-bit float WAV (format 3, with a fact chunk) at 48 kHz with ``x.shape[1]`` channels."""
    data = np.ascontiguousarray(x, dtype="<f4").tobytes()
    channels = x.shape[1]
    header = b"RIFF" + struct.pack("<I", 4 + 26 + 12 + 8 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack(
        "<IHHIIHHH", 18, 3, channels, SAMPLE_RATE, SAMPLE_RATE * channels * 4, channels * 4, 32, 0
    )
    header += b"fact" + struct.pack("<II", 4, x.shape[0])
    header += b"data" + struct.pack("<I", len(data))
    return header + data


def _wav_s24(x: FloatArray) -> bytes:
    """24-bit PCM stereo WAV at 48 kHz. Samples are rounded, not dithered."""
    scaled = np.clip(np.round(x.astype(np.float64) * 8388607.0), -8388608, 8388607).astype("<i4")
    raw = scaled.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3]
    data = np.ascontiguousarray(raw).tobytes()
    channels = x.shape[1]
    header = b"RIFF" + struct.pack("<I", 4 + 24 + 8 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, channels, SAMPLE_RATE, SAMPLE_RATE * channels * 3, channels * 3, 24
    )
    header += b"data" + struct.pack("<I", len(data))
    return header + data

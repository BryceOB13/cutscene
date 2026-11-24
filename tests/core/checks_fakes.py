"""Stand-ins for the modules the checks call, and a small renderer for the check tests.

The check tests run against the real probe, loudness, transcribe, text,
looks, provenance and render modules when those are in the build. When one is
not, the fixture in each test file patches the seam in
``cutscene.core.checks.base`` with the stand-in here. Each stand-in measures
what its contract says with ffmpeg and numpy, simply, so the checks see real
numbers either way.

``make_render`` writes an output folder the way a cutscene render lays it
out (the mp4, receipt.json, provenance.csv, edl.json and stems/) from the
generated test set, with plain ffmpeg, so the receipt-side checks can be
tested on folders whose faults the test controls.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cutscene.config import Config
from cutscene.core import edl as edlmod
from cutscene.core import ffmpeg as ff
from cutscene.core.checks import base
from cutscene.errors import InvalidInput, ToolError
from cutscene.schemas.audio import ClippingReport, LoudnessReport
from cutscene.schemas.media import AudioInfo, MediaInfo, VideoInfo
from cutscene.schemas.pack import PackCaptions
from cutscene.schemas.render import (
    EncodeSettings,
    FfmpegBuild,
    FrameRef,
    PlannedRendition,
    PlannedSegment,
    ProvenanceRow,
    Receipt,
    RenderPlan,
    RenditionOutput,
    SourceReceipt,
    StemOutput,
    Verification,
)
from cutscene.schemas.transcript import TimelineWord, Transcript, TranscriptSegment, Word

# ---------------------------------------------------------------- probe


def _rate(text: str | None) -> str | None:
    if not text or text in ("0/0", "0/1"):
        return None
    num, _, den = text.partition("/")
    r = Fraction(int(num), int(den or "1"))
    return f"{r.numerator}/{r.denominator}"


def probe_file(path: Path) -> MediaInfo:
    try:
        data = ff.run_ffprobe_json(["-show_streams", "-show_format", str(path)])
    except ToolError as exc:
        # The real probe reports a file ffprobe cannot read as not_media.
        raise InvalidInput(
            f"{path.name} is not a media file ffprobe can read",
            code="not_media",
            fix="pass video files",
        ) from exc
    fmt = data.get("format", {})
    video = audio = None
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and video is None:
            rot = 0
            for sd in st.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(sd["rotation"]) % 360
            w, h = int(st["width"]), int(st["height"])
            dw, dh = (h, w) if rot in (90, 270) else (w, h)
            nb = st.get("nb_frames")
            video = VideoInfo(
                codec=st.get("codec_name", ""),
                pix_fmt=st.get("pix_fmt"),
                stored_width=w,
                stored_height=h,
                width=dw,
                height=dh,
                rotation=rot,  # type: ignore[arg-type]
                fps=_rate(st.get("avg_frame_rate")),
                frames=int(nb) if nb and str(nb).isdigit() else None,
                color_primaries=st.get("color_primaries"),
                color_transfer=st.get("color_transfer"),
                color_matrix=st.get("color_space"),
                color_range=st.get("color_range"),
            )
        if st.get("codec_type") == "audio" and audio is None:
            audio = AudioInfo(
                codec=st.get("codec_name", ""),
                sample_rate=int(st.get("sample_rate", 0)),
                channels=int(st.get("channels", 0)),
                channel_layout=st.get("channel_layout"),
            )
    dur = fmt.get("duration")
    return MediaInfo(
        path=str(path),
        kind="video" if video else "audio",
        size_bytes=path.stat().st_size,
        container=fmt.get("format_name", ""),
        duration_s=float(dur) if dur else None,
        video=video,
        audio=audio,
    )


def file_fingerprint(path: Path, config: Config | None = None) -> tuple[str, str]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), "full"


# ---------------------------------------------------------------- loudness


def measure_loudness(path: Path) -> LoudnessReport:
    res = ff.run_ffmpeg(
        [
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        quiet=False,
    )
    tail = res.stderr[res.stderr.rfind("Summary:") :]

    def num(pattern: str) -> float | None:
        m = re.search(pattern, tail)
        if not m or m.group(1) in ("-inf", "inf", "nan"):
            return None
        return float(m.group(1))

    samples = decode_mono(path)
    silent = bool(samples.size and not np.any(samples))
    peak = float(np.abs(samples).max()) if samples.size else 0.0
    return LoudnessReport(
        path=str(path),
        duration_s=samples.size / 48000.0,
        integrated_lufs=None if silent else num(r"I:\s+(-?[0-9.]+|-inf)\s+LUFS"),
        loudness_range_lu=None if silent else num(r"LRA:\s+(-?[0-9.]+)\s+LU"),
        true_peak_db=None if silent else num(r"Peak:\s+(-?[0-9.]+|-inf)\s+dBFS"),
        sample_peak_db=None if silent or peak <= 0 else 20 * np.log10(peak),
        digital_silence=silent,
    )


def _decode_s16(path: Path) -> np.ndarray:
    res = ff.run_ffmpeg(
        ["-i", str(path), "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-f", "s16le", "-"]
    )
    return np.frombuffer(res.stdout, dtype=np.int16).reshape(-1, 2)


def detect_clipping(path: Path, *, min_run: int = 3) -> ClippingReport:
    data = _decode_s16(path)
    full = int(np.sum(np.abs(data.astype(np.int32)) >= 32767))
    tops, longest, worst = 0, 0, None
    for ch in range(data.shape[1]):
        x = data[:, ch].astype(np.int32)
        i = 0
        n = x.size
        while i < n:
            j = i
            while j + 1 < n and x[j + 1] == x[i]:
                j += 1
            run = j - i + 1
            v = abs(int(x[i]))
            if run >= min_run and 1000 <= v < 32767:
                before = abs(int(x[i - 1])) if i > 0 else 0
                after = abs(int(x[j + 1])) if j + 1 < n else 0
                if before < v and after < v:
                    tops += 1
                    if run > longest:
                        longest, worst = run, i / 48000.0
            i = j + 1
    return ClippingReport(
        path=str(path),
        full_scale_samples=full,
        flat_tops=tops,
        longest_flat_top=longest,
        worst_at_s=worst,
        clipped=bool(full or tops),
    )


def decode_mono(path: Path, *, sample_rate: int = 48000) -> np.ndarray:
    res = ff.run_ffmpeg(
        ["-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    )
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _frame_db(samples: np.ndarray, sr: int, frame_s: float) -> np.ndarray:
    n = int(round(sr * frame_s))
    count = samples.size // n
    if count == 0:
        return np.zeros(0)
    frames = samples[: count * n].astype(np.float64).reshape(count, n)
    rms = np.sqrt((frames**2).mean(axis=1))
    with np.errstate(divide="ignore"):
        return 20 * np.log10(rms)


def speech_regions(
    samples: np.ndarray, sample_rate: int, *, floor_db: float | None = None
) -> list[tuple[float, float]]:
    db = _frame_db(samples, sample_rate, 0.02)
    if db.size == 0:
        return []
    finite = np.where(np.isfinite(db), db, -120.0)
    floor = float(np.percentile(finite, 10)) + 12.0 if floor_db is None else floor_db
    on = finite > max(floor, -70.0)
    regions: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            regions.append((start * 0.02, i * 0.02))
            start = None
    if start is not None:
        regions.append((start * 0.02, on.size * 0.02))
    return regions


def short_term_rms(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    half, hop = int(0.2 * sample_rate), int(0.1 * sample_rate)
    out = []
    for center in range(0, max(samples.size, 1), hop):
        seg = samples[max(center - half, 0) : center + half].astype(np.float64)
        rms = float(np.sqrt((seg**2).mean())) if seg.size else 0.0
        out.append(20 * np.log10(rms) if rms > 0 else -np.inf)
    return np.array(out)


def high_band_energy(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    spec = np.fft.rfft(samples.astype(np.float64))
    freqs = np.fft.rfftfreq(samples.size, 1.0 / sample_rate)
    spec[freqs < 6000.0] = 0
    high = np.fft.irfft(spec, n=samples.size)
    return _frame_db(high, sample_rate, 0.005)


# ---------------------------------------------------------------- transcripts, text, looks


def _fixture_for(path: Path) -> dict[str, Any] | None:
    for folder in [path.parent, *path.parents]:
        for fx in sorted(folder.glob("fixtures/*.words.json")):
            data = json.loads(fx.read_text())
            names = [data.get("source", ""), *data.get("also_matches", [])]
            rel = path.relative_to(folder).as_posix() if folder in path.parents else path.name
            if rel in names:
                return data
    return None


def cached_transcript(path: Path, config: Config) -> Transcript | None:
    return None


def transcribe_file(path: Path, *, config: Config) -> Transcript:
    from cutscene.errors import NotFound

    data = _fixture_for(path)
    if data is None:
        raise NotFound(f"no transcript fixture for {path.name}")
    segs = [
        TranscriptSegment(
            id=s["id"],
            start=s["start"],
            end=s["end"],
            text=s["text"],
            words=[Word(word=w["word"], start=w["start"], end=w["end"]) for w in s["words"]],
        )
        for s in data["segments"]
    ]
    return Transcript(
        source=str(path), engine="fixture", duration_s=7.3, timing="energy_gate", segments=segs
    )


def timeline_words(
    edl: edlmod.Edl, transcripts: Mapping[str, Transcript], lay: edlmod.Layout
) -> list[TimelineWord]:
    out = []
    for seg, span in zip(edl.video, lay.spans, strict=True):
        if seg.kind != "clip" or edlmod.clip_audio_bus(seg) != "voice":
            continue
        tr = transcripts.get(seg.source)
        if tr is None:
            continue
        for w in tr.all_words():
            if w.end <= seg.in_ or w.start >= seg.out:
                continue
            a = edlmod.source_to_output(seg, span.start_s, max(w.start, seg.in_))
            b = edlmod.source_to_output(seg, span.start_s, min(w.end, seg.out - 1e-6))
            if a is None or b is None:
                continue
            out.append(
                TimelineWord(
                    word=w.word,
                    shown=w.shown,
                    start=a,
                    end=b,
                    segment=seg.id,
                    source=seg.source,
                    source_start=w.start,
                    source_end=w.end,
                    clipped=w.start < seg.in_ or w.end > seg.out,
                )
            )
    return out


def wrap_lines(text: str, max_chars: int, max_lines: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def resolve_style(ref: str | None, pack: Any) -> PackCaptions:
    return pack.pack.captions if pack is not None else PackCaptions()


def lab_patch(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float]:
    x, y, w, h = box
    patch = image[y : y + h, x : x + w, :3].astype(np.float64) / 255.0
    lin = np.where(patch <= 0.04045, patch / 12.92, ((patch + 0.055) / 1.055) ** 2.4)
    r, g, b = lin.reshape(-1, 3).mean(axis=0)
    xx = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    yy = 0.2126 * r + 0.7152 * g + 0.0722 * b
    zz = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    return (116 * f(yy) - 16, 500 * (f(xx) - f(yy)), 200 * (f(yy) - f(zz)))


def delta_e2000(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    # A plain Euclidean Lab distance is enough for the stand-in's ordering tests.
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True))))


def read_provenance(path: Path, *, rendition: str | None = None) -> list[ProvenanceRow]:
    rows = []
    with path.open(newline="") as fh:
        for rec in csv.DictReader(fh):
            if rendition is not None and rec["rendition"] != rendition:
                continue
            ids = rec["source_id"].split("+")
            frames = rec["source_frame"].split("+")
            rows.append(
                ProvenanceRow(
                    out_frame=int(rec["out_frame"]),
                    rendition=rec["rendition"],
                    kind=rec["kind"],  # type: ignore[arg-type]
                    sources=[
                        FrameRef(source_id=i, frame=int(f))
                        for i, f in zip(ids, frames, strict=True)
                    ],
                    transform_id=rec["transform_id"],
                )
            )
    return rows


# ---------------------------------------------------------------- seams

STANDINS: dict[str, tuple[str, Callable[..., Any]]] = {
    "probe_file": ("cutscene.core.probe", probe_file),
    "file_fingerprint": ("cutscene.core.probe", file_fingerprint),
    "measure_loudness": ("cutscene.core.loudness", measure_loudness),
    "detect_clipping": ("cutscene.core.loudness", detect_clipping),
    "decode_mono": ("cutscene.core.loudness", decode_mono),
    "speech_regions": ("cutscene.core.loudness", speech_regions),
    "short_term_rms": ("cutscene.core.loudness", short_term_rms),
    "high_band_energy": ("cutscene.core.loudness", high_band_energy),
    "cached_transcript": ("cutscene.core.transcribe", cached_transcript),
    "transcribe_file": ("cutscene.core.transcribe", transcribe_file),
    "timeline_words": ("cutscene.core.transcribe", timeline_words),
    "wrap_lines": ("cutscene.core.text", wrap_lines),
    "resolve_style": ("cutscene.core.text", resolve_style),
    "lab_patch": ("cutscene.core.looks", lab_patch),
    "delta_e2000": ("cutscene.core.looks", delta_e2000),
    "read_provenance": ("cutscene.core.provenance", read_provenance),
}


def _available(module: str, attr: str) -> bool:
    try:
        return callable(getattr(base._module(module), attr, None))
    except Exception:
        return False


def install(monkeypatch: pytest.MonkeyPatch, *, force: Sequence[str] = ()) -> list[str]:
    """Patch every seam whose module is not in the build (and every name in ``force``) with its stand-in.

    Setting ``CUTSCENE_TEST_CHECK_STANDINS=1`` patches every seam, which runs
    the check tests against the stand-ins alone. Returns the names patched.
    """
    base.clear_memos()
    patched = []
    every = os.environ.get("CUTSCENE_TEST_CHECK_STANDINS") == "1"
    for name, (module, fn) in STANDINS.items():
        if every or name in force or not _available(module, name):
            if name == "transcribe_file":
                monkeypatch.setattr(
                    base, name, lambda path, config: transcribe_file(path, config=config)
                )
            else:
                monkeypatch.setattr(base, name, fn)
            patched.append(name)
    return patched


# ---------------------------------------------------------------- a small renderer


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_args(*, faststart: bool = True) -> list[str]:
    args = [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
    ]
    if faststart:
        args += ["-movflags", "+faststart"]
    return args


def loudness_gain_db(path: Path, target: float = -14.0) -> float:
    rep = measure_loudness(path)
    assert rep.integrated_lufs is not None
    return target - rep.integrated_lufs


def talk_edl(
    segments: Sequence[tuple[float, float]] = ((0.267, 1.3), (1.8, 2.867)),
    *,
    captions: Sequence[tuple[float, float, str]] | None = None,
    music: bool = True,
    pack: str | None = None,
) -> dict[str, Any]:
    """An edit of the generated talk clip at its own size, 180x320 at 30 fps."""
    doc: dict[str, Any] = {
        "schema": "edl/1",
        "title": "Checks test",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "renditions": [{"id": "9x16", "width": 180, "height": 320}],
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [
            {"id": f"v{i + 1}", "kind": "clip", "source": "talk", "in": a, "out": b}
            for i, (a, b) in enumerate(segments)
        ],
    }
    if pack:
        doc["pack"] = pack
    if captions:
        doc["captions"] = {"cues": [{"from": a, "to": b, "text": t} for a, b, t in captions]}
    if music:
        doc["audio"] = {"music": {"file": "audio/music.wav", "in": 0.0, "gain_db": -20}}
    return doc


def make_render(
    out_dir: Path,
    synth_root: Path,
    doc: Mapping[str, Any],
    *,
    music_db: float = -30.0,
    click_at_cut: bool = False,
    faststart: bool = True,
) -> Path:
    """Render ``doc`` (clips of one source at its own size) into ``out_dir`` the way cutscene lays a render out."""
    edl = edlmod.load_edl(dict(doc))
    lay = edlmod.layout(edl)
    fps = lay.fps
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = out_dir / "stems"
    stems.mkdir(exist_ok=True)
    work = out_dir / ".work"
    work.mkdir(exist_ok=True)
    rows: list[ProvenanceRow] = []
    planned: list[PlannedSegment] = []
    parts: list[Path] = []
    voice_parts: list[Path] = []
    src_paths = {sid: synth_root / s.path for sid, s in edl.sources.items()}
    src_frames = {sid: ff.count_frames(p) for sid, p in src_paths.items()}
    for seg, span in zip(edl.video, lay.spans, strict=True):
        assert seg.kind == "clip"
        sfps = Fraction(30)
        fmap = edlmod.frame_map(
            seg,
            out_frames=span.frames,
            timeline_fps=fps,
            source_fps=sfps,
            source_frames=src_frames[seg.source],
        )
        first, last = fmap[0], fmap[-1]
        part = work / f"{seg.id}.mkv"
        ff.run_ffmpeg(
            [
                "-i",
                str(src_paths[seg.source]),
                "-vf",
                f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS",
                "-an",
                "-c:v",
                "ffv1",
                str(part),
            ]
        )
        parts.append(part)
        vpart = work / f"{seg.id}.wav"
        ff.run_ffmpeg(
            [
                "-i",
                str(src_paths[seg.source]),
                "-af",
                f"atrim=start={first / sfps:.6f}:duration={span.frames / fps:.6f},asetpts=PTS-STARTPTS,"
                f"apad=whole_dur={span.frames / fps:.6f}",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(vpart),
            ]
        )
        voice_parts.append(vpart)
        for i, k in enumerate(fmap):
            rows.append(
                ProvenanceRow(
                    out_frame=span.start_frame + i,
                    rendition="9x16",
                    kind="clip",
                    sources=[FrameRef(source_id=seg.source, frame=k)],
                    transform_id="t0000000",
                )
            )
        planned.append(
            PlannedSegment(
                index=span.index,
                id=seg.id,
                kind="clip",
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                start_s=span.start_s,
                end_s=span.end_s,
                source_id=seg.source,
                source_fps="30/1",
                source_in_frame=first,
                source_out_frame=last + 1,
                audio_bus="voice",
            )
        )
    total_s = lay.duration_s
    concat = work / "list.txt"
    concat.write_text("".join(f"file '{p.name}'\n" for p in parts))
    video_only = work / "video.mkv"
    ff.run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(video_only)])
    vlist = work / "voice.txt"
    vlist.write_text("".join(f"file '{p.name}'\n" for p in voice_parts))
    voice = stems / "voice.wav"
    ff.run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(vlist), "-c:a", "pcm_s16le", str(voice)])
    music = stems / "music.wav"
    ff.run_ffmpeg(
        [
            "-i",
            str(synth_root / "audio/music.wav"),
            "-af",
            f"volume={music_db}dB,atrim=duration={total_s:.6f},apad=whole_dur={total_s:.6f}",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(music),
        ]
    )
    raw_mix = work / "raw_mix.wav"
    mix_inputs = ["-i", str(voice), "-i", str(music)]
    graph = "[0:a][1:a]amix=inputs=2:normalize=0"
    if click_at_cut:
        cut = lay.cut_times[1]
        graph += (
            f",aeval='val(ch)+if(between(t,{cut - 0.0005:.4f},{cut + 0.0005:.4f}),0.8,0)':c=same"
        )
    ff.run_ffmpeg([*mix_inputs, "-filter_complex", graph, "-c:a", "pcm_s16le", str(raw_mix)])
    gain = loudness_gain_db(raw_mix)
    mix = stems / "mix.wav"
    ff.run_ffmpeg(
        ["-i", str(raw_mix), "-af", f"volume={gain:.2f}dB", "-c:a", "pcm_s16le", str(mix)]
    )
    final = out_dir / "checks_test_9x16.mp4"
    ff.run_ffmpeg(
        [
            "-i",
            str(video_only),
            "-i",
            str(mix),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-r",
            "30",
            *encode_args(faststart=faststart),
            "-shortest",
            str(final),
        ]
    )
    frames = ff.count_frames(final)
    with (out_dir / "provenance.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["out_frame", "rendition", "kind", "source_id", "source_frame", "transform_id"]
        )
        for r in rows:
            writer.writerow(
                [r.out_frame, r.rendition, r.kind, r.source_id, r.source_frame, r.transform_id]
            )
    (out_dir / "edl.json").write_text(edl.to_json())
    plan = RenderPlan(
        edl_sha256=edlmod.edl_sha256(edl),
        draft=False,
        scale=1.0,
        fps="30/1",
        total_frames=lay.total_frames,
        duration_s=total_s,
        cut_frames=list(lay.cut_frames),
        segments=planned,
        renditions=[
            PlannedRendition(
                id="9x16", width=180, height=320, reframe="keep_crop_center", path=final.name
            )
        ],
    )
    stem_list = [
        StemOutput(bus=bus, path=f"stems/{bus}.wav", duration_s=total_s)  # type: ignore[arg-type]
        for bus in ("voice", "music", "mix")
    ]
    receipt = Receipt(
        cutscene_version="0.1.0.dev0",
        created_utc="2026-11-24T00:00:00Z",
        draft=False,
        edl_sha256=plan.edl_sha256,
        ffmpeg=FfmpegBuild(
            version=ff.capabilities().version or "unknown", configuration_sha256="0" * 64
        ),
        encode=EncodeSettings(preset="ultrafast", crf=18, threads=4),
        plan=plan,
        sources=[
            SourceReceipt(
                id=sid,
                path=edl.sources[sid].path,
                sha256=_sha(p),
                fps="30/1",
                frames=src_frames[sid],
            )
            for sid, p in src_paths.items()
        ],
        outputs=[
            RenditionOutput(
                rendition="9x16",
                path=final.name,
                sha256=_sha(final),
                size_bytes=final.stat().st_size,
                width=180,
                height=320,
                fps="30/1",
                frames=frames,
                duration_s=frames / 30.0,
                framemd5_sha256="0" * 64,
            )
        ],
        stems=stem_list,
        provenance="provenance.csv",
        provenance_rows=len(rows),
        verified=Verification(decoded=True, frames_match_provenance=True, duration_delta_frames=0),
    )
    (out_dir / "receipt.json").write_text(receipt.to_json())
    shutil.rmtree(work)
    return out_dir


def source_reference_frame(synth_root: Path) -> Callable[..., np.ndarray]:
    """A ``reference_frame`` for ``make_render`` folders: the listed source frame at the rendered size."""

    def ref(
        receipt: Receipt, rendition: str, out_frame: int, *, config: Config, source_frame: int
    ) -> np.ndarray:
        out = next(o for o in receipt.outputs if o.rendition == rendition)
        frames = ff.decode_raw(
            synth_root / "clips/talk.mp4",
            out.width,
            out.height,
            start_frame=source_frame,
            max_frames=1,
        )
        return np.frombuffer(frames.frames[0], dtype=np.uint8).reshape(out.height, out.width, 3)

    return ref

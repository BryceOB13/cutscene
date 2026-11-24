"""Read every rendered file back and compare it with what the render meant to write.

Each output is probed and fully decoded. Its decoded frame count must equal
its provenance rows and the plan's frame count, its size must be the planned
size, and its audio must be as long as its video within one frame. Its
loudness and true peak are measured on the encoded file (M3's
``measure_loudness``). :func:`verify_outputs` returns what it found and the
list of disagreements; the renderer raises ``Contradiction`` when that list is
not empty.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.core import _files
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.render import _seams
from cutscene.errors import CutsceneError
from cutscene.schemas.render import PlannedRendition, RenditionOutput, Verification

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = ["decoded_digest", "file_sha256", "stream_facts", "verify_outputs"]


def file_sha256(path: Path, *, config: Config | None = None) -> str:
    """sha256 of a file, read in 1 MB blocks; through the read roots when ``config`` is given."""
    return _files.sha256_of(Path(path), config=config)


def stream_facts(path: ff.Arg) -> dict[str, Any]:
    """Width, height, frame rate and the video and audio stream durations of a rendered file.

    The file is read by descriptor (:func:`cutscene.core.ffmpeg.opened`).
    """
    with ff.opened(path) as arg:
        data = ff.run_ffprobe_json(
            [
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,duration,sample_rate,channels",
                arg,
            ]
        )
    facts: dict[str, Any] = {}
    for stream in data.get("streams") or []:
        kind = stream.get("codec_type")
        if kind == "video" and "video" not in facts:
            facts["video"] = stream
        elif kind == "audio" and "audio" not in facts:
            facts["audio"] = stream
    return facts


def decoded_digest(path: ff.Arg) -> tuple[int, str]:
    """Decode every frame once: the frame count and the value ``ff.framemd5_sha256`` gives.

    One decode serves both numbers; the count is the number of frames the
    decoder produced, which is what ``ff.count_frames`` reports.
    """
    digests = ff.framemd5(path)
    h = hashlib.sha256()
    for d in digests:
        h.update(f"{d.pts},{d.size},{d.md5}\n".encode())
    return len(digests), h.hexdigest()


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def verify_outputs(
    outputs: Sequence[tuple[PlannedRendition, Path]],
    *,
    total_frames: int,
    fps: Fraction,
    provenance_rows: Mapping[str, int],
    config: Config,
    expect_audio: bool = True,
) -> tuple[list[RenditionOutput], Verification, list[str]]:
    """Probe, decode and measure every output. Returns the readback, the summary and the problems found."""
    problems: list[str] = []
    files: list[RenditionOutput] = []
    decoded_all = True
    frames_match = True
    audio_ok = True
    worst_delta = 0
    frame_s = float(1 / fps)
    for planned, path in outputs:
        label = f"{planned.id} ({path.name})"
        frames = 0
        md5 = ""
        width = height = 0
        lufs = peak = None
        rate = e.format_fps(fps)
        stack_arg: ff.FileArg | None = None
        try:
            source = stack_arg = config.open_arg(path)
            facts = stream_facts(source)
            video = facts.get("video")
            if video is None:
                raise ff.FFmpegError("ffprobe", [str(path)], 0, "no video stream", 0.0)
            width = int(video.get("width") or 0)
            height = int(video.get("height") or 0)
            avg = str(video.get("avg_frame_rate") or "")
            if "/" in avg and not avg.startswith("0/"):
                rate = e.format_fps(Fraction(avg))
            frames, md5 = decoded_digest(source)
            audio = facts.get("audio")
            if expect_audio:
                if audio is None:
                    audio_ok = False
                    problems.append(f"{label} has no audio stream")
                else:
                    a_dur = _float(audio.get("duration"))
                    v_dur = frames * frame_s
                    if a_dur is None or abs(a_dur - v_dur) > frame_s + 1e-6:
                        audio_ok = False
                        problems.append(
                            f"{label} audio lasts {a_dur} s and video {v_dur:.4f} s, more than one frame apart"
                        )
                    else:
                        loud = _seams.measure_loudness(source)
                        lufs, peak = loud.integrated_lufs, loud.true_peak_db
        except (CutsceneError, OSError) as exc:
            decoded_all = False
            problems.append(f"{label} did not decode: {getattr(exc, 'message', str(exc))}")
        finally:
            if stack_arg is not None:
                stack_arg.close()
        if (width, height) != (planned.width, planned.height) and width:
            problems.append(
                f"{label} decodes at {width}x{height}, planned {planned.width}x{planned.height}"
            )
        rows = provenance_rows.get(planned.id, 0)
        if frames != rows:
            frames_match = False
            problems.append(f"{label} decodes to {frames} frames and has {rows} provenance rows")
        delta = abs(frames - total_frames)
        worst_delta = max(worst_delta, delta)
        if delta:
            problems.append(f"{label} decodes to {frames} frames; the plan has {total_frames}")
        size = path.stat().st_size if path.exists() else 0
        files.append(
            RenditionOutput(
                rendition=planned.id,
                path=config.display_path(path),
                sha256=file_sha256(path, config=config) if path.exists() else "0" * 64,
                size_bytes=size,
                width=width or planned.width,
                height=height or planned.height,
                fps=rate,
                frames=frames,
                duration_s=round(frames * frame_s, 6),
                framemd5_sha256=md5,
                lufs=None if lufs is None else round(lufs, 2),
                true_peak_db=None if peak is None else round(peak, 2),
            )
        )
    verification = Verification(
        decoded=decoded_all,
        frames_match_provenance=frames_match,
        duration_delta_frames=worst_delta,
        audio_matches_video=audio_ok,
    )
    return files, verification, problems

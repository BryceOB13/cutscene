"""Helpers the speech recognition engines share. Owned by module M2.

The engines read audio through :func:`load_audio`, which decodes a media file
once to 16 kHz mono with ``cutscene.core.loudness.decode_mono`` (module M3)
and keeps that one decode in memory, so the silence pass in
``cutscene.core.transcribe`` and the recognizer read the same samples and the
file is decoded once per transcription.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np

from cutscene.errors import InvalidInput, Unavailable, install_hint, reinstall_hint
from cutscene.schemas.transcript import TranscriptSegment, Word

__all__ = [
    "ASR_SAMPLE_RATE",
    "apple_silicon",
    "check_model_name",
    "forget_audio",
    "group_words",
    "hf_snapshot",
    "install_fix",
    "is_local_model",
    "load_audio",
    "loudness_module",
    "module_present",
    "package_version",
    "segments_from_dicts",
]

ASR_SAMPLE_RATE = 16000
"""Every Whisper model reads 16 kHz mono audio."""

PHRASE_GAP_S = 0.8
"""A pause this long starts a new phrase when an engine gives words without phrases."""

PHRASE_MAX_WORDS = 40
"""Most words in one phrase built by :func:`group_words`."""

_SENTENCE_END = re.compile(r"[.?!]['\")\]]*$")


def apple_silicon() -> bool:
    """True on macOS on an arm64 processor, where mlx-whisper runs."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def install_fix(engine: str | None = None) -> str:
    """The command that installs a speech engine, for an ``Unavailable`` fix."""
    if engine == "whisper.cpp":
        return "brew install whisper-cpp (or build whisper.cpp and put whisper-cli on PATH)"
    if engine == "mlx-whisper" or (engine is None and apple_silicon()):
        return install_hint("asr-mlx")
    return install_hint("asr")


def module_present(name: str) -> bool:
    """True when a Python package can be imported, checked without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def package_version(dist: str) -> str | None:
    """An installed distribution's version, or None."""
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def loudness_module() -> ModuleType:
    """``cutscene.core.loudness`` (module M3), which decodes audio and finds speech edges.

    Raises :class:`Unavailable` when this build does not include it.
    """
    try:
        return importlib.import_module("cutscene.core.loudness")
    except ImportError as exc:
        raise Unavailable(
            f"transcribe needs cutscene.core.loudness to decode audio and find speech edges, and it did not load: {exc}",
            feature="asr",
            fix=f"install a complete build of cutscene ({reinstall_hint()})",
        ) from None


# ---------------------------------------------------------------- audio

_AUDIO_LOCK = threading.Lock()
_AUDIO_MEMO: dict[tuple[str, int, int], np.ndarray] = {}


def _audio_key(path: Path) -> tuple[str, int, int]:
    real = Path(path).resolve()
    st = real.stat()
    return (str(real), st.st_size, st.st_mtime_ns)


def load_audio(path: Path) -> np.ndarray:
    """The first audio stream of ``path`` as 16 kHz mono float32 samples in [-1, 1].

    Decoded with ``cutscene.core.loudness.decode_mono``. The latest decode is
    kept in memory, keyed by real path, size and modification time, so the
    transcribe module and the engine it calls decode a file once. Call
    :func:`forget_audio` to release it.
    """
    key = _audio_key(path)
    with _AUDIO_LOCK:
        hit = _AUDIO_MEMO.get(key)
    if hit is not None:
        return hit
    decode = cast(Callable[..., np.ndarray], loudness_module().decode_mono)
    samples = np.ascontiguousarray(
        np.asarray(decode(Path(key[0]), sample_rate=ASR_SAMPLE_RATE), dtype=np.float32)
    )
    with _AUDIO_LOCK:
        _AUDIO_MEMO.clear()
        _AUDIO_MEMO[key] = samples
    return samples


def forget_audio() -> None:
    """Release the decoded audio :func:`load_audio` keeps."""
    with _AUDIO_LOCK:
        _AUDIO_MEMO.clear()


# ---------------------------------------------------------------- model names

_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?")


def check_model_name(model: str) -> str:
    """``model`` when it is a model name a tool call may give, else :class:`InvalidInput`.

    A tool call names a model, never a file: a short name (``large-v3-turbo``,
    ``small.en``) or a Hugging Face repository (``mlx-community/whisper-large-v3-turbo``),
    which each engine looks up in its own models folder or the Hugging Face
    cache. A path (``/``, ``\\``, ``~`` or ``..``), a ``.bin`` file or any other
    character is refused, so a call cannot point an engine at a folder or a
    file anywhere on disk. A local model folder or file comes only from the
    operator's configuration (``asr_model``, ``WHISPER_CPP_MODELS``).
    """
    text = model.strip()
    if (
        not _MODEL_NAME.fullmatch(text)
        or ".." in text
        or text.lower().endswith(".bin")
        or Path(text).expanduser().is_absolute()
    ):
        shown = re.sub(r"[^A-Za-z0-9._/-]", "?", text[:40])
        raise InvalidInput(
            f"model {shown!r} is not a model name",
            fix='name a model such as "large-v3-turbo"; a local model folder or file is set by '
            "asr_model in the configuration, not by a tool call",
        )
    return text


def is_local_model(model: str) -> bool:
    """True when ``model`` names a local folder or file: an absolute path, or one under ``~``.

    Only the operator's configuration can give one (tool calls pass
    :func:`check_model_name`). A relative name is never a path, so it can
    never resolve against the process's working folder.
    """
    return Path(model).expanduser().is_absolute()


# ---------------------------------------------------------------- model weights


def hf_snapshot(repo: str, required: Sequence[Sequence[str]] = ()) -> Path | None:
    """The local folder of a Hugging Face model already on disk, or None.

    Reads only the local cache (``local_files_only``), so it never downloads.
    ``required`` lists groups of file names; the folder counts only when it
    holds at least one name of each group.

    The lookup is limited to the required names. A snapshot fetched with
    ``allow_patterns`` (as :func:`hf_fetch` does for faster-whisper) lacks
    files such as ``README.md``, and huggingface_hub 2.x reports such a
    snapshot as incomplete unless the lookup is limited the same way. When
    that lookup still fails, the folder of any one required file found with
    ``try_to_load_from_cache`` is used.
    """
    if not module_present("huggingface_hub"):
        return None
    names = sorted({name for group in required for name in group})
    folder: Path | None = None
    try:
        from huggingface_hub import snapshot_download

        folder = Path(
            snapshot_download(repo_id=repo, local_files_only=True, allow_patterns=names or None)
        )
    except Exception:  # noqa: BLE001 - any failure means "look file by file"
        folder = None
    if folder is None:
        try:
            from huggingface_hub import try_to_load_from_cache

            for name in names:
                hit = try_to_load_from_cache(repo_id=repo, filename=name)
                if isinstance(hit, str):
                    folder = Path(hit).parent
                    break
        except Exception:  # noqa: BLE001 - any failure means "not on disk"
            return None
    if folder is None:
        return None
    for group in required:
        if not any((folder / name).exists() for name in group):
            return None
    return folder


def hf_fetch(repo: str, allow_patterns: Sequence[str] | None = None) -> Path:
    """Download a Hugging Face model into the local cache and return its folder.

    Only ``cutscene doctor --fetch-models`` reaches this. Raises
    :class:`Unavailable` when huggingface_hub is missing or the download fails.
    """
    if not module_present("huggingface_hub"):
        raise Unavailable(
            "downloading model weights needs huggingface_hub, which is not installed",
            feature="asr-model",
            fix=install_fix(),
        )
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo_id=repo,
                allow_patterns=list(allow_patterns) if allow_patterns else None,
            )
        )
    except Exception as exc:  # noqa: BLE001 - network and hub errors vary
        raise Unavailable(
            f"downloading {repo} failed: {type(exc).__name__}: {exc}",
            feature="asr-model",
            fix="check the network connection and run cutscene doctor --fetch-models again",
        ) from None


# ---------------------------------------------------------------- results


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _field(raw: Any, key: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(key, default)
    return getattr(raw, key, default)


def _word_from(raw: Any) -> Word | None:
    text = str(_field(raw, "word", "") or "").strip()
    if not text:
        return None
    start = max(0.0, _float(_field(raw, "start", 0.0)))
    end = max(start, _float(_field(raw, "end", start)))
    prob = _field(raw, "probability")
    probability = None
    if prob is not None:
        probability = min(1.0, max(0.0, _float(prob)))
    return Word(word=text, start=round(start, 3), end=round(end, 3), probability=probability)


def segments_from_dicts(raw_segments: Iterable[Mapping[str, Any] | Any]) -> list[TranscriptSegment]:
    """Segments in the Whisper result shape (``start``, ``end``, ``text``, ``words``) as models.

    Accepts dicts (mlx-whisper, the fixture files) or objects with the same
    attributes (faster-whisper). Words are stripped of surrounding spaces;
    empty words are left out. Ids are renumbered from 0.
    """
    out: list[TranscriptSegment] = []
    for raw in raw_segments:
        words = [w for w in (_word_from(x) for x in (_field(raw, "words") or [])) if w is not None]
        text = str(_field(raw, "text", "") or "").strip()
        if not text and words:
            text = " ".join(w.word for w in words)
        if not text and not words:
            continue
        start = max(0.0, _float(_field(raw, "start", words[0].start if words else 0.0)))
        end = max(start, _float(_field(raw, "end", words[-1].end if words else start)))
        out.append(
            TranscriptSegment(
                id=len(out), start=round(start, 3), end=round(end, 3), text=text, words=words
            )
        )
    return out


def group_words(words: Sequence[Word]) -> list[TranscriptSegment]:
    """Group a flat word list into phrases.

    A phrase ends after a word that ends a sentence, before a pause of at
    least ``PHRASE_GAP_S``, or at ``PHRASE_MAX_WORDS`` words. Used for engines
    that report words without phrases (whisper.cpp with one word per segment).
    """
    phrases: list[list[Word]] = []
    current: list[Word] = []
    for w in words:
        if current and (
            w.start - current[-1].end >= PHRASE_GAP_S or len(current) >= PHRASE_MAX_WORDS
        ):
            phrases.append(current)
            current = []
        current.append(w)
        if _SENTENCE_END.search(w.word):
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return [
        TranscriptSegment(
            id=i,
            start=ph[0].start,
            end=ph[-1].end,
            text=" ".join(w.word for w in ph),
            words=list(ph),
        )
        for i, ph in enumerate(phrases)
    ]


def cpu_threads() -> int:
    """Threads to give a CPU engine: every core."""
    return max(1, os.cpu_count() or 1)

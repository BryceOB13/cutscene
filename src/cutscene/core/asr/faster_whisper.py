"""The faster-whisper engine: Whisper through CTranslate2 on any platform. Owned by module M2.

Install with ``pip install 'cutscene[asr]'``. The default model is
``large-v3-turbo`` (Hugging Face repository
``mobiuslabsgmbh/faster-whisper-large-v3-turbo``). A model is given as a short
name (``large-v3-turbo``, ``large-v3``, ``medium``, ``small.en``,
``distil-large-v3`` and so on), a repository id, or, in the operator's
configuration only, the absolute path of a local folder that holds
``model.bin``, ``config.json`` and ``tokenizer.json``.

faster-whisper decodes through PyAV, which bundles its own ffmpeg libraries,
and so does cv2; a process imports at most one of them (docs/internals/contracts.md section
1, rule 13). This engine imports faster_whisper only inside :meth:`transcribe`
and checks for the package without importing it.

The engine never downloads while it transcribes: it opens the model with
``local_files_only`` and raises :class:`cutscene.errors.Unavailable` with the fix
``cutscene doctor --fetch-models`` when the weights are not on disk.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cutscene.config import Config
from cutscene.core.asr.common import (
    ASR_SAMPLE_RATE,
    cpu_threads,
    hf_fetch,
    hf_snapshot,
    install_fix,
    is_local_model,
    load_audio,
    module_present,
    package_version,
    segments_from_dicts,
)
from cutscene.errors import CutsceneError, ToolError, Unavailable
from cutscene.schemas.transcript import EngineStatus, TranscriptSegment

_log = logging.getLogger("cutscene.asr")

__all__ = ["DEFAULT_MODEL", "FasterWhisperEngine", "model_repo"]

DEFAULT_MODEL = "large-v3-turbo"
"""The model used when none is named."""

_REPOS = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
}

_ALLOW = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
_WEIGHTS = (("model.bin",), ("config.json",), ("tokenizer.json",))
"""Files a model folder must hold. Without ``tokenizer.json`` faster-whisper
fetches a tokenizer from the Hugging Face hub, so the engine treats a folder
without it as weights that are not on disk."""


def model_repo(model: str) -> str:
    """The Hugging Face repository for a model name, or the local folder an absolute path names."""
    if "/" in model or is_local_model(model):
        return model
    return _REPOS.get(model, f"Systran/faster-whisper-{model}")


def _local_folder(model: str) -> Path | None:
    """The folder of the model's weights: the absolute folder the operator named, else the Hugging Face cache's."""
    if is_local_model(model):
        candidate = Path(model).expanduser()
        if not candidate.is_dir():
            return None
        ok = all(any((candidate / n).exists() for n in group) for group in _WEIGHTS)
        return candidate if ok else None
    return hf_snapshot(model_repo(model), _WEIGHTS)


class FasterWhisperEngine:
    """Whisper through faster-whisper on the CPU (or CUDA when present), with word timestamps."""

    name = "faster-whisper"
    default_model = DEFAULT_MODEL
    last_language: str | None = None
    """The language the latest call detected or was given."""

    def installed(self) -> bool:
        """True when the faster_whisper package is installed."""
        return module_present("faster_whisper")

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus:
        """Whether the engine and its weights are on this machine. Never downloads."""
        name = model or DEFAULT_MODEL
        if not self.installed():
            return EngineStatus(
                engine=self.name,
                available=False,
                model=name,
                detail="the faster_whisper package is not installed",
                fix=install_fix(self.name),
            )
        cached = _local_folder(name) is not None
        version = package_version("faster-whisper") or "unknown version"
        return EngineStatus(
            engine=self.name,
            available=True,
            model=name,
            model_cached=cached,
            detail=f"faster-whisper {version}; {name} weights "
            + ("on disk" if cached else "not on disk"),
            fix=None if cached else "cutscene doctor --fetch-models",
        )

    def transcribe(
        self,
        audio: Path,
        *,
        model: str | None,
        language: str | None,
        config: Config,
        progress: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]:
        """Recognize the speech of ``audio`` (any media file with sound)."""
        if not self.installed():
            raise Unavailable(
                "the faster-whisper speech engine is not installed on this machine",
                feature="asr",
                fix=install_fix(self.name),
            )
        name = model or DEFAULT_MODEL
        folder = _local_folder(name)
        if folder is None:
            raise Unavailable(
                f"the {name} weights for faster-whisper are not on disk ({model_repo(name)})",
                feature="asr-model",
                fix="cutscene doctor --fetch-models",
            )
        samples = load_audio(audio)
        total = len(samples) / ASR_SAMPLE_RATE
        if progress is not None:
            progress(0.0)
        from faster_whisper import WhisperModel

        try:
            whisper = WhisperModel(
                str(folder),
                device="auto",
                compute_type="default",
                cpu_threads=cpu_threads(),
                local_files_only=True,
            )
            pieces, info = whisper.transcribe(
                samples,
                language=language or None,
                word_timestamps=True,
                vad_filter=False,
            )
            raw: list[Any] = []
            for seg in pieces:
                raw.append(seg)
                if progress is not None and total > 0:
                    progress(min(1.0, float(seg.end) / total))
        except CutsceneError:
            raise
        except Exception as exc:  # noqa: BLE001 - library errors vary
            # The library's message can quote a model file's contents, so it goes to
            # the log and only its type reaches the result.
            _log.warning("faster-whisper failed on %s: %s: %s", audio.name, type(exc).__name__, exc)
            raise ToolError(
                f"faster-whisper failed on {audio.name}: {type(exc).__name__} (the library's message is in the log)",
                code="asr_failed",
                fix="run cutscene doctor to check the engine",
            ) from None
        self.last_language = str(getattr(info, "language", "") or "") or None
        if progress is not None:
            progress(1.0)
        return segments_from_dicts(raw)

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus:
        """Download the model's weights into the Hugging Face cache."""
        name = model or DEFAULT_MODEL
        if not self.installed() or is_local_model(name):
            return self.status(model=name, offline=True, config=config)
        hf_fetch(model_repo(name), _ALLOW)
        return self.status(model=name, offline=True, config=config)

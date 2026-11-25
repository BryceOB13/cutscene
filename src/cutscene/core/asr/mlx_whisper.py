"""The mlx-whisper engine: Whisper on the GPU of an Apple Silicon Mac. Owned by module M2.

Install with ``pip install 'cutscene[asr-mlx]'``. The default model is
``large-v3-turbo`` (Hugging Face repository
``mlx-community/whisper-large-v3-turbo``, about 1.6 GB). A model is given as a
short name (``large-v3-turbo``, ``large-v3``, ``medium``, ``small.en`` and so
on), a repository id, or, in the operator's configuration only, the absolute
path of a local folder that holds ``config.json`` and the weights.

The engine never downloads while it transcribes. It finds the weights in the
local Hugging Face cache and passes that folder to mlx-whisper, so the library
has nothing to fetch; when the weights are missing it raises
:class:`cutscene.errors.Unavailable` with the fix ``cutscene doctor --fetch-models``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cutscene.config import Config
from cutscene.core.asr.common import (
    apple_silicon,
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

__all__ = ["DEFAULT_MODEL", "MlxWhisperEngine", "model_repo"]

DEFAULT_MODEL = "large-v3-turbo"
"""The model used when none is named: Whisper large-v3-turbo, converted for MLX."""

_REPOS = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large": "mlx-community/whisper-large-v3-mlx",
}

_WEIGHTS = (("config.json",), ("weights.safetensors", "weights.npz"))


def model_repo(model: str) -> str:
    """The Hugging Face repository for a model name, or the local folder an absolute path names."""
    if "/" in model or is_local_model(model):
        return model
    return _REPOS.get(model, f"mlx-community/whisper-{model}-mlx")


def _local_folder(model: str) -> Path | None:
    """The folder of the model's weights: the absolute folder the operator named, else the Hugging Face cache's."""
    if is_local_model(model):
        candidate = Path(model).expanduser()
        if not candidate.is_dir():
            return None
        ok = all(any((candidate / n).exists() for n in group) for group in _WEIGHTS)
        return candidate if ok else None
    return hf_snapshot(model_repo(model), _WEIGHTS)


class MlxWhisperEngine:
    """Whisper through mlx-whisper, with word timestamps."""

    name = "mlx-whisper"
    default_model = DEFAULT_MODEL
    last_language: str | None = None
    """The language the latest call detected or was given."""

    def installed(self) -> bool:
        """True on Apple Silicon with the mlx_whisper package installed."""
        return apple_silicon() and module_present("mlx_whisper")

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus:
        """Whether the engine and its weights are on this machine. Never downloads."""
        name = model or DEFAULT_MODEL
        if not apple_silicon():
            return EngineStatus(
                engine=self.name,
                available=False,
                model=name,
                detail="mlx-whisper runs on Apple Silicon Macs only",
                fix="use faster-whisper: pip install 'cutscene[asr]'",
            )
        if not module_present("mlx_whisper"):
            return EngineStatus(
                engine=self.name,
                available=False,
                model=name,
                detail="the mlx_whisper package is not installed",
                fix=install_fix(self.name),
            )
        cached = _local_folder(name) is not None
        version = package_version("mlx-whisper") or "unknown version"
        return EngineStatus(
            engine=self.name,
            available=True,
            model=name,
            model_cached=cached,
            detail=f"mlx-whisper {version} on the Apple GPU; {name} weights "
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
                "the mlx-whisper speech engine is not installed on this machine",
                feature="asr",
                fix=install_fix(self.name),
            )
        name = model or DEFAULT_MODEL
        folder = _local_folder(name)
        if folder is None:
            raise Unavailable(
                f"the {name} weights for mlx-whisper are not on disk ({model_repo(name)})",
                feature="asr-model",
                fix="cutscene doctor --fetch-models",
            )
        try:
            import mlx_whisper
        except (ImportError, RuntimeError, OSError) as exc:
            # Under macOS's sandbox MLX finds no Metal device and its import
            # fails: the engine is unavailable here, not broken.
            raise Unavailable(
                f"mlx-whisper cannot start on this machine ({type(exc).__name__}: "
                f"{str(exc)[:80]}); a sandbox that blocks the GPU does this",
                feature="asr",
                fix="pass engine: faster-whisper, or run outside the sandbox",
            ) from None
        samples = load_audio(audio)
        if progress is not None:
            progress(0.0)

        options: dict[str, Any] = {
            "path_or_hf_repo": str(folder),
            "verbose": None,
            "word_timestamps": True,
        }
        if language:
            options["language"] = language
        try:
            result = mlx_whisper.transcribe(samples, **options)
        except CutsceneError:
            raise
        except Exception as exc:  # noqa: BLE001 - library errors vary
            # The library's message can quote a model file's contents, so it goes to
            # the log and only its type reaches the result.
            _log.warning("mlx-whisper failed on %s: %s: %s", audio.name, type(exc).__name__, exc)
            raise ToolError(
                f"mlx-whisper failed on {audio.name}: {type(exc).__name__} (the library's message is in the log)",
                code="asr_failed",
                fix="run cutscene doctor to check the engine, or pass engine: faster-whisper",
            ) from None
        self.last_language = str(result.get("language") or "") or None
        if progress is not None:
            progress(1.0)
        return segments_from_dicts(result.get("segments") or [])

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus:
        """Download the model's weights into the Hugging Face cache."""
        name = model or DEFAULT_MODEL
        if not self.installed():
            return self.status(model=name, offline=True, config=config)
        if is_local_model(name):
            return self.status(model=name, offline=True, config=config)
        hf_fetch(model_repo(name))
        return self.status(model=name, offline=True, config=config)

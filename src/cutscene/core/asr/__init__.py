"""Speech recognition engines for ``transcribe``. Owned by module M2 (see docs/internals/contracts.md).

Four engines share one interface, :class:`AsrEngine`:

- ``mlx-whisper`` runs Whisper on the GPU of an Apple Silicon Mac
  (``pip install 'cutscene[asr-mlx]'``).
- ``faster-whisper`` runs Whisper through CTranslate2 on any platform
  (``pip install 'cutscene[asr]'``).
- ``whisper.cpp`` runs the ``whisper-cli`` binary when it is on ``PATH``.
- ``fixture`` reads a transcript from ``fixtures/*.words.json`` next to the
  footage. Tests and the demo use it, and it is chosen only by name.

Each engine imports its package inside its methods, so importing this package
needs numpy and pydantic only. No engine downloads anything while it
transcribes: weights must already be on disk, and ``fetch`` (called only by
``cutscene doctor --fetch-models``) is the one method that downloads.

Engine choice (:func:`pick_engine`): the name given, else ``config.asr_engine``,
else the ``CUTSCENE_ASR_ENGINE`` environment variable, else mlx-whisper on
Apple Silicon, faster-whisper elsewhere, and whisper.cpp when its binary is on
``PATH``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from cutscene.config import Config
from cutscene.core.asr.common import apple_silicon, install_fix
from cutscene.core.asr.faster_whisper import FasterWhisperEngine
from cutscene.core.asr.fixture import FixtureEngine
from cutscene.core.asr.mlx_whisper import MlxWhisperEngine
from cutscene.core.asr.whisper_cpp import WhisperCppEngine
from cutscene.errors import InvalidInput, Unavailable
from cutscene.schemas.transcript import EngineStatus, TranscriptSegment

__all__ = [
    "ENGINES",
    "ENV_ASR_ENGINE",
    "RECOGNIZERS",
    "AsrEngine",
    "default_engine_name",
    "engine_available",
    "pick_engine",
]

ENV_ASR_ENGINE = "CUTSCENE_ASR_ENGINE"
"""Environment variable that names the engine to prefer."""


@runtime_checkable
class AsrEngine(Protocol):
    """One speech recognizer.

    ``transcribe`` takes the media file itself (video or audio) and returns
    phrases with word times in seconds from the start of the file. Real
    recognizers read the samples through ``cutscene.core.asr.common.load_audio``.
    """

    name: str

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus: ...

    def transcribe(
        self,
        audio: Path,
        *,
        model: str | None,
        language: str | None,
        config: Config,
        progress: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]: ...

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus: ...


ENGINES: dict[str, AsrEngine] = {
    "mlx-whisper": MlxWhisperEngine(),
    "faster-whisper": FasterWhisperEngine(),
    "whisper.cpp": WhisperCppEngine(),
    "fixture": FixtureEngine(),
}
"""Every engine by name. Tests may add an engine here under a new name."""

RECOGNIZERS: tuple[str, ...] = ("mlx-whisper", "faster-whisper", "whisper.cpp")
"""The engines that run a recognizer, in the order ``pick_engine`` prefers them."""


def engine_available(engine: AsrEngine) -> bool:
    """True when the engine's package or binary is installed on this machine."""
    probe = getattr(engine, "installed", None)
    if callable(probe):
        return bool(probe())
    return True


def default_engine_name() -> str | None:
    """The recognizer ``pick_engine`` uses when nothing names one, or None when none is installed."""
    order = list(RECOGNIZERS) if apple_silicon() else [n for n in RECOGNIZERS if n != "mlx-whisper"]
    for name in order:
        engine = ENGINES.get(name)
        if engine is not None and engine_available(engine):
            return name
    return None


def _named(name: str) -> AsrEngine:
    engine = ENGINES.get(name)
    if engine is None:
        known = ", ".join(sorted(ENGINES))
        raise InvalidInput(
            f"unknown speech engine {name!r}",
            fix=f"use one of: {known}",
            details={"engines": sorted(ENGINES)},
        )
    if not engine_available(engine):
        raise Unavailable(
            f"the {name} speech engine is not installed on this machine",
            feature="asr",
            fix=install_fix(name),
        )
    return engine


def pick_engine(name: str | None, config: Config) -> AsrEngine:
    """The engine to run: ``name``, else the configured one, else the best installed.

    Raises :class:`InvalidInput` for an unknown name and :class:`Unavailable`
    (feature ``asr``, fix: the install command) when the named engine is not
    installed or no engine is.
    """
    chosen = (name or "").strip() or (config.asr_engine or "").strip()
    if not chosen:
        chosen = os.environ.get(ENV_ASR_ENGINE, "").strip()
    if chosen:
        return _named(chosen)
    default = default_engine_name()
    if default is None:
        raise Unavailable(
            "no speech recognition engine is installed",
            feature="asr",
            fix=install_fix(),
        )
    return ENGINES[default]

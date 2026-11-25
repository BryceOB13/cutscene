"""The whisper.cpp engine: the ``whisper-cli`` binary. Owned by module M2.

Install whisper.cpp (``brew install whisper-cpp`` on a Mac, or build it) so
``whisper-cli`` is on ``PATH``. Models are ggml files. A model is given as a
short name (``large-v3-turbo``, ``small.en``) or, in the operator's
configuration only, the absolute path of a ``.bin`` file; a short name is
looked up as ``ggml-<name>.bin`` in the ``WHISPER_CPP_MODELS``
folder, else in ``<user cache>/models/whisper.cpp`` (``~/.cache/cutscene`` by
default). :meth:`WhisperCppEngine.fetch` downloads a named model there from
the ``ggerganov/whisper.cpp`` repository on Hugging Face.

The engine writes the 16 kHz mono samples to a WAV file in a private
temporary folder outside every folder a tool writes
(:class:`cutscene.safefs.PrivateDir`), runs ``whisper-cli`` there with one word
per segment and full JSON output, and groups the words into phrases.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
import urllib.request
import wave
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from cutscene import safefs
from cutscene.config import Config, user_cache_dir
from cutscene.core.asr.common import (
    ASR_SAMPLE_RATE,
    cpu_threads,
    group_words,
    install_fix,
    load_audio,
    module_present,
)
from cutscene.errors import CutsceneError, InvalidInput, ToolError, Unavailable
from cutscene.safefs import WriteLog
from cutscene.schemas.transcript import EngineStatus, TranscriptSegment, Word

__all__ = ["BINARIES", "DEFAULT_MODEL", "WhisperCppEngine", "parse_full_json"]

DEFAULT_MODEL = "large-v3-turbo"
"""The model used when none is named."""

BINARIES: tuple[str, ...] = ("whisper-cli", "whisper-cpp")
"""Binary names tried on ``PATH``, in order."""

ENV_MODELS = "WHISPER_CPP_MODELS"
"""Environment variable naming a folder of ggml model files."""

_log = logging.getLogger("cutscene.asr")

_HF_REPO = "ggerganov/whisper.cpp"
_HF_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{name}"


def binary() -> str | None:
    """The whisper.cpp binary on ``PATH``, or None."""
    for name in BINARIES:
        found = shutil.which(name)
        if found:
            return found
    return None


def models_dir() -> Path:
    """Where named ggml models are looked up and downloaded."""
    env = os.environ.get(ENV_MODELS, "").strip()
    if env:
        return Path(env).expanduser()
    return user_cache_dir() / "models" / "whisper.cpp"


def model_file(model: str) -> Path:
    """The ggml file for a model name, or for an absolute path from the operator's configuration.

    A name (``large-v3-turbo``, ``small.en``) is looked up as
    ``ggml-<name>.bin`` in :func:`models_dir`. Only an absolute path (or one
    under ``~``) is taken as a file; a tool call's model is checked to be a
    name before it gets here (``cutscene.core.asr.common.check_model_name``).
    """
    candidate = Path(model).expanduser()
    if candidate.is_absolute():
        return candidate
    if "/" in model or "\\" in model or model.startswith(".") or model.endswith(".bin"):
        raise InvalidInput(
            f"whisper.cpp model {model[:40]!r} is not a model name",
            fix='name a model such as "large-v3-turbo", or set asr_model to an absolute .bin path',
        )
    return models_dir() / f"ggml-{model}.bin"


def _word_probability(tokens: Any) -> float | None:
    probs = []
    for tok in tokens or []:
        if not isinstance(tok, Mapping):
            continue
        text = str(tok.get("text", ""))
        if text.startswith("[_") or text.startswith("<|"):
            continue
        p = tok.get("p")
        if isinstance(p, (int, float)) and np.isfinite(p):
            probs.append(min(1.0, max(0.0, float(p))))
    return round(sum(probs) / len(probs), 4) if probs else None


def parse_full_json(doc: Mapping[str, Any]) -> tuple[list[TranscriptSegment], str | None]:
    """Phrases and the language from ``whisper-cli --output-json-full`` run with one word per segment.

    Each entry of ``transcription`` is one word: ``offsets.from`` and
    ``offsets.to`` in milliseconds, ``text`` with its leading space, and
    ``tokens`` with a probability ``p`` each. Words are grouped into phrases
    with :func:`cutscene.core.asr.common.group_words`.
    """
    words: list[Word] = []
    for item in doc.get("transcription") or []:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("text", "")).strip()
        if not text or (text.startswith("[") and text.endswith("]")):
            continue
        offsets = item.get("offsets") or {}
        try:
            start = max(0.0, float(offsets.get("from", 0)) / 1000.0)
            end = max(start, float(offsets.get("to", 0)) / 1000.0)
        except (TypeError, ValueError):
            continue
        words.append(
            Word(
                word=text,
                start=round(start, 3),
                end=round(end, 3),
                probability=_word_probability(item.get("tokens")),
            )
        )
    result = doc.get("result") or {}
    language = result.get("language") if isinstance(result, Mapping) else None
    return group_words(words), (str(language) if language else None)


def _wav_bytes(samples: np.ndarray) -> bytes:
    """16-bit mono PCM WAV at the recognizer's sample rate."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ASR_SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buffer.getvalue()


class WhisperCppEngine:
    """whisper.cpp through its command-line binary."""

    name = "whisper.cpp"
    default_model = DEFAULT_MODEL
    last_language: str | None = None
    """The language the latest call detected or was given."""

    def installed(self) -> bool:
        """True when ``whisper-cli`` (or ``whisper-cpp``) is on ``PATH``."""
        return binary() is not None

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus:
        """Whether the binary and the model file are on this machine. Never downloads."""
        name = model or DEFAULT_MODEL
        found = binary()
        if found is None:
            return EngineStatus(
                engine=self.name,
                available=False,
                model=name,
                detail="whisper-cli is not on PATH",
                fix=install_fix(self.name),
            )
        try:
            cached = model_file(name).is_file()
        except InvalidInput as exc:
            return EngineStatus(
                engine=self.name,
                available=True,
                model=name,
                model_cached=False,
                detail=exc.message,
                fix=exc.fix,
            )
        return EngineStatus(
            engine=self.name,
            available=True,
            model=name,
            model_cached=cached,
            detail=f"{Path(found).name} on PATH; {name} model file "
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
        exe = binary()
        if exe is None:
            raise Unavailable(
                "the whisper.cpp speech engine is not installed on this machine",
                feature="asr",
                fix=install_fix(self.name),
            )
        name = model or DEFAULT_MODEL
        weights = model_file(name)
        if not weights.is_file():
            raise Unavailable(
                f"the whisper.cpp model file {weights.name} is not on disk",
                feature="asr-model",
                fix="cutscene doctor --fetch-models",
            )
        samples = load_audio(audio)
        if progress is not None:
            progress(0.0)
        # whisper-cli opens its input and output by name and adds ".json" to the
        # output name itself, so it cannot write to a descriptor. It runs in a
        # private folder of this call's own outside every folder a tool writes
        # (entered by descriptor), where no tool call can plant a link, and the
        # folder is deleted when the call ends with a walk that follows no link.
        with safefs.PrivateDir("whisper", avoid=config.write_roots()) as private:
            tmp = private.path
            log = WriteLog()
            with safefs.open_write(tmp / "audio.wav", overwrite=False, log=log) as handle:
                handle.write(_wav_bytes(samples))
            argv = [
                exe,
                "-m",
                str(weights),
                "-f",
                "audio.wav",
                "-l",
                language or "auto",
                "-t",
                str(cpu_threads()),
                "-ml",
                "1",
                "-sow",
                "-ojf",
                "-of",
                "out",
                "-np",
            ]
            timeout = max(600.0, 20.0 * len(samples) / ASR_SAMPLE_RATE)
            folder = safefs.open_folder(tmp)
            try:
                proc = subprocess.run(  # noqa: S603 - argument list, no shell
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                    pass_fds=(folder,),
                    preexec_fn=lambda: os.fchdir(folder),  # noqa: PLW1509 - one system call
                )
            except subprocess.TimeoutExpired:
                raise ToolError(
                    f"whisper.cpp did not finish {audio.name} within {timeout:.0f} s",
                    code="asr_failed",
                    fix="use a smaller model, or pass engine: mlx-whisper or faster-whisper",
                ) from None
            finally:
                os.close(folder)
            if not private.same_folder():
                raise ToolError(
                    "whisper.cpp's private folder was replaced while it ran",
                    code="asr_failed",
                    fix="run the call again; nothing else may write into cutscene's temporary folders",
                )
            raw: bytes | None = None
            if proc.returncode == 0:
                try:
                    with safefs.open_read(tmp / "out.json") as handle:
                        raw = handle.read()
                except (CutsceneError, OSError):
                    raw = None
            if raw is None:
                _log.warning("whisper-cli stderr: %s", (proc.stderr or "").strip()[-2000:])
                raise ToolError(
                    f"whisper.cpp exited with code {proc.returncode} on {audio.name} "
                    "and wrote no transcript; its stderr is in the log",
                    code="asr_failed",
                    fix="run whisper-cli by hand on the file to see the full error",
                )
            try:
                doc = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                raise ToolError(
                    "whisper.cpp wrote JSON that does not parse",
                    code="asr_failed",
                    fix="update whisper.cpp",
                ) from None
        segments, detected = parse_full_json(doc if isinstance(doc, Mapping) else {})
        self.last_language = language or detected
        if progress is not None:
            progress(1.0)
        return segments

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus:
        """Download a named ggml model into :func:`models_dir`.

        The model folder is the engine's own (``WHISPER_CPP_MODELS`` or the
        default under the user's cache), never a path from a tool call, and is
        the one place outside the configured roots cutscene writes, and only
        on ``cutscene doctor --fetch-models`` (docs/internals/contracts.md section 5). The
        folder is created without following a link on the way, and the file
        is streamed to an unguessable temporary name created with ``O_EXCL``
        and renamed into place, so a link at the model's name is refused
        rather than written through. With ``huggingface_hub`` installed its
        endpoint setting picks the URL; the download itself always takes this
        path.
        """
        name = model or DEFAULT_MODEL
        try:
            target = model_file(name)
        except InvalidInput:
            return self.status(model=name, offline=True, config=config)
        if target.is_file() or Path(name).expanduser().is_absolute():
            return self.status(model=name, offline=True, config=config)
        try:
            folder = safefs.canonical(Path(os.path.realpath(target.parent)))
            safefs.make_dirs(folder)
            url = _HF_URL.format(name=target.name)
            if module_present("huggingface_hub"):
                from huggingface_hub import hf_hub_url

                url = hf_hub_url(repo_id=_HF_REPO, filename=target.name)
            if not url.startswith("https://"):
                raise ValueError(f"the model URL {url[:80]} is not https")
            with (
                urllib.request.urlopen(url, timeout=60) as resp,  # noqa: S310 - https only, checked above
                safefs.open_write(folder / target.name, overwrite=False) as fh,
            ):
                shutil.copyfileobj(resp, fh, length=1 << 20)
        except Exception as exc:  # noqa: BLE001 - network errors vary
            return EngineStatus(
                engine=self.name,
                available=binary() is not None,
                model=name,
                model_cached=False,
                detail=f"downloading {target.name} failed: {type(exc).__name__}: {exc}",
                fix="check the network connection and run cutscene doctor --fetch-models again",
            )
        return self.status(model=name, offline=True, config=config)

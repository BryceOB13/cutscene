"""The fixture engine: a transcript read from a JSON file in place of a recognizer. Owned by module M2.

Tests and the demo use it so they need no model weights. It is chosen only by
name (``engine: fixture``), never as a default.

Starting at the media file's folder and walking up to the read root that holds
it, the engine looks in each folder's ``fixtures/*.words.json`` for a document
whose ``source``, or one of whose ``also_matches`` entries, names the media
file relative to that folder. It accepts the generated test set's fixture
format (``segments[].words[]`` with ``word``, ``start``, ``end`` and
``probability``) and ``transcript/1`` documents, which have the same shape.
With no matching document it raises :class:`cutscene.errors.NotFound`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from cutscene.config import Config
from cutscene.core import _files
from cutscene.core.asr.common import segments_from_dicts
from cutscene.errors import CutsceneError, NotFound
from cutscene.schemas.transcript import EngineStatus, TranscriptSegment

__all__ = ["FixtureEngine", "find_fixture"]

FIXTURE_GLOB = "fixtures/*.words.json"


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _folders(media: Path, config: Config) -> Iterator[Path]:
    """The media file's folder and its parents, up to and including the deepest read root that holds it."""
    roots = [r.resolve() for r in config.read_roots()]
    holding = [r for r in roots if _within(media, r)]
    stop = max(holding, key=lambda r: len(r.parts)) if holding else media.parent
    folder = media.parent
    while True:
        yield folder
        if folder == stop or folder.parent == folder:
            return
        folder = folder.parent


def find_fixture(media: Path, config: Config) -> tuple[Path, Mapping[str, Any]] | None:
    """The fixture document that describes ``media``, with its path, or None."""
    real = media.resolve()
    for folder in _folders(real, config):
        try:
            rel = real.relative_to(folder).as_posix()
        except ValueError:
            continue
        for candidate in sorted(folder.glob(FIXTURE_GLOB)):
            # A fixture name that leads out of the read roots (a link) is skipped, never read.
            real_candidate = _files.readable(candidate, config)
            if real_candidate is None:
                continue
            try:
                doc = json.loads(config.read_text(real_candidate))
            except (OSError, CutsceneError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(doc, Mapping):
                continue
            names = [doc.get("source")]
            also = doc.get("also_matches")
            if isinstance(also, list):
                names.extend(also)
            if rel in [str(n) for n in names if isinstance(n, str)]:
                return candidate, doc
    return None


class FixtureEngine:
    """Reads ``fixtures/*.words.json`` next to the footage."""

    name = "fixture"
    default_model: str | None = None
    last_language: str | None = None
    """The language named by the latest fixture read."""

    def installed(self) -> bool:
        """Always true: the engine needs nothing installed."""
        return True

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus:
        """Always available; it reads fixture files and runs no model."""
        return EngineStatus(
            engine=self.name,
            available=True,
            model=None,
            model_cached=None,
            detail="reads fixtures/*.words.json next to the footage; runs no recognizer",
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
        """The fixture's phrases for ``audio``. Raises :class:`NotFound` when no fixture names it."""
        found = find_fixture(audio, config)
        if found is None:
            raise NotFound(
                f"no fixture transcript names {audio.name}",
                fix="add fixtures/<name>.words.json with a source naming the file relative to its folder, or pick a recognizer engine",
            )
        _, doc = found
        lang = doc.get("language")
        self.last_language = language or (str(lang) if lang else None)
        if progress is not None:
            progress(1.0)
        return segments_from_dicts(doc.get("segments") or [])

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus:
        """Nothing to download."""
        return self.status(model=model, offline=True, config=config)

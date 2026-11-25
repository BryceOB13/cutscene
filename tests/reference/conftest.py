"""Shared fixtures of the reference tests: generated clips, a shared cache and configs. Module R1."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import _r1_fixtures as fx
import pytest

from cutscene.config import Config, explicit_config


@pytest.fixture(scope="session")
def r1_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder of generated clips shared by every reference test in the session."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not on PATH")
    return tmp_path_factory.mktemp("r1media")


@pytest.fixture(scope="session")
def transitions(r1_media: Path) -> tuple[Path, list[dict[str, object]]]:
    """The seven-transition clip and its truth."""
    return fx.transitions_clip(r1_media)


@pytest.fixture(scope="session")
def r1_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One cache for the session, so each clip is measured once."""
    return tmp_path_factory.mktemp("r1cache")


def make_config(
    media: Path,
    out: Path,
    cache: Path,
    *,
    roots: tuple[Path, ...] = (),
    engine: str | None = "fixture",
) -> Config:
    # explicit_config's env only feeds the cache folder lookup, and M2 reads
    # the engine from config.asr_engine first, so the engine is set there. With
    # the fixture engine a clip without a words file has no speech, at once,
    # instead of loading a real recognizer for every measured clip.
    config = explicit_config([media, *roots], out, base_dir=media, cache_dir=cache, env={})
    return config.model_copy(update={"asr_engine": engine}) if engine else config


@pytest.fixture
def r1_config(r1_media: Path, r1_cache: Path, tmp_path: Path) -> Config:
    """Footage root: the generated clips. Output root: a fresh folder. The shared cache. The fixture speech engine."""
    return make_config(r1_media, tmp_path / "out", r1_cache)


@pytest.fixture
def no_text_recognition() -> Iterator[None]:
    """Simulate a machine without the Apple Vision helper."""
    from cutscene.reference._detect import text

    old = text.DISABLED_REASON
    text.DISABLED_REASON = "text recognition needs macOS"
    try:
        yield
    finally:
        text.DISABLED_REASON = old

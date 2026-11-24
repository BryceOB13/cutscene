"""Fixtures every test file can use.

``synth_set``
    The generated test set (``cutscene.core.synth.build_set``, seed 0, profile
    small), built once per test session. It is the only media the automated
    tests read. The committed sample set under ``examples/media/`` belongs to
    the demo and the README and is not used here.
``tool_config`` and ``tool_ctx``
    A configuration whose one footage root is the generated set and whose
    output root is a fresh temporary folder, and a tool context for it.
``run_cli``
    Run the command line in a subprocess and get the completed process.
``subprocess_env``
    The environment to give any subprocess that imports cutscene (the CLI, an
    MCP server under test), so it imports the source tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from cutscene.config import Config, explicit_config
from cutscene.tools.registry import ToolContext

# Numba, which librosa uses, writes its compile cache beside the installed
# package or in the user's cache folder. Where neither can be written (a
# read-only environment, a sandbox) the librosa comparison test errors, so the
# cache goes to a temporary folder unless the caller chose one.
os.environ.setdefault(
    "NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cutscene-tests-numba")
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """The repository folder."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def subprocess_env() -> dict[str, str]:
    """An environment for subprocesses that import cutscene from the source tree."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing if existing else "")
    env.pop("CUTSCENE_CONFIG", None)
    env.pop("CUTSCENE_CACHE_DIR", None)
    env.pop("CUTSCENE_CALL_LOG", None)
    return env


@pytest.fixture(scope="session")
def synth_set(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """The generated test set, built once per session. Skips the test when ffmpeg is missing."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    from cutscene.core import synth

    return synth.build_set(tmp_path_factory.mktemp("synth"), seed=0, profile="small")


@pytest.fixture
def tool_config(synth_set, tmp_path: Path) -> Config:  # type: ignore[no-untyped-def]
    """Footage root: the generated set. Output root: a fresh temporary folder. No config file is read."""
    return explicit_config(
        [synth_set.root],
        tmp_path / "out",
        base_dir=synth_set.root,
        pack_dirs=[REPO_ROOT / "packs"],
        env={},
    )


@pytest.fixture
def tool_ctx(tool_config: Config) -> ToolContext:
    """A tool context for ``tool_config``."""
    return ToolContext.create(tool_config, surface="test")


@pytest.fixture
def run_cli(
    subprocess_env: dict[str, str],
) -> Iterator[Callable[..., subprocess.CompletedProcess[str]]]:
    """Run ``python -m cutscene <args>`` and return the completed process (text mode, never raises on a non-zero exit)."""

    def run(
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        stdin: str | None = None,
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        merged = dict(subprocess_env)
        merged.update(env or {})
        return subprocess.run(
            [sys.executable, "-m", "cutscene", *args],
            cwd=str(cwd) if cwd is not None else None,
            env=merged,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    yield run

"""``receipt.json``: what a render read, how it rendered, and what it wrote.

The receipt holds the edit's sha256, every source's fingerprint and frame
count, every other file read (LUTs, images, templates, sounds) with its
license when a pack lists one, the ffmpeg version and a hash of its build
configuration, the operating system build and chip, the encode settings, the
routes taken, the plan, the transforms table behind ``provenance.csv``, every
placed graphic, the outputs with their digests, the audio stems, timings and
warnings. Checks (M8), the connectors and the benchmark read it with
:func:`load_receipt`.
"""

from __future__ import annotations

import datetime as _dt
import functools
import platform
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from cutscene.core import _files
from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, NotFound
from cutscene.safefs import WriteLog, short_path
from cutscene.schemas.render import FfmpegBuild, Machine, Receipt

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = ["ffmpeg_build", "load_receipt", "machine", "utc_now", "write_receipt"]


def utc_now() -> str:
    """The current time in UTC, ISO 8601 to the second."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ffmpeg_build() -> FfmpegBuild:
    """The ffmpeg build in use: its version and the sha256 of its configuration line."""
    caps = ff.capabilities()
    return FfmpegBuild(version=caps.version, configuration_sha256=caps.configuration_sha256)


def _command(args: list[str]) -> str:
    try:
        out = subprocess.run(  # noqa: S603 - fixed argument list, no shell
            args, capture_output=True, text=True, timeout=5.0, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


@functools.lru_cache(maxsize=1)
def machine() -> Machine:
    """Operating system, its version and build, and the processor name. No host or user name."""
    system = platform.system()
    if system == "Darwin":
        version = platform.mac_ver()[0] or platform.release()
        build = _command(["sw_vers", "-buildVersion"])
        chip = _command(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
        return Machine(os="macOS", os_build=f"{version} ({build})" if build else version, chip=chip)
    if system == "Linux":
        chip = platform.machine()
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    chip = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        return Machine(os="Linux", os_build=platform.release(), chip=chip)
    return Machine(
        os=system or "unknown",
        os_build=platform.version() or platform.release(),
        chip=platform.processor() or platform.machine() or "unknown",
    )


def write_receipt(
    receipt: Receipt,
    path: Path,
    *,
    config: Config | None = None,
    log: WriteLog | None = None,
    overwrite: bool = True,
) -> Path:
    """Write a receipt as indented JSON, through an unguessable temporary file renamed into place.

    With ``config`` the path must be inside the write roots. A symbolic or
    hard link at ``path`` is refused (code ``link_in_the_way``), never written
    through.
    """
    path = Path(path)
    _files.write_text(path, receipt.to_json(), config=config, log=log, overwrite=overwrite)
    return path


RECEIPT_MAX_BYTES = 256 * 1024 * 1024
"""A receipt larger than this is refused rather than read into memory."""


def load_receipt(path: Path, *, config: Config | None = None) -> Receipt:
    """Read a ``receipt.json`` (or the one in folder ``path``).

    With ``config`` the file must be inside the read roots and is opened
    without following a link. Raises NotFound when it is missing and
    InvalidInput when it does not parse.
    """
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        path = path / "receipt.json"
    try:
        data = _files.read_bytes(path, config=config, limit=RECEIPT_MAX_BYTES + 1)
    except NotFound:
        raise NotFound(
            f"receipt {path.name} does not exist",
            fix="render the edit first; the receipt sits in the render's output folder",
            details={"path": short_path(str(path))},
        ) from None
    if len(data) > RECEIPT_MAX_BYTES:
        raise InvalidInput(
            f"{path.name} is over {RECEIPT_MAX_BYTES // (1024 * 1024)} MB; a receipt is never that large",
            fix="render the edit again to write a fresh receipt",
        )
    try:
        return Receipt.from_json(data)
    except ValidationError as exc:
        raise InvalidInput(
            f"{path.name} is not a receipt/1 document: {exc.error_count()} problem(s)",
            fix="render the edit again to write a fresh receipt",
        ) from None


def sha256_file(path: Path, *, config: Config | None = None) -> str:
    """sha256 of a file, streamed through the roots when ``config`` is given."""
    return _files.sha256_of(Path(path), config=config)

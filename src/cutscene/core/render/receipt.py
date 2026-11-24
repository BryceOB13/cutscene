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
import hashlib
import platform
import subprocess
from pathlib import Path

from pydantic import ValidationError

from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, NotFound
from cutscene.schemas.render import FfmpegBuild, Machine, Receipt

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


def write_receipt(receipt: Receipt, path: Path) -> Path:
    """Write a receipt as indented JSON, through a temporary file renamed into place."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(receipt.to_json(), encoding="utf-8")
    tmp.replace(path)
    return path


def load_receipt(path: Path) -> Receipt:
    """Read a ``receipt.json``. Raises NotFound when it is missing and InvalidInput when it does not parse."""
    path = Path(path)
    if path.is_dir():
        path = path / "receipt.json"
    if not path.is_file():
        raise NotFound(
            f"receipt {path.name} does not exist",
            fix="render the edit first; the receipt sits in the render's output folder",
            details={"path": str(path)},
        )
    try:
        return Receipt.from_json(path.read_bytes())
    except ValidationError as exc:
        raise InvalidInput(
            f"{path.name} is not a receipt/1 document: {exc.error_count()} problem(s)",
            fix="render the edit again to write a fresh receipt",
        ) from None


def sha256_file(path: Path) -> str:
    """sha256 of a small file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

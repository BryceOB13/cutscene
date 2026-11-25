"""Typed errors. Each one maps to a status of the tool result envelope.

A tool function raises one of these and the registry turns it into an envelope
(see ``cutscene.tools.registry``). The mapping:

==================  ================  =====================================================
Exception           Envelope status   Use it when
==================  ================  =====================================================
``ToolError``       ``error``         the work failed (bad input, ffmpeg exited non-zero)
``InvalidInput``    ``error``         the payload does not match the tool's input model
``NotFound``        ``error``         a file, source id, pack or task does not exist
``Refused``         ``refused``       the request is outside policy (overwrite without the
                                      flag, a path outside the allowed roots, a filter that
                                      is not on the allowlist)
``Cancelled``       ``error``         the caller cancelled the call before it finished
``Unavailable``     ``unavailable``   this machine or install lacks something the call
                                      needs (model weights, an HDR route, an optional
                                      extra); the message names what provides it
``Contradiction``   ``contradiction`` the write finished but the readback disagrees with
                                      what was asked
==================  ================  =====================================================

``unavailable`` never means "planned". A feature that is not built is absent
from the schema and from the tool list; it does not answer ``unavailable``.

``cutscene.core.ffmpeg.Unavailable`` (raised by ``require``) is a separate
class that carries ``status = "unavailable"``; the registry maps it the same
way. Any other exception becomes ``error`` with code ``internal``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

Status = Literal["ok", "error", "refused", "unavailable", "contradiction"]

STATUSES: tuple[Status, ...] = ("ok", "error", "refused", "unavailable", "contradiction")

__all__ = [
    "STATUSES",
    "Cancelled",
    "Contradiction",
    "CutsceneError",
    "InvalidInput",
    "NotFound",
    "PathRefused",
    "Refused",
    "Status",
    "ToolError",
    "Unavailable",
    "install_hint",
    "reinstall_hint",
]

REPOSITORY_URL = "https://github.com/BryceOB13/cutscene"
"""Where cutscene is installed from. It is not on PyPI."""


def _in_checkout() -> bool:
    """True when this package is running from a clone of the repository."""
    return (Path(__file__).resolve().parents[2] / "pyproject.toml").is_file()


def install_hint(extra: str) -> str:
    """The command that adds one of cutscene's optional extras to this install.

    In a clone that is ``uv sync`` run in the clone, kept inexact so that
    extras installed earlier stay. Anywhere else it is a pip install from the repository.
    """
    if _in_checkout():
        return f"in the cutscene clone: uv sync --inexact --extra {extra}"
    return f"pip install 'cutscene[{extra}] @ git+{REPOSITORY_URL}'"


def reinstall_hint() -> str:
    """The command that puts back a file or module the installed package should hold."""
    if _in_checkout():
        return "in the cutscene clone: uv sync --reinstall-package cutscene"
    return f"pip install --force-reinstall 'cutscene @ git+{REPOSITORY_URL}'"


class CutsceneError(Exception):
    """Base class for errors that carry an envelope status.

    ``code`` is a short machine-readable name (snake_case). ``fix`` says what
    to change so the call would pass, in the caller's own units. ``details`` is
    JSON-ready data for the envelope's ``error.details``.
    """

    status: ClassVar[Status] = "error"
    default_code: ClassVar[str] = "error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        fix: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.fix = fix
        self.details: dict[str, Any] = dict(details or {})

    def __str__(self) -> str:
        return self.message


class ToolError(CutsceneError):
    """The work failed. Maps to the ``error`` status."""

    status: ClassVar[Status] = "error"
    default_code: ClassVar[str] = "failed"


class InvalidInput(ToolError):
    """The payload does not match the tool's input model, or a value is out of range."""

    default_code: ClassVar[str] = "invalid_input"


class NotFound(ToolError):
    """A file, source id, pack, task or tool does not exist."""

    default_code: ClassVar[str] = "not_found"


class Cancelled(ToolError):
    """The caller cancelled the call. Raised by ``ToolContext.check_cancelled``."""

    default_code: ClassVar[str] = "cancelled"


class Refused(CutsceneError):
    """The request is outside policy. Maps to the ``refused`` status."""

    status: ClassVar[Status] = "refused"
    default_code: ClassVar[str] = "refused"


class PathRefused(Refused):
    """A path resolves outside the allowed roots, or a write targets a read-only root."""

    default_code: ClassVar[str] = "path_outside_roots"


class Unavailable(CutsceneError):
    """This machine or install lacks something the call needs.

    ``feature`` names what is missing and the message says what provides it:
    an ffmpeg configure flag, an optional extra (the line :func:`install_hint` gives),
    a command that fetches model weights, or a platform.
    """

    status: ClassVar[Status] = "unavailable"
    default_code: ClassVar[str] = "unavailable"

    def __init__(
        self,
        message: str,
        *,
        feature: str | None = None,
        code: str | None = None,
        fix: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        if feature is not None:
            merged.setdefault("feature", feature)
        super().__init__(message, code=code, fix=fix, details=merged)
        self.feature = feature


class Contradiction(CutsceneError):
    """The write finished but the readback disagrees with what was asked.

    ``result`` is what the tool produced and ``verified`` is what the readback
    measured; both go into the envelope beside the error, so the caller sees
    the file that exists and why it is not what was requested.
    """

    status: ClassVar[Status] = "contradiction"
    default_code: ClassVar[str] = "readback_mismatch"

    def __init__(
        self,
        message: str,
        *,
        result: Any = None,
        verified: dict[str, Any] | None = None,
        code: str | None = None,
        fix: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, fix=fix, details=details)
        self.result = result
        self.verified = dict(verified or {})

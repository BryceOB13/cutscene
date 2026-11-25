"""Getting a reference from a URL: off by default, person-approved, through the person's own yt-dlp.

Owned by module R1. A saved file is the way in: the person's own export, or
a video saved with a platform's own download button. A URL is refused with
``use_file`` unless ``approved`` is true, and only ``cutscene refs add URL
--fetch`` passes it, after it finds a terminal on stdin, shows a four-line
notice and reads the platform's name typed by the person. The tool
``reference_analyze`` never passes it, and over MCP every URL is refused.

With approval the URL must be https on a host in :data:`FETCH_HOSTS` (the
host equals an entry or ends with ``.`` plus an entry). Every other host is
refused with ``use_file``; a playlist, board, profile or search URL with
``not_one_video``. Metadata comes first (``yt-dlp --ignore-config
--no-playlist -J --skip-download``); the fetch goes on only when the extractor
is Pinterest's own and the result is one video. The download takes at most
720 px, 300 MB and the first 60 s, one request per second, into
``<cache>/reference/tmp/<id>``. No cookies, no login, no impersonation, no
proxy and never ``--allow-unplayable-formats``; ``--ignore-config`` keeps a
user's yt-dlp configuration from adding any. A fetch is refused while yt-dlp
reports a loaded plugin. At most one fetch every 5 s and 10 a day.

``FETCH_HOSTS`` is the one switch: emptying it makes every URL refuse with
``use_file``.

Error codes: ``use_file``, ``not_one_video``, ``unsupported_host``,
``protected``, ``rate_limited``, ``fetch_missing``, ``fetch_failed``.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from cutscene.config import Config, cache_key
from cutscene.errors import Refused, ToolError, Unavailable
from cutscene.reference.models import FetchedReference, UrlClass

__all__ = [
    "DAILY_LIMIT",
    "FETCH_HOSTS",
    "MIN_INTERVAL_S",
    "USE_FILE_MESSAGE",
    "classify_url",
    "fetch",
    "fetch_folder",
    "find_ytdlp",
    "notice",
    "refuse_url",
    "ytdlp_age_days",
]

FETCH_HOSTS: tuple[str, ...] = (
    "pinterest.com",
    "pinterest.co.uk",
    "pinterest.ca",
    "pinterest.de",
    "pinterest.fr",
    "pinterest.com.au",
    "pinterest.es",
    "pinterest.it",
    "pinterest.jp",
    "pinterest.com.mx",
    "pinterest.nz",
    "pinterest.ie",
    "pinterest.at",
    "pinterest.ch",
    "pinterest.pt",
    "pinterest.se",
    "pinterest.dk",
    "pinterest.cl",
    "pinterest.co.kr",
    "pinterest.ph",
    "pinterest.ru",
    "pin.it",
)
"""The only hosts a person-approved fetch accepts. Empty it to refuse every URL."""

USE_FILE_MESSAGE = (
    "This reference is a URL. Ask the person to save the video with the platform's own download button "
    "and pass the file."
)
MIN_INTERVAL_S = 5.0
DAILY_LIMIT = 10
MAX_HEIGHT = 720
MAX_SECONDS = 60
MAX_FILESIZE = "300M"
_NOT_ONE = re.compile(
    r"/(board|boards|search|pin_search|user|profile|ideas|topics|_saved|_created)(/|$)", re.I
)
_VERSION_DATE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")


def classify_url(url: str) -> UrlClass:
    """Whether a URL is one video on a host a fetch may use."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return UrlClass(host="", allowed=False, reason="use_file")
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme.lower() != "https" or not host:
        return UrlClass(host=host, allowed=False, reason="use_file")
    if not any(host == d or host.endswith("." + d) for d in FETCH_HOSTS):
        return UrlClass(host=host, allowed=False, reason="use_file")
    query = parse_qs(parts.query)
    path = parts.path or "/"
    if "list" in query or _NOT_ONE.search(path):
        return UrlClass(host=host, allowed=False, reason="not_one_video")
    if host == "pin.it" or host.endswith(".pin.it"):
        return UrlClass(
            host=host,
            allowed=len(path.strip("/")) > 0,
            reason="ok" if path.strip("/") else "not_one_video",
        )
    if not re.match(r"^/pin/[^/]+/?$", path):
        return UrlClass(host=host, allowed=False, reason="not_one_video")
    return UrlClass(host=host, allowed=True, reason="ok")


def refuse_url(url: str) -> Refused:
    """The refusal every agent-facing path gives for a URL."""
    cls = classify_url(url)
    code = "not_one_video" if cls.reason == "not_one_video" else "use_file"
    return Refused(USE_FILE_MESSAGE, code=code, fix="Pass a file.", details={"host": cls.host})


def _ytdlp_setting(config: Config) -> str | None:
    from cutscene.reference.measure import reference_setting

    value = reference_setting(config, "ytdlp", None)
    return None if value in (None, "") else str(value)


def find_ytdlp(config: Config) -> tuple[str, str] | None:
    """The person's own yt-dlp: ``[reference] ytdlp`` or ``yt-dlp`` on PATH, with its version."""
    exe = _ytdlp_setting(config) or shutil.which("yt-dlp")
    if not exe or not Path(exe).is_file():
        return None
    try:
        out = subprocess.run(
            [exe, "--ignore-config", "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    version = (
        out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    )
    return (exe, version) if version else None


def ytdlp_age_days(version: str, today: dt.date | None = None) -> int | None:
    """Days since the release a yt-dlp version string names (its version is a date)."""
    m = _VERSION_DATE.search(version)
    if not m:
        return None
    try:
        released = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    return ((today or dt.datetime.now(dt.timezone.utc).date()) - released).days


def notice(url: str, platform: str) -> str:
    """The four lines a person reads before approving a fetch."""
    return "\n".join(
        [
            f"URL: {url}",
            f"Platform: {platform}",
            f"{platform.capitalize()}'s terms prohibit automated copying without permission; fetch only what you own or may download.",
            "The file is deleted after it is measured; only the measurements and the link are kept.",
        ]
    )


def _platform_of(host: str) -> str:
    return "pinterest" if "pinterest" in host or host.endswith("pin.it") else host


def _stamps(config: Config) -> Path:
    return config.cache_path("reference", "fetchtimes", ".json")


def _check_rate(config: Config, now: float) -> list[float]:
    path = _stamps(config)
    try:
        stamps = [float(x) for x in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        stamps = []
    stamps = [s for s in stamps if now - s < 86400.0]
    if stamps and now - max(stamps) < MIN_INTERVAL_S:
        raise Refused(
            f"the last fetch was {now - max(stamps):.1f} s ago; fetches are at least {MIN_INTERVAL_S:g} s apart",
            code="rate_limited",
            fix="Pass a file.",
        )
    if len(stamps) >= DAILY_LIMIT:
        raise Refused(
            f"{len(stamps)} fetches in the last 24 hours; the limit is {DAILY_LIMIT}",
            code="rate_limited",
            fix="Pass a file.",
        )
    return stamps


def _failed(version: str, out: subprocess.CompletedProcess[str]) -> ToolError:
    text = (out.stderr or "") + (out.stdout or "")
    lower = text.lower()
    if "429" in text or "too many requests" in lower:
        reason = "rate_limited"
    elif "404" in text or "not found" in lower or "does not exist" in lower:
        reason = "not_found"
    else:
        reason = "extractor_error"
    last = (text.strip().splitlines() or [""])[-1][:160]
    age = ytdlp_age_days(version)
    return ToolError(
        f"yt-dlp {version} ({age} days old) failed: {reason}: {last}",
        code="fetch_failed",
        fix="Pass a file.",
        details={"ytdlp_version": version, "age_days": age, "reason": reason, "last_line": last},
    )


def _plugins(stderr: str) -> list[str]:
    found = []
    for line in stderr.splitlines():
        m = re.search(r"(Extractor|Post-Processor) Plugins:\s*(.+)$", line)
        if m and m.group(2).strip() and m.group(2).strip().lower() != "none":
            found.append(m.group(2).strip())
    return found


def fetch_folder(config: Config, ident: str) -> Path:
    """Create and return ``<cache>/reference/tmp/<ident>``, the one folder a fetch writes into.

    ``tmp`` and the new folder are made without following links: a ``tmp``
    that is a link is refused, so a download never lands outside the cache.
    """
    if not ident or not ident.isalnum():
        raise ValueError(f"fetch folder id must be alphanumeric, not {ident!r}")
    parent = config.cache_path("reference", "tmp")
    with contextlib.suppress(FileExistsError):
        parent.mkdir()
    if parent.is_symlink() or not parent.is_dir():
        raise Refused(
            "the cache's reference/tmp folder is a link or not a folder",
            code="path_outside_roots",
            fix=f"delete {parent} and run the fetch again",
        )
    folder = parent / ident
    with contextlib.suppress(FileExistsError):
        folder.mkdir()
    if folder.is_symlink() or not folder.is_dir():
        raise Refused(
            "the fetch folder is a link or not a folder",
            code="path_outside_roots",
            fix=f"delete {folder} and run the fetch again",
        )
    return folder


def fetch(url: str, *, config: Config, approved: bool = False) -> FetchedReference:
    """Download one approved video for measurement. Refuses every URL unless ``approved`` is true."""
    if not approved:
        raise refuse_url(url)
    cls = classify_url(url)
    if not cls.allowed:
        raise refuse_url(url)
    found = find_ytdlp(config)
    if found is None:
        raise Unavailable(
            "No yt-dlp is installed. Pass a file.",
            feature="fetch",
            code="fetch_missing",
            fix="Pass a file.",
        )
    exe, version = found
    now = time.time()
    stamps = _check_rate(config, now)
    meta_cmd = [exe, "--ignore-config", "--no-playlist", "-v", "-J", "--skip-download", "--", url]
    try:
        meta = subprocess.run(meta_cmd, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolError(
            f"yt-dlp could not run: {type(exc).__name__}", code="fetch_failed", fix="Pass a file."
        ) from None
    path = _stamps(config)
    path.write_text(json.dumps([*stamps, now]), encoding="utf-8")
    if _plugins(meta.stderr):
        raise Refused(
            "yt-dlp reports a loaded plugin, and a fetch runs only without plugins",
            code="unsupported_host",
            fix="Pass a file.",
        )
    if meta.returncode != 0:
        text = (meta.stderr or "").lower()
        if any(k in text for k in ("drm", "login", "sign in", "private", "registered users")):
            raise Refused(
                "the pin is protected, private or behind a login",
                code="protected",
                fix="Pass a file.",
            )
        raise _failed(version, meta)
    try:
        info = json.loads(meta.stdout)
    except ValueError:
        raise ToolError(
            "yt-dlp printed no metadata", code="fetch_failed", fix="Pass a file."
        ) from None
    extractor = str(info.get("extractor_key") or info.get("extractor") or "")
    if info.get("_type") in ("playlist", "multi_video") or info.get("entries"):
        raise Refused(
            "the URL resolves to more than one video", code="not_one_video", fix="Pass a file."
        )
    if extractor.lower() != "pinterest":
        raise Refused(
            f"the pin resolves to another site's video ({extractor or 'unknown'})",
            code="unsupported_host",
            fix="Pass a file.",
        )
    if info.get("_has_drm") or info.get("availability") in (
        "needs_auth",
        "premium_only",
        "private",
        "subscriber_only",
    ):
        raise Refused(
            "the pin is protected, private or behind a login", code="protected", fix="Pass a file."
        )
    ident = cache_key(url, now)
    folder = fetch_folder(config, ident)
    dl_cmd = [
        exe,
        "--ignore-config",
        "--no-playlist",
        "--no-cache-dir",
        "--no-mtime",
        "--restrict-filenames",
        "-f",
        f"bv*[height<={MAX_HEIGHT}]+ba/b[height<={MAX_HEIGHT}]",
        "--max-filesize",
        MAX_FILESIZE,
        "--download-sections",
        f"*0-{MAX_SECONDS}",
        "--sleep-requests",
        "1",
        "--sleep-interval",
        "5",
        "-P",
        str(folder),
        "-o",
        "ref.%(ext)s",
        "--",
        url,
    ]
    try:
        out = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=900, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise ToolError(
            f"yt-dlp could not run: {type(exc).__name__}", code="fetch_failed", fix="Pass a file."
        ) from None
    files = sorted(p for p in folder.glob("ref.*") if p.is_file() and not p.name.endswith(".part"))
    if out.returncode != 0 or not files:
        shutil.rmtree(folder, ignore_errors=True)
        raise _failed(version, out)
    target = files[0]
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return FetchedReference(
        path=str(target),
        url=url,
        platform=_platform_of(cls.host),
        ytdlp_version=version,
        sha256=digest.hexdigest(),
        fetched_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

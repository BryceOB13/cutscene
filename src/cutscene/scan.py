"""``cutscene scan``: keep private material out of the tracked files.

The repository is public. This scan fails when a file that git tracks, or
would track, holds any of the following:

``private_path``
    a path under a home folder or an external volume;
``email``
    an email address;
``deny_term``
    a word or phrase from the local deny list: the names of events, clients,
    partners, brands, people and private task ids that must never appear in a
    public file. The list is ``local/scan_terms.txt`` (one term per line,
    ``#`` starts a comment), or the file ``CUTSCENE_SCAN_TERMS`` names. It is
    private itself, so git ignores it; without it this rule is skipped and
    the report says so;
``pack_file``
    a file under ``packs/`` outside the example pack. Real packs live in
    ``local/packs/``;
``large_file``
    a file over 5 MB that the sample set's manifest
    (``examples/media/manifest.json``) does not list.
``reference_evidence``
    what a reference analysis writes about someone else's video: a file
    inside an ``evidence/`` folder, a ``sheet.jpg`` beside a reference's
    ``profile.json``, or a reference ``profile.json`` that holds a URL or an
    absolute path (docs/internals/contracts.md 8.0 item 8).

A line that ends with ``scan: allow`` is skipped by the first three rules; use
it for a test that needs a sample of what the scan looks for. ``make check``
runs the scan, and so does CI.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import Field

from cutscene import safefs
from cutscene.errors import CutsceneError
from cutscene.schemas.base import Model

__all__ = [
    "ENV_TERMS",
    "MAX_FILE_BYTES",
    "Finding",
    "ScanReport",
    "format_report",
    "load_terms",
    "scan_text",
    "scan_tree",
    "tracked_files",
]

ENV_TERMS = "CUTSCENE_SCAN_TERMS"
MAX_FILE_BYTES = 5 * 1024 * 1024
"""Largest tracked file allowed outside the sample set's manifest."""

_TEXT_LIMIT = 2 * 1024 * 1024
_ALLOW = "scan: allow"
_GENERATED = frozenset({"uv.lock", "package-lock.json"})
_PUBLIC_PACKS = ("packs/example-studio/", "packs/README.md", "packs/.gitkeep")

# The folder names are joined here so this file holds no literal private path,
# which would match its own rule.
_MAC_HOME, _MAC_DISKS, _LINUX_HOME = "Users", "Volumes", "home"
_PRIVATE_PATH = re.compile(
    "(?:"
    + "|".join(
        (
            rf"/{_MAC_HOME}/[A-Za-z0-9._-]+/",
            rf"/{_MAC_DISKS}/[A-Za-z0-9._-]",
            rf"/{_LINUX_HOME}/[a-z_][a-z0-9_-]*/",
            rf"[A-Za-z]:\\+{_MAC_HOME}\\+[A-Za-z0-9._-]+",
        )
    )
    + ")"
)
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+/-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)

Rule = Literal[
    "private_path", "email", "deny_term", "pack_file", "large_file", "reference_evidence"
]


class Finding(Model):
    """One thing the scan found."""

    path: str = Field(description="The file, relative to the repository folder.")
    line: int | None = Field(default=None, description="Line number, from 1, for a text finding.")
    rule: Rule = Field(description="Which rule matched.")
    detail: str = Field(description="What matched, shortened.")


class ScanReport(Model):
    """The result of scanning one repository folder."""

    ok: bool = Field(description="True when nothing was found.")
    files: int = Field(description="Files examined.")
    terms: int = Field(
        description="Terms in the deny list. 0 means the deny_term rule did not run."
    )
    source: Literal["git", "walk"] = Field(
        description="How the file list was made: from git, or by walking the folder with .gitignore applied."
    )
    findings: list[Finding] = Field(default_factory=list, description="Everything found.")


def _read_text(path: Path, limit: int = _TEXT_LIMIT) -> str | None:
    """The text of the regular file at absolute ``path``, opened without following a link at any step.

    None when it is missing, is a link, sits under a link, or cannot be read:
    the scan never reads a file outside the folder it was given.
    """
    try:
        with safefs.open_read(path) as handle:
            raw = handle.read(limit)
    except (OSError, CutsceneError):
        return None
    return raw.decode("utf-8", errors="replace")


def _gitignore(root: Path) -> tuple[set[str], list[str]]:
    """Folder names and file patterns from the top-level ``.gitignore``. Enough for a walk when git is absent."""
    folders = {".git"}
    patterns: list[str] = []
    text = _read_text(root / ".gitignore")
    if text is not None:
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            if line.endswith("/"):
                folders.add(line.strip("/"))
            else:
                patterns.append(line.lstrip("/"))
    return folders, patterns


_CHECKOUT = Path(__file__).resolve().parents[2]
"""The folder that holds this source tree: cutscene's own checkout when it runs from one."""

_GIT_HARDENING = (
    "-c",
    "core.fsmonitor=",
    "-c",
    "core.untrackedCache=false",
    "-c",
    "core.hooksPath=/dev/null",
)
"""Settings that stop a repository's own configuration from running a program for ``ls-files``."""


def _own_checkout(root: Path) -> bool:
    """Whether ``root`` is the checkout this cutscene runs from.

    git runs programs a repository's configuration names (``core.fsmonitor``
    runs for ``ls-files``), so the scan asks git only about cutscene's own
    checkout, whose configuration is the developer's. Any other folder,
    including one a tool or an agent could have written, is walked.
    """
    return (
        safefs.same_location(root, _CHECKOUT)
        and (_CHECKOUT / "pyproject.toml").is_file()
        and os.path.lexists(_CHECKOUT / ".git")
    )


def _git_env() -> dict[str, str]:
    """The environment for git: no system or global configuration and no inherited ``GIT_`` settings."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
    )
    return env


def tracked_files(root: Path) -> tuple[list[Path], Literal["git", "walk"]]:
    """The files a commit of everything would hold, relative to ``root``, sorted.

    In cutscene's own checkout this is what git tracks plus what it would add
    (untracked and not ignored), asked with settings that keep the
    repository's configuration from running anything. Any other folder is
    walked and its top-level ``.gitignore`` is applied, because git would run
    the programs that folder's ``.git/config`` names.
    """
    root = root.resolve()
    if _own_checkout(root):
        try:
            listed = subprocess.run(
                [
                    "git",
                    *_GIT_HARDENING,
                    "-C",
                    str(root),
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                ],
                capture_output=True,
                check=True,
                timeout=60,
                env=_git_env(),
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            listed = None
        if listed is not None:
            names = [n for n in listed.stdout.decode("utf-8", errors="replace").split("\0") if n]
            files = sorted(Path(n) for n in names if os.path.lexists(root / n))
            return files, "git"
    folders, patterns = _gitignore(root)
    found: list[Path] = []
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not any(fnmatch.fnmatch(d, pattern) for pattern in folders)
        )
        for name in filenames:
            if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
                continue
            found.append((Path(current) / name).relative_to(root))
    return sorted(found), "walk"


def load_terms(root: Path) -> list[str]:
    """The deny list for a repository folder, lowercased. Empty when there is no list."""
    override = os.environ.get(ENV_TERMS, "").strip()
    if override:
        # The operator names this file; its folders may be links they chose, the file itself is never followed.
        named = Path(override).expanduser()
        path = Path(os.path.realpath(named.parent)) / named.name
    else:
        path = root / "local" / "scan_terms.txt"
    text = _read_text(path)
    if text is None:
        return []
    terms = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip().lower()
        if len(line) >= 3:
            terms.append(line)
    return sorted(set(terms))


def _term_pattern(terms: list[str]) -> re.Pattern[str] | None:
    if not terms:
        return None
    body = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z0-9])", re.IGNORECASE)


def _clip(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def scan_text(path: str, text: str, terms: list[str] | None = None) -> list[Finding]:
    """Findings of the three text rules in one file's text."""
    pattern = _term_pattern(terms or [])
    out: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.rstrip().endswith(_ALLOW):
            continue
        m = _PRIVATE_PATH.search(line)
        if m:
            out.append(
                Finding(path=path, line=number, rule="private_path", detail=_clip(m.group(0)))
            )
        m = _EMAIL.search(line)
        if m:
            out.append(Finding(path=path, line=number, rule="email", detail=_clip(m.group(0))))
        if pattern is not None:
            m = pattern.search(line)
            if m:
                out.append(
                    Finding(path=path, line=number, rule="deny_term", detail=_clip(m.group(0)))
                )
    return out


_URL = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_ABSOLUTE = re.compile(r'"(/|[A-Za-z]:\\\\)[^"]*"')


def _reference_evidence(root: Path, rel: Path) -> str | None:
    """Why a tracked file is reference evidence, or None.

    A reference folder is one that holds a ``profile.json`` whose schema is
    ``reference/1``. Its ``evidence/`` files and its ``sheet.jpg`` are never
    public, and its ``profile.json`` may not hold a URL or an absolute path.
    """
    parts = rel.parts
    if "evidence" in parts[:-1]:
        folder = root.joinpath(*parts[: parts.index("evidence")])
        if _is_reference(folder / "profile.json"):
            return "a reference's evidence file; evidence stays in the cache"
    if rel.name == "sheet.jpg":
        for folder in (root / rel.parent, root / rel.parent.parent):
            if _is_reference(folder / "profile.json"):
                return "a reference's evidence sheet"
    if rel.name == "profile.json" and _is_reference(root / rel):
        text = _read_text(root / rel) or ""
        if _URL.search(text):
            return "a reference profile that holds a URL"
        if _ABSOLUTE.search(text):
            return "a reference profile that holds an absolute path"
    return None


def _is_reference(path: Path) -> bool:
    """Whether ``path`` is a ``reference/1`` profile."""
    text = _read_text(path, limit=64 * 1024 * 1024)
    if not text or "reference/1" not in text:
        return False
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("schema") == "reference/1"


def _sample_manifest(root: Path) -> set[str]:
    """Paths the sample set's manifest lists, relative to the repository folder."""
    text = _read_text(root / "examples" / "media" / "manifest.json")
    if text is None:
        return set()
    try:
        data = json.loads(text)
    except ValueError:
        return set()
    listed = set()
    for entry in data.get("files", []) if isinstance(data, dict) else []:
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            listed.add("examples/media/" + entry["path"].lstrip("./"))
    return listed


def scan_tree(root: Path) -> ScanReport:
    """Scan a repository folder. Never raises for a file it cannot read; such a file is reported as a finding only when a rule matches its name or size."""
    root = root.resolve()
    files, source = tracked_files(root)
    terms = load_terms(root)
    listed = _sample_manifest(root)
    findings: list[Finding] = []
    for rel in files:
        name = rel.as_posix()
        full = root / rel
        try:
            st = full.lstat()
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            # A link is checked by the text it stores (git keeps that text), never followed.
            try:
                target = os.readlink(full)
            except OSError:
                continue
            findings.extend(scan_text(name, target, terms))
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        size = st.st_size
        if size > MAX_FILE_BYTES and name not in listed:
            findings.append(
                Finding(
                    path=name,
                    rule="large_file",
                    detail=f"{size / 1024 / 1024:.1f} MB; the limit is 5 MB outside examples/media/manifest.json",
                )
            )
        if name.startswith("packs/") and not name.startswith(_PUBLIC_PACKS):
            findings.append(
                Finding(path=name, rule="pack_file", detail="only packs/example-studio is public")
            )
        evidence = _reference_evidence(root, rel)
        if evidence is not None:
            findings.append(Finding(path=name, rule="reference_evidence", detail=evidence))
        if rel.name in _GENERATED or size > _TEXT_LIMIT:
            continue
        # Opened without following a link at any step, so a tracked folder swapped
        # for a link to somewhere else is skipped, never read through.
        try:
            with safefs.open_read(full) as handle:
                raw = handle.read(_TEXT_LIMIT + 1)
        except (OSError, CutsceneError):
            continue
        if b"\0" in raw[:8192]:
            continue
        findings.extend(scan_text(name, raw.decode("utf-8", errors="replace"), terms))
    return ScanReport(
        ok=not findings, files=len(files), terms=len(terms), source=source, findings=findings
    )


def format_report(report: ScanReport) -> str:
    """The report as text for a terminal."""
    lines = []
    for f in report.findings:
        where = f"{f.path}:{f.line}" if f.line is not None else f.path
        lines.append(f"{where}: {f.rule}: {f.detail}")
    how = "listed by git" if report.source == "git" else "found by walking the folder"
    deny = (
        f"{report.terms} deny-list term(s)"
        if report.terms
        else "no deny list (local/scan_terms.txt), so names were not checked"
    )
    verdict = "clean" if report.ok else f"{len(report.findings)} finding(s)"
    lines.append(f"scan: {verdict} in {report.files} file(s) {how}; {deny}")
    return "\n".join(lines) + "\n"

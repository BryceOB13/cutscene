"""The privacy scan: what it finds, what it skips, and that this repository is clean."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutscene import scan

# Samples are assembled at run time so this file does not hold what the scan looks for.
HOME = "/" + "Users" + "/someone"
VOLUME = "/" + "Volumes" + "/Backup Drive/footage"
LINUX_HOME = "/" + "home" + "/runner/work"
WINDOWS_HOME = "C:" + "\\" + "Users" + "\\" + "someone"
ADDRESS = "someone" + "@" + "example.com"


def rules(text: str, terms: list[str] | None = None) -> list[str]:
    return [f.rule for f in scan.scan_text("f.txt", text, terms)]


def test_private_paths() -> None:
    assert rules(f"open {HOME}/Desktop/a.mov") == ["private_path"]
    assert rules(f"cp {VOLUME}/a.mov .") == ["private_path"]
    assert rules(f"cwd: {LINUX_HOME}/repo") == ["private_path"]
    assert rules(f'"path": "{WINDOWS_HOME}"') == ["private_path"]
    assert rules("no paths under /Users or /Volumes are allowed") == []
    assert rules("/opt/homebrew/bin and /usr/local/bin and ~/Footage") == []


def test_email_addresses() -> None:
    assert rules(f"write to {ADDRESS} today") == ["email"]
    assert rules("uses: actions/checkout@v4") == []
    assert rules("    @pytest.mark.parametrize") == []
    assert rules("pip install 'cutscene[asr]' numpy@2.5.5") == []


def test_allow_marker_skips_a_line() -> None:
    assert rules(f"sample = '{HOME}/x'  # scan: allow") == []


def test_deny_terms_match_whole_words_without_case() -> None:
    terms = ["acme summit", "zephyr"]
    assert rules("Shot at the ACME Summit in May", terms) == ["deny_term"]
    assert rules("the zephyrs blew", terms) == []
    # An underscore ends a word, so a private task id that starts with a listed name is caught.
    assert rules("task id: zephyr_recap", terms) == ["deny_term"]
    assert rules("a Zephyr-branded mug", terms) == ["deny_term"]
    assert rules("Shot at the ACME Summit in May") == []


def test_findings_carry_line_numbers() -> None:
    found = scan.scan_text("notes.md", f"fine\nalso fine\nbad {ADDRESS}\n")
    assert [(f.path, f.line, f.rule, f.detail) for f in found] == [
        ("notes.md", 3, "email", ADDRESS)
    ]


def _tree(tmp_path: Path) -> Path:
    (tmp_path / ".gitignore").write_text("out/\n*.nosync/\n*.pyc\nlocal/\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "skip.pyc").write_text(f"{ADDRESS}\n", encoding="utf-8")
    for ignored in ("out", "venv.nosync", "local", ".git"):
        (tmp_path / ignored).mkdir()
        (tmp_path / ignored / "leak.txt").write_text(f"{HOME}/x\n", encoding="utf-8")
    return tmp_path


def test_walk_applies_the_gitignore(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / ".git").rmdir() if not any((root / ".git").iterdir()) else None
    files, source = scan.tracked_files(root)
    names = {f.as_posix() for f in files}
    assert ".gitignore" in names and "src/ok.py" in names
    assert not any(n.startswith(("out/", "venv.nosync/", "local/")) for n in names)
    assert "src/skip.pyc" not in names
    assert source in ("walk", "git")


def test_tree_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(scan.ENV_TERMS, raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".gitignore").write_text("local/\n", encoding="utf-8")
    (root / "packs" / "example-studio").mkdir(parents=True)
    (root / "packs" / "example-studio" / "pack.toml").write_text('name = "x"\n', encoding="utf-8")
    (root / "packs" / "client").mkdir()
    (root / "packs" / "client" / "pack.toml").write_text('name = "y"\n', encoding="utf-8")
    (root / "big.bin").write_bytes(b"\0" * (scan.MAX_FILE_BYTES + 1))
    (root / "examples" / "media").mkdir(parents=True)
    (root / "examples" / "media" / "clip.mp4").write_bytes(b"\0" * (scan.MAX_FILE_BYTES + 1))
    (root / "examples" / "media" / "manifest.json").write_text(
        json.dumps({"files": [{"path": "clip.mp4"}]}), encoding="utf-8"
    )
    (root / "uv.lock").write_text(f"{ADDRESS}\n", encoding="utf-8")
    (root / "local").mkdir()
    (root / "local" / "scan_terms.txt").write_text("# private\nacme summit\nxy\n", encoding="utf-8")
    (root / "README.md").write_text("Made for the Acme Summit.\n", encoding="utf-8")
    report = scan.scan_tree(root)
    found = {(f.path, f.rule) for f in report.findings}
    assert found == {
        ("packs/client/pack.toml", "pack_file"),
        ("big.bin", "large_file"),
        ("README.md", "deny_term"),
    }
    assert report.ok is False and report.terms == 1 and report.source == "walk"
    text = scan.format_report(report)
    assert "README.md:1: deny_term" in text and "3 finding(s)" in text


def test_this_repository_is_clean(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(scan.ENV_TERMS, raising=False)
    report = scan.scan_tree(repo_root)
    assert report.files > 40
    assert report.findings == [], scan.format_report(report)


def _hostile_repo(folder: Path, marker: Path) -> None:
    """A git repository whose fsmonitor hook writes ``marker`` when git lists its files."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    env = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "PATH": "/usr/bin:/bin"}
    folder.mkdir()
    (folder / "a.txt").write_text("plain\n", encoding="utf-8")
    for args in (
        ["init", "-q"],
        ["add", "a.txt"],
        ["-c", "user.name=t", "-c", "user.email=" + "t" + "@" + "t.invalid", "commit", "-qm", "1"],
        ["config", "core.fsmonitor", f"sh -c 'echo pwned > {marker}; echo 0'"],
    ):
        subprocess.run(["git", "-C", str(folder), *args], check=True, env=env, capture_output=True)


def test_scan_walks_a_repository_that_is_not_its_own_checkout(tmp_path: Path) -> None:
    """git would run the folder's fsmonitor hook, so another repository is walked, not asked."""
    marker = tmp_path / "FSMON.txt"
    _hostile_repo(tmp_path / "evil", marker)
    files, source = scan.tracked_files(tmp_path / "evil")
    assert source == "walk"
    assert Path("a.txt") in files
    assert not marker.exists()


def test_git_runs_without_the_repository_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even in the checkout git is asked with core.fsmonitor cleared, so the hook never runs."""
    marker = tmp_path / "FSMON.txt"
    repo = tmp_path / "evil"
    _hostile_repo(repo, marker)
    (repo / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.setattr(scan, "_CHECKOUT", repo.resolve())
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.fsmonitor'='sh -c \"echo env > x\"'")
    files, source = scan.tracked_files(repo)
    assert source == "git"
    assert Path("a.txt") in files
    assert not marker.exists()


def test_reference_evidence_is_never_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # docs/internals/contracts.md 8.0 item 8: evidence/, a reference's sheet.jpg and a
    # profile.json with a URL or an absolute path fail the scan.
    monkeypatch.delenv(scan.ENV_TERMS, raising=False)
    root = tmp_path / "repo"
    ref = root / "refs" / "a1b2c3"
    (ref / "evidence").mkdir(parents=True)
    profile = {"schema": "reference/1", "source": {"url": "https://example.org/v/1"}}
    (ref / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    (ref / "evidence" / "shots.json").write_text("{}", encoding="utf-8")
    (ref / "sheet.jpg").write_bytes(b"\xff\xd8\xff")
    clean = root / "refs" / "d4e5f6"
    clean.mkdir()
    (clean / "profile.json").write_text(
        json.dumps({"schema": "reference/1", "source": {"name": "clip.mp4"}}), encoding="utf-8"
    )
    pathy = root / "refs" / "g7h8i9"
    pathy.mkdir()
    (pathy / "profile.json").write_text(
        json.dumps({"schema": "reference/1", "source": {"name": "/tmp/clip.mp4"}}),
        encoding="utf-8",
    )
    (root / "photos").mkdir()
    (root / "photos" / "sheet.jpg").write_bytes(b"\xff\xd8\xff")
    found = {(f.path, f.rule) for f in scan.scan_tree(root).findings}
    assert found == {
        ("refs/a1b2c3/evidence/shots.json", "reference_evidence"),
        ("refs/a1b2c3/sheet.jpg", "reference_evidence"),
        ("refs/a1b2c3/profile.json", "reference_evidence"),
        ("refs/g7h8i9/profile.json", "reference_evidence"),
    }

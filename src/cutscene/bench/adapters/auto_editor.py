"""The ``auto-editor`` adapter: the non-LLM baseline on cleanup tasks (talking-head formats).

When the ``auto-editor`` command is installed, the helper (``python -m
cutscene.bench.adapters.auto_editor RUN_DIR AUTO_EDITOR``) runs it on the
first clip in ``footage/`` that has a transcript (else the first clip), with
its default silence cut, and writes the result to ``out/<rendition id>.mp4``
(``out/master.mp4`` when the task names no rendition). The files it writes are
the deliverable, so its runs are recorded as ``rendered_by: agent`` whatever
the variant. ``available()`` says how to install it when it is missing.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.errors import InvalidInput

from .oracle import ScriptedAdapter, emit, emit_result

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = ["AutoEditorAdapter", "main"]

CLEANUP_FORMATS = frozenset({"talking_head"})
"""Formats auto-editor is a fair baseline on: cutting silence out of speech."""


class AutoEditorAdapter(ScriptedAdapter):
    """auto-editor's silence cut on the first speech clip."""

    name = "auto-editor"
    helper = "cutscene.bench.adapters.auto_editor"
    renders_itself = True

    def binary(self) -> str | None:
        return shutil.which("auto-editor")

    def available(self) -> str | None:
        if self.binary() is None:
            return "auto-editor is not installed (pip install auto-editor)"
        return None

    def version(self) -> str | None:
        exe = self.binary()
        if exe is None:
            return None
        try:
            done = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        text = (done.stdout or done.stderr).strip()
        return f"auto-editor {text.splitlines()[0]}" if text else None

    def helper_args(self, run: RunSpec, run_dir: Path) -> list[str]:
        from cutscene.bench.tasks import load_task_by_id

        task = load_task_by_id(run.task)
        if task.spec.format not in CLEANUP_FORMATS:
            raise InvalidInput(
                f"auto-editor is a baseline for cleanup tasks only, not the {task.spec.format} format",
                fix="run auto-editor on a talking-head task",
            )
        return [str(Path(run_dir).resolve()), self.binary() or "auto-editor"]


def _first_clip(run_dir: Path) -> str | None:
    footage = run_dir / "footage"
    transcripts = (
        {
            p.with_suffix("").relative_to(footage / "transcripts").as_posix()
            for p in (footage / "transcripts").rglob("*.json")
        }
        if (footage / "transcripts").is_dir()
        else set()
    )
    clips = sorted(
        p.relative_to(run_dir).as_posix()
        for p in footage.rglob("*")
        if p.suffix.lower() in (".mp4", ".mov", ".m4v") and "proxies" not in p.parts
    )
    for clip in clips:
        if Path(clip).relative_to("footage").with_suffix("").as_posix() in transcripts:
            return clip
    return clips[0] if clips else None


def _rendition_ids(run_dir: Path) -> list[str]:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    path = run_dir / "task.toml"
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    renditions = (data.get("spec") or {}).get("renditions") or []
    ids = [str(r.get("id")) for r in renditions if isinstance(r, dict) and r.get("id")]
    return ids or ["master"]


def main(argv: list[str] | None = None) -> int:
    """Run auto-editor on the first speech clip and print the transcript."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write(
            "usage: python -m cutscene.bench.adapters.auto_editor RUN_DIR AUTO_EDITOR\n"
        )
        return 2
    run_dir, exe = Path(args[0]), args[1]
    emit({"type": "system", "subtype": "init", "model": "auto-editor", "tools": []})
    clip = _first_clip(run_dir)
    if clip is None:
        emit_result("No clip in footage/.", error=True)
        return 1
    made: list[str] = []
    for rid in _rendition_ids(run_dir):
        out = run_dir / "out" / f"{rid}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            [exe, str(run_dir / clip), "--output", str(out), "--no-open"],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0 or not out.is_file():
            emit_result(
                f"auto-editor failed on {clip}: {(done.stderr or '').strip()[-300:]}", error=True
            )
            return 1
        made.append(out.relative_to(run_dir).as_posix())
    emit_result(f"DONE. auto-editor cut {clip} into {', '.join(made)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

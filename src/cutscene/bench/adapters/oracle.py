"""The ``oracle`` adapter: copies the task's solution into the run folder. No model, no network.

Also the shared base of the four adapters that need no API key (``oracle``,
``broken``, ``mock``, ``auto-editor``). Each runs a small helper process with
this interpreter; the helper writes its files and prints a Claude
stream-json transcript (one ``system`` event, any scripted ``assistant``
events with usage, and one ``result`` event), so the same parser and the same
token-budget stop run on them as on Claude Code.

Run as a module: ``python -m cutscene.bench.adapters.oracle SRC_FOLDER RUN_DIR``
copies every file under ``SRC_FOLDER`` into ``RUN_DIR`` at the same relative
path and prints the transcript.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.schemas.cost import TokenCounts, Usage

from . import ToolCallInfo, module_env, python_command
from .claude_code import ClaudeStreamUsage

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = ["OracleAdapter", "ScriptedAdapter", "copy_answer", "emit", "emit_result", "main"]


def emit(event: dict[str, Any]) -> None:
    """Print one transcript event as a JSON line and flush it."""
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def emit_result(
    text: str, *, turns: int = 1, usage: dict[str, int] | None = None, error: bool = False
) -> None:
    """The closing ``result`` event of a stream-json transcript."""
    emit(
        {
            "type": "result",
            "subtype": "success",
            "is_error": error,
            "num_turns": turns,
            "result": text,
            "total_cost_usd": 0.0,
            "duration_ms": 0,
            "usage": usage
            or {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
            "permission_denials": [],
        }
    )


def copy_answer(source: Path, run_dir: Path) -> list[str]:
    """Copy every file under ``source`` into ``run_dir`` at its relative path. Returns the relative paths."""
    copied: list[str] = []
    for path in sorted(Path(source).rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            rel = path.relative_to(source)
            target = Path(run_dir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied.append(rel.as_posix())
    return copied


class ScriptedAdapter:
    """Base of the adapters that run a helper process instead of a model."""

    name = "scripted"
    image_tool = "none"
    renders_itself = False
    helper = "cutscene.bench.adapters.oracle"

    def __init__(self) -> None:
        self._usage = ClaudeStreamUsage()

    def available(self) -> str | None:
        return None

    def version(self) -> str | None:
        from cutscene import __version__

        return f"cutscene {__version__}"

    def helper_args(self, run: RunSpec, run_dir: Path) -> list[str]:
        """Arguments of the helper process after its module name."""
        return [str(Path(run_dir).resolve())]

    def command(self, run: RunSpec, run_dir: Path) -> list[str]:
        return python_command(self.helper, *self.helper_args(run, run_dir))

    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]:
        return module_env(run_dir)

    def parse(
        self, transcript: Path, *, model: str | None, exit_code: int | None, stderr_text: str
    ) -> Usage:
        from cutscene.cost.usage import parse_transcript

        usage = parse_transcript(
            transcript, "claude-code", model=model, exit_code=exit_code, stderr_text=stderr_text
        )
        return usage.model_copy(update={"harness": self.name, "cli_version": self.version()})

    def usage_so_far(self, line: str) -> TokenCounts | None:
        return self._usage.feed(line)

    def tool_calls(self, transcript: Path) -> Iterator[ToolCallInfo]:
        return iter(())


def _answer_folder(task_id: str, kind: str) -> Path:
    from cutscene.bench.tasks import load_task_by_id, task_folder
    from cutscene.errors import NotFound

    task = load_task_by_id(task_id)
    folder = task_folder(task) / kind
    if not folder.is_dir():
        raise NotFound(f"task {task_id} has no {kind}/ folder", fix=f"add tasks/{task_id}/{kind}/")
    return folder


class OracleAdapter(ScriptedAdapter):
    """Copies ``tasks/<id>/solution/``."""

    name = "oracle"
    folder = "solution"

    def helper_args(self, run: RunSpec, run_dir: Path) -> list[str]:
        source = _answer_folder(run.task, self.folder)
        return [str(source), str(Path(run_dir).resolve())]


def main(argv: list[str] | None = None) -> int:
    """Copy the answer folder into the run folder and print the transcript."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write("usage: python -m cutscene.bench.adapters.oracle SRC_FOLDER RUN_DIR\n")
        return 2
    source, run_dir = Path(args[0]), Path(args[1])
    emit({"type": "system", "subtype": "init", "model": "none", "tools": []})
    copied = copy_answer(source, run_dir)
    emit_result(f"DONE. Copied {len(copied)} files: {', '.join(copied)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

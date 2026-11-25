"""The ``mock`` adapter: writes a fixed edit with no model and no network, and emits scripted usage.

The helper (``python -m cutscene.bench.adapters.mock RUN_DIR``) reads the run
folder's ``task.toml`` and writes one fixed deliverable:

- an edit task: ``edl.json`` (or ``out/<k>/edl.json`` for each output of a
  batch task) with one 1.5 s segment of the first clip in ``footage/``, at
  360x640 and 30 fps, mastered to -14 LUFS;
- a carousel: ``post.json`` with one slide, the first photo cropped to the
  post's shape at its center;
- a revision: ``edl.json`` copied from ``base/edl.json`` and ``notes.json``
  answering every note as declined.

It then prints a Claude stream-json transcript: ``CUTSCENE_MOCK_EVENTS``
assistant events (default 3), each adding ``CUTSCENE_MOCK_TOKENS`` tokens
(default 0, split as cache read 90%, cache write 5%, input and output the
rest), ``CUTSCENE_MOCK_DELAY_S`` seconds apart, and a ``result`` event.
``CUTSCENE_MOCK_SLEEP_S`` makes it sleep before the result (to test the time
limit); ``CUTSCENE_MOCK_OUTAGE=usage_limit`` ends it on a usage-limit error
with exit code 1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import module_env
from .oracle import ScriptedAdapter, emit, emit_result

if TYPE_CHECKING:
    from cutscene.bench.runner import RunSpec

__all__ = ["MOCK_ENV", "MockAdapter", "fixed_edl", "main"]

MOCK_ENV = (
    "CUTSCENE_MOCK_EVENTS",
    "CUTSCENE_MOCK_TOKENS",
    "CUTSCENE_MOCK_DELAY_S",
    "CUTSCENE_MOCK_SLEEP_S",
    "CUTSCENE_MOCK_OUTAGE",
)
"""Variables the mock reads; the adapter passes them through from the harness's environment."""

_SKIP_DIRS = {"proxies", "transcripts", "beats", "fixtures"}
_VIDEO = {".mp4", ".mov", ".m4v", ".mkv"}
_PHOTO = {".jpg", ".jpeg", ".png"}


class MockAdapter(ScriptedAdapter):
    """A fixed edit and a scripted stream of usage events."""

    name = "mock"
    helper = "cutscene.bench.adapters.mock"

    def env(self, run: RunSpec, run_dir: Path) -> dict[str, str]:
        extra = {k: os.environ[k] for k in MOCK_ENV if k in os.environ}
        return module_env(run_dir, extra)


def _files(run_dir: Path, suffixes: set[str]) -> list[str]:
    root = run_dir / "footage"
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if Path(name).suffix.lower() in suffixes:
                out.append(Path(dirpath, name).relative_to(run_dir).as_posix())
    return sorted(out)


def fixed_edl(clip: str) -> dict[str, Any]:
    """The mock's edit: 1.5 s from the start of one clip at 360x640, 30 fps, mastered to -14 LUFS."""
    return {
        "schema": "edl/1",
        "title": "Mock edit",
        "timeline": {"fps": "30/1", "width": 360, "height": 640},
        "sources": {"a": {"path": clip}},
        "video": [{"id": "v1", "kind": "clip", "source": "a", "in": 0.0, "out": 1.5}],
        "audio": {"master": {"lufs": -14, "true_peak_db": -1.0}},
    }


def _task(run_dir: Path) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    path = run_dir / "task.toml"
    if not path.is_file():
        return {}
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _post(run_dir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image, ImageOps

    photos = _files(run_dir, _PHOTO)
    if not photos:
        return {}
    photo = spec.get("photo") or {}
    width, height = int(photo.get("width", 1080)), int(photo.get("height", 1350))
    with Image.open(run_dir / photos[0]) as img:
        shown = ImageOps.exif_transpose(img)
        w, h = shown.size
    cw = min(w, int(h * width / height))
    ch = min(h, int(cw * height / width))
    cw, ch = cw - cw % 2, ch - ch % 2
    x, y = ((w - cw) // 2) // 2 * 2, ((h - ch) // 2) // 2 * 2
    return {
        "schema": "post/1",
        "title": "Mock post",
        "width": width,
        "height": height,
        "sources": {"p1": {"path": photos[0]}},
        "slides": [
            {
                "id": "s1",
                "source": "p1",
                "crop": [x, y, cw, ch],
                "alt": "The first photo of the set.",
            }
        ],
        "cover": "s1",
        "caption": "Mock post.",
        "hashtags": [],
        "storyboard": ["One slide."],
    }


def write_fixed(run_dir: Path) -> list[str]:
    """Write the mock's deliverable into ``run_dir``. Returns the files written, relative."""
    task = _task(run_dir)
    spec = task.get("spec") or {}
    written: list[str] = []
    if spec.get("kind") == "photo" or spec.get("format") == "carousel":
        post = _post(run_dir, spec)
        if post:
            _write(run_dir / "post.json", post)
            written.append("post.json")
        return written
    if (run_dir / "base" / "edl.json").is_file():
        (run_dir / "edl.json").write_bytes((run_dir / "base" / "edl.json").read_bytes())
        written.append("edl.json")
        notes_file = run_dir / "base" / "notes.json"
        if notes_file.is_file():
            notes = json.loads(notes_file.read_text(encoding="utf-8"))
            notes["answers"] = [
                {"note": n["id"], "status": "declined", "text": "The mock changes nothing."}
                for n in notes.get("notes", [])
            ]
            _write(run_dir / "notes.json", notes)
            written.append("notes.json")
        return written
    clips = _files(run_dir, _VIDEO)
    if not clips:
        return written
    outputs = int(task.get("outputs", 1) or 1)
    if outputs > 1:
        for k in range(1, outputs + 1):
            _write(run_dir / "out" / str(k) / "edl.json", fixed_edl(clips[(k - 1) % len(clips)]))
            written.append(f"out/{k}/edl.json")
    else:
        _write(run_dir / "edl.json", fixed_edl(clips[0]))
        written.append("edl.json")
    return written


def _usage(total: int) -> dict[str, int]:
    read = int(total * 0.90)
    write = int(total * 0.05)
    rest = total - read - write
    output = rest // 2
    return {
        "input_tokens": rest - output,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
        "output_tokens": output,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the fixed deliverable and print the scripted transcript."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: python -m cutscene.bench.adapters.mock RUN_DIR\n")
        return 2
    run_dir = Path(args[0])
    events = int(os.environ.get("CUTSCENE_MOCK_EVENTS", "3"))
    per_event = int(os.environ.get("CUTSCENE_MOCK_TOKENS", "0"))
    delay = float(os.environ.get("CUTSCENE_MOCK_DELAY_S", "0"))
    sleep = float(os.environ.get("CUTSCENE_MOCK_SLEEP_S", "0"))
    outage = os.environ.get("CUTSCENE_MOCK_OUTAGE", "")
    emit({"type": "system", "subtype": "init", "model": "mock", "tools": []})
    written = write_fixed(run_dir)
    for i in range(events):
        emit(
            {
                "type": "assistant",
                "message": {
                    "id": f"mock_msg_{i + 1}",
                    "model": "mock",
                    "content": [{"type": "text", "text": f"step {i + 1}"}],
                    "usage": _usage(per_event),
                },
            }
        )
        if delay:
            time.sleep(delay)
    if sleep:
        time.sleep(sleep)
    total = _usage(per_event * events)
    if outage == "usage_limit":
        emit_result(
            "You've hit your usage limit. Your limit will reset in 1 minute.",
            turns=events,
            usage=total,
            error=True,
        )
        return 1
    emit_result(
        f"DONE. The mock wrote {', '.join(written) or 'nothing'}.",
        turns=max(events, 1),
        usage=total,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

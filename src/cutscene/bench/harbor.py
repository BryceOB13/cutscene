"""``cutscene bench export --harbor``: a task as a Harbor task folder (docs/benchmark.md).

Module B1 (docs/internals/contracts.md section 8). The folder holds:

- ``instruction.md``: the brief of the ``tooled`` variant at the default profile
  with the guide, on the generated set, followed by the canary line;
- ``task.toml``: Harbor's metadata, the agent and verifier timeouts, and the
  canary;
- ``environment/``: the ``Dockerfile`` (Python 3.12 with ffmpeg and
  cutscene, which builds the generated set into ``/task/footage`` at image
  build time), the task's ``task.toml`` and the ``cutscene.toml`` the brief
  names (reads ``/task``, writes ``/task/out``). For the revision task it
  also holds ``base/`` (the base edit list and notes); the image renders the
  base cut into ``/task/base`` beside them and makes the folder read-only;
- ``solution/``: the oracle's files and ``solve.sh``, which copies them in;
- ``tests/``: ``test.sh``, which renders the agent's edit list (or post) with
  cutscene and runs the task's checks, and the task's own ``task.toml`` and
  ``checks.toml``. For the revision task, ``tests/base/`` holds the harness's
  copies of the base edit list and notes, and ``test.sh`` also scores the
  four revision checks with :func:`verify_revision`.

Nothing in the folder names a path of this machine.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from cutscene.config import Config, explicit_config
from cutscene.errors import REPOSITORY_URL
from cutscene.schemas.cost import DEFAULT_PROFILE
from cutscene.schemas.task import Task

from .sets import synthetic_set
from .tasks import CUTSCENE_TOML, canary_line, deliverable_kind, instruction, task_folder

__all__ = ["export_harbor", "verify_revision"]

DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "cutscene @ git+{repository}"
WORKDIR /task
RUN cutscene bench prep synthetic --sets /opt/sets \\
 && mkdir -p /task/footage /task/out \\
 && cp -R /opt/sets/synthetic/. /task/footage/ \\
 && rm -f /task/footage/manifest.json
COPY task.toml /task/task.toml
COPY cutscene.toml /task/cutscene.toml
RUN cd /task \\
 && packs="$(python3 -c 'import json; from cutscene.config import data_dir; print(json.dumps(str(data_dir("packs"))))')" \\
 && sed -i "s|^packs = \\[\\]|packs = [$packs]|" cutscene.toml
"""
"""The image: ffmpeg, cutscene installed from its repository (it has no PyPI release), the generated set in ``/task/footage``, and ``cutscene.toml`` with the shipped packs listed."""

DOCKERFILE_BASE = """COPY base /task/base
RUN cd /task \\
 && cutscene render base/edl.json --out-dir out/base --no-draft --overwrite --compact >/dev/null \\
 && cp out/base/*.mp4 out/base/receipt.json base/ \\
 && rm -rf out/base \\
 && chmod -R a-w base
"""
"""The revision task's base cut: its edit list and notes, and its final render beside them, read-only."""

SOLVE_SH = """#!/bin/sh
# Copies the oracle's files into the task folder.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
for f in edl.json post.json notes.json; do
  if [ -f "$here/$f" ]; then cp "$here/$f" /task/$f; fi
done
"""

VERIFY_CONFIG = """packs="$(python3 -c 'import json; from cutscene.config import data_dir; print(json.dumps(str(data_dir("packs"))))')"
cat > /task/cutscene.verify.toml <<TOML
[roots]
footage = ["."]
output = "/tmp/verify"
packs = [$packs]

[cache]
dir = "/tmp/verify/.cache"

[asr]
engine = "fixture"
TOML
"""
"""The verifier's configuration. It sits in ``/task`` so relative paths in the agent's files resolve there.

The shipped packs folder is listed so a task's pack files (the talking_head
task's LUT, logo and card template) can be read. The footage is always the generated set, whose speech is synthetic and whose
words come from its fixture files, so the fixture engine transcribes it. A
recognizer would hear other words in the synthetic speech and fail
``caption_coverage`` on a correct cut.
"""

HARBOR_TOML = CUTSCENE_TOML + '\n[asr]\nengine = "fixture"\n'
"""The ``cutscene.toml`` the brief names: the tooled run's, with the fixture engine for the generated set."""

CHECKS_OK = (
    "python3 -c \"import json,sys; e=json.load(open('/tmp/checks.json')); "
    "sys.exit(0 if e.get('status')=='ok' and e['result']['ok'] else 1)\"\n"
)

TEST_EDL = (
    """#!/bin/sh
# Renders the agent's edit list with cutscene and runs the task's checks. Exit 0 when every hard check passes.
set -e
cd /task
"""
    + VERIFY_CONFIG
    + """cutscene --config /task/cutscene.verify.toml render edl.json --out-dir /tmp/verify/final --no-draft --overwrite --compact >/tmp/render.json
cutscene --config /task/cutscene.verify.toml check --out-dir /tmp/verify/final --task {task_id} --compact >/tmp/checks.json
"""
    + CHECKS_OK
)

TEST_REVISION = (
    """#!/bin/sh
# Renders the revised edit list with cutscene, runs the task's checks, then scores the four revision
# checks against the harness's base cut and notes in tests/base. Exit 0 when every hard check passes.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd /task
"""
    + VERIFY_CONFIG
    + """cutscene --config /task/cutscene.verify.toml render edl.json --out-dir /tmp/verify/final --no-draft --overwrite --compact >/tmp/render.json
cutscene --config /task/cutscene.verify.toml check --out-dir /tmp/verify/final --task {task_id} --compact >/tmp/checks.json || true
"""
    + "status=0\n"
    + CHECKS_OK.rstrip("\n")
    + """ || status=1
python3 -c "import sys; from cutscene.bench.harbor import verify_revision; sys.exit(verify_revision(sys.argv[1:]))" "$here" /task /tmp/verify/final /tmp/verify || status=1
exit $status
"""
)
"""The revision verifier. ``verify_revision`` calls ``revision_checks`` through ``revision_checks_from_files``."""

TEST_POST = (
    """#!/bin/sh
# Renders the agent's post with cutscene and runs the carousel checks. Exit 0 when every hard check passes.
set -e
cd /task
"""
    + VERIFY_CONFIG
    + """cutscene --config /task/cutscene.verify.toml photo render post.json --out /tmp/verify/final --overwrite >/tmp/render.json
cutscene --config /task/cutscene.verify.toml photo check /tmp/verify/final --task {task_id} >/tmp/checks.json
"""
    + CHECKS_OK
)


def _task_toml(task: Task, canary: str) -> str:
    minutes = task.limits.minutes
    return (
        "\n".join(
            [
                f"# {canary}",
                'version = "1.0"',
                "",
                "[metadata]",
                'author_name = "cutscene"',
                f'difficulty = "{"hard" if (task.expert_time_estimate_min or 0) >= 30 else "medium"}"',
                'category = "video-editing"',
                f'tags = ["cutscene", "{task.spec.format}", "{task.family or "aesthetic"}"]',
                f"expert_time_estimate_min = {task.expert_time_estimate_min or 0}",
                "",
                "[agent]",
                f"timeout_sec = {int(minutes * 60)}",
                "",
                "[verifier]",
                "timeout_sec = 1200",
                "",
            ]
        )
        + "\n"
    )


def _write(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def export_harbor(task: Task, out_dir: Path, *, config: Config) -> Path:
    """Write ``<out_dir>/<task id>/`` as a Harbor task folder and return it. An existing folder is replaced."""
    canary = canary_line()
    target = Path(out_dir) / task.id
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    source = task_folder(task)
    kind = deliverable_kind(task)
    with tempfile.TemporaryDirectory(prefix="cutscene-harbor-") as tmp:
        footage = synthetic_set(Path(tmp))
        brief = instruction(
            task, variant="tooled", profile=DEFAULT_PROFILE, footage=footage, guide=True
        )
        shutil.rmtree(footage.root, ignore_errors=True)
    _write(target / "instruction.md", brief.rstrip() + f"\n\n<!-- {canary} -->\n")
    _write(target / "task.toml", _task_toml(task, canary))
    dockerfile = DOCKERFILE.format(repository=REPOSITORY_URL)
    if kind == "revision":
        dockerfile += DOCKERFILE_BASE
        for folder in (target / "environment" / "base", target / "tests" / "base"):
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("edl.json", "notes.json"):
                shutil.copyfile(source / "base" / name, folder / name)
    _write(target / "environment" / "Dockerfile", dockerfile)
    _write(target / "environment" / "cutscene.toml", HARBOR_TOML)
    shutil.copyfile(source / "task.toml", target / "environment" / "task.toml")
    solution = source / "solution"
    (target / "solution").mkdir(parents=True, exist_ok=True)
    if solution.is_dir():
        for path in sorted(solution.iterdir()):
            if path.is_file():
                shutil.copyfile(path, target / "solution" / path.name)
    _write(target / "solution" / "solve.sh", SOLVE_SH, executable=True)
    test = {"post": TEST_POST, "revision": TEST_REVISION}.get(kind, TEST_EDL)
    _write(target / "tests" / "test.sh", test.format(task_id=task.id), executable=True)
    shutil.copyfile(source / "task.toml", target / "tests" / "task.toml")
    if (source / "checks.toml").is_file():
        shutil.copyfile(source / "checks.toml", target / "tests" / "checks.toml")
    _ = config
    return target


def verify_revision(argv: Sequence[str]) -> int:
    """The Harbor verifier's revision step: ``<tests dir> <task dir> <revised render dir> <work dir>``.

    Scores the four revision checks of :func:`revision.revision_checks` with
    the base edit list and notes from ``<tests dir>/base`` (the harness's
    copies, which the agent never had write access to), the agent's
    ``<task dir>/edl.json`` and only the ``answers`` of its
    ``<task dir>/notes.json``. When every note is a ``music`` note the voice
    stems are compared: the base cut is rendered again from the harness's
    copy into ``<work dir>/base`` and its receipt is compared with the
    revised render's. Prints one JSON line of outcomes and returns 1 when any
    hard outcome is false or a file is missing, else 0.
    """
    from cutscene.core import edl as e
    from cutscene.errors import CutsceneError

    from .revision import all_music, revision_checks_from_files, scored_notes

    if len(argv) != 4:
        sys.stderr.write(
            "verify_revision takes 4 arguments: tests dir, task dir, render dir, work dir\n"
        )
        return 2
    tests_dir, task_dir, render_dir, work_dir = (Path(a).resolve() for a in argv)
    base_edl = tests_dir / "base" / "edl.json"
    base_notes = tests_dir / "base" / "notes.json"
    revised_path = task_dir / "edl.json"
    answered = task_dir / "notes.json"
    try:
        revised = e.load_edl(json.loads(revised_path.read_text(encoding="utf-8")))
        base_receipt: Path | None = None
        if all_music(scored_notes(base_notes, answered)):
            from cutscene.core.render import render

            cfg = explicit_config(
                [task_dir, tests_dir],
                work_dir,
                base_dir=task_dir,
                cache_dir=work_dir / ".cache",
            )
            render(str(base_edl), work_dir / "base", config=cfg, draft=False, overwrite=True)
            base_receipt = work_dir / "base" / "receipt.json"
        outcomes = revision_checks_from_files(
            base_edl,
            base_notes,
            revised,
            answered,
            base_receipt=base_receipt,
            revised_receipt=render_dir / "receipt.json",
        )
    except (OSError, ValueError, CutsceneError) as exc:
        message = exc.message if isinstance(exc, CutsceneError) else str(exc)
        print(json.dumps({"ok": False, "error": message[:400]}))
        return 1
    ok = all(o.ok is not False for o in outcomes if o.hard)
    print(json.dumps({"ok": ok, "checks": {o.name: o.ok for o in outcomes}}, separators=(",", ":")))
    return 0 if ok else 1

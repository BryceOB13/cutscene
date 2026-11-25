"""Two analyses of one file at once must not share scratch files.

The integration run found ``reference_analyze`` failing with
``FileNotFoundError`` when three profiles analyzed the same clip in parallel:
each call deleted and remade the one ``work`` folder the others were using.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from cutscene.reference import measure


def test_each_call_gets_its_own_work_folder(tmp_path: Path) -> None:
    first = measure._work_folder(tmp_path / "ref", "work")
    second = measure._work_folder(tmp_path / "ref", "work")
    assert first != second and first.is_dir() and second.is_dir()


def test_parallel_writes_of_one_file_all_land(tmp_path: Path) -> None:
    target = tmp_path / "ref" / "style.json"
    errors: list[BaseException] = []

    def write(n: int) -> None:
        try:
            for _ in range(50):
                measure._write_json(target, json.dumps({"writer": n}))
        except BaseException as exc:  # noqa: BLE001 - the test collects every failure
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert json.loads(target.read_text(encoding="utf-8"))["writer"] in range(4)
    assert not list(target.parent.glob("*.tmp"))

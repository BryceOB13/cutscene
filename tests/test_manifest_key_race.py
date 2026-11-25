"""Concurrent first use of the manifest key.

The integration run found a draft render refused with ``link_in_the_way`` on
``<cache>/manifest/key``: three profiles rendered at once, one call published
the key (a hard link, then the temporary name removed) and another read it in
between, when it had two links.
"""

from __future__ import annotations

import threading
from pathlib import Path

from cutscene.config import Config, explicit_config


def _make_key(config: Config, keys: list[bytes], errors: list[BaseException]) -> None:
    try:
        keys.append(config.manifest_key())
    except BaseException as exc:  # noqa: BLE001 - the test collects every failure
        errors.append(exc)


def test_threads_that_make_the_key_at_once_all_read_it(tmp_path: Path) -> None:
    for round_ in range(20):
        root = tmp_path / f"r{round_}"
        root.mkdir()
        config = explicit_config([root], root / "out", base_dir=root, env={})
        keys: list[bytes] = []
        errors: list[BaseException] = []
        threads = [
            threading.Thread(target=_make_key, args=(config, keys, errors)) for _ in range(6)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        assert len(set(keys)) == 1 and len(keys[0]) == 32

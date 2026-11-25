"""The talking_head task end to end on the generated set (module B1): the solution passes, the broken control fails.

One task per file keeps each file under the 60 s limit of docs/internals/contracts.md section 11.
"""

from __future__ import annotations

from typing import Any

import pytest
from _b1_fixtures import assert_task_controls, needs_ffmpeg, profiles_module

__all__ = ["profiles_module"]


@pytest.mark.slow
@needs_ffmpeg
def test_talking_head_solution_passes_and_broken_control_fails(
    tmp_path: Any, profiles_module: Any
) -> None:
    assert_task_controls(tmp_path, "talking_head", profiles_module)

"""The ``broken`` adapter: copies the task's negative control (``tasks/<id>/broken/``). No model, no network.

Its runs must fail the checks the task names in ``must_fail``; the task tests
hold that for every task on the generated set.
"""

from __future__ import annotations

from .oracle import OracleAdapter

__all__ = ["BrokenAdapter"]


class BrokenAdapter(OracleAdapter):
    """Copies ``tasks/<id>/broken/``."""

    name = "broken"
    folder = "broken"

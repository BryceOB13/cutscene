"""The edl/1 freeze rule: a rendering field stays only while the renderer implements it and a fixture uses it.

DESIGN.md section 5.5: until the v0.1.0 tag, a field that the renderer does not
implement, or that no fixture renders, is removed from edl/1. It is not kept
and refused. These tests are the gate. When one fails, either implement the
feature (and add it to ``cutscene.core.render.RENDERED_FEATURES``) or delete
its field from ``cutscene.core.edl`` together with its ``FEATURES`` entry.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from cutscene.core import edl as e


def _example_features(repo_root: Path) -> dict[str, list[str]]:
    used: dict[str, list[str]] = {}
    for path in sorted((repo_root / "examples" / "edl").glob("*.json")):
        doc = e.Edl.model_validate(json.loads(path.read_text(encoding="utf-8")))
        for feature in e.features_used(doc):
            used.setdefault(feature, []).append(path.name)
    return used


def test_every_feature_has_an_example_edit(repo_root: Path) -> None:
    used = _example_features(repo_root)
    missing = [name for name in e.FEATURES if name not in used]
    assert not missing, (
        f"no example edit under examples/edl/ uses: {', '.join(missing)}. "
        "Add one, or delete the field from edl/1."
    )


def test_feature_names_are_known_and_described() -> None:
    assert len(e.FEATURES) == len(set(e.FEATURES))
    for name, where in e.FEATURES.items():
        assert "." in name and name == name.lower()
        assert where and not where.endswith(".")


def test_features_used_reports_only_table_names(repo_root: Path) -> None:
    assert set(_example_features(repo_root)) <= set(e.FEATURES)


def test_renderer_implements_every_feature() -> None:
    """Active once the renderer lands: a feature it does not render must leave the schema."""
    render = importlib.import_module("cutscene.core.render")
    rendered = getattr(render, "RENDERED_FEATURES", None)
    if rendered is None:
        pytest.skip("cutscene.core.render does not export RENDERED_FEATURES yet")
    unknown = sorted(set(rendered) - set(e.FEATURES))
    assert not unknown, f"RENDERED_FEATURES names features edl/1 does not have: {unknown}"
    missing = [name for name in e.FEATURES if name not in rendered]
    assert not missing, (
        f"edl/1 has fields the renderer does not implement: {', '.join(missing)}. "
        "Implement them or delete the fields from cutscene.core.edl; do not refuse them at run time."
    )

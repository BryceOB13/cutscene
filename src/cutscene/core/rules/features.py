"""Rule on the freeze: every feature an edit uses must be one the renderer implements.

Rule ``feature_not_rendered``. ``edl.features_used`` lists the optional
rendering features a document uses with their pointers; the renderer's
``RENDERED_FEATURES`` (M5) lists the ones it implements. A field the renderer
would ignore is an error, so no field is ever dropped without a word.
"""

from __future__ import annotations

from cutscene.core.edl import FEATURES, features_used
from cutscene.core.rules.base import RuleContext

__all__ = ["run"]


def run(ctx: RuleContext) -> None:
    """Report every use of a feature outside ``RENDERED_FEATURES``."""
    if ctx.rendered is None:
        return
    for name, paths in sorted(features_used(ctx.edl).items()):
        if name in ctx.rendered:
            continue
        for path in paths:
            ctx.error(
                path,
                "feature_not_rendered",
                f"{name} ({FEATURES.get(name, name)}) is not rendered by this build",
                f"remove {FEATURES.get(name, name)} at {path}",
            )

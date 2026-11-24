"""Rules on looks: options each allowlisted filter takes, and LUT files.

Rule ``look_options``. The filter allowlist itself is enforced by the schema
(``LOOK_FILTERS``); the options each filter takes come from
``cutscene.core.looks.check_look`` (M6), the same test the renderer applies
when it builds the filter chain. A LUT must be a ``.cube`` file. ``look_exists``
lives in ``refs``.
"""

from __future__ import annotations

import re

from cutscene.core.edl import Look
from cutscene.core.rules.base import RuleContext
from cutscene.schemas.base import pointer

__all__ = ["run"]

_ARG = re.compile(r"^/filters/(\d+)/args/([^/]+)$")


def _fix(ctx: RuleContext, look: Look, rel: str) -> str:
    match = _ARG.match(rel)
    if match is None:
        return "remove that value"
    index, option = int(match.group(1)), match.group(2)
    if index >= len(look.filters):
        return f"remove {option}"
    name = look.filters[index].name
    allowed = sorted((ctx.look_options or {}).get(name, frozenset()))
    if option in allowed:
        return f"set {option} to a value the message allows, or remove it"
    if allowed:
        shown = ", ".join(allowed[:12]) + (" ..." if len(allowed) > 12 else "")
        return f"remove {option}; {name} takes {shown}"
    return f"remove {option}"


def run(ctx: RuleContext) -> None:
    """Check every look's filters and LUT."""
    for look_id, look in ctx.edl.looks.items():
        problems = ctx.check_look(look) if ctx.check_look is not None else []
        rels = [rel if rel.startswith("/") or not rel else "/" + rel for rel, _ in problems]
        if look.lut is not None and not look.lut.lower().endswith(".cube") and "/lut" not in rels:
            ctx.error(
                pointer("looks", look_id, "lut"),
                "look_options",
                f"LUT {look.lut} is not a .cube file",
                "convert the LUT to a .cube file and point lut at it",
            )
        for rel, (_, problem) in zip(rels, problems, strict=True):
            fix = (
                "convert the LUT to a .cube file and point lut at it"
                if rel == "/lut"
                else _fix(ctx, look, rel)
            )
            ctx.error(pointer("looks", look_id) + rel, "look_options", problem, fix)

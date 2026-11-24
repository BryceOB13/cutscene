"""Rules on names: unique ids, and references to sources, looks and segments that exist.

Rules: ``unique_ids``, ``source_exists``, ``look_exists``, and the part of
``anchor_resolves`` that covers a rendition's crop override naming a segment.
"""

from __future__ import annotations

from collections.abc import Iterable

from cutscene.core.edl import CardSegment, ClipOverlay, ClipSegment, StillSegment
from cutscene.core.rules.base import RuleContext
from cutscene.schemas.base import pointer

__all__ = ["one_of", "run"]


def one_of(names: Iterable[str], limit: int = 8) -> str:
    """``a, b, c`` with at most ``limit`` names and a count of the rest."""
    items = list(names)
    head = ", ".join(items[:limit])
    if len(items) > limit:
        head += f" and {len(items) - limit} more"
    return head or "(none)"


def _free_id(taken: set[str], base: str) -> str:
    for n in range(2, 1000):
        candidate = f"{base}_{n}"[:64]
        if candidate not in taken:
            return candidate
    return base + "_x"


def _unique_ids(ctx: RuleContext) -> None:
    edl = ctx.edl
    groups: list[tuple[str, list[tuple[int, str | None]]]] = [
        ("segment", [(i, seg.id) for i, seg in enumerate(edl.video)]),
        ("rendition", [(i, r.id) for i, r in enumerate(edl.renditions)]),
        ("overlay", [(i, ov.id) for i, ov in enumerate(edl.overlays)]),
    ]
    lists = {"segment": "video", "rendition": "renditions", "overlay": "overlays"}
    for what, items in groups:
        taken = {name for _, name in items if name is not None}
        first: dict[str, int] = {}
        for index, name in items:
            if name is None:
                continue
            if name in first:
                new = _free_id(taken, name)
                taken.add(new)
                ctx.error(
                    pointer(lists[what], index, "id"),
                    "unique_ids",
                    f"{what} id {name!r} is already used by {lists[what]}/{first[name]}",
                    f'set id to "{new}"',
                )
            else:
                first[name] = index


def _source_exists(ctx: RuleContext) -> None:
    edl = ctx.edl
    known = sorted(edl.sources)
    users: list[tuple[str, str, str]] = []
    for i, seg in enumerate(edl.video):
        if isinstance(seg, (ClipSegment, StillSegment)):
            users.append((pointer("video", i, "source"), seg.source, seg.kind))
    for i, ov in enumerate(edl.overlays):
        if isinstance(ov, ClipOverlay):
            users.append((pointer("overlays", i, "source"), ov.source, "cutaway"))
    for path, source, kind in users:
        if source in edl.sources:
            continue
        ctx.bad_sources.add(source)
        fix = (
            f"set source to one of: {one_of(known)}"
            if known
            else f'add sources.{source} with the path of its file, for example {{"path": "clips/{source}.mp4"}}'
        )
        ctx.error(
            path, "source_exists", f"{kind} names source {source!r}, which is not in sources", fix
        )


def _look_exists(ctx: RuleContext) -> None:
    edl = ctx.edl
    known = sorted(edl.looks)
    users: list[tuple[str, str]] = []
    for i, seg in enumerate(edl.video):
        if isinstance(seg, (ClipSegment, StillSegment)) and seg.look is not None:
            users.append((pointer("video", i, "look"), seg.look))
    for i, ov in enumerate(edl.overlays):
        if isinstance(ov, ClipOverlay) and ov.look is not None:
            users.append((pointer("overlays", i, "look"), ov.look))
    for path, look in users:
        if look in edl.looks:
            continue
        fix = (
            f"set look to one of: {one_of(known)}, or add looks.{look}"
            if known
            else f'add looks.{look}, for example {{"intent": "Warmer.", "filters": [{{"name": "eq", "args": {{"contrast": 1.05}}}}]}}, or remove look'
        )
        ctx.error(path, "look_exists", f"look {look!r} is not in looks", fix)


def _override_targets(ctx: RuleContext) -> None:
    edl = ctx.edl
    ids = {seg.id: seg for seg in edl.video}
    pictures = [seg.id for seg in edl.video if not isinstance(seg, CardSegment)]
    for r, rend in enumerate(edl.renditions):
        for seg_id in rend.crops:
            path = pointer("renditions", r, "crops", seg_id)
            seg = ids.get(seg_id)
            if seg is None:
                ctx.error(
                    path,
                    "anchor_resolves",
                    f"rendition {rend.id} has a crop for segment {seg_id!r}, which does not exist",
                    f"key the crop by a segment id: {one_of(pictures)}",
                )
            elif isinstance(seg, CardSegment):
                ctx.error(
                    path,
                    "anchor_resolves",
                    f"rendition {rend.id} has a crop for card {seg_id!r}, which has no picture to crop",
                    f"remove crops.{seg_id}",
                )


def run(ctx: RuleContext) -> None:
    """Run the naming rules."""
    _unique_ids(ctx)
    _source_exists(ctx)
    _look_exists(ctx)
    _override_targets(ctx)

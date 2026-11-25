"""Context packs: load, brief, import and derive. Module M10 (docs/internals/contracts.md section 6).

A context pack is a folder that holds what past work says about how a person
or a studio edits (layout in :mod:`cutscene.schemas.pack`):

- :mod:`cutscene.packs.load`: :func:`find_pack`, :func:`load_pack`,
  :func:`pack_for`, :func:`check_pack` and the ``load_context`` tool.
- :mod:`cutscene.packs.brief`: :func:`render_brief`, the pack's section of an
  agent's brief, :func:`write_context` (``context/1``), and the ``pack brief``
  and ``pack check`` commands.
- :mod:`cutscene.packs.derive`: :func:`measure_edl_style`, the one definition
  of every style target, :func:`derive_style` and :func:`merge_style`.
- :mod:`cutscene.packs.importer`: :func:`import_timeline` and the
  ``pack import`` command.
- :mod:`cutscene.packs.example`: the generator of the example pack's drawn
  and generated files.
"""

from cutscene.packs.brief import Brief, ContextFile, render_brief, write_context
from cutscene.packs.derive import derive_style, measure_edl_style, merge_style
from cutscene.packs.importer import import_timeline
from cutscene.packs.load import check_pack, find_pack, load_pack, pack_for

__all__ = [
    "Brief",
    "ContextFile",
    "check_pack",
    "derive_style",
    "find_pack",
    "import_timeline",
    "load_pack",
    "measure_edl_style",
    "merge_style",
    "pack_for",
    "render_brief",
    "write_context",
]

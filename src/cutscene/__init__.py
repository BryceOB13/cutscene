"""cutscene: let a coding agent edit real video and photos without generating pixels.

The agent writes an edit decision list in edl/1. A deterministic ffmpeg renderer
turns it into files and writes one provenance row per output frame. Checks run
on the rendered files.
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]

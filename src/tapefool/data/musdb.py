"""P3 prepare-musdb.

Seeded non-overlapping excerpts above the RMS floor, with matching stem windows.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("prepare-musdb", "step 4 (P3)")

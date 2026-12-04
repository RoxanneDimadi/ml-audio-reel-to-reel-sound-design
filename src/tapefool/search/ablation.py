"""P6 ablation.

Drop each active effect from the best chain; drop in mean P(tape) and fpr with CIs.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("ablation", "step 7 (P6)")

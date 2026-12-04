"""P7 listening-analyze.

Per-listener tape rates per condition, each listener's agreement with the detector and
with the other listener (Cohen's kappa). Descriptive only: two listeners.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("listening-analyze", "step 8 (P7)")

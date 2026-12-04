"""P2 inspect.

Per subset/split pair counts, sample rates, channels, durations; outputs/data_report.{md,json}.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("inspect", "step 3 (P2)")

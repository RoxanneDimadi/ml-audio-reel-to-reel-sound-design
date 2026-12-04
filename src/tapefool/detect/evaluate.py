"""P5 eval-baseline.

One-time Aalto test evaluation with bootstrap CIs, DeLong and McNemar (Holm).
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("eval-baseline", "step 6 (P5)")

"""P4 train-detectors.

StandardScaler + L2 logistic regression per embedder, GroupKFold by pair_id; select on val.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("train-detectors", "step 5 (P4)")

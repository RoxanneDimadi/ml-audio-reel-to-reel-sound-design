"""P3 preprocess-aalto.

Pair, align, resample, segment, loudness-normalize, validate, leakage test.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("preprocess-aalto", "step 4 (P3)")

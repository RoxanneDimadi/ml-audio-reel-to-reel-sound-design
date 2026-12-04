"""P6 fool-test.

Best chain once on MUSDB18 test; fool rate (fpr), McNemar, Wilcoxon, transfer.
Conditions: unprocessed, the Optuna chain, every available plugin preset (plugins.presets),
and the tuned plugin preset if plugin-search ran. Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("fool-test", "step 7 (P6)")

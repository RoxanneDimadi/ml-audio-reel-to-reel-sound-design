"""P6 optuna-search.

TPE, SQLite storage, maximize mean P(tape) on fixed MUSDB18 train excerpts.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("optuna-search", "step 7 (P6)")

"""P6 plugin-search (optional, ``plugins.search.enabled``).

Optuna (TPE, SQLite storage) over a plugin's own parameters, maximizing mean P(tape) from the
primary detector on MUSDB18 **train** excerpts only. The best settings become preset
``<name>_tuned``, which ``fool-test`` scores once on the test songs beside the by-ear presets.
Search space: ``tapefool.effects.plugin.plugin_search_space``.
Not written yet: it needs the trained detectors (build step 7).
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    if not cfg.get_path("plugins.search.enabled", False):
        print("plugins.search.enabled is false; nothing to do.")
        return
    raise not_implemented("plugin-search", "step 7 (P6)")

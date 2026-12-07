"""P6 plugin-search (optional, ``plugins.search.enabled``).

Optuna (TPE, SQLite storage) over a plugin's own parameters, maximizing mean P(tape) from the
search detector on MUSDB18 **train** excerpts only. The best settings become preset
``<name>_tuned`` (``outputs/plugins/<name>_tuned.json``), which ``fool-test`` scores once on the
test songs beside the by-ear presets. Search space: ``tapefool.effects.plugin.plugin_search_space``.

When the search is disabled or the plugin is not installed, the stage records why and exits
cleanly, so ``tapefool all`` keeps going.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from tapefool.config import Config
from tapefool.effects.plugin import (
    PluginUnavailableError,
    apply_preset,
    load_preset,
    plugin_search_space,
    preset,
    sample_plugin_params,
    set_params,
)
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.optuna_search import storage_url
from tapefool.search.scoring import Scorer, load_pool, rq2_detectors

log = logging.getLogger(__name__)


def run(cfg: Config) -> None:
    out = cfg.path("outputs") / "plugins"
    out.mkdir(parents=True, exist_ok=True)
    ps = cfg.get_path("plugins.search")
    status = out / "plugin_search_status.json"
    if not ps.get("enabled"):
        status.write_text(
            json.dumps({"ran": False, "reason": "plugins.search.enabled is false"}),
            encoding="utf-8",
        )
        print("plugin-search skipped: plugins.search.enabled is false")
        return
    base = preset(cfg, ps["preset"])
    try:
        plugin = load_preset(base)
    except PluginUnavailableError as exc:
        status.write_text(json.dumps({"ran": False, "reason": str(exc)}), encoding="utf-8")
        print(f"plugin-search skipped: {exc}")
        return

    import optuna

    seed = int(cfg["seed"])
    set_global_seed(seed)
    sr = int(cfg.get_path("audio.base_sr"))
    space = plugin_search_space(plugin, list(ps.get("tune_params") or []))
    scorer = Scorer(cfg, rq2_detectors(cfg)[0])
    pool = load_pool(cfg, "train")
    rng = np.random.default_rng(seed + 1)
    idx = rng.choice(
        len(pool.ids), size=min(int(ps["excerpts_per_trial"]), len(pool.ids)), replace=False
    )
    clips = pool.take(idx).clean

    def objective(trial: optuna.Trial) -> float:
        params = {**base.params, **sample_plugin_params(trial, space)}
        set_params(plugin, params)
        y = [np.atleast_2d(apply_preset(plugin, x, sr, cfg))[0] for x in clips]
        return float(scorer.proba(y).mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=str(ps["study_name"]),
        storage=storage_url(cfg),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=True,
    )
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if int(ps["n_trials"]) - done > 0:
        study.optimize(objective, n_trials=int(ps["n_trials"]) - done)
    tuned = {**base.params, **{k.removeprefix("plugin."): v for k, v in study.best_params.items()}}
    payload = {
        "name": f"{base.name}_tuned",
        "path": base.path,
        "params": tuned,
        "best_mean_p_tape": study.best_value,
        "n_trials": len(study.trials),
    }
    (out / f"{base.name}_tuned.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    status.write_text(json.dumps({"ran": True, "preset": payload["name"]}), encoding="utf-8")
    write_run_info(out / "plugin_search_run", cfg, "plugin-search", {"best": study.best_value})
    print(json.dumps(payload, indent=2, default=str))


__all__ = ["run"]

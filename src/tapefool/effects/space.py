"""The effects search space, read from ``chain.effects`` in the config.

A chain is ``{effect: {"on": bool, <param>: value, ...}}`` for every effect in ``chain.order``.
Two samplers share one definition: Optuna (categorical on/off per effect, conditional params,
log scale for frequencies and times) and uniform random (for the random-chain study).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tapefool.config import Config

Chain = dict[str, dict[str, Any]]


def ranges(cfg: Config) -> dict[str, dict[str, tuple[float, float]]]:
    """{effect: {param: (low, high)}} from the config, ignoring flags such as ``log``."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for effect in cfg.get_path("chain.order"):
        spec = cfg.get_path(f"chain.effects.{effect}")
        out[effect] = {
            k: (float(v[0]), float(v[1])) for k, v in spec.items() if isinstance(v, list)
        }
    return out


def _is_log(cfg: Config, effect: str, param: str, low: float) -> bool:
    spec = cfg.get_path(f"chain.effects.{effect}")
    log_params = set(cfg.get_path("chain.log_scale_params"))
    return low > 0 and (param in log_params or (spec.get("log") is True and param.endswith("hz")))


def sample_optuna(trial: Any, cfg: Config) -> Chain:
    """Sample a chain from an Optuna trial."""
    chain: Chain = {}
    for effect, params in ranges(cfg).items():
        on = trial.suggest_categorical(f"{effect}.on", [True, False])
        chain[effect] = {"on": on}
        if on:
            for p, (lo, hi) in params.items():
                chain[effect][p] = trial.suggest_float(
                    f"{effect}.{p}", lo, hi, log=_is_log(cfg, effect, p, lo)
                )
    return chain


def sample_random(rng: np.random.Generator, cfg: Config, p_on: float) -> Chain:
    """Uniform random chain (log-uniform where the Optuna space is log scale)."""
    chain: Chain = {}
    for effect, params in ranges(cfg).items():
        on = bool(rng.random() < p_on)
        chain[effect] = {"on": on}
        for p, (lo, hi) in params.items():
            if _is_log(cfg, effect, p, lo):
                val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                val = rng.uniform(lo, hi)
            chain[effect][p] = float(val)  # sampled even when off, for a fixed-width table
    return chain


def all_off(cfg: Config) -> Chain:
    return {effect: {"on": False} for effect in cfg.get_path("chain.order")}


def from_optuna_params(params: dict[str, Any], cfg: Config) -> Chain:
    """Rebuild a chain from ``study.best_params``-style flat keys."""
    chain = all_off(cfg)
    for key, val in params.items():
        effect, p = key.split(".", 1)
        chain[effect][p] = val
    return chain


def flatten(chain: Chain) -> dict[str, float]:
    """Surrogate features: ``<effect>.on`` (0/1) and ``<effect>.<param>`` (NaN when off)."""
    out: dict[str, float] = {}
    for effect, spec in chain.items():
        on = bool(spec.get("on"))
        out[f"{effect}.on"] = float(on)
        for p, v in spec.items():
            if p != "on":
                out[f"{effect}.{p}"] = float(v) if on else float("nan")
    return out

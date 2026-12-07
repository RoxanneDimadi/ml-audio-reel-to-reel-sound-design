"""Audio plugins (VST3/AU) via ``pedalboard.load_plugin``: named presets and a tunable space.

Presets live in ``plugins.presets`` in the config (name, path, params). ``tapefool plugin-info``
writes each plugin's parameter names, types and ranges so by-ear settings can be copied into a
preset. ``plugin_search_space`` turns a plugin's parameters into an Optuna space for the optional
``plugin-search`` stage.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tapefool.config import Config
from tapefool.loudness import normalize
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)


class PluginUnavailableError(RuntimeError):
    """The plugin path is unset or the plugin cannot be loaded on this system."""


@dataclass
class Preset:
    name: str
    path: str
    params: dict[str, Any] = field(default_factory=dict)


def presets(cfg: Config) -> list[Preset]:
    out = [Preset(p["name"], str(p.get("path") or ""), dict(p.get("params") or {}))
           for p in cfg.get_path("plugins.presets", [])]  # fmt: skip
    names = [p.name for p in out]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate plugin preset names: {names}")
    return out


def preset(cfg: Config, name: str) -> Preset:
    for p in presets(cfg):
        if p.name == name:
            return p
    raise KeyError(f"No plugin preset named '{name}' in plugins.presets")


def load_plugin(path: str) -> Any:
    if not path:
        raise PluginUnavailableError("plugin path is not set (e.g. CHOWTAPE_VST3_PATH in .env)")
    if not Path(path).exists():
        raise PluginUnavailableError(f"plugin not found at {path}")
    import pedalboard as pb

    try:
        return pb.load_plugin(path)
    except Exception as exc:  # noqa: BLE001 - surface any loader failure with its reason
        raise PluginUnavailableError(f"Could not load {path}: {type(exc).__name__}: {exc}") from exc


def set_params(plugin: Any, params: dict[str, Any]) -> None:
    for name, value in params.items():
        if name not in plugin.parameters:
            known = ", ".join(sorted(plugin.parameters))
            raise PluginUnavailableError(f"Plugin has no parameter '{name}'. Known: {known}")
        setattr(plugin, name, value)


def load_preset(p: Preset) -> Any:
    plugin = load_plugin(p.path)
    set_params(plugin, p.params)
    return plugin


def load_chowtape(path: str, params: dict[str, Any] | None = None) -> Any:
    """Backwards-compatible helper: load one plugin and apply ``params``."""
    return load_preset(Preset("chowtape", path, params or {}))


def describe(plugin: Any) -> list[dict[str, Any]]:
    """Name, type, current value and range/choices for every parameter."""
    rows = []
    for name, param in plugin.parameters.items():
        ptype = getattr(param, "type", None)
        rows.append({
            "name": name,
            "type": getattr(ptype, "__name__", str(ptype or "")),
            "value": getattr(plugin, name),
            "min": getattr(param, "min_value", None),
            "max": getattr(param, "max_value", None),
            "choices": list(getattr(param, "valid_values", []) or []),
            "units": getattr(param, "units", None),
        })  # fmt: skip
    return rows


def describe_parameters(plugin: Any, out_path: Path) -> None:
    """Write the parameter table as text (one row per parameter)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{r['name']}\ttype={r['type']}\tvalue={r['value']!r}\tmin={r['min']}\tmax={r['max']}"
        f"\tchoices={r['choices']}\tunits={r['units']}"
        for r in describe(plugin)
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plugin_search_space(plugin: Any, tune: list[str]) -> dict[str, dict[str, Any]]:
    """{param: spec} for Optuna: float (min, max), bool, or categorical choices."""
    space: dict[str, dict[str, Any]] = {}
    for r in describe(plugin):
        if tune and r["name"] not in tune:
            continue
        if r["type"] == "bool" or isinstance(r["value"], bool):
            space[r["name"]] = {"kind": "bool"}
        elif r["choices"] and not isinstance(r["value"], (int, float)):
            space[r["name"]] = {"kind": "choice", "choices": r["choices"]}
        elif r["min"] is not None and r["max"] is not None and r["max"] > r["min"]:
            space[r["name"]] = {"kind": "float", "low": float(r["min"]), "high": float(r["max"])}
    missing = sorted(set(tune) - set(space))
    if missing:
        raise PluginUnavailableError(f"Cannot tune {missing}: unknown or non-numeric parameters")
    return space


def sample_plugin_params(trial: Any, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, spec in space.items():
        key = f"plugin.{name}"
        if spec["kind"] == "bool":
            out[name] = trial.suggest_categorical(key, [True, False])
        elif spec["kind"] == "choice":
            out[name] = trial.suggest_categorical(key, spec["choices"])
        else:
            out[name] = trial.suggest_float(key, spec["low"], spec["high"])
    return out


def apply_plugin(plugin: Any, audio: np.ndarray, sr: int) -> np.ndarray:
    return plugin(np.atleast_2d(audio).astype(np.float32), sr, reset=True).astype(np.float32)


def apply_preset(plugin: Any, audio: np.ndarray, sr: int, cfg: Config) -> np.ndarray:
    """Run the plugin, then loudness-normalize and peak-guard like every other condition."""
    y = apply_plugin(plugin, audio, sr)
    return normalize(
        y, sr, cfg.get_path("loudness.target_lufs"), cfg.get_path("loudness.max_peak_dbfs")
    )


def run_info_stage(cfg: Config) -> None:
    """Stage ``plugin-info``: list every preset's plugin parameters, or why it is unavailable."""
    out = cfg.path("outputs") / "plugins"
    out.mkdir(parents=True, exist_ok=True)
    status = {}
    for p in presets(cfg):
        try:
            plugin = load_preset(p)
        except PluginUnavailableError as exc:
            status[p.name] = {"available": False, "reason": str(exc)}
            log.warning("%s: %s", p.name, exc)
            continue
        describe_parameters(plugin, out / f"{p.name}_params.txt")
        status[p.name] = {"available": True, "path": p.path, "params_set": p.params,
                          "parameters": describe(plugin)}  # fmt: skip
        log.info("%s: %d parameters -> %s", p.name, len(plugin.parameters),
                 out / f"{p.name}_params.txt")  # fmt: skip
    (out / "presets.json").write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    write_run_info(out, cfg, "plugin-info")

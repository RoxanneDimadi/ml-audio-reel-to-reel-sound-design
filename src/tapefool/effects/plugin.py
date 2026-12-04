"""Optional CHOW Tape Model plugin (VST3) via ``pedalboard.load_plugin``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class PluginUnavailable(RuntimeError):
    """The plugin path is unset or the plugin cannot be loaded on this system."""


def load_chowtape(path: str, params: dict[str, Any] | None = None) -> Any:
    if not path:
        raise PluginUnavailable("CHOWTAPE_VST3_PATH is not set; the plugin comparison is skipped")
    import pedalboard as pb

    try:
        plugin = pb.load_plugin(path)
    except Exception as exc:  # noqa: BLE001 - surface any loader failure with its reason
        raise PluginUnavailable(f"Could not load {path}: {type(exc).__name__}: {exc}") from exc
    for name, value in (params or {}).items():
        if name not in plugin.parameters:
            raise PluginUnavailable(f"CHOWTape has no parameter '{name}'")
        setattr(plugin, name, value)
    return plugin


def describe_parameters(plugin: Any, out_path: Path) -> None:
    """Write each parameter's name, current value and range to a text file."""
    lines = []
    for name, param in plugin.parameters.items():
        rng = getattr(param, "range", None)
        lines.append(f"{name}\tvalue={getattr(plugin, name)!r}\trange={rng!r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def apply_plugin(plugin: Any, audio: np.ndarray, sr: int) -> np.ndarray:
    return plugin(np.atleast_2d(audio).astype(np.float32), sr, reset=True).astype(np.float32)

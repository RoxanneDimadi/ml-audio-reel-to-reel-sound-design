from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import pytest

from tapefool.config import load_config
from tapefool.effects import plugin as plugin_mod


class FakePlugin:
    """Stands in for a loaded VST3: parameters with ranges, callable on audio."""

    def __init__(self) -> None:
        self.parameters = {
            "drive": SimpleNamespace(type=float, min_value=0.0, max_value=1.0, valid_values=[]),
            "bypass": SimpleNamespace(type=bool, min_value=None, max_value=None, valid_values=[]),
            "mode": SimpleNamespace(type=str, min_value=None, max_value=None,
                                    valid_values=["Hysteresis", "Linear"]),
        }  # fmt: skip
        self.drive, self.bypass, self.mode = 0.5, False, "Hysteresis"

    def __call__(self, audio, sr, reset=True):
        return np.tanh((1 + 10 * self.drive) * audio)


@pytest.fixture
def cfg(clean_env: Path, repo_root: Path):
    return load_config(repo_root / "configs/default.yaml", env_file=None)


def test_presets_from_config(cfg) -> None:
    names = [p.name for p in plugin_mod.presets(cfg)]
    assert names == ["chowtape_default"]
    assert plugin_mod.preset(cfg, "chowtape_default").path == ""


def test_unset_or_missing_path_reported(tmp_path: Path) -> None:
    with pytest.raises(plugin_mod.PluginUnavailableError, match="not set"):
        plugin_mod.load_plugin("")
    with pytest.raises(plugin_mod.PluginUnavailableError, match="not found"):
        plugin_mod.load_plugin(str(tmp_path / "nope.vst3"))


def test_set_params_and_unknown_name() -> None:
    fake = FakePlugin()
    plugin_mod.set_params(fake, {"drive": 0.9})
    assert fake.drive == 0.9
    with pytest.raises(plugin_mod.PluginUnavailableError, match="Known: bypass, drive, mode"):
        plugin_mod.set_params(fake, {"saturation": 1})


def test_search_space_and_sampling() -> None:
    space = plugin_mod.plugin_search_space(FakePlugin(), [])
    assert space["drive"] == {"kind": "float", "low": 0.0, "high": 1.0}
    assert space["bypass"]["kind"] == "bool" and space["mode"]["kind"] == "choice"
    assert list(plugin_mod.plugin_search_space(FakePlugin(), ["drive"])) == ["drive"]
    with pytest.raises(plugin_mod.PluginUnavailableError):
        plugin_mod.plugin_search_space(FakePlugin(), ["nope"])
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    trial = study.ask()
    params = plugin_mod.sample_plugin_params(trial, space)
    assert 0 <= params["drive"] <= 1 and params["mode"] in ("Hysteresis", "Linear")


def test_apply_preset_normalizes(cfg) -> None:
    sr = 44100
    x = (0.3 * np.sin(np.linspace(0, 2000, sr))).astype(np.float32)[None, :]
    y = plugin_mod.apply_preset(FakePlugin(), x, sr, cfg)
    from tapefool.loudness import integrated_lufs

    assert y.shape == x.shape and integrated_lufs(y, sr) == pytest.approx(-23, abs=0.5)


def test_plugin_info_stage_reports_unavailable(cfg, clean_env: Path) -> None:
    plugin_mod.run_info_stage(cfg)
    import json

    status = json.loads((clean_env / "outputs/plugins/presets.json").read_text())
    assert status["chowtape_default"]["available"] is False

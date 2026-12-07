from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import pytest

from tapefool.config import load_config
from tapefool.effects import custom
from tapefool.effects.chain import apply_chain, demo_chains, run_effects, write_effect_demos
from tapefool.effects.plugin import PluginUnavailableError, load_chowtape  # noqa: F401
from tapefool.effects.space import (
    all_off,
    flatten,
    from_optuna_params,
    sample_optuna,
    sample_random,
)
from tapefool.loudness import integrated_lufs, normalize

SR = 44100


@pytest.fixture
def cfg(clean_env: Path, repo_root: Path):
    return load_config(repo_root / "configs/default.yaml", env_file=None)


@pytest.fixture
def music() -> np.ndarray:
    rng = np.random.default_rng(3)
    t = np.arange(2 * SR) / SR
    tone = sum(0.2 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 8))
    return np.vstack([tone, tone]).astype(np.float32) + 0.01 * rng.standard_normal(
        (2, len(t))
    ).astype(np.float32)


def test_all_off_is_identity_up_to_normalization(cfg, music) -> None:
    out = apply_chain(music, SR, all_off(cfg), cfg, seed=0)
    ref = normalize(music, SR, -23.0, -1.0)
    assert np.allclose(out, ref, atol=1e-6)


EFFECTS = ["lowpass", "high_shelf", "low_bump", "compressor", "saturation", "reverb", "chorus",
           "wow_flutter", "hiss"]  # fmt: skip


@pytest.mark.parametrize("effect", EFFECTS)
def test_each_effect_changes_signal_and_stays_finite(cfg, music, effect) -> None:
    chain = demo_chains(cfg)[effect]
    out = apply_chain(music, SR, chain, cfg, seed=1)
    ref = normalize(music, SR, -23.0, -1.0)
    assert out.shape == music.shape
    assert np.isfinite(out).all()
    assert not np.allclose(out, ref, atol=1e-4), effect
    assert integrated_lufs(out, SR) == pytest.approx(-23.0, abs=0.5)
    assert np.max(np.abs(out)) <= 10 ** (-1 / 20) + 1e-6


def test_deterministic_for_fixed_seed(cfg, music) -> None:
    chain = sample_random(np.random.default_rng(0), cfg, p_on=1.0)
    a = apply_chain(music, SR, chain, cfg, seed=7)
    b = apply_chain(music, SR, chain, cfg, seed=7)
    c = apply_chain(music, SR, chain, cfg, seed=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_stems_then_bus(cfg, music) -> None:
    cfg["chain"]["apply_mode"] = "stems_then_bus"
    chain = demo_chains(cfg)["saturation"]
    out = apply_chain(music, SR, chain, cfg, seed=0, stems=[0.5 * music, 0.5 * music])
    assert out.shape == music.shape and np.isfinite(out).all()
    with pytest.raises(ValueError):
        apply_chain(music, SR, chain, cfg, seed=0)


def test_samplers_respect_ranges(cfg) -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        chain = sample_random(rng, cfg, p_on=0.5)
        lo, hi = cfg["chain"]["effects"]["lowpass"]["cutoff_hz"]
        assert lo <= chain["lowpass"]["cutoff_hz"] <= hi
    feats = flatten(chain)
    assert "lowpass.on" in feats and len(feats) == 9 + 26  # 9 on/off flags + 26 parameters

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    trial = study.ask()
    c = sample_optuna(trial, cfg)
    study.tell(trial, 0.0)
    rebuilt = from_optuna_params(study.best_params, cfg)
    assert rebuilt == c


def test_saturation_and_wow_shapes() -> None:
    x = (0.5 * np.sin(np.linspace(0, 200, 4410))).astype(np.float32)[None, :]
    s = custom.saturation(x, drive_db=12, asymmetry=0.2, mix=1.0)
    assert abs(float(s.mean())) < 1e-3  # DC removed
    w = custom.wow_flutter(x, SR, 1.0, 0.5, 10, 0.1, seed=0)
    assert w.shape == x.shape and np.isfinite(w).all()
    h = custom.hiss(np.zeros_like(x), SR, -60, 0, seed=0)
    assert 20 * np.log10(np.sqrt(np.mean(h**2))) == pytest.approx(-60, abs=0.1)


def test_demos_written(cfg, music, clean_env: Path) -> None:
    paths = write_effect_demos(cfg, music, SR, clean_env / "demos", seed=0)
    assert len(paths) == 18 and all(p.exists() for p in paths)


def test_chowtape_unset_is_reported() -> None:
    with pytest.raises(PluginUnavailableError, match="not set"):
        load_chowtape("")


def test_run_effects_skips_off(cfg, music) -> None:
    assert np.array_equal(run_effects(music, SR, all_off(cfg), cfg["chain"]["order"], 0), music)

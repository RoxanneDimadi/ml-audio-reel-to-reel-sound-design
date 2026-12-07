from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tapefool.config import load_config
from tapefool.data import quality
from tapefool.io_audio import write_audio

SR = 44100
SUB = "ReelToReel_Dataset_MiniPulse100_AKAI_7.5IPS"
SUB2 = "ReelToReel_Dataset_MiniPulse100_AKAI_3.75IPS"


def noise(seed: int, seconds: float = 0.5) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal((1, int(SR * seconds)))).astype(
        np.float32
    )


def make_pair(root: Path, subset: str, split: str, n: int, seed: int) -> None:
    write_audio(root / subset / split / f"input_{n}_.wav", noise(seed), SR)
    write_audio(root / subset / split / f"target_{n}_.wav", 0.8 * noise(seed + 1000), SR)


@pytest.fixture
def cfg(clean_env: Path, repo_root: Path):
    return load_config(repo_root / "configs/default.yaml", env_file=None)


def test_clean_data_passes(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    make_pair(root, SUB, "Train", 1, 1)
    make_pair(root, SUB, "Val", 2, 2)
    make_pair(root, SUB, "Test", 3, 3)
    quality.run(cfg)
    md = (clean_env / "outputs/data_quality.md").read_text()
    assert "Status: PASS" in md and "| akai | 7.5 | train | tape | 1 |" in md
    assert (clean_env / "outputs/content_groups.csv").exists()


def test_same_input_in_two_splits_is_blocking(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    make_pair(root, SUB, "Train", 1, seed=7)
    make_pair(root, SUB2, "Test", 1, seed=7)  # same clean passage, other speed, other split
    with pytest.raises(quality.DataQualityError):
        quality.run(cfg)
    assert "GROUP LEAKAGE" in (clean_env / "outputs/data_quality.md").read_text()


def test_nan_and_unpaired_flagged(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    bad = noise(5)
    bad[0, 10] = np.nan
    write_audio(root / SUB / "Train" / "input_1_.wav", bad, SR)
    write_audio(root / SUB / "Train" / "target_1_.wav", noise(6), SR)
    write_audio(root / SUB / "Train" / "input_2_.wav", noise(8), SR)  # no target
    with pytest.raises(quality.DataQualityError):
        quality.run(cfg)
    md = (clean_env / "outputs/data_quality.md").read_text()
    assert "NaN/inf" in md and "unpaired" in md


def test_content_hash_ignores_container() -> None:
    x = noise(1)
    assert quality.content_hash(x) == quality.content_hash(x.astype(np.float64))
    assert quality.content_hash(x) != quality.content_hash(noise(2))


def test_rerecorded_music_across_splits_is_flagged(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    x = noise(11, seconds=4.0)
    rerecorded = (0.7 * np.roll(x, 300, axis=1) + 0.03 * noise(12, seconds=4.0)).astype(np.float32)
    write_audio(root / SUB / "Train" / "input_1_.wav", x, SR)
    write_audio(root / SUB / "Train" / "target_1_.wav", 0.8 * x, SR)
    write_audio(root / SUB / "Val" / "input_2_.wav", rerecorded, SR)
    write_audio(root / SUB / "Val" / "target_2_.wav", 0.8 * rerecorded, SR)
    write_audio(root / SUB / "Test" / "input_3_.wav", noise(13, seconds=4.0), SR)
    write_audio(root / SUB / "Test" / "target_3_.wav", noise(14, seconds=4.0), SR)
    quality.run(cfg)  # a warning, not a blocking problem
    md = (clean_env / "outputs/data_quality.md").read_text()
    assert "NEAR-DUPLICATE CONTENT: 1 pair(s)" in md
    near = pd.read_csv(clean_env / "outputs/near_duplicates.csv")
    assert near["corr"].max() > 0.6 and (near["corr"] < 0.5).sum() == 2

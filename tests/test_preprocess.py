from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tapefool.config import load_config
from tapefool.data import aalto, musdb, quality
from tapefool.io_audio import write_audio
from tapefool.loudness import integrated_lufs

SR = 44100
AKAI = "ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL"
CHOW = "ReelToReel_Dataset_MiniPulse100_CHOWTAPE"
CHOW_WF = "ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER"


def signal(seed: int, seconds: float) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal(int(SR * seconds))).astype(np.float32)


def make_pair(root: Path, subset: str, split: str, n: int, x: np.ndarray, delay: int) -> None:
    y = 0.5 * np.concatenate([np.zeros(delay, np.float32), x])[: len(x)]
    write_audio(root / subset / split / f"input_{n}_.wav", np.stack([x, x]), SR)
    write_audio(root / subset / split / f"target_{n}_.wav", np.stack([y, y]), SR)


@pytest.fixture
def cfg(clean_env: Path, repo_root: Path):
    c = load_config(repo_root / "configs/default.yaml", env_file=None)
    c["audio"]["group_block_seconds"] = 10
    c["aalto"]["align"]["probe_seconds"] = 2.0
    c["aalto"]["align"]["n_probes"] = 3
    return c


def test_xcorr_finds_delay() -> None:
    x = signal(1, 2.0)
    s0, n, m = 20000, 30000, 200
    for d in (37, -15):
        y = np.roll(x, d)  # target lags the input by d samples
        lag, corr = aalto.xcorr_lag(x[s0 : s0 + n], y[s0 - m : s0 + n + m], max_lag=m)
        assert lag == d and corr > 0.99


def test_alignment_finds_long_lag_through_hiss(cfg, clean_env: Path) -> None:
    import soundfile as sf

    rng = np.random.default_rng(4)
    x = signal(4, 30.0)
    lag = int(0.161 * SR)  # the real Akai offset
    y = np.concatenate([np.zeros(lag, np.float32), x])[: len(x)]
    y = y + 0.08 * rng.standard_normal(len(y)).astype(np.float32)  # loud broadband hiss
    write_audio(clean_env / "i.wav", x, SR)
    write_audio(clean_env / "t.wav", y, SR)
    with sf.SoundFile(str(clean_env / "i.wav")) as a, sf.SoundFile(str(clean_env / "t.wav")) as b:
        res = aalto.measure_lag(a, b, cfg)
    assert abs(res["lag"] - lag) <= 1 and res["corr"] > 0.5


def test_chowtape_variant_most_specific_wins() -> None:
    v = {"chowtape": "*_CHOWTAPE", "chowtape_wowflutter": "*_CHOWTAPE_WOWFLUTTER"}
    assert aalto.chowtape_source(CHOW, v) == "chowtape"
    assert aalto.chowtape_source(CHOW_WF, v) == "chowtape_wowflutter"


def test_preprocess_aalto_end_to_end(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    for split, n, seed in (("Train", 1, 1), ("Val", 2, 2), ("Test", 3, 3)):
        x = signal(seed, 32.0)
        x[SR * 10 : SR * 15] *= 1e-4  # one silent 5 s window
        make_pair(root, AKAI, split, n, x, delay=441)  # 10 ms tape lag
    test_in = signal(3, 32.0)
    test_in[SR * 10 : SR * 15] *= 1e-4
    make_pair(root, CHOW, "Test", 3, test_in, delay=0)
    rng = np.random.default_rng(0)
    wf = test_in + 0.5 * rng.standard_normal(len(test_in)).astype(np.float32)  # uncorrelated
    write_audio(root / CHOW_WF / "Test" / "input_3_.wav", np.stack([test_in, test_in]), SR)
    write_audio(root / CHOW_WF / "Test" / "target_3_.wav", np.stack([wf, wf]) * 0.1, SR)
    make_pair(root, CHOW, "Train", 9, signal(9, 12.0), delay=0)  # chowtape train: not cut

    quality.run(cfg)
    aalto.run(cfg)
    df = pd.read_parquet(clean_env / "data/manifests/aalto_clips.parquet")

    akai = df[df["source"].isin(["akai_input", "akai"])]
    # 32 s -> 6 windows of 5 s, one silent, so 5 per version per split
    assert akai.groupby(["split", "source"]).size().eq(5).all()
    assert set(df.loc[df["source"].str.startswith("chowtape"), "split"]) == {"test"}
    assert set(df["source"]) == {"akai_input", "akai", "chowtape", "chowtape_wowflutter"}
    assert set(df.loc[df["source"] == "chowtape_wowflutter", "tape_config"]) == {
        "CHOWTAPE_WOWFLUTTER"
    }
    # Clean and tape versions share the same start, block and groups
    tr = akai[akai["split"] == "train"].pivot(index="start_s", columns="source", values="cv_group")
    assert (tr["akai_input"] == tr["akai"]).all()
    assert akai.loc[akai["split"] == "train", "cv_group"].nunique() == 3  # 10 s blocks over 30 s
    # Every clip is loudness-normalized
    lufs = integrated_lufs(np.atleast_2d(__import__("soundfile").read(df["path"].iloc[0])[0]), SR)
    assert abs(lufs - cfg.get_path("loudness.target_lufs")) < 0.5
    report = (clean_env / "outputs/preprocess_aalto.md").read_text()
    assert "| 10.0 |" in report  # measured Akai lag in ms


def test_max_minutes_caps_each_recording(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/aalto/neural-tape"
    for split, n, seed in (("Train", 1, 1), ("Val", 2, 2), ("Test", 3, 3)):
        make_pair(root, AKAI, split, n, signal(seed, 30.0), delay=0)
    cfg["aalto"]["max_minutes_per_recording"] = 0.25  # 15 s -> 3 clips
    quality.run(cfg)
    aalto.run(cfg)
    df = pd.read_parquet(clean_env / "data/manifests/aalto_clips.parquet")
    assert df.groupby(["split", "source"]).size().eq(3).all()


def _song(root: Path, split: str, name: str, seconds: float, seed: int) -> None:
    x = signal(seed, seconds)
    x[: SR * 5] *= 1e-4  # quiet intro is never picked
    for stem in ("mixture", "drums", "bass", "other", "vocals"):
        write_audio(root / split / name / f"{stem}.wav", np.stack([x, x]), SR)


def test_prepare_musdb(cfg, clean_env: Path) -> None:
    root = clean_env / "data/raw/musdb18hq"
    for i in range(3):
        _song(root, "train", f"Train Song {i}", 30.0, i)
    _song(root, "test", "Test Song", 30.0, 9)
    cfg["musdb"]["max_songs_train"] = 2
    musdb.run(cfg)
    df = pd.read_parquet(clean_env / "data/manifests/musdb_excerpts.parquet")
    assert df.groupby("split")["song"].nunique().to_dict() == {"test": 1, "train": 2}
    assert df.groupby("song").size().eq(4).all()
    assert (df["start_s"] >= 5.0).all()  # quiet intro skipped
    first = df.copy()
    musdb.run(cfg)  # deterministic
    pd.testing.assert_frame_equal(
        first, pd.read_parquet(clean_env / "data/manifests/musdb_excerpts.parquet")
    )


def test_new_music_split_keeps_passages_apart(repo_root) -> None:
    from tapefool.config import load_config
    from tapefool.data.aalto import resplit

    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["aalto"]["split_mode"] = "new_music"
    cfg["aalto"]["new_music_split"]["segments"] = None
    rows = []
    for folder, pair in (("train", "a/train/0"), ("train", "a/train/1"), ("val", "a/val/2")):
        for t in range(0, 900, 5):
            for s in ("akai", "akai_input"):
                rows.append({"pair_id": pair, "split": folder, "source": s, "start_s": float(t),
                             "cv_group": f"{pair}/b{t // 60:03d}"})  # fmt: skip
    for pair, src in (("b/test/3", "akai"), ("c/test/3", "akai"), ("d/test/3", "chowtape")):
        for t in range(0, 900, 5):
            rows.append({"pair_id": pair, "split": "test", "source": src, "start_s": float(t),
                         "cv_group": f"{pair}/b{t // 60:03d}"})  # fmt: skip
    df = resplit(pd.DataFrame(rows), cfg)
    assert set(df.loc[df["folder_split"] != "test", "split"]) == {"train"}
    new = df[df["folder_split"] == "test"]
    assert set(new["split"]) == {"val", "gap", "test"}
    val, test = new[new["split"] == "val"], new[new["split"] == "test"]
    assert val["start_s"].max() + 5 <= test["start_s"].min() - 60
    groups = df[df["split"] != "gap"].groupby("cv_group")["split"].nunique()
    assert (groups == 1).all()  # no 60 s block in two splits
    # the same passage at both speeds and in CHOWTape gets one split
    assert new.groupby("start_s")["split"].nunique().max() == 1


def test_new_music_segments_split_by_part(repo_root) -> None:
    from tapefool.config import load_config
    from tapefool.data.aalto import resplit, test_segments

    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["aalto"]["split_mode"] = "new_music"
    cfg["aalto"]["new_music_split"]["segments"] = [
        {"split": "val", "start_s": 0, "end_s": 150, "part": "collage"},
        {"split": "test", "start_s": 152, "end_s": 298.5, "part": "collage"},
        {"split": "val", "start_s": 300, "end_s": 600, "part": "continuous"},
        {"split": "test", "start_s": 605, "end_s": 900, "part": "continuous"},
    ]
    rows = [
        {"pair_id": "b/test/3", "split": "test", "source": s, "start_s": float(t), "cv_group": "x"}
        for t in range(0, 900, 5)
        for s in ("akai", "akai_input")
    ]
    df = resplit(pd.DataFrame(rows), cfg)
    got = df.groupby(["split", "part"]).size() // 2
    assert got[("val", "collage")] == 30 and got[("test", "collage")] == 28
    assert got[("val", "continuous")] == 60 and got[("test", "continuous")] == 59
    assert set(df.loc[df["split"] == "gap", "start_s"]) == {150.0, 295.0, 600.0}
    groups = df[df["split"] != "gap"].groupby("cv_group")["split"].nunique()
    assert (groups == 1).all()
    assert test_segments(cfg, df) == [(152.0, 298.5), (605.0, 900.0)]

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfilt

from tapefool.config import load_config
from tapefool.data import aalto, musdb, quality
from tapefool.detect import evaluate, train
from tapefool.embed import run as embed_run
from tapefool.fooltest import run as fooltest
from tapefool.io_audio import write_audio
from tapefool.listening import analyze as listening_analyze
from tapefool.listening import build_kit
from tapefool.report import build as report
from tapefool.search import ablation, optuna_search, plugin_search, random_chains

SR = 44100
AKAI = "ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL"


def music(seed: int, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    tones = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(100, 8000, 12))
    return (0.05 * tones + 0.05 * rng.standard_normal(len(t))).astype(np.float32)


def tape(x: np.ndarray) -> np.ndarray:
    """A crude, learnable 'tape': treble loss plus soft saturation."""
    sos = butter(4, 3000, fs=SR, output="sos")
    return np.tanh(3 * sosfilt(sos, x)).astype(np.float32)


@pytest.fixture
def cfg(clean_env: Path, repo_root: Path):
    c = load_config(repo_root / "configs/default.yaml", env_file=None)
    c["embedders"] = [e for e in c["embedders"] if e["name"] == "mel_baseline"]
    c["audio"]["group_block_seconds"] = 5
    c["aalto"]["align"].update(probe_seconds=2.0, n_probes=3)
    c["eval"]["bootstrap_iters"] = 50
    c["detector"]["cv_folds"] = 3
    c["search"]["detector"] = "primary"  # only mel_baseline is trained here
    c["aalto"]["new_music_split"]["gap_seconds"] = 0  # synthetic Test recordings are 20 s
    c["aalto"]["new_music_split"]["segments"] = None  # cut the synthetic Test music in half
    c["tracking"]["mlflow_uri"] = f"sqlite:///{clean_env}/mlruns/mlflow.db"
    c["tracking"]["artifact_root"] = str(clean_env / "mlruns/artifacts")
    return c


def build_data(root: Path) -> None:
    aalto_root = root / "data/raw/aalto/neural-tape"
    pairs = (("Train", 0, 20.0), ("Train", 1, 20.0), ("Val", 2, 20.0), ("Test", 3, 20.0))
    for split, n, secs in pairs:
        x = music(n, secs)
        for role, y in (("input", x), ("target", tape(x))):
            write_audio(aalto_root / AKAI / split / f"{role}_{n}_.wav", np.stack([y, y]), SR)
    for sub in (
        "ReelToReel_Dataset_MiniPulse100_CHOWTAPE",
        "ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER",
    ):
        x = music(30, 20.0)
        for role, y in (("input", x), ("target", tape(x))):
            write_audio(aalto_root / sub / "Test" / f"{role}_30_.wav", np.stack([y, y]), SR)
    for split, name, seed in (
        ("train", "Song A", 10),
        ("train", "Song B", 11),
        ("test", "Song C", 12),
    ):
        x = music(seed, 25.0)
        for stem in ("mixture", "drums", "bass", "other", "vocals"):
            write_audio(
                root / "data/raw/musdb18hq" / split / name / f"{stem}.wav", np.stack([x, x]), SR
            )


def test_embed_and_train_end_to_end(cfg, clean_env: Path) -> None:
    build_data(clean_env)
    quality.run(cfg)
    aalto.run(cfg)
    musdb.run(cfg)
    embed_run.run(cfg)
    emb = np.load(clean_env / "cache/embeddings/mel_baseline/aalto.npz")
    assert emb["X"].shape[1] == 256 and np.isfinite(emb["X"]).all()
    mtime = (clean_env / "cache/embeddings/mel_baseline/aalto.npz").stat().st_mtime
    embed_run.run(cfg)  # second run reuses the cache
    assert (clean_env / "cache/embeddings/mel_baseline/aalto.npz").stat().st_mtime == mtime

    train.run(cfg)
    out = clean_env / "outputs/models"
    sel = json.loads((out / "selection.json").read_text())
    assert sel["primary"] == "mel_baseline" and sel["second"] is None
    table = pd.read_csv(out / "val_metrics.csv").set_index("model")
    assert {"dummy_stratified", "dummy_prior", "mel_baseline"} <= set(table.index)
    assert table.loc["mel_baseline", "roc_auc"] > 0.9
    assert table.loc["dummy_prior", "balanced_accuracy"] == pytest.approx(0.5)
    assert 0 <= table.loc["mel_baseline", "musdb_train_fpr"] <= 1
    report = (out / "val_report.md").read_text()
    assert "Primary detector" in report and "7.5IPS_MAXELL" in report

    evaluate.run(cfg)
    rq1 = clean_env / "outputs/rq1"
    hyp = json.loads((rq1 / "hypotheses.json").read_text())
    assert {"H1a", "H1b", "H1c", "H1d", "generalizes", "lofi_check"} <= set(hyp)
    assert set(hyp["H1d"]) == {"chowtape", "chowtape_wowflutter"}
    test = pd.read_csv(rq1 / "test_metrics.csv").set_index("model")
    assert (
        test.loc["mel_baseline", "balanced_accuracy_ci_low"]
        <= test.loc["mel_baseline", "balanced_accuracy"]
    )
    assert "RQ1" in (rq1 / "rq1_report.md").read_text()
    evaluate.run(cfg)  # same selection: allowed, same numbers
    sel = json.loads((out / "selection.json").read_text())
    sel["primary"] = "something_else"
    (out / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(evaluate.EvaluationLockedError):
        evaluate.run(cfg)
    sel["primary"] = "mel_baseline"
    (out / "selection.json").write_text(json.dumps(sel))
    run_rq2(cfg, clean_env)


def run_rq2(cfg, root: Path) -> None:
    """RQ2 stages on the synthetic data, with tiny budgets."""
    cfg["random_chains"].update(n_chains=6, excerpts_per_chain=2, surrogate_cv_folds=3)
    cfg["random_chains"]["surrogate_params"]["n_estimators"] = 20
    cfg["search"].update(n_trials=3, excerpts_per_trial=2, storage=f"sqlite:///{root}/optuna.db")
    rq2 = root / "outputs/rq2"

    random_chains.run(cfg)
    rc = pd.read_csv(rq2 / "random_chains.csv")
    assert len(rc) == 6 and rc["mean_p_tape"].between(0, 1).all()
    assert not (rq2 / "random_chains.partial.csv").exists()
    random_chains.run(cfg)  # a finished table is scored again, not resumed
    assert len(pd.read_csv(rq2 / "random_chains.csv")) == 6
    assert "surrogate_beats_baseline" in json.loads((rq2 / "h2a.json").read_text())

    optuna_search.run(cfg)
    best = json.loads((rq2 / "best_chain.json").read_text())
    assert best["n_trials"] == 3 and set(best["train"]) >= {"unprocessed", "best_chain"}
    optuna_search.run(cfg)  # resumes: still 3 trials
    assert json.loads((rq2 / "best_chain.json").read_text())["n_trials"] == 3

    ablation.run(cfg)
    abl = json.loads((rq2 / "ablation.json").read_text())
    active = [e for e, s in best["chain"].items() if s.get("on")]
    assert {r["effect"] for r in abl["ablations"]} == set(active)

    plugin_search.run(cfg)
    status = json.loads((root / "outputs/plugins/plugin_search_status.json").read_text())
    assert status["ran"] is False

    fooltest.run(cfg)
    table = pd.read_csv(rq2 / "fool_test.csv")
    assert {"unprocessed", "optuna_chain"} <= set(table["condition"])
    assert table["fpr"].between(0, 1).all()
    hyp = json.loads((rq2 / "fool_test.json").read_text())
    assert "H2b" in hyp and "chowtape_default" in hyp["unavailable_presets"]
    fooltest.run(cfg)  # same chain and detectors: allowed
    best["chain"] = {k: {**v, "on": False} for k, v in best["chain"].items()}
    (rq2 / "best_chain.json").write_text(json.dumps(best))
    with pytest.raises(fooltest.FoolTestLockedError):
        fooltest.run(cfg)
    run_rq3_and_report(cfg, root)


def run_rq3_and_report(cfg, root: Path) -> None:
    cfg["listening"].update(clips_per_condition=1, clip_seconds=4.0)
    build_kit.run(cfg)
    key = pd.read_csv(root / "outputs/rq3/key.csv")
    assert sorted(key["condition"]) == sorted(cfg["listening"]["conditions"])
    assert key["clip"].is_unique and key["detector_tape"].isin([True, False]).all()
    stim = sorted((root / "listening_kit/stimuli").glob("*.wav"))
    assert len(stim) == len(key)
    page = (root / "listening_kit/listening_test.html").read_text()
    assert all(c in page for c in key["clip"]) and "condition" not in page
    assert all(f'value="{a}"' in page for a in ("tape", "effects", "digital"))
    chow = key[key["condition"] == "chowtape_plugin"]["origin"].iloc[0]
    assert chow.startswith("aalto:")  # no plugin here, so the dataset clips stand in

    listening_analyze.run(cfg)  # no sheets yet: explains what to do
    assert "No response sheets" in (root / "outputs/rq3/rq3_report.md").read_text()

    sheets = root / "listening_responses"
    # An older two-answer sheet (no choices column) and a three-answer sheet, scored separately.
    answers = np.where(key["condition"].isin(["akai_target", "optuna_chain"]), "tape", "digital")
    pd.DataFrame({"clip": key["clip"], "answer": answers}).to_csv(sheets / "a.csv", index=False)
    right = key["condition"].map(listening_analyze.TRUTH)
    pd.DataFrame({"clip": key["clip"], "answer": right, "choices": "tape|effects|digital"}).to_csv(
        sheets / "b.csv", index=False
    )
    listening_analyze.run(cfg)
    res = pd.read_csv(root / "outputs/rq3/listening_results.csv")
    a = res[res["sheet"] == "a"].set_index("condition")
    assert a.loc["akai_target", "tape_rate"] == 1 and a.loc["akai_input", "tape_rate"] == 0
    b = res[res["sheet"] == "b"].set_index("condition")
    assert (b["label_accuracy"] == 1).all() and b.loc["chowtape_plugin", "tape_rate"] == 1
    rq3 = {s["sheet"]: s for s in json.loads((root / "outputs/rq3/rq3.json").read_text())["sheets"]}
    assert rq3["a"]["akai"]["balanced_accuracy"] == 1 and "H3a" in rq3["a"] and "H3b" in rq3["a"]
    assert "H3c" not in rq3["a"] and rq3["b"]["H3c"]["accuracy"] == 1
    assert "Three answers" in (root / "outputs/rq3/rq3_report.md").read_text()
    stim_before = sorted(p.name for p in (root / "listening_kit/stimuli").glob("*.wav"))
    build_kit.run(cfg)  # sheets exist: same clips and key, page rewritten only
    assert sorted(p.name for p in (root / "listening_kit/stimuli").glob("*.wav")) == stim_before
    assert pd.read_csv(root / "outputs/rq3/key.csv")["clip"].tolist() == key["clip"].tolist()

    report.run(cfg)
    md = (root / "outputs/REPORT.md").read_text()
    for part in ("## Flags", "| H1a |", "| H3b |", "| H3c |", "RQ2", "Muller", "fool test"):
        assert part in md


def test_listening_sheet_rejects_bad_answers(tmp_path: Path) -> None:
    key = pd.DataFrame({"clip": ["c1", "c2"], "condition": ["clean_musdb"] * 2,
                        "detector_tape": [False, True]})  # fmt: skip
    (tmp_path / "s.csv").write_text("clip,answer\nc1,maybe\nc2,tape\n")
    with pytest.raises(ValueError, match="tape, effects or digital"):
        listening_analyze.read_sheet(tmp_path / "s.csv", key)
    (tmp_path / "s.csv").write_text("clip,answer\nzzz,tape\n")
    with pytest.raises(ValueError, match="not in key.csv"):
        listening_analyze.read_sheet(tmp_path / "s.csv", key)


def test_fade_ramps_both_ends() -> None:
    y = build_kit.fade(np.ones(1000, np.float32), 1000, 50)
    assert y[0] == 0 and y[-1] == 0 and y[500] == 1


def test_select_never_picks_mel_as_second() -> None:
    table = pd.DataFrame(
        [
            {"model": "mel_baseline", "kind": "detector", "roc_auc": 0.99, "log_loss": 0.1},
            {"model": "panns_cnn14", "kind": "detector", "roc_auc": 0.95, "log_loss": 0.2},
            {"model": "clap_music", "kind": "detector", "roc_auc": 0.97, "log_loss": 0.2},
            {"model": "clap_zero_shot", "kind": "reference", "roc_auc": 0.999, "log_loss": 0.0},
        ]
    )
    assert train.select(table) == {"primary": "mel_baseline", "second": "clap_music"}


def test_zero_shot_prefers_tape_prompts(cfg, clean_env: Path) -> None:
    folder = embed_run.embed_dir(cfg, "clap_music")
    folder.mkdir(parents=True)
    text_emb = np.eye(4, dtype=np.float32)  # prompts 0-1 tape, 2-3 clean
    np.savez(folder / "zeroshot_text.npz", prompts=np.array(list("abcd")), n_tape=2, T=text_emb,
             logit_scale=10.0)  # fmt: skip
    p = train.zero_shot_proba(cfg, np.array([[1, 0, 0, 0], [0, 0, 1, 0]], np.float32))
    assert p[0] > 0.9 and p[1] < 0.1


def test_song_roles_keep_songs_whole_and_test_untouched(cfg) -> None:
    songs = [f"s{i:02d}" for i in range(20)]
    df = pd.DataFrame(
        {
            "song": [s for s in songs for _ in range(4)] + ["t1"] * 4,
            "split": ["train"] * 80 + ["test"] * 4,
        }
    )
    cfg["detector"]["extra_clean"]["musdb_train_fraction"] = 0.0
    assert set(musdb.song_roles(df, cfg)) == {"search", "test"}  # switched off
    cfg["detector"]["extra_clean"].update(musdb_train_fraction=0.5, val_fraction=0.2)
    role = musdb.song_roles(df, cfg)
    assert (role[df["split"] == "test"] == "test").all()
    per_song = df.assign(role=role).groupby("song")["role"].nunique()
    assert (per_song == 1).all()
    counts = df.assign(role=role).drop_duplicates("song")["role"].value_counts()
    assert counts["search"] == 10 and counts["detector_train"] == 8
    assert counts["detector_val"] == 2
    assert role.equals(musdb.song_roles(df, cfg))  # seeded


def test_training_with_extra_clean_songs(cfg, clean_env: Path) -> None:
    build_data(clean_env)
    cfg["detector"]["extra_clean"].update(musdb_train_fraction=1.0, val_fraction=0.5)
    quality.run(cfg)
    aalto.run(cfg)
    musdb.run(cfg)
    embed_run.run(cfg)
    train.run(cfg)
    report_md = (clean_env / "outputs/models/val_report.md").read_text()
    assert "Extra clean examples" in report_md
    table = pd.read_csv(clean_env / "outputs/models/val_metrics.csv").set_index("model")
    assert table.loc["mel_baseline", "roc_auc"] > 0.5

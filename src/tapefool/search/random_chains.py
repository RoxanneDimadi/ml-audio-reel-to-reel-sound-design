"""P6 random-chains: which effects matter (H2a).

``random_chains.n_chains`` uniformly random chains (each effect on with ``p_effect_on``) are applied
to a seeded sample of ``excerpts_per_chain`` MUSDB18 **train** excerpts; the search detector's mean
P(tape) is the target. Rows are appended to ``outputs/rq2/random_chains.partial.csv`` as they
finish, so an interrupted run resumes where it stopped; the finished table is renamed to
``random_chains.csv``. A finished table is never resumed from, so a fresh clone scores every chain.

An XGBoost surrogate predicts mean P(tape) from the chain settings (``<effect>.on`` plus each
setting, NaN when the effect is off). Its K-fold ``r2``/``rmse``/``mae`` are reported against a
mean-prediction baseline; SHAP is interpreted only if the surrogate beats that baseline. Effect
importance = mean |SHAP| summed over an effect's columns.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm

from tapefool.config import Config
from tapefool.detect.metrics import regression_metrics
from tapefool.effects.space import flatten, sample_random
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.scoring import Scorer, load_pool, process, rq2_detectors, rq2_dir

log = logging.getLogger(__name__)

ROLLOFF = ("lowpass", "high_shelf")


def surrogate_cv(feats: pd.DataFrame, y: np.ndarray, cfg: Config, seed: int) -> dict[str, float]:
    from xgboost import XGBRegressor

    rc = cfg["random_chains"]
    k = min(int(rc["surrogate_cv_folds"]), len(y))
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(feats):
        model = XGBRegressor(**rc["surrogate_params"], random_state=seed)
        model.fit(feats.iloc[tr], y[tr])
        pred[te] = model.predict(feats.iloc[te])
        base[te] = y[tr].mean()
    m = regression_metrics(y, pred)
    b = regression_metrics(y, base)
    return {**m, **{f"baseline_{k}": v for k, v in b.items()}}


def effect_importance(feats: pd.DataFrame, y: np.ndarray, cfg: Config, seed: int) -> pd.Series:
    import shap
    from xgboost import XGBRegressor

    model = XGBRegressor(**cfg.get_path("random_chains.surrogate_params"), random_state=seed)
    model.fit(feats, y)
    sv = shap.TreeExplainer(model).shap_values(feats)
    per_col = pd.Series(np.abs(sv).mean(axis=0), index=feats.columns)
    return per_col.groupby(lambda c: c.split(".", 1)[0]).sum().sort_values(ascending=False)


def run(cfg: Config) -> None:
    seed = int(cfg["seed"])
    set_global_seed(seed)
    rc = cfg["random_chains"]
    out = rq2_dir(cfg)
    csv = out / "random_chains.csv"
    partial = out / "random_chains.partial.csv"
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    primary = rq2_detectors(cfg)[0]
    n_total, per = int(rc["n_chains"]), int(rc["excerpts_per_chain"])

    rng = np.random.default_rng(seed)
    plans = []
    pool_size = None
    pool = load_pool(cfg, "train")
    pool_size = len(pool.ids)
    for _ in range(n_total):
        chain = sample_random(rng, cfg, float(rc["p_effect_on"]))
        idx = rng.choice(pool_size, size=min(per, pool_size), replace=False)
        plans.append((chain, idx))  # same plans every run, so resuming is exact

    if len(done) < n_total:
        scorer = Scorer(cfg, primary)
        rows = []
        for i in tqdm(range(len(done), n_total), desc="random chains"):
            chain, idx = plans[i]
            sub = pool.take(idx)
            p = scorer.proba(process(sub, chain, cfg, seed + i))
            rows.append(
                {
                    "chain_id": i,
                    "mean_p_tape": float(p.mean()),
                    "fpr": float((p >= scorer.threshold).mean()),
                    **flatten(chain),
                }
            )
            if len(rows) >= 25 or i == n_total - 1:
                pd.DataFrame(rows).to_csv(
                    partial, mode="a", header=not partial.exists(), index=False
                )
                rows = []
    if partial.exists():
        partial.replace(csv)
    done = pd.read_csv(csv)

    feats = done.drop(columns=["chain_id", "mean_p_tape", "fpr"])
    y = done["mean_p_tape"].to_numpy()
    cv = surrogate_cv(feats, y, cfg, seed)
    usable = cv["r2"] > cv["baseline_r2"]
    imp = effect_importance(feats, y, cfg, seed) if usable else pd.Series(dtype=float)
    imp.rename("mean_abs_shap").to_csv(out / "effect_importance.csv")

    h2a = {"surrogate_beats_baseline": bool(usable), "cv": cv}
    if usable:
        ranking = list(imp.index)
        top2 = set(ranking[:2])
        h2a.update(
            {
                "ranking": ranking,
                "rolloff_and_saturation_top2": bool(top2 & set(ROLLOFF) and "saturation" in top2),
                "reverb_bottom_half": bool(ranking.index("reverb") >= len(ranking) / 2),
            }
        )
        h2a["supported"] = h2a["rolloff_and_saturation_top2"] and h2a["reverb_bottom_half"]
    (out / "h2a.json").write_text(json.dumps(h2a, indent=2), encoding="utf-8")

    lines = [
        "# RQ2: which effects matter (random chains)",
        "",
        f"{len(done)} random chains, {per} MUSDB18 train excerpts each, scored by `{primary}`.",
        "",
        "| Surrogate (CV) | r2 | rmse | mae |",
        "|---|---|---|---|",
        f"| XGBoost | {cv['r2']:.3f} | {cv['rmse']:.4f} | {cv['mae']:.4f} |",
        f"| Mean baseline | {cv['baseline_r2']:.3f} | {cv['baseline_rmse']:.4f} | "
        f"{cv['baseline_mae']:.4f} |",
        "",
    ]
    if usable:
        lines += ["| Effect | Mean \\|SHAP\\| |", "|---|---|"]
        lines += [f"| {e} | {v:.4f} |" for e, v in imp.items()]
        lines += ["", f"H2a supported: **{h2a['supported']}**", ""]
    else:
        lines += ["The surrogate does not beat the mean baseline, so SHAP is not interpreted.", ""]
    md = "\n".join(lines) + "\n"
    (out / "random_chains.md").write_text(md, encoding="utf-8")
    write_run_info(out / "random_chains_run", cfg, "random-chains", {"n": len(done)})
    print(md)


__all__ = ["effect_importance", "run", "surrogate_cv"]

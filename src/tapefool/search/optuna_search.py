"""P6 optuna-search: the effects chain that makes clean songs register as tape (RQ2).

TPE (seeded) over the chain space in ``chain.effects``; the objective is the search detector's
(``search.detector``) mean P(tape) on a fixed, seeded set of ``search.excerpts_per_trial`` MUSDB18
**train** excerpts. The study is stored in SQLite (``search.storage``), so an interrupted run
resumes and only the missing trials run. Test songs are never seen here.

After the search, the best chain is re-scored on **all** train excerpts (its training fool rate,
used by ANALYSIS_PLAN §7) and written to ``outputs/rq2/best_chain.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from tapefool.config import Config
from tapefool.effects.space import from_optuna_params, sample_optuna
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.scoring import Scorer, load_pool, process, rq2_detectors, rq2_dir

log = logging.getLogger(__name__)


def storage_url(cfg: Config) -> str:
    url = str(cfg.get_path("search.storage"))
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    return url


def run(cfg: Config) -> None:
    import optuna

    seed = int(cfg["seed"])
    set_global_seed(seed)
    s = cfg["search"]
    primary = rq2_detectors(cfg)[0]
    scorer = Scorer(cfg, primary)
    pool = load_pool(cfg, "train")
    rng = np.random.default_rng(seed)
    idx = rng.choice(
        len(pool.ids), size=min(int(s["excerpts_per_trial"]), len(pool.ids)), replace=False
    )
    fixed = pool.take(idx)

    def objective(trial: optuna.Trial) -> float:
        chain = sample_optuna(trial, cfg)
        p = scorer.proba(process(fixed, chain, cfg, seed))
        trial.set_user_attr("fpr", float((p >= scorer.threshold).mean()))
        return float(p.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=str(s["study_name"]),
        storage=storage_url(cfg),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=True,
    )
    finished = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = int(s["n_trials"]) - finished
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, show_progress_bar=True)

    best = from_optuna_params(study.best_params, cfg)
    # Unprocessed vs. best chain on every train excerpt (training fool rate)
    p_clean = scorer.proba(pool.clean)
    p_best = scorer.proba(process(pool, best, cfg, seed))
    train_scores = {
        "unprocessed": {
            "mean_p_tape": float(p_clean.mean()),
            "fpr": float((p_clean >= scorer.threshold).mean()),
        },
        "best_chain": {
            "mean_p_tape": float(p_best.mean()),
            "fpr": float((p_best >= scorer.threshold).mean()),
        },
        "n_excerpts": len(pool.ids),
    }
    out = rq2_dir(cfg)
    payload = {
        "detector": primary,
        "objective": "mean_p_tape",
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "n_trials": len(study.trials),
        "chain": best,
        "train": train_scores,
    }
    (out / "best_chain.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)

    lines = [
        "# RQ2: Optuna chain search",
        "",
        f"{len(study.trials)} trials (TPE, seed {seed}) maximizing `{primary}`'s mean P(tape) "
        f"on {len(fixed.ids)} fixed MUSDB18 train excerpts. Best value {study.best_value:.3f} "
        f"(trial {study.best_trial.number}).",
        "",
        "## Best chain",
        "",
        "| Effect | Settings |",
        "|---|---|",
    ]
    for effect, spec in best.items():
        if spec.get("on"):
            settings = ", ".join(f"{k} = {v:.3g}" for k, v in spec.items() if k != "on")
            lines.append(f"| {effect} | {settings} |")
    lines += [
        "",
        "## On all train excerpts",
        "",
        "| Condition | Mean P(tape) | Fool rate (FPR) |",
        "|---|---|---|",
    ]
    for k in ("unprocessed", "best_chain"):
        v = train_scores[k]
        lines.append(f"| {k} | {v['mean_p_tape']:.3f} | {v['fpr']:.3f} |")
    md = "\n".join(lines) + "\n"
    (out / "optuna_search.md").write_text(md, encoding="utf-8")
    write_run_info(out / "optuna_run", cfg, "optuna-search", {"best_value": study.best_value})
    print(md)


__all__ = ["run", "storage_url"]

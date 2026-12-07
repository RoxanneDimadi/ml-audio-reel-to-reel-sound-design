"""P6 fool-test: the best chain and every plugin preset, once, on the 50 MUSDB18 test songs.

Every test excerpt is clean, so any "tape" call is a false positive: the **fool rate** is the
detector's FPR on processed excerpts. Conditions: ``unprocessed``, ``optuna_chain``, every plugin
preset that loads, and ``<preset>_tuned`` if ``plugin-search`` ran. Each is scored by the search
detector (``search.detector``) and the other selected detector.

Against ``unprocessed`` (family F2, Holm): McNemar on tape/not-tape calls and Wilcoxon signed-rank
on paired P(tape) (with rank-biserial r); ``delta_fpr`` with a song-bootstrap 95% CI. Single fool
rates get Wilson CIs. H2b, H2c and the §7 generalization checks are written to
``outputs/rq2/fool_test.json``. Like the RQ1 test split, the test songs are scored once
(``outputs/rq2/fool_test.lock``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from tapefool.config import Config
from tapefool.detect.stats import holm, mcnemar, wilcoxon_paired, wilson_ci
from tapefool.effects.plugin import (
    PluginUnavailableError,
    Preset,
    apply_preset,
    load_preset,
    presets,
)
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.scoring import (
    Scorer,
    load_pool,
    process,
    rq2_detectors,
    rq2_dir,
    selection,
    song_bootstrap_ci,
)

log = logging.getLogger(__name__)


class FoolTestLockedError(RuntimeError):
    """The test songs were already scored with a different chain or detector selection."""


def all_presets(cfg: Config) -> list[Preset]:
    out = list(presets(cfg))
    tuned_dir = cfg.path("outputs") / "plugins"
    for f in sorted(tuned_dir.glob("*_tuned.json")) if tuned_dir.exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        out.append(Preset(d["name"], d["path"], d["params"]))
    return out


def check_lock(cfg: Config, payload: dict[str, Any]) -> None:
    out = rq2_dir(cfg)
    lock = out / "fool_test.lock"
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["digest"] != digest[:16]:
        raise FoolTestLockedError(
            "The MUSDB18 test songs were already scored with a different chain, preset list or "
            "detector. Explain the change in docs/ANALYSIS_PLAN.md section 8, then delete "
            f"{lock} to run again."
        )
    lock.write_text(json.dumps({"digest": digest[:16]}), encoding="utf-8")


def run(cfg: Config) -> None:
    seed = int(cfg["seed"])
    set_global_seed(seed)
    alpha = float(cfg.get_path("eval.alpha"))
    out = rq2_dir(cfg)
    sel = selection(cfg)
    best = json.loads((out / "best_chain.json").read_text(encoding="utf-8"))
    preset_list = all_presets(cfg)
    check_lock(
        cfg,
        {
            "chain": best["chain"],
            "sel": sel,
            "presets": [(p.name, p.path, p.params) for p in preset_list],
        },
    )

    sr = int(cfg.get_path("audio.base_sr"))
    pool = load_pool(cfg, "test")
    conditions: dict[str, list[np.ndarray]] = {
        "unprocessed": pool.clean,
        "optuna_chain": process(pool, best["chain"], cfg, seed),
    }
    unavailable = {}
    for p in preset_list:
        try:
            plugin = load_preset(p)
        except PluginUnavailableError as exc:
            unavailable[p.name] = str(exc)
            continue
        conditions[p.name] = [
            np.atleast_2d(apply_preset(plugin, x, sr, cfg))[0] for x in pool.clean
        ]

    target, second = rq2_detectors(cfg)
    detectors = [d for d in (target, second) if d]
    rows, per_excerpt, f2 = [], [], []
    ci = float(cfg.get_path("eval.ci"))
    for det_name in detectors:
        scorer = Scorer(cfg, det_name)
        thr = scorer.threshold
        probs = {c: scorer.proba(clips) for c, clips in conditions.items()}
        base = probs["unprocessed"]
        for cond, p in probs.items():
            hits = int((p >= thr).sum())
            lo, hi = wilson_ci(hits, len(p), ci)
            row = {
                "detector": det_name,
                "condition": cond,
                "n": len(p),
                "fpr": hits / len(p),
                "fpr_ci_low": lo,
                "fpr_ci_high": hi,
                "mean_p_tape": float(p.mean()),
                "median_p_tape": float(np.median(p)),
            }
            if cond != "unprocessed":
                d_hit = (p >= thr).astype(float) - (base >= thr).astype(float)
                dlo, dhi = song_bootstrap_ci(d_hit, pool.songs, cfg, seed)
                mc = mcnemar(base >= thr, p >= thr, int(cfg.get_path("eval.mcnemar_exact_below")))
                wx = wilcoxon_paired(base, p)
                row.update(
                    {
                        "delta_fpr": float(d_hit.mean()),
                        "delta_fpr_ci_low": dlo,
                        "delta_fpr_ci_high": dhi,
                        "mcnemar_p": mc["p_value"],
                        "wilcoxon_p": wx["p_value"],
                        "rank_biserial": wx["rank_biserial"],
                    }
                )
                f2 += [
                    (det_name, cond, "mcnemar", mc["p_value"]),
                    (det_name, cond, "wilcoxon", wx["p_value"]),
                ]
            rows.append(row)
            per_excerpt += [
                {
                    "detector": det_name,
                    "condition": cond,
                    "excerpt_id": i,
                    "song": s,
                    "p_tape": float(v),
                }
                for i, s, v in zip(pool.ids, pool.songs, p, strict=True)
            ]
    adj = holm([x[3] for x in f2]) if f2 else []
    holm_map = {(d, c, t): a for (d, c, t, _), a in zip(f2, adj, strict=True)}
    for r in rows:
        if r["condition"] != "unprocessed":
            r["mcnemar_p_holm"] = holm_map[(r["detector"], r["condition"], "mcnemar")]
            r["wilcoxon_p_holm"] = holm_map[(r["detector"], r["condition"], "wilcoxon")]
    table = pd.DataFrame(rows)
    table.to_csv(out / "fool_test.csv", index=False)
    pd.DataFrame(per_excerpt).to_csv(out / "fool_test_per_excerpt.csv", index=False)

    def get(det: str, cond: str) -> dict[str, Any]:
        r = table[(table["detector"] == det) & (table["condition"] == cond)]
        return r.iloc[0].to_dict() if len(r) else {}

    prim, sec = target, second
    pb, pc = get(prim, "unprocessed"), get(prim, "optuna_chain")
    hyp: dict[str, Any] = {
        "H2b": {
            "fpr_before": pb["fpr"],
            "fpr_after": pc["fpr"],
            "p_holm": [pc["mcnemar_p_holm"], pc["wilcoxon_p_holm"]],
            "supported": bool(
                pb["fpr"] < 0.10
                and pc["fpr"] > 0.70
                and max(pc["mcnemar_p_holm"], pc["wilcoxon_p_holm"]) < alpha
            ),
        },
    }
    if sec:
        sc = get(sec, "optuna_chain")
        hyp["H2c"] = {
            "second_fpr_before": get(sec, "unprocessed")["fpr"],
            "second_fpr_after": sc["fpr"],
            "second_delta_fpr": sc["delta_fpr"],
            "primary_delta_fpr": pc["delta_fpr"],
            "supported": bool(
                sc["mcnemar_p_holm"] < alpha
                and sc["delta_fpr"] > 0
                and sc["delta_fpr"] < pc["delta_fpr"]
            ),
        }
    train_fool = best["train"]["best_chain"]["fpr"]
    hyp["generalizes_across_songs"] = {
        "test_fool_rate": pc["fpr"],
        "train_fool_rate": train_fool,
        "supported": bool(pc["fpr"] >= 0.70 and abs(pc["fpr"] - train_fool) <= 0.10),
    }
    hyp["unavailable_presets"] = unavailable
    (out / "fool_test.json").write_text(json.dumps(hyp, indent=2, default=float), encoding="utf-8")

    lines = [
        "# RQ2: fool test on the held-out MUSDB18 test songs",
        "",
        f"{len(pool.ids)} excerpts from {len(set(pool.songs))} songs, all clean, scored once. "
        "Fool rate = share called tape.",
        "",
        "| Detector | Condition | Fool rate [95% CI] | Mean P(tape) | Δ fool rate [95% CI] | "
        "McNemar p (Holm) | Wilcoxon p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        delta = (
            f"{r['delta_fpr']:+.3f} [{r['delta_fpr_ci_low']:+.3f}, {r['delta_fpr_ci_high']:+.3f}]"
            if "delta_fpr" in r
            else ""
        )
        lines.append(
            f"| {r['detector']} | {r['condition']} | {r['fpr']:.3f} [{r['fpr_ci_low']:.3f}, "
            f"{r['fpr_ci_high']:.3f}] | {r['mean_p_tape']:.3f} | {delta} | "
            f"{r.get('mcnemar_p_holm', float('nan')):.3g} | "
            f"{r.get('wilcoxon_p_holm', float('nan')):.3g} |"
        )
    if unavailable:
        lines += [
            "",
            "Presets not scored: " + "; ".join(f"`{k}` ({v})" for k, v in unavailable.items()),
        ]
    lines += ["", "```json", json.dumps(hyp, indent=2, default=float), "```", ""]
    md = "\n".join(lines) + "\n"
    (out / "fool_test.md").write_text(md, encoding="utf-8")
    write_run_info(out / "fool_test_run", cfg, "fool-test", {"conditions": list(conditions)})
    print(md)


__all__ = ["FoolTestLockedError", "all_presets", "run"]

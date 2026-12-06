"""P6 ablation: how much each effect in the best chain contributes.

Each active effect is switched off in turn and the chain re-scored on every MUSDB18 **train**
excerpt with the search detector (``search.detector``). Reported: the drop in mean P(tape) and
in fool rate versus the full chain, each with a song-bootstrap 95% CI.
"""

from __future__ import annotations

import copy
import json

import numpy as np

from tapefool.config import Config
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.scoring import Scorer, load_pool, process, rq2_dir, song_bootstrap_ci


def run(cfg: Config) -> None:
    seed = int(cfg["seed"])
    set_global_seed(seed)
    out = rq2_dir(cfg)
    best = json.loads((out / "best_chain.json").read_text(encoding="utf-8"))
    chain = best["chain"]
    scorer = Scorer(cfg, best["detector"])
    pool = load_pool(cfg, "train")
    thr = scorer.threshold
    p_full = scorer.proba(process(pool, chain, cfg, seed))
    rows = []
    for effect, spec in chain.items():
        if not spec.get("on"):
            continue
        reduced = copy.deepcopy(chain)
        reduced[effect]["on"] = False
        p = scorer.proba(process(pool, reduced, cfg, seed))
        drop_p = p_full - p
        drop_hit = (p_full >= thr).astype(float) - (p >= thr).astype(float)
        lo_p, hi_p = song_bootstrap_ci(drop_p, pool.songs, cfg, seed)
        lo_f, hi_f = song_bootstrap_ci(drop_hit, pool.songs, cfg, seed)
        rows.append(
            {
                "effect": effect,
                "drop_mean_p_tape": float(drop_p.mean()),
                "ci": [lo_p, hi_p],
                "drop_fool_rate": float(drop_hit.mean()),
                "fool_rate_ci": [lo_f, hi_f],
            }
        )
    rows.sort(key=lambda r: -r["drop_mean_p_tape"])
    payload = {
        "full_chain": {
            "mean_p_tape": float(p_full.mean()),
            "fool_rate": float((p_full >= thr).mean()),
        },
        "ablations": rows,
    }
    (out / "ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# RQ2: ablation of the best chain",
        "",
        f"Full chain on {len(pool.ids)} train excerpts: mean P(tape) "
        f"{p_full.mean():.3f}, fool rate {np.mean(p_full >= thr):.3f}.",
        "",
        "| Effect removed | Drop in mean P(tape) [95% CI] | Drop in fool rate [95% CI] |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['effect']} | {r['drop_mean_p_tape']:.3f} [{r['ci'][0]:.3f}, "
            f"{r['ci'][1]:.3f}] | {r['drop_fool_rate']:.3f} [{r['fool_rate_ci'][0]:.3f}, "
            f"{r['fool_rate_ci'][1]:.3f}] |"
        )
    md = "\n".join(lines) + "\n"
    (out / "ablation.md").write_text(md, encoding="utf-8")
    write_run_info(out / "ablation_run", cfg, "ablation", {"effects": len(rows)})
    print(md)


__all__ = ["run"]

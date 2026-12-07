"""Uncertainty and significance (docs/METRICS.md, "Uncertainty and significance").

Every helper is unit-tested against reference values in tests/test_metrics_stats.py.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def wilson_ci(successes: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + ci / 2)
    phat = successes / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def grouped_bootstrap(
    metric: Callable[[np.ndarray], float],
    groups: np.ndarray,
    n_iter: int,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling whole groups with replacement.

    ``metric`` receives an index array into the original rows. Resamples where the metric is
    undefined (NaN, e.g. one class missing) are skipped.
    """
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = float(metric(np.arange(len(groups))))
    vals = []
    for _ in range(n_iter):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = metric(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, float(lo), float(hi)


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray, exact_below: int = 25) -> dict:
    """McNemar's test on paired correctness (or paired decisions). Exact binomial if b+c small."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    disc = n01 + n10
    if disc == 0:
        return {"b": n01, "c": n10, "statistic": 0.0, "p_value": 1.0, "exact": True}
    if disc < exact_below:
        p = stats.binomtest(min(n01, n10), disc, 0.5).pvalue
        return {"b": n01, "c": n10, "statistic": float(min(n01, n10)), "p_value": float(p),
                "exact": True}  # fmt: skip
    chi2 = (abs(n01 - n10) - 1) ** 2 / disc  # continuity-corrected
    return {"b": n01, "c": n10, "statistic": float(chi2),
            "p_value": float(stats.chi2.sf(chi2, 1)), "exact": False}  # fmt: skip


def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    """DeLong et al. (1988) test for two correlated ROC AUCs (fast version, Sun & Xu 2014)."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    preds = np.vstack([p_a, p_b]).astype(float)
    aucs, v10, v01 = [], [], []
    for s in preds:
        x, yy = s[pos], s[neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.array(v10)), np.cov(np.array(v01))
    cov = s10 / m + s01 / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": aucs[0], "auc_b": aucs[1], "diff": diff, "z": 0.0, "p_value": 1.0}
    z = diff / np.sqrt(var)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff),
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z)))}  # fmt: skip


def wilcoxon_paired(before: np.ndarray, after: np.ndarray) -> dict:
    """Wilcoxon signed-rank test on paired values with matched-pairs rank-biserial r."""
    d = np.asarray(after, float) - np.asarray(before, float)
    d = d[d != 0]
    if d.size == 0:
        return {"statistic": 0.0, "p_value": 1.0, "rank_biserial": 0.0, "n": 0}
    res = stats.wilcoxon(d)
    ranks = stats.rankdata(np.abs(d))
    r_plus, r_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    r = (r_plus - r_minus) / ranks.sum()
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "rank_biserial": float(r), "n": int(d.size)}  # fmt: skip


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()

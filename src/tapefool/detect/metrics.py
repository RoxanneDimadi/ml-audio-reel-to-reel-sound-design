"""Detection metrics (docs/METRICS.md). Positive class = tape.

Key names are the exact CSV columns and MLflow metric keys.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-12


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    return {
        "tp": int(np.sum((y == 1) & (pred == 1))),
        "fn": int(np.sum((y == 1) & (pred == 0))),
        "fp": int(np.sum((y == 0) & (pred == 1))),
        "tn": int(np.sum((y == 0) & (pred == 0))),
    }


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Section 8.1: metrics at a decision threshold (P(tape) >= threshold means tape)."""
    pred = (np.asarray(p) >= threshold).astype(int)
    c = confusion(y, pred)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    n = tp + fn + fp + tn
    tpr, fpr = _safe_div(tp, tp + fn), _safe_div(fp, fp + tn)
    tnr, fnr = _safe_div(tn, tn + fp), _safe_div(fn, tp + fn)
    precision, npv = _safe_div(tp, tp + fp), _safe_div(tn, tn + fn)
    f1 = _safe_div(2 * precision * tpr, precision + tpr) if tp else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_div(tp * tn - fp * fn, denom) if denom else 0.0
    p_o = _safe_div(tp + tn, n)
    p_e = _safe_div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    kappa = _safe_div(p_o - p_e, 1 - p_e) if p_e != 1 else 0.0
    return {
        **{k: float(v) for k, v in c.items()},
        "threshold": float(threshold),
        "tpr": tpr, "fnr": fnr, "fpr": fpr, "tnr": tnr,
        "precision": precision, "npv": npv, "f1": f1,
        "balanced_accuracy": (tpr + tnr) / 2,
        "mcc": mcc, "cohen_kappa": kappa,
    }  # fmt: skip


def eer(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold (interpolated where FPR crosses FNR)."""
    fpr, tpr, thr = roc_curve(y, p)
    fnr = 1 - tpr
    diff = fpr - fnr
    i = int(np.argmax(diff >= 0))  # first point where FPR >= FNR
    if i == 0:
        return float(fpr[0]), float(thr[0])
    # linear interpolation between i-1 and i
    d0, d1 = diff[i - 1], diff[i]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    rate = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t = thr[i - 1] + w * (thr[i] - thr[i - 1])
    return float(rate), float(np.clip(t, 0.0, 1.0))


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> float:
    """Highest TPR achievable with FPR <= target_fpr."""
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y: np.ndarray, p: np.ndarray, n_bins: int) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def ranking_metrics(
    y: np.ndarray, p: np.ndarray, fpr_points: list[float], ece_bins: int
) -> dict[str, float]:
    """Sections 8.2 and 8.3. Requires both classes in ``y``."""
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    rate, thr = eer(y, p)
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "prevalence": float(y.mean()),
        "eer": rate,
        "eer_threshold": thr,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, ece_bins),
    }
    for f in fpr_points:
        out[f"tpr_at_fpr_{round(f * 100)}"] = tpr_at_fpr(y, p, f)
    return out


def all_metrics(
    y: np.ndarray, p: np.ndarray, threshold: float, fpr_points: list[float], ece_bins: int
) -> dict[str, float]:
    return {**threshold_metrics(y, p, threshold), **ranking_metrics(y, p, fpr_points, ece_bins)}


def negative_only_metrics(p: np.ndarray, threshold: float) -> dict[str, float]:
    """Section 8.4: sets with only true negatives (MUSDB18). Fool rate = ``fpr``."""
    p = np.asarray(p, float)
    fpr = float(np.mean(p >= threshold)) if p.size else float("nan")
    return {
        "n": float(p.size),
        "fpr": fpr,
        "tnr": 1 - fpr,
        "mean_p_tape": float(p.mean()),
        "median_p_tape": float(np.median(p)),
    }


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximizing TPR - FPR (Youden's J).

    Placed halfway between the lowest score called tape at the best cut and the next score below
    it, so a perfectly separated validation set does not put the threshold on a single score
    (e.g. exactly 1.0), which new data would then almost never reach.
    """
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    i = int(np.argmax(tpr - fpr))
    cut = thr[i]
    if i + 1 < len(thr) and np.isfinite(cut):
        cut = (cut + thr[i + 1]) / 2
    return float(np.clip(cut, 0.0, 1.0))


def choose_threshold(y: np.ndarray, p: np.ndarray, rule: str, fixed: float = 0.5) -> float:
    if rule == "youden_j":
        return youden_threshold(y, p)
    if rule == "eer":
        return eer(y, p)[1]
    if rule == "fixed":
        return float(fixed)
    raise ValueError(f"Unknown threshold rule '{rule}' (youden_j | eer | fixed)")


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Section 8.5: surrogate quality."""
    return {
        "r2": float(r2_score(y, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
    }

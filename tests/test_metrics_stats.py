from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from tapefool.detect import metrics as det_metrics
from tapefool.detect import stats as det_stats

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 400)
P = np.clip(0.35 * Y + rng.uniform(0, 0.65, 400), 0, 1)


def test_threshold_metrics_match_sklearn() -> None:
    m = det_metrics.threshold_metrics(Y, P, 0.5)
    pred = (P >= 0.5).astype(int)
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(Y, pred))
    assert m["f1"] == pytest.approx(f1_score(Y, pred))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(Y, pred))
    assert m["cohen_kappa"] == pytest.approx(cohen_kappa_score(Y, pred))
    assert m["tpr"] + m["fnr"] == pytest.approx(1) and m["fpr"] + m["tnr"] == pytest.approx(1)
    assert m["tp"] + m["fn"] + m["fp"] + m["tn"] == len(Y)


def test_hand_computed_confusion() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    m = det_metrics.threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["tpr"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(1 / 5)
    assert m["precision"] == pytest.approx(2 / 3) and m["npv"] == pytest.approx(4 / 5)


def test_eer_and_operating_points() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])  # one error each side
    rate, thr = det_metrics.eer(y, p)
    assert rate == pytest.approx(0.25)
    assert 0.3 <= thr <= 0.7
    perfect = det_metrics.ranking_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), [0.01], 10
    )
    assert perfect["roc_auc"] == 1 and perfect["eer"] == 0 and perfect["tpr_at_fpr_1"] == 1


def test_ece_perfect_and_bad() -> None:
    y = np.array([0] * 50 + [1] * 50)
    assert det_metrics.ece(y, np.full(100, 0.5), 10) == pytest.approx(0.0)
    assert det_metrics.ece(y, np.where(y == 1, 0.0, 1.0), 10) == pytest.approx(1.0)


def test_negative_only_and_threshold_rules() -> None:
    m = det_metrics.negative_only_metrics(np.array([0.1, 0.6, 0.7, 0.2]), 0.5)
    assert m["fpr"] == 0.5 and m["tnr"] == 0.5 and m["mean_p_tape"] == pytest.approx(0.4)
    t = det_metrics.choose_threshold(Y, P, "youden_j")
    assert 0 < t < 1
    assert det_metrics.choose_threshold(Y, P, "fixed", 0.3) == 0.3
    with pytest.raises(ValueError):
        det_metrics.choose_threshold(Y, P, "nope")


def test_wilson_matches_statsmodels() -> None:
    assert det_stats.wilson_ci(7, 20) == pytest.approx(proportion_confint(7, 20, method="wilson"))
    assert det_stats.wilson_ci(0, 10)[0] == 0.0


def test_mcnemar_matches_statsmodels() -> None:
    a = np.array([1] * 30 + [0] * 12 + [1] * 50 + [0] * 8, bool)
    b = np.array([0] * 30 + [1] * 12 + [1] * 50 + [0] * 8, bool)
    ours = det_stats.mcnemar(a, b, exact_below=25)
    ref = sm_mcnemar([[50, 30], [12, 8]], exact=False, correction=True)
    assert ours["p_value"] == pytest.approx(ref.pvalue)
    small = det_stats.mcnemar(a[:5].copy(), b[:5].copy() | True)
    assert small["exact"]


def test_delong_reference_values() -> None:
    # AUCs must match sklearn; identical predictors give p = 1
    rng2 = np.random.default_rng(1)
    pb = np.clip(0.2 * Y + rng2.uniform(0, 0.8, len(Y)), 0, 1)
    r = det_stats.delong_test(Y, P, pb)
    assert r["auc_a"] == pytest.approx(roc_auc_score(Y, P))
    assert r["auc_b"] == pytest.approx(roc_auc_score(Y, pb))
    assert r["p_value"] < 0.05  # P is clearly more separable
    assert det_stats.delong_test(Y, P, P)["p_value"] == 1.0


def _naive_delong(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Textbook DeLong (1988) with explicit structural components, O(m*n)."""
    from scipy import stats

    def psi(x: float, z: float) -> float:
        return 1.0 if x > z else 0.5 if x == z else 0.0

    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    m, n = len(pos), len(neg)
    v10 = np.array([[np.mean([psi(s[i], s[j]) for j in neg]) for i in pos] for s in (a, b)])
    v01 = np.array([[np.mean([psi(s[i], s[j]) for i in pos]) for j in neg] for s in (a, b)])
    aucs = v10.mean(axis=1)
    cov = np.cov(v10) / m + np.cov(v01) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return float(z), float(2 * stats.norm.sf(abs(z)))


def test_delong_matches_textbook_formula() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.5, 0.7, 0.8, 0.9, 0.95])
    b = np.array([0.1, 0.5, 0.3, 0.7, 0.6, 0.2, 0.4, 0.8, 0.9, 0.95])
    r = det_stats.delong_test(y, a, b)
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert r["auc_b"] == pytest.approx(roc_auc_score(y, b))
    z, p = _naive_delong(y, a, b)
    assert r["z"] == pytest.approx(z) and r["p_value"] == pytest.approx(p)
    yy, pa, pb = Y[:60], P[:60], np.clip(P[:60] + rng.normal(0, 0.2, 60), 0, 1)
    z2, p2 = _naive_delong(yy, pa, pb)
    assert det_stats.delong_test(yy, pa, pb)["p_value"] == pytest.approx(p2)


def test_wilcoxon_rank_biserial() -> None:
    before = np.zeros(20)
    after = np.arange(1, 21, dtype=float)
    r = det_stats.wilcoxon_paired(before, after)
    assert r["rank_biserial"] == pytest.approx(1.0) and r["p_value"] < 0.001


def test_holm_matches_statsmodels() -> None:
    p = [0.01, 0.04, 0.03, 0.2]
    assert det_stats.holm(p) == pytest.approx(multipletests(p, method="holm")[1].tolist())


def test_grouped_bootstrap_resamples_groups() -> None:
    groups = np.repeat(np.arange(50), 4)
    y = np.repeat(rng.integers(0, 2, 50), 4)
    p = np.clip(0.4 * y + rng.uniform(0, 0.6, 200), 0, 1)

    def auc(idx: np.ndarray) -> float:
        yy = y[idx]
        return roc_auc_score(yy, p[idx]) if len(set(yy)) == 2 else float("nan")

    point, lo, hi = det_stats.grouped_bootstrap(auc, groups, 200, seed=1)
    assert lo <= point <= hi and hi - lo > 0


def test_youden_threshold_sits_between_classes() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.97, 0.99, 1.0])
    t = det_metrics.youden_threshold(y, p)
    assert 0.3 < t < 0.97 and t == pytest.approx((0.3 + 0.97) / 2)

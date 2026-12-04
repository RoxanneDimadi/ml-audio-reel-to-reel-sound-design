# Metrics

Positive class = **tape**. TP, FN, FP, TN are counts at the decision threshold; P(tape) is the predicted probability. The snake_case keys below are the exact CSV column names and MLflow metric keys. The raw confusion matrix (`tp`, `fn`, `fp`, `tn`) is always saved too.

## Threshold-dependent classification metrics

| Key | Name | Formula |
|---|---|---|
| `tpr` | Recall / sensitivity / true positive rate ("hit rate") | TP / (TP + FN) |
| `fnr` | False negative rate / miss rate | FN / (TP + FN) = 1 − TPR |
| `fpr` | False positive rate / fall-out ("false-alarm rate") | FP / (FP + TN) |
| `tnr` | Specificity / true negative rate | TN / (TN + FP) = 1 − FPR |
| `precision` | Positive predictive value | TP / (TP + FP) |
| `npv` | Negative predictive value | TN / (TN + FN) |
| `f1` | F1 score | 2 · precision · recall / (precision + recall) |
| `balanced_accuracy` | Balanced accuracy | (TPR + TNR) / 2 |
| `mcc` | Matthews correlation coefficient | (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)) |
| `cohen_kappa` | Cohen's kappa | (p_o − p_e) / (1 − p_e): agreement beyond chance |

## Baselines

Every metric table has rows for `dummy_stratified` (random guesses at the training class ratio), `dummy_prior` (always the majority class; its `balanced_accuracy` is 0.5 and `roc_auc` 0.5) and `mel_baseline`, next to each pretrained detector, plus the class counts the metrics were computed on.

## Threshold-free ranking and detection metrics

| Key | Name | Note |
|---|---|---|
| `roc_auc` | Area under the ROC curve | Detectors compared with the DeLong test |
| `pr_auc` | Average precision | Reported next to the positive-class prevalence |
| `eer` | Equal error rate | Rate where FPR = FNR; standard in audio spoofing (ASVspoof). `eer_threshold` saved too |
| `tpr_at_fpr_1`, `tpr_at_fpr_5`, `tpr_at_fpr_10` | TPR at a fixed FPR of 1%, 5%, 10% | Operating points from `eval.fpr_operating_points` |

## Probabilistic quality (calibration)

| Key | Name |
|---|---|
| `log_loss` | Binary cross-entropy |
| `brier` | Brier score: mean (P(tape) − label)² |
| `ece` | Expected calibration error over `eval.ece_bins` equal-width bins: Σ (n_b / N) · \|mean P(tape)_b − frac. tape_b\| |

Plus a reliability diagram per detector.

## Negative-only sets (MUSDB18, before and after effects)

These contain only true negatives, so only `fpr`, `tnr`, `mean_p_tape` and `median_p_tape` are reported. TPR, precision, AUC and EER are never reported on them.

- **Fool rate** = `fpr` on processed excerpts.
- **`delta_fpr`** = `fpr` after − `fpr` before (the key RQ2 effect).

## Regression metrics (random-chain surrogate)

`r2`, `rmse`, `mae` from K-fold cross-validation (`random_chains.surrogate_cv_folds`), each reported against a mean-prediction baseline.

## Uncertainty and significance

| Tool | Used for |
|---|---|
| Bootstrap 95% CI (percentile, `eval.bootstrap_iters`) | Every metric; resamples 60 s blocks of each recording (Aalto `cv_group`, a block bootstrap) or songs (MUSDB18), never single clips |
| DeLong test | Paired ROC AUC comparison between detectors |
| McNemar's test (exact binomial when discordant pairs < 25) | Paired classification comparisons |
| Wilson interval | Single proportions (fool rate, listener tape rate) |
| Wilcoxon signed-rank + rank-biserial r | Paired P(tape) shifts |
| Holm-Bonferroni | Within each family of tests (see ANALYSIS_PLAN.md §4) |

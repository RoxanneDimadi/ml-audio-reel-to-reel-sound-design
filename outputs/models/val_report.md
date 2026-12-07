# Detector validation (Aalto val split)

**Primary detector:** `mel_baseline`
**Second detector:** `clap_music`

| model | roc_auc | roc_auc_ci_low | roc_auc_ci_high | balanced_accuracy | tpr | fpr | eer | log_loss | ece | threshold | C | musdb_train_fpr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dummy_stratified | 0.499 | 0.467 | 0.527 | 0.499 | 0.494 | 0.495 | 0.501 | 13.816 | 0.500 | 0.500 |  |  |
| dummy_prior | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 | 0.000 | 0.500 | 0.690 | 0.031 | 0.500 |  |  |
| mel_baseline_uncalibrated | 1.000 | 0.998 | 1.000 | 0.998 | 1.000 | 0.005 | 0.005 | 0.073 | 0.054 | 0.160 | 0.100 |  |
| mel_baseline | 1.000 | 0.998 | 1.000 | 0.998 | 1.000 | 0.005 | 0.005 | 0.020 | 0.007 | 0.451 | 0.100 | 0.138 |
| panns_cnn14_uncalibrated | 0.559 | 0.473 | 0.671 | 0.589 | 0.290 | 0.111 | 0.435 | 5.669 | 0.342 | 0.206 | 0.010 |  |
| panns_cnn14 | 0.578 | 0.506 | 0.675 | 0.589 | 0.290 | 0.111 | 0.435 | 0.675 | 0.048 | 0.537 | 0.010 | 0.241 |
| clap_music | 0.998 | 0.994 | 1.000 | 0.986 | 0.994 | 0.023 | 0.017 | 0.052 | 0.016 | 0.397 | 0.100 | 0.026 |
| clap_zero_shot | 0.988 | 0.964 | 1.000 | 0.967 | 0.994 | 0.060 | 0.034 | 0.157 | 0.044 | 0.500 |  |  |

`musdb_train_fpr`: share of unprocessed MUSDB18 *train* excerpts called tape (all are clean). Test songs are untouched until the fool test.

## By tape configuration (validation)

| model | tape_config | balanced_accuracy | roc_auc |
|---|---|---|---|
| mel_baseline | 3.75IPS_SCOTCH | 1.000 | 1.000 |
| mel_baseline | 7.5IPS_MAXELL | 1.000 | 1.000 |
| panns_cnn14 | 3.75IPS_SCOTCH | 0.602 | 0.611 |
| panns_cnn14 | 7.5IPS_MAXELL | 0.597 | 0.609 |
| clap_music | 3.75IPS_SCOTCH | 0.983 | 1.000 |
| clap_music | 7.5IPS_MAXELL | 0.983 | 0.997 |

## Notes

- **FLAG:** the mel baseline has the best validation ROC AUC.
- Extra clean examples: 160 MUSDB18 train excerpts in training, 40 in validation (40 + 10 songs); `musdb_train_fpr` uses only the 195 excerpts of songs kept for the effects search.
- Class balance: train 1914 tape / 2074 clean; val 176 tape / 216 clean.
- Train groups (cv_group): 70; val groups: 18.
- mel_baseline: validation ECE 0.054 > 0.05; Platt scaling fit on validation (ECE after 0.007). Uncalibrated row shown as `<name>_uncalibrated`.
- panns_cnn14: validation ECE 0.342 > 0.05; Platt scaling fit on validation (ECE after 0.048). Uncalibrated row shown as `<name>_uncalibrated`.
- afxrep not trained: st-ito is not installed (install with `uv sync --extra afxrep`)

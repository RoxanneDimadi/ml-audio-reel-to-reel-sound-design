# RQ3: does it sound the same to the human ear?

Each response sheet is analyzed on its own. Tape rate = share of clips answered real tape or tape-like effects (Wilson 95% CI over clips); the detector column is the search detector's tape rate on the same clips. p-values are Holm-adjusted within each sheet (family F3).

## responses_2026-12-07T00-08-17-839Z

| Condition | Clips | Tape rate [95% CI] | Binomial p vs. 0.5 | Detector tape rate | Gap (detector − ear) | McNemar p |
|---|---|---|---|---|---|---|
| clean_musdb | 8 | 0.62 [0.31, 0.86] | 1 | 0.00 | -0.62 | 0.562 |
| optuna_chain | 8 | 0.38 [0.14, 0.69] | 1 | 1.00 | +0.62 | 0.562 |
| chowtape_plugin | 8 | 0.50 [0.22, 0.78] | 1 | 0.00 | -0.50 | 0.75 |
| akai_target | 8 | 0.12 [0.02, 0.47] | 0.562 | 1.00 | +0.88 | 0.156 |
| akai_input | 8 | 0.38 [0.14, 0.69] | 1 | 0.00 | -0.38 | 1 |

Agreement with the detector: 0.40 (Cohen's kappa -0.25).
Real Akai tape vs. its digital input: TPR 0.12, FPR 0.38, balanced accuracy 0.38.
H3a supported: **False**.
H3b supported: **True**.

# RQ3: does it sound the same to the human ear?

My answers are analyzed one answer sheet at a time. Tape rate = share of clips I answered real tape or tape-like effects (Wilson 95% CI over clips); the detector column is the search detector's tape rate on the same clips. p-values are Holm-adjusted within each answer sheet (family F3).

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

## responses_2026-12-07T04-35-01-557Z

| Condition | Clips | Tape rate [95% CI] | Binomial p vs. 0.5 | Detector tape rate | Gap (detector − ear) | McNemar p |
|---|---|---|---|---|---|---|
| clean_musdb | 8 | 0.12 [0.02, 0.47] | 0.703 | 0.00 | -0.12 | 1 |
| optuna_chain | 8 | 0.62 [0.31, 0.86] | 1 | 1.00 | +0.38 | 1 |
| chowtape_plugin | 8 | 0.38 [0.14, 0.69] | 1 | 0.00 | -0.38 | 1 |
| akai_target | 8 | 0.50 [0.22, 0.78] | 1 | 1.00 | +0.50 | 1 |
| akai_input | 8 | 0.25 [0.07, 0.59] | 1 | 0.00 | -0.25 | 1 |

Agreement with the detector: 0.68 (Cohen's kappa 0.32).
Real Akai tape vs. its digital input: TPR 0.50, FPR 0.25, balanced accuracy 0.62.

Three answers (share of each condition's clips given each answer; the right one is real tape for akai_target, tape-like effects for optuna_chain and chowtape_plugin, digital otherwise):

| Condition | Real tape | Tape-like effects | Digital | Right label |
|---|---|---|---|---|
| clean_musdb | 0.12 | 0.00 | 0.88 | 0.88 |
| optuna_chain | 0.25 | 0.38 | 0.38 | 0.38 |
| chowtape_plugin | 0.25 | 0.12 | 0.62 | 0.12 |
| akai_target | 0.25 | 0.25 | 0.50 | 0.25 |
| akai_input | 0.25 | 0.00 | 0.75 | 0.75 |

Right label overall: 0.47 [0.33, 0.63] of 40 clips; chance is 0.33 (one-sided binomial, Holm p 0.485).
H3a supported: **False**.
H3b supported: **True**.
H3c supported: **False**.

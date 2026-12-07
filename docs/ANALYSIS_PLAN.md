# Analysis plan (P1 problem framing)

Positive class = **tape**. Metric names refer to [`METRICS.md`](METRICS.md).

## 1. Research questions and hypotheses

| ID | Question | Hypotheses |
|---|---|---|
| RQ1 Detection | How accurately can a frozen pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best? | **H1a** The primary detector reaches `balanced_accuracy` ≥ 0.90 on the Aalto test split. **H1b** It beats the `mel_baseline` detector on `roc_auc` (DeLong). **H1c** Its `fpr` on unprocessed MUSDB18 test excerpts is < 0.10. **H1d** Its `tpr` on CHOWTape test clips is lower than its `tpr` on Akai test clips, for each of the two CHOWTape emulations (plain and wow/flutter), reported separately. |
| RQ2 Effects | Which studio effects, at which settings, make a clean song register as tape, and does the best chain generalize to unseen songs and a second detector? | **H2a** In the random-chain study, low-pass/high-shelf rolloff and saturation have the two largest mean \|SHAP\| values; reverb ranks in the bottom half. **H2b** On the 50 MUSDB18 test songs, the best chain raises the primary detector's `fpr` (fool rate) from < 0.10 to > 0.70. **H2c** The second detector's `fpr` also rises significantly (partial transfer), but less than the primary's. |
| RQ3 Perception | Does it sound the same to the human ear? | **H3a** Responses label `optuna_chain` clips as tape less often than the search detector does. **H3b** The response-vs-detector gap is smaller for `chowtape_plugin` than for `optuna_chain`. **H3c** Each clip is answered real tape, tape-like effects or digital, and the right label is given more often than chance (1/3). |

## 2. Data quality gate and grouping (before any modeling)

No model is trained until `tapefool data-quality` passes. It checks, on the raw files:

- missing, unreadable and unpaired files per subset and split;
- sample rate, channel count and sample format per subset (standardized in preprocessing to 44.1 kHz mono float32), and input/target length per pair;
- NaN/inf samples (blocking), near-silent files and clipping (reported);
- **exact duplicates by audio content** (hash of the decoded samples): the same clean passage reused across pairs or tape speeds gets one `content_group`;
- **group leakage**: any `content_group` (Aalto) or song (MUSDB18) present in more than one split is a blocking failure;
- **class balance** by subset, tape speed and split (clips and minutes per class), reported before any score.

**Splits.** There is no random `train_test_split` anywhere (a test enforces this). The Akai data is **8 long recording pairs** (per tape speed: 2 in the Train folder, 1 in Val, 1 in Test; 15 to 30 minutes each; see `outputs/data_report.md`). The Train and Val folders turned out to hold the **same source program** re-recorded (correlation about 0.91–1.00), and the Test folder a different program, so the folders cannot give an independent validation set (DECISIONS 44). Splits are therefore (`aalto.split_mode: new_music`, DECISIONS 47): **train** = every Train and Val recording; the Test-folder program (a 5-minute collage of ~3.4 s clips, then one continuous 10-minute piece) is split in time, each part in half, into **validation** (collage 0–148.06 s, continuous 299.3–595 s) and **test** (collage 148.06–298 s, continuous 600–900 s), at both tape speeds; clips that cross a cut are dropped. The collage halves share no music; the continuous halves are different passages of one piece (a stated limitation). Each recording is cut into contiguous 60 s blocks (`audio.group_block_seconds`): in training, `cv_group` = time block shared across the re-recordings, so one passage never sits on both sides of a fold; in validation and test, `cv_group` = part + split + block. Cross-validation uses `GroupKFold` on `cv_group`, and bootstrap CIs resample `cv_group` (Aalto) or `song` (MUSDB18). Aalto clips use the left channel only; the right channel is a sync-pulse track (DECISIONS 45). Test results are reported per tape speed and per part (collage, continuous).

**Baselines beside every score.** Every detector metric table also reports: a stratified-random dummy and a prior (always-majority) dummy, which show what chance looks like given the class balance, and the average log-mel logistic regression. A pretrained detector is only called "better" if it beats `mel_baseline` (DeLong, family F1).

## 3. Data used by each test

| Test | Data | Unit of resampling |
|---|---|---|
| Detector training, C tuning | Akai inputs (0) and targets (1) from the Train and Val folders (`ReelToReel_Dataset_MiniPulse100_AKAI_*`), plus 40 clean MUSDB18 train songs (0) | `cv_group` (GroupKFold) |
| Model selection, threshold, calibration | First half of each part of the Test-folder program (Akai), plus 10 clean MUSDB18 train songs | — |
| RQ1 headline metrics | Second half of each part of the Test-folder program, Akai inputs and targets; evaluated **once** | `cv_group` |
| Emulation check (H1d) | CHOWTape targets of each emulation (`chowtape`, `chowtape_wowflutter`) in the test time ranges vs. Akai targets | `cv_group` |
| Negative-only check (H1c) | Unprocessed MUSDB18 excerpts, `train` and `test` reported separately | `song` |
| Random chains, Optuna, ablation (H2a) | The 50 MUSDB18 `train` songs not used by the detectors | `song` |
| Fool test, transfer (H2b, H2c) | MUSDB18 `test` songs only; touched **once** | `song` |
| Listening test (RQ3) | MUSDB18 `test` (clean, chain, CHOWTape plugin); Akai input and target from the test time ranges | clip (I take the test myself) |

Half of the MUSDB18 **train** songs (50 whole songs, seeded; 10 of them in validation) are extra **clean** examples for the detectors (`detector.extra_clean`). The first training run (2026-12-06, before any test data was touched) showed why: with only Aalto inputs as clean, every detector called 62 to 98% of clean MUSDB18 songs tape, because it had learned "unlike the Aalto inputs" rather than tape. The other 50 train songs are used only by the effects search, and the 50 test songs only by the fool test and the listening test, so neither is ever seen by a detector. Risk, reported: the detector could learn "MUSDB18-style music = clean"; the effects search shows whether processing can still move it. See DECISIONS.md entry 43.

## 4. Primary and secondary metrics

| Question | Primary metric | Secondary metrics |
|---|---|---|
| RQ1 | `balanced_accuracy` on the Aalto test split (at the validation threshold); model comparison by `roc_auc` | `tpr`, `fpr`, `tnr`, `precision`, `npv`, `f1`, `mcc`, `cohen_kappa`, `pr_auc`, `eer`, `tpr_at_fpr_{1,5,10}`, `log_loss`, `brier`, `ece`; breakdown by `tape_speed_ips` and `tape_config` |
| RQ2 | `delta_fpr` (fool rate after − before) on MUSDB18 test excerpts, search detector (`search.detector`, CLAP) | `fpr` with Wilson CI, mean/median P(tape), paired P(tape) shift, second-detector `fpr`; surrogate `r2`, `rmse`, `mae`; mean \|SHAP\| per effect; ablation drops |
| RQ3 | My "tape" rate (answered real tape or tape-like effects) for `optuna_chain` vs. the detector's tape rate on the same clips | Per-condition rates with Wilson CIs over clips; my accuracy on the Akai conditions (`tpr`, `fpr`, `balanced_accuracy`); Cohen's kappa vs. the detector; with three answers, the share given each answer per condition and the overall right-label rate |

## 5. Decision rules

- **Threshold:** chosen on the Aalto validation split by **Youden's J** (maximize TPR − FPR), then frozen for every later stage, including the fool test and the listening-test key.
- **Primary detector:** the detector with the highest validation `roc_auc`. **Second detector:** the best validation `roc_auc` among the remaining *pretrained* embedders (never `mel_baseline`). Ties are broken by lower validation `log_loss`.
- **Search detector (RQ2, RQ3):** `search.detector`, set to `clap_music` by Roxy as the detector that caught the most real tape while leaving clean songs alone (DECISIONS 46). The fool test's second detector is the selection's other detector (the primary if the search detector is the second).
- **Calibration:** none by default. If validation `ece` > 0.05, fit Platt scaling on validation, report both calibrated and uncalibrated metrics, and log the choice.
- **Significance level:** alpha = 0.05, two-sided unless stated.
- **Multiple comparisons:** Holm-Bonferroni within each family:
  - F1: pairwise detector comparisons on the Aalto test split (DeLong for `roc_auc`, McNemar for classifications).
  - F2: fool-test comparisons, {chain, CHOWTape plugin} × {search detector, second detector} vs. unprocessed (McNemar and Wilcoxon).
  - F3: tests on my answers (exact binomial vs. 0.5 per condition, exact McNemar my answers vs. detector, and with three answers the one-sided exact binomial of the right-label rate vs. 1/3).
- **Confidence intervals:** bootstrap 95% percentile intervals (2,000 iterations) resampling blocks (`cv_group`) or songs; Wilson intervals for single proportions.
- **Effect sizes:** reported for every test (AUC difference, `delta_fpr`, rank-biserial r, odds ratios).

## 6. Hypothesis tests

| Hypothesis | Test | Supported if |
|---|---|---|
| H1a | Bootstrap CI of `balanced_accuracy` | Point estimate ≥ 0.90 |
| H1b | DeLong test, primary vs. `mel_baseline` (family F1) | Holm-adjusted p < 0.05 and primary AUC higher |
| H1c | Wilson CI of `fpr` on unprocessed MUSDB18 test excerpts | Upper CI bound < 0.10 |
| H1d | For each emulation separately (Holm across the two): two-proportion comparison of `tpr` (CHOWTape vs. Akai), paired block bootstrap by `cv_group` (the CHOWTape and Akai versions of a block are resampled together) | CI of the difference excludes 0 and CHOWTape lower |
| H2a | Mean \|SHAP\| ranking from the surrogate (only if surrogate CV `r2` > mean baseline) | Rolloff and saturation ranked 1–2; reverb in the bottom half |
| H2b | McNemar (unprocessed vs. chain classifications) and Wilcoxon signed-rank on paired P(tape) (family F2) | Holm-adjusted p < 0.05, `fpr` before < 0.10, after > 0.70 |
| H2c | Same tests on the second detector | Second-detector `fpr` rises significantly; its `delta_fpr` < primary's |
| H3a | My tape rate on `optuna_chain` clips vs. the detector's tape rate on the same clips (Wilson CIs over clips; exact McNemar) | My tape rate falls below the detector's |
| H3b | Gap (detector rate − my rate) for `chowtape_plugin` vs. `optuna_chain` | The gap is smaller for CHOWTape |
| H3c | With three answers: right label (Akai output = real tape; Optuna chain and CHOW Tape = tape-like effects; clean song and Akai input = digital), one-sided exact binomial vs. 1/3 (family F3) | Holm-adjusted p < 0.05 |

## 7. What counts as "generalizes"

- **The detector generalizes (RQ1)** if, on the untouched Aalto test split, `balanced_accuracy` ≥ 0.90 with the validation threshold, and the test `roc_auc` is within the bootstrap CI of the validation `roc_auc` (no large val-to-test drop).
- **The chain generalizes across songs (RQ2)** if its fool rate on the 50 held-out test songs is at least 0.70 and within 0.10 of its fool rate on all 100 training songs (re-scored in `optuna-search`).
- **The chain transfers across detectors (RQ2)** if the second detector's `fpr` on processed test songs rises significantly (H2c). High `fpr` on both suggests real tape traits; high `fpr` only on the tuned detector suggests a blind spot.

## 8. Planned flags and fallbacks

- If the search detector's `fpr` on unprocessed MUSDB18 is > 0.50, or P(tape) is near zero for every song, this is flagged at the top of the report. The effects search is only meaningful if clean songs score low but not uniformly zero. This is reported, not fixed by training on MUSDB18.
- If AFx-Rep cannot load, RQ1 compares PANNs, CLAP and the mel baseline only.

- Redo (DECISIONS 44, 45 and 47): the first run's validation inputs were the same music as training, so the split was rebuilt and the test re-run once with the owner's approval. Aalto clips use the left channel only (the right channel is a sync-pulse track). Training uses all Akai Train and Val recordings (one source program); the Test-folder program is split into validation and test, each half of the 5-minute collage and of the 10-minute continuous piece, with test scores reported per part. Validation and test share no collage clips but do share the continuous piece (different passages).

## 9. Ground truth (Muller et al., CHI 2019)

"Tape" means "went through this Akai 4000D machine" (or the CHOWTape emulation, for evaluation only). Every labeling and processing choice is in `configs/default.yaml` and `DECISIONS.md`; the report places each step on Muller et al.'s scale (discovery, capture, curation, design, creation).

## References

- Mikkonen et al. (2023), Neural Modeling of Magnetic Tape Recorders, DAFx. https://arxiv.org/abs/2305.16862
- Aalto Magnetic Tape Recorder Dataset v1.1.0. https://zenodo.org/records/8085482
- MUSDB18-HQ. https://zenodo.org/records/3338373
- Kong et al. (2020), PANNs. https://arxiv.org/abs/1912.10211
- LAION CLAP. https://github.com/LAION-AI/CLAP
- Steinmetz et al. (2024), ST-ITO / AFx-Rep. https://arxiv.org/abs/2410.21233
- Steinmetz, Bryan & Reiss (2022), DeepAFx-ST. https://arxiv.org/abs/2207.08759
- Akiba et al. (2019), Optuna. https://arxiv.org/abs/1907.10902
- Lundberg & Lee (2017), SHAP. https://arxiv.org/abs/1705.07874
- ASVspoof 2021 evaluation plan. https://arxiv.org/abs/2109.00535
- Chowdhury (2019), CHOW Tape. https://github.com/jatinchowdhury18/AnalogTapeModel
- Carlini & Wagner (2018), Audio Adversarial Examples. https://arxiv.org/abs/1801.01944
- Muller et al. (2019), How Data Science Workers Work with Data, CHI. https://doi.org/10.1145/3290605.3300356

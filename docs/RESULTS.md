# Results

Every result of the project in one place: the data, the detectors (RQ1), the effects search and fool test (RQ2) and the listening test (RQ3). Numbers come from the final run of the pipeline (`mise run all`, seed 512). The pipeline writes the same tables to the readable reports and tables in `outputs/` and gathers them in [outputs/REPORT.md](../outputs/REPORT.md). Metric definitions are in [METRICS.md](METRICS.md), and the hypotheses and decision rules are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

**Contents:** [Summary](#summary) · [How to read the numbers](#how-to-read-the-numbers) · [Data](#data) · [RQ1: detection](#rq1-detection) · [RQ2: effects](#rq2-which-effects-make-a-clean-song-read-as-tape) · [RQ3: listening](#rq3-does-it-sound-the-same-to-the-human-ear) · [Hypotheses](#all-hypotheses) · [Limitations](#limitations) · [Summary tables](#summary-tables)

---

## Summary

- **Real tape from this Akai machine is easy for a model to detect.** On music the detectors never trained on, the simple mel-spectrum baseline labels all 352 test clips correctly. CLAP gets 323 of 352 right (balanced accuracy 0.918), and PANNs only 185 of 352 (0.526), barely above chance.
- **Only CLAP leaves clean songs alone.** It calls 0 of 200 clean MUSDB18 test excerpts tape, while the mel baseline calls 30 of them (15%) tape. That is why CLAP is the detector the effects search tries to fool.
- **Neither detector accepts the CHOWTape emulation as real tape.** The mel baseline catches 0 of 176 CHOWTape clips, CLAP 2 of 176.
- **Added hiss is what makes a song read as tape.** In the random chains and the ablation, hiss dominates; rolloff and saturation matter far less than expected.
- **The best effects chain fools both detectors on songs it never saw.** CLAP calls 181 of 200 processed test excerpts tape (0 before processing), and the mel baseline, never optimized against, calls all 200 tape (30 before). CHOW Tape at its default settings fools neither.
- **By ear, I recognized clean audio but not the tape sound.** With three answers I got 19 of 40 clips right (48%, chance 33%, not significant after correction): 13 of 16 clean clips, but only 2 of 8 real tape and 4 of 16 tape-like effects clips. Real tape and the effects mostly sounded digital to me, and I could not tell them apart from each other.

## How to read the numbers

- **Positive = tape, negative = raw (clean digital).** Every count below is at the detector's frozen threshold, chosen on validation.
- **TP (tape caught):** a tape clip correctly called tape. **FN (tape missed):** a tape clip called raw. **FP (false alarm):** a raw clip called tape. **TN (raw correct):** a raw clip correctly called raw.
- **TPR** (recall, hit rate) = TP / all tape clips. **FPR** (false-alarm rate) = FP / all raw clips. **TNR** = 1 − FPR, **FNR** = 1 − TPR.
- **Balanced accuracy** = (TPR + TNR) / 2, so 0.5 is chance however the classes are balanced. **ROC AUC** is how often a random tape clip scores higher than a random raw clip (0.5 = chance, 1 = perfect ranking). **EER** is the error rate where misses and false alarms are equal.
- **On sets with only clean audio** (the MUSDB18 songs), only false alarms are possible, so only the share called tape is reported. In the fool test that share is the **fool rate**.
- Square brackets are 95% confidence intervals: block bootstrap over 60-second blocks for Akai clips, bootstrap over songs for MUSDB18, Wilson intervals for single proportions. p-values are Holm-adjusted within each family of tests.
- **Baselines** are on every table: `dummy_stratified` guesses at random in the training class ratio, `dummy_prior` always says the majority class.

## Data

**Aalto Magnetic Tape Recorder Dataset (Akai 4000D).** Two tape setups, 7.5 IPS on Maxell tape and 3.75 IPS on 1970s Scotch tape. Per setup there are 4 long recording pairs (clean input and its tape output): 2 in the Train folder (60 min), 1 in Val (20 min) and 1 in Test (15 min). All files are 44.1 kHz stereo; only the left channel is used, since the right channel holds sync pulses.

**Preprocessing.** Each tape output is aligned to its input: the machine delays it by about 160 ms at 7.5 IPS and about 320 ms at 3.75 IPS (correlation 0.78–0.90, drift under 2 ms). The recordings are cut into 5-second clips, and every clip is loudness-normalized to −23 LUFS. No silent windows were dropped. That gives 1,675 clean and 1,675 tape clips per tape setup.

**Data quality: PASS.** No missing or unpaired files and no bad values. Warnings:
- 14 CHOWTape input files have 0.11–0.13% clipped samples (kept, since clipping in the input reaches both versions).
- 7 clean inputs are reused in more than one pair; they are grouped so they never cross a split.
- The Train and Val folders hold the same source music re-recorded (56 near-duplicate pairs, correlation ≥ 0.5). Both folders are therefore used for training, and validation and test come from the Test folder's different music.

**Splits (no random splitting anywhere).**

| Split | What it is | Tape clips | Raw clips | Groups |
|---|---|---|---|---|
| Train | All Akai Train + Val recordings, both speeds, plus 160 clean excerpts from 40 MUSDB18 train songs | 1,914 | 2,074 | 70 |
| Validation | First half of the Test folder's collage (0–148 s) and continuous piece (299–595 s), both speeds, plus 40 clean excerpts from 10 MUSDB18 train songs | 176 | 216 | 18 |
| Test (graded once) | Second half of the collage (148–298 s) and of the continuous piece (600–900 s), both speeds | 176 | 176 | |
| CHOWTape check | CHOWTape outputs over the same test time ranges, plain and wow/flutter versions | 176 + 176 | | |

**MUSDB18-HQ.** 100 train songs and 50 test songs, four 5-second excerpts per song (395 train excerpts, since 4 songs had fewer loud windows; 200 test excerpts). Train songs are split by song: 40 for detector training, 10 for validation, 50 for the effects search. Test songs are used only at the end, in the fool test and the listening test.

## RQ1: detection

*How accurately can a pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best?*

Each detector is a frozen pretrained model (or the mel-spectrum baseline) with a logistic regression on top. AFx-Rep was planned but did not install, so three embeddings are compared.

### Validation (selects the detector and its threshold)

176 tape and 216 raw clips.

| Model | Tape caught (TP) | Tape missed (FN) | Raw called tape (FP) | Raw correct (TN) | Balanced acc. | ROC AUC [95% CI] | Threshold |
|---|---|---|---|---|---|---|---|
| dummy_stratified | 87 | 89 | 107 | 109 | 0.499 | 0.499 | 0.500 |
| dummy_prior | 0 | 176 | 0 | 216 | 0.500 | 0.500 | 0.500 |
| Mel baseline | 176 | 0 | 1 | 215 | 0.998 | 1.000 [0.998, 1.000] | 0.451 |
| PANNs CNN14 | 51 | 125 | 24 | 192 | 0.589 | 0.578 [0.506, 0.675] | 0.537 |
| CLAP music | 175 | 1 | 5 | 211 | 0.986 | 0.998 [0.994, 1.000] | 0.397 |
| Zero-shot CLAP (reference) | 175 | 1 | 13 | 203 | 0.967 | 0.988 [0.964, 1.000] | 0.500 |

- The mel baseline has the best validation ROC AUC, so it is the **primary detector**. CLAP is the best pretrained model, so it is the **second detector**.
- Calibration: the mel baseline (ECE 0.054) and PANNs (ECE 0.342) were above 0.05, so Platt scaling was fit on validation (ECE after: 0.007 and 0.048). CLAP was already calibrated (ECE 0.016).
- On the 195 clean excerpts of the search songs (never seen in training), the mel baseline calls 27 tape (13.8%), PANNs 47 (24.1%) and CLAP 5 (2.6%).

### Test (graded once)

176 tape and 176 raw clips from music no detector trained on.

| Model | Tape caught (TP) | Tape missed (FN) | Raw called tape (FP) | Raw correct (TN) | Correct overall |
|---|---|---|---|---|---|
| dummy_stratified | 83 | 93 | 78 | 98 | 181 of 352 |
| dummy_prior | 176 | 0 | 176 | 0 | 176 of 352 |
| **Mel baseline** | **176** | **0** | **0** | **176** | **352 of 352** |
| PANNs CNN14 | 47 | 129 | 38 | 138 | 185 of 352 |
| **CLAP music** | **159** | **17** | **12** | **164** | **323 of 352** |
| Zero-shot CLAP (reference) | 173 | 3 | 30 | 146 | 319 of 352 |

Every metric from [METRICS.md](METRICS.md):

| Metric | dummy_stratified | Mel baseline | PANNs CNN14 | CLAP music | Zero-shot CLAP |
|---|---|---|---|---|---|
| TPR (tape caught) | 0.472 [0.416, 0.525] | 1.000 | 0.267 [0.051, 0.544] | 0.903 [0.783, 0.983] | 0.983 [0.954, 1.000] |
| FNR (tape missed) | 0.528 | 0.000 | 0.733 | 0.097 | 0.017 |
| FPR (raw called tape) | 0.443 [0.355, 0.520] | 0.000 | 0.216 [0.022, 0.463] | 0.068 [0.000, 0.179] | 0.170 [0.033, 0.351] |
| TNR (raw correct) | 0.557 | 1.000 | 0.784 | 0.932 | 0.830 |
| Precision | 0.516 | 1.000 | 0.553 | 0.930 | 0.852 |
| NPV | 0.513 | 1.000 | 0.517 | 0.906 | 0.980 |
| F1 | 0.493 | 1.000 | 0.360 | 0.916 | 0.913 |
| Balanced accuracy | 0.514 [0.470, 0.557] | 1.000 [1.000, 1.000] | 0.526 [0.508, 0.554] | 0.918 [0.826, 0.981] | 0.906 [0.803, 0.978] |
| MCC | 0.029 [−0.060, 0.115] | 1.000 | 0.060 [0.025, 0.125] | 0.836 [0.654, 0.961] | 0.822 [0.638, 0.956] |
| Cohen's kappa | 0.028 | 1.000 | 0.051 | 0.835 | 0.812 |
| ROC AUC | 0.514 | 1.000 [1.000, 1.000] | 0.618 [0.557, 0.711] | 0.985 [0.940, 1.000] | 0.993 [0.971, 1.000] |
| PR AUC | 0.507 | 1.000 | 0.574 | 0.985 | 0.994 |
| EER | 0.487 [0.450, 0.529] | 0.000 | 0.335 [0.290, 0.465] | 0.091 [0.011, 0.167] | 0.034 [0.010, 0.085] |
| TPR at 1% / 5% / 10% FPR | 0 / 0 / 0 | 1.000 / 1.000 / 1.000 | 0.011 / 0.057 / 0.091 | 0.767 / 0.886 / 0.909 | 0.915 / 0.966 / 0.977 |
| Log loss | 13.423 | 0.001 | 0.672 | 0.260 | 0.197 |
| Brier score | 0.486 | 0.000 | 0.239 | 0.070 | 0.061 |
| ECE | 0.486 | 0.001 | 0.097 | 0.069 | 0.090 |

**By tape speed and by part of the test music** (balanced accuracy / ROC AUC / TPR / FPR):

| Model | 3.75 IPS, Scotch | 7.5 IPS, Maxell | Collage (both speeds) | Continuous piece (both speeds) |
|---|---|---|---|---|
| Mel baseline | 1.000 / 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 1.000 / 0.000 |
| PANNs CNN14 | 0.523 / 0.621 / 0.261 / 0.216 | 0.528 / 0.614 / 0.273 / 0.216 | 0.560 / 0.584 / 0.776 / 0.655 | 0.508 / 0.691 / 0.017 / 0.000 |
| CLAP music | 0.955 / 0.992 / 0.977 / 0.068 | 0.881 / 0.977 / 0.830 / 0.068 | 0.750 / 0.865 / 0.707 / 0.207 | 1.000 / 1.000 / 1.000 / 0.000 |

CLAP's errors are almost all in the collage of short 3.4-second snippets; on the continuous piece it is perfect. The slower, darker 3.75 IPS tape is easier for it than 7.5 IPS. PANNs flips behavior between the parts (calling most collage clips tape and almost no continuous clips tape), which suggests it reacts to the music rather than the tape.

**Detector comparisons** (family F1, Holm-adjusted; every p < 0.001):

| Comparison | DeLong ROC AUC difference | McNemar (difference in correct calls) |
|---|---|---|
| Mel baseline vs. PANNs | +0.382 | +167 clips |
| Mel baseline vs. CLAP | +0.015 | +29 clips |
| PANNs vs. CLAP | −0.367 | −138 clips |

**Clean songs called tape** (unprocessed MUSDB18, all clean):

| Model | Search songs: called tape of 195 | Rate [95% CI] | Test songs: called tape of 200 | Rate [95% CI] | Mean P(tape) on test songs |
|---|---|---|---|---|---|
| Mel baseline | 27 | 0.138 [0.097, 0.194] | 30 | 0.150 [0.107, 0.206] | 0.144 |
| PANNs CNN14 | 47 | 0.241 [0.186, 0.306] | 31 | 0.155 [0.111, 0.212] | 0.488 |
| CLAP music | 5 | 0.026 [0.011, 0.059] | 0 | 0.000 [0.000, 0.019] | 0.008 |

**Are CLAP's false alarms lo-fi mixes?** Of the 395 unseen clean excerpts, CLAP called 5 tape. They are much darker than the rest: median 95% rolloff 590 Hz vs. 2,174 Hz, and energy above 8 kHz −43.5 dB vs. −23.8 dB (Mann-Whitney one-sided p = 0.003 for both). Darkness does not predict P(tape) across all songs, though (Spearman ρ 0.03 and 0.06, not significant). So CLAP's rare mistakes are dark, lo-fi-sounding mixes, but being dark alone is not enough to read as tape.

**CHOWTape emulation vs. real tape** (test time ranges, 176 clips per emulation):

| Model | Plain CHOWTape caught | Wow/flutter CHOWTape caught | Real Akai tape caught | Difference vs. Akai [95% CI], plain / wow-flutter |
|---|---|---|---|---|
| Mel baseline | 0 of 176 (0.000) | 0 of 176 (0.000) | 176 of 176 (1.000) | −1.000 [−1.000, −1.000] / −1.000 [−1.000, −1.000] |
| PANNs CNN14 | 42 of 176 (0.239) | 2 of 176 (0.011) | 47 of 176 (0.267) | −0.028 [−0.376, 0.334] / −0.256 [−0.531, −0.028] |
| CLAP music | 2 of 176 (0.011) | 2 of 176 (0.011) | 159 of 176 (0.903) | −0.892 [−0.983, −0.763] / −0.892 [−0.983, −0.763] |

**Generalization.** The primary detector's test ROC AUC (1.000) is inside its validation interval [0.998, 1.000], and its test balanced accuracy is above 0.90.

## RQ2: which effects make a clean song read as tape?

*Which studio effects, at which settings, make a clean song register as tape, and can the best chain fool a second detector?* Everything in this section is scored by CLAP (`search.detector`) on the 50 search songs, except the fool test, which uses the 50 unseen test songs.

### Random chains: which effects matter

2,000 random chains, each effect switched on with probability 0.5 at random settings, each applied to 8 clean excerpts. An XGBoost model then predicts CLAP's mean P(tape) from the chain settings. In 5-fold cross-validation it explains about two thirds of the variation (R² 0.645, RMSE 0.082, MAE 0.050), against R² −0.001 (RMSE 0.137) for always predicting the mean.

| Rank | Effect | Mean \|SHAP\| (contribution to P(tape)) |
|---|---|---|
| 1 | Hiss | 0.078 |
| 2 | Compressor | 0.022 |
| 3 | Saturation | 0.015 |
| 4 | Reverb | 0.013 |
| 5 | High shelf | 0.009 |
| 6 | Wow and flutter | 0.007 |
| 7 | Lowpass | 0.007 |
| 8 | Chorus | 0.006 |
| 9 | Low bump | 0.006 |

Hiss contributes more than three times as much as any other effect.

### The best chain (Optuna)

300 trials of Optuna's TPE sampler (seed 512), each scoring CLAP's mean P(tape) on 24 fixed clean excerpts. The best, trial 187, reached 0.911 and called 23 of the 24 excerpts tape.

| Effect | On? | Settings |
|---|---|---|
| Low bump | on | +4.8 dB at 66 Hz, Q 1.83 |
| High shelf | on | −3.0 dB above 5.9 kHz, Q 0.81 |
| Lowpass | on | cutoff 5.42 kHz |
| Saturation | on | drive 23.5 dB, asymmetry 0.08, 95% wet |
| Compressor | on | threshold −24 dB, ratio 5.6:1, attack 2 ms, release 93 ms |
| Wow and flutter | on | wow 0.33 Hz at 0.26 ms depth; flutter 5.0 Hz at 0.06 ms depth |
| Chorus | off | |
| Reverb | off | |
| Hiss | on | −61 dBFS, tilted +1.7 dB per octave (brighter hiss) |

On all 195 search-song excerpts, the chain raises CLAP's mean P(tape) from 0.024 to 0.861, and the share called tape from 5 of 195 (2.6%) to 179 of 195 (91.8%).

### Ablation: what each effect is worth

Each effect is switched off in turn and the chain re-scored on the 195 search-song excerpts (full chain: mean P(tape) 0.861, 91.8% called tape).

| Effect removed | Drop in mean P(tape) [95% CI] | Drop in share called tape [95% CI] |
|---|---|---|
| Hiss | 0.837 [0.787, 0.884] | 0.892 [0.841, 0.939] |
| Saturation | 0.216 [0.165, 0.269] | 0.236 [0.168, 0.304] |
| Lowpass | 0.165 [0.119, 0.217] | 0.174 [0.112, 0.242] |
| Compressor | 0.078 [0.054, 0.104] | 0.072 [0.041, 0.108] |
| High shelf | 0.032 [0.019, 0.047] | 0.031 [0.010, 0.053] |
| Wow and flutter | 0.029 [0.016, 0.042] | 0.021 [0.005, 0.041] |
| Low bump | 0.027 [0.013, 0.042] | 0.005 [−0.010, 0.021] |

Without hiss, the chain almost stops working (from 91.8% to about 3% called tape). Saturation and the lowpass each still matter; removing the low bump makes no significant difference.

### Fool test: unseen songs, scored once

200 clean excerpts from the 50 MUSDB18 test songs, each processed once per condition and scored by both detectors. Every excerpt is clean, so every "tape" call is a successful fool.

| Detector | Condition | Called tape (of 200) | Fool rate [95% CI] | Mean P(tape) | Change vs. unprocessed [95% CI] | McNemar p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|---|
| CLAP music (searched against) | Unprocessed | 0 | 0.000 [0.000, 0.019] | 0.008 | | | |
| | Optuna chain | 181 | 0.905 [0.856, 0.938] | 0.876 | +0.905 [+0.855, +0.950] | 6.4 × 10⁻⁴⁰ | 8.6 × 10⁻³⁴ |
| | CHOW Tape (default settings) | 0 | 0.000 [0.000, 0.019] | 0.003 | +0.000 | 1 | 2.4 × 10⁻¹² |
| Mel baseline (never searched against) | Unprocessed | 30 | 0.150 [0.107, 0.206] | 0.144 | | | |
| | Optuna chain | 200 | 1.000 [0.981, 1.000] | 0.998 | +0.850 [+0.775, +0.915] | 1.4 × 10⁻³⁷ | 9.9 × 10⁻³⁴ |
| | CHOW Tape (default settings) | 20 | 0.100 [0.066, 0.149] | 0.114 | −0.050 [−0.080, −0.020] | 0.004 | 3.7 × 10⁻³⁰ |

- The chain works on songs it never saw: 90.5% on the test songs vs. 91.8% on the search songs.
- It transfers fully to the mel baseline, which it was never tuned against.
- CHOW Tape at its default settings lowers P(tape) for both detectors (the Wilcoxon tests are significant in that direction): to these detectors it sounds less like the Akai machine than the unprocessed songs do.

## RQ3: does it sound the same to the human ear?

I took the listening test twice on the same 40 shuffled, loudness-matched 8-second clips, 8 of each condition, without knowing which was which. The first pass offered two answers (tape or digital); the second offered three (real tape, tape-like effects or digital). Each answer sheet is analyzed on its own. The detector columns are CLAP's calls on the same clips. In the tape-rate columns, "tape" counts both real tape and tape-like effects answers.

**Where the 40 clips came from.** All clips are music. The 16 Akai clips are short instrumental passages from the Aalto dataset's held-out test recordings (a collage of short snippets and one continuous piece), the same time ranges the detectors were graded on, not commercial songs with vocals. The 24 MUSDB18 clips are full-band commercial-style songs, so the two sources can sound different regardless of tape.

| Condition | Clips | Source |
|---|---|---|
| Real Akai tape | 8 | Aalto Akai tape output, test time ranges: 4 at 3.75 IPS (Scotch tape), 4 at 7.5 IPS (Maxell tape) |
| Akai clean input | 8 | The digital audio fed into the Akai machine, same split (4 Scotch, 4 Maxell recordings); picked separately from the tape clips, so not necessarily the same moments |
| Clean MUSDB18 song | 8 | MUSDB18-HQ test songs, unprocessed |
| Optuna chain | 8 | MUSDB18-HQ test songs through the best effects chain |
| CHOW Tape | 8 | MUSDB18-HQ test songs through the CHOW Tape plugin (2.11.4, default settings), not the dataset's pre-made CHOWTape files |

### Second pass: three answers

| Condition | Right answer | I said real tape | I said tape-like effects | I said digital | I got right | Tape rate (real tape + effects) [95% CI] | CLAP called tape | Gap (CLAP − me) | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| Real Akai tape | real tape | 2 | 2 | 4 | 2 of 8 | 0.50 [0.22, 0.78] | 8 of 8 | +0.50 | 1 |
| Akai clean input | digital | 2 | 0 | 6 | 6 of 8 | 0.25 [0.07, 0.59] | 0 of 8 | −0.25 | 1 |
| Clean MUSDB18 song | digital | 1 | 0 | 7 | 7 of 8 | 0.12 [0.02, 0.47] | 0 of 8 | −0.12 | 1 |
| Optuna chain | tape-like effects | 2 | 3 | 3 | 3 of 8 | 0.62 [0.31, 0.86] | 8 of 8 | +0.38 | 1 |
| CHOW Tape | tape-like effects | 2 | 1 | 5 | 1 of 8 | 0.38 [0.14, 0.69] | 0 of 8 | −0.38 | 1 |
| **All 40 clips** | | **9** | **6** | **25** | **19 of 40** | | | | |

**By what the clip really was** (rows = truth, columns = my answer):

| Truth | Real tape | Tape-like effects | Digital | Clips |
|---|---|---|---|---|
| Real tape | 2 | 2 | 4 | 8 |
| Tape-like effects (chain + CHOW Tape) | 4 | 4 | 8 | 16 |
| Digital (Akai input + clean song) | 3 | 0 | 13 | 16 |

- **Right label overall:** 19 of 40 (0.475 [0.33, 0.63]) against 1/3 by chance. The one-sided binomial p is 0.044 on its own but 0.485 after the Holm correction across the RQ3 tests, so **H3c is not supported**.
- **Clean audio is what I recognized:** 13 of 16 digital clips were called digital. Real tape and the effects were mostly heard as digital, and when I did hear tape I could not tell real tape from tape-like effects.
- **Real tape vs. its clean input, by ear** (tape or effects answers count as tape): 4 tape caught, 4 missed, 2 raw called tape, 6 raw correct: TPR 0.50, FPR 0.25, balanced accuracy 0.625.
- **Agreement with CLAP:** 27 of 40 clips (0.675), Cohen's kappa 0.32.
- **H3a not supported:** I called 5 of 8 chain clips tape or tape-like, CLAP 8 of 8; the predicted direction, but McNemar Holm p = 1. **H3b supported:** my gap is −0.38 for CHOW Tape vs. +0.38 for the chain.
- None of the per-condition tape rates differs significantly from a coin flip (Holm p ≥ 0.70).

### First pass: two answers

| Condition | What the clip really is | I called tape | Tape rate [95% CI] | p vs. coin flip (Holm) | CLAP called tape | Gap (CLAP − me) | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|
| Real Akai tape | tape | 1 of 8 | 0.12 [0.02, 0.47] | 0.56 | 8 of 8 | +0.88 | 0.16 |
| Akai clean input | raw | 3 of 8 | 0.38 [0.14, 0.69] | 1 | 0 of 8 | −0.38 | 1 |
| Clean MUSDB18 song | raw | 5 of 8 | 0.62 [0.31, 0.86] | 1 | 0 of 8 | −0.62 | 0.56 |
| Optuna chain | tape-like effects | 3 of 8 | 0.38 [0.14, 0.69] | 1 | 8 of 8 | +0.62 | 0.56 |
| CHOW Tape | tape-like effects | 4 of 8 | 0.50 [0.22, 0.78] | 1 | 0 of 8 | −0.50 | 0.75 |

- **Real tape vs. its clean input, by ear:** 1 tape caught, 7 missed, 3 raw called tape, 5 raw correct: TPR 0.125, FPR 0.375, balanced accuracy 0.375 (below chance).
- **Agreement with CLAP:** 16 of 40 clips (0.40), Cohen's kappa −0.25. CLAP and I were listening for different things.
- With 8 clips per condition, none of my rates differs significantly from a coin flip or from CLAP's.

## All hypotheses

| | Hypothesis | Result | Evidence |
|---|---|---|---|
| H1a | The primary detector reaches balanced accuracy ≥ 0.90 on the test split | **Supported** | Mel baseline 1.000 [1.000, 1.000] |
| H1b | A pretrained embedding beats the mel baseline (ROC AUC, DeLong) | **Not supported** | The mel baseline is the best detector; it beats CLAP by 0.015 and PANNs by 0.382 |
| H1c | The primary detector calls < 10% of clean test songs tape | **Not supported** | Mel baseline 15.0% [10.7, 20.6] (CLAP 0.0%) |
| H1d | CHOWTape is caught less often than real tape | **Supported** for both emulations | Mel baseline 0% vs. 100%, Holm p < 0.001 |
| H2a | Rolloff and saturation matter most; reverb matters little | **Not supported** | Hiss ranks first by far; lowpass ranks 7th, saturation 3rd, reverb 4th |
| H2b | The chain raises the fool rate from < 10% to > 70% on unseen songs | **Supported** | CLAP 0.0% → 90.5%, Holm p < 10⁻³³ |
| H2c | The chain also fools the second detector, but less | **Supported** | Mel baseline 15% → 100%: a rise of 0.850 vs. CLAP's 0.905 |
| H3a | By ear, I call the chain's clips tape less often than the detector | **Not supported** (both passes) | Three answers: 5 of 8 vs. 8 of 8, Holm p = 1. Two answers: 3 of 8 vs. 8 of 8, Holm p = 0.56. The predicted direction both times, but not significant |
| H3b | My ear-detector gap is smaller for CHOW Tape than for the chain | **Supported** (both passes; the rule has no significance test) | Three answers: −0.38 vs. +0.38. Two answers: −0.50 vs. +0.62 |
| H3c | By ear, I tell real tape, tape-like effects and digital apart above chance | **Not supported** | 19 of 40 right (0.475) vs. 1/3; p = 0.044 alone, Holm p = 0.485 |

## Limitations

- **One machine, short passages.** "Tape" means "went through this one Akai 4000D." The tape clips are 5-second passages of the dataset's test music, not commercial songs recorded on tape.
- **The test music is two recordings.** Validation and test are different halves of the same collage and continuous piece. The collage halves share no music, but the continuous halves are two passages of one piece, so thresholds are tuned to that music.
- **The mel baseline's perfect score** says this machine leaves a strong, consistent spectral fingerprint (rolled-off highs and added hiss); it does not say the task is solved for tape in general. The same baseline calls 15% of clean modern songs tape.
- **The chain fools the detectors with hiss.** Optimizing against a model can find cues people do not hear the same way (Carlini & Wagner, 2018); the listening test is the check, and it is small (8 clips per condition).
- **Loudness is normalized**, so level differences cannot be used by the detectors or by ear.

## Summary tables

In every table, "tape" is the positive class: **TP** = real tape called tape, **FN** = real tape called digital, **FP** = digital audio called tape, **TN** = digital audio called digital.

### 1. Telling real tape from digital (test split)

176 real Akai tape clips and their 176 clean (digital) inputs, from music none of the models trained on.

| Model | Real tape called tape (TP) | Real tape called digital (FN) | Clean input called tape (FP) | Clean input called digital (TN) | Correct |
|---|---|---|---|---|---|
| Mel baseline | 176 | 0 | 0 | 176 | 352 of 352 (100%) |
| CLAP music | 159 | 17 | 12 | 164 | 323 of 352 (92%) |
| PANNs CNN14 | 47 | 129 | 38 | 138 | 185 of 352 (53%) |

**Why the mel baseline is perfect here.** It learned the spectral fingerprint of this one Akai machine (rolled-off highs and added hiss), not what tape sounds like in general. The other tables show its limits: it called 15% of clean songs tape, caught none of the 176 CHOWTape clips, and the Optuna chain fooled it on every song.

### 2. How the Optuna effects chain fooled the models

200 clean MUSDB18 test excerpts from 50 songs no search ever used. Every clip is really digital, so only FP and TN are possible: an FP is a clip the model was fooled into calling tape. The chain was tuned against CLAP; the mel baseline never saw it during the search.

| Model | Clean songs called tape (FP) | Clean songs + chain called tape (FP) | Fooled rate with the chain |
|---|---|---|---|
| CLAP music | 0 of 200 | 181 of 200 | 90.5% |
| Mel baseline | 30 of 200 | 200 of 200 | 100% |

PANNs was not used in the fool test.

### 3. How the CHOW Tape plugin did

**The CHOW Tape plugin on the same 200 clean songs** (version 2.11.4, default settings). Again every clip is digital, so a "tape" call means the model was fooled.

| Model | Clean songs called tape (FP) | Clean songs + CHOW Tape called tape (FP) | Fooled rate with CHOW Tape |
|---|---|---|---|
| CLAP music | 0 of 200 | 0 of 200 | 0% |
| Mel baseline | 30 of 200 | 20 of 200 | 10% |

CHOW Tape fools neither model: to the mel baseline the processed songs look *less* like tape than the clean ones.

**The dataset's CHOWTape clips.** This is a second, separate CHOW Tape test. The Aalto dataset ships its own CHOW Tape versions of the Akai test music: its authors fed the same clean input into the CHOW Tape plugin instead of the real Akai machine, once plain and once with wow and flutter on. So for the same 176 passages of music there are three versions: real Akai tape, plain CHOW Tape and wow/flutter CHOW Tape. The table counts how many of each version every model called tape. For real tape (right column) that is a correct catch; for the two CHOW Tape versions it means the model was fooled. The mel baseline and CLAP catch nearly all the real tape but almost never take CHOW Tape for it (H1d). PANNs barely tells real tape from clean audio at all, so its CHOW Tape numbers say little.

| Model | Plain CHOWTape called tape | Wow/flutter CHOWTape called tape | Real Akai tape called tape (same music) |
|---|---|---|---|
| Mel baseline | 0 of 176 (0%) | 0 of 176 (0%) | 176 of 176 (100%) |
| CLAP music | 2 of 176 (1%) | 2 of 176 (1%) | 159 of 176 (90%) |
| PANNs CNN14 | 42 of 176 (24%) | 2 of 176 (1%) | 47 of 176 (27%) |

### 4. How well I did by ear (out of 8 per condition)

Second pass, three answers (the right answer for the chain and CHOW Tape is "tape-like effects"). CLAP only says tape or digital, so its column counts a "tape" call as right for real tape, the chain and CHOW Tape.

| Condition | Right answer | I said real tape | I said tape-like effects | I said digital | I got right | CLAP got right (tape vs. digital) |
|---|---|---|---|---|---|---|
| Real Akai tape | real tape | 2 | 2 | 4 | 2 of 8 | 8 of 8 |
| Akai clean input | digital | 2 | 0 | 6 | 6 of 8 | 8 of 8 |
| Clean MUSDB18 song | digital | 1 | 0 | 7 | 7 of 8 | 8 of 8 |
| Optuna chain | tape-like effects | 2 | 3 | 3 | 3 of 8 | 8 of 8 |
| CHOW Tape | tape-like effects | 2 | 1 | 5 | 1 of 8 | 0 of 8 |
| **All 40 clips** | | **9** | **6** | **25** | **19 of 40 (48%)** | **32 of 40 (80%)** |

First pass, two answers (the right answer is "tape" only for real Akai tape; every other clip, including the two with tape-like effects, is digital):

| Condition | Right answer | I said tape | I said digital | I got right | CLAP got right |
|---|---|---|---|---|---|
| Real Akai tape | tape | 1 | 7 | 1 of 8 | 8 of 8 |
| Akai clean input | digital | 3 | 5 | 5 of 8 | 8 of 8 |
| Clean MUSDB18 song | digital | 5 | 3 | 3 of 8 | 8 of 8 |
| Optuna chain | digital | 3 | 5 | 5 of 8 | 0 of 8 |
| CHOW Tape | digital | 4 | 4 | 4 of 8 | 8 of 8 |
| **All 40 clips** | | **16** | **24** | **18 of 40 (45%)** | **32 of 40 (80%)** |

In the same terms as the model table, with real tape as the positive class: I scored TP 1, FN 7, FP 15, TN 17; CLAP scored TP 8, FN 0, FP 8, TN 24 (all 8 of its false alarms were the Optuna chain).

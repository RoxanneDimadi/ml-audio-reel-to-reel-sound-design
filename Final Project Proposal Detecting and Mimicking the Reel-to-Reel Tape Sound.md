# Final Project Proposal: Detecting and Mimicking the Reel-to-Reel Tape Sound

Dec 2, 2026 · @Roxy · DATA 512

## Motivation and problem statement

This project asks whether a machine-learning model can recognize the sound of reel-to-reel tape, and whether I can fool it with ordinary studio effects. I will train a simple classifier on top of a pretrained audio model to detect real tape recordings, measure how often it is right, then use automated search to find the chain of mixing effects that makes clean digital songs register as tape. Finally, I will ask whether they sound the same to the human ear.

**Why I want to do this.** As a guitarist and songwriter, I hear "tape warmth" described constantly, but rarely defined. Plugins try to emulate it because real tape is out of reach for most people. Machines are expensive and rare: only two companies still made recording tape as of 2020.

**Why it is interesting.**

- **Scientific:** Tape character comes from several physical effects at once: saturation, frequency-response changes, speed fluctuation (wow and flutter) and noise. It is an open question which of these listeners and models actually rely on, and how much each contributes.
- **Practical:** If a few interpretable parameters explain most of the "tape sound," home musicians could get it with free tools instead of expensive hardware or black-box plugins.
- **Human-centered:** Whether a song "sounds like tape" is a human judgment, not a physical constant. Following Muller et al. (CHI 2019), my labels are curated and partly created ground truth, so I will document every choice that shapes them. I also want to test whether fooling a model is the same as fooling a person.

**What I hope to learn.**

1. How reliably a pretrained audio model can tell real tape recordings from clean digital audio.
2. Which common studio effects, at which settings, push a clean song toward "tape" in the model's eyes.
3. Whether it sounds the same to the human ear, or whether fooling the model only exposes what the model happens to rely on.

## Research questions and hypotheses

The project asks three linked questions: can a pretrained model detect tape, which effects fool it, and does it sound the same to the human ear. The numeric thresholds below are starting targets, to be revisited after a pilot run.

| # | Research question | Hypothesis | How I will test it |
| --- | --- | --- | --- |
| RQ1: Detection | How accurately can a pretrained audio model with a logistic regression classifier detect real tape recordings, and which pretrained model works best? | The best pretrained model reaches at least 90% balanced accuracy on held-out real tape clips and beats a simple average-spectrum baseline. Its false positive rate (FPR) on clean songs is under 10%, and its recall on CHOWTape clips is lower than its recall on real tape. | Recall (true positive rate, "hit rate"), FPR ("false-alarm rate"), specificity, precision, balanced accuracy and ROC AUC on held-out data, with bootstrap 95% confidence intervals; McNemar's test between models |
| RQ2: Effects | Which common studio effects, at which settings, make a clean song register as tape, and does the best chain work on unseen songs and a second detector? | High-frequency rolloff and saturation account for most of the increase in predicted tape probability; reverb adds little. On 50 held-out songs, which are all truly "not tape," the optimized chain raises the detector's FPR (the "fool rate") from under 10% to over 70%, and partly transfers to a second detector. | Optuna search on training songs; SHAP on a few thousand random chains; FPR on held-out songs before vs. after processing (McNemar's test); same test on a second detector |
| RQ3: Perception | Does it sound the same to the human ear? | The optimized chain is heard as tape less often than the detector calls it tape; the gap is smaller for the CHOWTape plugin, which was designed by ear. | Clips in five conditions labeled "tape" or "digital" by ear; share heard as tape per condition with Wilson confidence intervals; agreement with the detector on the same clips (Cohen's kappa, McNemar's test) |

## Background and related work

Each piece of this project has precedent, but I found no study that detects tape on music, searches for effects that fool that detector, and checks the result against human listeners. Prior work either reproduces a tape machine (emulation) or reproduces a reference recording's style (style transfer); neither asks what makes audio read as tape.

### Reproducing tape: emulation

- **Physical model.** [Chowdhury (DAFx 2019)](https://dafx.de/paper-archive/details/Z5Ow_E5YHVxvndTAyeEuzA) built a real-time physical model of a Sony TC-260 tape machine, released as the free [CHOW Tape](https://github.com/jatinchowdhury18/AnalogTapeModel) plugin (GPLv3).
- **Neural model.** [Mikkonen et al. (DAFx 2023)](https://arxiv.org/abs/2305.16862) split a reel-to-reel machine into a hysteretic nonlinearity with filtering, a fluctuating delay from the tape transport, and additive noise. They released the paired Akai and CHOWTape dataset I use.

### Detecting tape and audio effects

- **Tape properties in archives.** Preservation researchers have used machine learning to [recognize the equalization used to record a tape](https://ceur-ws.org/Vol-2034/paper_3.pdf) from small samples of digitized audio. This is the closest prior detection work, but aimed at archives, not music production.
- **Effect recognition.** [Comunità, Stowell and Reiss (JAES 2021)](https://arxiv.org/abs/2012.03216) classified 13 guitar overdrive, distortion and fuzz effects with CNNs at above 80% accuracy. A follow-up [identified guitar effects inside full instrument mixes](https://doaj.org/article/aa41cd04717743b5b0c1fc3b97a16ad9) at up to 97.4% accuracy, so effects remain detectable in a full mix.

### Pretrained audio models

- **PANNs.** [Kong et al. (2020)](https://arxiv.org/abs/1912.10211) released CNNs pretrained on about 5,800 hours of AudioSet that transfer well to other audio tasks.
- **CLAP.** [Elizalde et al. (2022)](https://arxiv.org/abs/2206.04769) and [LAION](https://github.com/LAION-AI/CLAP) trained audio-text models that also support zero-shot classification from text prompts; LAION provides a music-specific checkpoint.
- **AFx-Rep.** Introduced in [ST-ITO (Steinmetz et al., ISMIR 2024)](https://arxiv.org/abs/2410.21233), it is a PANNs-based encoder pretrained to recognize which of 63 audio-effect plugins was applied. It beat CLAP on zero-shot production-style classification (0.86 vs. 0.56 accuracy), making it the most effect-aware option.

### Matching a style by searching effect settings

- [DeepAFx-ST (Steinmetz, Bryan and Reiss, JAES 2022)](https://arxiv.org/abs/2207.08759) transfers a reference recording's production style by predicting interpretable effect settings.
- ST-ITO searches effect settings at inference time with a gradient-free optimizer (CMA-ES), scoring each try with AFx-Rep. My method follows the same pattern, using [Optuna (Akiba et al., KDD 2019)](https://arxiv.org/abs/1907.10902) and my tape detector as the score.

### Why a listening test is needed

- **Models can be fooled by changes people cannot hear.** [Carlini and Wagner (2018)](https://arxiv.org/abs/1801.01944) made audio over 99.9% similar to the original that a speech recognizer transcribed as any phrase they chose.
- **Listeners vary.** In an [AES double-blind comparison](https://www.aes.org/e-lib/browse.cfm?elib=11731) of analog and digital tape recorders, twelve experienced listeners' preferences depended on both the music and the machine.
- **Labels are human choices.** [Muller et al. (CHI 2019)](https://doi.org/10.1145/3290605.3300356) show that data science workers curate, design and even create ground truth, and argue these interventions should be documented.

### How this shapes the study

- **Pretrained models instead of hand-built features,** because effect-recognition work shows learned representations capture effects well, and AFx-Rep was built for exactly this.
- **Paired training data,** so the detector learns tape rather than recording era or mixing style.
- **Effects search modeled on ST-ITO,** but scored by a tape detector instead of similarity to a reference song.
- **Documented ground truth,** following Muller et al.: every labeling and processing choice is logged in the project config.

## Data selected for analysis

I will use two public datasets: real before-and-after tape recordings to train and test the detector, and studio multitrack songs to apply effects to. Three pretrained models, used as-is, turn audio into embeddings.

|  | Magnetic Tape Recorder Dataset v1.1.0 (primary) | MUSDB18-HQ (secondary) |
| --- | --- | --- |
| Link | [Zenodo record 8085482](https://zenodo.org/records/8085482) | [Zenodo record 3338373](https://zenodo.org/records/3338373) |
| What it is | Paired audio: each clean input and the same audio after an Akai 4000D reel-to-reel recorder, plus the same inputs through the CHOWTape emulator | 150 full songs (100 train, 50 test), each a stereo mix plus drums, bass, vocals and other stems |
| Content | Short musical passages from the SignalTrain dataset plus test signals; tape-hiss-only recordings; wow/flutter delay trajectories | Modern studio recordings across genres, uncompressed WAV at 44.1 kHz |
| Conditions | 7.5 IPS with Maxell tape; 3.75 IPS with 1970s Scotch tape | Clean digital multitracks |
| Size | 21.0 GB (Akai 11.5 GB, CHOWTape 9.5 GB) | 22.7 GB |
| License | CC BY 4.0 | Non-commercial, educational use only; MedleyDB tracks CC BY-NC-SA 4.0 |

### How each dataset is used

| Data | Role |
| --- | --- |
| Akai pairs, train and validation folders | Train the detector: clean input = not tape, Akai output = tape |
| Akai pairs, test folder | Grade the detector on clips it never saw |
| CHOWTape outputs | Check whether a popular tape emulation passes as real tape |
| MUSDB18 train songs (100) | Optuna searches effect settings on these |
| MUSDB18 test songs (50) | The fool test: the best chain is applied once and scored; also the listening-test songs |

**Pretrained models:** [PANNs CNN14](https://github.com/qiuqiangkong/panns_inference), [LAION CLAP](https://github.com/LAION-AI/CLAP) (music checkpoint, CC0 weights) and, if its weights load, AFx-Rep from [ST-ITO](https://github.com/csteinmetz1/st-ito) (Apache-2.0).

### Why these datasets fit the goal

- **Paired data isolates tape.** The only difference between an input and its target is the tape machine, so the detector cannot cheat by learning era, genre or mixing style.
- **Real hardware and an emulation, on identical inputs.** This makes the CHOWTape comparison fair.
- **Separate songs for searching and testing.** Optuna never sees the 50 test songs, so the fool rate measures generalization, not memorization.
- **Multitracks match how engineers used tape.** MUSDB18 stems allow effects per instrument and on the full mix.

### Limitation

The "real tape" clips are short musical passages recorded through one consumer tape machine, not complete commercial songs recorded on tape. I found no public, openly licensed set of real tape-era songs, so results describe this machine's sound, and the write-up will say so.

### Ethical considerations

- **Copyright and licensing.** MUSDB18 songs belong to real artists and are licensed for non-commercial education only. I will not publish processed full songs or upload them to third-party services; demos will be short, credited clips. The Aalto data requires attribution, which I will give.
- **Constructed ground truth.** "Tape" here means "went through this Akai machine." Following Muller et al., every labeling and processing choice will be documented.
- **Authenticity and deception.** A chain that makes digital audio pass as tape could be used to misrepresent a recording's origin, such as faking archival recordings.

## Methodology

The pipeline has six stages: prepare data, build the detector, measure its baseline, search for effects with Optuna, run the fool test on unseen songs, and run a listening test.

| Stage | Main method | Why this method | Answers |
| --- | --- | --- | --- |
| Detector | Frozen pretrained embeddings + logistic regression | Small training set (4 long recording pairs, about 2 hours of clean audio plus its tape version); only a simple classifier is trained, so overfitting stays low | RQ1 |
| Baseline | Balanced accuracy, ROC AUC, bootstrap CIs, McNemar's test | McNemar's test fits two models scored on the same clips | RQ1 |
| Effects search | Optuna (TPE sampler) over a pedalboard effects chain | The detector is treated as a black box; only its score is needed | RQ2 |
| Effect importance | Random chains + gradient-boosted surrogate + SHAP | Turns "which embedding numbers mattered" into "which effects mattered" | RQ2 |
| Fool test | Held-out songs; paired before/after comparison; second detector | Separates real tape traits from one model's blind spots | RQ2 |
| Listening test | Clips labeled "tape" or "digital" by ear and compared with the detector | To see whether the effects the model finds match the human ear | RQ3 |

### 1. Setup

- **Workflow:** the project follows CRISP-DM phases: problem framing, data understanding, preparation, modeling, evaluation, experimentation, human evaluation, reporting.
- **Configuration:** one YAML config plus a `.env` file for machine-specific settings (paths, device, model caches). Runs are reproducible and every choice is documented. mise pins Python and uv and runs every pipeline stage as a task (`mise run <stage>`).
- **Environment:** a uv-managed Python project (`pyproject.toml` + `uv.lock`), with a `setup/` folder of scripts and a step-by-step guide.
- **Tracking and quality:** MLflow logs every run's parameters, metrics and config hash; pandera validates every data manifest; pytest and ruff run on each commit; a data card and model card document the data and detector.
- **Libraries:** PyTorch, librosa, pyloudnorm, pedalboard, scikit-learn, xgboost, shap, statsmodels, optuna, panns-inference and laion-clap. A GPU speeds up embedding but is not required.

### 2. Data preparation

1. I will download dataset v1.1.0 and MUSDB18-HQ; verify the published MD5 checksums.
2. Run a blocking data-quality check before any modeling: duplicates by audio content, missing or unpaired files, NaN values, formats and class balance.
3. Align each Akai and CHOWTape pair by cross-correlation, removing any fixed latency.
4. Cut audio into fixed-length clips (5 seconds by default) and drop near-silent clips.
5. Normalize every clip to the same loudness (-23 LUFS), so level and mastering loudness cannot act as cues. This is also applied after every effects chain.
6. Keep the dataset's own train, validation and test folders; both versions of a source clip stay in the same split.
7. From MUSDB18, take several 5-second excerpts per song from the mix, and the matching stems for per-instrument processing.

### 3. Detector (RQ1)

1. Extract embeddings for every clip with each frozen model: PANNs CNN14, LAION CLAP (music checkpoint) and AFx-Rep if available.
2. Baselines: the clip's average log-mel spectrum (128 bands), plus two chance-level dummy classifiers (random at the class ratio, and always the majority class) reported beside every score.
3. Train an L2-regularized logistic regression per representation, tuning regularization by cross-validation on the training folder.
4. Pick the primary detector by validation ROC AUC; keep the best remaining pretrained model (never the log-mel baseline) as the second detector for the transfer test.

Only the Aalto pairs are used for training. MUSDB18 songs are never added as clean examples, because the tape class has no MUSDB18 songs, and the detector would learn "MUSDB18 material = clean."

### 4. Baseline evaluation (RQ1)

"Tape" is the positive class. Each clip falls into one cell of the confusion matrix: true positive (TP, tape called tape), false negative (FN, tape called clean), false positive (FP, clean called tape) or true negative (TN, clean called clean).

| Metric | Formula or definition | Plain name in this project | Measured on |
| --- | --- | --- | --- |
| Recall (sensitivity, true positive rate, TPR) | TP / (TP + FN) | Hit rate: share of real tape clips caught | Akai test outputs |
| False positive rate (FPR, fall-out) | FP / (FP + TN) | False-alarm rate: share of clean clips wrongly called tape | Clean Akai test inputs; MUSDB18 excerpts |
| Specificity (true negative rate, TNR) | TN / (TN + FP) = 1 − FPR | Share of clean clips correctly called clean | Same as FPR |
| Precision (positive predictive value) | TP / (TP + FP) | When it says tape, how often it is right | Aalto test split |
| F1 score | 2 · precision · recall / (precision + recall) | Balance of precision and recall | Aalto test split |
| Balanced accuracy | (TPR + TNR) / 2 | Accuracy not skewed by class sizes | Aalto test split |
| Matthews correlation coefficient (MCC) | Correlation between predicted and true labels, from −1 to 1 | Single-number summary robust to imbalance | Aalto test split |
| ROC AUC | Area under the TPR-vs-FPR curve | Ranking quality at every threshold | Aalto test split |
| PR AUC (average precision) | Area under the precision-recall curve | Ranking quality focused on the tape class | Aalto test split |
| Equal error rate (EER) | The error rate where FPR = false negative rate | Standard headline metric in audio spoofing and deepfake detection | Aalto test split |
| TPR at fixed FPR | Recall when FPR is held at 1%, 5% or 10% | How many tape clips are caught at a set false-alarm budget | Aalto test split |
| Log loss and Brier score | Penalties for confident wrong probabilities | Quality of the predicted probabilities | Aalto test split |
| Expected calibration error (ECE) | Average gap between predicted probability and observed frequency | Whether "80% tape" really means 80% | Aalto test split |

- **Emulation check:** recall on CHOWTape test clips, treating them as positives, compared with recall on real Akai clips.
- **Uncertainty:** bootstrap 95% confidence intervals, resampling contiguous 60-second blocks of each recording (not single clips), because the data is a few long recordings; results also split by tape speed (7.5 vs. 3.75 IPS).
- **Significance:** DeLong's test for comparing ROC AUCs, McNemar's test for comparing classifications, Holm-Bonferroni correction within each family of tests, alpha = 0.05.
- **Threshold:** chosen on the validation split (Youden's J, which maximizes TPR − FPR) and then fixed for every later stage.
- **Effects-surrogate model:** cross-validated R², RMSE and MAE, compared with a mean-prediction baseline.

### 5. Effects search (RQ2)

**The chain,** built in pedalboard and applied to MUSDB18 excerpts. Each effect can be switched on or off, and every setting stays in a range a mixing engineer would use:

| Effect | Settings searched |
| --- | --- |
| Low-pass filter | Cutoff frequency |
| High-shelf EQ | Frequency, gain (cut only) |
| Low-frequency bump (peak EQ) | Frequency, gain, Q |
| Compressor | Threshold, ratio, attack, release |
| Saturation (soft clipping) | Drive, asymmetry, wet/dry mix |
| Reverb | Room size, damping, wet level |
| Chorus | Rate, depth, mix |
| Wow/flutter (modulated delay) | Rate, depth |
| Hiss (shaped noise) | Level, tilt |

1. **Random chains.** Apply about 2,000 random chains to MUSDB18 training excerpts and record the detector's tape probability for each.
2. **Which effects matter.** Fit a gradient-boosted model that predicts tape probability from the chain settings, then explain it with SHAP. This gives effect-level answers, such as "rolloff below 8 kHz adds the most."
3. **Optuna search.** Run Optuna (TPE sampler, about 300 trials) to maximize the average tape probability on MUSDB18 training excerpts.
4. **Per-effect ablation.** Turn off each effect in the best chain one at a time and measure the drop in tape probability.

### 6. Fool test (RQ2)

- Apply the best chain once to the 50 held-out MUSDB18 test songs and score them.
- Every processed song is truly "not tape," so any "tape" prediction is a false positive. The **fool rate is the detector's FPR on processed songs.** The key result is the change in FPR: after processing vs. before, compared with McNemar's test, plus the paired shift in predicted tape probability (Wilcoxon signed-rank test).
- Repeat with plugin presets on the same songs: the CHOWTape plugin at its default settings, my by-ear settings, and optionally settings tuned by Optuna on the training songs only.
- **Transfer:** measure FPR on the same processed songs with the second detector. A high FPR on both suggests real tape traits; a high FPR only on the tuned detector suggests a blind spot.

### 7. Listening test (RQ3)

- **Stimuli:** loudness-matched clips in five conditions: clean MUSDB18, the Optuna chain, the CHOWTape plugin, real Akai output, and its clean Akai input, in random order.
- **Task:** label each clip "tape" or "digital" by ear, without knowing its condition.
- **Analysis:** share heard as tape per condition with Wilson confidence intervals; binomial tests against chance; agreement with the detector on the same clips (Cohen's kappa, McNemar's test).

### 8. Reporting

- Code, the YAML config and all metrics are published; processed audio is shared only as short credited clips under MUSDB18's terms.
- A table places every step on Muller et al.'s scale (discovery, capture, curation, design, creation).

## Unknowns and dependencies

The biggest risks are model availability, and how the detector behaves on full songs. Each has a fallback that keeps the core result (detector baseline plus fool test) finishable this quarter.

| Risk | Why it is outside my control | Fallback |
| --- | --- | --- |
| AFx-Rep weights may not load | The ST-ITO repo shows a loading function but does not document where the weights come from | Use PANNs and CLAP only |
| Detector may flag all MUSDB18 songs as tape (or none) | It is trained only on short Aalto passages, so full studio songs are new material | Report the false-alarm rate as a finding; compare all detectors; tune the decision threshold on Aalto validation data only |
| About 44 GB of downloads | Storage and download time depend on my machine and connection | Start with the Akai archive (11.5 GB) and 30 MUSDB18 songs |
| Compute | Embedding and 300 Optuna trials can be slow on a CPU; free GPU quotas can change | Cache embeddings; reduce trials and excerpts in the config |
| CHOWTape plugin parameter names and behavior | Plugin versions differ, and loading in pedalboard may fail on some systems | Use the CHOWTape outputs already in the dataset for the detector check |
| Incomplete dataset documentation | Exact sample rates and which SignalTrain clips went through the Akai are not fully stated | Inspect the files in week 1 and record what I find |
| Time | Effects search and the listening test are open-ended | Fix the trial budget in the config; the listening test is last |

## Sources

- Muller, M. et al. (2019). [How Data Science Workers Work with Data: Discovery, Capture, Curation, Design, Creation](https://doi.org/10.1145/3290605.3300356). CHI 2019.
- Mikkonen, O., Wright, A., Moliner, E. and Välimäki, V. (2023). [Neural Modeling of Magnetic Tape Recorders](https://arxiv.org/abs/2305.16862). DAFx 2023.
- Steinmetz, C. J. et al. (2024). [ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization](https://arxiv.org/abs/2410.21233). ISMIR 2024. Code: [st-ito](https://github.com/csteinmetz1/st-ito).
- Steinmetz, C. J., Bryan, N. J. and Reiss, J. D. (2022). [Style Transfer of Audio Effects with Differentiable Signal Processing](https://arxiv.org/abs/2207.08759). JAES.
- Kong, Q. et al. (2020). [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](https://arxiv.org/abs/1912.10211). IEEE/ACM TASLP.
- Elizalde, B. et al. (2022). [CLAP: Learning Audio Concepts from Natural Language Supervision](https://arxiv.org/abs/2206.04769). Checkpoints: [LAION CLAP](https://github.com/LAION-AI/CLAP).
- Akiba, T. et al. (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902). KDD 2019.
- Chowdhury, J. (2019). [Real-Time Physical Modelling for Analog Tape Machines](https://dafx.de/paper-archive/details/Z5Ow_E5YHVxvndTAyeEuzA). DAFx 2019. Plugin: [CHOW Tape Model](https://github.com/jatinchowdhury18/AnalogTapeModel).
- Comunità, M., Stowell, D. and Reiss, J. D. (2021). [Guitar Effects Recognition and Parameter Estimation with Convolutional Neural Networks](https://arxiv.org/abs/2012.03216). JAES.
- [Convolutional neural networks for the classification of guitar effects and extraction of the parameter settings of single and multi-guitar effects from instrument mixes](https://doaj.org/article/aa41cd04717743b5b0c1fc3b97a16ad9). EURASIP JASMP, 2022.
- [Recognition of Audio Tape Equalizations](https://ceur-ws.org/Vol-2034/paper_3.pdf). CEUR Workshop Proceedings, Vol. 2034.
- Carlini, N. and Wagner, D. (2018). [Audio Adversarial Examples: Targeted Attacks on Speech-to-Text](https://arxiv.org/abs/1801.01944). IEEE S&P Workshops.
- Lundberg, S. and Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874). NeurIPS 2017.
- [A Subjective Comparison of Five Analog and Digital Tape Recorders](https://www.aes.org/e-lib/browse.cfm?elib=11731). AES E-Library.
- [Spotify pedalboard](https://github.com/spotify/pedalboard) (software).
- [Magnetic Tape Recorder Dataset v1.1.0](https://zenodo.org/records/8085482), Aalto University, Zenodo.
- [MUSDB18-HQ](https://zenodo.org/records/3338373), Zenodo.
- [Reel-to-reel audio tape recording](https://en.wikipedia.org/wiki/Reel-to-reel_audio_tape_recording), Wikipedia (tape manufacturers as of 2020).

# ML Audio: Reel to Reel Sound Design

**Can studio effects fool a tape detector?** A DATA 512 final project that asks whether a machine-learning model can recognize the sound of reel-to-reel tape, whether ordinary studio effects can make clean digital songs register as tape, and whether those songs also sound like tape to people.

> **Status:** environment, analysis plan, `download`, `inspect` and `data-quality` stages are built; the datasets are downloading. Modeling stages are stubs that say which build step adds them. No results yet. See [Build progress](#build-progress).

**Contents:** [Introduction](#introduction) · [Background](#background) · [Related work](#related-work) · [Data](#data) · [Setup](#setup) · [Reproducibility](#reproducibility) · [Findings](#findings)

---

## Introduction

As a guitarist and songwriter, I hear "tape warmth" described constantly but rarely defined. Musicians chase it with plugins sold on vague promises, because real tape is out of reach for most people: machines are old and need upkeep, and only two companies still made recording tape as of 2020.

This project trains a simple classifier on top of frozen pretrained audio models to detect real tape recordings, measures how often it is right, then uses automated search to find the chain of mixing effects that makes clean digital songs register as tape. Finally, it tests whether those songs also sound like tape to people.

### Research questions

| ID | Question | Hypothesis (fixed in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md)) |
|---|---|---|
| RQ1 Detection | How accurately can a frozen pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best? | The best model reaches ≥ 90% balanced accuracy on held-out Akai clips, beats the average log-mel baseline, keeps the false-positive rate on clean songs under 10%, and catches CHOWTape clips less often than real tape. |
| RQ2 Effects | Which studio effects, at which settings, make a clean song register as tape, and does the best chain generalize to unseen songs and a second detector? | High-frequency rolloff and saturation explain most of the rise in P(tape); reverb adds little. On 50 held-out songs the optimized chain raises the false-positive rate (the "fool rate") from < 10% to > 70%, and partly transfers to a second detector. |
| RQ3 Perception | Does it sound the same to the human ear? | Listeners call the chain "tape" less often than the detector; the gap is smaller for CHOWTape, which was designed by ear. |

Positive class = **tape** throughout. Thresholds are starting targets, revisable after a pilot on training and validation data only.

### Why it matters

- **Scientific:** tape character comes from several physical effects at once (saturation, frequency-response changes, wow and flutter, noise). Which of these listeners and models rely on, and how much each contributes, is an open question.
- **Practical:** if a few interpretable parameters explain most of the "tape sound," home musicians could get it with free tools instead of expensive hardware or black-box plugins.
- **Human-centered:** whether a song "sounds like tape" is a human judgment, not a physical constant. The labels here are curated and partly constructed ground truth (Muller et al., CHI 2019), so every choice that shapes them is documented, and the project tests whether fooling a model is the same as fooling a person.

## Background

A reel-to-reel recorder stores audio as magnetization on moving tape. Its sound comes from:

- **Saturation:** the tape's hysteretic, nonlinear response compresses peaks and adds harmonics.
- **Frequency response:** head and playback equalization roll off highs and can add a low-frequency "head bump"; slower tape speeds (3.75 vs. 7.5 inches per second) lose more top end.
- **Wow and flutter:** speed fluctuations of the transport create slow and fast pitch wobble.
- **Noise:** tape hiss, shaped by the tape formulation and equalization.

Studio plugins imitate these with EQ, compression, soft clipping, modulated delay and added noise. This project asks which of those ordinary effects, at which settings, make a model, and then people, call a recording "tape."

## Related work

Each piece of this project has precedent, but no study found detects tape on music, searches for effects that fool that detector, and checks the result against human listeners. Prior work either reproduces a tape machine (emulation) or reproduces a reference recording's style (style transfer); neither asks what makes audio read as tape.

- **Reproducing tape.** Chowdhury (DAFx 2019) built a real-time physical model of a Sony TC-260, released as the free CHOW Tape plugin. Mikkonen et al. (DAFx 2023) modeled a reel-to-reel machine as a hysteretic nonlinearity with filtering, a fluctuating delay and additive noise, and released the paired Akai/CHOWTape dataset used here.
- **Detecting tape and effects.** Preservation researchers have recognized the equalization used to record archival tapes from short digitized samples. Comunità, Stowell and Reiss (JAES 2021) classified 13 guitar distortion effects with CNNs at above 80% accuracy; follow-up work identified effects inside full mixes at up to 97.4%.
- **Pretrained audio models.** PANNs (Kong et al., 2020) are CNNs pretrained on ~5,800 hours of AudioSet. CLAP (Elizalde et al., 2022; LAION) learns joint audio-text embeddings and supports zero-shot classification; LAION provides a music checkpoint. AFx-Rep, from ST-ITO (Steinmetz et al., ISMIR 2024), is pretrained to recognize which of 63 effect plugins was applied and beat CLAP on zero-shot production-style classification.
- **Searching effect settings.** DeepAFx-ST (Steinmetz, Bryan & Reiss, JAES 2022) predicts interpretable effect settings to match a reference. ST-ITO searches settings at inference time with a gradient-free optimizer scored by AFx-Rep. This project follows the same pattern with Optuna (Akiba et al., KDD 2019), scored by the tape detector.
- **Why a listening test.** Carlini and Wagner (2018) made audio over 99.9% similar to the original that a speech recognizer transcribed as any chosen phrase: models can be fooled by changes people cannot hear. An AES double-blind comparison of analog and digital tape recorders found listener preferences depended on both the music and the machine.

**How this shapes the study:** frozen pretrained embeddings instead of hand-built features; paired data so the detector learns tape rather than era or mixing style; an effects search modeled on ST-ITO but scored by a tape detector; held-out songs, a second detector and a listening test to separate real tape traits from one model's blind spots; and documented ground truth.

## Data

| | Magnetic Tape Recorder Dataset v1.1.0 (primary) | MUSDB18-HQ (secondary) |
|---|---|---|
| Link | [Zenodo 8085482](https://zenodo.org/records/8085482) | [Zenodo 3338373](https://zenodo.org/records/3338373) |
| What it is | Paired audio: each clean input and the same audio after an Akai 4000D reel-to-reel recorder, plus the same inputs through the CHOWTape emulator | 150 songs (100 train, 50 test), each a stereo mix plus drums, bass, vocals and other stems |
| Conditions | 7.5 IPS with Maxell tape; 3.75 IPS with 1970s Scotch tape | Clean digital multitracks, 44.1 kHz WAV |
| Size | 21.0 GB (Akai 11.5 GB, CHOWTape 9.5 GB) | 22.7 GB |
| License | CC BY 4.0 (attribution required) | Non-commercial, educational use only |

| Data | Role |
|---|---|
| Akai pairs, train and validation folders | Train the detector (clean input = not tape, Akai output = tape) and select it |
| Akai pairs, test folder | Grade the detector once on clips it never saw |
| CHOWTape outputs, test folder | Check whether a popular tape emulation passes as real tape; the plain and wow/flutter versions are reported separately |
| MUSDB18 train songs (100) | Optuna and random-chain effects search |
| MUSDB18 test songs (50) | Fool test (best chain applied once) and listening-test songs |

**Rules that protect the results:**
- MUSDB18 is **never** used to train a detector; otherwise it would learn "MUSDB18 = clean."
- Splits are the dataset's own folders. There is no random `train_test_split`; the Akai data is 8 long recordings, so each is cut into contiguous 60-second blocks, and cross-validation (`GroupKFold`) and bootstrap intervals resample whole blocks, never single clips. Train, validation and test never share a recording.
- A blocking `data-quality` stage checks duplicates by audio content, missing and unpaired files, NaN/inf values, formats and class balance before any modeling.
- Every clip is loudness-normalized to −23 LUFS so level cannot act as a cue.

**Limitation:** the "tape" clips are short passages through one consumer machine, not commercial songs recorded on tape, so results describe this machine's sound. Details in [docs/DATA_CARD.md](docs/DATA_CARD.md).

**Ethics:** MUSDB18 audio is not published or uploaded anywhere; demos are short, credited clips. A chain that makes digital audio pass as tape could misrepresent a recording's origin, so neither the detector nor the chain is presented as forensic-grade.

## Setup

The project runs through [mise](https://mise.jdx.dev): `mise.toml` pins Python 3.11 and uv, and every pipeline stage is a task. The step-by-step guide, with expected output and common errors, is **[setup/README.md](setup/README.md)**. In short:

Commands are bash (Linux, macOS, or Git Bash on Windows).

```bash
git clone https://github.com/RoxanneDimadi/ml-audio-reel-to-reel-sound-design.git
cd ml-audio-reel-to-reel-sound-design
mise trust && mise install        # Python 3.11 + uv
mise run setup                    # install packages, create .env, git hooks, environment check
mise run fetch-models             # PANNs + CLAP weights (~2.7 GB)
mise run download                 # ~44 GB of datasets, resumable, md5-checked
mise run test-run                 # fast end-to-end run with configs/test_run.yaml
```

Every stage is `mise run <stage>` (for example `mise run data-quality`), and extra arguments go to the stage: `mise run all --config configs/test_run.yaml`. `mise tasks` lists them all; `mise run test` (unit tests), `mise run lint` and `mise run mlflow` are there too.

| Phase | Stages | Artifact |
|---|---|---|
| P0 Environment | `env-check`, `fetch-models` | pass/fail table; `cache/models/weights.json` |
| P1 Problem framing | (manual) | [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md), [docs/METRICS.md](docs/METRICS.md) |
| P2 Data acquisition and understanding | `download`, `inspect`, `data-quality` | `outputs/data_report.md`, `outputs/data_quality.md` |
| P3 Data preparation | `preprocess-aalto`, `prepare-musdb` | validated manifests, leakage tests |
| P4 Modeling | `embed`, `train-detectors` | `outputs/models/selection.json`, [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| P5 Evaluation (RQ1) | `eval-baseline` | `outputs/rq1/` |
| P6 Experimentation (RQ2) | `random-chains`, `optuna-search`, `ablation`, `plugin-info`, `plugin-search` (optional), `fool-test` | `outputs/rq2/`, `outputs/plugins/` |
| P7 Human evaluation (RQ3) | `listening-kit`, `listening-analyze` | `listening_kit/`, `outputs/rq3/` |
| P8 Reporting | `report`, `all` | `outputs/REPORT.md` |

### Plugin presets

Any VST3/AU plugin can be scored as its own condition. Add named presets under `plugins.presets` in `configs/default.yaml` (plugin path plus parameter values, e.g. your by-ear CHOW Tape settings), run `mise run plugin-info` to list each plugin's exact parameter names and ranges, and `fool-test` scores every preset on the held-out songs beside unprocessed audio and the Optuna chain, with both detectors. Optionally, `plugin-search` lets Optuna tune the plugin's own knobs on training songs only, and the tuned preset is scored the same way.

## Reproducibility

- **Pinned environment:** `mise.toml` pins Python 3.11 and uv; `uv.lock` pins every package.
- **Config-driven:** every path, sample rate, threshold, range, seed and trial count lives in [configs/default.yaml](configs/default.yaml) or `.env`; nothing is hardcoded. Precedence: shell > `.env` > YAML. [configs/test_run.yaml](configs/test_run.yaml) shrinks everything for a fast end-to-end test run.
- **Pre-registered analysis:** hypotheses, metrics, decision rules, alpha = 0.05 with Holm-Bonferroni correction, and exactly which data each test uses are fixed in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md) before the test split is touched. Any later change is logged in [DECISIONS.md](DECISIONS.md).
- **Verified data:** archives are md5-checked against Zenodo; `data/MANIFEST.json` records versions.
- **Determinism:** one global seed (512) and seeded generators for every random choice.
- **Tracking:** MLflow (local SQLite store in `mlruns/`) logs params, metrics, config hash and git commit for every run. Browse with `mise run mlflow`.
- **Provenance:** every output folder has `run_info.json` (config hash, git commit, time, seed, package versions, device).
- **Quality gates:** pandera schemas for every manifest, automated leakage tests, ruff and pytest on every commit via pre-commit.
- **Not committed:** audio, datasets, model weights and `.env`.

## Findings

**Results are pending.** No model has been trained or evaluated yet. This section will report, with 95% bootstrap confidence intervals and the baselines beside every score:

- **RQ1:** detection metrics for each pretrained model on the held-out Akai clips; CHOWTape vs. real-tape recall; the false-alarm rate on clean MUSDB18 songs.
- **RQ2:** which effects matter most (SHAP and ablation), the best chain in plain units, the fool rate on 50 unseen songs, and transfer to a second detector, beside each plugin preset (for example CHOW Tape at default, by-ear and tuned settings).
- **RQ3:** how often listeners call each condition "tape," and how well they agree with the detector.

Data findings from `inspect` and `data-quality` (class balance, duplicates, leakage) will be added once the download finishes.

## Build progress

| Step | Content | State |
|---|---|---|
| 1 | Environment and scaffold | done |
| 2 | Analysis plan and metrics definitions | done |
| 3 | Download, inspect, data quality | code done; data downloading |
| 4 | Preprocessing (align, segment, normalize, manifests) | code done; run on the real data |
| 5 | Embeddings + detectors | code done; run on the real data |
| 6 | Test evaluation (RQ1) | |
| 7 | Effects module, random chains, Optuna, ablation, fool test (RQ2) | effects module and metrics/stats code done; stages pending |
| 8 | Listening kit + analysis (RQ3) | |
| 9 | Report + test run | |

## References

- Mikkonen, Wright, Moliner & Välimäki (2023). Neural Modeling of Magnetic Tape Recorders. DAFx. https://arxiv.org/abs/2305.16862
- Chowdhury (2019). Real-Time Physical Modelling for Analog Tape Machines. DAFx. https://github.com/jatinchowdhury18/AnalogTapeModel
- Kong et al. (2020). PANNs. IEEE/ACM TASLP. https://arxiv.org/abs/1912.10211
- Elizalde et al. (2022). CLAP. LAION checkpoints: https://github.com/LAION-AI/CLAP
- Steinmetz et al. (2024). ST-ITO. ISMIR. https://arxiv.org/abs/2410.21233
- Steinmetz, Bryan & Reiss (2022). Style Transfer of Audio Effects with Differentiable Signal Processing. JAES. https://arxiv.org/abs/2207.08759
- Akiba et al. (2019). Optuna. KDD. https://arxiv.org/abs/1907.10902
- Comunità, Stowell & Reiss (2021). Guitar Effects Recognition and Parameter Estimation with CNNs. JAES.
- Carlini & Wagner (2018). Audio Adversarial Examples. IEEE S&P Workshops. https://arxiv.org/abs/1801.01944
- Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS. https://arxiv.org/abs/1705.07874
- Muller et al. (2019). How Data Science Workers Work with Data. CHI. https://doi.org/10.1145/3290605.3300356
- Magnetic Tape Recorder Dataset v1.1.0, Aalto University. https://zenodo.org/records/8085482
- MUSDB18-HQ. https://zenodo.org/records/3338373
- Spotify pedalboard. https://github.com/spotify/pedalboard

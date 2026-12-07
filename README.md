# ML Audio: Reel to Reel Sound Design

**Can studio effects fool a tape detector?**

This project asks whether a machine-learning model can recognize the sound of reel-to-reel tape and whether ordinary studio effects can make clean digital songs register as tape.


**Contents:** [Introduction](#introduction) · [Background](#background) · [Data](#data) · [Setup](#setup) · [Workflow](#workflow) · [Steps of the project](#steps-of-the-project) · [Models](#models) · [Findings](#findings) · [Reproducibility](#reproducibility) · [Related work and references](#related-work-and-references)

---

## Introduction

Real reel-to-reel tape machines are fairly expensive, and only two companies still make recording tape as of 2020. "Tape warmth" is a sought-after effect, and some plugins exist to emulate it. I'll also be testing the plugin-effected audio through my ML model to see if it registers as tape-recorded.

This project trains a classifier on top of frozen pretrained audio models to detect real tape recordings, measures how often it is right, then uses automated search to find the chain of mixing effects that makes clean digital songs register as tape.

### Research questions

| ID | Question | Hypothesis (in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md)) |
|---|---|---|
| RQ1 Detection | How accurately can a pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best? | The best model reaches ≥ 90% balanced accuracy on never seen Akai clips, beats the average log-mel baseline, keeps the false-positive rate on clean songs under 10%, and catches CHOWTape clips less often than real tape. |
| RQ2 Effects | Which studio effects, at which settings, make a clean song register as tape, and can the best chain fool a second detector? | High-frequency rolloff and saturation explain most of the rise in P(tape). On 50 unseen songs the optimized chain raises the false-positive rate (the "fool rate") from < 10% to > 70%, and partly transfers to a second detector. |
| RQ3 Perception | Does it sound the same to the human ear? | By ear, I call the chain's clips tape less often than the detector does, and I can tell real tape, tape-like effects and digital apart. |


## Background
A reel-to-reel recorder stores audio as magnetization on moving tape. Its sound comes from:
- **Saturation:** the tape's hysteretic, nonlinear response compresses peaks and adds harmonics.
- **Frequency response:** head and playback equalization roll off highs and can add a low-frequency "head bump"; slower tape speeds (3.75 vs. 7.5 inches per second) lose more top end.
- **Wow and flutter:** speed fluctuations of the transport create slow and fast pitch wobble.
- **Noise:** tape hiss, shaped by the tape formulation and equalization.

Studio plugins imitate these with EQ, compression, soft clipping, modulated delay and added noise. This project asks which of those ordinary effects, at which settings, make a model, and then people, call a recording "tape."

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
| Akai pairs, Train and Val folders (one source program, re-recorded) | Train the detector (clean input = not tape, Akai output = tape) |
| Akai pairs, Test folder (different music), first half of the collage and of the continuous piece | Select the detector and set its cutoff |
| Akai pairs, Test folder, second halves | Grade the detector once on music it never trained on, per part |
| CHOWTape outputs, Test folder, same test time ranges | Check whether a popular tape emulation passes as real tape; the plain and wow/flutter versions are reported separately |
| MUSDB18 train songs (100) | Half: extra clean examples for the detectors. Half: Optuna and random-chain effects search |
| MUSDB18 test songs (50) | Fool test (best chain applied once) and listening-test songs |

**Rules that protect the results:**
- Half of the MUSDB18 train songs are extra clean examples for the detectors: trained on Aalto inputs alone, they called most ordinary songs tape. The effects search uses the other half, and the test songs are never seen by a detector.
- There is no random `train_test_split`. The dataset's Train and Val folders are the same music re-recorded, so both are used for training, and the Test-folder music is split in time into validation and test (half of the 5-minute collage and half of the 10-minute piece each). Cross-validation (`GroupKFold`) and bootstrap intervals resample whole 60-second blocks, not single clips. Aalto clips use the left channel only; the right channel is a click track of sync pulses.
- A blocking `data-quality` stage checks duplicates by audio content, missing and unpaired files, NaN/inf values, formats and class balance before any modeling.
- Every clip is loudness-normalized to −23 LUFS so level cannot act as a feature (hopefully).

**Limitation:** the "tape" clips are short passages through one consumer machine, not commercial songs recorded on tape, so results describe this machine's sound. Details in [docs/DATA_CARD.md](docs/DATA_CARD.md).

**Ethics:** MUSDB18 songs are not published or uploaded anywhere. No audio is committed; the listening-test clips are rebuilt locally by `mise run listening-kit`.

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

| Phase | Stages | Code | What the code does | Artifact |
|---|---|---|---|---|
| P0 Environment | `env-check`, `fetch-models` | [`envcheck.py`](src/tapefool/envcheck.py)<br>[`models.py`](src/tapefool/models.py)<br>[`fetch.py`](src/tapefool/fetch.py) | Checks Python, packages and paths; downloads the PANNs and CLAP weights | pass/fail table; `cache/models/weights.json` |
| P1 Problem framing | (manual) | — | Hypotheses, metrics, decision rules and which data each test uses, fixed before training | [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md), [docs/METRICS.md](docs/METRICS.md) |
| P2 Data acquisition and understanding | `download`, `inspect`, `data-quality` | [`data/download.py`](src/tapefool/data/download.py)<br>[`data/layout.py`](src/tapefool/data/layout.py)<br>[`data/inspect.py`](src/tapefool/data/inspect.py)<br>[`data/quality.py`](src/tapefool/data/quality.py) | Downloads and md5-checks both datasets, finds their folder layout, reports composition, and blocks on missing files, bad values, duplicates or imbalance | `outputs/data_report.md`, `outputs/data_quality.md` |
| P3 Data preparation | `preprocess-aalto`, `prepare-musdb` | [`data/aalto.py`](src/tapefool/data/aalto.py)<br>[`data/musdb.py`](src/tapefool/data/musdb.py)<br>[`data/schemas.py`](src/tapefool/data/schemas.py)<br>[`loudness.py`](src/tapefool/loudness.py)<br>[`io_audio.py`](src/tapefool/io_audio.py) | Aligns each tape output to its input, cuts left-channel 5 s clips, builds the leak-free split, picks MUSDB18 excerpts and song roles, loudness-normalizes, validates manifests | validated manifests, leakage tests |
| P4 Modeling | `embed`, `train-detectors` | [`embed/run.py`](src/tapefool/embed/run.py)<br>[`embed/base.py`](src/tapefool/embed/base.py)<br>[`embed/melbaseline.py`](src/tapefool/embed/melbaseline.py)<br>[`embed/panns.py`](src/tapefool/embed/panns.py)<br>[`embed/clap.py`](src/tapefool/embed/clap.py)<br>[`embed/afxrep.py`](src/tapefool/embed/afxrep.py)<br>[`detect/train.py`](src/tapefool/detect/train.py) | Turns every clip into embeddings with each frozen model (cached), trains a logistic regression on each, picks the cutoff on validation | `outputs/models/selection.json`, [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| P5 Evaluation (RQ1) | `eval-baseline` | [`detect/evaluate.py`](src/tapefool/detect/evaluate.py)<br>[`detect/metrics.py`](src/tapefool/detect/metrics.py)<br>[`detect/stats.py`](src/tapefool/detect/stats.py) | Grades every detector once on the test halves: metrics, bootstrap CIs, DeLong and McNemar tests, CHOWTape check, clean-song false alarms | `outputs/rq1/` |
| P6 Experimentation (RQ2) | `random-chains`, `optuna-search`, `ablation`, `plugin-info`, `plugin-search` (optional), `fool-test` | [`effects/chain.py`](src/tapefool/effects/chain.py)<br>[`effects/custom.py`](src/tapefool/effects/custom.py)<br>[`effects/space.py`](src/tapefool/effects/space.py)<br>[`effects/plugin.py`](src/tapefool/effects/plugin.py)<br>[`search/scoring.py`](src/tapefool/search/scoring.py)<br>[`search/random_chains.py`](src/tapefool/search/random_chains.py)<br>[`search/optuna_search.py`](src/tapefool/search/optuna_search.py)<br>[`search/ablation.py`](src/tapefool/search/ablation.py)<br>[`search/plugin_search.py`](src/tapefool/search/plugin_search.py)<br>[`fooltest/run.py`](src/tapefool/fooltest/run.py) | The effects chain: pedalboard built-ins (`chain.py`) plus numpy saturation, wow/flutter and hiss (`custom.py`), knob ranges (`space.py`) and CHOW Tape via `pedalboard.load_plugin` (`plugin.py`). `scoring.py` applies a chain and gets the detector's P(tape); the search files run random chains + SHAP, Optuna and the ablation; `fooltest/run.py` scores the best chain and CHOW Tape once on unseen songs | `outputs/rq2/`, `outputs/plugins/` |
| P7 Human evaluation (RQ3) | `listening-kit`, `listening-analyze` | [`listening/build_kit.py`](src/tapefool/listening/build_kit.py)<br>[`listening/analyze.py`](src/tapefool/listening/analyze.py) | Builds the shuffled, loudness-matched clips and `listening_test.html`; scores my answers against the detector | `listening_kit/`, `outputs/rq3/` |
| P8 Reporting | `report`, `all` | [`report/build.py`](src/tapefool/report/build.py) | Gathers every result, flag and hypothesis into one report | `outputs/REPORT.md` |

Shared by every stage: [`cli.py`](src/tapefool/cli.py) (the `tapefool` command), [`stages.py`](src/tapefool/stages.py) (which stage runs which code, and its inputs), [`config.py`](src/tapefool/config.py) (reads [configs/default.yaml](configs/default.yaml) and `.env`), [`provenance.py`](src/tapefool/provenance.py) (seeds and `run_info.json`) and [`tracking.py`](src/tapefool/tracking.py) (MLflow logging). Unit tests are in [tests/](tests/).

### Run the project end to end

Run these in order from the repository folder. Each step writes what the next one needs, and re-running a step reuses finished work (downloads resume, embeddings are cached). `mise run all` runs every stage in order, and each stage names the stage to run first if its inputs are missing.

| # | Step | Command |
|---|---|---|
| 1 | Install tools (once) | `mise trust && mise install` |
| 2 | Set up the project | `mise run setup` |
| 3 | Check the environment | `mise run env-check` |
| 4 | Download model weights (~2.7 GB) | `mise run fetch-models` |
| 5 | Download datasets (~44 GB) | `mise run download` |
| 6 | Data report | `mise run inspect` |
| 7 | Data-quality gate | `mise run data-quality` |
| 8 | Cut and align Aalto clips | `mise run preprocess-aalto` |
| 9 | Pick MUSDB18 excerpts | `mise run prepare-musdb` |
| 10 | Embeddings (30-60 min on CPU) | `mise run embed` |
| 11 | Train and select detectors | `mise run train-detectors` |
| 12 | RQ1: grade on the test recordings (once) | `mise run eval-baseline` |
| 13 | RQ2: random chains + SHAP | `mise run random-chains` |
| 14 | RQ2: Optuna chain search | `mise run optuna-search` |
| 15 | RQ2: ablation | `mise run ablation` |
| 16 | RQ2: plugin parameters (optional) | `mise run plugin-info` |
| 17 | RQ2: tune a plugin (optional) | `mise run plugin-search` |
| 18 | RQ2: fool test on 50 unseen songs (once) | `mise run fool-test` |
| 19 | RQ3: build the listening clips | `mise run listening-kit` |
| 20 | RQ3: listen and label the clips in `listening_kit/listening_test.html` | — |
| 21 | RQ3: score the labels | `mise run listening-analyze` |
| 22 | Final report | `mise run report` |

### Plugin presets

Any VST3/AU plugin can be scored as its own condition. Add named presets under `plugins.presets` in `configs/default.yaml` (plugin path plus parameter values; `chowtape_default` pins CHOW Tape Model 2.11.4's default settings), install the plugin and set its path in `.env` (see [setup/README.md](setup/README.md), step 4; CHOW Tape is free), run `mise run plugin-info` to list each plugin's exact parameter names and ranges, and `fool-test` scores every preset on the held-out songs beside unprocessed audio and the Optuna chain, with both detectors. Optionally, `plugin-search` lets Optuna tune the plugin's own knobs on training songs only, and the tuned preset is scored the same way (off in this project: `plugins.search.enabled: false`).

## Workflow

The project follows the pattern of ST-ITO (Steinmetz et al., ISMIR 2024), the study that most shaped its design. ST-ITO uses a frozen pretrained audio model as a judge and a gradient-free optimizer to search effect settings until the processed audio matches a target style. Here the judge is a tape detector and the target is "sounds like tape," so the search finds the studio effects that make the detector say tape. Mikkonen et al. (DAFx 2023) supplied the paired real-tape data that makes training that judge possible.

```
 Aalto Akai pairs (clean input / tape output)        MUSDB18 clean songs
                 │                                          │
      align, cut 5 s clips, left channel,          5 s excerpts, loudness-
      loudness-normalize                           normalized
                 │                                          │
                 └────────────► frozen pretrained ◄─────────┘
                                audio models
                                (embeddings)
                                     │
                         logistic-regression detectors
                         (train → select → test once)        RQ1
                                     │
            effects chain ──► detector's P(tape) ──► Optuna / random search
            (EQ, saturation,                         SHAP, ablation        RQ2
             compression, wow/flutter, hiss)
                                     │
                     best chain + CHOW Tape on 50 unseen songs (once)
                                     │
                     listening kit: does it sound the same to the human ear?   RQ3
                                     │
                                 REPORT.md
```

Two rules run through every step: the test data is scored once, after the analysis plan is fixed ([docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md)), and any change made after that is explained in the plan's section 8.

## Steps of the project

1. **Frame the problem.** The research questions, hypotheses, metrics, decision rules and the data each test uses were written down before any model was trained ([docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md), [docs/METRICS.md](docs/METRICS.md)).
2. **Get and check the data.** Both datasets are downloaded and md5-checked. A blocking data-quality stage checks missing and unpaired files, bad values, formats, duplicates by audio content and class balance. It found that the Akai Train and Val folders are the same music re-recorded, so they could not serve as an independent validation set.
3. **Prepare the clips.** Each Akai tape output is aligned to its clean input (the machine adds about 160 ms of delay at 7.5 IPS), cut into 5-second clips, and loudness-normalized to −23 LUFS so volume cannot give the answer away. Only the left channel is used, because the right channel holds sync clicks. MUSDB18 songs get four 5-second excerpts each.
4. **Split without leakage.** Training uses every Akai Train and Val recording. The Test folder holds different music (a 5-minute collage and a 10-minute continuous piece), and each part is split in half in time: the first halves select the detector and its cutoff, and the second halves are the one-time test. Cross-validation and confidence intervals resample whole 60-second blocks, never single clips. Half the MUSDB18 train songs are extra clean examples for the detectors; the other half are for the effects search, and the 50 test songs are only used at the end.
5. **Embed and train (RQ1).** Every clip goes through each frozen pretrained model once, and a logistic regression is trained on top of each. The detectors are compared on the validation halves, then graded once on the test halves, with dummy and mel baselines beside every score.
6. **Search for the tape sound (RQ2).** A chain of nine studio effects is applied to clean MUSDB18 songs. 2,000 random chains, an XGBoost surrogate and SHAP show which effects raise the detector's P(tape); 300 Optuna trials find the chain that raises it most; an ablation removes each effect in turn to measure its share.
7. **Fool test (RQ2).** The best chain and the free CHOW Tape plugin (at its default settings) are applied once to 200 excerpts from the 50 unseen MUSDB18 test songs and scored by both the search detector and a second detector it was never optimized against.
8. **Listening test (RQ3).** A kit of 40 loudness-matched, shuffled 8-second clips (8 each of clean song, Optuna chain, CHOW Tape, real Akai tape and its clean input) asks whether each clip is real tape, tape-like effects or plain digital. The 24 song clips come from 24 different MUSDB18 test songs (the CHOW Tape clips are those songs run through the plugin); the 16 Akai clips are instrumental passages from the Aalto test time ranges, half at each tape speed. I took the test myself, and my answers are compared with the detector's calls on the same clips.
9. **Report.** `mise run report` gathers every result, flag and hypothesis outcome into `outputs/REPORT.md`.

## Models

All the detectors share one recipe: a **frozen** pretrained audio model turns each 5-second clip into a list of numbers (an embedding), and a small classifier learns which embeddings are tape. The pretrained models are never fine-tuned: there are only 8 long Akai recordings, which is far too little data to retrain a large network without it memorizing them.

| Model | What it is | How it turns audio into features | Why it is here |
|---|---|---|---|
| **Mel baseline** | No pretraining | Splits the sound into 128 frequency bands on the mel scale (spaced like human pitch hearing), takes the log energy in each band over time, and keeps each band's mean and standard deviation: 256 numbers | The control. A pretrained model only counts as better if it beats this simple spectrum summary |
| **PANNs CNN14** (Kong et al., 2020) | A 14-layer convolutional network trained to tag 527 kinds of sound in about 2 million AudioSet clips | Reads a mel spectrogram like an image and pools its last layer into 2,048 numbers | General-purpose sound features, a standard baseline for audio classification |
| **CLAP, music checkpoint** (LAION; Elizalde et al., 2022) | An audio encoder trained together with a text encoder so that audio and its description land close together | Encodes the clip into 512 numbers in the shared audio-text space | Trained on music, and its link to text also allows a zero-shot check |
| **Zero-shot CLAP** (reference only) | No training on this data | Compares each clip's CLAP embedding with text prompts such as "a song recorded on analog reel-to-reel tape" | Shows how far a model gets with no tape examples at all |

AFx-Rep, the effects-recognition model from ST-ITO, was planned as a fourth embedding but did not load, so RQ1 compares the three above.

**The classifier on top** is a standardized, L2-regularized logistic regression with balanced class weights. Its strength (C) is tuned by grouped cross-validation on 60-second blocks. The tape/not-tape cutoff is set on the validation halves by Youden's J (the point that maximizes true-positive rate minus false-positive rate) and then frozen. If validation calibration is poor (ECE > 0.05), Platt scaling is added.

**Which detector the effects search uses.** The primary detector is the one with the best validation ROC AUC (the mel baseline). The effects search, fool test and listening key use CLAP instead: it caught real tape on unseen music while calling 0% of clean test songs tape, whereas the mel baseline called 15% of clean songs tape. The mel baseline is then the second detector in the fool test.

**The effects chain** is built with Spotify's pedalboard, in tape-like order: low-frequency bump, high shelf, lowpass, saturation, compressor, wow and flutter, chorus, reverb and hiss. Every effect can be on or off, and each setting has a range in [configs/default.yaml](configs/default.yaml). Optuna's TPE sampler proposes settings, the chain is applied to 24 clean excerpts, and the score is the search detector's mean P(tape).

## Findings

**Every result, with the full confusion counts and all metrics, is in [docs/RESULTS.md](docs/RESULTS.md).** A summary:

Running `mise run report` regenerates the same tables in `outputs/REPORT.md`. Hypotheses are the pre-registered ones in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md).

**Data.** The data-quality gate passed: no missing or unpaired files and balanced classes (every clean input has its tape copy). It also showed that the Akai Train and Val folders are the same source music, which is why validation and test come from the Test folder's music instead.

**RQ1: detection.** On the held-out half of the unseen Akai music (176 tape and 176 clean clips, graded once):

| Detector | Balanced accuracy [95% CI] | ROC AUC [95% CI] | Clean test songs called tape | CHOWTape clips caught |
|---|---|---|---|---|
| Dummy baselines | 0.50–0.51 | 0.50–0.51 | | |
| Mel baseline | 1.000 [1.000, 1.000] | 1.000 | 15.0% | 0% |
| CLAP music | 0.918 [0.826, 0.981] | 0.985 [0.940, 1.000] | 0.0% | about 1% |
| PANNs CNN14 | 0.526 [0.508, 0.554] | 0.618 [0.557, 0.711] | 15.5% | 1–24% |
| Zero-shot CLAP | 0.906 [0.803, 0.978] | 0.993 [0.971, 1.000] | | |

- Real tape is easy to detect on this machine: the simple mel spectrum summary is perfect, so its fingerprint (rolled-off highs and added hiss) is mostly in the average spectrum. **H1a supported** (≥ 0.90 balanced accuracy).
- No pretrained model beat the mel baseline (**H1b not supported**). PANNs, trained to tag sound events, barely beats chance. CLAP is close behind mel, and it is the only detector that leaves clean songs alone.
- The mel baseline calls 15% of clean songs tape, above the 10% limit (**H1c not supported**). The few clean excerpts CLAP did call tape (5 of 395, all from the search songs) were darker, lo-fi-sounding mixes (p = 0.003).
- Neither detector accepts the CHOWTape emulation as real tape (**H1d supported** for both CHOWTape versions).
- CLAP is weaker on the collage (0.750 balanced accuracy) than on the continuous piece (1.000).

**RQ2: which effects make a clean song read as tape.**
- **Hiss matters most.** In the 2,000 random chains, the surrogate model explains about two thirds of the variation in P(tape) (R² 0.645), and hiss has by far the largest SHAP value. The hypothesis that high-frequency rolloff and saturation explain most of it is **not supported (H2a)**.
- **The best chain** (Optuna, 300 trials) uses a low bump, a high-shelf cut, a lowpass at about 5.4 kHz, heavy saturation, compression, light wow and flutter, and hiss; chorus and reverb are off. Removing hiss drops the fool rate by 0.89, saturation by 0.24, the lowpass by 0.17, and every other effect by under 0.08.
- **It generalizes.** On 200 excerpts from 50 unseen songs, CLAP calls 90.5% [85.6, 93.8] of the processed songs tape, against 0% unprocessed and 91.8% on the search songs (**H2b supported**).
- **It transfers.** The mel baseline, never optimized against, goes from 15% to 100% (**H2c supported**).
- **CHOW Tape at default settings fools neither detector:** CLAP calls 0% of its songs tape and the mel baseline 10%, slightly below unprocessed songs.

**RQ3: does it sound the same to the human ear?** I took the listening test twice on the same 40 clips. The second pass offered three answers (real tape, tape-like effects or digital); the first offered two (tape or digital). Clips I got right, out of 8 per condition, beside CLAP's calls on the same clips:

| Condition | Right answer | Three answers: I got right | Two answers: I got right | CLAP called tape |
|---|---|---|---|---|
| Real Akai tape | real tape | 2 of 8 | 1 of 8 | 8 of 8 |
| Akai clean input | digital | 6 of 8 | 5 of 8 | 0 of 8 |
| Clean MUSDB18 song | digital | 7 of 8 | 3 of 8 | 0 of 8 |
| Optuna chain | tape-like effects (digital in the two-answer pass) | 3 of 8 | 5 of 8 | 8 of 8 |
| CHOW Tape (default) | tape-like effects (digital in the two-answer pass) | 1 of 8 | 4 of 8 | 0 of 8 |
| **All 40** | | **19 of 40** | **18 of 40** | |

- With three answers I got 19 of 40 right (0.475) against 1/3 by chance: p = 0.044 on its own, but Holm p = 0.485 across the RQ3 tests, so **H3c is not supported**. I recognized clean audio (13 of 16), but real tape and the effects mostly sounded digital, and I could not tell real tape from tape-like effects.
- The chain fools CLAP on every clip, while I heard 5 of 8 as tape or tape-like (3 of 8 in the first pass); the direction matches H3a, but with 8 clips it is not significant (Holm p = 1 and 0.56), so **H3a is not supported**.
- My ear-vs-detector gap is smaller for CHOW Tape than for the chain in both passes (**H3b supported** by the pre-registered rule, which has no significance test).
- So the detector hears something I did not pick out by ear: the chain's hiss and filtering read as tape to CLAP, while by ear the tape sound was hard to recognize in short, loudness-matched clips. Full counts, the confusion matrix and p-values are in [docs/RESULTS.md](docs/RESULTS.md#rq3-does-it-sound-the-same-to-the-human-ear).

## Reproducibility

- **Pinned environment:** `mise.toml` pins Python 3.11 and uv; `uv.lock` pins every package.
- **Config-driven:** every path, sample rate, threshold, range, seed and trial count lives in [configs/default.yaml](configs/default.yaml) or `.env`; nothing is hardcoded. Precedence: shell > `.env` > YAML. [configs/test_run.yaml](configs/test_run.yaml) shrinks everything for a fast end-to-end test run.
- **Pre-registered analysis:** hypotheses, metrics, decision rules, alpha = 0.05 with Holm-Bonferroni correction, and exactly which data each test uses are fixed in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md) before the test split is touched. Any change made after the test is explained in its section 8.
- **Verified data:** archives are md5-checked against Zenodo; `data/MANIFEST.json` records versions.
- **Determinism:** one global seed (512) and seeded generators for every random choice.
- **Tracking:** MLflow (local SQLite store in `mlruns/`) logs params, metrics, config hash and git commit for every run. Browse with `mise run mlflow`.
- **Provenance:** every output folder has `run_info.json` (config hash, git commit, time, seed, package versions, device).
- **Quality gates:** pandera schemas for every manifest, automated leakage tests, ruff and pytest on every commit via pre-commit.
- **Committed results:** the readable reports and tables in `outputs/`, a table of every MLflow run in `mlruns/runs.csv`, and the listening page (`listening_kit/`, credits in its README; its clips are rebuilt locally). These are a record of my run: running the pipeline again overwrites them, and no stage treats them as finished work (an interrupted random-chains run resumes only from its own uncommitted `random_chains.partial.csv`).
- **Not committed:** audio, datasets, model weights and trained detectors, databases and `.env`.

## Related work and references

**The study that shaped the workflow.** ST-ITO (Steinmetz, Singh, Comunità, Ibnyahya, Yuan, Benetos & Reiss, ISMIR 2024, Queen Mary University of London) matches audio-effect settings to a reference by searching them with a gradient-free optimizer, scored by AFx-Rep, a pretrained model of audio effects. This project follows the same loop: a frozen pretrained model scores the audio, and an optimizer (Optuna) searches effect settings. Here the score is a tape detector instead of style similarity. A longer-term goal is to extend this project toward ST-ITO-style reverse-engineering of mixing effects. https://arxiv.org/abs/2410.21233

**Reproducing tape.**
- Mikkonen, Wright, Moliner & Välimäki (2023). Neural Modeling of Magnetic Tape Recorders. DAFx. They modeled a reel-to-reel machine as a hysteretic nonlinearity with filtering, a fluctuating delay and added noise, and released the paired Akai/CHOWTape dataset this project trains on. https://arxiv.org/abs/2305.16862
- Chowdhury (2019). Real-Time Physical Modelling for Analog Tape Machines. DAFx. A physical model of a Sony TC-260, released as the free CHOW Tape plugin used in the fool test and listening kit. https://github.com/jatinchowdhury18/AnalogTapeModel

**Detecting tape and effects.**
- Comunità, Stowell & Reiss (2021). Guitar Effects Recognition and Parameter Estimation with Convolutional Neural Networks. JAES. CNNs classified 13 guitar distortion effects at above 80% accuracy; follow-up work identified effects inside full mixes at up to 97.4%. Preservation researchers have also recognized the equalization of archival tapes from short digitized samples.

**Pretrained audio models.**
- Kong et al. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP. https://arxiv.org/abs/1912.10211
- Elizalde et al. (2022). CLAP: Learning Audio Concepts from Natural Language Supervision. LAION music checkpoint: https://github.com/LAION-AI/CLAP

**Searching effect settings.**
- Steinmetz, Bryan & Reiss (2022). Style Transfer of Audio Effects with Differentiable Signal Processing (DeepAFx-ST). JAES. Predicts interpretable effect settings to match a reference. https://arxiv.org/abs/2207.08759
- Akiba et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD. https://arxiv.org/abs/1907.10902
- Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS. https://arxiv.org/abs/1705.07874
- Carlini & Wagner (2018). Audio Adversarial Examples. IEEE S&P Workshops. Why optimizing against a detector can find blind spots people do not hear, which RQ3 checks. https://arxiv.org/abs/1801.01944

**Method.**
- Muller et al. (2019). How Data Science Workers Work with Data. CHI. Used to describe how "tape" ground truth is constructed; the report places each step on their scale. https://doi.org/10.1145/3290605.3300356

**Data and tools.**
- Magnetic Tape Recorder Dataset v1.1.0, Aalto University. https://zenodo.org/records/8085482
- MUSDB18-HQ. https://zenodo.org/records/3338373
- Spotify pedalboard. https://github.com/spotify/pedalboard

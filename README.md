# ML Audio: Reel to Reel Sound Design

**Can studio effects fool a tape detector?**

Thisl project asks whether a machine-learning model can recognize the sound of reel-to-reel tape and whether ordinary studio effects can make clean digital songs register as tape.


**Contents:** [Introduction](#introduction) · [Background](#background) · [Related work](#related-work) · [Data](#data) · [Setup](#setup) · [Reproducibility](#reproducibility) · [Findings](#findings)

---

## Introduction

Real reel-to-reel tape machines are fairly expensive, and only two companies still make recording tape as of 2020. "Tape warmth" is a saught after effect, and some plugins exist to emulate it. I'll also be testing the plugin-effected audio through my ML model to see if it registers as tape-recorded.

This project trains a classifier on top of frozen pretrained audio models to detect real tape recordings, measures how often it is right, then uses automated search to find the chain of mixing effects that makes clean digital songs register as tape.

### Research questions

| ID | Question | Hypothesis (in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md)) |
|---|---|---|
| RQ1 Detection | How accurately can a pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best? | The best model reaches ≥ 90% balanced accuracy on never seen Akai clips, beats the average log-mel baseline, keeps the false-positive rate on clean songs under 10%, and catches CHOWTape clips less often than real tape. |
| RQ2 Effects | Which studio effects, at which settings, make a clean song register as tape, and can the best chain fool a second detector? | High-frequency rolloff and saturation explain most of the rise in P(tape). On 50 unseen songs the optimized chain raises the false-positive rate (the "fool rate") from < 10% to > 70%, and partly transfers to a second detector. |
| RQ3 Perception | Does it sound the same to the human ear? | People call the chain's clips tape less often than the detector does. |


## Background
A reel-to-reel recorder stores audio as magnetization on moving tape. Its sound comes from:
- **Saturation:** the tape's hysteretic, nonlinear response compresses peaks and adds harmonics.
- **Frequency response:** head and playback equalization roll off highs and can add a low-frequency "head bump"; slower tape speeds (3.75 vs. 7.5 inches per second) lose more top end.
- **Wow and flutter:** speed fluctuations of the transport create slow and fast pitch wobble.
- **Noise:** tape hiss, shaped by the tape formulation and equalization.

Studio plugins imitate these with EQ, compression, soft clipping, modulated delay and added noise. This project asks which of those ordinary effects, at which settings, make a model, and then people, call a recording "tape."

## Related work

A goal of this project is to expand my familiarity with reverse-engineering mixing effects. There's a 2024 paper: ST-ITO (Style Transfer with Inference-Time Optimization), that allows you to input mixer plugins and the model will give you the exact tuning of each. I'd like to eventually expand on this project, and specifically reproducing tape was an interesting

- **Reproducing tape.** Chowdhury (DAFx 2019) built a real-time physical model of a Sony TC-260, released as the free CHOW Tape plugin. Mikkonen et al. (DAFx 2023) modeled a reel-to-reel machine as a hysteretic nonlinearity with filtering, a fluctuating delay and additive noise, and released the paired Akai/CHOWTape dataset used here.
- **Detecting tape and effects.** Preservation researchers have recognized the equalization used to record archival tapes from short digitized samples. Comunità, Stowell and Reiss (JAES 2021) classified 13 guitar distortion effects with CNNs at above 80% accuracy; follow-up work identified effects inside full mixes at up to 97.4%.
- **Pretrained audio models.** PANNs (Kong et al., 2020) are CNNs pretrained on ~5,800 hours of AudioSet. CLAP (Elizalde et al., 2022; LAION) learns joint audio-text embeddings and supports zero-shot classification; LAION provides a music checkpoint. AFx-Rep, from ST-ITO (Steinmetz et al., ISMIR 2024), is pretrained to recognize which of 63 effect plugins was applied and beat CLAP on zero-shot production-style classification.
- **Searching effect settings.** DeepAFx-ST (Steinmetz, Bryan & Reiss, JAES 2022) predicts interpretable effect settings to match a reference. ST-ITO searches settings at inference time with a gradient-free optimizer scored by AFx-Rep. This project follows the same pattern with Optuna (Akiba et al., KDD 2019), scored by the tape detector.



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

**Ethics:** MUSDB18 audio that is used in this project is not published or uploaded anywhere; demos are short, credited clips.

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

### Run the project end to end

Run these in order from the repository folder. Each step writes what the next one needs, and re-running a step reuses finished work (downloads resume, embeddings are cached).

| # | Step | With mise | Without mise | Status |
|---|---|---|---|---|
| 1 | Install tools (once) | `mise trust && mise install` | `bash setup/setup.sh` (installs Python, packages, `.env`, hooks) | built |
| 2 | Set up the project | `mise run setup` | (done by setup/setup.sh) | built |
| 3 | Check the environment | `mise run env-check` | `uv run tapefool env-check` | built |
| 4 | Download model weights (~2.7 GB) | `mise run fetch-models` | `uv run tapefool fetch-models` | built |
| 5 | Download datasets (~44 GB) | `mise run download` | `uv run tapefool download` | built |
| 6 | Data report | `mise run inspect` | `uv run tapefool inspect` | built |
| 7 | Data-quality gate | `mise run data-quality` | `uv run tapefool data-quality` | built |
| 8 | Cut and align Aalto clips | `mise run preprocess-aalto` | `uv run tapefool preprocess-aalto` | built |
| 9 | Pick MUSDB18 excerpts | `mise run prepare-musdb` | `uv run tapefool prepare-musdb` | built |
| 10 | Embeddings (30-60 min on CPU) | `mise run embed` | `uv run tapefool embed` | built |
| 11 | Train and select detectors | `mise run train-detectors` | `uv run tapefool train-detectors` | built |
| 12 | RQ1: grade on the test recordings (once) | `mise run eval-baseline` | `uv run tapefool eval-baseline` | built |
| 13 | RQ2: random chains + SHAP | `mise run random-chains` | `uv run tapefool random-chains` | built |
| 14 | RQ2: Optuna chain search | `mise run optuna-search` | `uv run tapefool optuna-search` | built |
| 15 | RQ2: ablation | `mise run ablation` | `uv run tapefool ablation` | built |
| 16 | RQ2: plugin parameters (optional) | `mise run plugin-info` | `uv run tapefool plugin-info` | built |
| 17 | RQ2: tune a plugin (optional) | `mise run plugin-search` | `uv run tapefool plugin-search` | built |
| 18 | RQ2: fool test on 50 unseen songs | `mise run fool-test` | `uv run tapefool fool-test` | built |
| 19 | RQ3: build the listening clips | `mise run listening-kit` | `uv run tapefool listening-kit` | built |
| 20 | RQ3: (you) listen and label the clips | — | — | you |
| 21 | RQ3: score the labels | `mise run listening-analyze` | `uv run tapefool listening-analyze` | built |
| 22 | Final report | `mise run report` | `uv run tapefool report` | built |

**Without mise**, the same run in plain bash with uv:

```bash
git clone https://github.com/RoxanneDimadi/ml-audio-reel-to-reel-sound-design.git
cd ml-audio-reel-to-reel-sound-design
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"   # same Python location mise uses
bash setup/setup.sh                              # Python 3.11, packages, .env, git hooks, env check
uv run tapefool fetch-models
uv run tapefool download
uv run tapefool inspect
uv run tapefool data-quality
uv run tapefool preprocess-aalto
uv run tapefool prepare-musdb
uv run tapefool embed
uv run tapefool train-detectors
uv run tapefool eval-baseline
uv run tapefool random-chains
uv run tapefool optuna-search
uv run tapefool ablation
uv run tapefool plugin-info          # optional: CHOW Tape / other plugin presets
uv run tapefool plugin-search        # optional
uv run tapefool fool-test
uv run tapefool listening-kit        # then listen and label the clips in listening_kit/
uv run tapefool listening-analyze
uv run tapefool report
```

Shortcuts: `uv run tapefool all` runs every stage in order; `uv run tapefool all --config configs/test_run.yaml` is the quick test run; `uv run pytest` runs the unit tests. Each stage checks its inputs and names the stage to run first if something is missing.

### Plugin presets

Any VST3/AU plugin can be scored as its own condition. Add named presets under `plugins.presets` in `configs/default.yaml` (plugin path plus parameter values; `chowtape_default` pins CHOW Tape Model 2.11.4's default settings), install the plugin and set its path in `.env` (see [setup/README.md](setup/README.md), step 4; CHOW Tape is free), run `mise run plugin-info` to list each plugin's exact parameter names and ranges, and `fool-test` scores every preset on the held-out songs beside unprocessed audio and the Optuna chain, with both detectors. Optionally, `plugin-search` lets Optuna tune the plugin's own knobs on training songs only, and the tuned preset is scored the same way (off in this project: `plugins.search.enabled: false`).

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

Full tables with 95% bootstrap CIs and baselines are written to `outputs/REPORT.md` by `mise run report`. Summary so far:

- **Data:** `data-quality` passed (no missing or unpaired files, balanced classes). It found that the Akai Train and Val folders are the same music re-recorded, which is why the split uses the Test-folder music for validation and test (DECISIONS 44, 47).
- **RQ1:** on the held-out half of the unseen Akai music, the mel baseline scores balanced accuracy 1.000, CLAP 0.918 [0.826, 0.981] and PANNs 0.526, against 0.5 for the dummies. CLAP calls none of the 50 clean MUSDB18 test songs tape; the mel baseline calls 15% tape. Neither catches the CHOWTape emulation (about 1% or less).
- **RQ2:** added tape hiss explains most of what makes CLAP say "tape" (SHAP and ablation). The best Optuna chain makes CLAP call 90.5% [85.6, 93.8] of clean unseen test songs tape (0% unprocessed), and the mel baseline 100% (15% unprocessed). CHOW Tape at its default settings fools neither: CLAP calls 0% of its songs tape and the mel baseline 10% (below the 15% for unprocessed songs).
- **RQ3:** pending the listening test.

## Build progress

| Step | Content | State |
|---|---|---|
| 1 | Environment and scaffold | done |
| 2 | Analysis plan and metrics definitions | done |
| 3 | Download, inspect, data quality | done |
| 4 | Preprocessing (align, segment, normalize, manifests) | done (left channel only) |
| 5 | Embeddings + detectors | done (leak-free split) |
| 6 | Test evaluation (RQ1) | done |
| 7 | Effects module, random chains, Optuna, ablation, fool test (RQ2) | done, with the CHOW Tape plugin |
| 8 | Listening kit + analysis (RQ3) | kit built (40 clips); listening test next |
| 9 | Report + test run | test run done; final report after the listening test |

## References

- Steinmetz, Singh, Comunità, Ibnyahya, Yuan, Benetos & Reiss (2024). ST-ITO: Style Transfer with Inference-Time Optimization. ISMIR. Developed by Christian J. Steinmetz, Shubhr Singh, Marco Comunità, Ilias Ibnyahya, Shanxin Yuan, Emmanouil Benetos, and Joshua D. Reiss at Queen Mary University of London. https://arxiv.org/abs/2410.21233
- Mikkonen, Wright, Moliner & Välimäki (2023). Neural Modeling of Magnetic Tape Recorders. DAFx. https://arxiv.org/abs/2305.16862
- Chowdhury (2019). Real-Time Physical Modelling for Analog Tape Machines. DAFx. https://github.com/jatinchowdhury18/AnalogTapeModel
- Kong et al. (2020). PANNs. IEEE/ACM TASLP. https://arxiv.org/abs/1912.10211
- Elizalde et al. (2022). CLAP. LAION checkpoints: https://github.com/LAION-AI/CLAP
- Steinmetz, Bryan & Reiss (2022). Style Transfer of Audio Effects with Differentiable Signal Processing. JAES. https://arxiv.org/abs/2207.08759
- Akiba et al. (2019). Optuna. KDD. https://arxiv.org/abs/1907.10902
- Comunità, Stowell & Reiss (2021). Guitar Effects Recognition and Parameter Estimation with CNNs. JAES.
- Carlini & Wagner (2018). Audio Adversarial Examples. IEEE S&P Workshops. https://arxiv.org/abs/1801.01944
- Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS. https://arxiv.org/abs/1705.07874
- Muller et al. (2019). How Data Science Workers Work with Data. CHI. https://doi.org/10.1145/3290605.3300356
- Magnetic Tape Recorder Dataset v1.1.0, Aalto University. https://zenodo.org/records/8085482
- MUSDB18-HQ. https://zenodo.org/records/3338373
- Spotify pedalboard. https://github.com/spotify/pedalboard

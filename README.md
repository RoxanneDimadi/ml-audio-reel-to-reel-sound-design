# ML Audio: Reel to Reel Sound Design

**Can studio effects fool a tape detector?** A DATA 512 final project that asks whether a machine-learning model can recognize the sound of reel-to-reel tape, which ordinary studio effects make clean digital songs register as tape, and whether those songs also sound like tape to people.

> Status: build steps 1–2 are done and the step 3 `download` and `inspect` stages are written. Later stages are stubs that say which build step will add them. See [Build order](#build-order).

## Quick start

Start with the step-by-step guide in **[setup/README.md](setup/README.md)**. In short:

```bash
./setup/setup.sh                       # or .\setup\setup.ps1 on Windows
uv run --env-file .env tapefool all --config configs/smoke.yaml   # 15-minute smoke test
```

Every stage runs as `uv run --env-file .env tapefool <stage>`. `uv run tapefool list` prints them all.

## Research questions

| ID | Question | Hypothesis (starting targets, fixed in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md)) |
|---|---|---|
| RQ1 Detection | How accurately can a frozen pretrained audio model + logistic regression detect real tape recordings, and which pretrained model works best? | The best model reaches ≥ 90% balanced accuracy on held-out Akai clips, beats the average log-mel baseline, keeps FPR on clean songs under 10%, and catches CHOWTape clips less often than real tape. |
| RQ2 Effects | Which studio effects, at which settings, make a clean song register as tape, and does the best chain generalize to unseen songs and a second detector? | High-frequency rolloff and saturation explain most of the rise in P(tape); reverb adds little. On 50 held-out MUSDB18 songs the optimized chain raises FPR (the "fool rate") from < 10% to > 70% and partly transfers to a second detector. |
| RQ3 Perception | Do listeners hear the optimized chain as tape as often as the detector does? | Listeners call the chain "tape" significantly less often than the detector; the gap is smaller for CHOWTape, which was designed by ear. |

Positive class = **tape** throughout. Metric definitions are in [docs/METRICS.md](docs/METRICS.md).

## Pipeline

The work follows CRISP-DM, extended for research ML. Each phase has a written artifact and acceptance criteria.

| Phase | Stages (`tapefool …`) | Artifact |
|---|---|---|
| P0 Environment | `env-check`, `fetch-models` | pass/fail table; `cache/models/weights.json` |
| P1 Problem framing | (manual) | [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md) |
| P2 Data acquisition and understanding | `download`, `inspect`, `data-quality` | `outputs/data_report.md`, `outputs/data_quality.md` (blocking gate), [docs/DATA_CARD.md](docs/DATA_CARD.md) |
| P3 Data preparation | `preprocess-aalto`, `prepare-musdb` | validated manifests, leakage test |
| P4 Modeling | `embed`, `train-detectors` | `outputs/models/selection.json`, [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| P5 Evaluation (RQ1) | `eval-baseline` | `outputs/rq1/` |
| P6 Experimentation (RQ2) | `random-chains`, `optuna-search`, `ablation`, `fool-test` | `outputs/rq2/` |
| P7 Human evaluation (RQ3) | `listening-kit`, `listening-analyze` | `listening_kit/`, `outputs/rq3/` |
| P8 Reporting | `report`, `all` | `outputs/REPORT.md` |

In plain terms: align and cut the paired Aalto clean/tape recordings into 5-second, loudness-matched clips; embed them with frozen PANNs CNN14, LAION CLAP (music) and, if it loads, AFx-Rep; train a logistic regression per embedding and pick the best on validation; grade it once on the test split; search a pedalboard effects chain with Optuna on 100 MUSDB18 training songs; apply the best chain once to the 50 held-out songs and to a second detector; and build a blind tape-or-digital listening test.

## Data

| Dataset | Use | License |
|---|---|---|
| [Magnetic Tape Recorder Dataset v1.1.0](https://zenodo.org/records/8085482) (Aalto, Akai 4000D + CHOWTape) | Train and test the detector; emulation check | CC BY 4.0 (attribution required) |
| [MUSDB18-HQ](https://zenodo.org/records/3338373) | Effects search (train songs) and fool test (test songs) | Non-commercial, educational only |

About 44 GB of downloads. **No audio, datasets, model weights or `.env` are ever committed.** MUSDB18 audio is never uploaded to third-party services; demos are short, credited clips.

## Repository layout

```
setup/            guided setup: README.md, setup.sh, setup.ps1, check_env.py
configs/          default.yaml (every tunable value), smoke.yaml (fast end-to-end)
docs/             ANALYSIS_PLAN.md, METRICS.md, DATA_CARD.md, MODEL_CARD.md
src/tapefool/     cli, config, provenance, tracking (MLflow), io_audio, loudness, fetch, models,
                  data/ embed/ detect/ effects/ search/ fooltest/ listening/ report/
tests/            pytest suite
DECISIONS.md      every deviation from the spec, with the reason
data/ cache/ outputs/ mlruns/ listening_kit/   (gitignored)
```

## Engineering practices

- **Config-driven:** every path, rate, threshold, range, seed and trial count lives in `configs/default.yaml` or `.env`. Precedence: shell > `.env` > YAML; YAML uses `${VAR}` / `${VAR:-default}`.
- **Tracking:** MLflow (local SQLite store in `mlruns/`) logs params, metrics, config hash and git commit for every run. Browse with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
- **Data quality before modeling:** a blocking `data-quality` stage checks duplicates (by audio content), missing and unpaired files, NaN/inf, formats and class balance; pandera schemas validate every manifest; leakage checks fail if a `pair_id`, a `content_group` (same clean audio) or a song is in two splits. There is no random `train_test_split`: splits are the dataset's own folders and CV is `GroupKFold`.
- **Baselines:** chance-level dummies and the average log-mel model are reported beside every detector score.
- **Quality:** ruff and pytest run on each commit via pre-commit.
- **Provenance:** every output folder gets `run_info.json` (config hash, git commit, time, seed, package versions, device).

## Build order

| Step | Content | State |
|---|---|---|
| 1 | Environment and scaffold | done |
| 2 | P1 analysis plan and metrics definitions | done (review before any test-set evaluation) |
| 3 | P2 download + inspect | code done; data download in progress |
| 4 | P3 preprocessing | |
| 5 | P4 embeddings + detectors | |
| 6 | P5 test evaluation | |
| 7 | P6 effects module, random chains, Optuna, ablation, fool test | |
| 8 | P7 listening kit + analysis | |
| 9 | P8 report + smoke run | |

## References

Mikkonen et al. (2023) DAFx; Kong et al. (2020) PANNs; LAION CLAP; Steinmetz et al. (2024) ST-ITO / AFx-Rep; Steinmetz, Bryan & Reiss (2022) DeepAFx-ST; Akiba et al. (2019) Optuna; Lundberg & Lee (2017) SHAP; Chowdhury (2019) CHOW Tape; Carlini & Wagner (2018); Muller et al. (2019) CHI. Full list with links in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md#references).

# RQ2: which effects matter (random chains)

2000 random chains, 8 MUSDB18 train excerpts each, scored by `clap_music`.

| Surrogate (CV) | r2 | rmse | mae |
|---|---|---|---|
| XGBoost | 0.645 | 0.0815 | 0.0503 |
| Mean baseline | -0.001 | 0.1368 | 0.0937 |

| Effect | Mean \|SHAP\| |
|---|---|
| hiss | 0.0780 |
| compressor | 0.0224 |
| saturation | 0.0153 |
| reverb | 0.0126 |
| high_shelf | 0.0094 |
| wow_flutter | 0.0070 |
| lowpass | 0.0068 |
| chorus | 0.0065 |
| low_bump | 0.0065 |

H2a supported: **False**

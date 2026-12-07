# RQ2: fool test on the held-out MUSDB18 test songs

200 excerpts from 50 songs, all clean, scored once. Fool rate = share called tape.

| Detector | Condition | Fool rate [95% CI] | Mean P(tape) | Δ fool rate [95% CI] | McNemar p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| clap_music | unprocessed | 0.000 [0.000, 0.019] | 0.008 |  | nan | nan |
| clap_music | optuna_chain | 0.905 [0.856, 0.938] | 0.876 | +0.905 [+0.855, +0.950] | 6.39e-40 | 8.62e-34 |
| clap_music | chowtape_default | 0.000 [0.000, 0.019] | 0.003 | +0.000 [+0.000, +0.000] | 1 | 2.44e-12 |
| mel_baseline | unprocessed | 0.150 [0.107, 0.206] | 0.144 |  | nan | nan |
| mel_baseline | optuna_chain | 1.000 [0.981, 1.000] | 0.998 | +0.850 [+0.775, +0.915] | 1.41e-37 | 9.85e-34 |
| mel_baseline | chowtape_default | 0.100 [0.066, 0.149] | 0.114 | -0.050 [-0.080, -0.020] | 0.00391 | 3.7e-30 |

```json
{
  "H2b": {
    "fpr_before": 0.0,
    "fpr_after": 0.905,
    "p_holm": [
      6.392162781744535e-40,
      8.616878476568114e-34
    ],
    "supported": true
  },
  "H2c": {
    "second_fpr_before": 0.15,
    "second_fpr_after": 1.0,
    "second_delta_fpr": 0.85,
    "primary_delta_fpr": 0.905,
    "supported": true
  },
  "generalizes_across_songs": {
    "test_fool_rate": 0.905,
    "train_fool_rate": 0.9179487179487179,
    "supported": true
  },
  "unavailable_presets": {}
}
```

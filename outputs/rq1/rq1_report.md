# RQ1: detection on the held-out Aalto test split

Primary detector `mel_baseline`, second `clap_music`; thresholds and calibration frozen on validation. The test split is two recordings (one per tape speed), 352 clips; 95% CIs resample 60 s blocks.

| Model | Balanced accuracy | ROC AUC | TPR | FPR | EER |
|---|---|---|---|---|---|
| dummy_stratified | 0.514 [0.470, 0.557] | 0.514 [0.470, 0.557] | 0.472 [0.416, 0.525] | 0.443 [0.355, 0.520] | 0.487 [0.450, 0.529] |
| dummy_prior | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.500 [0.500, 0.500] |
| mel_baseline | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| panns_cnn14 | 0.526 [0.508, 0.554] | 0.618 [0.557, 0.711] | 0.267 [0.051, 0.544] | 0.216 [0.022, 0.463] | 0.335 [0.290, 0.465] |
| clap_music | 0.918 [0.826, 0.981] | 0.985 [0.940, 1.000] | 0.903 [0.783, 0.983] | 0.068 [0.000, 0.179] | 0.091 [0.011, 0.167] |
| clap_zero_shot | 0.906 [0.803, 0.978] | 0.993 [0.971, 1.000] | 0.983 [0.954, 1.000] | 0.170 [0.033, 0.351] | 0.034 [0.010, 0.085] |

## By tape configuration and part of the test music

| Model | Tape | Bal. acc. | ROC AUC | TPR | FPR |
|---|---|---|---|---|---|
| mel_baseline | 3.75IPS_SCOTCH | 1.000 | 1.000 | 1.000 | 0.000 |
| mel_baseline | 7.5IPS_MAXELL | 1.000 | 1.000 | 1.000 | 0.000 |
| mel_baseline | collage (both speeds) | 1.000 | 1.000 | 1.000 | 0.000 |
| mel_baseline | continuous (both speeds) | 1.000 | 1.000 | 1.000 | 0.000 |
| panns_cnn14 | 3.75IPS_SCOTCH | 0.523 | 0.621 | 0.261 | 0.216 |
| panns_cnn14 | 7.5IPS_MAXELL | 0.528 | 0.614 | 0.273 | 0.216 |
| panns_cnn14 | collage (both speeds) | 0.560 | 0.584 | 0.776 | 0.655 |
| panns_cnn14 | continuous (both speeds) | 0.508 | 0.691 | 0.017 | 0.000 |
| clap_music | 3.75IPS_SCOTCH | 0.955 | 0.992 | 0.977 | 0.068 |
| clap_music | 7.5IPS_MAXELL | 0.881 | 0.977 | 0.830 | 0.068 |
| clap_music | collage (both speeds) | 0.750 | 0.865 | 0.707 | 0.207 |
| clap_music | continuous (both speeds) | 1.000 | 1.000 | 1.000 | 0.000 |

## Clean songs (unprocessed MUSDB18; all true negatives)

Train rows use only the songs kept for the effects search, never seen by a detector.

| Model | Split | FPR [95% Wilson CI] | Mean P(tape) |
|---|---|---|---|
| mel_baseline | train | 0.138 [0.097, 0.194] | 0.156 |
| panns_cnn14 | train | 0.241 [0.186, 0.306] | 0.503 |
| clap_music | train | 0.026 [0.011, 0.059] | 0.024 |
| mel_baseline | test | 0.150 [0.107, 0.206] | 0.144 |
| panns_cnn14 | test | 0.155 [0.111, 0.212] | 0.488 |
| clap_music | test | 0.000 [0.000, 0.019] | 0.008 |

## CHOWTape vs. real tape (H1d)

| Model | Emulation | TPR CHOWTape | TPR Akai | Difference [95% CI] |
|---|---|---|---|---|
| mel_baseline | chowtape | 0.000 | 1.000 | -1.000 [-1.000, -1.000] |
| panns_cnn14 | chowtape | 0.239 | 0.267 | -0.028 [-0.376, 0.334] |
| clap_music | chowtape | 0.011 | 0.903 | -0.892 [-0.983, -0.763] |
| mel_baseline | chowtape_wowflutter | 0.000 | 1.000 | -1.000 [-1.000, -1.000] |
| panns_cnn14 | chowtape_wowflutter | 0.011 | 0.267 | -0.256 [-0.531, -0.028] |
| clap_music | chowtape_wowflutter | 0.011 | 0.903 | -0.892 [-0.983, -0.763] |

## Detector comparisons (family F1, Holm)

| Test | A | B | Diff | p (Holm) |
|---|---|---|---|---|
| delong | mel_baseline | panns_cnn14 | 0.382 | 0.000 |
| mcnemar | mel_baseline | panns_cnn14 | 167.000 | 0.000 |
| delong | mel_baseline | clap_music | 0.015 | 0.000 |
| mcnemar | mel_baseline | clap_music | 29.000 | 0.000 |
| delong | panns_cnn14 | clap_music | -0.367 | 0.000 |
| mcnemar | panns_cnn14 | clap_music | -138.000 | 0.000 |

## Are clean songs called tape darker? (`clap_music`)

5 of 395 unseen clean MUSDB18 excerpts are called tape. Spearman correlation of P(tape) with brightness, and medians for excerpts called tape vs. not (Mann-Whitney U, one-sided: called-tape excerpts are darker).

| Measure | Spearman rho (p) | Median, called tape | Median, called clean | p |
|---|---|---|---|---|
| 95% rolloff (Hz) | 0.031 (0.541) | 590.400 | 2173.800 | 0.003 |
| Energy above 8 kHz (dB) | 0.059 (0.242) | -43.515 | -23.767 | 0.003 |

Songs with the highest mean P(tape): Strand Of Oaks - Spacestation (0.25); Secret Mountains - High Horse (0.25); Helado Negro - Mitad Del Mundo (0.18); Giselle - Moss (0.18); Snowmine - Curfews (0.11); Punkdisco - Oral Hygiene (0.10); Raft Monk - Tiring (0.10); Lushlife - Toynbee Suite (0.09); AM Contra - Heart Peripheral (0.06); Georgia Wonder - Siren (0.05)

## Hypotheses

```json
{
  "H1a": {
    "balanced_accuracy": 1.0,
    "ci": [
      1.0,
      1.0
    ],
    "supported": true
  },
  "H1b": {
    "supported": false,
    "note": "the primary detector is the mel baseline"
  },
  "lofi_check": {
    "detector": "clap_music",
    "n": 395,
    "n_called_tape": 5,
    "rolloff_hz": {
      "spearman_rho": 0.030863708046431557,
      "spearman_p": 0.5407985993575275,
      "median_called_tape": 590.4,
      "median_called_clean": 2173.8,
      "mannwhitney_p_darker": 0.0031300730614218374
    },
    "hf_db": {
      "spearman_rho": 0.05901701588265876,
      "spearman_p": 0.24190319933966883,
      "median_called_tape": -43.51529747597291,
      "median_called_clean": -23.766754258751284,
      "mannwhitney_p_darker": 0.0027121438362763973
    },
    "top_songs": {
      "Strand Of Oaks - Spacestation": 0.24500000476837158,
      "Secret Mountains - High Horse": 0.24500000476837158,
      "Helado Negro - Mitad Del Mundo": 0.18199999630451202,
      "Giselle - Moss": 0.1770000010728836,
      "Snowmine - Curfews": 0.10599999874830246,
      "Punkdisco - Oral Hygiene": 0.10300000011920929,
      "Raft Monk - Tiring": 0.09700000286102295,
      "Lushlife - Toynbee Suite": 0.09200000017881393,
      "AM Contra - Heart Peripheral": 0.06300000101327896,
      "Georgia Wonder - Siren": 0.04800000041723251
    }
  },
  "H1c": {
    "fpr": 0.15,
    "ci": [
      0.10713593562241995,
      0.20605579284166659
    ],
    "supported": false
  },
  "H1d": {
    "chowtape": {
      "tpr_chowtape": 0.0,
      "tpr_akai": 1.0,
      "diff_ci": [
        -1.0,
        -1.0
      ],
      "p_holm": 0.0,
      "supported": true
    },
    "chowtape_wowflutter": {
      "tpr_chowtape": 0.0,
      "tpr_akai": 1.0,
      "diff_ci": [
        -1.0,
        -1.0
      ],
      "p_holm": 0.0,
      "supported": true
    }
  },
  "generalizes": {
    "test_roc_auc": 1.0,
    "val_roc_auc_ci": [
      0.9981104462607961,
      1.0
    ],
    "balanced_accuracy_ok": true,
    "within_val_ci": true
  }
}
```

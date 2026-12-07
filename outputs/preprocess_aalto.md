# Aalto preprocessing

## Pairs

| Pair | Source | Split | Lag ms | Corr | Drift ms | Clips | Silent windows | Status |
|---|---|---|---|---|---|---|---|---|
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH/test/3 | akai | test | 319.252 | 0.80 | 0.43 | 179 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH/train/0 | akai | train | 320.612 | 0.78 | 1.54 | 359 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH/train/1 | akai | train | 319.909 | 0.84 | 0.29 | 359 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH/val/2 | akai | val | 319.478 | 0.84 | 0.48 | 239 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL/test/3 | akai | test | 160.113 | 0.86 | 0.27 | 179 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL/train/0 | akai | train | 160.59 | 0.89 | 0.41 | 359 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL/train/1 | akai | train | 160.204 | 0.90 | 0.18 | 359 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL/val/2 | akai | val | 160.272 | 0.89 | 0.18 | 239 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE/test/235 | chowtape | test | 0.091 | 0.90 | 0.18 | 179 | 0 | ok |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER/test/235 | chowtape_wowflutter | test | 24.762 | 0.13 | 24.85 | 179 | 0 | kept unaligned (evaluation only): correlation 0.13 |

## Clips per source, split and label

| Source | Tape config | Split | Label | Clips | cv_groups |
|---|---|---|---|---|---|
| akai | 3.75IPS_SCOTCH | test | 1 | 179 | 15 |
| akai | 3.75IPS_SCOTCH | train | 1 | 718 | 60 |
| akai | 3.75IPS_SCOTCH | val | 1 | 239 | 20 |
| akai | 7.5IPS_MAXELL | test | 1 | 179 | 15 |
| akai | 7.5IPS_MAXELL | train | 1 | 718 | 60 |
| akai | 7.5IPS_MAXELL | val | 1 | 239 | 20 |
| akai_input | 3.75IPS_SCOTCH | test | 0 | 179 | 15 |
| akai_input | 3.75IPS_SCOTCH | train | 0 | 718 | 60 |
| akai_input | 3.75IPS_SCOTCH | val | 0 | 239 | 20 |
| akai_input | 7.5IPS_MAXELL | test | 0 | 179 | 15 |
| akai_input | 7.5IPS_MAXELL | train | 0 | 718 | 60 |
| akai_input | 7.5IPS_MAXELL | val | 0 | 239 | 20 |
| chowtape | CHOWTAPE | test | 1 | 179 | 15 |
| chowtape_wowflutter | CHOWTAPE_WOWFLUTTER | test | 1 | 179 | 15 |

Leakage tests passed: no `pair_id` or `content_group` appears in two splits.

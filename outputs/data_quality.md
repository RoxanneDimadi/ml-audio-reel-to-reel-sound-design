# Data quality report

**Status: PASS**

## Warnings (handled in preprocessing)

- 14 file(s) with >0.1% clipped samples
- 7 clean input(s) are reused in more than one pair (e.g. across tape speeds); content_group is used as the grouping unit so they never straddle splits
- NEAR-DUPLICATE CONTENT: 56 pair(s) of clean inputs in different splits hold the same music (correlation >= 0.5; splits train/val, val/train). Scores on those splits are not measured on new music. See near_duplicates.csv.

## Aalto class balance

| Kind | IPS | Split | Label | Files | Minutes |
|---|---|---|---|---|---|
| akai | 3.75 | test | clean | 1 | 15.0 |
| akai | 3.75 | test | tape | 1 | 15.0 |
| akai | 3.75 | train | clean | 2 | 60.0 |
| akai | 3.75 | train | tape | 2 | 60.0 |
| akai | 3.75 | val | clean | 1 | 20.0 |
| akai | 3.75 | val | tape | 1 | 20.0 |
| akai | 7.5 | test | clean | 1 | 15.0 |
| akai | 7.5 | test | tape | 1 | 15.0 |
| akai | 7.5 | train | clean | 2 | 60.0 |
| akai | 7.5 | train | tape | 2 | 60.0 |
| akai | 7.5 | val | clean | 1 | 20.0 |
| akai | 7.5 | val | tape | 1 | 20.0 |
| chowtape | nan | test | clean | 2 | 30.0 |
| chowtape | nan | test | tape | 2 | 30.0 |
| chowtape | nan | train | clean | 10 | 200.0 |
| chowtape | nan | train | tape | 10 | 200.0 |
| chowtape | nan | val | clean | 2 | 40.0 |
| chowtape | nan | val | tape | 2 | 40.0 |

## Aalto formats

| Subset | Role | SR | Channels | Format |
|---|---|---|---|---|
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH | input | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH | target | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL | input | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL | target | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | input | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | target | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | input | [44100] | [2] | ['FLOAT'] |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | target | [44100] | [2] | ['FLOAT'] |

## Clipped files (> 0.1% of samples at full scale)

| Subset | Split | Pair | Role | Clipped % |
|---|---|---|---|---|
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | test | 235 | input | 0.13 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | test | 235 | input | 0.13 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | train | 142 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | train | 142 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | train | 141 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | train | 141 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | train | 143 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | train | 143 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | train | 138 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | val | 140 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | val | 140 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | train | 138 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE | train | 139 | input | 0.11 |
| ReelToReel_Dataset_MiniPulse100_CHOWTAPE_WOWFLUTTER | train | 139 | input | 0.11 |

## MUSDB18

Songs: {'train': 100, 'test': 50}

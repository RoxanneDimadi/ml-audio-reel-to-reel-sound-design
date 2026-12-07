# RQ2: Optuna chain search

300 trials (TPE, seed 512) maximizing `clap_music`'s mean P(tape) on 24 fixed MUSDB18 train excerpts. Best value 0.911 (trial 187).

## Best chain

| Effect | Settings |
|---|---|
| low_bump | freq_hz = 66.4, gain_db = 4.8, q = 1.83 |
| high_shelf | freq_hz = 5.9e+03, gain_db = -3.04, q = 0.812 |
| lowpass | cutoff_hz = 5.42e+03 |
| saturation | drive_db = 23.5, asymmetry = 0.0773, mix = 0.953 |
| compressor | threshold_db = -24, ratio = 5.59, attack_ms = 2, release_ms = 93 |
| wow_flutter | wow_rate_hz = 0.333, wow_depth_ms = 0.26, flutter_rate_hz = 5, flutter_depth_ms = 0.0614 |
| hiss | level_dbfs = -61.1, tilt_db_per_oct = 1.68 |

## On all train excerpts

| Condition | Mean P(tape) | Fool rate (FPR) |
|---|---|---|
| unprocessed | 0.024 | 0.026 |
| best_chain | 0.861 | 0.918 |

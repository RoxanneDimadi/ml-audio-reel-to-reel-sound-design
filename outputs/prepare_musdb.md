# MUSDB18 excerpts

| Split | Songs | Excerpts |
|---|---|---|
| test | 50 | 200 |
| train | 100 | 395 |

4 non-overlapping 5.0 s excerpts per song, mixture RMS ≥ -35 dBFS, seed 512.
No song appears in both splits. MUSDB18 is never used to train a detector.

Songs with fewer excerpts than requested:

- train/Music Delta - Country2 (3 loud-enough windows)
- train/Music Delta - Hendrix (3 loud-enough windows)
- train/Music Delta - Reggae (3 loud-enough windows)
- train/Music Delta - Rock (2 loud-enough windows)

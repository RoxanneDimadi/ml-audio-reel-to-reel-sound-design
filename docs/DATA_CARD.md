# Data card (draft)

**Status:** draft. Composition is from `inspect` and `data-quality` on the Akai archive (step 3); CHOWTape and MUSDB18 figures are added when their downloads finish. Preprocessing is filled in step 4.

## Sources

| | Magnetic Tape Recorder Dataset v1.1.0 | MUSDB18-HQ |
|---|---|---|
| Publisher | Aalto University (Mikkonen, Wright, Moliner, Välimäki) | Rafii et al. (SigSep) |
| Link | https://zenodo.org/records/8085482 (DOI 10.5281/zenodo.8085482) | https://zenodo.org/records/3338373 |
| Archives | `neural-tape-audio_AKAI.tar` (11.5 GB, md5 `71d03a5339f3276223ec293effe0e161`), `neural-tape-audio_CHOWTAPE.tar` (9.5 GB, md5 `c7f13311ede24e0f1e9ff75e129d8c99`) | `musdb18hq.zip` (22.7 GB) |
| License | CC BY 4.0, attribution required | Non-commercial, educational use only; MedleyDB tracks CC BY-NC-SA 4.0 |
| Role | Detector training (train), selection (val), evaluation (test); CHOWTape emulation check | Effects search (100 train songs); fool test and listening stimuli (50 test songs) |

## Composition

**Akai (checked on disk):** two training subsets, `ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL` and `ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH`. Together they hold 8 long input/target recording pairs: per tape speed, 2 train, 1 validation and 1 test, each 15 to 30 minutes, about 4.3 hours in all. Files are stereo, 44.1 kHz, 32-bit float. No unpaired files, and the two classes are balanced (every input has its tape output). The archive also has 140 tape-hiss-only (`Silence_AKAI_*`) files, which are not used for training. `data-quality` passed.

Because there are so few recordings, each one is cut into contiguous 60-second blocks (`cv_group`) for cross-validation and bootstrap intervals, and the test results come from two recordings (one per tape speed).

*(CHOWTape and MUSDB18: to fill once downloaded.)*

## Labels (constructed ground truth)

- Label 1 ("tape") = the Akai 4000D output (`target_*.wav`) of a pair, or a CHOWTape emulation output (evaluation only).
- Label 0 ("clean") = the pair's input (`input_*.wav`) from the MiniPulse100 subsets: SignalTrain musical passages plus test signals.
- "Tape" therefore means "went through this one consumer Akai machine," not tape in general.
- Half of the MUSDB18 train songs are labeled clean (0) for detector training and validation; the other train songs (effects search) and all test songs are never used for training. In the fool test they are all true negatives.

## Preprocessing

`preprocess-aalto` (step 4): each target's fixed lag is measured by cross-correlation at 7 points in the recording on a 100 Hz–4 kHz band-passed copy (search up to 500 ms, min correlation 0.5; median used, drift reported; the Akai lag is about 161 ms); audio is made mono at 44.1 kHz; 5 s clips with 5 s hop; windows whose clean input is below −50 dBFS are dropped in both versions; every clip is loudness-normalized to −23 LUFS with a −1 dBFS peak guard. Clipped source files are kept (they are listed in `outputs/data_quality.md`), since clipping in the clean input reaches both versions. Splits are the dataset's own folders; both versions of a pair stay in one split (tested automatically). CHOWTape: only the test folder's targets are cut, one source per emulation (`chowtape`, `chowtape_wowflutter`).

`prepare-musdb`: 4 seeded, non-overlapping 5 s excerpts per song where the mixture RMS is at least −35 dBFS; no audio is copied, the manifest points into the original files.

## Known gaps

- **Validation is the same music as training.** The Akai train and val clean inputs are re-recordings of one source program (correlation about 0.91 between files), while the test input is different music (about 0.08), played at both tape speeds. So validation never measured new music, every detector scored about 1.000 there, and the validation thresholds did not transfer to the test piece. Found after the one-time test (DECISIONS 44); `data-quality` now flags such near-duplicates (`outputs/near_duplicates.csv`).

- The "tape" clips are short musical passages through one consumer machine, not complete commercial songs recorded on tape. Results describe this machine's sound.
- The dataset does not say exactly which SignalTrain passages went into the MiniPulse100 recordings. Duplicate content across pairs and speeds is checked by audio hash (`content_group`) in `data-quality`.
- Only two test recordings, so test results describe two recordings and are reported per tape speed.
- MUSDB18 is modern studio material; full songs are out of distribution for a detector trained on short Aalto passages.

## Ethical notes

- MUSDB18 songs belong to real artists. Processed full songs are not published or uploaded to third-party services; demos are short, credited clips.
- A chain that makes digital audio pass as tape could be misused to misrepresent a recording's origin. The detector is not forensic-grade, and this card and the model card say so.

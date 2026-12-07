# Data card

Composition is from `inspect` and `data-quality`.

## Sources

| | Magnetic Tape Recorder Dataset v1.1.0 | MUSDB18-HQ |
|---|---|---|
| Publisher | Aalto University (Mikkonen, Wright, Moliner, Välimäki) | Rafii et al. (SigSep) |
| Link | https://zenodo.org/records/8085482 (DOI 10.5281/zenodo.8085482) | https://zenodo.org/records/3338373 |
| Archives | `neural-tape-audio_AKAI.tar` (11.5 GB, md5 `71d03a5339f3276223ec293effe0e161`), `neural-tape-audio_CHOWTAPE.tar` (9.5 GB, md5 `c7f13311ede24e0f1e9ff75e129d8c99`) | `musdb18hq.zip` (22.7 GB) |
| License | CC BY 4.0, attribution required | Non-commercial, educational use only; MedleyDB tracks CC BY-NC-SA 4.0 |
| Role | Detector training (Train + Val folders), selection and evaluation (first and second halves of each part of the Test folder's new music); CHOWTape emulation check | Extra clean examples for the detectors (40 train songs, 10 more in validation); effects search (the other 50 train songs); fool test and listening stimuli (50 test songs) |

## Composition

**Akai (checked on disk):** two training subsets, `ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL` and `ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH`. Together they hold 8 long input/target recording pairs: per tape speed, 2 train, 1 validation and 1 test, each 15 to 30 minutes, about 4.3 hours in all. Files are stereo, 44.1 kHz, 32-bit float. No unpaired files, and the two classes are balanced (every input has its tape output). The archive also has 140 tape-hiss-only (`Silence_AKAI_*`) files, which are not used for training. `data-quality` passed.

Because there are so few recordings, each one is cut into contiguous 60-second blocks (`cv_group`) for cross-validation and bootstrap intervals. The Train and Val folders are one source program, so both are used for training; the Test folder's music (a collage part and a continuous part) is split in time, first halves for selection and second halves for the one-time test. Test results are reported per tape speed and per part.

**MUSDB18-HQ:** 100 train and 50 test songs, 4 excerpts of 5 s per song. Train songs are split by song: 40 detector training and 10 selection (clean examples), 50 for the effects search; test songs are for the fool test and listening stimuli only.

**Listening test clips:** 24 from MUSDB18-HQ test songs (8 clean, 8 through the Optuna chain, 8 through the CHOW Tape plugin) and 16 from the Akai test time ranges (8 tape outputs and 8 clean inputs, half at each tape speed). The Akai clips are instrumental passages, not songs with vocals, so source differences are part of what a listener hears.

## Labels (constructed ground truth)

- Label 1 ("tape") = the Akai 4000D output (`target_*.wav`) of a pair, or a CHOWTape emulation output (evaluation only).
- Label 0 ("clean") = the pair's input (`input_*.wav`) from the MiniPulse100 subsets: SignalTrain musical passages plus test signals.
- "Tape" therefore means "went through this one consumer Akai machine," not tape in general.
- Half of the MUSDB18 train songs are labeled clean (0) for detector training and validation; the other train songs (effects search) and all test songs are never used for training. In the fool test they are all true negatives.

## Preprocessing

`preprocess-aalto` (step 4): each target's fixed lag is measured by cross-correlation at 7 points in the recording on a 100 Hz–4 kHz band-passed copy (search up to 500 ms, min correlation 0.5; median used, drift reported; the Akai lag is about 161 ms); only the left channel is used (the right channel carries the dataset's sync pulses), at 44.1 kHz; 5 s clips with 5 s hop; windows whose clean input is below −50 dBFS are dropped in both versions; every clip is loudness-normalized to −23 LUFS with a −1 dBFS peak guard. Clipped source files are kept (they are listed in `outputs/data_quality.md`), since clipping in the clean input reaches both versions. Splits: Train + Val folders train the detectors; the Test folder's new music is cut in time into selection and test halves of each part, with clips that cross a cut dropped; both versions of a pair stay in one split (tested automatically). CHOWTape: only the Test folder's targets are cut, over the same selection and test time ranges, one source per emulation (`chowtape`, `chowtape_wowflutter`).

`prepare-musdb`: 4 seeded, non-overlapping 5 s excerpts per song where the mixture RMS is at least −35 dBFS; no audio is copied, the manifest points into the original files.

## Known gaps

- **One source program for training.** The Akai Train and Val clean inputs are re-recordings of one source program (correlation about 0.91 between files), so the original Val folder could not measure new music. Selection now uses the first half of the Test folder's new music instead, and `data-quality` flags such near-duplicates (`outputs/near_duplicates.csv`).

- The "tape" clips are short musical passages through one consumer machine, not complete commercial songs recorded on tape. Results describe this machine's sound.
- The dataset does not say exactly which SignalTrain passages went into the MiniPulse100 recordings. Duplicate content across pairs and speeds is checked by audio hash (`content_group`) in `data-quality`.
- Selection and test come from the same two new-music recordings (different halves in time), so results describe that music and are reported per tape speed and per part (collage, continuous).
- MUSDB18 is modern studio material; full songs are out of distribution for a detector trained on short Aalto passages.

## Ethical notes

- MUSDB18 songs belong to real artists. Processed full songs are not published or uploaded to third-party services; no MUSDB18 audio is committed.
- A chain that makes digital audio pass as tape could be misused to misrepresent a recording's origin. The detector is not forensic-grade, and this card and the model card say so.

# Data card (draft)

**Status:** skeleton written in build step 1. Composition and preprocessing sections are filled from `outputs/data_report.md` in step 3 (`inspect`) and step 4 (preprocessing). Values marked *(to verify)* come from the dataset documentation and have not been checked on disk yet.

## Sources

| | Magnetic Tape Recorder Dataset v1.1.0 | MUSDB18-HQ |
|---|---|---|
| Publisher | Aalto University (Mikkonen, Wright, Moliner, Välimäki) | Rafii et al. (SigSep) |
| Link | https://zenodo.org/records/8085482 (DOI 10.5281/zenodo.8085482) | https://zenodo.org/records/3338373 |
| Archives | `neural-tape-audio_AKAI.tar` (11.5 GB, md5 `71d03a5339f3276223ec293effe0e161`), `neural-tape-audio_CHOWTAPE.tar` (9.5 GB, md5 `c7f13311ede24e0f1e9ff75e129d8c99`) | `musdb18hq.zip` (22.7 GB) |
| License | CC BY 4.0, attribution required | Non-commercial, educational use only; MedleyDB tracks CC BY-NC-SA 4.0 |
| Role | Detector training (train), selection (val), evaluation (test); CHOWTape emulation check | Effects search (100 train songs); fool test and listening stimuli (50 test songs) |

## Composition

*(to fill in step 3 from `inspect`)*: subsets used, pairs per split, sample rates, channels, bit depth, durations (min / median / max / total), unpaired files, class balance, tape configurations (7.5 IPS Maxell, 3.75 IPS 1970s Scotch *(to verify)*).

## Labels (constructed ground truth)

- Label 1 ("tape") = the Akai 4000D output (`target_*.wav`) of a pair, or a CHOWTape emulation output (evaluation only).
- Label 0 ("clean") = the pair's input (`input_*.wav`), SignalTrain LA2A passages and test signals *(to verify)*.
- "Tape" therefore means "went through this one consumer Akai machine," not tape in general.
- MUSDB18 excerpts are never labeled for training; in the fool test they are all true negatives.

## Preprocessing

*(to fill in step 4)*: alignment by cross-correlation (max lag 50 ms, min correlation 0.5), resample to 44.1 kHz, mono, 5 s clips with 5 s hop, drop windows with input RMS < −50 dBFS (both versions together), loudness-normalize to −23 LUFS with a −1 dBFS peak guard. Splits are the dataset's own Train/Val/Test folders; both versions of a pair stay in one split (tested automatically).

## Known gaps

- The "tape" clips are short musical passages through one consumer machine, not complete commercial songs recorded on tape. Results describe this machine's sound.
- Exact sample rates and which SignalTrain clips went through the Akai are not fully documented *(to verify in step 3)*.
- MUSDB18 is modern studio material; full songs are out of distribution for a detector trained on short Aalto passages.

## Ethical notes

- MUSDB18 songs belong to real artists. Processed full songs are not published or uploaded to third-party services; demos are short, credited clips.
- A chain that makes digital audio pass as tape could be misused to misrepresent a recording's origin. The detector is not forensic-grade, and this card and the model card say so.

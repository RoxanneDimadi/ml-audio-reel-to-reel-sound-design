# Model card

Validation metrics are in `outputs/models/val_report.md`, test metrics with CIs in `outputs/rq1/rq1_report.md`, and everything together in `outputs/REPORT.md` once run.

**Training procedure:** all Akai Train + Val folder recordings (one source program, both tape speeds; left channel only) plus 160 clean excerpts from 40 MUSDB18 train songs: 1,914 tape and 2,074 clean clips. C tuned over 0.001 to 100 by GroupKFold on 60 s recording blocks (`cv_group`), log-loss scoring. Threshold by Youden's J on validation, then frozen. If validation ECE > 0.05, Platt scaling is fit on validation and both versions are reported. Embeddings are cached per model in `cache/embeddings/`.

## Model details

- **Type:** frozen pretrained audio embedding + L2-regularized logistic regression (`StandardScaler` → `LogisticRegression`, class-balanced).
- **Candidate embeddings:** average log-mel baseline (128 bands, mean + std); PANNs CNN14 (2048-d); LAION CLAP music checkpoint (512-d); AFx-Rep from ST-ITO (1024-d) was planned but did not load, so RQ1 compares the other three (ANALYSIS_PLAN section 8). Plus zero-shot CLAP (no training: compares each clip with text prompts such as "a song recorded on analog reel-to-reel tape"), reported as a reference point only and never used as the primary or second detector.
- **Selection:** on the first half of each part of the unseen Akai Test music plus 10 MUSDB18 train songs. Primary detector = best validation ROC AUC; second detector = best remaining pretrained embedder. The effects search (RQ2) and listening stimuli use the detector named by `search.detector` (CLAP music, which calls the fewest clean songs tape); the fool test also reports the other one.
- **Threshold:** Youden's J on validation, then frozen.

## Intended use

Research on what makes audio read as "tape" to a model: measuring detection accuracy (RQ1) and serving as a black-box score for searching studio-effect chains (RQ2).

## Out-of-scope uses

- **Forensic authentication** of recordings, or any claim that a recording is or is not "authentic analog."
- Gatekeeping or labeling commercial releases.
- Any audio outside the conditions below without new evaluation.

## Training data

Aalto Magnetic Tape Recorder Dataset v1.1.0, Akai subsets, Train and Val folders, plus 40 MUSDB18 train songs as extra clean examples (10 more in validation). MUSDB18 test songs and the songs used by the effects search are never used for training. See [DATA_CARD.md](DATA_CARD.md).

## Metrics

Test = second half of each part of the unseen Akai music, graded once (definitions in [METRICS.md](METRICS.md); full tables in `outputs/rq1/rq1_report.md`).

| Detector | Balanced acc. [95% CI] | ROC AUC [95% CI] | Clean MUSDB18 test songs called tape | CHOWTape caught |
|---|---|---|---|---|
| mel baseline (primary) | 1.000 [1.000, 1.000] | 1.000 | 15.0% | 0% |
| CLAP music (second, search detector) | 0.918 [0.826, 0.981] | 0.985 [0.940, 1.000] | 0.0% | about 1% |
| PANNs CNN14 | 0.526 [0.508, 0.554] | 0.618 [0.557, 0.711] | 15.5% | 1–24% |

CLAP by part: collage 0.750 balanced accuracy, continuous piece 1.000.

## Limitations

- Selection and test are different halves of the same two new-music recordings, so thresholds are tuned to that music; the collage half is harder (CLAP 0.750 balanced accuracy).
- Trained on one consumer tape machine and short passages; full songs are out of distribution.
- Optimizing effects against the detector can find blind spots that people do not hear (Carlini & Wagner, 2018); the listening test (RQ3) checks this.
- Loudness is normalized, so level cues are removed by design.

## Ethical considerations

The detector and the optimized chain could be misused to fake or gatekeep "analog" claims. Failure modes are reported alongside every result.

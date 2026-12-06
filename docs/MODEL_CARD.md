# Model card (draft)

**Status:** draft. Training (`embed`, `train-detectors`), the one-time test evaluation (`eval-baseline`), the RQ2 fool test and the report are implemented. Validation metrics are in `outputs/models/val_report.md`, test metrics with CIs in `outputs/rq1/rq1_report.md`, and everything together in `outputs/REPORT.md` once run.

**Training procedure:** Aalto train split, Akai clips only (1,436 clips: half clean input, half Akai output). C tuned over 0.001 to 100 by GroupKFold on 60 s recording blocks (`cv_group`), log-loss scoring. Threshold by Youden's J on validation, then frozen. If validation ECE > 0.05, Platt scaling is fit on validation and both versions are reported. Embeddings are cached per model in `cache/embeddings/`.

## Model details

- **Type:** frozen pretrained audio embedding + L2-regularized logistic regression (`StandardScaler` → `LogisticRegression`, class-balanced).
- **Candidate embeddings:** average log-mel baseline (128 bands, mean + std); PANNs CNN14 (2048-d); LAION CLAP music checkpoint (512-d); AFx-Rep from ST-ITO (1024-d), if it loads. Plus zero-shot CLAP (no training: compares each clip with text prompts such as "a song recorded on analog reel-to-reel tape"), reported as a reference point only and never used as the primary or second detector.
- **Selection:** primary detector = best validation ROC AUC; second detector = best remaining pretrained embedder.
- **Threshold:** Youden's J on validation, then frozen.

## Intended use

Research on what makes audio read as "tape" to a model: measuring detection accuracy (RQ1) and serving as a black-box score for searching studio-effect chains (RQ2).

## Out-of-scope uses

- **Forensic authentication** of recordings, or any claim that a recording is or is not "authentic analog."
- Gatekeeping or labeling commercial releases.
- Any audio outside the conditions below without new evaluation.

## Training data

Aalto Magnetic Tape Recorder Dataset v1.1.0, Akai subsets, train split only, plus 40 MUSDB18 train songs as extra clean examples (10 more in validation). MUSDB18 test songs and the songs used by the effects search are never used for training. See [DATA_CARD.md](DATA_CARD.md).

## Metrics

*(to fill)*: validation and test metrics from [METRICS.md](METRICS.md) with bootstrap 95% CIs; breakdown by tape speed; CHOWTape recall vs. Akai recall; FPR on unprocessed MUSDB18.

## Limitations

- Thresholds were chosen on validation audio that is the same music as the training audio, so they are tuned to familiar material. On the new test piece CLAP still ranks the tape copy above its clean input 96% of the time (ROC AUC 0.94), but at the validation cutoff it calls 40% of the clean input tape. The test piece is also darker (about 3 dB less energy above 8 kHz) than the training music.

- Trained on one consumer tape machine and short passages; full songs are out of distribution.
- Optimizing effects against the detector can find blind spots that people do not hear (Carlini & Wagner, 2018); the listening test (RQ3) checks this.
- Loudness is normalized, so level cues are removed by design.

## Ethical considerations

The detector and the optimized chain could be misused to fake or gatekeep "analog" claims. Failure modes are reported alongside every result.

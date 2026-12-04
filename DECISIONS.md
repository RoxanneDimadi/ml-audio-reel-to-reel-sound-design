# Decisions and deviations

Every place where the implementation differs from the build spec, or where the spec left a choice open, with the reason. Changes made after test data has been seen are marked **DEVIATION (post-test)**.

| # | Date | Phase | Decision | Reason |
|---|---|---|---|---|
| 1 | 2026-12-04 | P0 | Repository is `ml-audio-reel-to-reel-sound-design`; package and CLI stay `tapefool`. | Repo name chosen by Roxy; the spec names the package `tapefool`. |
| 2 | 2026-12-04 | P0 | Python 3.11 works with `laion-clap` 1.1.5, torch 2.15 and numpy 2.4; no fallback to 3.10 needed so far. | `uv sync` and `import laion_clap` succeed on 3.11. CLAP loading on real weights is verified in step 5. |
| 3 | 2026-12-04 | P0 | Added `torchvision` to the core dependencies. | `laion_clap` imports `torchvision.ops` but does not declare it. |
| 4 | 2026-12-04 | P0 | MLflow default URI is `sqlite:///mlruns/mlflow.db` with artifacts in `mlruns/artifacts`, not `file:./mlruns`. | MLflow 3.18 (resolved by uv) refuses the plain file store unless `MLFLOW_ALLOW_FILE_STORE=true`. SQLite keeps everything local in `mlruns/`. |
| 5 | 2026-12-04 | P0 | Added a `fetch-models` stage that downloads PANNs CNN14 and the CLAP music checkpoint to `cache/models/`, and pass explicit checkpoint paths to both loaders. | `panns_inference` shells out to `wget` (absent on Windows and stock macOS) and leaves a 0-byte file on failure. Our downloader is pure Python, resumable, and records SHA-256 in `cache/models/weights.json`. |
| 6 | 2026-12-04 | P0 | `env-check` reports a pretrained model whose weights are not downloaded yet as WARN (with the command to fix it), and any other load failure as FAIL (WARN if the embedder is `optional`). | Lets a fresh clone pass setup before the large downloads, while still naming the reason. |
| 7 | 2026-12-04 | P2 | MUSDB18-HQ archive md5 is read from the Zenodo records API at download time (`musdb.archive.md5: null` in config); configured Aalto md5s are cross-checked against the API too. | The spec gives md5s for the Aalto archives only. |
| 8 | 2026-12-04 | P4 | PANNs input-length handling: 5-second clips are **repeated** to 10 s (`embed.panns_pad_mode: repeat`). | PANNs was trained on 10 s clips; repeating keeps the signal statistics stationary, while zero-padding adds silence the model may read as a cue. Logged per run. |
| 9 | 2026-12-04 | P3 | Manifest `source` values are `akai_input` (label 0), `akai` (label 1) and `chowtape` (label 1). | The spec lists `akai|chowtape`; the clean inputs need their own source value so the schema can enforce label 0 exactly for clean clips. |
| 11 | 2026-12-04 | P2 | `download` checks free space for archives **plus** extracted audio (about 88 GB for all three archives, not the ~50 GB in the spec), refuses to start if it would not fit, and never deletes archives. `download.datasets` picks which archives to fetch. | The spec's 50 GB counts downloads only; tar/zip extraction roughly doubles it. Deleting data needs the owner's OK (spec rule 8). |
| 12 | 2026-12-04 | P2 | Dataset layout is discovered, not assumed: subsets by glob at any depth, split = the folder holding each WAV (Train/Val/Test in any case, `validation` → `val`), pairs matched by number in `input_<n>_.wav` / `target_<n>_.wav`. | Folder casing and nesting are open questions in the spec (section 12). |
| 13 | 2026-12-04 | P2 | Added a blocking `data-quality` stage between `download` and `preprocess-aalto` (Roxy's standing rule: data validation before any modeling). | Catches duplicates, missing/unpaired files, NaN/inf, format drift and class imbalance before training. |
| 14 | 2026-12-04 | P3 | The grouping unit is `content_group` (hash of the clean input audio), not `pair_id`, for the leakage test, GroupKFold and bootstrap. | The same SignalTrain passage may be recorded at both tape speeds; grouping by pair alone could put identical clean audio in train and test. |
| 15 | 2026-12-04 | P4 | Baselines `dummy_stratified` and `dummy_prior` are reported beside every detector score, in addition to `mel_baseline`. | Roxy's standing rule: compare every model with baselines and show class balance next to accuracy. |
| 16 | 2026-12-04 | P0 | `fetch-models` also downloads the AudioSet label CSV to `~/panns_data/class_labels_indices.csv`. | Found on Roxy's Windows laptop: `panns_inference` reads that fixed path at import time and shells out to `wget` to fetch it, which Windows lacks. |
| 17 | 2026-12-04 | P0 | CLAP weights are loaded by our own `load_clap_weights` (torch.load with `weights_only=False`, strip `module.`, ignore `position_ids`, fail on any other key mismatch) instead of `CLAP_Module.load_ckpt`. | Found on the laptop: our call passed `verbose=`, which 1.1.5 does not accept. `load_ckpt` also uses torch's `weights_only=True` default (torch ≥ 2.6) and strict loading, both of which break on this checkpoint with current libraries. |
| 18 | 2026-12-04 | P0 | Pinned `transformers<5` (resolves to 4.57.6). | laion-clap 1.1.5 was written for transformers 4.x; uv had picked 5.26. |
| 19 | 2026-12-04 | P6 | Pedalboard `Reverb` runs with `dry_level=1.0` (only `wet_level` is searched); wow/flutter modulation is zero-mean, so it adds no average latency; saturation removes residual DC after asymmetric clipping. | Keeps each effect from changing level or timing in ways the search could exploit instead of timbre (loudness is normalized afterwards anyway). |
| 20 | 2026-12-04 | P6 | Added named plugin presets (`plugins.presets`), a `plugin-info` stage, and an optional `plugin-search` stage; `fool-test` scores every available preset. Replaces the single `fooltest.chowtape_plugin_path/params`. | Roxy's request: pass songs through a plugin with tuned settings and see how the detectors score them. Tuning uses MUSDB18 train songs only; test songs are scored once. |
| 10 | 2026-12-04 | P0 | The config hash excludes `paths`, `tracking` and `device`. | The same experiment on another machine (different folders or GPU) should get the same hash and reuse caches. |

## Open questions to resolve (spec section 12)

- Aalto folder casing, sample rates, mono vs. stereo, and how tape configuration appears in subset names (step 3, `inspect`).
- Whether AFx-Rep weights download automatically via `load_param_model`, and the exact `get_param_embeds` signature (step 5). The current wrapper in `embed/afxrep.py` is unverified.
- CLAP input-length handling for 5-second clips (step 5).
- CHOWTape VST3 parameter names in the installed version (step 7).
- Whether the primary detector's FPR on unprocessed MUSDB18 is above 50%, or P(tape) is near zero for every song (step 6); flag prominently if so.

# Setup guide

This guide takes you from a fresh clone to a working environment, step by step, with the output to expect at each step. Every command is bash: use a terminal on Linux or macOS, or **Git Bash** on Windows.

## Four terms in one sentence each

- **mise** installs the exact tool versions this project needs (Python 3.11 and uv) and runs each pipeline stage as a task (`mise run <stage>`).
- **uv** is the Python package manager mise uses underneath: it creates `.venv/` and installs the packages pinned in `uv.lock`.
- **`.venv/`** is the project's private virtual environment; you never activate it by hand, because every `mise run` task uses it.
- **`.env`** holds settings for *your* machine (data folder, device, model paths); it is never committed, and `.env.example` is its template.

## Step 1: Install mise

```bash
curl https://mise.run | sh        # Linux and macOS
winget install jdx.mise           # Windows, from Git Bash
```

Then **open a new terminal** and check:

```bash
mise --version
```

Expected: `2026.x.y ...`.

## Step 2: Install Python and uv

Clone the repository and go into it:

```bash
git clone https://github.com/RoxanneDimadi/ml-audio-reel-to-reel-sound-design.git
cd ml-audio-reel-to-reel-sound-design
mise trust          # allow this folder's mise.toml (once)
mise install        # installs Python 3.11 and uv as pinned in mise.toml
```

Expected: mise reports `python@3.11...` and `uv@0.13...` installed (or already installed).

## Step 3: Set up the project

```bash
mise run setup
```

This runs four steps:
1. installs every package from `uv.lock` into `.venv/` (the first time downloads PyTorch and takes a few minutes);
2. copies `.env.example` to `.env` if you don't have one yet;
3. installs the git hooks (ruff and pytest run on every commit);
4. runs the environment check and prints a table.

Expected: the table ends with `All required checks passed.` Rows for PANNs and CLAP say WARN "weights not found" until step 5; that is fine.

Optional AFx-Rep embedder: `mise exec -- uv sync --extra afxrep` (installs ST-ITO from GitHub).

## Step 4: Review your `.env`

Open `.env` and check these values:

| Variable | What it is | Default |
|---|---|---|
| `DATA_DIR` | Where the ~44 GB of datasets go (about 90 GB with extraction). Point it at a big disk. | `data` |
| `CACHE_DIR` | Embeddings and model weights (a few GB) | `cache` |
| `OUTPUTS_DIR` | Results, figures, report | `outputs` |
| `TORCH_DEVICE` | `auto`, `cpu`, `cuda` or `mps` | `auto` |
| `CLAP_CHECKPOINT_PATH` | Where the LAION CLAP music checkpoint is saved | `./cache/models/…` |
| `CHOWTAPE_VST3_PATH` | Path to the CHOW Tape Model VST3 (free from chowdsp.com), if installed; blank skips it. On Windows use the binary inside the bundle: `C:/Program Files/Common Files/VST3/CHOWTapeModel.vst3/Contents/x86_64-win/CHOWTapeModel.vst3` (pedalboard cannot load the bundle folder itself) | blank |

**Optional: CHOW Tape plugin.** The fool test and the listening test score the free CHOW Tape Model plugin beside the Optuna chain. Download it from https://chowdsp.com/products.html#tape (or the releases of https://github.com/jatinchowdhury18/AnalogTapeModel), run the installer with VST3 ticked, keep the default location, and set `CHOWTAPE_VST3_PATH` as in the table above. Install it before `fool-test` and `listening-kit` (step 6); `plugin-info` should then list its 54 parameters. Without it, `fool-test` reports the preset as unavailable and the listening kit uses the dataset's CHOWTape recordings instead.

The CLI reads `.env` itself. Variables you export in your shell take precedence over `.env`, and `.env` over `configs/default.yaml`.

## Step 5: Download model weights and re-check

```bash
mise run fetch-models     # PANNs CNN14 (~330 MB), its label file, CLAP music (~2.3 GB)
mise run env-check
```

Expected: every row PASS except optional ones (AFx-Rep not installed, blank `CHOWTAPE_VST3_PATH`), which say WARN with the reason.

## Step 6: Run the pipeline

```bash
mise run download            # datasets: resumes after drops, checks md5, unpacks
mise run inspect             # data report
mise run data-quality        # blocking quality gate before any modeling
mise run preprocess-aalto    # align, cut 5 s clips, loudness-match
mise run prepare-musdb       # pick song excerpts
mise run embed               # pretrained-model embeddings (30-60 min on CPU)
mise run train-detectors     # train, tune and select the tape detectors
mise run eval-baseline       # RQ1: grade once on the test recordings
mise run random-chains       # RQ2: random effect chains + SHAP
mise run optuna-search       # RQ2: search for the best chain
mise run ablation            # RQ2: which effects matter
mise run plugin-info         # optional: plugin preset parameters
mise run plugin-search       # optional: tune a plugin's own knobs
mise run fool-test           # RQ2: best chain and presets on 50 unseen songs
mise run listening-kit       # RQ3: build the clips; then listen and label them
mise run listening-analyze   # RQ3: score your labels
mise run report              # outputs/REPORT.md
```

`mise run all` does all of them in order, and `mise tasks` lists them. Which stages are built so far is in the main [README](../README.md#run-the-project-end-to-end).

Test run (every stage on a small slice: 1 recording per split capped at 2 minutes, 3 train and 6 test songs, a few trials; about 15 minutes on CPU once all stages exist):

```bash
mise run test-run
```

Expect a few scikit-learn "Scoring failed" warnings from train-detectors: with so few clips some cross-validation folds hold one class. They are harmless.

`mise run test` is different: it runs the unit tests. Extra arguments go to the stage, e.g. `mise run all --config configs/test_run.yaml`.

## GPU notes

- **Linux:** the PyPI `torch` wheels include CUDA. Leave `TORCH_DEVICE=auto` or set `cuda`.
- **macOS (Apple silicon):** PyTorch uses MPS; `auto` picks it.
- **Windows:** PyPI `torch` is CPU-only. For an NVIDIA GPU, add this to `pyproject.toml`, then run `mise exec -- uv lock` and `mise run setup`:

  ```toml
  [tool.uv.sources]
  torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'win32'" }]
  torchaudio = [{ index = "pytorch-cu126", marker = "sys_platform == 'win32'" }]

  [[tool.uv.index]]
  name = "pytorch-cu126"
  url = "https://download.pytorch.org/whl/cu126"
  explicit = true
  ```

A GPU only speeds up embedding; everything works on CPU, and the defaults are CPU-safe.

## Without mise

Everything works with uv alone. Every mise task is just `uv run tapefool <stage>` (see `mise.toml`). Install uv first (`curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal), and then:

```bash
git clone https://github.com/RoxanneDimadi/ml-audio-reel-to-reel-sound-design.git
cd ml-audio-reel-to-reel-sound-design
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"   # same Python location mise uses
bash setup/setup.sh                              # Python 3.11, packages, .env, git hooks, env check
uv run tapefool fetch-models
uv run tapefool download
uv run tapefool inspect
uv run tapefool data-quality
uv run tapefool preprocess-aalto
uv run tapefool prepare-musdb
uv run tapefool embed
uv run tapefool train-detectors
uv run tapefool eval-baseline
uv run tapefool random-chains
uv run tapefool optuna-search
uv run tapefool ablation
uv run tapefool plugin-info          # optional: CHOW Tape / other plugin presets
uv run tapefool plugin-search        # optional
uv run tapefool fool-test
uv run tapefool listening-kit        # then listen and label the clips in listening_kit/
uv run tapefool listening-analyze
uv run tapefool report
```

Shortcuts: `uv run tapefool all` runs every stage in order; `uv run tapefool all --config configs/test_run.yaml` is the quick test run; `uv run pytest` runs the unit tests. Each stage checks its inputs and names the stage to run first if something is missing.

## Full run order

The table in the main [README](../README.md#run-the-project-end-to-end) lists every step with its mise and plain commands and which ones are built so far.

## Common errors

| Symptom | Fix |
|---|---|
| `mise: command not found` right after installing | Open a new terminal. In Git Bash, if it still isn't found, run `export PATH="$LOCALAPPDATA/Microsoft/WinGet/Links:$PATH"` and add that line to `~/.bashrc`. |
| `mise.toml is not trusted` | Run `mise trust` in the repository folder. |
| `No Python at '...AppData\Roaming\uv\python\...'` | `.venv` points at a Python that was moved or never installed for this terminal. Run `deactivate` if a prompt prefix like `(tapefool)` shows, then `rm -rf .venv && mise run setup`. The project keeps uv's Python in `.uv-python/` so this does not recur. |
| `laion-clap` fails to install or import on Python 3.11 | Set `python = "3.10"` in `mise.toml` and `.python-version`, then run `mise install && mise run setup`. |
| CUDA not detected (`Torch device: cpu`) | Linux: check `nvidia-smi` and your driver. Windows: add the CUDA index above. Or set `TORCH_DEVICE=cpu`; everything still works. |
| PANNs or CLAP "weights not found" | Run `mise run fetch-models`. An interrupted download resumes when you run it again. |
| `Config value … needs environment variable` | A `${VAR}` in the YAML has no value; add it to `.env`. |
| `Stage '…' is missing inputs` | Run the stage the message names first. |
| Download slow or dropping | It reconnects and resumes on its own; if it stops after 50 tries, run `mise run download` again. |
| Low free disk warning | Point `DATA_DIR` at a disk with about 90 GB free, or set `download.datasets: [aalto_akai]` in the config to start with the Akai archive only. |

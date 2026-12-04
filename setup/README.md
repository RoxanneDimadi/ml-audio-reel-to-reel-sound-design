# Setup guide

This guide takes you from a fresh clone to a working environment, step by step. The one-shot scripts (`setup.sh`, `setup.ps1`) do the same steps; read this if a script fails or you want to know what each step does.

## Four terms in one sentence each

- **uv** is a fast Python package and project manager; it installs Python, creates the virtual environment and installs packages.
- **`.venv/`** is the project's private virtual environment that uv creates and manages; you never activate it by hand, because `uv run …` uses it automatically.
- **`uv.lock`** pins the exact version of every package so everyone gets the same environment; it is committed, and `uv sync` follows it.
- **`.env`** holds settings for *your* machine (data folder, device, model paths); it is not a virtual environment, it is never committed, and `.env.example` is its template.

## Step 1: Install uv

Check whether you already have it:

```bash
uv --version
```

Expected output: `uv 0.x.y`. If the command is not found, install it:

- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

Then **open a new terminal** so `uv` is on your PATH.

## Step 2: Install Python and the packages

From the repository root:

```bash
uv python install        # installs the version in .python-version (3.11)
uv sync                  # creates .venv/ and installs everything in uv.lock
```

Expected: a list of installed packages ending without errors. The first sync downloads PyTorch and takes a few minutes.

Optional AFx-Rep embedder: `uv sync --extra afxrep` (installs ST-ITO from GitHub).

### GPU notes

- **Linux:** the PyPI `torch` wheels already include CUDA. Set `TORCH_DEVICE=cuda` (or leave `auto`).
- **macOS (Apple silicon):** PyTorch uses MPS; `auto` picks it.
- **Windows:** PyPI `torch` is CPU-only. For an NVIDIA GPU, add this to `pyproject.toml`, then run `uv lock && uv sync`:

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

## Step 3: Create your `.env`

```bash
cp .env.example .env     # Windows: Copy-Item .env.example .env
```

Review these values:

| Variable | What it is | Default |
|---|---|---|
| `DATA_DIR` | Where the ~44 GB of datasets go. Point it at a big disk. | `data` |
| `CACHE_DIR` | Embeddings and model weights (a few GB) | `cache` |
| `OUTPUTS_DIR` | Results, figures, report | `outputs` |
| `TORCH_DEVICE` | `auto`, `cpu`, `cuda` or `mps` | `auto` |
| `CLAP_CHECKPOINT_PATH` | Where the LAION CLAP music checkpoint is saved | `./cache/models/…` |
| `CHOWTAPE_VST3_PATH` | Path to the CHOW Tape Model VST3, if installed; blank skips the plugin test | blank |

Two ways to load `.env`, both supported:

- `uv run --env-file .env tapefool <stage>` (uv loads the file; variables already exported in your shell win).
- `uv run tapefool <stage>` also works, because the CLI calls `load_dotenv()` at startup without overriding your shell.

## Step 4: Install the pre-commit hooks

```bash
uv run pre-commit install
```

Expected: `pre-commit installed at .git/hooks/pre-commit`. From now on, ruff and pytest run on every commit.

## Step 5: Download model weights and check the environment

```bash
uv run --env-file .env tapefool fetch-models        # PANNs CNN14 (~330 MB) + CLAP music (~2.3 GB)
uv run --env-file .env python setup/check_env.py
```

Expected: a table with one row per check. `PASS` is good, `WARN` is fine to continue (for example AFx-Rep not installed, or a blank `CHOWTAPE_VST3_PATH`), `FAIL` needs fixing. Each embedder is loaded and run on a 1-second dummy clip; one that cannot load says why. Add `--no-models` for a fast check that skips the pretrained models.

## Step 6: Run the pipeline

```bash
uv run --env-file .env tapefool download     # next step: fetch and verify the datasets
uv run tapefool list                         # every stage, with its phase
```

Smoke test (small sizes, about 15 minutes on CPU once all stages exist):

```bash
uv run --env-file .env tapefool all --config configs/smoke.yaml
```

## Common errors

| Symptom | Fix |
|---|---|
| `uv: command not found` right after installing | Open a new terminal (the installer updates PATH for new shells only). |
| `laion-clap` fails to install or import on Python 3.11 | Set `.python-version` to `3.10`, run `uv python install && uv sync`, and note it in `DECISIONS.md`. |
| `No module named 'torchvision'` from laion_clap | Run `uv sync`; torchvision is listed because laion-clap needs it but does not declare it. |
| CUDA not detected (`Torch device: cpu`) | Linux: check `nvidia-smi` and your driver. Windows: add the CUDA index above. Or set `TORCH_DEVICE=cpu`; everything still works. |
| PANNs or CLAP "weights not found" | Run `tapefool fetch-models`. If the download was interrupted, run it again; it resumes. |
| `Config value … needs environment variable` | A `${VAR}` in the YAML has no value; add it to `.env`. |
| `Stage '…' is missing inputs` | Run the stage the message names first. |
| Low free disk warning | Point `DATA_DIR` at a disk with about 50 GB free, or start with the Akai archive and fewer MUSDB18 songs (`musdb.max_songs_*`). |

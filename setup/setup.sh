#!/usr/bin/env bash
# One-shot setup with uv only (the main route is mise; see setup/README.md).
# Runs in bash on Linux, macOS and Windows (Git Bash). Usage: bash setup/setup.sh [--with-afxrep]
set -euo pipefail
cd "$(dirname "$0")/.."

EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --with-afxrep) EXTRA_ARGS+=(--extra afxrep) ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

# Same Python location as mise.toml: inside the project, so .venv works from any terminal.
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.uv-python}"

echo "==> 1/6 Checking for uv"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it with:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "then open a new terminal and run bash setup/setup.sh again."
  exit 1
fi
uv --version

echo "==> 2/6 Installing Python (from .python-version) and dependencies"
uv python install
uv sync "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo "==> 3/6 Creating .env"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Review DATA_DIR, CACHE_DIR, TORCH_DEVICE and CHOWTAPE_VST3_PATH."
else
  echo ".env already exists; leaving it unchanged."
fi

echo "==> 4/6 Installing pre-commit hooks"
if [ -d .git ]; then
  uv run pre-commit install
else
  echo "Not a git checkout; skipping pre-commit install."
fi

echo "==> 5/6 Checking the environment"
uv run python setup/check_env.py || {
  echo "Some checks failed. See setup/README.md, 'Common errors'."
  exit 1
}

echo "==> 6/6 Done. Next steps:"
echo "  uv run tapefool fetch-models   # PANNs + CLAP weights (~2.7 GB)"
echo "  uv run tapefool download"

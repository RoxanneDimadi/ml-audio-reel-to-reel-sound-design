# One-shot setup with uv only (the main route is mise; see setup/README.md).
# One-shot setup for Windows PowerShell. Usage: .\setup\setup.ps1 [-WithAfxrep]
param([switch]$WithAfxrep)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "==> 1/6 Checking for uv"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. Install it with:"
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host "then open a new terminal and run .\setup\setup.ps1 again."
    exit 1
}
uv --version

Write-Host "==> 2/6 Installing Python (from .python-version) and dependencies"
uv python install
if ($WithAfxrep) { uv sync --extra afxrep } else { uv sync }
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> 3/6 Creating .env"
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example. Review DATA_DIR, CACHE_DIR, TORCH_DEVICE and CHOWTAPE_VST3_PATH."
} else {
    Write-Host ".env already exists; leaving it unchanged."
}

Write-Host "==> 4/6 Installing pre-commit hooks"
if (Test-Path .git) { uv run pre-commit install } else { Write-Host "Not a git checkout; skipping." }

Write-Host "==> 5/6 Checking the environment"
uv run --env-file .env python setup/check_env.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Some checks failed. See setup/README.md, 'Common errors'."
    exit 1
}

Write-Host "==> 6/6 Done. Next steps:"
Write-Host "  uv run --env-file .env tapefool fetch-models   # PANNs + CLAP weights (~2.6 GB), then re-run setup/check_env.py"
Write-Host "  uv run --env-file .env tapefool download"

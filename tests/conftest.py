from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Unset project env vars and run from an empty temp dir (no .env)."""
    for var in ("TAPEFOOL_CONFIG", "DATA_DIR", "CACHE_DIR", "OUTPUTS_DIR", "TORCH_DEVICE",
                "MLFLOW_TRACKING_URI", "CLAP_CHECKPOINT_PATH", "CHOWTAPE_VST3_PATH"):  # fmt: skip
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path

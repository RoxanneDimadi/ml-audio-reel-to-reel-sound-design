"""Provenance: seeds, git commit, package versions and ``run_info.json`` for every output folder."""

from __future__ import annotations

import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from tapefool.config import Config

TRACKED_PACKAGES = (
    "numpy", "scipy", "pandas", "scikit-learn", "xgboost", "shap", "statsmodels", "optuna",
    "pedalboard", "librosa", "pyloudnorm", "torch", "torchaudio", "panns-inference",
    "laion-clap", "mlflow", "pandera",
)  # fmt: skip


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and (if installed) torch; return a fresh NumPy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
    return np.random.default_rng(seed)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def resolve_device(requested: str) -> str:
    """Map ``auto`` to cuda, mps or cpu depending on what is available."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


def run_info(cfg: Config, stage: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "stage": stage,
        "config_path": str(getattr(cfg, "source", "")),
        "config_hash": cfg.hash,
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "device": resolve_device(str(cfg.get("device", "auto"))),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        **(extra or {}),
    }


def write_run_info(
    out_dir: str | Path, cfg: Config, stage: str, extra: dict[str, Any] | None = None
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_info.json"
    path.write_text(
        json.dumps(run_info(cfg, stage, extra), indent=2, default=str), encoding="utf-8"
    )
    return path

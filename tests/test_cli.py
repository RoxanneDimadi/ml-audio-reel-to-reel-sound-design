from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tapefool.cli import main
from tapefool.config import load_config
from tapefool.embed.base import WeightsMissing, build_embedder
from tapefool.provenance import write_run_info
from tapefool.stages import PIPELINE_ORDER, STAGE_BY_NAME, StageInputError


def test_list_runs() -> None:
    assert main(["list"]) == 0


def test_every_stage_target_imports() -> None:
    for stage in STAGE_BY_NAME.values():
        assert callable(stage.load()), stage.name


def test_pipeline_order_starts_with_models_and_download() -> None:
    assert PIPELINE_ORDER[:2] == ["fetch-models", "download"]
    assert PIPELINE_ORDER[-1] == "report"


def test_missing_inputs_name_the_producer(clean_env: Path, repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    with pytest.raises(StageInputError, match="tapefool train-detectors"):
        STAGE_BY_NAME["eval-baseline"].check_inputs(cfg)


def test_missing_inputs_exit_code(clean_env: Path, repo_root: Path) -> None:
    assert main(["inspect", "--config", str(repo_root / "configs/default.yaml")]) == 2


def test_run_info_written(clean_env: Path, repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    path = write_run_info(clean_env / "outputs/x", cfg, "test")
    text = path.read_text()
    for key in ("config_hash", "git_commit", "timestamp_utc", "seed", "packages", "device"):
        assert key in text


def test_mel_baseline_embeds(clean_env: Path, repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    emb = build_embedder(cfg.embedder("mel_baseline"))
    x = np.random.default_rng(0).standard_normal((3, 44100)).astype(np.float32) * 0.1
    out = emb.embed(x, 44100)
    assert out.shape == (3, emb.dim) and np.isfinite(out).all()


def test_pretrained_without_weights_reports_reason(clean_env: Path, repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    for name in ("panns_cnn14", "clap_music"):
        with pytest.raises(WeightsMissing, match="fetch-models"):
            build_embedder(cfg.embedder(name))


def test_mlflow_run_logs(clean_env: Path, repo_root: Path) -> None:
    import mlflow

    from tapefool.tracking import log_metrics, log_params, mlflow_run

    cfg = load_config(repo_root / "configs/smoke.yaml", env_file=None)
    with mlflow_run(cfg, "unit-test") as run:
        log_params({"detector": {"C": 1.0}})
        log_metrics({"roc_auc": 0.9, "nan_is_dropped": float("nan")})
    got = mlflow.get_run(run.info.run_id)
    assert got.data.metrics == {"roc_auc": 0.9}
    assert got.data.tags["config_hash"] == cfg.hash
    assert got.data.params["detector.C"] == "1.0"

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tapefool.cli import main
from tapefool.config import load_config
from tapefool.embed.base import WeightsMissingError, build_embedder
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
        with pytest.raises(WeightsMissingError, match="fetch-models"):
            build_embedder(cfg.embedder(name))


def test_mlflow_run_logs(clean_env: Path, repo_root: Path) -> None:
    import mlflow

    from tapefool.tracking import log_metrics, log_params, mlflow_run

    cfg = load_config(repo_root / "configs/test_run.yaml", env_file=None)
    with mlflow_run(cfg, "unit-test") as run:
        log_params({"detector": {"C": 1.0}})
        log_metrics({"roc_auc": 0.9, "nan_is_dropped": float("nan")})
    got = mlflow.get_run(run.info.run_id)
    assert got.data.metrics == {"roc_auc": 0.9}
    assert got.data.tags["config_hash"] == cfg.hash
    assert got.data.params["detector.C"] == "1.0"


def test_clap_weight_loader_handles_prefix_and_position_ids(tmp_path: Path) -> None:
    import types

    import torch

    from tapefool.embed.clap import load_clap_weights

    net = torch.nn.Linear(3, 2)
    state = {f"module.{k}": torch.ones_like(v) for k, v in net.state_dict().items()}
    state["module.text_branch.embeddings.position_ids"] = torch.arange(5)
    ckpt = tmp_path / "clap.pt"
    torch.save({"epoch": 15, "state_dict": state, "args": types.SimpleNamespace(a=1)}, ckpt)
    wrapper = types.SimpleNamespace(model=net)
    load_clap_weights(wrapper, ckpt)
    assert torch.all(net.weight == 1)

    bad = {"module.other.weight": torch.ones(1)}
    torch.save({"state_dict": bad}, ckpt)
    with pytest.raises(RuntimeError, match="does not match"):
        load_clap_weights(wrapper, ckpt)


def test_fetch_models_targets_include_panns_labels(clean_env: Path, repo_root: Path) -> None:
    from tapefool.models import weight_targets

    names = [n for n, _, _ in weight_targets(load_config(repo_root / "configs/default.yaml"))]
    assert names == ["panns_cnn14", "panns_cnn14_labels", "clap_music"]


def test_env_check_survives_embedder_crash(
    clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tapefool import envcheck

    def boom(spec, device="cpu", **kw):
        raise TypeError("unexpected keyword argument 'use_tensor'")

    monkeypatch.setattr("tapefool.embed.base.build_embedder", boom)
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    checks = envcheck.check_embedders(cfg, load_models=True)
    assert len(checks) == len(cfg["embedders"])
    assert all("use_tensor" in c.detail for c in checks)


def test_mise_tasks_cover_every_stage(repo_root: Path) -> None:
    import tomllib

    tasks = tomllib.loads((repo_root / "mise.toml").read_text())["tasks"]
    for name in STAGE_BY_NAME:
        assert tasks[name]["run"] == f"uv run tapefool {name}", name


def test_laion_clap_import_ignores_cli_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    # laion_clap parses sys.argv at import time; under `tapefool embed` that exited the run.
    import importlib.util
    import sys

    if importlib.util.find_spec("laion_clap") is None:
        pytest.skip("laion_clap not installed")

    from tapefool.embed.clap import import_laion_clap

    for mod in [m for m in sys.modules if m == "laion_clap" or m.startswith("laion_clap.")]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setattr(sys, "argv", ["tapefool", "embed"])
    assert hasattr(import_laion_clap(), "CLAP_Module")
    assert sys.argv == ["tapefool", "embed"]


def test_cli_output_survives_cp1252_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    # prepare-musdb printed "≥" into a cp1252 log file on Windows and crashed after its work.
    import io
    import sys

    from tapefool.cli import tolerate_unencodable_output

    buf = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buf, encoding="cp1252", newline="\n"))
    tolerate_unencodable_output()
    print("RMS ≥ -35 dBFS")
    sys.stdout.flush()
    assert buf.getvalue() == b"RMS ? -35 dBFS\n"

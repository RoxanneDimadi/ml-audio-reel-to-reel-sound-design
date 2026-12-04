"""MLflow helpers: every run logs params, metrics, config hash, git commit and artifacts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tapefool.config import Config
from tapefool.provenance import git_commit


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


@contextmanager
def mlflow_run(cfg: Config, stage: str, run_name: str | None = None, **tags: str) -> Iterator[Any]:
    """Start an MLflow run tagged with stage, config hash and git commit."""
    import mlflow

    uri = str(cfg.get_path("tracking.mlflow_uri"))
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    name = cfg.get_path("tracking.experiment")
    if mlflow.get_experiment_by_name(name) is None:
        root = Path(cfg.get_path("tracking.artifact_root", "mlruns/artifacts")).resolve()
        mlflow.create_experiment(name, artifact_location=root.as_uri())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=run_name or stage) as run:
        mlflow.set_tags(
            {"stage": stage, "config_hash": cfg.hash, "git_commit": git_commit(), **tags}
        )
        mlflow.log_param("config_path", str(getattr(cfg, "source", "")))
        yield run


def log_params(params: Mapping[str, Any]) -> None:
    import mlflow

    flat = {k: str(v)[:500] for k, v in _flatten(params).items()}
    mlflow.log_params(flat)


def log_metrics(metrics: Mapping[str, float], step: int | None = None) -> None:
    import mlflow

    clean = {k: float(v) for k, v in metrics.items() if v is not None and v == v}
    mlflow.log_metrics(clean, step=step)

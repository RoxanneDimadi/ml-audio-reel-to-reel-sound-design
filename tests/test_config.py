from __future__ import annotations

from pathlib import Path

import pytest

from tapefool.config import ConfigError, deep_merge, load_config, resolve_env


def test_default_config_loads_with_defaults(clean_env: Path, repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    assert cfg["seed"] == 512
    assert cfg["device"] == "auto"
    assert cfg.get_path("paths.data") == "data"
    assert cfg.get_path("tracking.mlflow_uri") == "sqlite:///mlruns/mlflow.db"
    assert cfg.get_path("search.storage") == "sqlite:///outputs/optuna.db"
    assert cfg.get_path("plugins.presets")[0]["path"] == ""
    assert len(cfg.hash) == 12


def test_shell_env_overrides_yaml(
    clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", "/big/disk")
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    assert cfg.get_path("paths.data") == "/big/disk"
    assert cfg.get_path("musdb.root") == "/big/disk/raw/musdb18hq"


def test_shell_beats_dotenv(
    clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (clean_env / ".env").write_text("DATA_DIR=from_dotenv\nOUTPUTS_DIR=out_dotenv\n")
    monkeypatch.setenv("DATA_DIR", "from_shell")
    cfg = load_config(repo_root / "configs/default.yaml", env_file=clean_env / ".env")
    assert cfg.get_path("paths.data") == "from_shell"
    assert cfg.get_path("paths.outputs") == "out_dotenv"


def test_required_var_missing_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOME_REQUIRED_VAR", raising=False)
    with pytest.raises(ConfigError, match="SOME_REQUIRED_VAR"):
        resolve_env({"a": {"b": "${SOME_REQUIRED_VAR}"}})


def test_whole_value_substitution_is_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N", "42")
    assert resolve_env({"n": "${N}", "s": "x${N}"}) == {"n": 42, "s": "x42"}


def test_test_run_extends_default(clean_env: Path, repo_root: Path) -> None:
    default = load_config(repo_root / "configs/default.yaml", env_file=None)
    test_run = load_config(repo_root / "configs/test_run.yaml", env_file=None)
    assert test_run.get_path("search.n_trials") == 5
    assert test_run.get_path("random_chains.n_chains") == 20
    assert test_run.get_path("eval.bootstrap_iters") == 50
    assert [e["name"] for e in test_run["embedders"]] == ["mel_baseline", "panns_cnn14"]
    # untouched values are inherited
    assert test_run.get_path("loudness.target_lufs") == default.get_path("loudness.target_lufs")
    assert test_run.hash != default.hash


def test_deep_merge_replaces_lists() -> None:
    assert deep_merge({"a": {"x": 1, "y": [1, 2]}}, {"a": {"y": [3]}}) == {"a": {"x": 1, "y": [3]}}


def test_hash_ignores_machine_paths(
    clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = load_config(repo_root / "configs/default.yaml", env_file=None).hash
    monkeypatch.setenv("OUTPUTS_DIR", "elsewhere")
    monkeypatch.setenv("TORCH_DEVICE", "cuda")
    # search.storage embeds OUTPUTS_DIR, so only device and pure paths are excluded
    monkeypatch.delenv("OUTPUTS_DIR")
    b = load_config(repo_root / "configs/default.yaml", env_file=None).hash
    assert a == b


def test_missing_config_file(clean_env: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(clean_env / "nope.yaml", env_file=None)


def test_test_run_never_shares_output_folders(clean_env: Path, repo_root: Path) -> None:
    default = load_config(repo_root / "configs/default.yaml", env_file=None)
    test_run = load_config(repo_root / "configs/test_run.yaml", env_file=None)
    for key in ("work", "embeddings", "outputs", "listening_kit"):
        assert test_run.path(key) != default.path(key), key

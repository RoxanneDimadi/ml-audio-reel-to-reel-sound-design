"""Environment check: Python, packages, device, embedders, folders, disk space, .env values."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from tapefool.config import Config
from tapefool.provenance import package_versions, resolve_device

REQUIRED_PYTHON = ((3, 10), (3, 12))  # [min, max)
DISK_NEEDED_GB = 50


@dataclass
class Check:
    name: str
    status: str  # PASS | WARN | FAIL | SKIP
    detail: str


def check_python() -> Check:
    v = sys.version_info[:2]
    ok = REQUIRED_PYTHON[0] <= v < REQUIRED_PYTHON[1]
    return Check("Python", "PASS" if ok else "FAIL", f"{sys.version.split()[0]} (need 3.10-3.11)")


def check_packages() -> list[Check]:
    out = []
    for name, ver in package_versions().items():
        out.append(Check(f"package {name}", "FAIL" if ver == "not installed" else "PASS", ver))
    return out


def check_device(cfg: Config) -> Check:
    requested = str(cfg.get("device", "auto"))
    device = resolve_device(requested)
    return Check("Torch device", "PASS", f"{device} (requested {requested})")


def check_embedders(cfg: Config, load_models: bool) -> list[Check]:
    from tapefool.embed.base import EmbedderUnavailableError, WeightsMissingError, build_embedder

    out = []
    device = resolve_device(str(cfg.get("device", "auto")))
    sr = int(cfg.get_path("audio.base_sr"))
    dummy = (0.1 * np.random.default_rng(0).standard_normal((1, sr))).astype(np.float32)
    for spec in cfg["embedders"]:
        name = spec["name"]
        optional = bool(spec.get("optional", False))
        if not load_models and name != "mel_baseline":
            out.append(Check(f"embedder {name}", "SKIP", "skipped (--no-models)"))
            continue
        try:
            kwargs = {"pad_mode": cfg.get_path("embed.panns_pad_mode")} if "panns" in name else {}
            emb = build_embedder(spec, device=device, **kwargs).embed(dummy, sr)
            out.append(Check(f"embedder {name}", "PASS", f"loaded; 1 s dummy -> {emb.shape}"))
        except WeightsMissingError as exc:
            out.append(Check(f"embedder {name}", "WARN", str(exc)))
        except EmbedderUnavailableError as exc:
            out.append(Check(f"embedder {name}", "WARN" if optional else "FAIL", str(exc)))
        except Exception as exc:  # noqa: BLE001 - a broken embedder must not hide the others
            detail = f"embedding a dummy clip failed: {type(exc).__name__}: {exc}"
            out.append(Check(f"embedder {name}", "WARN" if optional else "FAIL", detail))
    return out


def check_folders(cfg: Config) -> list[Check]:
    out = []
    for key in ("data", "cache", "outputs"):
        p = cfg.path(key)
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            out.append(Check(f"folder {key}", "PASS", f"{p.resolve()} writable"))
        except OSError as exc:
            out.append(Check(f"folder {key}", "FAIL", f"{p}: {exc}"))
    return out


def check_disk(cfg: Config) -> Check:
    free_gb = shutil.disk_usage(cfg.path("data").resolve()).free / 1e9
    status = "PASS" if free_gb >= DISK_NEEDED_GB else "WARN"
    return Check("Free disk", status, f"{free_gb:.0f} GB free; about {DISK_NEEDED_GB} GB needed")


def check_env_file() -> list[Check]:
    out = [
        Check(
            ".env file",
            "PASS" if Path(".env").exists() else "WARN",
            "found" if Path(".env").exists() else "missing: copy .env.example to .env",
        )
    ]
    for var in ("TAPEFOOL_CONFIG", "DATA_DIR", "CACHE_DIR", "OUTPUTS_DIR", "TORCH_DEVICE",
                "MLFLOW_TRACKING_URI", "CLAP_CHECKPOINT_PATH", "CHOWTAPE_VST3_PATH"):  # fmt: skip
        val = os.environ.get(var)
        out.append(Check(f"env {var}", "PASS" if val else "WARN", val or "(unset, using default)"))
    return out


def run_checks(cfg: Config, load_models: bool = True) -> list[Check]:
    checks = [check_python(), *check_packages(), check_device(cfg)]
    checks += check_env_file() + check_folders(cfg) + [check_disk(cfg)]
    checks += check_embedders(cfg, load_models)
    return checks


def print_table(checks: list[Check], console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title="tape-fool environment check")
    for col in ("Check", "Status", "Detail"):
        table.add_column(col)
    colors = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
    for c in checks:
        table.add_row(c.name, f"[{colors[c.status]}]{c.status}[/]", c.detail)
    console.print(table)


def run(cfg: Config, load_models: bool = True) -> None:
    checks = run_checks(cfg, load_models)
    print_table(checks)
    if any(c.status == "FAIL" for c in checks):
        raise SystemExit(1)

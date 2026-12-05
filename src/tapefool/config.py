"""Configuration loading.

Precedence: shell environment > ``.env`` > YAML defaults. YAML values may reference environment
variables as ``${VAR}`` (required) or ``${VAR:-default}`` (optional). A config file may name a
parent with ``extends: <file>``; the child is deep-merged over the parent (dicts merge, lists and
scalars replace).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
DEFAULT_CONFIG_ENV = "TAPEFOOL_CONFIG"
DEFAULT_CONFIG_PATH = "configs/default.yaml"


class ConfigError(RuntimeError):
    """Raised when a config file is missing, malformed, or references an unset variable."""


def load_env(env_file: str | Path | None = ".env") -> None:
    """Load ``.env`` without overriding variables already set in the shell."""
    if env_file is not None and Path(env_file).exists():
        load_dotenv(env_file, override=False)


def _resolve_str(value: str, where: str) -> Any:
    def repl(match: re.Match[str]) -> str:
        var, default = match.group(1), match.group(2)
        env_val = os.environ.get(var)
        if env_val is not None and env_val != "":
            return env_val
        if default is not None:
            return default
        raise ConfigError(
            f"Config value at '{where}' needs environment variable ${{{var}}}, which is not set. "
            f"Add {var}=... to your .env file (see .env.example) or export it in your shell."
        )

    resolved = ENV_PATTERN.sub(repl, value)
    # A value that was entirely one ${VAR} may be a number/bool/null after substitution.
    if ENV_PATTERN.fullmatch(value):
        return yaml.safe_load(resolved) if resolved != "" else ""
    return resolved


def resolve_env(node: Any, where: str = "") -> Any:
    """Recursively substitute ``${VAR}`` / ``${VAR:-default}`` in every string."""
    if isinstance(node, Mapping):
        return {k: resolve_env(v, f"{where}.{k}" if where else str(k)) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_env(v, f"{where}[{i}]") for i, v in enumerate(node)]
    if isinstance(node, str):
        return _resolve_str(node, where)
    return node


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into ``base``: dicts merge recursively, everything else replaces."""
    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular 'extends' chain: {' -> '.join(map(str, (*seen, path)))}")
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {path} must contain a mapping at the top level.")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return deep_merge(_read_yaml(path.parent / parent, (*seen, path)), raw)


class Config(dict):
    """A resolved config: a plain dict with dotted-path access and a stable hash."""

    source: Path

    def get_path(self, dotted: str, default: Any = ...) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            elif default is ...:
                raise ConfigError(f"Missing config key '{dotted}' in {self.source}")
            else:
                return default
        return node

    @property
    def hash(self) -> str:
        """Short SHA-256 of the canonical resolved config (excluding machine-specific paths)."""
        payload = {k: v for k, v in self.items() if k not in {"paths", "tracking", "device"}}
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def path(self, key: str) -> Path:
        """Return ``paths.<key>`` as a Path."""
        return Path(self.get_path(f"paths.{key}"))

    def embedder(self, name: str) -> dict[str, Any]:
        for spec in self["embedders"]:
            if spec["name"] == name:
                return spec
        raise ConfigError(f"No embedder named '{name}' in config")


def load_config(path: str | Path | None = None, env_file: str | Path | None = ".env") -> Config:
    """Load ``.env`` (without overriding the shell), read YAML with ``extends``, resolve vars."""
    load_env(env_file)
    cfg_path = Path(path or os.environ.get(DEFAULT_CONFIG_ENV) or DEFAULT_CONFIG_PATH)
    cfg = Config(resolve_env(_read_yaml(cfg_path)))
    cfg.source = cfg_path
    for key in ("seed", "paths", "audio", "loudness", "embedders"):
        if key not in cfg:
            raise ConfigError(f"Config {cfg_path} is missing required section '{key}'")
    return cfg

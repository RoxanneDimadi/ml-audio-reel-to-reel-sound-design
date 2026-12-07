"""Shared pieces for the RQ2 stages: load excerpts once, process them, score them with a detector.

A ``Scorer`` wraps one frozen detector (pipeline, calibration, threshold from ``train-detectors``)
together with its embedder, so processed audio is embedded live and scored exactly like the
clips the detector was validated on: mono, ``audio.base_sr``, loudness-normalized.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from tapefool.config import Config
from tapefool.data.musdb import load_excerpt, song_roles
from tapefool.effects.chain import apply_chain
from tapefool.effects.space import Chain
from tapefool.embed.base import build_embedder
from tapefool.embed.run import MUSDB_MANIFEST
from tapefool.provenance import resolve_device

log = logging.getLogger(__name__)


def selection(cfg: Config) -> dict[str, Any]:
    path = cfg.path("outputs") / "models" / "selection.json"
    return json.loads(path.read_text(encoding="utf-8"))


def rq2_detectors(cfg: Config) -> tuple[str, str | None]:
    """(detector the effects search and fool test target, second detector for H2c).

    ``search.detector`` names it, or ``primary`` for the validation-selected primary. The second
    is the selection's second detector, or the primary if the search targets the second.
    """
    sel = selection(cfg)
    name = str(cfg.get_path("search.detector", "primary") or "primary")
    target = sel["primary"] if name == "primary" else name
    if target not in sel["models"]:
        raise KeyError(
            f"search.detector '{target}' is not a trained detector: {sorted(sel['models'])}"
        )
    second = sel.get("second")
    if second == target:
        second = sel["primary"] if sel["primary"] != target else None
    return target, second


class Scorer:
    """P(tape) from one frozen detector for raw audio clips."""

    def __init__(self, cfg: Config, name: str) -> None:
        self.name = name
        self.sr = int(cfg.get_path("audio.base_sr"))
        self.batch = int(cfg.get_path("embed.batch_size"))
        self.detector = joblib.load(selection(cfg)["models"][name])
        spec = cfg.embedder(name)
        kwargs = {"pad_mode": cfg.get_path("embed.panns_pad_mode")} if "panns" in name else {}
        self.embedder = build_embedder(
            spec, device=resolve_device(str(cfg.get("device", "auto"))), **kwargs
        )

    @property
    def threshold(self) -> float:
        return float(self.detector.threshold)

    def proba(self, clips: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(clips), self.batch):
            feats = self.embedder.embed(np.stack(clips[i : i + self.batch]), self.sr)
            out.append(self.detector.proba(feats))
        return np.concatenate(out) if out else np.zeros(0)


@dataclass
class Pool:
    """MUSDB18 excerpts of one split, loaded once (clean mixtures, and stems if needed)."""

    ids: list[str]
    songs: np.ndarray
    clean: list[np.ndarray]
    stems: list[list[np.ndarray]] = field(default_factory=list)

    def take(self, idx: np.ndarray | list[int]) -> Pool:
        idx = list(idx)
        return Pool(
            [self.ids[i] for i in idx],
            self.songs[idx],
            [self.clean[i] for i in idx],
            [self.stems[i] for i in idx] if self.stems else [],
        )


def load_pool(cfg: Config, split: str) -> Pool:
    df = pd.read_parquet(cfg.path("work") / MUSDB_MANIFEST)
    role = song_roles(df, cfg)
    df = df[(df["split"] == split) & role.isin(["search", "test"])].reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"No MUSDB18 {split} excerpts; run `tapefool prepare-musdb`")
    rows = list(df.itertuples())
    clean = [load_excerpt(r, cfg) for r in rows]
    stems: list[list[np.ndarray]] = []
    if cfg.get_path("chain.apply_mode") == "stems_then_bus":
        names = list(cfg.get_path("musdb.stems"))
        stems = [[load_excerpt(r, cfg, s, normalized=False) for s in names] for r in rows]
    return Pool(df["excerpt_id"].tolist(), df["song"].to_numpy(), clean, stems)


def process(pool: Pool, chain: Chain, cfg: Config, seed: int) -> list[np.ndarray]:
    sr = int(cfg.get_path("audio.base_sr"))
    out = []
    for k, x in enumerate(pool.clean):
        stems = pool.stems[k] if pool.stems else None
        y = apply_chain(x, sr, chain, cfg, seed + k, stems=stems)
        out.append(np.atleast_2d(y)[0])
    return out


def song_bootstrap_ci(
    values: np.ndarray, songs: np.ndarray, cfg: Config, seed: int
) -> tuple[float, float]:
    """Percentile CI of the mean, resampling whole songs."""
    from tapefool.detect.stats import grouped_bootstrap

    v = np.asarray(values, float)
    _, lo, hi = grouped_bootstrap(
        lambda idx: float(v[idx].mean()),
        songs,
        int(cfg.get_path("eval.bootstrap_iters")),
        float(cfg.get_path("eval.ci")),
        seed,
    )
    return lo, hi


def rq2_dir(cfg: Config) -> Path:
    out = cfg.path("outputs") / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    return out


__all__ = [
    "Pool",
    "Scorer",
    "load_pool",
    "process",
    "rq2_detectors",
    "rq2_dir",
    "selection",
    "song_bootstrap_ci",
]

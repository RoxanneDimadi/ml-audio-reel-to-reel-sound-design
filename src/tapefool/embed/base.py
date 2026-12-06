"""Embedder interface and factory.

Every embedder exposes ``name``, ``sr``, ``dim`` and ``embed(batch, sr) -> (B, dim)``. Input is a
float32 batch shaped (B, T) at sample rate ``sr``; embedders resample internally.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from tapefool.io_audio import resample

log = logging.getLogger(__name__)


class EmbedderUnavailable(RuntimeError):
    """The embedder cannot be loaded on this machine; the message says why."""


class WeightsMissing(EmbedderUnavailable):
    """Pretrained weights have not been downloaded yet (run ``tapefool fetch-models``)."""


class Embedder(ABC):
    name: str
    sr: int
    dim: int

    def __init__(self, spec: dict[str, Any], device: str = "cpu") -> None:
        self.spec = spec
        self.sr = int(spec["sr"])
        self.device = device

    def _prepare(self, batch: np.ndarray, sr: int) -> np.ndarray:
        batch = np.atleast_2d(np.asarray(batch, dtype=np.float32))
        return resample(batch, sr, self.sr).astype(np.float32)

    def embed(self, batch: np.ndarray, sr: int, retries: int = 3) -> np.ndarray:
        x = self._prepare(batch, sr)
        out = np.asarray(self._embed(x), dtype=np.float32)
        assert out.shape == (len(batch), self.dim), (self.name, out.shape)
        # Rarely a model returns NaN for one clip (seen with CLAP during the effects search).
        # Re-embed just those clips on their own; fail loudly if it persists.
        bad = np.flatnonzero(~np.isfinite(out).all(axis=1))
        for i in bad:
            for _ in range(retries):
                row = np.asarray(self._embed(x[i : i + 1]), dtype=np.float32)[0]
                if np.isfinite(row).all():
                    out[i] = row
                    break
            else:
                peak = float(np.max(np.abs(x[i]))) if x[i].size else 0.0
                raise ValueError(
                    f"{self.name}: non-finite embedding for clip {i} of the batch after "
                    f"{retries} retries (input finite: {bool(np.isfinite(x[i]).all())}, "
                    f"peak {peak:.3g})"
                )
        if len(bad):
            log.warning("%s: re-embedded %d clip(s) that came back non-finite", self.name, len(bad))
        return out

    @abstractmethod
    def _embed(self, batch: np.ndarray) -> np.ndarray: ...


def build_embedder(spec: dict[str, Any], device: str = "cpu", **kwargs: Any) -> Embedder:
    """Instantiate an embedder by config spec; raises EmbedderUnavailable with a reason."""
    name = spec["name"]
    if name == "mel_baseline":
        from tapefool.embed.melbaseline import MelBaseline as cls
    elif name == "panns_cnn14":
        from tapefool.embed.panns import PannsCnn14 as cls
    elif name == "clap_music":
        from tapefool.embed.clap import ClapMusic as cls
    elif name == "afxrep":
        from tapefool.embed.afxrep import AfxRep as cls
    else:
        raise EmbedderUnavailable(f"Unknown embedder '{name}'")
    try:
        return cls(spec, device=device, **kwargs)
    except EmbedderUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any load failure as a reason
        raise EmbedderUnavailable(f"{name} failed to load: {type(exc).__name__}: {exc}") from exc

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


class EmbedderUnavailableError(RuntimeError):
    """The embedder cannot be loaded on this machine; the message says why."""


class WeightsMissingError(EmbedderUnavailableError):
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
    def _embed(self, batch: np.ndarray) -> np.ndarray:
        """Embed one batch of mono clips at ``self.sr``; one row per clip."""


def build_embedder(spec: dict[str, Any], device: str = "cpu", **kwargs: Any) -> Embedder:
    """Instantiate an embedder by config spec; raises EmbedderUnavailableError with a reason."""
    name = spec["name"]
    if name == "mel_baseline":
        from tapefool.embed.melbaseline import MelBaseline

        cls = MelBaseline
    elif name == "panns_cnn14":
        from tapefool.embed.panns import PannsCnn14

        cls = PannsCnn14
    elif name == "clap_music":
        from tapefool.embed.clap import ClapMusic

        cls = ClapMusic
    elif name == "afxrep":
        from tapefool.embed.afxrep import AfxRep

        cls = AfxRep
    else:
        raise EmbedderUnavailableError(f"Unknown embedder '{name}'")
    try:
        return cls(spec, device=device, **kwargs)
    except EmbedderUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any load failure as a reason
        raise EmbedderUnavailableError(
            f"{name} failed to load: {type(exc).__name__}: {exc}"
        ) from exc

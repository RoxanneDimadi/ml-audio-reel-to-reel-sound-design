"""PANNs CNN14 (Kong et al., 2020) 2048-dim clip embedding.

PANNs was trained on 10-second clips at 32 kHz. Shorter clips are brought to ``target_seconds``
by repeating (default) or zero-padding, per ``embed.panns_pad_mode``; the choice is logged.
Weights are fetched by ``tapefool fetch-models`` to the configured ``checkpoint`` path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tapefool.embed.base import Embedder, WeightsMissingError


def panns_labels_path() -> Path:
    """panns_inference reads this fixed path at import time (and shells out to wget if absent)."""
    return Path.home() / "panns_data" / "class_labels_indices.csv"


def fit_length(batch: np.ndarray, n: int, mode: str) -> np.ndarray:
    """Repeat or zero-pad (then crop) along the last axis to exactly ``n`` samples."""
    t = batch.shape[-1]
    if t >= n:
        return batch[..., :n]
    if mode == "repeat":
        reps = int(np.ceil(n / t))
        return np.tile(batch, (1, reps))[..., :n]
    if mode == "zero":
        return np.pad(batch, ((0, 0), (0, n - t)))
    raise ValueError(f"Unknown pad mode '{mode}' (expected repeat | zero)")


class PannsCnn14(Embedder):
    name = "panns_cnn14"
    dim = 2048

    def __init__(self, spec: dict[str, Any], device: str = "cpu", pad_mode: str = "repeat") -> None:
        super().__init__(spec, device)
        ckpt = Path(str(spec.get("checkpoint", "")))
        if not ckpt.is_file() or ckpt.stat().st_size < 3e8:
            raise WeightsMissingError(
                f"PANNs CNN14 weights not found at '{ckpt}'. Run `tapefool fetch-models`."
            )
        labels = panns_labels_path()
        if not labels.is_file() or labels.stat().st_size == 0:
            raise WeightsMissingError(
                f"PANNs label file not found at '{labels}'. Run `tapefool fetch-models`."
            )
        from panns_inference import AudioTagging

        self.pad_mode = pad_mode
        self.target_len = int(round(float(spec.get("target_seconds", 10.0)) * self.sr))
        self.model = AudioTagging(checkpoint_path=str(ckpt), device=device)

    def _embed(self, batch: np.ndarray) -> np.ndarray:
        x = fit_length(batch, self.target_len, self.pad_mode)
        _clipwise, emb = self.model.inference(x)
        return np.asarray(emb)

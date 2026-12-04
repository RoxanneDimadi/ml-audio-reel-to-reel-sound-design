"""Simple baseline: time-averaged log-mel spectrum (optionally with per-band std)."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from tapefool.embed.base import Embedder


class MelBaseline(Embedder):
    name = "mel_baseline"

    def __init__(self, spec: dict[str, Any], device: str = "cpu") -> None:
        super().__init__(spec, device)
        self.n_mels = int(spec["n_mels"])
        self.n_fft = int(spec["n_fft"])
        self.hop_length = int(spec["hop_length"])
        self.include_std = bool(spec.get("include_std", False))
        self.dim = self.n_mels * (2 if self.include_std else 1)

    def _embed(self, batch: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=batch, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=self.n_mels
        )  # (B, n_mels, frames)
        logmel = librosa.power_to_db(mel, ref=1.0, top_db=None)
        feats = [logmel.mean(axis=-1)]
        if self.include_std:
            feats.append(logmel.std(axis=-1))
        return np.concatenate(feats, axis=-1)

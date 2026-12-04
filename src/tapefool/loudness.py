"""Loudness matching (ITU-R BS.1770 via pyloudnorm) plus a peak guard.

Applied to every clip before any detector sees it, including after every effects chain, so level
and mastering loudness cannot act as cues.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln

EPS = 1e-12


def integrated_lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness of (channels, samples) or (samples,) audio."""
    arr = np.atleast_2d(audio).T  # pyloudnorm wants (samples, channels)
    return float(pyln.Meter(sr).integrated_loudness(arr))


def normalize(audio: np.ndarray, sr: int, target_lufs: float, max_peak_dbfs: float) -> np.ndarray:
    """Gain to ``target_lufs``, then scale down if the sample peak exceeds ``max_peak_dbfs``.

    Silent or too-short clips (loudness -inf) are only peak-guarded.
    """
    audio = np.asarray(audio, dtype=np.float32)
    loud = integrated_lufs(audio, sr)
    out = audio
    if np.isfinite(loud):
        out = audio * np.float32(10 ** ((target_lufs - loud) / 20))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    ceiling = 10 ** (max_peak_dbfs / 20)
    if peak > ceiling:
        out = out * np.float32(ceiling / (peak + EPS))
    return out.astype(np.float32)

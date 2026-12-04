"""Audio I/O helpers: read, write, resample, mono, RMS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

EPS = 1e-12


def read_audio(path: str | Path, mono: bool = False) -> tuple[np.ndarray, int]:
    """Read audio as float32 shaped (channels, samples)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = data.T
    if mono:
        audio = to_mono(audio)
    return audio, int(sr)


def write_audio(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Write float32 WAV; accepts (samples,) or (channels, samples)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    sf.write(str(path), arr.T if arr.ndim == 2 else arr, sr, subtype="FLOAT")


def to_mono(audio: np.ndarray) -> np.ndarray:
    """(channels, samples) -> (1, samples) by averaging channels."""
    audio = np.atleast_2d(audio)
    return audio.mean(axis=0, keepdims=True)


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality resample along the last axis (soxr via librosa)."""
    if sr_in == sr_out:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq")


def rms_dbfs(audio: np.ndarray) -> float:
    """RMS level in dBFS across all channels."""
    return float(20 * np.log10(np.sqrt(np.mean(np.square(audio))) + EPS))

"""Custom numpy effects not in pedalboard: saturation, wow/flutter and hiss.

All take and return float32 audio shaped (channels, samples).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + EPS))


def saturation(x: np.ndarray, drive_db: float, asymmetry: float, mix: float) -> np.ndarray:
    """Soft clipping: pre-gain, ``tanh(g*x + a) - tanh(a)``, RMS-matched post-gain, wet/dry.

    ``asymmetry`` (a) biases the curve so positive and negative halves clip differently, adding
    even harmonics like tape; subtracting ``tanh(a)`` removes the DC offset at silence.
    """
    g = 10 ** (drive_db / 20)
    wet = np.tanh(g * x + asymmetry) - np.tanh(asymmetry)
    wet = wet - wet.mean(axis=-1, keepdims=True)  # residual DC from asymmetric clipping
    wet *= _rms(x) / _rms(wet)
    return ((1 - mix) * x + mix * wet).astype(np.float32)


def _flutter_signal(n: int, sr: int, rate_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Band-limited noise centred on ``rate_hz`` (±50%), scaled to unit peak."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spec[(freqs < 0.5 * rate_hz) | (freqs > 1.5 * rate_hz)] = 0
    sig = np.fft.irfft(spec, n)
    peak = np.max(np.abs(sig))
    return sig / peak if peak > 0 else sig


def wow_flutter(
    x: np.ndarray,
    sr: int,
    wow_rate_hz: float,
    wow_depth_ms: float,
    flutter_rate_hz: float,
    flutter_depth_ms: float,
    seed: int,
) -> np.ndarray:
    """Time-varying fractional delay: sinusoidal wow plus band-limited flutter (seeded).

    The modulation is zero-mean, so the output is not shifted in time on average.
    """
    rng = np.random.default_rng(seed)
    n = x.shape[-1]
    t = np.arange(n) / sr
    wow = (wow_depth_ms / 1000 * sr) * np.sin(
        2 * np.pi * wow_rate_hz * t + rng.uniform(0, 2 * np.pi)
    )
    flutter = (flutter_depth_ms / 1000 * sr) * _flutter_signal(n, sr, flutter_rate_hz, rng)
    pos = np.clip(np.arange(n) - (wow + flutter), 0, n - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    frac = (pos - i0).astype(np.float32)
    return (x[..., i0] * (1 - frac) + x[..., i1] * frac).astype(np.float32)


def hiss(
    x: np.ndarray, sr: int, level_dbfs: float, tilt_db_per_oct: float, seed: int
) -> np.ndarray:
    """Add white noise tilted by ``tilt_db_per_oct`` around 1 kHz, at RMS ``level_dbfs``."""
    rng = np.random.default_rng(seed)
    n = x.shape[-1]
    noise = rng.standard_normal(x.shape)
    spec = np.fft.rfft(noise, axis=-1)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    gain = 10 ** (tilt_db_per_oct * np.log2(np.maximum(freqs, 20.0) / 1000.0) / 20)
    shaped = np.fft.irfft(spec * gain, n, axis=-1)
    shaped *= 10 ** (level_dbfs / 20) / _rms(shaped)
    return (x + shaped).astype(np.float32)

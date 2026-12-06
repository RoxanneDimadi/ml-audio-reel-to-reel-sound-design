from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tapefool.embed.panns import fit_length
from tapefool.fetch import ChecksumError, verify_md5
from tapefool.io_audio import read_audio, rms_dbfs, to_mono, write_audio
from tapefool.loudness import integrated_lufs, normalize

SR = 44100


def tone(seconds: float = 2.0, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[None, :]


def test_normalize_hits_target_lufs() -> None:
    out = normalize(tone(amp=0.05), SR, target_lufs=-23.0, max_peak_dbfs=-1.0)
    assert integrated_lufs(out, SR) == pytest.approx(-23.0, abs=0.1)


def test_peak_guard() -> None:
    out = normalize(tone(amp=0.5), SR, target_lufs=0.0, max_peak_dbfs=-1.0)
    assert np.max(np.abs(out)) <= 10 ** (-1 / 20) + 1e-6


def test_silence_is_safe() -> None:
    out = normalize(np.zeros((1, SR), np.float32), SR, -23.0, -1.0)
    assert np.all(out == 0) and np.isfinite(out).all()


def test_roundtrip_and_mono(tmp_path: Path) -> None:
    stereo = np.vstack([tone(), 0.5 * tone()])
    write_audio(tmp_path / "a.wav", stereo, SR)
    audio, sr = read_audio(tmp_path / "a.wav")
    assert sr == SR and audio.shape == stereo.shape
    assert to_mono(audio).shape == (1, stereo.shape[1])
    assert rms_dbfs(tone(amp=1.0)) == pytest.approx(-3.01, abs=0.05)


def test_fit_length_repeat_and_zero() -> None:
    x = np.arange(4, dtype=np.float32)[None, :]
    assert fit_length(x, 10, "repeat").tolist() == [[0, 1, 2, 3, 0, 1, 2, 3, 0, 1]]
    assert fit_length(x, 6, "zero").tolist() == [[0, 1, 2, 3, 0, 0]]
    assert fit_length(x, 2, "repeat").shape == (1, 2)


def test_md5_verification(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    f.write_bytes(b"tape")
    good = verify_md5(f, None)
    assert verify_md5(f, good) == good
    with pytest.raises(ChecksumError):
        verify_md5(f, "0" * 32)


def test_embed_retries_non_finite_rows() -> None:
    from tapefool.embed.base import Embedder

    class Flaky(Embedder):
        name, dim = "flaky", 2
        calls = 0

        def _embed(self, batch: np.ndarray) -> np.ndarray:
            Flaky.calls += 1
            out = np.ones((len(batch), 2), np.float32)
            if Flaky.calls == 1:
                out[1] = np.nan
            return out

    e = Flaky({"sr": 100})
    out = e.embed(np.ones((3, 100), np.float32), 100)
    assert np.isfinite(out).all() and Flaky.calls == 2

    class Broken(Flaky):
        def _embed(self, batch: np.ndarray) -> np.ndarray:
            return np.full((len(batch), 2), np.nan, np.float32)

    with pytest.raises(ValueError, match="non-finite"):
        Broken({"sr": 100}).embed(np.ones((1, 100), np.float32), 100)

"""Apply an effects chain: pedalboard built-ins plus custom numpy effects, in config order.

``apply_chain`` always ends with loudness normalization and a peak guard, so level never acts as
a cue for the detector.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb

from tapefool.config import Config
from tapefool.effects import custom
from tapefool.effects.space import Chain
from tapefool.io_audio import write_audio
from tapefool.loudness import normalize

NYQUIST_GUARD = 0.45  # keep filter cutoffs below 0.45 * sr


def _builtin(effect: str, p: dict[str, Any], sr: int) -> pb.Plugin | None:
    cap = NYQUIST_GUARD * sr
    if effect == "lowpass":
        return pb.LowpassFilter(cutoff_frequency_hz=min(p["cutoff_hz"], cap))
    if effect == "high_shelf":
        return pb.HighShelfFilter(
            cutoff_frequency_hz=min(p["freq_hz"], cap), gain_db=p["gain_db"], q=p["q"]
        )
    if effect == "low_bump":
        return pb.PeakFilter(cutoff_frequency_hz=p["freq_hz"], gain_db=p["gain_db"], q=p["q"])
    if effect == "compressor":
        return pb.Compressor(threshold_db=p["threshold_db"], ratio=max(1.0, p["ratio"]),
                             attack_ms=p["attack_ms"], release_ms=p["release_ms"])  # fmt: skip
    if effect == "reverb":
        return pb.Reverb(room_size=p["room_size"], damping=p["damping"],
                         wet_level=p["wet_level"], dry_level=1.0)  # fmt: skip
    if effect == "chorus":
        return pb.Chorus(rate_hz=p["rate_hz"], depth=p["depth"], mix=p["mix"])
    return None


def _apply_one(effect: str, p: dict[str, Any], x: np.ndarray, sr: int, seed: int) -> np.ndarray:
    plugin = _builtin(effect, p, sr)
    if plugin is not None:
        return plugin(x, sr, reset=True).astype(np.float32)
    if effect == "saturation":
        return custom.saturation(x, p["drive_db"], p["asymmetry"], p["mix"])
    if effect == "wow_flutter":
        return custom.wow_flutter(x, sr, p["wow_rate_hz"], p["wow_depth_ms"],
                                  p["flutter_rate_hz"], p["flutter_depth_ms"], seed)  # fmt: skip
    if effect == "hiss":
        return custom.hiss(x, sr, p["level_dbfs"], p["tilt_db_per_oct"], seed)
    raise ValueError(f"Unknown effect '{effect}'")


def run_effects(x: np.ndarray, sr: int, chain: Chain, order: list[str], seed: int) -> np.ndarray:
    """Apply the active effects in ``order`` without normalizing."""
    y = np.atleast_2d(np.asarray(x, dtype=np.float32))
    for i, effect in enumerate(order):
        spec = chain.get(effect, {"on": False})
        if spec.get("on"):
            y = _apply_one(effect, spec, y, sr, seed + i)
    return y


def apply_chain(
    audio: np.ndarray,
    sr: int,
    chain: Chain,
    cfg: Config,
    seed: int,
    stems: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Process a mix (``chain.apply_mode: mix``) or stems then bus (``stems_then_bus``).

    With ``stems_then_bus``, the same chain runs on each stem, the stems are summed, and the
    chain runs again on the bus. Output is loudness-normalized and peak-guarded.
    """
    order = list(cfg.get_path("chain.order"))
    mode = cfg.get_path("chain.apply_mode")
    if mode == "mix":
        y = run_effects(audio, sr, chain, order, seed)
    elif mode == "stems_then_bus":
        if not stems:
            raise ValueError("chain.apply_mode is stems_then_bus but no stems were given")
        bus = sum(run_effects(s, sr, chain, order, seed + 100 * k) for k, s in enumerate(stems))
        y = run_effects(bus, sr, chain, order, seed + 10_000)
    else:
        raise ValueError(f"Unknown chain.apply_mode '{mode}' (mix | stems_then_bus)")
    return normalize(
        y, sr, cfg.get_path("loudness.target_lufs"), cfg.get_path("loudness.max_peak_dbfs")
    )


def demo_chains(cfg: Config) -> dict[str, Chain]:
    """One chain per effect, on at the middle of every range, for before/after demos."""
    from tapefool.effects.space import all_off, ranges

    out = {}
    for effect, params in ranges(cfg).items():
        chain = all_off(cfg)
        chain[effect] = {"on": True, **{p: (lo + hi) / 2 for p, (lo, hi) in params.items()}}
        out[effect] = chain
    return out


def write_effect_demos(
    cfg: Config, audio: np.ndarray, sr: int, out_dir: Path, seed: int
) -> list[Path]:
    """Write ``<effect>_before.wav`` / ``<effect>_after.wav`` (both normalized) per effect."""
    n = int(cfg.get_path("chain.demo_seconds") * sr)
    x = np.atleast_2d(audio)[..., :n]
    before = normalize(x, sr, cfg.get_path("loudness.target_lufs"),
                       cfg.get_path("loudness.max_peak_dbfs"))  # fmt: skip
    paths = []
    for effect, chain in demo_chains(cfg).items():
        after = apply_chain(x, sr, chain, cfg, seed)
        for tag, sig in (("before", before), ("after", after)):
            path = out_dir / f"{effect}_{tag}.wav"
            write_audio(path, sig, sr)
            paths.append(path)
    return paths

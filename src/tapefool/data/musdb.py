"""P3 prepare-musdb: seeded, non-overlapping MUSDB18 excerpts with matching stem windows.

For each song (``musdb.max_songs_train`` / ``max_songs_test``, a seeded sample when capped):

- the mixture is cut into a grid of non-overlapping ``audio.clip_seconds`` windows;
- windows whose mono mixture RMS is below ``musdb.min_excerpt_rms_dbfs`` are dropped (no silent
  intros or fade-outs);
- ``musdb.excerpts_per_song`` windows are picked with a generator seeded by the global seed and the
  song name, so the choice does not depend on which other songs are present.

No audio is written: later stages read the window from the original files (MUSDB18 is never
copied or uploaded). The manifest is validated (no song in both splits) and written to
``<paths.work>/manifests/musdb_excerpts.parquet``, with a summary in ``outputs/prepare_musdb.md``.
Half the train songs become extra clean examples for the detectors (``song_roles``); the other
train songs and all test songs are never used to train a detector.
"""

from __future__ import annotations

import json
import logging
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from tapefool.config import Config
from tapefool.data.layout import find_musdb_songs
from tapefool.data.schemas import validate_musdb
from tapefool.io_audio import rms_dbfs, to_mono
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)

MANIFEST = "manifests/musdb_excerpts.parquet"


class MusdbError(RuntimeError):
    """MUSDB18 excerpts could not be prepared."""


def song_rng(seed: int, song: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(song.encode("utf-8"))])


def song_roles(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Role of each excerpt: ``test``, ``search``, ``detector_train`` or ``detector_val``.

    ``detector.extra_clean.musdb_train_fraction`` of the MUSDB18 *train* songs (seeded, whole
    songs) become extra clean examples for the detectors; ``val_fraction`` of those go to
    validation. The rest stay for the effects search. Test songs are never used by detectors.
    """
    ec = cfg.get_path("detector.extra_clean", {}) or {}
    frac = float(ec.get("musdb_train_fraction", 0.0) or 0.0)
    val_frac = float(ec.get("val_fraction", 0.0) or 0.0)
    role = pd.Series(np.where(df["split"] == "train", "search", "test"), index=df.index)
    songs = sorted(df.loc[df["split"] == "train", "song"].unique())
    n_det = int(round(frac * len(songs)))
    if n_det == 0:
        return role
    rng = np.random.default_rng([int(cfg["seed"]), zlib.crc32(b"detector_songs")])
    picked = [songs[i] for i in rng.permutation(len(songs))[:n_det]]
    n_val = int(round(val_frac * n_det))
    val, tr = set(picked[:n_val]), set(picked[n_val:])
    role[df["song"].isin(tr) & (df["split"] == "train")] = "detector_train"
    role[df["song"].isin(val) & (df["split"] == "train")] = "detector_val"
    return role


def pick_songs(dirs: list[Path], cap: int | None, seed: int, split: str) -> list[Path]:
    if not cap or cap >= len(dirs):
        return dirs
    rng = np.random.default_rng([seed, zlib.crc32(split.encode())])
    idx = sorted(rng.choice(len(dirs), size=cap, replace=False))
    return [dirs[i] for i in idx]


def window_levels(path: Path, clip_s: float) -> tuple[list[float], int]:
    """RMS (dBFS) of each non-overlapping ``clip_s`` window of the mono mixture."""
    levels = []
    with sf.SoundFile(str(path)) as f:
        n = int(round(clip_s * f.samplerate))
        while True:
            x = f.read(n, dtype="float32", always_2d=True)
            if len(x) < n:
                break
            levels.append(rms_dbfs(to_mono(np.nan_to_num(x.T))))
        return levels, f.samplerate


def excerpts_for_song(song_dir: Path, split: str, cfg: Config) -> tuple[list[dict[str, Any]], int]:
    m = cfg["musdb"]
    clip_s = float(cfg.get_path("audio.clip_seconds"))
    levels, _ = window_levels(song_dir / "mixture.wav", clip_s)
    ok = [i for i, lv in enumerate(levels) if lv >= float(m["min_excerpt_rms_dbfs"])]
    k = min(int(m["excerpts_per_song"]), len(ok))
    rng = song_rng(int(cfg["seed"]), song_dir.name)
    chosen = sorted(rng.choice(ok, size=k, replace=False).tolist()) if k else []
    stems = {s: str(song_dir / f"{s}.wav") for s in m["stems"]}
    rows = [
        {"excerpt_id": f"{split}/{song_dir.name}/{int(i * clip_s * 1000):09d}",
         "song": song_dir.name, "split": split, "start_s": float(i * clip_s),
         "mixture_path": str(song_dir / "mixture.wav"),
         "stem_paths": json.dumps(stems, sort_keys=True)}
        for i in chosen
    ]  # fmt: skip
    return rows, len(ok)


def run(cfg: Config) -> None:
    m = cfg["musdb"]
    songs = find_musdb_songs(Path(m["root"]))
    if not any(songs.values()):
        raise MusdbError(f"No MUSDB18 songs under {m['root']}. Run `tapefool download` first.")
    seed = int(cfg["seed"])
    caps = {"train": m.get("max_songs_train"), "test": m.get("max_songs_test")}
    rows: list[dict[str, Any]] = []
    short: list[str] = []
    for split, dirs in songs.items():
        for d in tqdm(pick_songs(dirs, caps[split], seed, split), desc=f"musdb {split}"):
            r, n_ok = excerpts_for_song(d, split, cfg)
            if len(r) < int(m["excerpts_per_song"]):
                short.append(f"{split}/{d.name} ({n_ok} loud-enough windows)")
            rows += r
    df = validate_musdb(pd.DataFrame(rows))
    manifest = cfg.path("work") / MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(manifest, index=False)

    tab = df.groupby("split").agg(songs=("song", "nunique"), excerpts=("excerpt_id", "size"))
    lines = ["# MUSDB18 excerpts", "", "| Split | Songs | Excerpts |", "|---|---|---|"]
    lines += [f"| {s} | {r.songs} | {r.excerpts} |" for s, r in tab.iterrows()]
    clip_s = cfg.get_path("audio.clip_seconds")
    lines += [
        "",
        f"{m['excerpts_per_song']} non-overlapping {clip_s} s excerpts per song, "
        f"mixture RMS ≥ {m['min_excerpt_rms_dbfs']} dBFS, seed {seed}.",
        "No song appears in both splits. Half the train songs are extra clean examples for the "
        "detectors; the other train songs and all test songs never train a detector.",
        "",
    ]
    if short:
        lines += ["Songs with fewer excerpts than requested:", ""] + [f"- {s}" for s in short]
    md = "\n".join(lines) + "\n"
    out = cfg.path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_musdb.md").write_text(md, encoding="utf-8")
    write_run_info(out / "prepare_musdb_run", cfg, "prepare-musdb",
                   {"excerpts": len(df), "songs": int(df["song"].nunique())})  # fmt: skip
    print(md)


__all__ = ["song_roles", "MusdbError", "load_excerpt", "pick_songs", "run", "song_rng"]


def load_excerpt(
    row: Any,
    cfg: Config,
    which: str = "mixture",
    seconds: float | None = None,
    normalized: bool = True,
) -> np.ndarray:
    """One excerpt as mono float32 at ``audio.base_sr``, loudness-normalized like every Aalto clip.

    ``which`` is ``mixture`` or a stem name; ``seconds`` defaults to ``audio.clip_seconds``.
    Stems for ``stems_then_bus`` are read with ``normalized=False`` so their balance is kept.
    Reads only the window from the original file.
    """
    from tapefool.io_audio import resample
    from tapefool.loudness import normalize

    path = row.mixture_path if which == "mixture" else json.loads(row.stem_paths)[which]
    clip_s = float(seconds if seconds is not None else cfg.get_path("audio.clip_seconds"))
    sr_out = int(cfg.get_path("audio.base_sr"))
    with sf.SoundFile(str(path)) as f:
        f.seek(int(round(float(row.start_s) * f.samplerate)))
        x = f.read(int(round(clip_s * f.samplerate)), dtype="float32", always_2d=True).T
        sr = f.samplerate
    x = resample(to_mono(np.nan_to_num(x))[0], sr, sr_out)
    n = int(round(clip_s * sr_out))
    x = np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)
    if not normalized:
        return x
    target = float(cfg.get_path("loudness.target_lufs"))
    peak = float(cfg.get_path("loudness.max_peak_dbfs"))
    return normalize(x, sr_out, target, peak)

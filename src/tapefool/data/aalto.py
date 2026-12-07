"""P3 preprocess-aalto: pair, align, segment, loudness-normalize and validate the Aalto clips.

For every complete input/target pair found by ``data.layout``:

1. **Align.** The target's fixed lag behind the input is measured by FFT cross-correlation at
   ``align.n_probes`` evenly spaced windows; the median lag is used. Pairs whose median peak
   correlation is below ``align.min_corr`` are dropped and reported. The spread of the probe lags
   (drift from wow and flutter or transport speed) is reported per pair.
2. **Segment.** Contiguous ``audio.clip_seconds`` windows with ``audio.hop_seconds`` hop over the
   aligned overlap, optionally capped by ``aalto.max_minutes_per_recording``. A window whose clean
   input is below ``audio.silence_rms_dbfs`` is dropped in *both* versions, so silence cannot be a
   class cue.
3. **Standardize.** Mono, ``audio.base_sr``, float32, each clip loudness-normalized to
   ``loudness.target_lufs`` with a ``loudness.max_peak_dbfs`` guard.
4. **Group.** ``content_group`` comes from ``outputs/content_groups.csv`` (hash of the clean input,
   written by ``data-quality``); ``cv_group`` = content_group + index of the contiguous
   ``audio.group_block_seconds`` block. The same passage gets the same groups in every version.
5. **Validate.** pandera schema plus leakage tests (no pair_id or content_group in two splits),
   then write ``<paths.work>/manifests/aalto_clips.parquet`` and
   ``outputs/preprocess_aalto.{md,json}``.

Akai subsets give clean (label 0) and tape (label 1) clips for every split. CHOWTape subsets are
evaluation-only: only their targets (label 1) in ``aalto.chowtape_splits`` are cut, one source per
emulation (``aalto.chowtape_variants``).
"""

from __future__ import annotations

import fnmatch
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt
from tqdm import tqdm

from tapefool.config import Config
from tapefool.data.layout import find_pair_files, parse_tape_config, parse_tape_speed
from tapefool.data.schemas import validate_aalto
from tapefool.io_audio import resample, rms_dbfs, to_mono, write_audio
from tapefool.loudness import normalize
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)

MANIFEST = "manifests/aalto_clips.parquet"


class PreprocessError(RuntimeError):
    """Preprocessing could not produce a valid manifest."""


@dataclass
class Pair:
    subset: str
    kind: str  # akai | chowtape
    source: str  # akai | chowtape | chowtape_wowflutter (the target's source)
    split: str
    number: str
    input: Path
    target: Path

    @property
    def pair_id(self) -> str:
        return f"{self.subset}/{self.split}/{self.number}"


def chowtape_source(subset: str, variants: dict[str, str]) -> str:
    """Source name for a CHOWTape subset; the most specific (longest) matching pattern wins."""
    hits = [(len(p), name) for name, p in variants.items() if fnmatch.fnmatch(subset, p)]
    if not hits:
        raise PreprocessError(f"CHOWTape subset {subset!r} matches no aalto.chowtape_variants")
    return max(hits)[1]


def tape_config_for(pair: Pair) -> str:
    if pair.kind == "akai":
        return parse_tape_config(pair.subset)
    return pair.source.upper()


def find_pairs(cfg: Config) -> list[Pair]:
    a = cfg["aalto"]
    root = cfg.path("data") / a["raw_subdir"]
    globs = {"akai": a["train_subset_glob"], "chowtape": a["chowtape_subset_glob"]}
    files = find_pair_files(root, globs, list(a["exclude_globs"]))
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for f in files:
        by_key.setdefault((f.subset, f.split, f.number), {"kind": f.subset_kind})[f.role] = f.path
    chow_splits = set(a.get("chowtape_splits") or ["train", "val", "test"])
    pairs = []
    for (subset, split, number), d in sorted(by_key.items()):
        if "input" not in d or "target" not in d or split not in {"train", "val", "test"}:
            continue  # unpaired files were reported by data-quality
        kind = d["kind"]
        if kind == "chowtape":
            if split not in chow_splits:
                continue
            source = chowtape_source(subset, a["chowtape_variants"])
        else:
            source = "akai"
        pairs.append(Pair(subset, kind, source, split, number, d["input"], d["target"]))
    cap = a.get("max_pairs_per_split")
    if cap:
        kept: dict[tuple[str, str], int] = {}
        out = []
        for p in pairs:
            n = kept.get((p.subset, p.split), 0)
            if n < cap:
                out.append(p)
                kept[(p.subset, p.split)] = n + 1
        pairs = out
    return pairs


def audio_channel(cfg: Config) -> int | None:
    """Channel holding the audio in the Aalto files (``aalto.audio_channel``; null = mix all).

    The MiniPulse files are stereo: left = audio, right = sync pulses (dataset README), so mixing
    both would put the pulse track into every clip.
    """
    ch = cfg.get_path("aalto.audio_channel", 0)
    return None if ch is None else int(ch)


def read_window(
    f: sf.SoundFile, start: int, frames: int, sr_out: int, channel: int | None = 0
) -> np.ndarray:
    """Float32 window from one channel (or the mix if ``channel`` is None): ``frames`` samples at
    ``sr_out`` from ``start`` (in file sr)."""
    f.seek(max(0, start))
    n_in = int(round(frames * f.samplerate / sr_out))
    x = f.read(n_in, dtype="float32", always_2d=True).T
    x = np.nan_to_num(x)
    x = to_mono(x)[0] if channel is None else x[min(channel, len(x) - 1)]
    x = resample(x, f.samplerate, sr_out) if f.samplerate != sr_out else x
    if len(x) < frames:
        x = np.pad(x, (0, frames - len(x)))
    return x[:frames].astype(np.float32)


def bandpass(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Zero-phase band-pass, so tape hiss and high-frequency loss don't swamp the correlation."""
    sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def xcorr_lag(ref: np.ndarray, sig: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Best lag of ``ref`` inside ``sig`` (``sig`` = ref window with ``max_lag`` margin each side).

    Returns (lag in samples, positive = ``sig`` is late; normalized correlation at that lag, using
    the energy of the matching ``sig`` segment).
    """
    ref = ref - ref.mean()
    sig = sig - sig.mean()
    n = len(ref)
    e_ref = float(np.sum(ref**2))
    if e_ref <= 0 or len(sig) < n:
        return 0, 0.0
    num = fftconvolve(sig, ref[::-1], mode="valid")  # num[j] = <sig[j:j+n], ref>
    csum = np.concatenate([[0.0], np.cumsum(sig.astype(np.float64) ** 2)])
    e_sig = csum[n:] - csum[:-n]
    r = np.abs(num) / np.sqrt(e_ref * np.maximum(e_sig, 1e-20))
    j = int(np.argmax(r))
    return j - max_lag, float(r[j])


def measure_lag(inp: sf.SoundFile, tgt: sf.SoundFile, cfg: Config) -> dict[str, Any]:
    al = cfg["aalto"]["align"]
    sr = int(cfg.get_path("audio.base_sr"))
    max_lag = int(round(al["max_lag_ms"] / 1000 * sr))
    ch = audio_channel(cfg)
    probe = int(round(al["probe_seconds"] * sr))
    n_frames = int(min(inp.frames, tgt.frames) * sr / inp.samplerate)
    n_probes = int(al["n_probes"])
    band = tuple(al["band_hz"]) if al.get("band_hz") else None
    usable = max(0, n_frames - probe - 2 * max_lag)
    starts = np.linspace(max_lag, max_lag + usable, n_probes).astype(int) if usable else [0]
    lags, corrs = [], []
    for s in starts:
        a = read_window(inp, int(s * inp.samplerate / sr), probe, sr, ch)
        # Read the target with max_lag margin on both sides so a lag in either direction fits
        b = read_window(tgt, int((s - max_lag) * tgt.samplerate / sr), probe + 2 * max_lag, sr, ch)
        if rms_dbfs(a) < float(cfg.get_path("audio.silence_rms_dbfs")):
            continue
        if band:
            a, b = bandpass(a, sr, *band), bandpass(b, sr, *band)
        lag, c = xcorr_lag(a, b, max_lag)
        lags.append(lag)
        corrs.append(c)
    if not lags:
        return {"lag": 0, "corr": 0.0, "spread_ms": 0.0, "probe_lags": []}
    return {
        "lag": int(np.median(lags)),
        "corr": float(np.median(corrs)),
        "spread_ms": float((max(lags) - min(lags)) / sr * 1000),
        "probe_lags": lags,
    }


def content_groups(cfg: Config) -> dict[tuple[str, str, str], str]:
    path = cfg.path("outputs") / "content_groups.csv"
    df = pd.read_csv(path, dtype=str)
    return {(r.subset, r.split, r.number): r.content_group for r in df.itertuples()}


def process_pair(
    pair: Pair, group: str, cfg: Config, out_root: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sr = int(cfg.get_path("audio.base_sr"))
    clip = int(round(float(cfg.get_path("audio.clip_seconds")) * sr))
    hop = int(round(float(cfg.get_path("audio.hop_seconds")) * sr))
    block_s = float(cfg.get_path("audio.group_block_seconds"))
    silence = float(cfg.get_path("audio.silence_rms_dbfs"))
    target_lufs = float(cfg.get_path("loudness.target_lufs"))
    peak = float(cfg.get_path("loudness.max_peak_dbfs"))
    min_corr = float(cfg.get_path("aalto.align.min_corr"))
    max_spread = float(cfg.get_path("aalto.align.max_spread_ms"))
    cap_min = cfg.get_path("aalto.max_minutes_per_recording", None)
    ch = audio_channel(cfg)

    tape_config = tape_config_for(pair)
    speed = parse_tape_speed(pair.subset) if pair.kind == "akai" else None
    info: dict[str, Any] = {"pair_id": pair.pair_id, "source": pair.source, "split": pair.split,
                            "tape_config": tape_config}  # fmt: skip
    rows: list[dict[str, Any]] = []
    with sf.SoundFile(str(pair.input)) as inp, sf.SoundFile(str(pair.target)) as tgt:
        al = measure_lag(inp, tgt, cfg)
        info.update({k: al[k] for k in ("lag", "corr", "spread_ms")})
        info["lag_ms"] = round(al["lag"] / sr * 1000, 3)
        if al["corr"] < min_corr and pair.kind == "akai":
            info["status"] = f"dropped: correlation {al['corr']:.2f} < {min_corr}"
            return rows, info
        if al["corr"] < min_corr:
            # CHOWTape is evaluation-only: only its tape clips are used, never paired with a clean
            # clip, so the lag only places clips in 60 s blocks. The wow/flutter emulation varies
            # its delay on purpose, so a single lag cannot match it; keep it and say so.
            info["status"] = f"kept unaligned (evaluation only): correlation {al['corr']:.2f}"
        else:
            info["status"] = "ok" if al["spread_ms"] <= max_spread else "ok (lag drifts)"
        lag = al["lag"]
        n_in = int(inp.frames * sr / inp.samplerate)
        n_tg = int(tgt.frames * sr / tgt.samplerate)
        start0 = max(0, -lag)
        overlap = min(n_in, n_tg - lag) - start0
        if cap_min:
            overlap = min(overlap, int(float(cap_min) * 60 * sr))
        kept = dropped = 0
        for s in range(start0, start0 + overlap - clip + 1, hop):
            x = read_window(inp, int(s * inp.samplerate / sr), clip, sr, ch)
            if rms_dbfs(x) < silence:
                dropped += 1
                continue
            y = read_window(tgt, int((s + lag) * tgt.samplerate / sr), clip, sr, ch)
            start_s = round((s - start0) / sr, 3)
            block = int(start_s // block_s)
            versions = [("akai_input", 0, x)] if pair.kind == "akai" else []
            versions.append((pair.source, 1, y))
            for source, label, audio in versions:
                ms = int(start_s * 1000)
                clip_id = f"{source}__{tape_config}__{pair.split}__{pair.number}__{ms:09d}"
                path = out_root / source / pair.split / f"{clip_id}.wav"
                write_audio(path, normalize(audio, sr, target_lufs, peak), sr)
                rows.append(
                    {"clip_id": clip_id, "pair_id": pair.pair_id, "content_group": group,
                     "cv_group": f"{group}/b{block:03d}", "subset": pair.subset,
                     "source": source, "split": pair.split, "label": label,
                     "tape_speed_ips": speed, "tape_config": tape_config,
                     "start_s": float(start_s), "path": str(path)}
                )  # fmt: skip
            kept += 1
        info.update({"windows_kept": kept, "windows_silent": dropped,
                     "minutes_kept": round(kept * clip / sr / 60, 1)})  # fmt: skip
    return rows, info


def summarize(df: pd.DataFrame, infos: list[dict[str, Any]]) -> str:
    lines = ["# Aalto preprocessing", ""]
    lines += ["## Pairs", "", "| Pair | Source | Split | Lag ms | Corr | Drift ms | Clips | "
              "Silent windows | Status |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for i in infos:
        lines.append(
            f"| {i['pair_id']} | {i['source']} | {i['split']} | {i.get('lag_ms', '')} | "
            f"{i.get('corr', 0):.2f} | {i.get('spread_ms', 0):.2f} | {i.get('windows_kept', 0)} | "
            f"{i.get('windows_silent', 0)} | {i['status']} |"
        )
    lines += ["", "## Clips per source, split and label", ""]
    if not df.empty:
        tab = (
            df.groupby(["source", "tape_config", "split", "label"])
            .agg(clips=("clip_id", "size"), cv_groups=("cv_group", "nunique"))
            .reset_index()
        )
        lines += ["| Source | Tape config | Split | Label | Clips | cv_groups |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        lines += [
            f"| {r.source} | {r.tape_config} | {r.split} | {r.label} | {r.clips} | {r.cv_groups} |"
            for r in tab.itertuples()
        ]
    lines += [
        "",
        "Leakage tests passed: no `pair_id` or `content_group` appears in two splits.",
        "",
    ]
    return "\n".join(lines) + "\n"


def resplit(clips: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Splits used for modeling, from ``aalto.split_mode``.

    ``folders``: the dataset's own Train/Val/Test folders.

    ``new_music``: the Akai Train and Val folders hold the same source music (re-recordings), so
    both become training data, grouped by time block across recordings (the same passage stays in
    one CV fold). The Test folder holds different music: clips ending before
    ``new_music_split.val_fraction`` of the recording become validation, clips starting at least
    ``gap_seconds`` later become test, and the gap is dropped (split ``gap``). The cut is the same
    absolute time for every Test-folder recording (both speeds and CHOWTape), so a passage never
    sits in both. Clip ids are unchanged, so cached embeddings stay valid.
    """
    if cfg.get_path("aalto.split_mode", "folders") == "folders":
        return clips
    ns = cfg.get_path("aalto.new_music_split")
    clip_s = float(cfg.get_path("audio.clip_seconds"))
    block_s = float(cfg.get_path("audio.group_block_seconds"))
    df = clips.copy()
    df["folder_split"] = df["split"]
    block = (df["start_s"] // block_s).astype(int).map("{:03d}".format)
    old = df["folder_split"].isin(["train", "val"])
    df.loc[old, "split"] = "train"
    df.loc[old, "cv_group"] = "train_music/b" + block[old]
    new = df["folder_split"] == "test"
    starts = df["start_s"]
    df.loc[new, "cv_group"] = "test_music/b" + block[new]
    if ns.get("segments"):
        # Explicit segments of the Test-folder music, e.g. at source-clip boundaries. A clip goes
        # to a segment's split only if it lies wholly inside it; everything else is "gap".
        df.loc[new, "split"] = "gap"
        df["part"] = ""
        for seg in ns["segments"]:
            a, b = float(seg["start_s"]), float(seg["end_s"])
            inside = new & (starts >= a) & (starts + clip_s <= b)
            df.loc[inside, "split"] = str(seg["split"])
            df.loc[inside, "part"] = str(seg.get("part", ""))
            label = f"test_music/{seg.get('part', '')}/{seg['split']}/b"
            df.loc[inside, "cv_group"] = label + block[inside]
        return df
    akai_end = df[new & df["source"].isin(["akai", "akai_input"])].groupby("pair_id")["start_s"]
    end = float(akai_end.max().median()) + clip_s if len(akai_end) else 0.0
    # An explicit cut (seconds, placed at a source-clip boundary) wins over the fraction
    cut = float(ns["cut_seconds"]) if ns.get("cut_seconds") else float(ns["val_fraction"]) * end
    df.loc[new & (starts + clip_s <= cut), "split"] = "val"
    df.loc[new & (starts + clip_s > cut) & (starts < cut + float(ns["gap_seconds"])), "split"] = (
        "gap"
    )
    df.loc[new & (starts >= cut + float(ns["gap_seconds"])), "split"] = "test"
    return df


def test_segments(cfg: Config, clips: pd.DataFrame) -> list[tuple[float, float]]:
    """Time ranges (s) of the Test-folder recordings that belong to the test split."""
    if cfg.get_path("aalto.split_mode", "folders") == "folders":
        return [(0.0, float("inf"))]
    ns = cfg.get_path("aalto.new_music_split")
    if ns.get("segments"):
        return [(float(s["start_s"]), float(s["end_s"])) for s in ns["segments"]
                if s["split"] == "test"]  # fmt: skip
    df = resplit(clips, cfg)
    t = df[(df["split"] == "test") & (df["folder_split"] == "test")]
    return [(float(t["start_s"].min()), float("inf"))] if len(t) else []


def run(cfg: Config) -> None:
    pairs = find_pairs(cfg)
    if not pairs:
        raise PreprocessError("No complete Aalto pairs found. Run `tapefool download` first.")
    groups = content_groups(cfg)
    out_root = cfg.path("work") / "processed" / "aalto"
    rows: list[dict[str, Any]] = []
    infos = []
    for pair in tqdm(pairs, desc="aalto pairs"):
        group = groups.get((pair.subset, pair.split, pair.number))
        if group is None:
            raise PreprocessError(
                f"{pair.pair_id} has no content_group; re-run `tapefool data-quality`."
            )
        r, info = process_pair(pair, group, cfg, out_root)
        rows += r
        infos.append(info)
        log.info("%s: %s", pair.pair_id, info["status"])
    if not rows:
        worst = ", ".join(f"{i['pair_id']} ({i['status']})" for i in infos[:3])
        raise PreprocessError(f"Every pair was dropped at alignment, e.g. {worst}")
    df = validate_aalto(pd.DataFrame(rows))
    if not (df["source"] == "akai_input").any():
        raise PreprocessError("No clean clips survived preprocessing; see preprocess_aalto.md")
    manifest = cfg.path("work") / MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(manifest, index=False)

    out = cfg.path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    md = summarize(df, infos)
    (out / "preprocess_aalto.md").write_text(md, encoding="utf-8")
    (out / "preprocess_aalto.json").write_text(
        json.dumps(infos, indent=2, default=str), encoding="utf-8"
    )
    write_run_info(out / "preprocess_aalto_run", cfg, "preprocess-aalto",
                   {"clips": len(df), "pairs": len(infos)})  # fmt: skip
    print(md)


__all__ = ["PreprocessError", "chowtape_source", "find_pairs", "run", "xcorr_lag"]

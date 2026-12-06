"""P2/P3 data quality: run before any modeling.

Checks, on the raw extracted files:

- **Missing / unpaired / unreadable files** per subset and split.
- **Format consistency**: sample rate, channels and sample format per subset, so preprocessing
  knows what to standardize; input and target lengths per pair.
- **Bad values**: NaN/inf samples, all-silent files, clipped files.
- **Exact duplicates by content** (hash of the decoded samples, not the file bytes): the same
  clean audio reused across pairs, subsets or tape speeds. Each distinct input gets a
  ``content_group``; if one group spans several splits, that is group leakage and the stage fails.
- **Class balance** per subset, split and tape speed.
- **MUSDB18**: songs missing stems, duplicate mixtures across train/test.

Writes ``outputs/data_quality.{md,json}`` and ``outputs/content_groups.csv`` (used later as the
grouping unit for cross-validation and bootstrap). Exits non-zero on blocking problems.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from tapefool.config import Config
from tapefool.data.layout import find_musdb_songs, find_pair_files, parse_tape_speed
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)


class DataQualityError(RuntimeError):
    """A blocking data-quality problem (for example cross-split leakage)."""


@dataclass
class FileStats:
    path: str
    sr: int
    channels: int
    subtype: str
    frames: int
    content_hash: str
    n_nonfinite: int
    peak: float
    rms_dbfs: float
    clipped_fraction: float


@dataclass
class QualityReport:
    blocking: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sections: dict[str, Any] = field(default_factory=dict)


def content_hash(audio: np.ndarray) -> str:
    """Hash of the samples quantized to 16 bits, so container/header differences don't matter."""
    x = np.clip(np.nan_to_num(np.asarray(audio, dtype=np.float64)), -1, 1)
    q = np.round(x * 32767).astype("<i2")
    return hashlib.sha1(q.tobytes()).hexdigest()[:16]


def file_stats(path: Path, clip_level: float = 0.999) -> FileStats:
    info = sf.info(str(path))
    audio, _ = sf.read(str(path), dtype="float32", always_2d=True)
    finite = np.isfinite(audio)
    clean = np.where(finite, audio, 0.0)
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(clean)))) if clean.size else 0.0
    return FileStats(
        path=str(path),
        sr=info.samplerate,
        channels=info.channels,
        subtype=info.subtype,
        frames=info.frames,
        content_hash=content_hash(clean),
        n_nonfinite=int((~finite).sum()),
        peak=peak,
        rms_dbfs=float(20 * np.log10(rms + 1e-12)),
        clipped_fraction=float(np.mean(np.abs(clean) >= clip_level)) if clean.size else 0.0,
    )


def _probe(
    path: Path, starts_s: list[float], win_s: float, pad_s: float, sr: int, channel: int | None = 0
) -> list[np.ndarray]:
    """Mono windows (with ``pad_s`` margin either side) at ``sr``, for content comparison."""
    from scipy.signal import resample_poly

    out = []
    with sf.SoundFile(str(path)) as f:
        for st in starts_s:
            a = max(0, int((st - pad_s) * f.samplerate))
            f.seek(a)
            x = f.read(int((win_s + 2 * pad_s) * f.samplerate), dtype="float32", always_2d=True)
            x = x[:, min(channel, x.shape[1] - 1)] if channel is not None else x.mean(axis=1)
            x = np.nan_to_num(x)
            out.append(resample_poly(x, sr, f.samplerate).astype(np.float32))
    return out


def near_duplicate_inputs(inputs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cross-split pairs of clean inputs that hold the same music without being identical files.

    Byte-level hashing misses re-recordings or re-renders of the same material. Each input is
    probed with ``quality.near_duplicate.window_s`` windows at fixed fractions of the shortest
    file; for every pair of inputs in different splits, the best normalized cross-correlation
    within ``max_lag_s`` is taken per window, and the median over windows is reported.
    """
    nd = cfg.get_path("quality.near_duplicate", {}) or {}
    sr = int(nd.get("sr", 8000))
    fracs = list(nd.get("positions", [0.1, 0.4, 0.7]))
    rows = inputs.reset_index(drop=True)
    if len(rows) < 2 or rows["split"].nunique() < 2:
        return pd.DataFrame()
    dur = float((rows["frames"] / rows["sr"]).min())
    win = min(float(nd.get("window_s", 10.0)), dur / 4)
    lag = min(float(nd.get("max_lag_s", 1.0)), dur / 8)
    starts = [max(lag, f * (dur - win - lag)) for f in fracs]
    ch = cfg.get_path("aalto.audio_channel", 0)
    probes = {i: _probe(Path(r.path), starts, win, lag, sr, ch) for i, r in rows.iterrows()}
    n_lag = int(lag * sr)
    found = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows.loc[i, "split"] == rows.loc[j, "split"]:
                continue
            scores = []
            for a, b in zip(probes[i], probes[j], strict=True):
                ref = a[n_lag : len(a) - n_lag]
                if len(ref) < 16 or len(b) < len(ref):
                    continue
                num = np.correlate(b, ref, mode="valid")
                energy = np.convolve(b**2, np.ones(len(ref)), mode="valid")
                denom = np.sqrt(energy * float(ref @ ref)) + 1e-12
                scores.append(float(np.max(np.abs(num / denom))))
            if scores:
                found.append(
                    {"a": f"{rows.loc[i, 'subset']}/{rows.loc[i, 'split']}/{rows.loc[i, 'number']}",
                     "b": f"{rows.loc[j, 'subset']}/{rows.loc[j, 'split']}/{rows.loc[j, 'number']}",
                     "split_a": rows.loc[i, "split"], "split_b": rows.loc[j, "split"],
                     "corr": float(np.median(scores))}
                )  # fmt: skip
    return pd.DataFrame(found)


def check_aalto(cfg: Config, rep: QualityReport) -> pd.DataFrame:
    a = cfg["aalto"]
    root = cfg.path("data") / a["raw_subdir"]
    globs = {"akai": a["train_subset_glob"], "chowtape": a["chowtape_subset_glob"]}
    files = find_pair_files(root, globs, list(a["exclude_globs"]))
    if not files:
        rep.blocking.append(f"No Aalto pair files found under {root}. Run `tapefool download`.")
        return pd.DataFrame()

    rows, unreadable = [], []
    for f in tqdm(files, desc="aalto files"):
        try:
            st = file_stats(f.path)
        except (RuntimeError, OSError) as exc:
            unreadable.append(f"{f.path}: {exc}")
            continue
        rows.append(
            {"subset": f.subset, "kind": f.subset_kind, "split": f.split, "number": f.number,
             "role": f.role, "tape_speed_ips": parse_tape_speed(f.subset), **st.__dict__}
        )  # fmt: skip
    df = pd.DataFrame(rows)
    if unreadable:
        rep.blocking.append(f"{len(unreadable)} unreadable Aalto file(s), e.g. {unreadable[0]}")

    # Splits must be the dataset's own three folders
    odd = sorted(set(df["split"]) - {"train", "val", "test"})
    if odd:
        rep.blocking.append(f"Unexpected split folder names: {odd}")

    # Unpaired files
    key = ["subset", "split", "number"]
    roles = df.groupby(key)["role"].apply(set)
    unpaired = roles[roles.apply(len) < 2]
    if len(unpaired):
        rep.warnings.append(f"{len(unpaired)} unpaired file(s); they are dropped from the manifest")

    # Format consistency per subset/role
    fmt = (
        df.groupby(["subset", "role"])
        .agg(sample_rates=("sr", lambda s: sorted(set(s))),
             channels=("channels", lambda s: sorted(set(s))),
             subtypes=("subtype", lambda s: sorted(set(s))))
        .reset_index()
    )  # fmt: skip
    if df["sr"].nunique() > 1:
        rep.warnings.append(
            f"Mixed sample rates {sorted(df['sr'].unique())}; all audio is resampled to "
            f"{cfg.get_path('audio.base_sr')} Hz in preprocessing"
        )

    # Input vs target length per pair
    wide = df.pivot_table(index=key, columns="role", values="frames", aggfunc="first").dropna()
    if not wide.empty:
        diff = (wide["target"] - wide["input"]).abs() / wide["input"].clip(lower=1)
        big = diff[diff > 0.01]
        if len(big):
            rep.warnings.append(
                f"{len(big)} pair(s) differ in length by >1%; alignment trims to the overlap"
            )

    # Bad values
    for col, msg in (("n_nonfinite", "contain NaN/inf samples"),):
        n = int((df[col] > 0).sum())
        if n:
            rep.blocking.append(f"{n} Aalto file(s) {msg}")
    silent = df[df["rms_dbfs"] < float(cfg.get_path("audio.silence_rms_dbfs"))]
    if len(silent):
        rep.warnings.append(f"{len(silent)} near-silent file(s) (whole-file RMS below threshold)")
    clipped = df[df["clipped_fraction"] > 0.001]
    if len(clipped):
        rep.warnings.append(f"{len(clipped)} file(s) with >0.1% clipped samples")

    # Exact duplicates and group leakage: one content_group per distinct clean input
    inputs = df[df["role"] == "input"].copy()
    inputs["content_group"] = "g_" + inputs["content_hash"]
    dup_counts = inputs.groupby("content_group").size()
    n_dup_groups = int((dup_counts > 1).sum())
    if n_dup_groups:
        rep.warnings.append(
            f"{n_dup_groups} clean input(s) are reused in more than one pair (e.g. across tape "
            "speeds); content_group is used as the grouping unit so they never straddle splits"
        )
    spans = inputs.groupby("content_group")["split"].nunique()
    leaked = spans[spans > 1]
    if len(leaked):
        rep.blocking.append(
            f"GROUP LEAKAGE: {len(leaked)} identical clean input(s) appear in more than one "
            "split. Training and test would share audio. See content_groups.csv."
        )
    # Near-duplicates: the same music re-recorded or re-rendered (not byte-identical)
    min_corr = float(cfg.get_path("quality.near_duplicate.min_corr", 0.5))
    near = near_duplicate_inputs(inputs, cfg)
    near_hits = near[near["corr"] >= min_corr] if len(near) else near
    if len(near_hits):
        splits = sorted({f"{r.split_a}/{r.split_b}" for r in near_hits.itertuples()})
        rep.warnings.append(
            f"NEAR-DUPLICATE CONTENT: {len(near_hits)} pair(s) of clean inputs in different splits "
            f"hold the same music (correlation >= {min_corr}; splits {', '.join(splits)}). "
            "Scores on those splits are not measured on new music. See near_duplicates.csv."
        )
    target_dups = df[df["role"] == "target"].groupby("content_hash").size()
    if int((target_dups > 1).sum()):
        rep.warnings.append(f"{int((target_dups > 1).sum())} byte-identical target recordings")

    # Class balance (each complete pair = one clean + one tape clip)
    paired = df.merge(roles[roles.apply(len) == 2].reset_index()[key], on=key, how="inner")
    balance = (
        paired.assign(label=np.where(paired["role"] == "target", "tape", "clean"))
        .groupby(["kind", "tape_speed_ips", "split", "label"], dropna=False)
        .agg(files=("path", "size"), minutes=("frames", "sum"))
        .reset_index()
    )
    balance["minutes"] = (balance["minutes"] / cfg.get_path("audio.base_sr") / 60).round(1)

    rep.sections["aalto"] = {
        "files": len(df),
        "unpaired": [list(i) for i in unpaired.index],
        "formats": fmt.to_dict(orient="records"),
        "class_balance": balance.to_dict(orient="records"),
        "reused_inputs": n_dup_groups,
        "leaked_groups": list(leaked.index),
        "near_duplicates": near.to_dict(orient="records") if len(near) else [],
        "clipped_files": clipped.sort_values("clipped_fraction", ascending=False)[
            ["subset", "split", "number", "role", "clipped_fraction"]
        ].to_dict(orient="records"),
    }
    groups = inputs[["subset", "split", "number", "content_group"]]
    return groups


def check_musdb(cfg: Config, rep: QualityReport) -> None:
    m = cfg["musdb"]
    songs = find_musdb_songs(Path(m["root"]))
    if not any(songs.values()):
        rep.warnings.append("No MUSDB18 songs found (fine if download.datasets excludes musdb)")
        return
    missing, hashes = {}, defaultdict(list)
    for split, dirs in songs.items():
        for d in tqdm(dirs, desc=f"musdb {split}"):
            gone = [s for s in ["mixture", *m["stems"]] if not (d / f"{s}.wav").exists()]
            if gone:
                missing[f"{split}/{d.name}"] = gone
                continue
            info = sf.info(str(d / "mixture.wav"))
            # Hash the first 30 s of the mixture: enough to catch duplicated songs cheaply
            head, _ = sf.read(str(d / "mixture.wav"), frames=30 * info.samplerate, dtype="float32")
            hashes[content_hash(head)].append(f"{split}/{d.name}")
    if missing:
        rep.blocking.append(f"{len(missing)} MUSDB18 song(s) missing mixture or stems")
    dups = {h: v for h, v in hashes.items() if len(v) > 1}
    cross = [v for v in dups.values() if len({x.split("/")[0] for x in v}) > 1]
    if cross:
        rep.blocking.append(f"GROUP LEAKAGE: {len(cross)} MUSDB18 song(s) in both train and test")
    elif dups:
        rep.warnings.append(f"{len(dups)} duplicated MUSDB18 song(s) within a split")
    rep.sections["musdb"] = {
        "songs": {k: len(v) for k, v in songs.items()},
        "missing_files": missing,
        "duplicates": list(dups.values()),
    }


def to_markdown(rep: QualityReport) -> str:
    lines = ["# Data quality report", ""]
    status = "FAIL" if rep.blocking else "PASS"
    lines += [f"**Status: {status}**", ""]
    if rep.blocking:
        lines += ["## Blocking problems", ""] + [f"- {b}" for b in rep.blocking] + [""]
    if rep.warnings:
        lines += ["## Warnings (handled in preprocessing)", ""]
        lines += [f"- {w}" for w in rep.warnings] + [""]
    aalto = rep.sections.get("aalto")
    if aalto:
        lines += ["## Aalto class balance", ""]
        lines += ["| Kind | IPS | Split | Label | Files | Minutes |", "|---|---|---|---|---|---|"]
        for r in aalto["class_balance"]:
            lines.append(
                f"| {r['kind']} | {r['tape_speed_ips']} | {r['split']} | {r['label']} | "
                f"{r['files']} | {r['minutes']} |"
            )
        lines += ["", "## Aalto formats", "", "| Subset | Role | SR | Channels | Format |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for r in aalto["formats"]:
            lines.append(
                f"| {r['subset']} | {r['role']} | {r['sample_rates']} | {r['channels']} | "
                f"{r['subtypes']} |"
            )
        lines.append("")
        if aalto.get("clipped_files"):
            lines += [
                "## Clipped files (> 0.1% of samples at full scale)",
                "",
                "| Subset | Split | Pair | Role | Clipped % |",
                "|---|---|---|---|---|",
            ]
            for r in aalto["clipped_files"]:
                lines.append(
                    f"| {r['subset']} | {r['split']} | {r['number']} | {r['role']} | "
                    f"{100 * r['clipped_fraction']:.2f} |"
                )
            lines.append("")
    musdb = rep.sections.get("musdb")
    if musdb:
        lines += ["## MUSDB18", "", f"Songs: {musdb['songs']}", ""]
    return "\n".join(lines) + "\n"


def run(cfg: Config) -> None:
    rep = QualityReport()
    groups = check_aalto(cfg, rep)
    check_musdb(cfg, rep)
    out = cfg.path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    if not groups.empty:
        groups.to_csv(out / "content_groups.csv", index=False)
    near = pd.DataFrame(rep.sections.get("aalto", {}).get("near_duplicates", []))
    if len(near):
        near.to_csv(out / "near_duplicates.csv", index=False)
    payload = {"blocking": rep.blocking, "warnings": rep.warnings, **rep.sections}
    (out / "data_quality.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    md = to_markdown(rep)
    (out / "data_quality.md").write_text(md, encoding="utf-8")
    write_run_info(out / "data_quality_run", cfg, "data-quality",
                   {"n_blocking": len(rep.blocking), "n_warnings": len(rep.warnings)})  # fmt: skip
    print(md)
    if rep.blocking:
        raise DataQualityError(
            f"{len(rep.blocking)} blocking data-quality problem(s); see {out / 'data_quality.md'}"
        )


__all__ = ["DataQualityError", "content_hash", "file_stats", "run"]

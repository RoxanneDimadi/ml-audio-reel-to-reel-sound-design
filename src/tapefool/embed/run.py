"""P4 embed: run every configured embedder over every clip and cache the embeddings.

Inputs are the Aalto clip manifest (5 s mono clips already loudness-normalized) and the MUSDB18
excerpt manifest (windows read from the original files and normalized the same way, never copied).

Cache layout, one folder per embedder under ``cache/embeddings/<name>/``:

- ``aalto.npz`` and ``musdb.npz``: ``ids`` (clip_id / excerpt_id) and ``X`` (N, dim) float32;
- ``meta.json``: the embedder spec, audio and loudness settings, and their hash. A cache whose hash
  or ids differ from the current config and manifest is recomputed; otherwise it is reused;
- ``zeroshot_text.npz`` (CLAP only): text embeddings of the zero-shot prompts.

An embedder that cannot load (e.g. optional AFx-Rep) is skipped and reported, never faked.
``cache/embeddings/index.json`` lists what is available for ``train-detectors``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from tapefool.config import Config
from tapefool.data.musdb import load_excerpt
from tapefool.embed.base import Embedder, EmbedderUnavailableError, build_embedder
from tapefool.io_audio import read_audio
from tapefool.provenance import resolve_device, set_global_seed, write_run_info

log = logging.getLogger(__name__)

AALTO_MANIFEST = "manifests/aalto_clips.parquet"
MUSDB_MANIFEST = "manifests/musdb_excerpts.parquet"


def embed_dir(cfg: Config, name: str) -> Path:
    return cfg.path("embeddings") / name


def spec_hash(cfg: Config, spec: dict[str, Any]) -> str:
    payload = {
        "spec": {k: v for k, v in spec.items() if k not in {"checkpoint", "checkpoint_url"}},
        "audio": cfg["audio"],
        "loudness": cfg["loudness"],
        "embed": cfg.get("embed", {}),
        # Which channel the Aalto clips were cut from changes the audio, so it invalidates the cache
        "aalto_channel": cfg.get_path("aalto.audio_channel", 0),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def load_cached(folder: Path, dataset: str, ids: list[str], h: str) -> np.ndarray | None:
    meta, npz = folder / "meta.json", folder / f"{dataset}.npz"
    if not (meta.exists() and npz.exists()):
        return None
    if json.loads(meta.read_text(encoding="utf-8")).get("hash") != h:
        return None
    data = np.load(npz, allow_pickle=False)
    if list(data["ids"]) != ids:
        return None
    return data["X"]


def embed_all(
    emb: Embedder, n: int, load: Callable[[int], np.ndarray], sr: int, batch: int, desc: str
) -> np.ndarray:
    out = np.zeros((n, emb.dim), np.float32)
    for start in tqdm(range(0, n, batch), desc=desc):
        idx = range(start, min(n, start + batch))
        x = np.stack([load(i) for i in idx])
        out[start : start + len(idx)] = emb.embed(x, sr)
    if not np.isfinite(out).all():
        raise EmbedderUnavailableError(f"{emb.name} produced NaN/inf embeddings for {desc}")
    return out


def datasets(cfg: Config) -> Iterable[tuple[str, list[str], Callable[[int], np.ndarray]]]:
    sr = int(cfg.get_path("audio.base_sr"))
    aalto = pd.read_parquet(cfg.path("work") / AALTO_MANIFEST)
    paths = aalto["path"].tolist()

    def load_aalto(i: int) -> np.ndarray:
        x, file_sr = read_audio(paths[i], mono=True)
        assert file_sr == sr, (paths[i], file_sr)
        return x[0]

    yield "aalto", aalto["clip_id"].tolist(), load_aalto
    musdb_path = cfg.path("work") / MUSDB_MANIFEST
    if musdb_path.exists():
        musdb = pd.read_parquet(musdb_path)
        rows = list(musdb.itertuples())
        yield "musdb", musdb["excerpt_id"].tolist(), lambda i: load_excerpt(rows[i], cfg)


def run(cfg: Config) -> None:
    set_global_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg.get("device", "auto")))
    sr = int(cfg.get_path("audio.base_sr"))
    batch = int(cfg.get_path("embed.batch_size"))
    data = list(datasets(cfg))
    index: dict[str, Any] = {"available": [], "skipped": {}}
    for spec in cfg["embedders"]:
        name = spec["name"]
        folder = embed_dir(cfg, name)
        h = spec_hash(cfg, spec)
        cached = {ds: load_cached(folder, ds, ids, h) for ds, ids, _ in data}
        emb = None
        if any(v is None for v in cached.values()):
            try:
                kwargs = (
                    {"pad_mode": cfg.get_path("embed.panns_pad_mode")} if "panns" in name else {}
                )
                emb = build_embedder(spec, device=device, **kwargs)
            except EmbedderUnavailableError as exc:
                index["skipped"][name] = str(exc)
                log.warning("Skipping %s: %s", name, exc)
                continue
        folder.mkdir(parents=True, exist_ok=True)
        dims = {}
        for ds, ids, load in data:
            feats = cached[ds]
            if feats is None:
                assert emb is not None
                feats = embed_all(emb, len(ids), load, sr, batch, f"{name} {ds}")
                np.savez(folder / f"{ds}.npz", ids=np.array(ids), X=feats)
            dims[ds] = list(feats.shape)
        zs = cfg.get_path("detector.zero_shot_clap", {})
        if name == "clap_music" and zs.get("enabled") and emb is not None:
            prompts = list(zs["prompts_tape"]) + list(zs["prompts_clean"])
            np.savez(folder / "zeroshot_text.npz", prompts=np.array(prompts),
                     n_tape=len(zs["prompts_tape"]), T=emb.embed_text(prompts),
                     logit_scale=emb.logit_scale)  # fmt: skip
        meta = {"name": name, "hash": h, "spec": spec, "shapes": dims, "device": device}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        index["available"].append(name)
        log.info("%s: %s", name, dims)

    if "mel_baseline" not in index["available"]:
        raise EmbedderUnavailableError("The mel baseline must always be available; see the log.")
    root = cfg.path("embeddings")
    (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    write_run_info(cfg.path("outputs") / "embed_run", cfg, "embed", index)
    print(f"Embeddings: {', '.join(index['available'])}")
    for name, why in index["skipped"].items():
        print(f"Skipped {name}: {why}")


__all__ = ["embed_dir", "run", "spec_hash"]

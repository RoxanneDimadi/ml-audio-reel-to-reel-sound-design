"""Fetch pretrained model weights into ``${CACHE_DIR}/models`` (stage ``fetch-models``).

PANNs' own loader shells out to ``wget`` (absent on Windows and some Macs) and leaves an empty
file behind on failure, so weights are fetched here and passed to the loaders explicitly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from tapefool.config import Config
from tapefool.fetch import download, file_hash
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)


def weight_targets(cfg: Config) -> list[tuple[str, str, Path]]:
    """(embedder name, url, destination) for every embedder with downloadable weights."""
    out = []
    for spec in cfg["embedders"]:
        url, dest = spec.get("checkpoint_url"), spec.get("checkpoint")
        if url and dest:
            out.append((spec["name"], url, Path(dest)))
    return out


def run(cfg: Config) -> None:
    records = {}
    for name, url, dest in weight_targets(cfg):
        if dest.exists() and dest.stat().st_size > 0:
            log.info("%s: already present at %s", name, dest)
        else:
            log.info("%s: downloading %s", name, url)
            download(url, dest, int(cfg.get_path("download.chunk_bytes")))
        records[name] = {"url": url, "path": str(dest), "sha256": file_hash(dest, "sha256")}
    out_dir = cfg.path("cache") / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights.json").write_text(json.dumps(records, indent=2))
    write_run_info(out_dir, cfg, "fetch-models")

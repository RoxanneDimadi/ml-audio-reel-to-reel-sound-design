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
    """(name, url, destination) for every embedder file that must be downloaded."""
    from tapefool.embed.panns import panns_labels_path

    out = []
    for spec in cfg["embedders"]:
        url, dest = spec.get("checkpoint_url"), spec.get("checkpoint")
        if url and dest:
            out.append((spec["name"], url, Path(dest)))
        if spec.get("labels_csv_url"):
            out.append((f"{spec['name']}_labels", spec["labels_csv_url"], panns_labels_path()))
    return out


def run(cfg: Config) -> None:
    records = {}
    for name, url, dest in weight_targets(cfg):
        if dest.exists() and dest.stat().st_size == 0:
            dest.unlink()  # empty leftover from a failed wget inside panns_inference
        if dest.exists():
            log.info("%s: already present at %s", name, dest)
        else:
            log.info("%s: downloading %s", name, url)
            download(url, dest, int(cfg.get_path("download.chunk_bytes")))
        records[name] = {"url": url, "path": str(dest), "sha256": file_hash(dest, "sha256")}
    out_dir = cfg.path("cache") / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    write_run_info(out_dir, cfg, "fetch-models")

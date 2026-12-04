"""Resumable HTTP downloads with progress and checksum verification (no wget/curl needed)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from tqdm import tqdm


class ChecksumError(RuntimeError):
    """A downloaded file does not match its published checksum."""


def file_hash(path: str | Path, algo: str = "md5", chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.new(algo)
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_md5(path: str | Path, expected: str | None) -> str:
    """Return the file's md5; raise ChecksumError if ``expected`` is given and differs."""
    actual = file_hash(path, "md5")
    if expected and actual.lower() != expected.lower():
        raise ChecksumError(
            f"md5 mismatch for {path}: expected {expected}, got {actual}. "
            "Delete the file and download again; do not continue with a corrupt archive."
        )
    return actual


def download(url: str, dest: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> Path:
    """Stream ``url`` to ``dest`` via a ``.part`` file, resuming with an HTTP Range request."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "tapefool-downloader"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - URLs come from config
        if have and resp.status != 206:  # server ignored Range: start over
            have = 0
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) + have if total else None
        mode = "ab" if have else "wb"
        with (
            part.open(mode) as fh,
            tqdm(total=total_bytes, initial=have, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            while block := resp.read(chunk_bytes):
                fh.write(block)
                bar.update(len(block))
    part.rename(dest)
    return dest

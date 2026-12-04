"""Resumable HTTP downloads with progress and checksum verification (no wget/curl needed).

A download only becomes the final file once the byte count matches the server's
Content-Length. Dropped or stalled connections are retried from where they stopped.
"""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

log = logging.getLogger(__name__)


class ChecksumError(RuntimeError):
    """A downloaded file does not match its published checksum."""


class IncompleteDownload(RuntimeError):
    """The server closed the connection before sending the whole file."""


class _Stalled(RuntimeError):
    pass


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
            "The file has the full size, so it is corrupt rather than incomplete. "
            "Rename or remove it and run the download again; do not continue with it."
        )
    return actual


def _stream_once(
    url: str, part: Path, chunk_bytes: int, timeout: float, min_bps: float, stall_window: float
) -> int | None:
    """One connection: append to ``part`` from its current size. Returns the expected total."""
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "tapefool-downloader"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL from config
        if have and resp.status != 206:  # server ignored Range: start over
            have = 0
        length = resp.headers.get("Content-Length")
        total = int(length) + have if length else None
        with (
            part.open("ab" if have else "wb") as fh,
            tqdm(
                total=total, initial=have, unit="B", unit_scale=True, desc=part.name, mininterval=2
            ) as bar,
        ):
            window_start, window_bytes = time.monotonic(), 0
            while block := resp.read(chunk_bytes):
                fh.write(block)
                bar.update(len(block))
                window_bytes += len(block)
                elapsed = time.monotonic() - window_start
                if elapsed >= stall_window:
                    if window_bytes / elapsed < min_bps:
                        raise _Stalled(f"{window_bytes / elapsed / 1e3:.1f} kB/s")
                    window_start, window_bytes = time.monotonic(), 0
        return total


def download(
    url: str,
    dest: str | Path,
    chunk_bytes: int = 1024 * 1024,
    expected_size: int | None = None,
    max_retries: int = 50,
    timeout: float = 60.0,
    min_bps: float = 50_000.0,
    stall_window: float = 120.0,
) -> Path:
    """Stream ``url`` to ``dest`` via ``dest.part``, resuming after drops and stalls.

    The ``.part`` file is renamed to ``dest`` only when its size matches the server's
    Content-Length (or ``expected_size``). A stalled connection (below ``min_bps`` for
    ``stall_window`` seconds) is closed and reopened from the current byte.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    total = expected_size
    for attempt in range(1, max_retries + 1):
        try:
            got = _stream_once(url, part, chunk_bytes, timeout, min_bps, stall_window)
            total = total or got
        except (TimeoutError, _Stalled, OSError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416 and total:
                pass  # range past the end: the file is already complete; check size below
            else:
                wait = min(60, 2**attempt)
                log.warning("%s: connection problem (%s); resuming in %d s (try %d/%d)",
                            dest.name, exc, wait, attempt, max_retries)  # fmt: skip
                time.sleep(wait)
                continue
        size = part.stat().st_size if part.exists() else 0
        if total is None or size == total:
            part.rename(dest)
            return dest
        if size > total:
            raise IncompleteDownload(
                f"{part} has {size} bytes, more than the expected {total}. Rename or remove it "
                "and download again."
            )
        log.warning("%s: got %d of %d bytes; resuming (try %d/%d)",
                    dest.name, size, total, attempt, max_retries)  # fmt: skip
    raise IncompleteDownload(
        f"{dest.name}: still incomplete after {max_retries} tries. Run the download again; "
        f"it resumes from {part}."
    )

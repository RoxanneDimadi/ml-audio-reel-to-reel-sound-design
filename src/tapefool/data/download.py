"""P2 download.

Fetch the Aalto Magnetic Tape Recorder Dataset v1.1.0 (Akai and CHOWTape archives) and MUSDB18-HQ
from Zenodo with resumable downloads, verify each archive's md5 (refusing to continue on a
mismatch), extract them under ``${DATA_DIR}/raw``, and record versions in
``${DATA_DIR}/MANIFEST.json``. Re-runs skip archives that are already verified and extracted.
"""

from __future__ import annotations

import json
import logging
import shutil
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tapefool.config import Config, ConfigError
from tapefool.fetch import download, verify_md5
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)


class DiskSpaceError(RuntimeError):
    """Not enough free disk space for the requested downloads."""


@dataclass
class Archive:
    key: str  # aalto_akai | aalto_chowtape | musdb
    record_id: int
    file: str
    md5: str | None
    url: str
    extract_to: Path
    size: int | None = None


def zenodo_files(api_template: str, record_id: int) -> dict[str, dict[str, Any]]:
    """Map file name -> {size, md5} from the Zenodo records API."""
    url = api_template.format(record_id=record_id)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - URL from config
        record = json.load(resp)
    out = {}
    for f in record.get("files", []):
        checksum = str(f.get("checksum", ""))
        out[f["key"]] = {
            "size": f.get("size"),
            "md5": checksum.removeprefix("md5:") if checksum.startswith("md5:") else None,
        }
    return out


def planned_archives(cfg: Config) -> list[Archive]:
    data = cfg.path("data")
    wanted = list(cfg.get_path("download.datasets"))
    aalto, musdb = cfg["aalto"], cfg["musdb"]
    catalog = {
        "aalto_akai": (aalto, aalto["archives"]["akai"], data / aalto["raw_subdir"]),
        "aalto_chowtape": (aalto, aalto["archives"]["chowtape"], data / aalto["raw_subdir"]),
        "musdb": (musdb, musdb["archive"], Path(musdb["root"])),
    }
    unknown = set(wanted) - set(catalog)
    if unknown:
        raise ConfigError(f"download.datasets has unknown entries: {sorted(unknown)}")
    out = []
    for key in wanted:
        section, spec, dest = catalog[key]
        rid = int(section["record_id"])
        url = section["url_template"].format(record_id=rid, file=spec["file"])
        out.append(Archive(key, rid, spec["file"], spec.get("md5"), url, dest))
    return out


def fill_from_zenodo(cfg: Config, archives: list[Archive]) -> None:
    """Fill missing md5s (required) and sizes (for the disk check) from the Zenodo API."""
    api = cfg.get_path("download.zenodo_api")
    cache: dict[int, dict[str, dict[str, Any]]] = {}
    for a in archives:
        if a.record_id not in cache:
            for attempt in range(1, 6):
                try:
                    cache[a.record_id] = zenodo_files(api, a.record_id)
                    break
                except OSError as exc:
                    if attempt == 5:
                        # Sizes are needed to tell a cut-off file from a finished one: stop.
                        raise ConfigError(
                            f"Could not reach the Zenodo API for record {a.record_id} after 5 "
                            f"tries ({exc}). Check the connection and run the download again."
                        ) from exc
                    log.warning("Zenodo API unreachable (%s); retrying in %d s", exc, 5 * attempt)
                    time.sleep(5 * attempt)
        files = cache[a.record_id]
        meta = files.get(a.file)
        if meta is None:
            raise ConfigError(f"{a.file} is not listed in Zenodo record {a.record_id}")
        a.size = meta["size"]
        if a.md5 is None:
            a.md5 = meta["md5"]
        elif meta["md5"] and meta["md5"] != a.md5:
            raise ConfigError(
                f"Configured md5 for {a.file} ({a.md5}) differs from Zenodo ({meta['md5']})"
            )


def _marker(a: Archive) -> Path:
    return a.extract_to / f".extracted_{a.file}"


def check_disk(archive_dir: Path, archives: list[Archive], max_total_gb: float) -> None:
    """Refuse to start if the archives plus extracted copies would not fit, or exceed the cap."""
    todo = [a for a in archives if not _marker(a).exists()]
    sizes = [a.size or 0 for a in todo]
    total_gb = sum(sizes) / 1e9
    if total_gb > max_total_gb:
        raise DiskSpaceError(
            f"Planned downloads total {total_gb:.1f} GB, above download.max_total_gb "
            f"({max_total_gb}). Confirm with the project owner and raise the cap to continue."
        )
    have = 0
    for a in todo:
        part = archive_dir / (a.file + ".part")
        full = archive_dir / a.file
        if full.exists():
            have += full.stat().st_size
        elif part.exists():
            have += part.stat().st_size
    need = 2 * sum(sizes) - have  # archive + extracted copy, minus what is already on disk
    archive_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(archive_dir).free
    if need > free:
        raise DiskSpaceError(
            f"Need about {need / 1e9:.0f} GB free (archives plus extracted audio) but only "
            f"{free / 1e9:.0f} GB is free on the drive holding {archive_dir}. Point DATA_DIR at "
            "a bigger drive, or set download.datasets to fewer archives (start with aalto_akai)."
        )
    log.info("Disk check: need ~%.0f GB, %.0f GB free", need / 1e9, free / 1e9)


def _safe_target(dest: Path, name: str) -> Path:
    target = (dest / name).resolve()
    if not target.is_relative_to(dest.resolve()):
        raise RuntimeError(f"Archive member escapes the extraction folder: {name}")
    return target


def extract(archive: Path, dest: Path) -> None:
    """Extract a .tar or .zip into ``dest``, rejecting members that escape it."""
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                _safe_target(dest, name)
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            for m in members:
                _safe_target(dest, m.name)
            if hasattr(tarfile, "data_filter"):
                tf.extractall(dest, members=members, filter="data")
            else:  # pragma: no cover - Python without PEP 706 backport
                tf.extractall(dest, members=members)  # noqa: S202 - members checked above
    else:
        raise RuntimeError(f"{archive} is neither a tar nor a zip archive")


def fetch_archive(a: Archive, archive_dir: Path, chunk_bytes: int) -> dict[str, Any]:
    path = archive_dir / a.file
    ok_marker = archive_dir / f".md5ok_{a.file}"
    if _marker(a).exists():
        log.info("%s: already verified and extracted", a.file)
    else:
        part = path.with_name(path.name + ".part")
        if path.exists() and a.size and path.stat().st_size < a.size and not part.exists():
            # A short file left by an older version of this downloader: resume it, don't trust it
            log.warning("%s: only %d of %d bytes; resuming it as %s",
                        a.file, path.stat().st_size, a.size, part.name)  # fmt: skip
            path.rename(part)
        if not path.exists():
            log.info("%s: downloading %s", a.file, a.url)
        download(a.url, path, chunk_bytes, expected_size=a.size)
        if not ok_marker.exists():
            log.info("%s: verifying md5", a.file)
            verify_md5(path, a.md5)
            ok_marker.write_text(a.md5 or "", encoding="utf-8")
        log.info("%s: extracting to %s", a.file, a.extract_to)
        extract(path, a.extract_to)
        _marker(a).write_text(a.md5 or "", encoding="utf-8")
    return {
        **{k: v for k, v in asdict(a).items() if k != "extract_to"},
        "extract_to": str(a.extract_to),
        "archive_path": str(path),
        "md5_verified": True,
    }


def write_manifest(data_dir: Path, entries: list[dict[str, Any]]) -> Path:
    path = data_dir / "MANIFEST.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"archives": {}}
    for e in entries:
        existing["archives"][e["key"]] = e
    existing["updated_utc"] = datetime.now(timezone.utc).isoformat()
    existing["datasets"] = {
        "aalto": "Magnetic Tape Recorder Dataset v1.1.0, Aalto University, CC BY 4.0, "
        "https://doi.org/10.5281/zenodo.8085482",
        "musdb": "MUSDB18-HQ, non-commercial educational use only, "
        "https://doi.org/10.5281/zenodo.3338373",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path


def run(cfg: Config) -> None:
    data_dir = cfg.path("data")
    archive_dir = data_dir / cfg.get_path("download.archives_subdir")
    archives = planned_archives(cfg)
    fill_from_zenodo(cfg, archives)
    check_disk(archive_dir, archives, float(cfg.get_path("download.max_total_gb")))
    chunk = int(cfg.get_path("download.chunk_bytes"))
    entries = []
    for a in archives:
        entries.append(fetch_archive(a, archive_dir, chunk))
        write_manifest(data_dir, entries)  # after each archive, so progress survives a crash
    if not cfg.get_path("download.keep_archives"):
        log.warning("download.keep_archives is false, but archives are never deleted automatically")
    write_run_info(data_dir, cfg, "download", {"archives": [e["file"] for e in entries]})
    log.info("Done. Manifest: %s. Next: tapefool inspect", data_dir / "MANIFEST.json")

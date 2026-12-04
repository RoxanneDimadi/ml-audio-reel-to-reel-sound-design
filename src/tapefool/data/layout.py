"""Discover the on-disk layout of the extracted datasets.

Nothing here assumes exact folder casing or nesting: subsets are found by glob anywhere under the
Aalto root, splits are the folder directly holding each WAV, and pairs are matched by number.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

PAIR_RE = re.compile(r"^(input|target)_(\d+)_?\.wav$", re.IGNORECASE)
SPEED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*IPS", re.IGNORECASE)
SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


@dataclass(frozen=True)
class PairFile:
    subset: str
    subset_kind: str  # akai | chowtape | silence | other
    split: str  # train | val | test | <raw folder name>
    number: str
    role: str  # input | target
    path: Path


def subset_kind(name: str, globs: dict[str, str], exclude: list[str]) -> str | None:
    if any(fnmatch.fnmatch(name, g) for g in exclude):
        return None
    for kind, pattern in globs.items():
        if fnmatch.fnmatch(name, pattern):
            return kind
    return None


def parse_tape_speed(subset: str) -> float | None:
    m = SPEED_RE.search(subset)
    return float(m.group(1)) if m else None


def normalize_split(folder: str) -> str:
    return SPLIT_ALIASES.get(folder.lower(), folder)


def find_pair_files(root: Path, globs: dict[str, str], exclude: list[str]) -> list[PairFile]:
    """Every input_/target_ WAV under a subset folder matching ``globs`` (and not ``exclude``)."""
    out = []
    for wav in sorted(root.rglob("*.wav")):
        m = PAIR_RE.match(wav.name)
        if not m:
            continue
        rel = wav.relative_to(root).parts[:-1]
        subset, kind = None, None
        for part in rel:
            if any(fnmatch.fnmatch(part, g) for g in exclude):
                subset, kind = None, None
                break
            k = subset_kind(part, globs, exclude)
            if k:
                subset, kind = part, k
        if subset is None or kind is None:
            continue
        out.append(
            PairFile(subset, kind, normalize_split(wav.parent.name), m.group(2),
                     m.group(1).lower(), wav)
        )  # fmt: skip
    return out


def find_silence_files(root: Path, glob: str) -> list[Path]:
    return sorted(w for w in root.rglob("*.wav") if any(fnmatch.fnmatch(p, glob) for p in w.parts))


def find_musdb_songs(root: Path) -> dict[str, list[Path]]:
    """{split: [song folders]} for ``train`` and ``test`` (searched up to two levels down)."""
    out: dict[str, list[Path]] = {"train": [], "test": []}
    for split in out:
        for cand in (root / split, *root.glob(f"*/{split}")):
            if cand.is_dir():
                out[split] = sorted(p for p in cand.iterdir() if p.is_dir())
                break
    return out

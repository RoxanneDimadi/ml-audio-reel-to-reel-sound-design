"""P2 download.

Stream Aalto v1.1.0 and MUSDB18-HQ with resume, verify md5, extract, write MANIFEST.json.
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("download", "step 3 (P2)")

"""P4 embed.

Run every configured embedder over every clip, cached by (clip, model, config hash).
Not written yet; see the build order in README.md.
"""

from __future__ import annotations

from tapefool.config import Config
from tapefool.stages import not_implemented


def run(cfg: Config) -> None:
    raise not_implemented("embed", "step 5 (P4)")

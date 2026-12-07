"""AFx-Rep from ST-ITO (Steinmetz et al., ISMIR 2024), optional extra ``afxrep``.

Concatenates the ``mid`` and ``side`` embeddings (512 each) into 1024 dims. If the package or its
weights cannot be loaded, the embedder is reported unavailable with the reason and skipped.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tapefool.embed.base import Embedder, EmbedderUnavailableError


class AfxRep(Embedder):
    name = "afxrep"
    dim = 1024

    def __init__(self, spec: dict[str, Any], device: str = "cpu") -> None:
        super().__init__(spec, device)
        try:
            from st_ito.utils import get_param_embeds, load_param_model
        except ImportError as exc:
            raise EmbedderUnavailableError(
                "st-ito is not installed (install with `uv sync --extra afxrep`)"
            ) from exc
        self._get = get_param_embeds
        self.model = load_param_model(use_gpu=device == "cuda")

    def _embed(self, batch: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.repeat(batch[:, None, :], 2, axis=1))  # (B, 2, T) stereo
        embeds = self._get(x, self.model, self.sr)
        mid, side = embeds["mid"], embeds["side"]
        return torch.cat([mid, side], dim=-1).detach().cpu().numpy()

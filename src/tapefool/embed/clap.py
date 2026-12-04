"""LAION CLAP, music checkpoint (``music_audioset_epoch_15_esc_90.14.pt``, HTSAT-base).

Applies the int16 quantize/dequantize round-trip from the LAION README before embedding.
Also exposes text embeddings for the zero-shot prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tapefool.embed.base import Embedder, WeightsMissing


def int16_roundtrip(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return ((x * 32767.0).astype(np.int16) / 32767.0).astype(np.float32)


class ClapMusic(Embedder):
    name = "clap_music"
    dim = 512

    def __init__(self, spec: dict[str, Any], device: str = "cpu") -> None:
        super().__init__(spec, device)
        ckpt = Path(str(spec.get("checkpoint", "")))
        if not ckpt.is_file():
            raise WeightsMissing(
                f"CLAP checkpoint not found at '{ckpt}'. Download it from "
                f"{spec.get('checkpoint_url', 'https://huggingface.co/lukewys/laion_clap')} "
                "to CLAP_CHECKPOINT_PATH; `tapefool fetch-models` does this."
            )
        import laion_clap

        self.model = laion_clap.CLAP_Module(
            enable_fusion=False, amodel=spec.get("amodel", "HTSAT-base"), device=device
        )
        self.model.load_ckpt(str(ckpt), verbose=False)

    def _embed(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.model.get_audio_embedding_from_data(x=int16_roundtrip(batch), use_tensor=False)
        )

    def embed_text(self, prompts: list[str]) -> np.ndarray:
        return np.asarray(self.model.get_text_embedding(prompts, use_tensor=False))

    @property
    def logit_scale(self) -> float:
        return float(self.model.model.logit_scale_a.exp().item())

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


IGNORABLE_KEYS = ("position_ids",)


def load_clap_weights(module: object, ckpt: Path) -> None:
    """Load a LAION CLAP checkpoint without ``CLAP_Module.load_ckpt``.

    ``load_ckpt`` takes no ``verbose`` argument in 1.1.5, calls ``torch.load`` with the
    ``weights_only=True`` default of torch >= 2.6 (which rejects these checkpoints), and loads
    strictly, which fails on the ``position_ids`` buffer newer transformers no longer store.
    The checkpoint is the published LAION file whose SHA-256 ``fetch-models`` records.
    """
    import torch

    raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)  # noqa: S614
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    state = {k.removeprefix("module."): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.endswith(IGNORABLE_KEYS)}
    result = module.model.load_state_dict(state, strict=False)  # type: ignore[attr-defined]
    missing = [k for k in result.missing_keys if not k.endswith(IGNORABLE_KEYS)]
    unexpected = list(result.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"CLAP checkpoint does not match the model: {len(missing)} missing keys "
            f"(e.g. {missing[:3]}), {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})"
        )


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
        load_clap_weights(self.model, ckpt)

    def _embed(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.model.get_audio_embedding_from_data(x=int16_roundtrip(batch), use_tensor=False)
        )

    def embed_text(self, prompts: list[str]) -> np.ndarray:
        return np.asarray(self.model.get_text_embedding(prompts, use_tensor=False))

    @property
    def logit_scale(self) -> float:
        return float(self.model.model.logit_scale_a.exp().item())

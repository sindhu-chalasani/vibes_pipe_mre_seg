from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import yaml

from src.vibes_pipe.models.builders import build_model


def resolve_device(device: str = "cuda") -> torch.device:
    """Fall back to CPU when CUDA/MPS is requested but not available."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[infer] '{device}' requested but CUDA is not available; using CPU.")
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        print("[infer] 'mps' requested but not available; using CPU.")
        return torch.device("cpu")
    return torch.device(device)


def load_model(
    checkpoint_path: str | Path,
    *,
    cfg: Optional[Dict[str, Any]] = None,
    cfg_path: str | Path | None = None,
    device: str = "cuda",
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    Build the model from the config's `model` section and load a TrainEngine checkpoint.

    The config must describe the same architecture the checkpoint was trained with
    (same feature_channels, latent_dim, inject_latent, ...), otherwise loading fails.

    Returns:
        model in eval mode on `device`, and meta {epoch, val_dice, checkpoint_path, device}
    """
    if cfg is None:
        if cfg_path is None:
            raise ValueError("Pass either cfg or cfg_path.")
        cfg = yaml.safe_load(Path(cfg_path).expanduser().read_text())

    dev = resolve_device(device)
    model = build_model(cfg)

    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=True)
    # TrainEngine saves {epoch, model_state_dict, optimizer_state_dict, val_dice};
    # also accept a bare state_dict
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict, strict=True)

    model.to(dev)
    model.eval()

    meta = {
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_dice": ckpt.get("val_dice") if isinstance(ckpt, dict) else None,
        "checkpoint_path": str(ckpt_path),
        "device": str(dev),
    }
    return model, meta

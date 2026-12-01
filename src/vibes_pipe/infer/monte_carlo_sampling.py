"""
Monte Carlo sampling for ProbUNet3D.

Each MC sample draws one latent z from the prior p(z|x) and runs the full
segmentation path with that z. A deterministic model (inject_latent=False)
has nothing to sample, so it always returns a single sample.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

from src.vibes_pipe.metric.uncertainty_metric import calculate_uncertainty_metrics


def _pad_to_multiple(x: torch.Tensor, multiple: int = 16):
    """Zero-pad the spatial dims of [B, C, *spatial] up to a multiple of `multiple`."""
    spatial = tuple(x.shape[2:])
    pads = []
    for s in reversed(spatial):  # F.pad wants the last dim first
        pads += [0, (-s) % multiple]
    return F.pad(x, pads), spatial


def _forward(model, x, z, window_size, overlap):
    if window_size is None:
        xp, spatial = _pad_to_multiple(x)
        logits = model(xp, sample_z=z)
        return logits[(..., *[slice(0, s) for s in spatial])]

    # z is fixed for the whole volume, so every window sees the same latent
    return sliding_window_inference(
        x,
        roi_size=tuple(window_size),
        sw_batch_size=1,
        predictor=lambda patch: model(patch, sample_z=z),
        overlap=overlap,
    )


@torch.no_grad()
def monte_carlo_sampling(
    model,
    image: torch.Tensor,
    n_samples: int = 6,
    window_size: Optional[Sequence[int]] = None,
    overlap: float = 0.25,
) -> Dict[str, Any]:
    """
    Args:
        model: ProbUNet3D (probabilistic or deterministic)
        image: [1, C, H, W, D] tensor already on the model's device
        n_samples: number of latent draws (ignored for deterministic models)
        window_size: None = full volume (auto-padded to a multiple of 16),
                     otherwise sliding-window ROI size, e.g. (96, 96, 48)

    Returns:
        mean:        [1, C, H, W, D] mean probability
        samples:     [K, 1, C, H, W, D] per-sample probabilities
        uncertainty: dict from calculate_uncertainty_metrics (predictive_entropy, std, ged, ...)
        latent:      [K, latent_dim] drawn z, or None for deterministic models
    """
    if image.shape[0] != 1:
        raise ValueError(f"monte_carlo_sampling expects batch size 1, got {image.shape[0]}")

    model.eval()
    probabilistic = getattr(model, "inject_latent", False)
    k = n_samples if probabilistic else 1

    samples, latents = [], []
    for _ in range(k):
        z = None
        if probabilistic:
            mu_p, logvar_p = model.prior_net(image)
            z = mu_p + torch.exp(0.5 * logvar_p) * torch.randn_like(mu_p)
            latents.append(z[0].cpu().numpy())

        logits = _forward(model, image, z, window_size, overlap)
        samples.append(torch.sigmoid(logits.float()).cpu().numpy())

    samples = np.stack(samples).astype(np.float32)  # [K, 1, C, H, W, D]
    mean_pred = samples.mean(axis=0)
    std_pred = samples.std(axis=0)

    return {
        "mean": mean_pred,
        "samples": samples,
        "uncertainty": calculate_uncertainty_metrics(samples, mean_pred, std_pred),
        "latent": np.stack(latents) if latents else None,
    }

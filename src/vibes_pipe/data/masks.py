"""
Mask conversions.

Some datasets store hand-drawn *exclusion* masks (maskx): regions to remove from
a thresholded image, e.g. eyes / face tissue that survives an intensity cutoff.
The brain mask is then: not background AND not excluded.
"""

from __future__ import annotations

import numpy as np


def otsu_threshold(volume: np.ndarray, bins: int = 256) -> float:
    """Otsu's intensity threshold over the whole volume."""
    hist, edges = np.histogram(volume, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return float(centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def real_mask_from_exclusion(image: np.ndarray, maskx: np.ndarray) -> np.ndarray:
    """
    real_mask = abs(1 - maskx) AND (image > Otsu threshold), as uint8 {0, 1}.

    `image` and `maskx` must have the same shape and orientation (t2stack.mat).
    """
    if image.shape != maskx.shape:
        raise ValueError(f"image {image.shape} and maskx {maskx.shape} shapes differ")
    keep = np.abs(1 - maskx.astype(np.float64)) > 0.5
    foreground = image > otsu_threshold(image)
    return (keep & foreground).astype(np.uint8)

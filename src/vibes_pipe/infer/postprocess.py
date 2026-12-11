"""
Clean-up of a predicted binary brain mask.

    keep_largest  keep only the largest connected blob (drops stray islands, e.g. in the
                  skull or neck)
    min_size      alternatively, drop only blobs smaller than this many voxels
    fill_holes    "3d": fill cavities fully enclosed in 3-D
                  "2d": fill holes slice by slice (axis 2), more aggressive: also fills
                        regions only enclosed within a slice, e.g. ventricles

Whether each step helps depends on what the GT includes (a GT without ventricles is hurt
by "2d" filling), so measure first: scripts/eval_postprocess.py.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import ndimage

_CONN26 = ndimage.generate_binary_structure(3, 3)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask, structure=_CONN26)
    if n <= 1:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    labels, n = ndimage.label(mask, structure=_CONN26)
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def fill_holes(mask: np.ndarray, mode: str = "3d") -> np.ndarray:
    if mode == "3d":
        return ndimage.binary_fill_holes(mask)
    if mode == "2d":
        out = mask.astype(bool).copy()
        for k in range(out.shape[2]):
            out[:, :, k] = ndimage.binary_fill_holes(out[:, :, k])
        return out
    raise ValueError(f"fill_holes must be '3d', '2d' or false, got {mode!r}")


def postprocess_mask(
    mask: np.ndarray,
    keep_largest: bool = False,
    min_size: int = 0,
    fill_holes_mode: Optional[str] = None,
) -> np.ndarray:
    out = np.asarray(mask) > 0
    if keep_largest:
        out = keep_largest_component(out)
    elif min_size > 0:
        out = remove_small_components(out, min_size)
    if fill_holes_mode:
        out = fill_holes(out, fill_holes_mode)
    return out.astype(np.uint8)


def postprocess_from_cfg(mask: np.ndarray, cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """Apply the `inference.postprocess` YAML section; None/empty = unchanged."""
    cfg = cfg or {}
    fh = cfg.get("fill_holes") or None
    if fh is True:
        fh = "3d"
    return postprocess_mask(
        mask,
        keep_largest=bool(cfg.get("keep_largest", False)),
        min_size=int(cfg.get("min_size", 0) or 0),
        fill_holes_mode=fh,
    )


def is_enabled(cfg: Optional[Dict[str, Any]]) -> bool:
    cfg = cfg or {}
    return bool(cfg.get("keep_largest") or cfg.get("min_size") or cfg.get("fill_holes"))

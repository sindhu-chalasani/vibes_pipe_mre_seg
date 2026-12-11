"""
Scoring saved inference outputs against the manifest's GT, without re-running the model.
Shared by scripts/compare_runs.py, scripts/eval_postprocess.py and scripts/lab_runbook.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.vibes_pipe.data.io_mat import find_primary_array, load_mat_dict
from src.vibes_pipe.infer.engine import SURFACE_TOLERANCE_MM, _dice, _resize
from src.vibes_pipe.metric.eval_metrics import hd95, surface_dice


def load_manifest(manifest_path: str | Path) -> Tuple[List[Dict[str, Any]], Path]:
    """(pairs, workspace_root). A relative or missing workspace_root falls back to the
    manifest's own folder, which is where workspace_prep puts it."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    m = json.loads(manifest_path.read_text())
    ws = Path(m.get("workspace_root") or manifest_path.parent).expanduser()
    if not ws.is_absolute() or not ws.exists():
        ws = manifest_path.parent
    return m.get("pairs", []), ws


def load_gt(pair: Dict[str, Any], ws: Path, shape: Sequence[int]) -> Optional[np.ndarray]:
    """GT(human) as a bool array resized (nearest) to `shape`, or None if missing."""
    entry = pair.get("files", {}).get("GT(human)")
    if not entry:
        return None
    path = ws / entry["dst"]
    if not path.exists():
        return None
    gt = find_primary_array(load_mat_dict(path), mat_path=path).astype(np.float32)
    if tuple(gt.shape) != tuple(shape):
        gt = _resize(gt[None, None], shape, mode="nearest")[0, 0]
    return gt > 0.5


def spacing_of(pair: Dict[str, Any], shape: Sequence[int]) -> Optional[List[float]]:
    geo = (pair.get("meta") or {}).get("geometry_preprocess") or {}
    sp = geo.get("orig_t2stack_spacing")
    if sp and len(sp) == len(shape) and all(float(x) > 0 for x in sp):
        return [float(x) for x in sp]
    return None


def score(pred: np.ndarray, gt: np.ndarray, spacing: Optional[Sequence[float]]) -> Dict[str, Optional[float]]:
    pred = np.asarray(pred) > 0
    tol = SURFACE_TOLERANCE_MM if spacing else 1.0
    return {
        "dice": _dice(pred, gt),
        "hd95": hd95(pred, gt, spacing),
        "surface_dice": surface_dice(pred, gt, spacing, tolerance=tol),
    }


def load_pred(run_dir: Path, subject_id: str) -> Optional[np.ndarray]:
    """pred_mask.npy if present, else prob_map.npy > 0.5."""
    d = Path(run_dir) / subject_id
    if (d / "pred_mask.npy").exists():
        return np.load(d / "pred_mask.npy") > 0
    if (d / "prob_map.npy").exists():
        p = np.load(d / "prob_map.npy")
        return (p[0] if p.ndim == 4 else p) > 0.5
    return None

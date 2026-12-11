"""
InferenceEngine: run MC inference over one manifest split and write the
per-subject outputs the GUI reads (gui/backend/services/output_reader.py):

    <save_dir>/<id>/prob_map.npy|.mat    mean probability   [C, H, W, D] float32
    <save_dir>/<id>/pred_mask.npy|.mat   thresholded mask   [H, W, D]    uint8
    <save_dir>/<id>/mc_samples.npy       all MC samples     [K, C, H, W, D] float32
    <save_dir>/<id>/meta.json            id, scanner_type, dice, n_mc_samples, mean_entropy, ged, ...
    <save_dir>/summary.json              aggregate metrics

Predictions are resized back to the subject's original t2stack shape (from the
manifest) so they line up voxel-for-voxel with t2stack.mat and GT(human).mat.
"""

from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import zlib

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.vibes_pipe.data.dataset import ManifestDataset
from src.vibes_pipe.data.io_mat import load_mat_dict, find_primary_array
from src.vibes_pipe.infer.monte_carlo_sampling import monte_carlo_sampling
from src.vibes_pipe.infer.postprocess import is_enabled, postprocess_from_cfg
from src.vibes_pipe.metric.eval_metrics import hd95, surface_dice

SURFACE_TOLERANCE_MM = 2.0   # surface Dice counts boundary voxels within 2 mm as agreeing


def _dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    pred = pred > 0.5
    gt = gt > 0.5
    return float((2.0 * np.logical_and(pred, gt).sum() + eps) / (pred.sum() + gt.sum() + eps))


def _resize(vol: np.ndarray, shape: Sequence[int], mode: str) -> np.ndarray:
    """Resize the last 3 dims of [N, C, H, W, D] to `shape`."""
    if tuple(vol.shape[-3:]) == tuple(shape):
        return vol
    t = torch.from_numpy(vol)
    if mode == "nearest":
        out = F.interpolate(t, size=tuple(shape), mode="nearest")
    else:
        # align_corners=True matches scipy.ndimage.zoom used by Preprocessor
        out = F.interpolate(t, size=tuple(shape), mode="trilinear", align_corners=True)
    return out.numpy()


class InferenceEngine:
    def __init__(
        self,
        model: torch.nn.Module,
        dataset: ManifestDataset,
        save_dir: str | Path,
        device: torch.device | str = "cuda",
        checkpoint_meta: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.dataset = dataset
        self.save_dir = Path(save_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.checkpoint_meta = checkpoint_meta or {}

        self._pairs = {str(p.get("id")): p for p in dataset.manifest.get("pairs", [])}

    def _orig_shape(self, subject_id: str) -> Optional[List[int]]:
        pair = self._pairs.get(subject_id, {})
        geo = (pair.get("meta") or {}).get("geometry_preprocess") or {}
        shape = geo.get("orig_t2stack_shape")
        return [int(s) for s in shape] if shape and len(shape) == 3 else None

    def _spacing(self, subject_id: str, shape: Sequence[int]) -> Optional[List[float]]:
        """Original voxel spacing (mm) from the manifest, if it matches the volume's rank."""
        pair = self._pairs.get(subject_id, {})
        geo = (pair.get("meta") or {}).get("geometry_preprocess") or {}
        sp = geo.get("orig_t2stack_spacing")
        if sp and len(sp) == len(shape) and all(float(x) > 0 for x in sp):
            return [float(x) for x in sp]
        return None

    def _load_gt(self, subject_id: str) -> Optional[np.ndarray]:
        gt_entry = self._pairs.get(subject_id, {}).get("files", {}).get("GT(human)")
        if not gt_entry:
            return None
        gt_path = self.dataset.workspace_root / gt_entry["dst"]
        if not gt_path.exists():
            return None
        return find_primary_array(load_mat_dict(gt_path), mat_path=gt_path).astype(np.float32)

    def run_inference(
        self,
        n_mc_samples: int = 6,
        calculate_metrics: bool = True,
        save_predictions: bool = True,
        threshold: float = 0.5,
        window_size: Optional[Sequence[int]] = None,
        postprocess: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = 0,
    ) -> Dict[str, Any]:
        """postprocess: optional clean-up of pred_mask (see infer/postprocess.py). prob_map
        and mc_samples are always saved raw; meta.json keeps both dice and dice_raw."""
        postprocess = postprocess if is_enabled(postprocess) else None
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model.to(self.device)
        self.model.eval()

        per_subject = []
        pbar = tqdm(range(len(self.dataset)), desc=f"Inference ({self.dataset.split})")

        for idx in pbar:
            item = self.dataset[idx]
            sid = item["id"]
            x = item["image"].unsqueeze(0).to(self.device)

            if seed is not None:
                # per-subject seed: same checkpoint -> same samples, whatever the subject order
                torch.manual_seed(seed + zlib.crc32(str(sid).encode()))
            mc = monte_carlo_sampling(self.model, x, n_samples=n_mc_samples, window_size=window_size)

            # back to the original t2stack grid
            model_shape = list(mc["samples"].shape[-3:])
            orig_shape = self._orig_shape(sid) or model_shape
            samples = _resize(mc["samples"][:, 0], orig_shape, mode="trilinear")  # [K, C, H, W, D]
            prob_map = samples.mean(axis=0)                                       # [C, H, W, D]
            raw_mask = (prob_map[0] > threshold).astype(np.uint8)                 # [H, W, D]
            pred_mask = postprocess_from_cfg(raw_mask, postprocess) if postprocess else raw_mask

            dice, dice_raw, sample_dice = None, None, None
            hd, sdice = None, None
            spacing = self._spacing(sid, pred_mask.shape)
            if calculate_metrics:
                gt = self._load_gt(sid)
                if gt is not None:
                    if gt.shape != pred_mask.shape:
                        gt = _resize(gt[None, None], pred_mask.shape, mode="nearest")[0, 0]
                    dice = _dice(pred_mask, gt)
                    dice_raw = _dice(raw_mask, gt)
                    # boundary metrics: mm if spacing is known, voxels otherwise
                    hd = hd95(pred_mask, gt > 0.5, spacing)
                    tol = SURFACE_TOLERANCE_MM if spacing else 1.0
                    sdice = surface_dice(pred_mask, gt > 0.5, spacing, tolerance=tol)
                    sample_dice = [_dice(s[0] > threshold, gt) for s in samples]

            unc = mc["uncertainty"]
            meta = {
                "id": sid,
                "split": self.dataset.split,
                "scanner_type": item.get("scanner_type"),
                "dice": dice,
                "dice_raw": dice_raw,              # before post-processing (= dice if none)
                "hd95": hd,                        # mm (voxels if spacing_mm is null); lower is better
                "surface_dice": sdice,             # boundary agreement within 2 mm (1 voxel w/o spacing)
                "spacing_mm": spacing,
                "postprocess": postprocess,
                "sample_dice": sample_dice,
                "n_mc_samples": int(samples.shape[0]),
                # uncertainty is computed at model resolution, before resizing back
                "mean_entropy": float(np.mean(unc["predictive_entropy"])),
                "mean_std": float(np.mean(unc["std"])),
                "ged": float(unc["ged"]),
                "sample_diversity": float(unc["sample_diversity"]),
                "threshold": threshold,
                "orig_shape": orig_shape,
                "model_shape": model_shape,
                "latent": mc["latent"].tolist() if mc["latent"] is not None else None,
                "checkpoint": self.checkpoint_meta.get("checkpoint_path"),
                "checkpoint_epoch": self.checkpoint_meta.get("epoch"),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }

            sub_dir = self.save_dir / sid
            sub_dir.mkdir(parents=True, exist_ok=True)
            if save_predictions:
                np.save(sub_dir / "prob_map.npy", prob_map.astype(np.float32))
                np.save(sub_dir / "pred_mask.npy", pred_mask)
                np.save(sub_dir / "mc_samples.npy", samples.astype(np.float32))
                sio.savemat(str(sub_dir / "prob_map.mat"), {"prob_map": prob_map.astype(np.float32)}, do_compression=True)
                sio.savemat(str(sub_dir / "pred_mask.mat"), {"pred_mask": pred_mask}, do_compression=True)
            (sub_dir / "meta.json").write_text(json.dumps(meta, indent=2))

            per_subject.append(meta)
            if dice is not None:
                pbar.set_postfix({"dice": f"{dice:.4f}", "ged": f"{meta['ged']:.4f}"})

        summary = self._summarize(per_subject, n_mc_samples, threshold)
        summary["postprocess"] = postprocess
        (self.save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    def _summarize(self, per_subject: List[Dict[str, Any]], n_mc_samples: int, threshold: float) -> Dict[str, Any]:
        def stats(key):
            vals = [m[key] for m in per_subject if m.get(key) is not None]
            if not vals:
                return None
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

        return {
            "split": self.dataset.split,
            "n_subjects": len(per_subject),
            "n_mc_samples": n_mc_samples,
            "threshold": threshold,
            "checkpoint": self.checkpoint_meta,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "metrics": {k: stats(k) for k in ("dice", "dice_raw", "hd95", "surface_dice", "ged", "mean_entropy", "mean_std", "sample_diversity")},
            "subjects": [
                {k: m[k] for k in ("id", "scanner_type", "dice", "dice_raw", "hd95", "surface_dice", "ged", "mean_entropy")} for m in per_subject
            ],
        }

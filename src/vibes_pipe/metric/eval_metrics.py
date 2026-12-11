import torch
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from typing import Dict, Any, Optional, Sequence


# ---------------------------------------------------------------------------
# Boundary metrics on numpy masks (used by inference and the comparison script).
# spacing = voxel size per axis in mm; distances are in mm (voxels if spacing is None).
# ---------------------------------------------------------------------------

def _surface(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels: in the mask, with at least one face-neighbour outside it."""
    struct = generate_binary_structure(mask.ndim, 1)
    return mask & ~binary_erosion(mask, structure=struct, border_value=0)


def _surface_distances(pred: np.ndarray, gt: np.ndarray, spacing: Optional[Sequence[float]]):
    """(distances pred-surface -> gt-surface, gt-surface -> pred-surface), or None if either is empty."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    sp, sg = _surface(pred), _surface(gt)
    if not sp.any() or not sg.any():
        return None
    sampling = None if spacing is None else tuple(float(x) for x in spacing)
    d_to_gt = distance_transform_edt(~sg, sampling=sampling)
    d_to_pred = distance_transform_edt(~sp, sampling=sampling)
    return d_to_gt[sp], d_to_pred[sg]


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: Optional[Sequence[float]] = None) -> Optional[float]:
    """95th-percentile symmetric Hausdorff distance. None if either mask is empty."""
    d = _surface_distances(pred, gt, spacing)
    if d is None:
        return None
    return float(max(np.percentile(d[0], 95), np.percentile(d[1], 95)))


def surface_dice(pred: np.ndarray, gt: np.ndarray, spacing: Optional[Sequence[float]] = None,
                 tolerance: float = 1.0) -> Optional[float]:
    """Normalised surface Dice: fraction of both surfaces within `tolerance` (mm, or voxels
    without spacing) of the other surface. 1.0 = boundaries agree everywhere."""
    d = _surface_distances(pred, gt, spacing)
    if d is None:
        return None
    a, b = d
    return float(((a <= tolerance).sum() + (b <= tolerance).sum()) / (a.size + b.size))


class DiceScore:
    """Compute Dice Score (F1 score for segmentation)."""
    
    def __init__(self, smooth: float = 1e-6, per_class: bool = True):
        self.smooth = smooth
        self.per_class = per_class
    
    def __call__(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: [B, C, ...] predictions (binary or probabilities)
            target: [B, C, ...] ground truth
        Returns:
            dice: scalar or [C] if per_class=True
        """
        # Ensure binary
        if pred.max() > 1.0:
            pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        
        # Flatten spatial dimensions
        pred_flat = pred.flatten(2)      # [B, C, N]
        target_flat = target.flatten(2)  # [B, C, N]
        
        intersection = (pred_flat * target_flat).sum(dim=2)  # [B, C]
        pred_sum = pred_flat.sum(dim=2)                      # [B, C]
        target_sum = target_flat.sum(dim=2)                  # [B, C]
        
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        
        if self.per_class:
            return dice.mean(dim=0)  # [C]
        else:
            return dice.mean()  # scalar


class IoU:
    """Intersection over Union (Jaccard Index)."""
    
    def __init__(self, smooth: float = 1e-6):
        self.smooth = smooth
    
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.max() > 1.0:
            pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        
        pred_flat = pred.flatten(2)
        target_flat = target.flatten(2)
        
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2) - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return iou.mean()


class HausdorffDistance:
    """HD95 between binary tensors; thin wrapper around hd95()."""

    def __init__(self, percentile: float = 95.0):
        if percentile != 95.0:
            raise ValueError("only the 95th percentile is supported")
        self.percentile = percentile

    def __call__(self, pred: torch.Tensor, target: torch.Tensor, spacing: Optional[tuple] = None) -> float:
        v = hd95(pred.cpu().numpy(), target.cpu().numpy(), spacing)
        return float("inf") if v is None else v


class SurfaceDice:
    """Normalized surface Dice between binary tensors; thin wrapper around surface_dice()."""

    def __init__(self, tolerance: float = 1.0):
        self.tolerance = tolerance

    def __call__(self, pred: torch.Tensor, target: torch.Tensor, spacing: Optional[tuple] = None) -> float:
        v = surface_dice(pred.cpu().numpy(), target.cpu().numpy(), spacing, self.tolerance)
        return 0.0 if v is None else v


class SegmentationMetrics:
    """Comprehensive evaluation metrics for segmentation."""
    
    def __init__(
        self,
        metrics: list = ['dice', 'iou', 'hausdorff', 'surface_dice'],
        spacing: Optional[tuple] = None
    ):
        self.spacing = spacing
        self.metrics_to_compute = metrics
        
        self.dice = DiceScore(per_class=False)
        self.iou = IoU()
        self.hausdorff = HausdorffDistance()
        self.surface_dice = SurfaceDice()
    
    def __call__(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute all requested metrics.
        
        Args:
            pred: [B, C, D, H, W] or [B, C, H, W] predictions
            target: [B, C, D, H, W] or [B, C, H, W] ground truth
        Returns:
            Dictionary of metric values
        """
        results = {}
        
        if 'dice' in self.metrics_to_compute:
            results['dice'] = float(self.dice(pred, target).item())
        
        if 'iou' in self.metrics_to_compute:
            results['iou'] = float(self.iou(pred, target).item())
        
        # For HD and Surface Dice, process first sample only (expensive)
        if 'hausdorff' in self.metrics_to_compute or 'surface_dice' in self.metrics_to_compute:
            pred_binary = (torch.sigmoid(pred[0, 0]) > 0.5).cpu()
            target_binary = target[0, 0].cpu()
            
            if 'hausdorff' in self.metrics_to_compute:
                results['hausdorff95'] = self.hausdorff(pred_binary, target_binary, self.spacing)
            
            if 'surface_dice' in self.metrics_to_compute:
                results['surface_dice'] = self.surface_dice(pred_binary, target_binary, self.spacing)
        
        return results
from datetime import datetime

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..config import get_config
from ..services import output_reader, manifest_reader

router = APIRouter(prefix="/api/subjects", tags=["export"])

THRESHOLD = 0.5


class ExportRequest(BaseModel):
    sample_index: int


def _require_workspace():
    cfg = get_config()
    if not cfg.workspace_root:
        raise HTTPException(status_code=503, detail="WORKSPACE_ROOT not configured — export disabled.")
    if not cfg.manifest_path:
        raise HTTPException(status_code=503, detail="MANIFEST_PATH not configured — cannot determine split.")
    return cfg


@router.post("/{subject_id}/set-pseudo-gt")
def set_pseudo_gt(subject_id: str, body: ExportRequest):
    """Write the chosen MC sample as <workspace_root>/<split>/<id>/pseudo_mask.mat (+ .json info)."""
    cfg = _require_workspace()

    samples = output_reader.load_npy_volume(cfg.output_dir, subject_id, "mc_samples.npy")
    if samples is None:
        raise HTTPException(status_code=404, detail="mc_samples.npy not found.")

    k = body.sample_index
    if k < 0 or k >= samples.shape[0]:
        raise HTTPException(status_code=400, detail=f"sample_index {k} out of range (n={samples.shape[0]}).")

    chosen = samples[k]  # [C,H,W,D] or [H,W,D]
    if chosen.ndim == 4:
        chosen = chosen[0]
    mask = (chosen > THRESHOLD).astype(np.uint8)

    entry = manifest_reader.get_subject_manifest_entry(cfg.manifest_path, subject_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Subject '{subject_id}' not in manifest.")
    split = entry.get("split", "train")

    info = {
        "sample_index": k,
        "threshold": THRESHOLD,
        "source_output_dir": str(cfg.output_dir),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    written_path = manifest_reader.write_pseudo_gt(cfg.workspace_root, split, subject_id, mask, info)

    return {"written_path": str(written_path), "subject_id": subject_id, "pseudo_gt": info}


@router.delete("/{subject_id}/pseudo-gt")
def delete_pseudo_gt(subject_id: str):
    """Undo an export: remove pseudo_mask.mat and its .json info."""
    cfg = _require_workspace()
    if not manifest_reader.remove_pseudo_gt(cfg.manifest_path, cfg.workspace_root, subject_id):
        raise HTTPException(status_code=404, detail=f"No pseudo-GT exported for '{subject_id}'.")
    return {"subject_id": subject_id, "removed": True}

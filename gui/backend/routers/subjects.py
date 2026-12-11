from fastapi import APIRouter, HTTPException
from ..config import get_config
from ..services import output_reader, manifest_reader

router = APIRouter(prefix="/api/subjects", tags=["subjects"])


def _enrich(cfg, s: dict) -> dict:
    """Add stiffness availability and pseudo-GT export status from the workspace."""
    s["stiffness_available"] = False
    s["pseudo_gt"] = None
    if cfg.manifest_path and cfg.workspace_root:
        try:
            p = manifest_reader.get_stiffness_path(cfg.manifest_path, cfg.workspace_root, s["id"])
            s["stiffness_available"] = p is not None and p.exists()
        except Exception:
            pass
        try:
            s["pseudo_gt"] = manifest_reader.read_pseudo_gt_info(cfg.manifest_path, cfg.workspace_root, s["id"])
        except Exception:
            pass
    return s


@router.get("")
def list_subjects():
    cfg = get_config()
    return [_enrich(cfg, s) for s in output_reader.list_subjects(cfg.output_dir)]


@router.get("/{subject_id}")
def get_subject(subject_id: str):
    cfg = get_config()
    detail = output_reader.get_subject(cfg.output_dir, subject_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Subject '{subject_id}' not found in output dir.")
    # the slice scrubber needs the volume shape to size its range
    detail["prob_shape"] = output_reader.npy_shape(cfg.output_dir, subject_id, "prob_map.npy")
    return _enrich(cfg, detail)

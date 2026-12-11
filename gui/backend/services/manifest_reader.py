from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import scipy.io as sio


def _load_manifest(manifest_path: Path) -> dict:
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_subject_manifest_entry(manifest_path: Path, subject_id: str) -> dict | None:
    manifest = _load_manifest(manifest_path)
    for pair in manifest.get("pairs", []):
        if str(pair.get("id")) == str(subject_id):
            return pair
    return None


def _resolve(workspace_root: Path, dst_rel: str) -> Path:
    return (workspace_root / Path(dst_rel)).resolve()


def get_raw_image_path(manifest_path: Path, workspace_root: Path, subject_id: str) -> Path | None:
    entry = get_subject_manifest_entry(manifest_path, subject_id)
    if entry is None:
        return None
    files = entry.get("files", {})
    t2 = files.get("t2stack")
    if t2 is None:
        return None
    return _resolve(workspace_root, t2["dst"])


def get_gt_path(manifest_path: Path, workspace_root: Path, subject_id: str) -> Path | None:
    entry = get_subject_manifest_entry(manifest_path, subject_id)
    if entry is None:
        return None
    files = entry.get("files", {})
    gt = files.get("GT(human)")
    if gt is None:
        return None
    return _resolve(workspace_root, gt["dst"])


def get_stiffness_path(manifest_path: Path, workspace_root: Path, subject_id: str) -> Path | None:
    entry = get_subject_manifest_entry(manifest_path, subject_id)
    if entry is None:
        return None
    files = entry.get("files", {})
    nli = files.get("NLI_output")
    if nli is None:
        return None
    return _resolve(workspace_root, nli["dst"])


# Must match ManifestDataset's default pseudo_suffix (src/vibes_pipe/data/dataset.py)
PSEUDO_GT_NAME = "pseudo_mask.mat"
PSEUDO_GT_INFO = "pseudo_mask.json"


def get_pseudo_gt_paths(manifest_path: Path, workspace_root: Path, subject_id: str) -> tuple[Path, Path] | None:
    """(<ws>/<split>/<id>/pseudo_mask.mat, its .json sidecar), or None if the subject is not in the manifest."""
    entry = get_subject_manifest_entry(manifest_path, subject_id)
    if entry is None:
        return None
    sub_dir = workspace_root / entry.get("split", "train") / subject_id
    return sub_dir / PSEUDO_GT_NAME, sub_dir / PSEUDO_GT_INFO


def read_pseudo_gt_info(manifest_path: Path, workspace_root: Path, subject_id: str) -> dict | None:
    """Export info for a subject, {} if a pseudo mask exists without a sidecar, None if there is none."""
    paths = get_pseudo_gt_paths(manifest_path, workspace_root, subject_id)
    if paths is None or not paths[0].exists():
        return None
    try:
        return json.loads(paths[1].read_text())
    except Exception:
        return {}


def write_pseudo_gt(workspace_root: Path, split: str, subject_id: str, mask_array: np.ndarray,
                    info: dict | None = None) -> Path:
    out_dir = workspace_root / split / subject_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / PSEUDO_GT_NAME
    sio.savemat(str(out_path), {"data": mask_array}, do_compression=True)
    if info is not None:
        (out_dir / PSEUDO_GT_INFO).write_text(json.dumps(info, indent=2))
    return out_path


def remove_pseudo_gt(manifest_path: Path, workspace_root: Path, subject_id: str) -> bool:
    paths = get_pseudo_gt_paths(manifest_path, workspace_root, subject_id)
    if paths is None or not paths[0].exists():
        return False
    for p in paths:
        p.unlink(missing_ok=True)
    return True

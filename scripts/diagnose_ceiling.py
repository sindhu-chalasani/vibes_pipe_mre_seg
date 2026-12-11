"""
Where is the remaining segmentation error coming from? Three checks, no GPU needed:

  1. Resampling ceiling: push each GT mask through the same resample/resize the model
     sees, then back to the original grid the way inference does, and score it against
     the original GT. A perfect model can't beat this.
       nearest  the training target exactly as the model gets it (binary, nearest)
       soft     an ideal smooth predictor (linear interpolation): the best case for
                predicting at model resolution
  2. Label noise in the GT masks at original resolution: stray specks, holes, and how
     much a 1-voxel open+close changes the mask (ragged edges).
  3. With --pred-dir: where the model's errors are: right at the GT boundary or far
     from it, over- vs under-segmentation, along the slice axis, and near the maskx
     exclusion regions.

    python scripts/diagnose_ceiling.py \
        --manifest experiments/<exp_name>/workspace_root/manifest.json \
        --pred-dir output/infer_lab_ft1
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from src.vibes_pipe.data.io_mat import find_primary_array, load_mat_dict  # noqa: E402
from src.vibes_pipe.data.transforms import Preprocessor  # noqa: E402
from src.vibes_pipe.infer.engine import _resize  # noqa: E402
from src.vibes_pipe.infer.evaluate import load_manifest, load_pred, score, spacing_of  # noqa: E402

BALL = ndimage.generate_binary_structure(3, 1)
CONN26 = ndimage.generate_binary_structure(3, 3)


def _load(ws: Path, entry) -> np.ndarray | None:
    if not entry:
        return None
    path = ws / entry["dst"]
    if not path.exists():
        return None
    return find_primary_array(load_mat_dict(path), mat_path=path).astype(np.float32)


def _to_model_grid(pre: Preprocessor, label: np.ndarray, spacing, order: int) -> np.ndarray:
    """Same geometry steps as Preprocessor.process_pair, for the label only."""
    vol = label.astype(np.float32)
    if pre.resample_cfg.get("enabled", True) and spacing is not None:
        vol = pre.resample(vol, spacing, pre.target_spacing, order=order, prefilter=False)
    if pre.target_size is not None:
        vol = pre.resize(vol, pre.target_size, order=order, prefilter=False)
    return vol


def _round_trip(pre, gt, spacing, order) -> np.ndarray:
    model_grid = _to_model_grid(pre, gt, spacing, order)
    if order == 0:
        model_grid = (model_grid > 0.5).astype(np.float32)
    back = _resize(model_grid[None, None].astype(np.float32), gt.shape, mode="trilinear")[0, 0]
    return back > 0.5


def ragged_pct(mask: np.ndarray) -> float:
    """% of mask voxels changed by a 1-voxel open+close. Any shape with corners scores a
    little, so compare GT against the model's own (smooth) prediction, not against 0."""
    smooth = ndimage.binary_closing(ndimage.binary_opening(mask, BALL), BALL)
    return 100.0 * int((smooth != mask).sum()) / max(int(mask.sum()), 1)


def label_noise(gt: np.ndarray) -> dict:
    n_vox = max(int(gt.sum()), 1)
    labels, n = ndimage.label(gt, structure=CONN26)
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([0])
    holes3d = int(ndimage.binary_fill_holes(gt).sum() - gt.sum())
    holes2d = int(sum(ndimage.binary_fill_holes(gt[:, :, k]).sum() - gt[:, :, k].sum() for k in range(gt.shape[2])))
    return {
        "components": int(n),
        "outside_largest_pct": 100.0 * (n_vox - int(sizes.max())) / n_vox,
        "holes3d_pct": 100.0 * holes3d / n_vox,
        "holes2d_pct": 100.0 * holes2d / n_vox,
        "ragged_pct": ragged_pct(gt),
    }


def error_profile(pred: np.ndarray, gt: np.ndarray, maskx: np.ndarray | None) -> dict:
    fp, fn = pred & ~gt, ~pred & gt
    err = fp | fn
    n_err = max(int(err.sum()), 1)
    surface = gt & ~ndimage.binary_erosion(gt, BALL, border_value=0)
    dist = ndimage.distance_transform_edt(~surface)            # voxels to the GT boundary
    out = {
        "fp_pct_of_err": 100.0 * fp.sum() / n_err,
        "err_within_1vox_pct": 100.0 * (err & (dist <= 1)).sum() / n_err,
        "err_within_2vox_pct": 100.0 * (err & (dist <= 2)).sum() / n_err,
        "err_far_gt5vox_pct": 100.0 * (err & (dist > 5)).sum() / n_err,
    }
    # along the slice axis (last axis), split the brain's extent into thirds
    zs = np.where(gt.any(axis=(0, 1)))[0]
    if zs.size:
        edges = np.linspace(zs.min(), zs.max() + 1, 4).astype(int)
        per_z = err.sum(axis=(0, 1))
        for name, lo, hi in zip(("lowz", "midz", "highz"), edges[:-1], edges[1:]):
            out[f"err_{name}_pct"] = 100.0 * per_z[lo:hi].sum() / n_err
        out["err_outside_gt_slices_pct"] = 100.0 * (per_z[: zs.min()].sum() + per_z[zs.max() + 1:].sum()) / n_err
    if maskx is not None and maskx.shape == gt.shape and maskx.any():
        near = ndimage.binary_dilation(maskx > 0.5, BALL, iterations=3)
        out["err_near_maskx_pct"] = 100.0 * (err & near).sum() / n_err
    return out


def _mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-config", default=str(REPO / "configs/preprocess.yaml"),
                    help="Preprocessing settings the model was trained with.")
    ap.add_argument("--split", default="test", help="train / val / test / all")
    ap.add_argument("--pred-dir", help="Inference output to profile errors of (optional).")
    ap.add_argument("--csv", help="Write per-subject numbers here.")
    args = ap.parse_args()

    pre = Preprocessor(yaml.safe_load(Path(args.data_config).read_text()).get("preprocess", {}))
    pairs, ws = load_manifest(args.manifest)
    pairs = [p for p in pairs if args.split == "all" or p.get("split") == args.split]
    rows = []
    for i, pair in enumerate(sorted(pairs, key=lambda p: str(p["id"]))):
        sid = str(pair["id"])
        gt = _load(ws, pair.get("files", {}).get("GT(human)"))
        if gt is None:
            continue
        gt = gt > 0.5
        sp = spacing_of(pair, gt.shape)
        # spacing used for resampling comes from the .nii, exactly as in training
        img_entry = pair.get("files", {}).get("t2stack")
        nii_entry = pair.get("files", {}).get("t2stack_nii")
        _, rs_spacing, _ = pre.load_mat_volume(str(ws / img_entry["dst"]),
                                               nii_path=str(ws / nii_entry["dst"]) if nii_entry else None)

        row = {"id": sid}
        for tag, order in (("nearest", 0), ("soft", 1)):
            for k, v in score(_round_trip(pre, gt, rs_spacing, order), gt, sp).items():
                row[f"ceil_{tag}_{k}"] = v
        row.update(label_noise(gt))
        if args.pred_dir:
            pred = load_pred(Path(args.pred_dir), sid)
            if pred is not None and pred.shape == gt.shape:
                row.update({f"model_{k}": v for k, v in score(pred, gt, sp).items()})
                row["model_ragged_pct"] = ragged_pct(pred)
                maskx = _load(ws, pair.get("files", {}).get("maskx"))
                row.update(error_profile(pred, gt, maskx))
        rows.append(row)
        print(f"\r{i + 1}/{len(pairs)} subjects", end="", file=sys.stderr)
    print(file=sys.stderr)
    if not rows:
        print("No subjects with GT found.")
        return 1

    m = lambda k: _mean(rows, k)  # noqa: E731
    unit = "mm" if all(spacing_of(p, (0, 0, 0)) for p in pairs) else "mm/voxels"
    print(f"\n{len(rows)} subjects ({args.split} split)\n")
    print("1) What a PERFECT model could reach through the resize round trip")
    print(f"   {'':22} {'Dice':>7} {'HD95 ' + unit:>12} {'surface Dice':>13}")
    for tag, label in (("nearest", "binary target (now)"), ("soft", "ideal smooth output")):
        print(f"   {label:22} {m(f'ceil_{tag}_dice'):7.4f} {m(f'ceil_{tag}_hd95'):12.2f} {m(f'ceil_{tag}_surface_dice'):13.4f}")
    if m("model_dice") is not None:
        print(f"   {'your model':22} {m('model_dice'):7.4f} {m('model_hd95'):12.2f} {m('model_surface_dice'):13.4f}")

    print("\n2) Label noise in the GT masks (mean % of mask voxels)")
    print(f"   connected pieces {m('components'):.1f}   outside the largest piece {m('outside_largest_pct'):.2f}%")
    print(f"   enclosed holes 3-D {m('holes3d_pct'):.2f}%   per-slice holes {m('holes2d_pct'):.2f}%")
    rag = f"   ragged edges (changed by a 1-voxel open+close) GT {m('ragged_pct'):.2f}%"
    if m("model_ragged_pct") is not None:
        rag += f"  vs model prediction {m('model_ragged_pct'):.2f}%"
    print(rag)

    if m("model_dice") is not None:
        print("\n3) Where the model's errors are (mean % of error voxels)")
        print(f"   within 1 voxel of the GT edge {m('err_within_1vox_pct'):.1f}%   within 2 {m('err_within_2vox_pct'):.1f}%   "
              f"more than 5 away {m('err_far_gt5vox_pct'):.1f}%")
        print(f"   over-segmentation (pred but not GT) {m('fp_pct_of_err'):.1f}%   under {100 - m('fp_pct_of_err'):.1f}%")
        if m("err_lowz_pct") is not None:
            print(f"   along the slice axis: low {m('err_lowz_pct'):.1f}%  middle {m('err_midz_pct'):.1f}%  "
                  f"high {m('err_highz_pct'):.1f}%  outside GT slices {m('err_outside_gt_slices_pct'):.1f}%")
        if m("err_near_maskx_pct") is not None:
            print(f"   within 3 voxels of a maskx exclusion region {m('err_near_maskx_pct'):.1f}%")

    # plain-language reading
    print("\nReading:")
    if m("model_dice") is not None:
        gap_model = 1 - m("model_dice")
        gap_ceiling = 1 - m("ceil_nearest_dice")
        share = 100 * min(gap_ceiling / gap_model, 1) if gap_model > 0 else 0
        print(f" - The resize round trip alone accounts for ~{share:.0f}% of the model's remaining Dice error.")
        if share > 50:
            print("   -> Resolution-limited: predict at (or closer to) native resolution before tuning the model.")
        if m("err_far_gt5vox_pct") is not None and m("err_far_gt5vox_pct") > 20:
            print(f" - {m('err_far_gt5vox_pct'):.0f}% of errors are >5 voxels from the edge: real mistakes "
                  "(wrong regions), not edge placement. Look at those subjects in the GUI.")
        elif m("err_within_2vox_pct") is not None and m("err_within_2vox_pct") > 80:
            print(" - Errors are almost all at the edge: a boundary-focused loss or finer resolution is the lever.")
        fp = m("fp_pct_of_err")
        if fp is not None and (fp > 65 or fp < 35):
            print(f" - Errors are mostly {'over' if fp > 65 else 'under'}-segmentation: a systematic bias, "
                  "worth checking how the GT edge is defined.")
    specks_holes = m("outside_largest_pct") > 0.5 or m("holes3d_pct") > 0.5
    rough = m("model_ragged_pct") is not None and m("ragged_pct") > max(2 * m("model_ragged_pct"), 1.0)
    if specks_holes or rough:
        why = ", ".join(w for w, c in (("stray specks/holes", specks_holes), ("much rougher edges than the model "
                                       "produces", rough)) if c)
        print(f" - The GT masks are noisy ({why}); no model can match noise. Consider cleaning real_mask.")
    else:
        print(" - No sign that label noise is limiting (few specks/holes, edges not rougher than the model's).")

    if args.csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "id", k))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-subject numbers written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

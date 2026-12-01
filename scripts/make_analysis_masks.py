"""
Build analysis masks = predicted brain minus an exclusion mask.

    python scripts/make_analysis_masks.py output/infer_1 experiments/<exp_name>/workspace_root/manifest.json

Assumes the manifest's GT(human) file (maskx.mat in our data) marks regions to
EXCLUDE, and the model's pred_mask.npy marks the brain. For every subject that
has inference outputs, writes:

    <save_dir>/<id>/brain_minus_maskx.mat   uint8 [H, W, D], variable name "mask"
    <save_dir>/<id>/brain_minus_maskx.npy

Both are in the original t2stack.mat orientation and shape. Source data in the
workspace is not modified.
"""
import argparse, json
from pathlib import Path
import numpy as np, scipy.io as sio

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("save_dir", type=Path, help="Inference save_dir containing <id>/pred_mask.npy")
ap.add_argument("manifest", type=Path, help="Workspace manifest.json")
ap.add_argument("--name", default="brain_minus_maskx", help="Output file stem (default: brain_minus_maskx)")
args = ap.parse_args()

manifest = json.loads(args.manifest.read_text())
ws = Path(manifest["workspace_root"])


def load_mat(rel):
    d = sio.loadmat(ws / rel)
    arrs = [v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3]
    return max(arrs, key=lambda a: a.size)


print(f"{'id':24} {'brain vox':>10} {'excluded':>9} {'result vox':>10}")
done, skipped = 0, []
for pair in sorted(manifest["pairs"], key=lambda p: str(p["id"])):
    sid = str(pair["id"])
    pred_path = args.save_dir / sid / "pred_mask.npy"
    if not pred_path.exists():
        continue

    brain = np.load(pred_path) > 0.5
    excl = load_mat(pair["files"]["GT(human)"]["dst"]) > 0.5
    if excl.shape != brain.shape:
        skipped.append(f"{sid}: shape mismatch brain {brain.shape} vs exclusion {excl.shape}")
        continue

    result = (brain & ~excl).astype(np.uint8)
    np.save(args.save_dir / sid / f"{args.name}.npy", result)
    sio.savemat(str(args.save_dir / sid / f"{args.name}.mat"), {"mask": result}, do_compression=True)

    removed = (brain & excl).sum()
    print(f"{sid:24} {int(brain.sum()):10d} {100 * removed / max(brain.sum(), 1):8.1f}% {int(result.sum()):10d}")
    done += 1

print(f"\nWrote {args.name}.mat/.npy for {done} subjects in {args.save_dir}")
for s in skipped:
    print("  skipped", s)

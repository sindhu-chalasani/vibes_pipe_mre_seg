"""
Find the axis transform that lines GT masks up with their images.

    python scripts/find_mask_alignment.py output/infer_1 experiments/<exp_name>/workspace_root/manifest.json

For each subject, tries every axis order x flip combination (up to 48) on the GT
mask and reports which one best matches the model's prediction (which is in the
t2stack.mat orientation). Also checks how t2stack.nii's voxel data relates to
t2stack.mat, since masks drawn on the NIfTI would inherit that orientation.
Saves image / GT / best-aligned GT / prediction slices for the first 3 subjects
as <save_dir>/align_<id>.png.
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, scipy.io as sio, nibabel as nib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

out_dir, manifest_path = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text())
ws = Path(manifest["workspace_root"])
pairs = {str(p["id"]): p for p in manifest["pairs"]}


def load_mat(rel):
    d = sio.loadmat(ws / rel)
    arrs = [v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3]
    return max(arrs, key=lambda a: a.size).astype(np.float32)


def transforms(src_shape, dst_shape):
    """Yield (name, fn) for every axis permutation + flip that maps src_shape to dst_shape."""
    for perm in itertools.permutations(range(3)):
        if tuple(src_shape[p] for p in perm) != tuple(dst_shape):
            continue
        for flips in itertools.product([False, True], repeat=3):
            axes = tuple(a for a, f in enumerate(flips) if f)
            name = f"transpose{perm} flip{list(axes)}"
            yield name, (lambda v, perm=perm, axes=axes: np.flip(v.transpose(perm), axes) if axes else v.transpose(perm))


def dice(a, b):
    a, b = a > 0.5, b > 0.5
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


IDENTITY = "transpose(0, 1, 2) flip[]"
subjects = sorted(p.name for p in out_dir.iterdir() if (p / "meta.json").exists())
best_gt, best_nii = Counter(), Counter()

print(f"{'id':24} {'dice now':>8}  {'best GT transform':34} {'dice':>6}   {'nii vs mat':34} {'corr':>5}")
for i, sid in enumerate(subjects):
    files = pairs[sid]["files"]
    img = load_mat(files["t2stack"]["dst"])
    gt = load_mat(files["GT(human)"]["dst"])
    pred = np.load(out_dir / sid / "pred_mask.npy").astype(np.float32)

    scores = {name: dice(fn(gt), pred) for name, fn in transforms(gt.shape, pred.shape)}
    gt_name = max(scores, key=scores.get)
    best_gt[gt_name] += 1

    nii_name, nii_corr = "-", float("nan")
    nii_entry = files.get("t2stack_nii")
    if nii_entry:
        nii = np.asarray(nib.load(str(ws / nii_entry["dst"])).dataobj, dtype=np.float32).squeeze()
        if nii.ndim == 3:
            cs = {name: corr(fn(nii), img) for name, fn in transforms(nii.shape, img.shape)}
            if cs:
                nii_name = max(cs, key=cs.get)
                nii_corr = cs[nii_name]
                best_nii[nii_name] += 1

    print(f"{sid:24} {scores.get(IDENTITY, float('nan')):8.3f}  {gt_name:34} {scores[gt_name]:6.3f}   {nii_name:34} {nii_corr:5.2f}")

    if i < 3:
        fn = dict(transforms(gt.shape, pred.shape))[gt_name]
        gt_fixed = fn(gt)
        zs = [int(f * img.shape[2]) for f in (0.3, 0.5, 0.7)]
        fig, ax = plt.subplots(len(zs), 3, figsize=(10, 3.3 * len(zs)))
        for r, z in enumerate(zs):
            for c, (title, mask) in enumerate([("GT as stored", gt), ("GT best transform", gt_fixed), ("prediction", pred)]):
                a = ax[r, c]
                a.imshow(img[:, :, z].T, cmap="gray", origin="lower")
                a.imshow(np.ma.masked_where(mask[:, :, z].T < 0.5, mask[:, :, z].T), cmap="autumn", alpha=0.45, origin="lower")
                a.set_title(f"{title} z={z}", fontsize=9); a.axis("off")
        fig.suptitle(f"{sid}: {gt_name}", fontsize=10)
        fig.tight_layout(); fig.savefig(out_dir / f"align_{sid}.png", dpi=80); plt.close(fig)

print("\nBest GT transform across subjects:")
for name, n in best_gt.most_common():
    print(f"  {n:3d}  {name}")
if best_nii:
    print("Best nii -> mat transform across subjects:")
    for name, n in best_nii.most_common():
        print(f"  {n:3d}  {name}")
print(f"\nOverlay images saved as {out_dir}/align_<id>.png")

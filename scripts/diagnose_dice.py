"""
Diagnose low inference Dice: compare prediction vs GT size, position and orientation.

    python scripts/diagnose_dice.py output/infer_1 experiments/<exp_name>/workspace_root/manifest.json

Prints per subject: GT and prediction volume fractions, max probability, Dice,
and whether a flip or axis swap of the prediction would match the GT better.
Saves image / GT / prediction / probability slices for the first 3 subjects
as <save_dir>/diagnose_<id>.png.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, scipy.io as sio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

out_dir, manifest_path = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text())
ws = Path(manifest["workspace_root"])
pairs = {str(p["id"]): p for p in manifest["pairs"]}

def load(rel):
    d = sio.loadmat(ws / rel)
    arrs = [v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3]
    return max(arrs, key=lambda a: a.size).astype(np.float32)

def dice(a, b):
    a, b = a > 0.5, b > 0.5
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)

subjects = sorted(p.name for p in out_dir.iterdir() if (p / "meta.json").exists())
print(f"{'id':8} {'shape':>15} {'GT%':>6} {'pred%':>6} {'maxP':>5} {'dice':>6}  best flip/axis-swap")
for i, sid in enumerate(subjects):
    files = pairs[sid]["files"]
    gt, img = load(files["GT(human)"]["dst"]), load(files["t2stack"]["dst"])
    pred = np.load(out_dir / sid / "pred_mask.npy").astype(np.float32)
    prob = np.load(out_dir / sid / "prob_map.npy")[0]

    best = ("none", dice(pred, gt))
    if gt.shape == pred.shape:
        for flips in itertools.product([0, 1], repeat=3):
            p = pred
            for ax, f in enumerate(flips):
                if f: p = np.flip(p, ax)
            d = dice(p, gt)
            if d > best[1] + 0.05: best = (f"flip{[a for a,f in enumerate(flips) if f]}", d)
    for perm in itertools.permutations(range(3)):
        if perm != (0, 1, 2) and tuple(pred.shape[j] for j in perm) == gt.shape:
            d = dice(pred.transpose(perm), gt)
            if d > best[1] + 0.05: best = (f"transpose{perm}", d)

    print(f"{sid:8} {str(gt.shape):>15} {100*(gt>0.5).mean():6.1f} {100*(pred>0.5).mean():6.1f} "
          f"{prob.max():5.2f} {dice(pred, gt):6.3f}  {best[0]} -> {best[1]:.3f}")

    if i < 3:  # slice through the middle of the GT for the first few subjects
        z = int(np.argmax((gt > 0.5).sum(axis=(0, 1)))) if gt.any() else gt.shape[2] // 2
        fig, ax = plt.subplots(1, 4, figsize=(14, 4))
        for a, (title, vol, cmap) in zip(ax, [("image", img, "gray"), ("GT", gt, "gray"),
                                             ("prediction", pred, "gray"), ("prob map", prob, "magma")]):
            a.imshow(vol[:, :, min(z, vol.shape[2] - 1)].T, cmap=cmap, origin="lower"); a.set_title(f"{sid} {title} z={z}"); a.axis("off")
        fig.tight_layout(); fig.savefig(out_dir / f"diagnose_{sid}.png", dpi=80); plt.close(fig)
print(f"\nSlice images saved as {out_dir}/diagnose_<id>.png")

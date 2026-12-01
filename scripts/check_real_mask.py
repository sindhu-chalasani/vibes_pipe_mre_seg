"""
Check whether real_mask = abs(1 - maskx), restricted to non-background voxels,
matches the model's brain predictions.

    python scripts/check_real_mask.py output/infer_1 experiments/<exp_name>/workspace_root/manifest.json

maskx (the manifest's GT(human) file) is treated as hand-drawn regions to remove.
"Not background" is defined two ways, since the right one depends on the data:
    nonzero: t2stack != 0          (background stored as exact zeros)
    otsu:    t2stack > Otsu cutoff (background dark but noisy)
For each, prints how much of the volume real_mask covers and its Dice vs pred_mask.npy.
"""
import json, sys
from pathlib import Path
import numpy as np, scipy.io as sio

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from src.vibes_pipe.data.masks import otsu_threshold as otsu  # noqa: E402

out, m = Path(sys.argv[1]), json.load(open(sys.argv[2]))
ws = Path(m["workspace_root"])


def load(rel):
    d = sio.loadmat(ws / rel)
    return max((v for k, v in d.items() if not k.startswith("__") and getattr(v, "ndim", 0) == 3),
               key=lambda a: a.size).astype(np.float64)


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


print(f"{'id':24} {'maskx values':18} {'zero bg':>7}   {'nonzero: vol%':>13} {'dice':>6}   {'otsu: vol%':>10} {'dice':>6}")
rows = []
for p in sorted(m["pairs"], key=lambda p: p["id"]):
    if not (out / p["id"] / "pred_mask.npy").exists():
        continue
    # after convert_exclusion_masks.py, GT(human) is real_mask and the original lives under "maskx"
    maskx_entry = p["files"].get("maskx") or p["files"]["GT(human)"]
    mx, img = load(maskx_entry["dst"]), load(p["files"]["t2stack"]["dst"])
    pred = np.load(out / p["id"] / "pred_mask.npy") > 0.5
    keep = np.abs(1 - mx) > 0.5                       # mentor's abs(1 - maskx)

    real_nz = keep & (img != 0)
    real_otsu = keep & (img > otsu(img))
    d_nz, d_otsu = dice(pred, real_nz), dice(pred, real_otsu)
    rows.append((d_nz, d_otsu))

    vals = ",".join(f"{v:g}" for v in np.unique(mx)[:4]) + ("..." if len(np.unique(mx)) > 4 else "")
    print(f"{p['id']:24} {vals:18} {100 * (img == 0).mean():6.1f}%   "
          f"{100 * real_nz.mean():12.1f}% {d_nz:6.3f}   {100 * real_otsu.mean():9.1f}% {d_otsu:6.3f}")

if rows:
    r = np.array(rows)
    print(f"\nmean Dice  nonzero: {r[:, 0].mean():.3f}   otsu: {r[:, 1].mean():.3f}   (subjects: {len(rows)})")

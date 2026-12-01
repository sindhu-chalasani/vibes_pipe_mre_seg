"""
Check whether real_mask = abs(1 - maskx) matches the model's brain predictions.

    python scripts/check_real_mask.py output/infer_1 experiments/<exp_name>/workspace_root/manifest.json

For each subject with inference outputs, prints the values stored in maskx
(the manifest's GT(human) file) with voxel counts, how much of the volume
real_mask covers, and the Dice between pred_mask.npy and real_mask.
"""
import json, sys, numpy as np, scipy.io as sio
from pathlib import Path
out, m = Path(sys.argv[1]), json.load(open(sys.argv[2])); ws = Path(m["workspace_root"])
dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
print(f"{'id':24} {'maskx values (count)':40} {'real_mask %':>11} {'dice vs real_mask':>17}")
for p in sorted(m["pairs"], key=lambda p: p["id"]):
    if not (out / p["id"] / "pred_mask.npy").exists(): continue
    mx = sio.loadmat(ws / p["files"]["GT(human)"]["dst"])
    mx = next(v for k, v in mx.items() if not k.startswith("__") and getattr(v, "ndim", 0) == 3).astype(np.float64)
    vals, counts = np.unique(mx, return_counts=True)
    shown = ", ".join(f"{v:g}({c})" for v, c in list(zip(vals, counts))[:5]) + (" ..." if len(vals) > 5 else "")
    real = np.abs(1 - mx) > 0.5
    pred = np.load(out / p["id"] / "pred_mask.npy") > 0.5
    print(f"{p['id']:24} {shown:40} {100 * real.mean():10.1f}% {dice(pred, real):17.3f}")

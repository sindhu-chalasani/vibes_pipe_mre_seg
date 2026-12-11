"""
Measure whether post-processing improves Dice on inference results you already have
(no GPU, no re-running inference). Uses each subject's raw prob_map.npy and its
GT(human) mask from the manifest.

    python scripts/eval_postprocess.py --output-dir output/infer_realmask \
        --manifest experiments/<exp_name>/workspace_root/manifest.json

Prints mean Dice for every combination of threshold x post-processing, how many subjects
each one helps or hurts compared to the plain 0.5 threshold, and the per-subject changes
for the best option. Enable the winner under inference.postprocess in the infer config.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from src.vibes_pipe.data.io_mat import find_primary_array, load_mat_dict  # noqa: E402
from src.vibes_pipe.infer.engine import _dice, _resize  # noqa: E402
from src.vibes_pipe.infer.postprocess import postprocess_mask  # noqa: E402

VARIANTS = {
    "none": {},
    "largest": {"keep_largest": True},
    "fill3d": {"fill_holes_mode": "3d"},
    "largest+fill3d": {"keep_largest": True, "fill_holes_mode": "3d"},
    "fill2d": {"fill_holes_mode": "2d"},
    "largest+fill2d": {"keep_largest": True, "fill_holes_mode": "2d"},
}
YAML_FOR = {
    "none": "keep_largest: false, fill_holes: false",
    "largest": "keep_largest: true, fill_holes: false",
    "fill3d": 'keep_largest: false, fill_holes: "3d"',
    "largest+fill3d": 'keep_largest: true, fill_holes: "3d"',
    "fill2d": 'keep_largest: false, fill_holes: "2d"',
    "largest+fill2d": 'keep_largest: true, fill_holes: "2d"',
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True, help="Inference save_dir (subject subfolders with prob_map.npy).")
    ap.add_argument("--manifest", required=True, help="manifest.json whose GT(human) is the reference mask.")
    ap.add_argument("--thresholds", default="0.4,0.5,0.6", help="Comma-separated thresholds to try.")
    ap.add_argument("--csv", help="Optional path to write every per-subject Dice.")
    args = ap.parse_args()

    out = Path(args.output_dir)
    manifest = json.loads(Path(args.manifest).read_text())
    ws = Path(manifest.get("workspace_root") or Path(args.manifest).parent)
    if not ws.is_absolute():
        ws = Path(args.manifest).resolve().parent
    thresholds = [float(t) for t in args.thresholds.split(",")]

    rows = []  # (id, threshold, variant, dice)
    for pair in sorted(manifest.get("pairs", []), key=lambda p: str(p["id"])):
        sid = str(pair["id"])
        prob_path = out / sid / "prob_map.npy"
        gt_entry = pair.get("files", {}).get("GT(human)")
        if not prob_path.exists() or not gt_entry:
            continue
        prob = np.load(prob_path)
        prob = prob[0] if prob.ndim == 4 else prob
        gt_path = ws / gt_entry["dst"]
        gt = find_primary_array(load_mat_dict(gt_path), mat_path=gt_path).astype(np.float32)
        if gt.shape != prob.shape:
            gt = _resize(gt[None, None], prob.shape, mode="nearest")[0, 0]
        for t in thresholds:
            raw = prob > t
            for name, kw in VARIANTS.items():
                rows.append((sid, t, name, _dice(postprocess_mask(raw, **kw), gt)))
        print(f"\r{len({r[0] for r in rows})} subjects scored", end="", file=sys.stderr)
    print(file=sys.stderr)

    if not rows:
        print(f"No subjects with prob_map.npy in {out} and GT(human) in the manifest.")
        return 1

    ids = sorted({r[0] for r in rows})
    table = {(t, v): {} for t in thresholds for v in VARIANTS}
    for sid, t, v, d in rows:
        table[(t, v)][sid] = d
    base_key = (0.5, "none") if 0.5 in thresholds else (thresholds[0], "none")
    base = table[base_key]

    print(f"\n{len(ids)} subjects. Baseline = threshold {base_key[0]}, no post-processing "
          f"(what inference reports now).\n")
    print(f"{'threshold':>9}  {'post-processing':16} {'mean Dice':>9} {'vs base':>8} {'min':>7}   helped/hurt")
    results = []
    for (t, v), per in table.items():
        vals = np.array([per[i] for i in ids])
        delta = vals - np.array([base[i] for i in ids])
        helped, hurt = int((delta > 1e-4).sum()), int((delta < -1e-4).sum())
        results.append(((t, v), vals.mean()))
        print(f"{t:>9.2f}  {v:16} {vals.mean():9.4f} {delta.mean():+8.4f} {vals.min():7.4f}   {helped:>3} / {hurt}")

    # ties (to 4 decimals) go to the current threshold, then to the simpler option
    order = list(VARIANTS)
    best_key, best_mean = max(results, key=lambda r: (round(r[1], 4), r[0][0] == base_key[0], -order.index(r[0][1])))
    print(f"\nBest: threshold {best_key[0]}, {best_key[1]} -> mean Dice {best_mean:.4f} "
          f"({best_mean - np.mean(list(base.values())):+.4f} vs baseline)")

    if best_key != base_key:
        print("\nPer-subject change for the best option (largest changes first):")
        changes = sorted(((table[best_key][i] - base[i], i) for i in ids), key=lambda c: -abs(c[0]))
        for d, sid in changes[:10]:
            print(f"  {sid:28} {base[sid]:.4f} -> {table[best_key][sid]:.4f}  ({d:+.4f})")
        print("\nTo use it, in configs/infer/<your config>.yaml set:")
        print(f"  threshold: {best_key[0]}")
        print(f"  postprocess: {{{YAML_FOR[best_key[1]]}}}")
        print("Small gains (< ~0.002) are within noise for this many subjects; not worth enabling.")
    else:
        print("Post-processing does not help on these subjects; leave it off.")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "threshold", "postprocess", "dice"])
            w.writerows(rows)
        print(f"\nPer-subject Dice written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

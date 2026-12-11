"""
Compare two inference runs on the same subjects (e.g. original model vs fine-tuned).
Scores each run's pred_mask.npy against the manifest's GT(human), so it also works on
older outputs that predate HD95 / surface Dice in meta.json.

    python scripts/compare_runs.py output/infer_realmask output/infer_lab_ft1 \
        --manifest experiments/<exp_name>/workspace_root/manifest.json

Prints, for Dice, HD95 and surface Dice: the mean for each run, the paired difference,
how many subjects got better/worse, and a Wilcoxon signed-rank p-value; then a
per-scanner breakdown and the subjects that changed most.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from src.vibes_pipe.infer.evaluate import load_gt, load_manifest, load_pred, score, spacing_of  # noqa: E402

# metric -> True if higher is better
METRICS = {"dice": True, "surface_dice": True, "hd95": False}


def _p_value(a: np.ndarray, b: np.ndarray):
    if len(a) < 6 or np.allclose(a, b):
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return None


def compare(run_a: Path, run_b: Path, manifest: Path):
    pairs, ws = load_manifest(manifest)
    rows = []
    for pair in sorted(pairs, key=lambda p: str(p["id"])):
        sid = str(pair["id"])
        pa, pb = load_pred(run_a, sid), load_pred(run_b, sid)
        if pa is None or pb is None:
            continue
        if pa.shape != pb.shape:
            print(f"  skip {sid}: shapes differ between runs {pa.shape} vs {pb.shape}", file=sys.stderr)
            continue
        gt = load_gt(pair, ws, pa.shape)
        if gt is None:
            continue
        sp = spacing_of(pair, pa.shape)
        rows.append({
            "id": sid,
            "scanner": str(pair.get("scanner_type", "?")).upper(),
            "units": "mm" if sp else "vox",
            "a": score(pa, gt, sp),
            "b": score(pb, gt, sp),
        })
        print(f"\r{len(rows)} subjects scored", end="", file=sys.stderr)
    print(file=sys.stderr)
    return rows


def _vals(rows, run, metric):
    return np.array([np.nan if r[run][metric] is None else r[run][metric] for r in rows], float)


def report(rows, name_a: str, name_b: str) -> None:
    units = {r["units"] for r in rows}
    hd_unit = "mm" if units == {"mm"} else "voxels" if units == {"vox"} else "mixed mm/voxels"
    print(f"\n{len(rows)} subjects in both runs.   A = {name_a}   B = {name_b}")
    print(f"HD95 in {hd_unit}; surface Dice tolerance 2 mm (1 voxel without spacing).\n")

    print(f"{'metric':13} {'A mean':>8} {'B mean':>8} {'B - A':>8}  {'better':>6} {'worse':>6}  {'p':>7}")
    for m, higher in METRICS.items():
        a, b = _vals(rows, "a", m), _vals(rows, "b", m)
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        d = b - a
        better = int(((d > 1e-6) if higher else (d < -1e-6)).sum())
        worse = int(((d < -1e-6) if higher else (d > 1e-6)).sum())
        p = _p_value(a, b)
        p_txt = "   n/a" if p is None else f"{p:7.3f}"
        arrow = "↑" if higher else "↓"
        print(f"{m + ' ' + arrow:13} {a.mean():8.4f} {b.mean():8.4f} {d.mean():+8.4f}  {better:>6} {worse:>6}  {p_txt}")
    print("(↑ higher is better, ↓ lower is better; p < 0.05 = difference unlikely to be chance)")

    scanners = sorted({r["scanner"] for r in rows})
    if len(scanners) > 1:
        print(f"\n{'scanner':10} {'n':>3} {'Dice A':>8} {'Dice B':>8} {'HD95 A':>8} {'HD95 B':>8}")
        for sc in scanners:
            sub = [r for r in rows if r["scanner"] == sc]
            f = lambda run, m: np.nanmean(_vals(sub, run, m))  # noqa: E731
            print(f"{sc:10} {len(sub):>3} {f('a','dice'):8.4f} {f('b','dice'):8.4f} {f('a','hd95'):8.2f} {f('b','hd95'):8.2f}")

    print("\nBiggest Dice changes (B - A):")
    for r in sorted(rows, key=lambda r: -abs(r["b"]["dice"] - r["a"]["dice"]))[:8]:
        print(f"  {r['id']:28} {r['scanner']:8} {r['a']['dice']:.4f} -> {r['b']['dice']:.4f}  "
              f"({r['b']['dice'] - r['a']['dice']:+.4f})")

    print("\nLowest Dice in B (worth a look in the GUI):")
    for r in sorted(rows, key=lambda r: r["b"]["dice"])[:5]:
        hd = r["b"]["hd95"]
        print(f"  {r['id']:28} {r['scanner']:8} Dice {r['b']['dice']:.4f}  HD95 {'n/a' if hd is None else f'{hd:.2f}'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", help="Baseline inference output dir (e.g. original model).")
    ap.add_argument("run_b", help="New inference output dir (e.g. fine-tuned model).")
    ap.add_argument("--manifest", required=True, help="manifest.json whose GT(human) is the reference.")
    ap.add_argument("--csv", help="Optional path to write per-subject metrics for both runs.")
    args = ap.parse_args()

    rows = compare(Path(args.run_a), Path(args.run_b), Path(args.manifest))
    if not rows:
        print("No subjects found with predictions in both runs and GT in the manifest.")
        return 1
    report(rows, args.run_a, args.run_b)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "scanner"] + [f"{m}_{run}" for run in ("a", "b") for m in METRICS])
            for r in rows:
                w.writerow([r["id"], r["scanner"]] + [r[run][m] for run in ("a", "b") for m in METRICS])
        print(f"\nPer-subject metrics written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

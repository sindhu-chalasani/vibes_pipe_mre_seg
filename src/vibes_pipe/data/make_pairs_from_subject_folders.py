"""
Json manager for paired files of subjects. 
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from src.vibes_pipe.data.splits import DEFAULT_PERSON_REGEX, assign_grouped_splits, find_split_leaks, format_leaks
except ImportError:  # run as `python -m vibes_pipe.data...` with only src/ on the path
    from vibes_pipe.data.splits import DEFAULT_PERSON_REGEX, assign_grouped_splits, find_split_leaks, format_leaks


def find_one(subj_dir: Path, pattern: str) -> Optional[Path]:
    """Return the first matching file (sorted), else None."""
    hits = sorted(subj_dir.glob(pattern))
    return hits[0] if hits else None


def find_many(subj_dir: Path, pattern: str) -> List[Path]:
    """Return all matching files (sorted)."""
    return sorted(subj_dir.glob(pattern))


def collect_subjects(
    root: Path,
    *,
    t2stack_mat_pat: str = "{id}_t2stack.mat",
    t2stack_nii_pat: str = "{id}_t2stack.nii",
    mask_mat_pat: str = "{id}_mask.mat",
    mu_mat_pat: str = "{id}_Mu.mat",
    pred_mat_pat: str = "{id}_pred*.mat",
    strict: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect subject records from root/<subject_id>/... based on patterns.
    Returns: (pairs, report)
    """
    pairs: List[Dict[str, Any]] = []
    report = {"root": str(root), "included": [], "skipped": []}

    for subj_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        subj_id = subj_dir.name

        x_path = find_one(subj_dir, t2stack_mat_pat.format(id=subj_id))
        gt_path = find_one(subj_dir, mask_mat_pat.format(id=subj_id))

        nifti_path = find_one(subj_dir, t2stack_nii_pat.format(id=subj_id))
        mu_path = find_one(subj_dir, mu_mat_pat.format(id=subj_id))
        pred_paths = find_many(subj_dir, pred_mat_pat.format(id=subj_id))

        missing = []
        if x_path is None:
            missing.append("t2stack_mat")
        if gt_path is None:
            missing.append("mask_mat")

        if missing:
            msg = {"id": subj_id, "missing": missing, "dir": str(subj_dir)}
            report["skipped"].append(msg)
            if strict:
                raise SystemExit(f"[STRICT] Missing {missing} for subject {subj_id} in {subj_dir}")
            continue
        
        scanner_type = None
        # Scanner type is inferred from the subject ID prefix (G = GE, S = SIEMENS)
        # For the future label on scanners, it is depending on the person who run "process_noise_batch..."
        if subj_id.startswith("G"):
            scanner_type = "GE"
        elif subj_id.startswith("S"):
            scanner_type = "SIEMENS"
        
        rec: Dict[str, Any] = {
            "id": subj_id,
            "split": "train",  # may be overwritten
            "scanner_type": scanner_type,   # updated scanner types 
            "t2stack": str(x_path.resolve()),
            "t2stack_nii": str(nifti_path.resolve()) if nifti_path else None,
            "GT(human)": str(gt_path.resolve()),
            "eligible_preds": [str(p.resolve()) for p in pred_paths] if pred_paths else [],
            "NLI_output": str(mu_path.resolve()) if mu_path else None,
            "meta": {},
        }

        pairs.append(rec)
        report["included"].append({"id": subj_id, "dir": str(subj_dir)})

    report["n_found"] = len(report["included"]) + len(report["skipped"])
    report["n_included"] = len(report["included"])
    report["n_skipped"] = len(report["skipped"])
    return pairs, report


def assign_splits(
    pairs: List[Dict[str, Any]],
    *,
    mode: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 0,
    shuffle: bool = True,
    person_regex: Optional[str] = DEFAULT_PERSON_REGEX,
) -> None:
    """
    mode:
      - "auto": assign 80/10/10 (or provided ratios), keeping all scans of a person in
                the same split (see data/splits.py); person_regex=None splits per scan
      - "all-train": all train
      - "keep": do nothing
    """
    if mode == "keep":
        return
    if mode == "all-train":
        for it in pairs:
            it["split"] = "train"
        return
    if mode != "auto":
        raise ValueError(f"Unknown split mode: {mode}")

    n = len(pairs)
    if n == 0:
        return

    if person_regex:
        assign_grouped_splits(pairs, train_ratio=train_ratio, val_ratio=val_ratio,
                              seed=seed, shuffle=shuffle, regex=person_regex)
        return

    idx = list(range(n))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(idx)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    for rank, i in enumerate(idx):
        if rank < n_train:
            pairs[i]["split"] = "train"
        elif rank < n_train + n_val:
            pairs[i]["split"] = "val"
        else:
            pairs[i]["split"] = "test"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build/update pairs.json from a dataset directory.")
    ap.add_argument("--root", type=Path, required=True, help="Root directory containing subject folders.")
    ap.add_argument("--out", type=Path, default=Path("./pairs.json"), help="Output pairs.json path.")
    ap.add_argument("--report", type=Path, default=None, help="Optional report JSON path (skips, counts).")

    ap.add_argument("--split", choices=["auto", "all-train", "keep"], default="auto")
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true", help="Do not shuffle before splitting.")
    ap.add_argument("--person-regex", default=DEFAULT_PERSON_REGEX,
                    help="Regex whose first group is the person in a scan id; scans of one person "
                         "always share a split. Default strips a trailing -NN/_NN session number.")
    ap.add_argument("--split-per-scan", action="store_true",
                    help="Old behaviour: split scans independently (same person may span splits).")

    ap.add_argument("--strict", action="store_true", help="Error out if any subject is missing required files.")

    # Patterns (easy future-proofing)
    ap.add_argument("--t2stack-mat", default="{id}_t2stack.mat")
    ap.add_argument("--t2stack-nii", default="{id}_t2stack.nii")
    ap.add_argument("--mask-mat", default="{id}_mask.mat")
    ap.add_argument("--mu-mat", default="{id}_Mu.mat")
    ap.add_argument("--pred-mat", default="{id}_pred*.mat")

    return ap.parse_args()


def assign_manual_splits(pairs: List[Dict[str, Any]]) -> None:
    # experiment 1
    """
    Assigns splits based on hardcoded subject lists.
    """
    TRAIN_IDS = {"G030", "G017", "G052", "G022", "G007", "G019", "G035", "G059", "G048", "G013", "G060", "S021", "S008", "S053", "S066", "S032", "S014", "S035", "S072", "S060", "S002", "S044", "S050", "S026"}
    VAL_IDS = {"G056", "S069", "G053", "G062", "G010", "S006", "G049", "G050", "G046", "G041", "S004", "S020", "S061", "G018", "G021", "G020", "S024", "S067", "S056", "G045", "S048", "G004", "G043", "G002", "S045", "G051", "S068"}
    TEST_IDS = {"G044", "G026", "S065", "S027", "G038", "S042", "S057", "S022", "G006", "S007", "S029", "G033", "G058", "G036", "G009", "G001", "S003", "S010", "G029", "S036", "S031", "G003", "S052", "S054", "G023", "S051", "S012", "G008"}

    for rec in pairs:
        sid = rec["id"]
        if sid in TRAIN_IDS:
            rec["split"] = "train"
        elif sid in VAL_IDS:
            rec["split"] = "val"
        elif sid in TEST_IDS:
            rec["split"] = "test"
        else:
            # Fallback for subjects found in folders but not in your manual lists
            rec["split"] = "excluded"
            
            
def main() -> int:
    args = parse_args()

    root = args.root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")

    pairs, report = collect_subjects(
        root,
        t2stack_mat_pat=args.t2stack_mat,
        t2stack_nii_pat=args.t2stack_nii,
        mask_mat_pat=args.mask_mat,
        mu_mat_pat=args.mu_mat,
        pred_mat_pat=args.pred_mat,
        strict=args.strict,
    )

    if not pairs:
        raise SystemExit("No valid subject pairs found.")

    assign_splits(
        pairs,
        mode=args.split,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        shuffle=not args.no_shuffle,
        person_regex=None if args.split_per_scan else args.person_regex,
    )

    counts = {s: sum(p["split"] == s for p in pairs) for s in ("train", "val", "test")}
    n_people = len({(p.get("meta") or {}).get("person", p["id"]) for p in pairs})
    print(f"   splits: {counts}  ({n_people} people)")
    leaks = find_split_leaks(pairs, args.person_regex)
    if leaks:
        print(format_leaks(leaks))

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")

    if args.report:
        rep_path = args.report.expanduser().resolve()
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"✅ Wrote {len(pairs)} subjects to: {out_path}")
    print(f"   Skipped: {report['n_skipped']} / Found: {report['n_found']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
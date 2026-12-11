"""
Train ProbUNet3D from a training YAML + the data/preprocess YAML.

    python scripts/train.py --config configs/probabilistic_train.yaml \
        --manifest experiments/<exp_name>/workspace_root/manifest.json
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# the codebase imports both `src.vibes_pipe...` and `vibes_pipe...`
sys.path[:0] = [str(REPO), str(REPO / "src")]

import yaml  # noqa: E402

from src.vibes_pipe.data.builders import build_data  # noqa: E402
from src.vibes_pipe.training.builders import build_engine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="Training YAML (model/loss/optimizer/trainer).")
    ap.add_argument("--data-config", default=str(REPO / "configs/preprocess.yaml"),
                    help="YAML with data/preprocess/augmentation/dataloader sections.")
    ap.add_argument("--manifest", help="Override data.manifest_path.")
    ap.add_argument("--device", help="Override trainer.device (cuda / cpu / mps).")
    ap.add_argument("--epochs", type=int, help="Override trainer.num_epochs.")
    ap.add_argument("--label-mode", choices=["gt", "pseudo", "prefer_pseudo"],
                    help="Training labels: gt, pseudo (exported masks only), or prefer_pseudo "
                         "(exported mask where one exists, else GT). Val/test always use GT.")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    for key in ("data", "preprocess", "augmentation", "dataloader"):
        cfg[key] = data_cfg.get(key, {})

    if args.manifest:
        cfg["data"]["manifest_path"] = args.manifest
    if args.device:
        cfg["trainer"]["device"] = args.device
    if args.epochs:
        cfg["trainer"]["num_epochs"] = args.epochs
    if args.label_mode:
        cfg["data"]["label_mode"] = args.label_mode

    data = build_data(cfg)
    print(f"train/val/test subjects: {len(data['train_ds'])}/{len(data['val_ds'])}/{len(data['test_ds'])}")
    train_ds = data["train_ds"]
    n_pseudo = sum(s.pseudo_mat is not None for s in train_ds.samples)
    print(f"training labels: {train_ds.label_mode} ({n_pseudo} of {len(train_ds)} train subjects have an exported pseudo-GT)")
    if train_ds.label_mode != "gt" and n_pseudo == 0:
        print("  note: no pseudo_mask.mat found under the workspace train/ folders; training on GT only")

    engine = build_engine(cfg)
    engine.fit(data["train_loader"], data["val_loader"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

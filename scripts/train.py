"""
Train ProbUNet3D from a training YAML + the data/preprocess YAML.

    python scripts/train.py --config configs/probabilistic_train.yaml \
        --manifest experiments/<exp_name>/workspace_root/manifest.json --run-name lab_run1

Fine-tune an existing checkpoint instead of starting from random weights:

    python scripts/train.py --config configs/probabilistic_train.yaml \
        --manifest experiments/<exp_name>/workspace_root/manifest.json \
        --init-checkpoint path/to/original.pt --run-name lab_finetune1 --epochs 30
"""

from __future__ import annotations
import argparse
import sys
import torch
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
    ap.add_argument("--run-name", help="Write checkpoints/<name>_best.pt, <name>_last.pt and "
                                       "<name>_history.json instead of the paths in the config.")
    ap.add_argument("--init-checkpoint", help="Start from these model weights (fine-tuning). "
                                              "Optimizer state is not restored.")
    ap.add_argument("--lr", type=float, help="Learning rate. Default when fine-tuning: 1e-4.")
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"],
                    help="cosine = decay the lr smoothly to 1%% of its start by the last epoch.")
    ap.add_argument("--beta-warmup", type=int, help="KL warmup epochs. Default when fine-tuning: 0 "
                                                   "(the pretrained latent space is kept from epoch 1).")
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

    trainer = cfg["trainer"]
    if args.run_name:
        trainer["save_path"] = f"checkpoints/{args.run_name}_best.pt"
        trainer["final_save_path"] = f"checkpoints/{args.run_name}_last.pt"
        trainer["history_save_path"] = f"checkpoints/{args.run_name}_history.json"

    init_ckpt = args.init_checkpoint or trainer.get("init_checkpoint")
    optim_kwargs = cfg.setdefault("optimizer", {}).setdefault("kwargs", {}) or {}
    cfg["optimizer"]["kwargs"] = optim_kwargs
    loss_kwargs = cfg.get("loss", {}).get("kwargs", {})
    if args.lr is not None:
        optim_kwargs["lr"] = args.lr
    elif init_ckpt:
        optim_kwargs["lr"] = 1e-4
    if args.lr_schedule:
        trainer["lr_schedule"] = args.lr_schedule
    if args.beta_warmup is not None:
        loss_kwargs["beta_warmup"] = args.beta_warmup
    elif init_ckpt and "beta_warmup" in loss_kwargs:
        loss_kwargs["beta_warmup"] = 0

    if init_ckpt:
        init_path = Path(init_ckpt).expanduser().resolve()
        if not init_path.exists():
            ap.error(f"--init-checkpoint not found: {init_path}")
        for key in ("save_path", "final_save_path"):
            if Path(trainer.get(key, "")).expanduser().resolve() == init_path:
                ap.error(f"trainer.{key} is the checkpoint you are fine-tuning from ({init_path}); "
                         f"it would be overwritten. Pass --run-name to write elsewhere.")

    seed = cfg.get("seed")
    if seed is not None:
        import random
        import numpy as np
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"seed: {seed}")

    data = build_data(cfg)
    from src.vibes_pipe.data.splits import find_split_leaks, format_leaks
    leaks = find_split_leaks(data["train_ds"].manifest.get("pairs", []))
    if leaks:
        print(format_leaks(leaks, limit=5))
    print(f"train/val/test subjects: {len(data['train_ds'])}/{len(data['val_ds'])}/{len(data['test_ds'])}")
    train_ds = data["train_ds"]
    n_pseudo = sum(s.pseudo_mat is not None for s in train_ds.samples)
    print(f"training labels: {train_ds.label_mode} ({n_pseudo} of {len(train_ds)} train subjects have an exported pseudo-GT)")
    if train_ds.label_mode != "gt" and n_pseudo == 0:
        print("  note: no pseudo_mask.mat found under the workspace train/ folders; training on GT only")

    engine = build_engine(cfg)
    if init_ckpt:
        ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        try:
            engine.model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            raise SystemExit(f"Checkpoint does not match the model in {args.config} "
                             f"(probabilistic vs deterministic, or different feature_channels?):\n{e}")
        epoch = ckpt.get("epoch", "?") if isinstance(ckpt, dict) else "?"
        print(f"fine-tuning from {init_path} (epoch {epoch}); lr={optim_kwargs.get('lr', 'default')}, "
              f"beta_warmup={loss_kwargs.get('beta_warmup', 'n/a')}, "
              f"lr_schedule={trainer.get('lr_schedule') or 'constant'}")
    print(f"checkpoints: best -> {trainer['save_path']}, last -> {trainer['final_save_path']}")
    engine.fit(data["train_loader"], data["val_loader"], validate_first=bool(init_ckpt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

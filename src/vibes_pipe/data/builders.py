from __future__ import annotations
import json
import os
from typing import Any, Dict
from pathlib import Path

from torch.utils.data import DataLoader

from src.vibes_pipe.data.dataset import ManifestDataset
from src.vibes_pipe.data.transforms import Preprocessor
from src.vibes_pipe.augmentation.builders import build_train_augmenter


def build_data(cfg: Dict[str, Any]):
    data_cfg = cfg.get("data", {})
    preprocess_cfg = cfg.get("preprocess", {})
    augment_cfg = cfg.get("augmentation", {})
    loader_cfg = cfg.get("dataloader", {})

    manifest_path = data_cfg.get("manifest_path", "")
    if not manifest_path:
        raise ValueError("Missing cfg['data']['manifest_path'].")

    # Which labels to train on: "gt" (default), "pseudo", or "prefer_pseudo" (pseudo mask
    # where one was exported, GT otherwise). Only the train split uses it; val/test always
    # score against GT. Read from data.label_mode, falling back to preprocess.dataset.
    dataset_cfg = preprocess_cfg.get("dataset", {}) or {}
    label_mode = data_cfg.get("label_mode") or dataset_cfg.get("label_mode") or "gt"
    pseudo_dir = data_cfg.get("pseudo_dir") or dataset_cfg.get("pseudo_dir")

    # Preprocessed volumes are cached on disk (default <workspace_root>/.preproc_cache) so
    # CLAHE/resampling run once per subject instead of every epoch. cache: false disables.
    cache_dir = None
    if data_cfg.get("cache", True):
        cache_dir = data_cfg.get("cache_dir")
        if not cache_dir:
            ws = data_cfg.get("workspace_root") or json.loads(Path(manifest_path).read_text())["workspace_root"]
            cache_dir = Path(ws) / ".preproc_cache"

    preprocessor = Preprocessor(preprocess_cfg)
    train_augmenter = build_train_augmenter(augment_cfg) if augment_cfg else None
    if train_augmenter is None:
        print("augmentation: off")

    train_ds = ManifestDataset(
        manifest=Path(manifest_path),
        split="train",
        preprocessor=preprocessor,
        augmenter=train_augmenter,
        label_mode=label_mode,
        pseudo_dir=pseudo_dir,
        cache_dir=cache_dir,
    )

    val_ds = ManifestDataset(
        manifest=Path(manifest_path),
        split="val",
        preprocessor=preprocessor,
        augmenter=None,
        cache_dir=cache_dir,
    )

    test_ds = ManifestDataset(
        manifest=Path(manifest_path),
        split="test",
        preprocessor=preprocessor,
        augmenter=None,
        cache_dir=cache_dir,
    )

    # Worker processes load + augment volumes in parallel with GPU training.
    # "auto" = up to 8, leaving a couple of cores free.
    num_workers = loader_cfg.get("num_workers", "auto")
    if num_workers == "auto":
        num_workers = max(0, min(8, (os.cpu_count() or 1) - 2))
    num_workers = int(num_workers)
    loader_kw = dict(
        batch_size=loader_cfg.get("batch_size", 2),
        num_workers=num_workers,
        pin_memory=loader_cfg.get("pin_memory", True),
        persistent_workers=num_workers > 0,
    )
    print(f"data: num_workers={num_workers}, preprocessing cache={cache_dir or 'off'}")

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }
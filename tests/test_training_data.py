# Training data path: augmentation is actually built from the shipped config,
# the preprocessing cache is reused/invalidated correctly, and engine defaults.

import os
from pathlib import Path

import numpy as np
import scipy.io as sio
import yaml

from src.vibes_pipe.augmentation.augment_pipeline import MREAugmentation
from src.vibes_pipe.augmentation.builders import build_train_augmenter
from src.vibes_pipe.data.builders import build_data
from src.vibes_pipe.data.dataset import ManifestDataset
from src.vibes_pipe.data.transforms import Preprocessor
from src.vibes_pipe.training.engine import TrainEngine

REPO = Path(__file__).resolve().parents[1]
PRE = {"target_size": [16, 16, 8], "clahe": {"enabled": False}}


def _workspace(root, noise=False):
    import json
    pairs = []
    for sid, split in (("S001", "train"), ("S002", "train"), ("S003", "val")):
        d = root / split / sid
        d.mkdir(parents=True)
        img = np.zeros((20, 20, 10), np.float32); img[4:16, 4:16, 2:8] = np.random.rand(12, 12, 6) + 1
        sio.savemat(d / "t2stack.mat", {"t2stack": img})
        gt = np.zeros(img.shape, np.uint8); gt[6:14, 6:14, 3:7] = 1
        sio.savemat(d / "GT(human).mat", {"mask": gt})
        files = {"t2stack": {"dst": f"{split}/{sid}/t2stack.mat"}, "GT(human)": {"dst": f"{split}/{sid}/GT(human).mat"}}
        pairs.append({"id": sid, "split": split, "scanner_type": "GE", "files": files})
    (root / "manifest.json").write_text(json.dumps({"workspace_root": str(root), "pairs": pairs}))
    return root / "manifest.json"


def test_shipped_config_builds_augmenter():
    cfg = yaml.safe_load((REPO / "configs/preprocess.yaml").read_text())
    for aug_cfg in (cfg["augmentation"], cfg):          # section alone, or the whole config
        aug = build_train_augmenter(aug_cfg)
        assert isinstance(aug, MREAugmentation)
        assert aug.spatial_augmenter is not None and aug.noise_augmenter is not None
    assert build_train_augmenter({**cfg["augmentation"], "enabled": False}) is None


def test_augmentation_changes_image_and_keeps_label_binary():
    cfg = yaml.safe_load((REPO / "configs/preprocess.yaml").read_text())["augmentation"]
    aug = build_train_augmenter({**cfg, "apply_prob": 1.0})
    img = np.zeros((16, 16, 8), np.float32); img[4:12, 4:12, 2:6] = 1.0
    lbl = (img > 0).astype(np.float32)
    noise = np.random.default_rng(0).normal(size=img.shape).astype(np.float32)

    changed = 0
    for _ in range(5):
        a_img, a_lbl, _ = aug(image=img.copy(), label=lbl.copy(), subject_id="S001", noise_field=noise.copy())
        assert a_img.shape == img.shape and set(np.unique(a_lbl)) <= {0.0, 1.0}
        changed += not np.allclose(a_img, img)
    assert changed == 5
    # no noise available for this subject: must not crash
    aug(image=img.copy(), label=lbl.copy(), subject_id="S001", noise_field=None)


def test_preprocessing_cache_reused_and_invalidated(tmp_path):
    manifest = _workspace(tmp_path / "ws")
    cache = tmp_path / "cache"
    ds = ManifestDataset(manifest=manifest, split="train", preprocessor=Preprocessor(PRE), cache_dir=cache)

    first = ds[0]
    files = sorted(cache.glob("*.npz"))
    assert len(files) == 1
    again = ds[0]
    assert np.array_equal(first["image"], again["image"]) and np.array_equal(first["label"], again["label"])

    # matches the uncached result exactly
    plain = ManifestDataset(manifest=manifest, split="train", preprocessor=Preprocessor(PRE))[0]
    assert np.array_equal(first["image"], plain["image"]) and np.array_equal(first["label"], plain["label"])

    # touching the label (e.g. a re-exported pseudo mask) or changing settings -> new entry
    gt = Path(ds.samples[0].gt_mat); st = gt.stat()
    os.utime(gt, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    ds[0]
    ManifestDataset(manifest=manifest, split="train", cache_dir=cache,
                    preprocessor=Preprocessor({**PRE, "target_size": [16, 16, 16]}))[0]
    assert len(list(cache.glob("*.npz"))) == 3


def test_build_data_enables_cache_augmentation_and_workers(tmp_path):
    manifest = _workspace(tmp_path / "ws")
    cfg = yaml.safe_load((REPO / "configs/preprocess.yaml").read_text())
    cfg["data"]["manifest_path"] = str(manifest)
    cfg["preprocess"] = PRE
    cfg["dataloader"]["num_workers"] = 2

    data = build_data(cfg)
    assert data["train_ds"].augmenter is not None
    assert data["val_ds"].augmenter is None and data["test_ds"].augmenter is None
    assert data["train_ds"].cache_dir == (tmp_path / "ws" / ".preproc_cache").resolve()
    assert data["train_loader"].num_workers == 2

    batch = next(iter(data["train_loader"]))                 # runs augmentation in worker processes
    assert batch["image"].shape == (2, 1, 16, 16, 8)
    assert list((tmp_path / "ws" / ".preproc_cache").glob("*.npz"))


def test_engine_validates_all_batches_by_default():
    import torch
    engine = TrainEngine(model=torch.nn.Identity(), criterion=None, optimizer=None)
    assert engine.fast_val is False
    det = yaml.safe_load((REPO / "configs/deterministic_train.yaml").read_text())["trainer"]
    assert det["save_path"] != det["final_save_path"]


def test_train_script_fine_tunes_from_checkpoint(tmp_path):
    import subprocess
    import sys
    import torch

    manifest = _workspace(tmp_path / "ws")
    cfg = yaml.safe_load((REPO / "configs/probabilistic_train.yaml").read_text())
    cfg["model"]["kwargs"].update(feature_channels=[8, 8], num_res_units=1)
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg))
    data = yaml.safe_load((REPO / "configs/preprocess.yaml").read_text())
    data["preprocess"] = PRE
    data["dataloader"]["num_workers"] = 0
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data))

    def train(*extra):
        return subprocess.run(
            [sys.executable, str(REPO / "scripts/train.py"), "--config", str(tmp_path / "train.yaml"),
             "--data-config", str(tmp_path / "data.yaml"), "--manifest", str(manifest),
             "--device", "cpu", "--epochs", "1", *extra],
            cwd=tmp_path, capture_output=True, text=True)

    r = train("--run-name", "base")
    assert r.returncode == 0, r.stderr[-2000:]
    base = tmp_path / "checkpoints" / "base_last.pt"

    r = train("--run-name", "ft", "--init-checkpoint", str(base))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "fine-tuning from" in r.stdout and "lr=0.0001" in r.stdout and "beta_warmup=0" in r.stdout
    assert "[Epoch 000] starting weights" in r.stdout
    assert torch.load(tmp_path / "checkpoints" / "ft_best.pt", weights_only=True)["epoch"] in (0, 1)

    # refuses to overwrite the checkpoint it starts from
    r = train("--run-name", "base", "--init-checkpoint", str(base))
    assert r.returncode != 0 and "would be overwritten" in r.stderr

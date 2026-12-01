# Tests for src/vibes_pipe/infer: MC sampling shapes and the GUI output contract.
# Uses a tiny ProbUNet3D on CPU so it runs in a few seconds.

import json

import numpy as np
import pytest
import scipy.io as sio
import torch

from src.vibes_pipe.data.dataset import ManifestDataset
from src.vibes_pipe.data.transforms import Preprocessor
from src.vibes_pipe.infer import InferenceEngine, load_model, monte_carlo_sampling
from src.vibes_pipe.models.prob_unet import ProbUNet3D

TINY = dict(image_channels=1, mask_channels=1, latent_dim=2, feature_channels=[4, 8], num_res_units=1)


def _model(inject_latent):
    torch.manual_seed(0)
    return ProbUNet3D(**TINY, inject_latent=inject_latent).eval()


def test_mc_sampling_probabilistic_shapes_and_padding():
    x = torch.randn(1, 1, 20, 18, 10)  # not a multiple of 16 -> exercises auto-padding
    out = monte_carlo_sampling(_model(True), x, n_samples=3)

    assert out["samples"].shape == (3, 1, 1, 20, 18, 10)
    assert out["mean"].shape == (1, 1, 20, 18, 10)
    assert out["latent"].shape == (3, 2)
    assert 0.0 <= out["samples"].min() and out["samples"].max() <= 1.0
    assert {"predictive_entropy", "std", "ged"} <= set(out["uncertainty"])


def test_mc_sampling_deterministic_returns_one_sample():
    out = monte_carlo_sampling(_model(False), torch.randn(1, 1, 16, 16, 16), n_samples=5)
    assert out["samples"].shape[0] == 1
    assert out["latent"] is None


def test_mc_sampling_sliding_window_matches_input_shape():
    out = monte_carlo_sampling(_model(True), torch.randn(1, 1, 24, 24, 16), n_samples=2, window_size=(16, 16, 16))
    assert out["samples"].shape == (2, 1, 1, 24, 24, 16)


def _write_workspace(root, orig_shape):
    sub = root / "test" / "S001"
    sub.mkdir(parents=True)
    img = np.random.rand(*orig_shape).astype(np.float32) + 0.1
    gt = np.zeros(orig_shape, np.uint8)
    gt[4:12, 4:12, 2:6] = 1
    sio.savemat(sub / "t2stack.mat", {"t2stack": img})
    sio.savemat(sub / "GT(human).mat", {"mask": gt})
    manifest = {
        "workspace_root": str(root),
        "pairs": [{
            "id": "S001",
            "split": "test",
            "scanner_type": "SIEMENS",
            "files": {"t2stack": {"dst": "test/S001/t2stack.mat"}, "GT(human)": {"dst": "test/S001/GT(human).mat"}},
            "meta": {"geometry_preprocess": {"orig_t2stack_shape": list(orig_shape)}},
        }],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root / "manifest.json"


def test_engine_writes_gui_outputs_at_original_shape(tmp_path):
    orig_shape = (20, 18, 8)
    manifest = _write_workspace(tmp_path / "ws", orig_shape)
    ds = ManifestDataset(
        manifest=manifest,
        split="test",
        preprocessor=Preprocessor({"target_size": [16, 16, 16], "clahe": {"enabled": False}}),
    )
    engine = InferenceEngine(_model(True), ds, save_dir=tmp_path / "out", device="cpu")
    summary = engine.run_inference(n_mc_samples=2)

    sub = tmp_path / "out" / "S001"
    assert np.load(sub / "prob_map.npy").shape == (1, *orig_shape)
    assert np.load(sub / "pred_mask.npy").shape == orig_shape
    assert np.load(sub / "mc_samples.npy").shape == (2, 1, *orig_shape)
    assert (sub / "prob_map.mat").exists() and (sub / "pred_mask.mat").exists()

    meta = json.loads((sub / "meta.json").read_text())
    for key in ("id", "scanner_type", "dice", "n_mc_samples", "mean_entropy", "ged", "mean_std", "saved_at"):
        assert key in meta
    assert meta["n_mc_samples"] == 2 and meta["model_shape"] == [16, 16, 16]
    assert summary["n_subjects"] == 1 and (tmp_path / "out" / "summary.json").exists()


def test_load_model_roundtrip(tmp_path):
    model = _model(True)
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"epoch": 3, "model_state_dict": model.state_dict(), "optimizer_state_dict": {}, "val_dice": 0.5}, ckpt)

    cfg = {"model": {"class_name": "ProbUNet3D", "kwargs": {**TINY, "inject_latent": True}}}
    loaded, meta = load_model(ckpt, cfg=cfg, device="cpu")
    assert meta["epoch"] == 3 and meta["val_dice"] == pytest.approx(0.5)
    assert not loaded.training


def test_real_mask_from_exclusion_removes_background_and_maskx():
    from src.vibes_pipe.data.masks import real_mask_from_exclusion

    rng = np.random.default_rng(0)
    image = rng.normal(10, 2, (32, 32, 8)).astype(np.float32)   # dark noisy background
    brain = np.zeros(image.shape, bool); brain[8:24, 8:24, 2:6] = True
    eyes = np.zeros(image.shape, bool); eyes[1:5, 10:20, 2:4] = True
    image[brain | eyes] = 100.0                                   # both bright
    maskx = eyes.astype(np.uint8)                                 # hand-drawn exclusion over the eyes

    real = real_mask_from_exclusion(image, maskx)
    assert real.dtype == np.uint8
    assert np.array_equal(real.astype(bool), brain)

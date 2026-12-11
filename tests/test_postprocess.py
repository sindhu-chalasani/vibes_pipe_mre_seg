# Post-processing of predicted masks, its hook in InferenceEngine, and the eval script.

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from src.vibes_pipe.infer.postprocess import postprocess_from_cfg, postprocess_mask

REPO = Path(__file__).resolve().parents[1]


def _brain():
    m = np.zeros((30, 30, 12), bool)
    m[5:25, 5:25, 2:10] = True
    return m


def test_keep_largest_removes_islands():
    pred = _brain().copy()
    pred[0:2, 0:2, 0:2] = True                       # stray island
    out = postprocess_mask(pred, keep_largest=True)
    assert out.dtype == np.uint8 and np.array_equal(out.astype(bool), _brain())


def test_min_size_keeps_big_pieces_only():
    pred = _brain().copy()
    pred[0:2, 0:2, 0:2] = True                       # 8 voxels
    pred[27:30, 27:30, 0:12] = True                  # 108 voxels
    out = postprocess_mask(pred, min_size=50).astype(bool)
    assert out[28, 28, 5] and not out[0, 0, 0]


def test_fill_holes_3d_vs_2d():
    pred = _brain().copy()
    pred[12:16, 12:16, 4:7] = False                  # enclosed cavity
    assert postprocess_mask(pred, fill_holes_mode="3d").astype(bool)[13, 13, 5]

    tunnel = _brain().copy()
    tunnel[12:16, 12:16, :] = False                  # open at top/bottom: not a 3-D hole
    assert not postprocess_mask(tunnel, fill_holes_mode="3d").astype(bool)[13, 13, 5]
    assert postprocess_mask(tunnel, fill_holes_mode="2d").astype(bool)[13, 13, 5]


def test_cfg_off_is_identity():
    pred = np.random.default_rng(0).random((10, 10, 5)) > 0.5
    assert np.array_equal(postprocess_from_cfg(pred, None), pred.astype(np.uint8))
    assert np.array_equal(postprocess_from_cfg(pred, {"keep_largest": False, "fill_holes": False}),
                          pred.astype(np.uint8))


def _fake_outputs(tmp_path):
    ws, out = tmp_path / "ws", tmp_path / "out"
    pairs = []
    for i in range(3):
        sid = f"S{i}"
        (ws / "test" / sid).mkdir(parents=True)
        sio.savemat(ws / "test" / sid / "GT(human).mat", {"mask": _brain().astype(np.uint8)})
        prob = _brain().astype(np.float32) * 0.9
        prob[0:3, 0:3, 0:3] = 0.8                    # false-positive island the model "predicted"
        (out / sid).mkdir(parents=True)
        np.save(out / sid / "prob_map.npy", prob[None])
        pairs.append({"id": sid, "split": "test", "files": {"GT(human)": {"dst": f"test/{sid}/GT(human).mat"}}})
    (ws / "manifest.json").write_text(json.dumps({"workspace_root": str(ws), "pairs": pairs}))
    return ws / "manifest.json", out


def test_eval_script_finds_improvement(tmp_path):
    manifest, out = _fake_outputs(tmp_path)
    r = subprocess.run([sys.executable, str(REPO / "scripts/eval_postprocess.py"), "--output-dir", str(out),
                        "--manifest", str(manifest), "--csv", str(tmp_path / "d.csv")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "3 subjects" in r.stdout and "Best:" in r.stdout and "keep_largest: true" in r.stdout
    assert (tmp_path / "d.csv").read_text().count("\n") == 1 + 3 * 3 * 6


def test_engine_records_raw_and_postprocessed_dice(tmp_path):
    import torch
    from src.vibes_pipe.data.dataset import ManifestDataset
    from src.vibes_pipe.data.transforms import Preprocessor
    from src.vibes_pipe.infer import InferenceEngine
    from src.vibes_pipe.models.prob_unet import ProbUNet3D

    ws = tmp_path / "ws"; (ws / "test" / "S1").mkdir(parents=True)
    sio.savemat(ws / "test" / "S1" / "t2stack.mat", {"t2stack": np.random.rand(16, 16, 8).astype(np.float32) + 0.1})
    sio.savemat(ws / "test" / "S1" / "GT(human).mat", {"mask": np.ones((16, 16, 8), np.uint8)})
    (ws / "manifest.json").write_text(json.dumps({"workspace_root": str(ws), "pairs": [{
        "id": "S1", "split": "test", "scanner_type": "GE",
        "files": {"t2stack": {"dst": "test/S1/t2stack.mat"}, "GT(human)": {"dst": "test/S1/GT(human).mat"}}}]}))
    ds = ManifestDataset(manifest=ws / "manifest.json", split="test",
                         preprocessor=Preprocessor({"target_size": [16, 16, 16], "clahe": {"enabled": False}}))
    torch.manual_seed(0)
    model = ProbUNet3D(image_channels=1, mask_channels=1, latent_dim=2, feature_channels=[4, 8], num_res_units=1)
    engine = InferenceEngine(model.eval(), ds, save_dir=tmp_path / "out", device="cpu")
    summary = engine.run_inference(n_mc_samples=2, postprocess={"keep_largest": True, "fill_holes": "3d"})

    meta = json.loads((tmp_path / "out" / "S1" / "meta.json").read_text())
    assert meta["postprocess"]["keep_largest"] and meta["dice_raw"] is not None
    assert summary["postprocess"] and "dice_raw" in summary["metrics"]
    pred = np.load(tmp_path / "out" / "S1" / "pred_mask.npy")
    labels = __import__("scipy.ndimage", fromlist=["label"]).label(pred, np.ones((3, 3, 3)))[1]
    assert labels <= 1

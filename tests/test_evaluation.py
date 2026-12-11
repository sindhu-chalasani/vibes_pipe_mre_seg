# Boundary metrics, run comparison script, and reproducible (seeded) inference.

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from src.vibes_pipe.metric.eval_metrics import HausdorffDistance, hd95, surface_dice

REPO = Path(__file__).resolve().parents[1]


def _cube(shift=0):
    m = np.zeros((40, 40, 20), bool)
    m[10 + shift:30 + shift, 10:30, 5:15] = True
    return m


def test_hd95_and_surface_dice_known_values():
    a, b = _cube(), _cube(2)
    assert hd95(a, a) == 0.0 and surface_dice(a, a) == 1.0
    assert hd95(a, b) == 2.0                              # voxels
    assert hd95(a, b, spacing=(1.5, 1, 1)) == 3.0         # mm
    assert surface_dice(a, b, tolerance=2) == 1.0 and surface_dice(a, b, tolerance=1) < 1.0
    assert hd95(a, np.zeros_like(a)) is None


def test_old_wrapper_no_longer_returns_inf():
    import torch
    a, b = _cube(), _cube(2)
    assert HausdorffDistance()(torch.from_numpy(a), torch.from_numpy(b)) == 2.0


def test_compare_runs_script(tmp_path):
    ws = tmp_path / "ws"
    pairs = []
    for i in range(3):
        sid = f"S{i}"
        (ws / "test" / sid).mkdir(parents=True)
        sio.savemat(ws / "test" / sid / "GT(human).mat", {"mask": _cube().astype(np.uint8)})
        for run, shift in (("a", 3), ("b", 1)):           # run b is closer to GT
            (tmp_path / run / sid).mkdir(parents=True)
            np.save(tmp_path / run / sid / "pred_mask.npy", _cube(shift).astype(np.uint8))
        pairs.append({"id": sid, "split": "test", "scanner_type": "GE" if i else "SIEMENS",
                      "files": {"GT(human)": {"dst": f"test/{sid}/GT(human).mat"}},
                      "meta": {"geometry_preprocess": {"orig_t2stack_spacing": [2.0, 2.0, 2.0]}}})
    (ws / "manifest.json").write_text(json.dumps({"workspace_root": str(ws), "pairs": pairs}))

    r = subprocess.run([sys.executable, str(REPO / "scripts/compare_runs.py"), str(tmp_path / "a"),
                        str(tmp_path / "b"), "--manifest", str(ws / "manifest.json"), "--csv", str(tmp_path / "c.csv")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "3 subjects in both runs" in r.stdout and "HD95 in mm" in r.stdout
    dice_line = next(l for l in r.stdout.splitlines() if l.startswith("dice"))
    assert "+0." in dice_line and dice_line.split()[5] == "3"   # all 3 better
    hd_line = next(l for l in r.stdout.splitlines() if l.startswith("hd95"))
    assert hd_line.split()[2:4] == ["6.0000", "2.0000"]         # 3 vox * 2 mm -> 1 vox * 2 mm
    assert "SIEMENS" in r.stdout and (tmp_path / "c.csv").exists()


def test_seeded_inference_is_reproducible(tmp_path):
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
    model = ProbUNet3D(image_channels=1, mask_channels=1, latent_dim=2, feature_channels=[4, 8], num_res_units=1).eval()

    outs = []
    for k in range(2):
        torch.manual_seed(k)                                   # global RNG differs between runs
        meta = InferenceEngine(model, ds, save_dir=tmp_path / f"o{k}", device="cpu").run_inference(n_mc_samples=3)
        outs.append(np.load(tmp_path / f"o{k}" / "S1" / "mc_samples.npy"))
        assert meta["metrics"]["hd95"] is not None and meta["metrics"]["surface_dice"] is not None
    assert np.array_equal(outs[0], outs[1])

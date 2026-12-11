# diagnose_ceiling.py on a workspace with real spacing, and the cosine lr schedule.

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.io as sio
import torch
import yaml

from src.vibes_pipe.optim.builders import build_scheduler

REPO = Path(__file__).resolve().parents[1]


def _ellipsoid(shape, r):
    g = np.mgrid[[slice(0, s) for s in shape]].astype(float)
    c = [(s - 1) / 2 for s in shape]
    return sum(((g[i] - c[i]) / r[i]) ** 2 for i in range(3)) <= 1


def test_diagnose_ceiling_with_resampling(tmp_path):
    ws = tmp_path / "ws"
    shape = (64, 64, 24)
    pairs = []
    for i in range(2):
        sid = f"2023-U7487-000{i}-AB-01"
        d = ws / "test" / sid; d.mkdir(parents=True)
        brain = _ellipsoid(shape, (26, 22, 10))
        img = brain * 100.0 + np.random.rand(*shape)
        sio.savemat(d / "t2stack.mat", {"t2stack": img.astype(np.float32)})
        nib.save(nib.Nifti1Image(img.astype(np.float32), np.diag([1.875, 1.875, 3.0, 1])), d / "t2stack.nii")
        sio.savemat(d / "GT(human).mat", {"mask": brain.astype(np.uint8)})
        pred = np.roll(brain, 1, axis=0); pred[0:2, 0:2, 0:2] = True        # edge shift + a far speck
        (tmp_path / "pred" / sid).mkdir(parents=True)
        np.save(tmp_path / "pred" / sid / "pred_mask.npy", pred.astype(np.uint8))
        f = {k: {"dst": f"test/{sid}/{n}"} for k, n in
             (("t2stack", "t2stack.mat"), ("t2stack_nii", "t2stack.nii"), ("GT(human)", "GT(human).mat"))}
        pairs.append({"id": sid, "split": "test", "files": f,
                      "meta": {"geometry_preprocess": {"orig_t2stack_spacing": [1.875, 1.875, 3.0]}}})
    (ws / "manifest.json").write_text(json.dumps({"workspace_root": str(ws), "pairs": pairs}))
    data = yaml.safe_load((REPO / "configs/preprocess.yaml").read_text())
    data["preprocess"]["target_size"] = [48, 48, 32]                        # downsample in-plane, like the lab data
    (tmp_path / "pre.yaml").write_text(yaml.safe_dump(data))

    r = subprocess.run([sys.executable, str(REPO / "scripts/diagnose_ceiling.py"), "--manifest", str(ws / "manifest.json"),
                        "--data-config", str(tmp_path / "pre.yaml"), "--pred-dir", str(tmp_path / "pred"),
                        "--csv", str(tmp_path / "d.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "2 subjects" in out and "binary target" in out and "Where the model's errors are" in out
    ceil = float(next(l for l in out.splitlines() if "binary target" in l).split()[3])
    assert 0.9 < ceil < 1.0                                                 # round trip loses a little
    assert "Reading:" in out and (tmp_path / "d.csv").exists()


def test_cosine_schedule_decays_to_min():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1e-4)
    sched = build_scheduler({"trainer": {"lr_schedule": "cosine"}}, opt, num_epochs=10)
    lrs = []
    for _ in range(10):
        opt.step(); sched.step(); lrs.append(opt.param_groups[0]["lr"])
    assert all(a >= b for a, b in zip(lrs, lrs[1:])) and abs(lrs[-1] - 1e-6) < 1e-9
    assert build_scheduler({"trainer": {}}, opt, 10) is None

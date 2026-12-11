# Pseudo-label loop: GUI export writes pseudo_mask.mat -> training dataset picks it up.

import json

import numpy as np
import pytest
import scipy.io as sio

from src.vibes_pipe.data.builders import build_data
from src.vibes_pipe.data.dataset import ManifestDataset

SHAPE = (12, 10, 6)


def _workspace(root):
    """Two train subjects + one val subject, with GT masks."""
    pairs = []
    for sid, split in (("S001", "train"), ("S002", "train"), ("S003", "val")):
        d = root / split / sid
        d.mkdir(parents=True)
        sio.savemat(d / "t2stack.mat", {"t2stack": np.random.rand(*SHAPE).astype(np.float32) + 0.1})
        gt = np.zeros(SHAPE, np.uint8); gt[2:6, 2:6, 1:3] = 1
        sio.savemat(d / "GT(human).mat", {"mask": gt})
        pairs.append({"id": sid, "split": split, "scanner_type": "GE", "files": {
            "t2stack": {"dst": f"{split}/{sid}/t2stack.mat"},
            "GT(human)": {"dst": f"{split}/{sid}/GT(human).mat"}}})
    (root / "manifest.json").write_text(json.dumps({"workspace_root": str(root), "pairs": pairs}))
    return root / "manifest.json"


def _inference_outputs(out, sid, k=3):
    """Fake InferenceEngine output for one subject; sample j is a cube of side 2+j."""
    d = out / sid
    d.mkdir(parents=True)
    samples = np.zeros((k, 1, *SHAPE), np.float32)
    for j in range(k):
        samples[j, 0, : 2 + j, : 2 + j, : 2 + j] = 0.9
    np.save(d / "mc_samples.npy", samples)
    np.save(d / "prob_map.npy", samples.mean(0))
    np.save(d / "pred_mask.npy", (samples.mean(0)[0] > 0.5).astype(np.uint8))
    (d / "meta.json").write_text(json.dumps({
        "id": sid, "scanner_type": "GE", "dice": 0.5, "n_mc_samples": k, "mean_entropy": 0.1,
        "ged": 0.2, "mean_std": 0.1, "threshold": 0.5, "saved_at": "now"}))
    return samples


@pytest.fixture
def gui(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import gui.backend.config as gui_config

    ws, out = tmp_path / "ws", tmp_path / "out"
    manifest = _workspace(ws)
    samples = _inference_outputs(out, "S001")
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    monkeypatch.setenv("MANIFEST_PATH", str(manifest))
    monkeypatch.setenv("WORKSPACE_ROOT", str(ws))
    monkeypatch.setattr(gui_config, "_cfg", None)
    from gui.backend.main import app
    return TestClient(app), ws, manifest, samples


def test_export_then_dataset_trains_on_pseudo_label(gui):
    client, ws, manifest, samples = gui

    r = client.post("/api/subjects/S001/set-pseudo-gt", json={"sample_index": 2})
    assert r.status_code == 200, r.text
    assert (ws / "train" / "S001" / "pseudo_mask.mat").exists()

    # sidebar/detail report the export, and the slider gets the volume shape
    s001 = next(s for s in client.get("/api/subjects").json() if s["id"] == "S001")
    assert s001["pseudo_gt"]["sample_index"] == 2
    assert client.get("/api/subjects/S001").json()["prob_shape"] == [1, *SHAPE]

    ds = ManifestDataset(manifest=manifest, split="train", label_mode="prefer_pseudo", return_dict=True)
    by_id = {s.id: s for s in ds.samples}
    assert by_id["S001"].pseudo_mat is not None and by_id["S002"].pseudo_mat is None
    label = np.asarray(ds[[s.id for s in ds.samples].index("S001")]["label"]).squeeze()
    assert np.array_equal(label.astype(bool), samples[2, 0] > 0.5)

    # undo removes it; a second undo is a 404
    assert client.delete("/api/subjects/S001/pseudo-gt").status_code == 200
    assert not (ws / "train" / "S001" / "pseudo_mask.mat").exists()
    assert client.delete("/api/subjects/S001/pseudo-gt").status_code == 404


def test_export_rejects_bad_sample_index(gui):
    client, *_ = gui
    assert client.post("/api/subjects/S001/set-pseudo-gt", json={"sample_index": 9}).status_code == 400


def test_build_data_applies_label_mode_to_train_only(tmp_path):
    manifest = _workspace(tmp_path / "ws")
    for split, sid in (("train", "S001"), ("val", "S003")):
        sio.savemat(tmp_path / "ws" / split / sid / "pseudo_mask.mat", {"data": np.ones(SHAPE, np.uint8)})

    cfg = {"data": {"manifest_path": str(manifest), "label_mode": "prefer_pseudo"},
           "preprocess": {"target_size": [16, 16, 16], "clahe": {"enabled": False}},
           "dataloader": {"batch_size": 1, "num_workers": 0, "pin_memory": False}}
    data = build_data(cfg)
    assert data["train_ds"].label_mode == "prefer_pseudo"
    assert data["val_ds"].label_mode == "gt" and data["test_ds"].label_mode == "gt"
    assert sum(s.pseudo_mat is not None for s in data["train_ds"].samples) == 1

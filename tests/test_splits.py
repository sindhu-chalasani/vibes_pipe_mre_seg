# Splits keep all scans of a person together.

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from src.vibes_pipe.data.splits import assign_grouped_splits, find_split_leaks, person_key

REPO = Path(__file__).resolve().parents[1]


def test_person_key():
    assert person_key("2023-U7487-0632-LK-02") == "2023-U7487-0632-LK"
    assert person_key("2023-U7487-0632-LK-01") == "2023-U7487-0632-LK"
    assert person_key("S001_2") == "S001"
    assert person_key("G009") == "G009"                       # no session suffix
    assert person_key("2023-U7487-0632-LK-02", regex=None) == "2023-U7487-0632-LK-02"


def _scans(n_people=120, seed=0):
    rng = random.Random(seed)
    return [{"id": f"2023-U7487-{p:04d}-AB-{s:02d}", "split": "train"}
            for p in range(n_people) for s in range(1, rng.choice([1, 1, 2, 3]) + 1)]


def test_grouped_splits_no_leaks_and_close_to_ratios():
    pairs = _scans()
    assign_grouped_splits(pairs, train_ratio=0.8, val_ratio=0.1, seed=3)
    assert find_split_leaks(pairs) == {}
    n = len(pairs)
    counts = {s: sum(p["split"] == s for p in pairs) for s in ("train", "val", "test")}
    assert abs(counts["train"] - 0.8 * n) <= 3 and abs(counts["val"] - 0.1 * n) <= 3 and counts["test"] > 0
    assert all(p["meta"]["person"] == person_key(p["id"]) for p in pairs)

    again = _scans()
    assign_grouped_splits(again, train_ratio=0.8, val_ratio=0.1, seed=3)
    assert [p["split"] for p in again] == [p["split"] for p in pairs]   # reproducible


def test_find_split_leaks_reports_lab_case():
    pairs = [{"id": "2023-U7487-0632-LK-01", "split": "train"},
             {"id": "2023-U7487-0632-LK-02", "split": "test"},
             {"id": "2023-U7487-0001-AA-01", "split": "test"}]
    assert find_split_leaks(pairs) == {"2023-U7487-0632-LK": {"train": ["2023-U7487-0632-LK-01"],
                                                             "test": ["2023-U7487-0632-LK-02"]}}


def test_make_pairs_cli_groups_by_person(tmp_path):
    raw = tmp_path / "raw"
    for p in _scans(n_people=30, seed=1):
        d = raw / p["id"]; d.mkdir(parents=True)
        sio.savemat(d / "t2stack.mat", {"t2stack": np.zeros((4, 4, 2), np.float32)})
        sio.savemat(d / "maskx.mat", {"maskx": np.zeros((4, 4, 2), np.uint8)})

    def make(*extra):
        out = tmp_path / "pairs.json"
        r = subprocess.run([sys.executable, "-m", "src.vibes_pipe.data.make_pairs_from_subject_folders",
                            "--root", str(raw), "--out", str(out), "--split", "auto",
                            "--t2stack-mat", "t2stack.mat", "--mask-mat", "maskx.mat", *extra],
                           cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(out.read_text()), r.stdout

    pairs, out = make()
    assert find_split_leaks(pairs) == {} and "30 people" in out and "more than one split" not in out

    pairs, out = make("--split-per-scan", "--seed", "4")      # old behaviour can leak, and says so
    if find_split_leaks(pairs):
        assert "more than one split" in out

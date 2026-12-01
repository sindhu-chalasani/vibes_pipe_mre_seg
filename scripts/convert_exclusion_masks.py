"""
Convert exclusion masks (maskx) into brain masks in a prepared workspace.

    python scripts/convert_exclusion_masks.py experiments/<exp_name>/workspace_root/manifest.json

Run once after `pipeline_cli prep`. For every subject:
  - writes <split>/<id>/real_mask.mat  (uint8, variable "mask")
        real_mask = abs(1 - maskx) AND (t2stack > Otsu threshold)
  - points manifest files["GT(human)"] at real_mask.mat
  - keeps the original mask entry as files["maskx"]

Training, inference Dice and the GUI all read files["GT(human)"], so they use
real_mask afterwards. Safe to re-run: it always rebuilds from files["maskx"].
The previous manifest is saved as manifest.json.bak.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

from src.vibes_pipe.data.io_mat import load_mat_dict, find_primary_array  # noqa: E402
from src.vibes_pipe.data.masks import real_mask_from_exclusion  # noqa: E402

METHOD = "abs(1 - maskx) & (t2stack > otsu_threshold(t2stack))"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    ws = Path(manifest["workspace_root"])

    shutil.copy2(manifest_path, manifest_path.with_suffix(".json.bak"))

    print(f"{'id':24} {'maskx vox':>10} {'real_mask vox':>13} {'real_mask %':>11}")
    for pair in manifest["pairs"]:
        files = pair["files"]
        maskx_entry = files.get("maskx") or files["GT(human)"]
        files["maskx"] = maskx_entry

        load = lambda rel: find_primary_array(load_mat_dict(ws / rel), mat_path=ws / rel)
        image = load(files["t2stack"]["dst"]).astype(np.float32)
        maskx = load(maskx_entry["dst"])
        real = real_mask_from_exclusion(image, maskx)

        dst_rel = Path(maskx_entry["dst"]).parent / "real_mask.mat"
        sio.savemat(str(ws / dst_rel), {"mask": real}, do_compression=True)
        files["GT(human)"] = {
            "dst": dst_rel.as_posix(),
            "sha256": hashlib.sha256((ws / dst_rel).read_bytes()).hexdigest(),
            "derived_from": maskx_entry["dst"],
            "method": METHOD,
        }

        print(f"{pair['id']:24} {int((maskx > 0.5).sum()):10d} {int(real.sum()):13d} {100 * real.mean():10.1f}%")

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nUpdated {manifest_path} ({len(manifest['pairs'])} subjects); backup at {manifest_path.with_suffix('.json.bak')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

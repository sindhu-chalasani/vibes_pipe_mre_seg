"""
Run Monte Carlo inference on a manifest split and write GUI-ready outputs.

    python scripts/infer.py --config configs/infer/infer_1.yaml \
        --manifest experiments/<exp_name>/workspace_root/manifest.json
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# the codebase imports both `src.vibes_pipe...` and `vibes_pipe...`
sys.path[:0] = [str(REPO), str(REPO / "src")]

import yaml  # noqa: E402

from src.vibes_pipe.infer.builders import build_inference_engine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="Inference YAML (see configs/infer/infer_1.yaml).")
    ap.add_argument("--manifest", help="Override data.manifest_path.")
    ap.add_argument("--checkpoint", help="Override inference.checkpoint_path.")
    ap.add_argument("--model-config", help="Override model_config (training YAML matching the checkpoint).")
    ap.add_argument("--save-dir", help="Override inference.save_dir.")
    ap.add_argument("--split", help="Override inference.split (train / val / test).")
    ap.add_argument("--device", help="Override inference.device.")
    ap.add_argument("--n-mc-samples", type=int, help="Override inference.n_mc_samples.")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    inf = cfg.setdefault("inference", {})
    if args.manifest:
        cfg.setdefault("data", {})["manifest_path"] = args.manifest
    if args.model_config:
        cfg["model_config"] = args.model_config
    for arg, key in [("checkpoint", "checkpoint_path"), ("save_dir", "save_dir"), ("split", "split"),
                     ("device", "device"), ("n_mc_samples", "n_mc_samples")]:
        if getattr(args, arg) is not None:
            inf[key] = getattr(args, arg)

    engine, meta = build_inference_engine(cfg)
    print(f"Loaded {meta['checkpoint_path']} (epoch={meta['epoch']}, val_dice={meta['val_dice']}) on {meta['device']}")

    window = inf.get("window_size")
    summary = engine.run_inference(
        n_mc_samples=inf.get("n_mc_samples", 6),
        calculate_metrics=inf.get("calculate_metrics", True),
        save_predictions=inf.get("save_predictions", True),
        threshold=inf.get("threshold", 0.5),
        window_size=tuple(window) if window else None,
        postprocess=inf.get("postprocess"),
        seed=inf.get("seed", 0),
    )
    print(json.dumps(summary["metrics"], indent=2))
    print(f"Outputs written to {engine.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from src.vibes_pipe.data.dataset import ManifestDataset
from src.vibes_pipe.data.transforms import Preprocessor
from src.vibes_pipe.infer.engine import InferenceEngine
from src.vibes_pipe.infer.load_model import load_model


def resolve_inference_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fill in `model` from `model_config` and `data`/`preprocess` from `data_config`
    when they are not already present, so an inference YAML can reuse the training
    YAMLs instead of copying them. Sections given inline always win.
    """
    cfg = dict(cfg)
    model_cfg_path = cfg.get("model_config")
    if "model" not in cfg and model_cfg_path:
        cfg["model"] = yaml.safe_load(Path(model_cfg_path).expanduser().read_text())["model"]

    data_cfg_path = cfg.get("data_config")
    if data_cfg_path:
        data_cfg = yaml.safe_load(Path(data_cfg_path).expanduser().read_text())
        for key in ("data", "preprocess"):
            merged = dict(data_cfg.get(key, {}))
            merged.update(cfg.get(key, {}) or {})
            cfg[key] = merged
    return cfg


def build_inference_engine(cfg: Dict[str, Any]) -> Tuple[InferenceEngine, Dict[str, Any]]:
    cfg = resolve_inference_cfg(cfg)
    inf = cfg.get("inference", {})

    checkpoint_path = inf.get("checkpoint_path")
    if not checkpoint_path:
        raise ValueError("Missing cfg['inference']['checkpoint_path'].")
    if "model" not in cfg:
        raise ValueError("Missing model definition: set cfg['model'] or cfg['model_config'].")

    manifest_path = cfg.get("data", {}).get("manifest_path", "")
    if not manifest_path:
        raise ValueError("Missing cfg['data']['manifest_path'].")

    model, meta = load_model(checkpoint_path, cfg=cfg, device=inf.get("device", "cuda"))

    dataset = ManifestDataset(
        manifest=Path(manifest_path),
        split=inf.get("split", "test"),
        preprocessor=Preprocessor(cfg.get("preprocess", {})),
        augmenter=None,
    )

    engine = InferenceEngine(
        model=model,
        dataset=dataset,
        save_dir=inf.get("save_dir", "output/inference"),
        device=meta["device"],
        checkpoint_meta=meta,
    )
    return engine, meta

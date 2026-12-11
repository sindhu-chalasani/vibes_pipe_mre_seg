from __future__ import annotations
from typing import Any, Dict
import torch.optim as optim


def build_optimizer(cfg: Dict[str, Any], model):
    optim_cfg = cfg.get("optimizer", {})
    class_name = optim_cfg.get("class_name", "")
    optim_kwargs = optim_cfg.get("kwargs", {})

    if not class_name:
        raise ValueError("Missing cfg['optimizer']['class_name'].")

    # Get optimizer class from torch.optim
    cls = getattr(optim, class_name, None)
    if cls is None:
        raise ValueError(f"Unknown optimizer class: {class_name}")

    # Instantiate optimizer with model parameters
    optimizer = cls(model.parameters(), **optim_kwargs)

    return optimizer

def build_scheduler(cfg: Dict[str, Any], optimizer, num_epochs: int):
    """Per-epoch learning-rate schedule from cfg['trainer']['lr_schedule'] (None = constant).

      lr_schedule: cosine          # decay from the starting lr to min_lr over the run
      lr_min: 1.0e-6               # optional, default 1% of the starting lr
    """
    trainer = cfg.get("trainer", {})
    name = trainer.get("lr_schedule")
    if not name or name == "constant":
        return None
    if name != "cosine":
        raise ValueError(f"Unknown trainer.lr_schedule: {name!r} (use cosine or constant)")
    base_lr = optimizer.param_groups[0]["lr"]
    eta_min = float(trainer.get("lr_min", base_lr * 0.01))
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(num_epochs), 1), eta_min=eta_min)

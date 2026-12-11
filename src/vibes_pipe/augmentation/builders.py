# Builders that turn the `augmentation:` YAML section into augmenter objects.
#
# Expected YAML (configs/preprocess.yaml):
#   augmentation:
#     enabled: true                # master switch (default true)
#     apply_prob: 0.8              # chance a training sample is augmented at all
#     spatial_transforms:
#       enabled: true
#       rotation_range: [-10, 10]  # degrees, random axis pair
#       scale_range: [0.95, 1.05]
#     noise_augment:
#       enabled: true
#       strength_range: [0.05, 0.15]   # fraction of image std
#       noise_dir: null                # optional folder of <id>_noise.mat; otherwise uses
#                                      # each subject's manifest noise file, if any
from src.vibes_pipe.augmentation.basic_augment import SpatialAugmenter
from src.vibes_pipe.augmentation.noise_augment import NoiseAugmenter
from src.vibes_pipe.augmentation.augment_pipeline import MREAugmentation


def _aug_section(cfg):
    """Accept either the full config or just its `augmentation:` section."""
    cfg = cfg or {}
    return cfg.get("augmentation", cfg)


def _first(d, *keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def build_spatial_augmenter(cfg):
    aug = _aug_section(cfg)
    s = _first(aug, "spatial_transforms", "spatial", default={}) or {}
    if not s or not s.get("enabled", True):
        return None
    return SpatialAugmenter(
        rotation_range=tuple(_first(s, "rotation_range", "rotatation_range", default=[-10, 10])),
        scale_range=tuple(s.get("scale_range", [0.95, 1.05])),
        is_2d=s.get("is_2d", False),
    )


def build_noise_augmenter(cfg):
    aug = _aug_section(cfg)
    n = _first(aug, "noise_augment", "noise", default={}) or {}
    if not n.get("enabled", False):
        return None
    return NoiseAugmenter(
        noise_dir=n.get("noise_dir"),
        noise_strength_range=tuple(_first(n, "strength_range", "noise_strength_range", default=[0.05, 0.15])),
    )


def build_train_augmenter(cfg):
    aug = _aug_section(cfg)
    if not aug or not aug.get("enabled", True):
        return None

    spatial_augmenter = build_spatial_augmenter(aug)
    noise_augmenter = build_noise_augmenter(aug)
    if spatial_augmenter is None and noise_augmenter is None:
        return None

    noise_cfg = _first(aug, "noise_augment", "noise", default={}) or {}
    apply_prob = aug.get("apply_prob", noise_cfg.get("apply_prob", 0.8))
    return MREAugmentation(
        spatial_augmenter=spatial_augmenter,
        noise_augmenter=noise_augmenter,
        apply_prob=apply_prob,
    )

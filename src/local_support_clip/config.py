from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


DATASETS = (
    "ImageNet", "SUN397", "DTD", "Caltech101", "UCF101", "Flowers102",
    "StanfordCars", "FGVCAircraft", "EuroSAT", "OxfordPets", "Food101",
)
BACKBONES = ("RN50", "ViT-B/16")
SHOTS = (1, 2, 4, 8, 16)
SUPPORT_SEEDS = (1, 2, 3)


@dataclass(frozen=True)
class ExperimentConfig:
    backbone: str
    num_views: int = 300
    adaptation_epochs: int = 300
    optimizer: str = "Adam"
    learning_rate: float = 1e-4
    adam_epsilon: float = 1e-4
    scheduler: str = "CosineAnnealingLR"
    tau: float = 100.0
    gamma: float = 0.1
    alpha_geo: float = 0.5
    c_prox: float = 1.0
    geometry_epsilon: float = 1e-12
    augmentation: str = "RandomResizedCrop(scale=[0.5,1.0],bicubic)+RandomHorizontalFlip(0.5)+CLIPNormalize"
    checkpoint_name: str = "checkpoint_final.pt"

    def validate(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if self.num_views <= 0 or self.adaptation_epochs <= 0:
            raise ValueError("num_views and adaptation_epochs must be positive")
        if self.optimizer != "Adam" or self.scheduler != "CosineAnnealingLR":
            raise ValueError("the frozen protocol requires Adam and CosineAnnealingLR")
        if not (0.0 <= self.alpha_geo <= 1.0):
            raise ValueError("alpha_geo must be in [0,1]")
        if min(self.learning_rate, self.adam_epsilon, self.tau, self.c_prox) <= 0:
            raise ValueError("positive optimizer, logit, and regularization values are required")

    def resolved(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    config = ExperimentConfig(**raw)
    config.validate()
    return config

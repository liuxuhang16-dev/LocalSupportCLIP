from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import DATASETS


ALIASES = {
    "imagenet": "ImageNet", "sun397": "SUN397", "dtd": "DTD",
    "caltech101": "Caltech101", "ucf101": "UCF101",
    "flowers102": "Flowers102", "oxford_flowers": "Flowers102",
    "stanfordcars": "StanfordCars", "stanford_cars": "StanfordCars",
    "fgvcaircraft": "FGVCAircraft", "fgvc": "FGVCAircraft",
    "eurosat": "EuroSAT", "oxfordpets": "OxfordPets",
    "oxford_pets": "OxfordPets", "food101": "Food101",
}


def canonical_dataset(name: str) -> str:
    if name in DATASETS:
        return name
    key = name.replace("-", "").replace("_", "").lower()
    normalized = {k.replace("_", ""): v for k, v in ALIASES.items()}
    if key not in normalized:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return normalized[key]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Constants:
    w0: torch.Tensor
    bias: torch.Tensor | None
    text_prototypes: torch.Tensor
    class_names: list[str]
    metadata: dict[str, Any]


def load_constants(path: str | Path) -> Constants:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    required = {"w0", "bias", "text_prototypes", "class_names", "metadata"}
    if set(obj) < required:
        raise ValueError(f"constants cache missing keys: {sorted(required - set(obj))}")
    w0, bias, text = obj["w0"].float(), obj["bias"], obj["text_prototypes"].float()
    if bias is not None:
        bias = bias.float()
    if w0.ndim != 2 or text.ndim != 2 or w0.shape[0] != text.shape[0]:
        raise ValueError("invalid constants tensor dimensions")
    if bias is not None and tuple(bias.shape) != (w0.shape[0],):
        raise ValueError("projection bias shape mismatch")
    if len(obj["class_names"]) != text.shape[1]:
        raise ValueError("class-name/prototype count mismatch")
    return Constants(w0, bias, text, list(obj["class_names"]), dict(obj["metadata"]))


def load_support_cache(path: str | Path, expected_views: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not {"features", "labels", "metadata"} <= set(obj):
        raise ValueError("support cache requires features, labels, and metadata")
    features, labels = obj["features"].float(), obj["labels"].long()
    if features.ndim != 3 or labels.ndim != 1:
        raise ValueError("support cache shapes must be [V,N,D] and [N]")
    if features.shape[:2] != (expected_views, labels.numel()):
        raise ValueError("support view/identity count mismatch")
    return features, labels, dict(obj["metadata"])


def load_query_cache(path: str | Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not {"features", "labels", "metadata"} <= set(obj):
        raise ValueError("query cache requires features, labels, and metadata")
    features, labels = obj["features"].float(), obj["labels"].long()
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("query cache shapes must be [M,D] and [M]")
    return features, labels, dict(obj["metadata"])


def read_dataset_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"split", "path", "label", "class_name"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"manifest requires columns {sorted(required)}")
    parsed = []
    for index, row in enumerate(rows):
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"invalid split at manifest row {index + 2}")
        parsed.append({**row, "label": int(row["label"])})
    return parsed


def manifest_checksum(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()

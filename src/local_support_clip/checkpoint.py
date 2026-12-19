from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch


REQUIRED = {
    "visual_projection", "projection_bias", "backbone", "dataset", "shots",
    "support_seed", "epoch", "num_views", "class_names", "sc_classifier",
    "sg_prox", "optimizer", "resolved_config", "fixed_anchors", "text_prototypes", "support_cache_metadata",
}


def atomic_torch_save(path: str | Path, value: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(
    path: str | Path,
    *,
    backbone: str | None = None,
    dataset: str | None = None,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    missing = REQUIRED - set(obj)
    if missing:
        raise ValueError(f"checkpoint missing keys: {sorted(missing)}")
    if backbone is not None and obj["backbone"] != backbone:
        raise ValueError("checkpoint backbone mismatch")
    if dataset is not None and obj["dataset"] != dataset:
        raise ValueError("checkpoint dataset mismatch")
    if class_names is not None and list(obj["class_names"]) != list(class_names):
        raise ValueError("checkpoint class mapping mismatch")
    w, anchors, text = obj["visual_projection"], obj["fixed_anchors"], obj["text_prototypes"]
    if w.ndim != 2 or anchors.ndim != 2 or text.ndim != 2:
        raise ValueError("checkpoint projector/prototype tensors must be matrices")
    if anchors.shape != text.shape or w.shape[0] != text.shape[0]:
        raise ValueError("checkpoint projector/prototype dimensions mismatch")
    if len(obj["class_names"]) != text.shape[1]:
        raise ValueError("checkpoint class count mismatch")
    bias = obj["projection_bias"]
    if bias is not None and tuple(bias.shape) != (w.shape[0],):
        raise ValueError("checkpoint projection bias shape mismatch")
    return obj

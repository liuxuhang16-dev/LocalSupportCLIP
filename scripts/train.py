#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from local_support_clip.checkpoint import atomic_torch_save
from local_support_clip.config import SHOTS, SUPPORT_SEEDS, load_config
from local_support_clip.data import canonical_dataset, load_constants, load_support_cache
from local_support_clip.io_utils import atomic_json
from local_support_clip.method import adapt_projector


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Adapt the CLIP visual projection matrix with SC-Classifier and SG-Prox.")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True, help="Portable dataset/cache root.")
    p.add_argument("--shots", required=True, type=int, choices=SHOTS)
    p.add_argument("--seed", required=True, type=int, choices=SUPPORT_SEEDS)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-workers", default=4, type=int, help="Recorded for data preparation parity; cached adaptation is tensor-only.")
    p.add_argument("--constants", help="Override constants cache path.")
    p.add_argument("--support-cache", help="Override support cache path.")
    return p


def cache_stem(backbone: str) -> str:
    return backbone.replace("/", "-")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config = load_config(args.config)
    dataset = canonical_dataset(args.dataset)
    root = Path(args.data_root)
    cache_root = root / "feature_cache" / cache_stem(config.backbone) / dataset
    constants_path = Path(args.constants) if args.constants else cache_root / "constants.pt"
    support_path = Path(args.support_cache) if args.support_cache else cache_root / f"{args.shots}shot" / f"seed{args.seed}" / "support.pt"
    constants = load_constants(constants_path)
    features, labels, support_metadata = load_support_cache(support_path, config.num_views)
    for key, expected in (("backbone", config.backbone), ("dataset", dataset), ("shots", args.shots), ("support_seed", args.seed)):
        if support_metadata.get(key) != expected:
            raise ValueError(f"support cache metadata mismatch for {key}")
    if constants.metadata.get("backbone") != config.backbone or constants.metadata.get("dataset") != dataset:
        raise ValueError("constants cache metadata mismatch")
    if support_metadata.get("manifest_checksum") != constants.metadata.get("manifest_checksum"):
        raise ValueError("support/constants manifest checksum mismatch")
    device = torch.device(args.device)
    w, bias, anchors, metrics = adapt_projector(
        features, labels, constants.w0.to(device),
        None if constants.bias is None else constants.bias.to(device),
        constants.text_prototypes.to(device), args.shots, config,
    )
    output = Path(args.output_dir)
    checkpoint_path = output / config.checkpoint_name
    checkpoint = {
        "visual_projection": w.cpu(),
        "projection_bias": None if bias is None else bias.cpu(),
        "fixed_anchors": anchors.cpu(),
        "text_prototypes": constants.text_prototypes.cpu(),
        "backbone": config.backbone,
        "dataset": dataset,
        "shots": args.shots,
        "support_seed": args.seed,
        "epoch": config.adaptation_epochs,
        "num_views": config.num_views,
        "class_names": constants.class_names,
        "sc_classifier": {"gamma": config.gamma, "beta": "K/(K+1)", "anchors_fixed": True},
        "sg_prox": {"alpha_geo": config.alpha_geo, "c_prox": config.c_prox, "scaling": "1/(K*C)", "statistics_fixed": True},
        "optimizer": {"name": config.optimizer, "learning_rate": config.learning_rate, "epsilon": config.adam_epsilon, "scheduler": config.scheduler},
        "resolved_config": config.resolved(),
        "support_cache_metadata": support_metadata,
        "training_metrics": metrics,
    }
    atomic_torch_save(checkpoint_path, checkpoint)
    atomic_json(output / "train_result.json", {
        "status": "OK", "dataset": dataset, "backbone": config.backbone,
        "shots": args.shots, "support_seed": args.seed, "epoch": config.adaptation_epochs,
        "checkpoint": str(checkpoint_path), "query_accessed": False,
        "final_loss": metrics["final_loss"],
    })
    print(checkpoint_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

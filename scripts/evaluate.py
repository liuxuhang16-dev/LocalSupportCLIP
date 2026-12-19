#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from local_support_clip.checkpoint import load_checkpoint
from local_support_clip.config import SHOTS, SUPPORT_SEEDS, load_config
from local_support_clip.data import canonical_dataset, load_constants, load_query_cache
from local_support_clip.evaluation import evaluate_projector
from local_support_clip.io_utils import atomic_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a saved final-epoch visual projector without adaptation.")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--shots", required=True, type=int, choices=SHOTS)
    p.add_argument("--seed", required=True, type=int, choices=SUPPORT_SEEDS)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-workers", default=4, type=int)
    p.add_argument("--constants")
    p.add_argument("--query-cache")
    p.add_argument("--batch-size", default=1024, type=int)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config = load_config(args.config)
    dataset = canonical_dataset(args.dataset)
    cache_root = Path(args.data_root) / "feature_cache" / config.backbone.replace("/", "-") / dataset
    constants = load_constants(Path(args.constants) if args.constants else cache_root / "constants.pt")
    query_features, query_labels, query_metadata = load_query_cache(
        Path(args.query_cache) if args.query_cache else cache_root / "test.pt"
    )
    if query_metadata.get("split") != "test":
        raise ValueError("evaluation requires the test split cache")
    if constants.metadata.get("backbone") != config.backbone or constants.metadata.get("dataset") != dataset:
        raise ValueError("constants cache metadata mismatch")
    if query_metadata.get("backbone") != config.backbone or query_metadata.get("dataset") != dataset:
        raise ValueError("evaluation cache metadata mismatch")
    checkpoint = load_checkpoint(
        args.checkpoint, backbone=config.backbone, dataset=dataset, class_names=constants.class_names
    )
    if checkpoint["shots"] != args.shots or checkpoint["support_seed"] != args.seed:
        raise ValueError("checkpoint support-cell mismatch")
    if checkpoint["epoch"] != config.adaptation_epochs or checkpoint["num_views"] != config.num_views:
        raise ValueError("checkpoint final-epoch/view protocol mismatch")
    if checkpoint["resolved_config"] != config.resolved():
        raise ValueError("checkpoint resolved configuration mismatch")
    checksums = {constants.metadata.get("manifest_checksum"), query_metadata.get("manifest_checksum"),
                 checkpoint["support_cache_metadata"].get("manifest_checksum")}
    if None in checksums or len(checksums) != 1:
        raise ValueError("support/evaluation manifest checksum mismatch")
    device = torch.device(args.device)
    result = evaluate_projector(
        query_features, query_labels, checkpoint["visual_projection"].to(device),
        None if checkpoint["projection_bias"] is None else checkpoint["projection_bias"].to(device),
        checkpoint["text_prototypes"].to(device), checkpoint["fixed_anchors"].to(device),
        config.tau, config.gamma, args.batch_size,
    )
    output = Path(args.output_dir)
    atomic_json(output / "evaluation.json", {
        "status": "OK", "dataset": dataset, "backbone": config.backbone,
        "shots": args.shots, "support_seed": args.seed, "split": "test",
        "epoch": checkpoint["epoch"], "accuracy": result["accuracy"],
        "correct": result["correct"], "count": result["count"],
    })
    print(f"Top-1: {result['accuracy']:.6f}% ({result['correct']}/{result['count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

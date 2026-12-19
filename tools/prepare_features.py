#!/usr/bin/env python3
"""Create portable pre-projector caches from a dataset manifest.

OpenAI CLIP is imported lazily and remains an external dependency.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from local_support_clip.checkpoint import atomic_torch_save
from local_support_clip.config import SHOTS, SUPPORT_SEEDS, load_config
from local_support_clip.data import canonical_dataset, manifest_checksum, read_dataset_manifest
from local_support_clip.projector import extract_native_projector, rn50_attention_pool_preprojection
from local_support_clip.manifests import sample_support_rows, validate_imagenet_name


class Images(Dataset):
    def __init__(self, rows, data_root: Path, transform):
        self.rows, self.data_root, self.transform = rows, data_root, transform
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        if not path.is_absolute(): path = self.data_root / path
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, row["label"]


def preprojector(model, images, backbone: str):
    if backbone == "RN50":
        captured = []
        handle = model.visual.attnpool.register_forward_pre_hook(
            lambda _module, inputs: captured.append(inputs[0])
        )
        try:
            model.encode_image(images)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("failed to capture RN50 attention-pool input")
        return rn50_attention_pool_preprojection(model.visual.attnpool, captured[0]).float()
    visual = model.visual
    x = visual.conv1(images.to(dtype=visual.conv1.weight.dtype))
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls, x], dim=1)
    x = visual.ln_pre(x + visual.positional_embedding.to(x.dtype))
    x = visual.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    return visual.ln_post(x[:, 0, :]).float()


@torch.no_grad()
def encode(loader, model, backbone, device):
    features, labels = [], []
    for images, target in loader:
        features.append(preprojector(model, images.to(device), backbone).cpu())
        labels.append(target.long())
    return torch.cat(features), torch.cat(labels)


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare 300-view support and deterministic test pre-projector caches.")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", required=True, help="CSV: split,path,label,class_name")
    p.add_argument("--prompts", default=str(PACKAGE_ROOT / "configs" / "prompts.yaml"))
    p.add_argument("--data-root", required=True)
    p.add_argument("--shots", required=True, type=int, choices=SHOTS)
    p.add_argument("--seed", required=True, type=int, choices=SUPPORT_SEEDS)
    p.add_argument("--output-root", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--number-workers", default=0, type=int)
    p.add_argument("--batch-size", default=128, type=int)
    args = p.parse_args()
    config, dataset = load_config(args.config), canonical_dataset(args.dataset)
    rows = read_dataset_manifest(args.manifest)
    train, test = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]
    if not train or not test: raise ValueError("manifest must contain train and test rows")
    train_paths = {Path(r["path"]).as_posix() for r in train}
    test_paths = {Path(r["path"]).as_posix() for r in test}
    if train_paths & test_paths: raise ValueError("support and test image paths overlap")
    class_mapping = {}
    for row in rows:
        label, name = row["label"], row["class_name"]
        if label in class_mapping and class_mapping[label] != name:
            raise ValueError(f"class mapping conflict for label {label}")
        class_mapping[label] = name
    support = sample_support_rows(rows, args.shots, args.seed)
    labels = sorted({r["label"] for r in train})
    class_names = [class_mapping[label] for label in labels]
    if dataset == "ImageNet":
        # Older manifests may contain WordNet IDs in place of display names.
        class_names = [validate_imagenet_name(name, str(label)) for label, name in zip(labels, class_names)]

    try:
        import clip
    except ImportError as exc:
        raise RuntimeError("Install the external OpenAI CLIP dependency before feature preparation") from exc
    device = torch.device(args.device)
    model, preprocess = clip.load(config.backbone, device=device, jit=False)
    model.eval()
    w0, bias, projector_source = extract_native_projector(model, config.backbone)
    w0, bias = w0.cpu(), None if bias is None else bias.cpu()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("CLIP contains an unexpectedly trainable parameter")
    prompt_map = yaml.safe_load(Path(args.prompts).read_text())
    templates = prompt_map[dataset]
    text_vectors = []
    with torch.no_grad():
        for name in class_names:
            tokens = clip.tokenize([template.format(name.replace("_", " ")) for template in templates]).to(device)
            embeddings = F.normalize(model.encode_text(tokens).float(), dim=-1)
            text_vectors.append(F.normalize(embeddings.mean(dim=0), dim=0))
    text_prototypes = torch.stack(text_vectors, dim=1).cpu()

    augmentation = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    views, support_labels = None, None
    for view in range(config.num_views):
        torch.manual_seed(args.seed * 1_000_000 + view)
        loader = DataLoader(Images(support, Path(args.data_root), augmentation), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.number_workers)
        features, current_labels = encode(loader, model, config.backbone, device)
        if support_labels is None:
            support_labels = current_labels
            views = torch.empty((config.num_views, *features.shape), dtype=torch.float16)
        elif not torch.equal(support_labels, current_labels):
            raise RuntimeError("support identity order changed across views")
        views[view].copy_(features)
    test_loader = DataLoader(Images(test, Path(args.data_root), preprocess), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.number_workers)
    test_features, test_labels = encode(test_loader, model, config.backbone, device)
    base = Path(args.output_root) / "feature_cache" / config.backbone.replace("/", "-") / dataset
    common = {"backbone": config.backbone, "dataset": dataset, "class_names": class_names,
              "manifest_checksum": manifest_checksum(rows), "pre_projector": True,
              "native_projector_source": projector_source, "clip_trainable_parameter_names": []}
    atomic_torch_save(base / "constants.pt", {"w0": w0, "bias": bias, "text_prototypes": text_prototypes,
                                               "class_names": class_names, "metadata": common})
    atomic_torch_save(base / f"{args.shots}shot" / f"seed{args.seed}" / "support.pt",
                      {"features": views, "labels": support_labels,
                       "metadata": {**common, "shots": args.shots, "support_seed": args.seed,
                                    "num_views": config.num_views, "support_identities": len(support)}})
    atomic_torch_save(base / "test.pt", {"features": test_features, "labels": test_labels,
                                         "metadata": {**common, "split": "test", "shuffle": False}})
    print(base)
    return 0


if __name__ == "__main__": raise SystemExit(main())
